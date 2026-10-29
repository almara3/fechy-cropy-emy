"""Export target ``openfold3==0.5.0``: OpenFold3 preprocessed training data.

OpenFold3's own preprocessing runs unchanged on the minimised full structure
(cleanup, unresolved residues as atoms without coordinates, reference
molecules); the result is then cut down to the crop. Residue numbers stay the
deposited ``label_seq_id``, so gaps between crop fragments of one chain remain
visible to the model. OpenFold3 itself would refill such gaps from the entity
sequence if it read a cropped mmCIF, which is why the crop is applied after
its preprocessing.

Output, laid out like OpenFold3's ``preprocess_pdb_of3.py``::

    structure_files/<id>/<id>.npz   cropped structure
    reference_mols/<CCD>.sdf        reference molecules of all components
    alignments/<id>_<entity>/dummy.a3m  query-only alignment per protein/RNA entity
    metadata.json                   structure_data + reference_molecule_data

OpenFold3 0.5.0 cannot train without alignments, so every protein and RNA
chain gets a single-sequence "MSA": OpenFold3's canonical sequence of the full
entity (``dummy`` is its own name for a query-only alignment). The full
sequence is needed because OpenFold3 picks MSA column ``res_id - 1`` for every
token, so only the crop's residues are read from it. Train with
``msa.max_seq_counts: {dummy: 1}``, otherwise the file is not read.

Train with OpenFold3's token cropping disabled (``crop.token_crop.enabled:
false``) or a token budget of at least the crop size, so the crops are used
as they are.

After the split (stage 7) :meth:`OpenFold3Exporter.write_split` adds the
dataset caches: ``training_cache.json`` (clustered dataset, sampled with
weights 1 / cluster size) and ``validation_cache.json`` / ``test_cache.json``
(validation format, metrics on the antibody-antigen interfaces). Template
fields stay empty (training without templates).
"""

from __future__ import annotations

import datetime
import json
import logging
import re
from collections import Counter
from dataclasses import fields
import shutil
import tempfile
from importlib import metadata
from pathlib import Path

import gemmi
import numpy as np

from fechy_cropy_emy.config import ExportConfig
from fechy_cropy_emy.cropping import Crop
from fechy_cropy_emy.export import ExportError

REQUIRED = {"openfold3": "0.5.0"}
INSTALL_HINT = "pip install -e .[openfold3-0.5]"
# chains OpenFold3 reads alignments for (MSASettings.moltypes)
MSA_MOLECULE_TYPES = ("PROTEIN", "RNA")
ALIGNMENT_NAME = "dummy"


def _no_bioassembly_warning(record: logging.LogRecord) -> bool:
    """openfold3 always asks for the bioassembly, which export removes on purpose."""
    return not record.getMessage().startswith("No bioassembly information found")


def _patch_link_type(ccd) -> None:
    """Let openfold3's peptide/nucleotide linking know residues newer than biotite's CCD.

    ``biotite.structure.info.link_type`` returns None for components its bundled CCD
    lacks (recent ligands such as A1MF6) and openfold3 0.5.0 calls ``.upper()`` on the
    result. Those components fall back to the type in ``export.ccd_path``, else to a
    non-polymer. Idempotent.
    """
    from openfold3.core.data.resources import patches

    if getattr(patches.link_type, "patched_with_ccd", False):
        return
    biotite_link_type = patches.link_type

    def link_type(res_name: str) -> str:
        found = biotite_link_type(res_name)
        if found is None:
            try:
                found = ccd[res_name]["chem_comp"]["type"].as_item()
            except KeyError:
                found = None
        return found or "NON-POLYMER"

    link_type.patched_with_ccd = True
    patches.link_type = link_type


def check_versions() -> None:
    """Exact openfold3 version and biotite 1.x (0.5.0's parser relies on its defaults)."""
    try:
        installed = metadata.version("openfold3")
        biotite = metadata.version("biotite")
    except metadata.PackageNotFoundError as exc:
        raise ImportError(f"export target openfold3==0.5.0 needs: {INSTALL_HINT}") from exc
    if installed != REQUIRED["openfold3"]:
        raise ImportError(f"openfold3 {installed} installed, target needs 0.5.0 ({INSTALL_HINT})")
    if int(biotite.split(".")[0]) >= 2:
        raise ImportError(f"biotite {biotite} installed, openfold3 0.5.0 needs biotite<2")


def _seq_id(text: str) -> tuple[int, str]:
    """'217H' -> (217, 'H'); '42' -> (42, '')."""
    match = re.fullmatch(r"(-?\d+)\s*([A-Za-z]?)", text.strip())
    if not match:
        raise ExportError(f"cannot parse residue number {text!r}")
    return int(match.group(1)), match.group(2)


def crop_mask(atom_array, crop: Crop) -> tuple[np.ndarray, list[str]]:
    """Atoms of the crop in an OpenFold3 atom array, and crop units it lacks."""
    mask = np.zeros(len(atom_array), dtype=bool)
    missing = []
    for chain in crop.chains:
        positions = [p for start, end in chain.segments for p in range(start, end + 1)]
        in_chain = atom_array.label_asym_id == chain.label_asym
        selected = in_chain & np.isin(atom_array.res_id, positions)
        absent = set(positions) - set(atom_array.res_id[selected].tolist())
        if absent:
            missing.append(f"chain {chain.auth_chain}: {len(absent)} of {len(positions)} residues")
        mask |= selected
    for ligand in crop.ligands:
        if ligand.shell:
            continue
        number, icode = _seq_id(ligand.seq_id)
        selected = (
            (atom_array.label_asym_id == ligand.label_asym)
            & (atom_array.res_id == number)
            & (atom_array.ins_code == icode)
        )
        if not selected.any():
            missing.append(f"ligand {ligand.name} {ligand.label_asym}:{ligand.seq_id}")
        mask |= selected
    return mask, missing


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


SABDAB_ANNOTATION = {
    ("antibody", False): "AB-H",
    ("antibody", True): "AB-L",
    ("antigen", False): "AG",
}


def _role(cluster: str, entry: dict) -> str | None:
    """'antibody', 'antigen' or None (context) for a chain cluster id of an entry."""
    if cluster.rsplit(":", 1)[0] == entry["antibody_cluster"]:
        return "antibody"
    if cluster in entry["antigen_clusters"]:
        return "antigen"
    return None


def _novel(role: str | None, entry: dict) -> bool:
    if role == "antibody":
        return not entry["antibody_known"]
    if role == "antigen":
        return not entry["antigen_known"]
    return False


class OpenFold3Exporter:
    def __init__(self, cfg: ExportConfig, out_dir: Path):
        check_versions()
        self.cfg = cfg
        self.out_dir = out_dir
        self.structure_dir = out_dir / "structure_files"
        self.reference_mol_dir = out_dir / "reference_mols"
        self.alignment_dir = out_dir / "alignments"
        self._ccd = None

    @property
    def ccd(self):
        """The CCD, read on first use (the full dictionary is large)."""
        if self._ccd is None:
            from biotite.structure.io.pdbx import CIFFile

            if not self.cfg.ccd_path or not Path(self.cfg.ccd_path).exists():
                raise ExportError(
                    f"export.ccd_path must point to components.cif (got {self.cfg.ccd_path!r})"
                )
            self._ccd = CIFFile.read(self.cfg.ccd_path)
        return self._ccd

    def export_entry(self, pdb_id: str, document: gemmi.cif.Document, crop: Crop) -> dict:
        from biotite.structure.io.pdbx import CIFFile
        from openfold3.core.data.io.structure.atom_array import (
            read_atomarray_from_npz,
            write_atomarray_to_npz,
        )
        from openfold3.core.data.pipelines.preprocessing.structure import (
            extract_chain_and_interface_metadata_of3,
            preprocess_structure_and_write_outputs_of3,
        )
        from openfold3.core.data.primitives.structure.metadata import get_cif_block
        from openfold3.core.data.primitives.structure.tokenization import (
            get_token_count,
            tokenize_atom_array,
        )

        # idempotent; here rather than in __init__ so that it reaches worker processes
        logging.getLogger("openfold3.core.data.io.structure.cif").addFilter(
            _no_bioassembly_warning
        )
        _patch_link_type(self.ccd)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mmcif = tmp / f"{pdb_id}.cif"
            document.write_file(str(mmcif))
            (tmp / "out").mkdir()
            (tmp / "reference_mols").mkdir()
            structure_data, reference_data = preprocess_structure_and_write_outputs_of3(
                mmcif, self.ccd, tmp / "out", tmp / "reference_mols", ["npz"]
            )
            ((of3_id, full),) = structure_data.items()
            if full.get("status") != "success":
                raise ExportError(f"openfold3 preprocessing: {full.get('status')}")
            atom_array = read_atomarray_from_npz(tmp / "out" / f"{of3_id}.npz")

            mask, missing = crop_mask(atom_array, crop)
            if missing:
                raise ExportError("removed by openfold3 preprocessing: " + "; ".join(missing))
            cropped = atom_array[mask]
            tokenize_atom_array(cropped)
            cif_data = get_cif_block(CIFFile.read(mmcif))
            cropped_data = extract_chain_and_interface_metadata_of3(cropped, cif_data)
            # the reference molecule of a ligand chain is added by openfold3 only to
            # the metadata of the full structure; without it the dataset looks for an
            # SDF per residue name (e.g. each sugar of a glycan) instead of the ligand's
            for cid, chain in cropped_data["chains"].items():
                ref_mol_id = full["chains"].get(cid, {}).get("reference_mol_id")
                if ref_mol_id is not None:
                    chain["reference_mol_id"] = ref_mol_id
            fasta = (tmp / "out" / f"{of3_id}.fasta").read_text()
            self._write_alignments(pdb_id, cropped, cropped_data["chains"], fasta)

            out = self.structure_dir / pdb_id / f"{pdb_id}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_atomarray_to_npz(cropped, out)
            # reference molecules are shared between entries; first writer wins
            self.reference_mol_dir.mkdir(parents=True, exist_ok=True)
            for sdf in (tmp / "reference_mols").glob("*.sdf"):
                target = self.reference_mol_dir / sdf.name
                if not target.exists():
                    shutil.move(str(sdf), target.with_suffix(".part"))
                    target.with_suffix(".part").replace(target)

        n_tokens = int(get_token_count(cropped))
        entry = {**full, **cropped_data, "status": "success"}
        message = f"{n_tokens} tokens"
        if n_tokens != crop.n_tokens:
            message += f" (crop counted {crop.n_tokens})"
        return {
            "message": message,
            "n_tokens": n_tokens,
            "n_tokens_crop": crop.n_tokens,
            "n_atoms": int(len(cropped)),
            "structure_data": _jsonable(entry),
            "reference_molecule_data": _jsonable(reference_data),
        }

    def _write_alignments(self, pdb_id: str, atom_array, chains: dict, fasta: str) -> None:
        """Query-only alignment per protein/RNA entity; sets alignment_representative_id."""
        from openfold3.core.data.io.sequence.fasta import parse_fasta

        sequences, chain_ids = parse_fasta(fasta)
        chain_to_seq = dict(zip(chain_ids, sequences, strict=True))
        for cid, chain in chains.items():
            if chain["molecule_type"] not in MSA_MOLECULE_TYPES:
                continue
            sequence = chain_to_seq.get(cid)
            if not sequence:
                raise ExportError(f"openfold3 wrote no sequence for chain {cid}")
            # the MSA column of a token is res_id - 1
            last = int(atom_array.res_id[atom_array.chain_id == cid].max())
            if last > len(sequence):
                raise ExportError(
                    f"chain {chain['label_asym_id']}: residue {last} beyond its sequence "
                    f"({len(sequence)} residues)"
                )
            rep_id = f"{pdb_id}_{chain['entity_id']}"
            path = self.alignment_dir / rep_id / f"{ALIGNMENT_NAME}.a3m"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f">query\n{sequence}\n")
            chain["alignment_representative_id"] = rep_id

    def finalize(self, results: dict[str, dict]) -> None:
        index = {"structure_data": {}, "reference_molecule_data": {}}
        for pdb_id, result in sorted(results.items()):
            index["structure_data"][pdb_id] = result["structure_data"]
            index["reference_molecule_data"].update(result["reference_molecule_data"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "metadata.json", "w") as fh:
            json.dump(index, fh, indent=2)

    def write_split(self, split: dict[str, dict], exported: dict[str, dict]) -> None:
        """Training, validation and test caches of the exported entries."""
        from openfold3.core.data.primitives.caches import format as fmt

        sets: dict[str, list[str]] = {}
        for pdb_id in sorted(exported):
            if pdb_id in split:
                sets.setdefault(split[pdb_id]["split"], []).append(pdb_id)
        for name, pdb_ids in sets.items():
            validation = name != "train"
            cache = self._cache(fmt, name, pdb_ids, split, exported, validation)
            path = self.out_dir / f"{'training' if name == 'train' else name}_cache.json"
            cache.to_json(path)

    def _cache(self, fmt, name, pdb_ids, split, exported, validation: bool):
        chain_cls = fmt.ValidationDatasetChainData if validation else fmt.ClusteredDatasetChainData
        iface_cls = (
            fmt.ValidationDatasetInterfaceData if validation else fmt.ClusteredDatasetInterfaceData
        )
        struct_cls = (
            fmt.ValidationDatasetStructureData if validation else fmt.ClusteredDatasetStructureData
        )
        refmol_cls = (
            fmt.ValidationDatasetReferenceMoleculeData
            if validation
            else fmt.DatasetReferenceMoleculeData
        )
        cache_cls = fmt.ValidationDatasetCache if validation else fmt.ClusteredDatasetCache

        # cluster ids of all chains and interfaces; sizes count members in this set
        entries = {}
        for pdb_id in pdb_ids:
            data = exported[pdb_id]["structure_data"]
            known = split[pdb_id]["chain_clusters"]
            chains = {
                cid: known.get(c["label_asym_id"])
                or f"ccd:{c.get('reference_mol_id') or c['label_asym_id']}"
                for cid, c in data["chains"].items()
            }
            interfaces = {
                f"{a}_{b}": "_".join(sorted((chains[a], chains[b])))
                for a, b in data["interfaces"]
            }
            entries[pdb_id] = (data, chains, interfaces)
        chain_sizes = Counter(c for _, chains, _ in entries.values() for c in chains.values())
        iface_sizes = Counter(i for _, _, ifaces in entries.values() for i in ifaces.values())

        structure_data = {}
        for pdb_id, (data, chains, interfaces) in entries.items():
            entry = split[pdb_id]
            chain_data = {}
            for cid, c in data["chains"].items():
                cluster = chains[cid]
                extra = {}
                if validation:
                    role = _role(cluster, entry)
                    extra = dict(
                        low_homology=_novel(role, entry),
                        metric_eligible=role is not None,
                        use_metrics=role is not None,
                        ranking_model_fit=None,
                        source_subset="multimer",
                        sabdab_annotation=SABDAB_ANNOTATION.get(
                            (role, cluster.endswith(":L"))
                        ),
                    )
                chain_data[cid] = chain_cls(
                    label_asym_id=c["label_asym_id"],
                    auth_asym_id=c["auth_asym_id"],
                    entity_id=int(c["entity_id"]),
                    molecule_type=c["molecule_type"],
                    reference_mol_id=c.get("reference_mol_id"),
                    alignment_representative_id=c.get("alignment_representative_id"),
                    template_ids=None,
                    cluster_id=cluster,
                    cluster_size=chain_sizes[cluster],
                    **extra,
                )
            interface_data = {}
            for iid, cluster in interfaces.items():
                extra = {}
                if validation:
                    roles = {_role(chains[x], entry) for x in iid.split("_")}
                    pair = roles == {"antibody", "antigen"}
                    extra = dict(
                        low_homology=pair and entry["category"] != "seen",
                        metric_eligible=pair,
                        use_metrics=pair,
                        source_subset="multimer",
                    )
                interface_data[iid] = iface_cls(
                    cluster_id=cluster, cluster_size=iface_sizes[cluster], **extra
                )
            common = dict(
                release_date=datetime.date.fromisoformat(data["release_date"]),
                resolution=data.get("resolution"),
                chains=chain_data,
                interfaces=interface_data,
            )
            if validation:
                common["token_count"] = int(data["token_count"])
            structure_data[pdb_id] = struct_cls(**common)

        names = {f.name for f in fields(refmol_cls)}
        reference_data = {}
        for pdb_id in pdb_ids:
            for mol_id, mol in exported[pdb_id]["reference_molecule_data"].items():
                values = {k: v for k, v in mol.items() if k in names}
                values.setdefault("set_fallback_to_nan", False)
                reference_data[mol_id] = refmol_cls(**values)
        return cache_cls(
            name=f"fce_{name}",
            structure_data=structure_data,
            reference_molecule_data=reference_data,
        )
