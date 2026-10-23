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
    metadata.json                   structure_data + reference_molecule_data

Train with OpenFold3's token cropping disabled (``crop.token_crop.enabled:
false``) or a token budget of at least the crop size, so the crops are used
as they are.
"""

from __future__ import annotations

import json
import re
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


class OpenFold3Exporter:
    def __init__(self, cfg: ExportConfig, out_dir: Path):
        check_versions()
        self.cfg = cfg
        self.out_dir = out_dir
        self.structure_dir = out_dir / "structure_files"
        self.reference_mol_dir = out_dir / "reference_mols"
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

    def finalize(self, results: dict[str, dict]) -> None:
        index = {"structure_data": {}, "reference_molecule_data": {}}
        for pdb_id, result in sorted(results.items()):
            index["structure_data"][pdb_id] = result["structure_data"]
            index["reference_molecule_data"].update(result["reference_molecule_data"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "metadata.json", "w") as fh:
            json.dump(index, fh, indent=2)
