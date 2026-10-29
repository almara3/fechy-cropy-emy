import gzip
import json
import shutil
from importlib import metadata

import gemmi
import numpy as np
import pytest

from conftest import FIXTURES
from fechy_cropy_emy import annotate, crop, export, minimise, query
from fechy_cropy_emy.config import AnnotateConfig, CropConfig, ExportConfig, MinimiseConfig
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE

CCD = FIXTURES / "ccd"
CCD_FILE = FIXTURES / "ccd_components_subset.cif"
CROP = CropConfig(crop_size=80, shell_cutoff=6.0)


def _openfold3_available() -> bool:
    try:
        return metadata.version("openfold3") == "0.5.0"
    except metadata.PackageNotFoundError:
        return False


needs_openfold3 = pytest.mark.skipif(
    not _openfold3_available(), reason="optional dependency: pip install -e .[openfold3-0.5]"
)


def _prepare(cfg, pdb_id, tmp_path):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entry = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}[pdb_id]
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    ann = annotate.annotate_entry(entry, path, AnnotateConfig(anarcii_fallback=False))
    result = crop.crop_entry(ann, path, entry.method, CROP, CCD)
    st, _ = minimise.minimise_entry(
        path, result, entry.method, CROP, MinimiseConfig(platform="CPU"), CCD
    )
    minimised = tmp_path / f"{pdb_id}_minimised.cif.gz"
    with gzip.open(minimised, "wt") as fh:
        fh.write(st.make_mmcif_document().as_string())
    return entry, path, result, minimised


def test_minimised_mmcif(cfg, tmp_path):
    entry, path, _, minimised = _prepare(cfg, "1vfb", tmp_path)
    doc = export.minimised_mmcif(path, minimised, "1994-05-31")
    block = doc.sole_block()
    assert block.find_value("_pdbx_audit_revision_history.revision_date") == "1994-05-31"
    assert not block.find_mmcif_category("_pdbx_struct_assembly_gen.")
    st = gemmi.make_structure_from_block(block)
    new = gemmi.read_structure(str(minimised))
    # minimised coordinates replaced the deposited ones
    a = new[0]["A"][10]["CA"][0].pos
    chain_a = next(ch for ch in st[0] if ch.name == "A" and ch.get_polymer())
    b = next(r for r in chain_a if r.label_seq == new[0]["A"][10].label_seq)["CA"][0].pos
    assert a.dist(b) < 1e-3
    # one conformation per atom
    altlocs = {(r.label_seq, at.name) for ch in st[0] for r in ch for at in r if at.altloc != "\0"}
    names = [(ch.name, r.seqid.num, at.name) for ch in st[0] for r in ch for at in r]
    assert len(names) == len(set(names)) and len(altlocs) <= len(names)


def test_minimised_mmcif_requires_matching_atoms(tmp_path):
    other = tmp_path / "other.cif"
    st = gemmi.read_structure(str(FIXTURES / "1flr_updated.cif.gz"))
    st.setup_entities()
    for chain in st[0]:
        chain.name = "Z" + chain.name
    other.write_text(st.make_mmcif_document().as_string())
    with pytest.raises(export.ExportError, match="no minimised atom"):
        export.minimised_mmcif(FIXTURES / "1vfb_updated.cif.gz", other, "2000-01-01")


def test_unknown_target():
    with pytest.raises(ValueError, match="unknown export target"):
        export.exporter_class("alphafold9==1.0")


@needs_openfold3
@pytest.mark.parametrize("pdb_id", ["1vfb", "2aep", "1keg", "1flr", "5dfw"])
def test_openfold3_export_matches_crop(cfg, tmp_path, pdb_id):
    from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz

    from fechy_cropy_emy.exporters.openfold3 import OpenFold3Exporter

    entry, path, result, minimised = _prepare(cfg, pdb_id, tmp_path)
    exporter = OpenFold3Exporter(ExportConfig(ccd_path=str(CCD_FILE)), tmp_path / "out")
    document = export.minimised_mmcif(path, minimised, entry.release_date or "2000-01-01")
    out = exporter.export_entry(pdb_id, document, result)

    # OpenFold3 tokenises the exported crop exactly as the crop stage counted it
    assert out["n_tokens"] == out["n_tokens_crop"] == result.n_tokens
    atoms = read_atomarray_from_npz(tmp_path / "out" / "structure_files" / pdb_id / f"{pdb_id}.npz")
    assert len(atoms) == out["n_atoms"]
    # residue numbers are the deposited ones: crop gaps stay gaps
    for chain in result.chains:
        res_ids = sorted(set(atoms.res_id[atoms.label_asym_id == chain.label_asym].tolist()))
        expected = {p for s, e in chain.segments for p in range(s, e + 1)}
        assert expected <= set(res_ids)
    chains = out["structure_data"]["chains"]
    assert {c["label_asym_id"] for c in chains.values()} >= {c.label_asym for c in result.chains}
    assert out["structure_data"]["release_date"]
    # a ligand chain names its reference molecule, whose SDF was written
    for c in chains.values():
        if c["molecule_type"] == "LIGAND":
            assert (tmp_path / "out" / "reference_mols" / f"{c['reference_mol_id']}.sdf").exists()


@needs_openfold3
@pytest.mark.parametrize("pdb_id", ["1vfb", "1keg"])
def test_openfold3_query_alignments(cfg, tmp_path, pdb_id):
    """OpenFold3's MSA pipeline reads the query-only alignments of the crop."""
    import biotite.structure as struc
    from openfold3.core.config.msa_pipeline_configs import (
        MsaChainDataTrain,
        MsaSampleProcessorInputTrain,
    )
    from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz
    from openfold3.core.data.pipelines.sample_processing.msa import MsaSampleProcessorTrain
    from openfold3.core.data.primitives.featurization.msa import (
        create_msa_feature_precursor_of3,
    )
    from openfold3.core.data.primitives.structure.tokenization import (
        get_token_starts,
        tokenize_atom_array,
    )
    from openfold3.core.data.resources.residues import MoleculeType
    from openfold3.projects.of3_all_atom.config.dataset_config_components import MSASettings

    from fechy_cropy_emy.exporters.openfold3 import OpenFold3Exporter

    entry, path, result, minimised = _prepare(cfg, pdb_id, tmp_path)
    exporter = OpenFold3Exporter(ExportConfig(ccd_path=str(CCD_FILE)), tmp_path / "out")
    document = export.minimised_mmcif(path, minimised, "2001-01-01")
    chains = exporter.export_entry(pdb_id, document, result)["structure_data"]["chains"]
    for c in chains.values():
        has_alignment = c.get("alignment_representative_id") is not None
        assert has_alignment == (c["molecule_type"] in ("PROTEIN", "RNA"))

    atoms = read_atomarray_from_npz(tmp_path / "out" / "structure_files" / pdb_id / f"{pdb_id}.npz")
    tokenize_atom_array(atoms)
    processor = MsaSampleProcessorTrain(
        config=MSASettings(max_seq_counts={"dummy": 1}),
        alignments_directory=tmp_path / "out" / "alignments",
    )
    msa_input = MsaSampleProcessorInputTrain(
        msa_chain_data={
            cid: MsaChainDataTrain(
                molecule_type=c["molecule_type"],
                alignment_representative_id=c.get("alignment_representative_id"),
            )
            for cid, c in chains.items()
        }
    )
    starts = get_token_starts(atoms)
    features = create_msa_feature_precursor_of3(atoms, processor(msa_input), len(starts))
    # the query row of every protein token is its own residue, despite the crop gaps
    protein = starts[atoms.molecule_type_id[starts] == MoleculeType.PROTEIN]
    assert len(protein)
    letters = features.msa[0, atoms.token_position[protein]]
    expected = [struc.info.one_letter_code(name) for name in atoms.res_name[protein]]
    assert letters.tolist() == expected


@needs_openfold3
def test_openfold3_minimised_coordinates_are_exported(cfg, tmp_path):
    from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz

    from fechy_cropy_emy.exporters.openfold3 import OpenFold3Exporter

    entry, path, result, minimised = _prepare(cfg, "1vfb", tmp_path)
    exporter = OpenFold3Exporter(ExportConfig(ccd_path=str(CCD_FILE)), tmp_path / "out")
    exporter.export_entry("1vfb", export.minimised_mmcif(path, minimised, "1994-05-31"), result)
    atoms = read_atomarray_from_npz(tmp_path / "out" / "structure_files" / "1vfb" / "1vfb.npz")
    new = gemmi.read_structure(str(minimised))
    xyz = {
        (ch.name, r.label_seq, a.name): np.array(a.pos.tolist())
        for ch in new[0]
        for r in ch
        if r.label_seq
        for a in r
    }
    resolved = ~np.isnan(atoms.coord).any(axis=1)
    deltas = [
        np.linalg.norm(atoms.coord[i] - xyz[key])
        for i in np.flatnonzero(resolved)
        if (key := (atoms.auth_asym_id[i], int(atoms.res_id[i]), atoms.atom_name[i])) in xyz
    ]
    assert deltas and max(deltas) < 1e-2


@needs_openfold3
def test_openfold3_missing_ccd(cfg, tmp_path):
    from fechy_cropy_emy.exporters.openfold3 import OpenFold3Exporter

    entry, path, result, minimised = _prepare(cfg, "1vfb", tmp_path)
    exporter = OpenFold3Exporter(ExportConfig(ccd_path=""), tmp_path / "out")
    with pytest.raises(export.ExportError, match="ccd_path"):
        exporter.export_entry("1vfb", export.minimised_mmcif(path, minimised, "x"), result)


@needs_openfold3
def test_export_stage(cfg, manifest, tmp_path):
    cfg.export = ExportConfig(ccd_path=str(CCD_FILE), workers=1)
    entry, path, result, minimised = _prepare(cfg, "1vfb", tmp_path)
    entry.release_date = "1994-05-31"
    manifest.upsert_entries([entry])
    manifest.put_result("1vfb", crop.STAGE, result.to_dict())
    manifest.set_status("1vfb", minimise.STAGE, DONE)
    target = cif_path(cfg.cif_dir, "1vfb")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, target)
    out = minimise.output_path(cfg.minimised_dir, "1vfb")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(minimised, out)

    assert export.run(cfg, manifest) == {DONE: 1, "failed": 0}
    assert cfg.export_dir.name == "openfold3-0.5.0"
    assert (cfg.export_dir / "structure_files" / "1vfb" / "1vfb.npz").exists()
    index = json.loads((cfg.export_dir / "metadata.json").read_text())
    assert index["structure_data"]["1vfb"]["release_date"] == "1994-05-31"
    assert index["structure_data"]["1vfb"]["token_count"] == result.n_tokens
    assert any((cfg.export_dir / "reference_mols").glob("*.sdf"))


@needs_openfold3
def test_openfold3_dataset_caches(cfg, tmp_path):
    from openfold3.core.data.io.dataset_cache import read_datacache
    from openfold3.core.data.primitives.caches.format import (
        ClusteredDatasetCache,
        ValidationDatasetCache,
    )

    from fechy_cropy_emy.exporters.openfold3 import OpenFold3Exporter
    from fechy_cropy_emy.split import chain_clusters

    exporter = OpenFold3Exporter(ExportConfig(ccd_path=str(CCD_FILE)), tmp_path / "out")
    exported, split = {}, {}
    acfg = AnnotateConfig(anarcii_fallback=False)
    for pdb_id, split_name, antigen in (("1vfb", "train", "pdbe:1"), ("1flr", "test", "ccd:FLU")):
        entry, path, result, minimised = _prepare(cfg, pdb_id, tmp_path)
        document = export.minimised_mmcif(path, minimised, "2001-01-01")
        exported[pdb_id] = exporter.export_entry(pdb_id, document, result)
        ann = annotate.annotate_entry(entry, path, acfg)
        antigens = {antigen: [c.label_asym for c in ann.chains if c.role == "antigen"]}
        if not antigens[antigen]:
            antigens[antigen] = [r[0] for lig in ann.ligands for r in lig.residues]
        split[pdb_id] = {
            "split": split_name,
            "category": "pre_cutoff" if split_name == "train" else "both_new",
            "antibody_cluster": f"ab:{pdb_id}",
            "antibody_known": split_name == "train",
            "antigen_clusters": list(antigens),
            "antigen_known": split_name == "train",
            "chain_clusters": chain_clusters(ann, f"ab:{pdb_id}", antigens),
        }
    exporter.write_split(split, exported)

    train = read_datacache(tmp_path / "out" / "training_cache.json")
    assert isinstance(train, ClusteredDatasetCache) and set(train.structure_data) == {"1vfb"}
    chains = train.structure_data["1vfb"].chains
    assert {c.cluster_id for c in chains.values()} == {"ab:1vfb:H", "ab:1vfb:L", "pdbe:1"}
    assert all(c.cluster_size == 1 for c in chains.values())
    assert {c.alignment_representative_id for c in chains.values()} == {
        "1vfb_1", "1vfb_2", "1vfb_3"
    }

    test = read_datacache(tmp_path / "out" / "test_cache.json")
    assert isinstance(test, ValidationDatasetCache) and set(test.structure_data) == {"1flr"}
    data = test.structure_data["1flr"]
    annotations = {c.sabdab_annotation for c in data.chains.values()}
    assert {"AB-H", "AB-L", "AG"} <= annotations
    ligand = next(c for c in data.chains.values() if c.sabdab_annotation == "AG")
    assert ligand.use_metrics and ligand.low_homology
    metric_interfaces = [i for i in data.interfaces.values() if i.use_metrics]
    assert metric_interfaces and len(metric_interfaces) < len(data.interfaces)
    assert not (tmp_path / "out" / "validation_cache.json").exists()


@needs_openfold3
def test_link_type_falls_back_to_ccd(monkeypatch):
    """Components missing from biotite's bundled CCD must not crash openfold3's bonding."""
    from biotite.structure.io.pdbx import CIFFile
    from openfold3.core.data.resources import patches

    from fechy_cropy_emy.exporters.openfold3 import _patch_link_type

    monkeypatch.setattr(patches, "link_type", lambda name: None)
    _patch_link_type(CIFFile.read(CCD_FILE))
    assert patches.link_type("ALA") == "L-PEPTIDE LINKING"
    assert patches.link_type("NOT_A_CODE") == "NON-POLYMER"
