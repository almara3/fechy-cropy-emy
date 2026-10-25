import shutil

from conftest import FIXTURES
from fechy_cropy_emy import annotate, crop, query
from fechy_cropy_emy.config import AnnotateConfig, CropConfig
from fechy_cropy_emy.cropping import Crop
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE

VFB = FIXTURES / "1vfb_updated.cif.gz"


def _annotation(cfg):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entry = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}["1vfb"]
    return entry, annotate.annotate_entry(entry, VFB, AnnotateConfig(anarcii_fallback=False))


def test_selections_group_antibody_and_antigen(cfg):
    _, annotation = _annotation(cfg)
    groups = {(s.auth_chain, s.role): s.group for s in crop.selections(annotation)}
    assert groups == {
        ("B", "heavy"): "antibody",
        ("A", "light"): "antibody",
        ("C", "antigen"): "antigen",
    }


def test_run(cfg, manifest):
    cfg.crop = CropConfig(workers=1)
    entry, annotation = _annotation(cfg)
    manifest.upsert_entries([entry])
    manifest.put_result("1vfb", annotate.STAGE, annotation.to_dict())
    manifest.set_status("1vfb", annotate.STAGE, DONE)
    path = cif_path(cfg.cif_dir, "1vfb")
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(VFB, path)

    assert crop.run(cfg, manifest) == {DONE: 1, "skipped": 0, "failed": 0}
    (record,) = manifest.crops("1vfb")
    assert (record.crop_id, record.kind) == ("1vfb", crop.KIND)
    result = Crop.from_dict(record.data)
    assert result.n_tokens == 256
    assert result.n_interface_in_crop == result.n_interface


def _crop(cfg, pdb_id, crop_size=256):
    rows = query.read_summary(FIXTURES / "sabdab2_summary_sample.csv")
    entry = {e.pdb_id: e for e in query.select_entries(rows, cfg.query)}[pdb_id]
    path = FIXTURES / f"{pdb_id}_updated.cif.gz"
    annotation = annotate.annotate_entry(entry, path, AnnotateConfig(anarcii_fallback=False))
    return crop.crop_entry(annotation, path, entry.method, CropConfig(crop_size=crop_size))


def test_hapten_counts_one_token_per_atom(cfg):
    result = _crop(cfg, "1flr")
    (fluorescein,) = [lig for lig in result.ligands if not lig.shell]
    assert (fluorescein.name, fluorescein.group, fluorescein.n_heavy) == ("FLU", "antigen", 25)
    residues = sum(e - s + 1 for c in result.chains for s, e in c.segments)
    assert result.n_tokens == residues + 25 <= 256


def test_glycans_are_trimmed_from_their_tips(cfg):
    result = _crop(cfg, "2aep")
    assert result.n_tokens <= 256 and result.n_cut_bonds == 0
    in_crop = {(lig.label_asym, lig.seq_id) for lig in result.ligands if not lig.shell}
    # the 7-sugar tree on Asn126: whatever is in the crop is connected to the root
    tree = {s for a, s in in_crop if a == "D"}
    assert tree and "1" in tree
    parents = {"2": "1", "3": "2", "4": "3", "6": "3", "5": "4", "7": "6"}
    assert all(parents[s] in tree for s in tree - {"1"})
    # glycans of the antigen belong to the antigen group, SO4 is a crystallization aid
    assert {lig.group for lig in result.ligands if lig.label_asym == "D"} == {"antigen"}
    assert "SO4" not in {lig.name for lig in result.ligands}


def test_free_glycan_enters_whole(cfg):
    for size in (60, 120, 256):
        result = _crop(cfg, "1s3k", crop_size=size)
        sugars = [lig for lig in result.ligands if not lig.shell]
        assert len(sugars) in (0, 4)
        assert result.n_tokens <= size


def test_modified_nucleotide_is_tokenised_per_atom(cfg):
    result = _crop(cfg, "1keg")
    (dna,) = [c for c in result.chains if c.role == "antigen"]
    assert dna.segments == [[1, 4]]
    residues = sum(e - s + 1 for c in result.chains for s, e in c.segments)
    ligand_atoms = sum(lig.n_heavy for lig in result.ligands if not lig.shell)
    # 64T (modified thymine dimer) costs its heavy atoms instead of one token
    assert result.n_tokens > residues + ligand_atoms
