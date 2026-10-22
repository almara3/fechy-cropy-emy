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
    result = Crop.from_dict(manifest.get_result("1vfb", crop.STAGE))
    assert result.n_tokens == 256
    assert result.n_interface_in_crop == result.n_interface
