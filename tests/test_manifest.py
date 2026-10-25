import pytest

from conftest import make_entry
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, CropRecord, Manifest


def test_roundtrip(manifest):
    entry = make_entry()
    manifest.upsert_entries([entry])
    assert manifest.get_entry("1vfb") == entry
    assert manifest.get_entry("xxxx") is None


def test_upsert_replaces(manifest):
    manifest.upsert_entries([make_entry()])
    changed = make_entry()
    changed.resolution = 2.0
    manifest.upsert_entries([changed])
    assert manifest.get_entry("1vfb").resolution == 2.0
    assert len(manifest.entries()) == 1


def test_pending_respects_status_and_prerequisite(manifest):
    manifest.upsert_entries([make_entry(p) for p in ("1aaa", "1bbb", "1ccc", "1ddd")])
    for p in ("1aaa", "1bbb", "1ccc"):
        manifest.set_status(p, "query", DONE)
    manifest.set_status("1aaa", "fetch", DONE)
    manifest.set_status("1bbb", "fetch", FAILED, "404")

    # 1ddd lacks the prerequisite, 1aaa is done, 1bbb failed
    assert manifest.pending("fetch", requires="query") == ["1ccc"]
    assert manifest.pending("fetch", requires="query", retry_failed=True) == ["1bbb", "1ccc"]
    assert manifest.pending("fetch") == ["1ccc", "1ddd"]


def test_skipped_is_not_retried(manifest):
    manifest.upsert_entries([make_entry()])
    manifest.set_status("1vfb", "crop", SKIPPED, "no interface")
    assert manifest.pending("crop", retry_failed=True) == []


def test_invalid_status(manifest):
    manifest.upsert_entries([make_entry()])
    with pytest.raises(ValueError):
        manifest.set_status("1vfb", "fetch", "ok")


def test_summary_and_persistence(cfg):
    with Manifest(cfg.manifest_path) as m:
        m.upsert_entries([make_entry("1aaa"), make_entry("1bbb")])
        m.set_status("1aaa", "fetch", DONE)
        m.set_status("1bbb", "fetch", FAILED)
    with Manifest(cfg.manifest_path) as m:
        assert m.summary() == {"fetch": {DONE: 1, FAILED: 1}}
        assert m.get_status("1aaa", "fetch") == DONE


def test_dataset_binding(manifest):
    assert manifest.dataset() is None
    manifest.bind_dataset("pdb")
    manifest.bind_dataset("pdb")
    assert manifest.dataset() == "pdb"
    with pytest.raises(ValueError, match="separate work_dir"):
        manifest.bind_dataset("antibody")


def _crop(crop_id, pdb_id="1vfb", kind="ligand"):
    return CropRecord(crop_id, pdb_id, kind, {"n_tokens": len(crop_id)})


def test_crops_roundtrip_and_replace(manifest):
    manifest.upsert_entries([make_entry("1vfb"), make_entry("1flr")])
    manifest.put_crops("1vfb", [_crop("1vfb_L0"), _crop("1vfb_I0", kind="interface")])
    manifest.put_crops("1flr", [_crop("1flr", "1flr")])
    assert manifest.crop_ids("1vfb") == ["1vfb_I0", "1vfb_L0"]
    assert manifest.get_crop("1vfb_L0") == _crop("1vfb_L0")
    assert manifest.get_crop("nope") is None
    assert [c.crop_id for c in manifest.crops()] == ["1flr", "1vfb_I0", "1vfb_L0"]

    manifest.set_crop_status("1vfb_L0", "minimise", DONE)
    manifest.put_crop_result("1vfb_L0", "minimise", {"rmsd": 0.2})
    assert manifest.crop_results("minimise") == {"1vfb_L0": {"rmsd": 0.2}}

    # re-cropping replaces the crops and drops results of the old ones
    manifest.put_crops("1vfb", [_crop("1vfb_L0"), _crop("1vfb_R0", kind="random")])
    assert manifest.crop_ids("1vfb") == ["1vfb_L0", "1vfb_R0"]
    assert manifest.get_crop_status("1vfb_L0", "minimise") is None
    assert manifest.get_crop_result("1vfb_L0", "minimise") is None
    assert manifest.crop_ids("1flr") == ["1flr"]
    with pytest.raises(ValueError):
        manifest.put_crops("1vfb", [_crop("1flr_X", "1flr")])


def test_pending_crops(manifest):
    manifest.upsert_entries([make_entry("1vfb")])
    manifest.put_crops("1vfb", [_crop(c) for c in ("1vfb_L0", "1vfb_L1", "1vfb_L2")])
    manifest.set_crop_status("1vfb_L0", "minimise", DONE)
    manifest.set_crop_status("1vfb_L1", "minimise", FAILED, "boom")
    assert manifest.pending_crops("minimise") == ["1vfb_L2"]
    assert manifest.pending_crops("minimise", retry_failed=True) == ["1vfb_L1", "1vfb_L2"]
    assert manifest.pending_crops("export", requires="minimise") == ["1vfb_L0"]
    assert manifest.crop_summary() == {"minimise": {DONE: 1, FAILED: 1}}
    with pytest.raises(ValueError):
        manifest.set_crop_status("1vfb_L0", "minimise", "weird")


def test_single_crop_manifests_are_migrated(tmp_path):
    path = tmp_path / "old.sqlite"
    with Manifest(path) as m:
        m.upsert_entries([make_entry("1vfb"), make_entry("1flr")])
        # an older manifest: crop, minimise and export results per entry
        m._con.execute("DELETE FROM crops")
        m.put_result("1vfb", "crop", {"n_tokens": 256})
        m.set_status("1vfb", "crop", DONE)
        m.put_result("1vfb", "minimise", {"rmsd_crop": 0.2})
        m.set_status("1vfb", "minimise", DONE, "rmsd 0.20 A")
        m.set_status("1vfb", "export", FAILED, "boom")
        m.set_status("1flr", "crop", SKIPPED, "no interface")
    for _ in range(2):  # idempotent
        with Manifest(path) as m:
            assert m.crops() == [CropRecord("1vfb", "1vfb", "interface", {"n_tokens": 256})]
            assert m.get_status("1vfb", "crop") == DONE
            assert m.get_crop_status("1vfb", "minimise") == DONE
            assert m.get_crop_result("1vfb", "minimise") == {"rmsd_crop": 0.2}
            assert m.get_crop_status("1vfb", "export") == FAILED
            assert m.get_status("1vfb", "minimise") is None
            assert m.get_result("1vfb", "crop") is None
            assert m.get_status("1flr", "crop") == SKIPPED
