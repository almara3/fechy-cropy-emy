import pytest

from conftest import make_entry
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, Manifest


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
