import pytest
from typer.testing import CliRunner

from conftest import make_entry
from fechy_cropy_emy import prune
from fechy_cropy_emy.cli import app
from fechy_cropy_emy.manifest import CropRecord
from fechy_cropy_emy.minimise import output_path


def _setup(cfg, manifest, crop_ids, files):
    manifest.upsert_entries([make_entry("1abc")])
    manifest.put_crops("1abc", [CropRecord(c, "1abc", "ligand", {}) for c in crop_ids])
    structures = cfg.target_dir("openfold3==0.5.0") / "structure_files"
    for crop_id in files:
        path = output_path(cfg.minimised_dir, crop_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data_x")
        (structures / crop_id).mkdir(parents=True)
        (structures / crop_id / f"{crop_id}.npz").write_bytes(b"x")
    (structures.parent / "reference_mols").mkdir()
    (structures.parent / "metadata.json").write_text("{}")
    return structures


def test_only_files_of_vanished_crops_are_stale(cfg, manifest):
    # 1abc_I0 was replaced by re-cropping; 1abc_R0 is new and not minimised yet
    structures = _setup(cfg, manifest, ["1abc_L0", "1abc_R0"], ["1abc_L0", "1abc_I0"])
    stale = prune.stale_files(cfg, manifest)
    assert stale == [output_path(cfg.minimised_dir, "1abc_I0"), structures / "1abc_I0"]
    prune.remove(stale)
    assert not any(p.exists() for p in stale)
    assert output_path(cfg.minimised_dir, "1abc_L0").exists()
    assert (structures / "1abc_L0" / "1abc_L0.npz").exists()
    assert (structures.parent / "metadata.json").exists()
    assert prune.stale_files(cfg, manifest) == []


def test_refuses_without_crops(cfg, manifest):
    with pytest.raises(prune.PruneError, match="no crops"):
        prune.stale_files(cfg, manifest)


def test_cli_is_a_dry_run_without_yes(cfg, manifest):
    _setup(cfg, manifest, ["1abc_L0"], ["1abc_L0", "1abc_I0"])
    stale = output_path(cfg.minimised_dir, "1abc_I0")
    runner = CliRunner()
    result = runner.invoke(app, ["prune", "-w", str(cfg.work_dir)])
    assert result.exit_code == 0 and "would be removed" in result.output
    assert stale.exists()
    result = runner.invoke(app, ["prune", "-w", str(cfg.work_dir), "--yes"])
    assert result.exit_code == 0 and "removed 2" in result.output
    assert not stale.exists()
    result = runner.invoke(app, ["prune", "-w", str(cfg.work_dir / "elsewhere")])
    assert result.exit_code != 0 and not (cfg.work_dir / "elsewhere").exists()
