from pathlib import Path

import pytest

from fechy_cropy_emy.config import Config, load_config


def test_defaults():
    cfg = load_config()
    assert cfg.work_dir == Path("data")
    assert cfg.query.max_resolution == 3.5
    assert cfg.manifest_path == Path("data/manifest.sqlite")


def test_yaml_overrides_only_given_keys(tmp_path):
    path = tmp_path / "cfg.yml"
    path.write_text("work_dir: out\nquery:\n  max_resolution: 3.0\n")
    cfg = load_config(path)
    assert cfg.work_dir == Path("out")
    assert cfg.query.max_resolution == 3.0
    assert cfg.query.min_antigen_length == Config().query.min_antigen_length


def test_override_beats_yaml(tmp_path):
    path = tmp_path / "cfg.yml"
    path.write_text("work_dir: out\n")
    assert load_config(path, work_dir=tmp_path).work_dir == tmp_path


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "cfg.yml"
    path.write_text("query:\n  max_resolutoin: 3.0\n")
    with pytest.raises(ValueError, match="max_resolutoin"):
        load_config(path)
