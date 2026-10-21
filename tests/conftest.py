from __future__ import annotations

from pathlib import Path

import pytest

from fechy_cropy_emy.config import Config, HttpConfig, load_config
from fechy_cropy_emy.manifest import EntityInfo, Entry, Manifest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = load_config(work_dir=tmp_path / "work")
    # no waiting between retries in tests
    cfg.http = HttpConfig(timeout=5, retries=2, backoff=0)
    return cfg


@pytest.fixture
def manifest(cfg: Config):
    with Manifest(cfg.manifest_path) as m:
        yield m


def make_entry(pdb_id: str = "1vfb") -> Entry:
    return Entry(
        pdb_id=pdb_id,
        methods=["X-ray diffraction"],
        resolution=1.8,
        release_date="1994-05-31",
        antibody_entities=[
            EntityInfo(1, "Ig kappa chain", 107, ["A"], ["A"]),
            EntityInfo(2, "Ig heavy chain", 116, ["B"], ["B"]),
        ],
        antigen_entities=[EntityInfo(3, "Lysozyme C", 129, ["C"], ["C"])],
    )
