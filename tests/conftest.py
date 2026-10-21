from __future__ import annotations

from pathlib import Path

import pytest

from fechy_cropy_emy.config import Config, HttpConfig, load_config
from fechy_cropy_emy.manifest import AntibodyInstance, Entry, Manifest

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
        method="XRAY",
        resolution=1.8,
        deposition_date="1993-12-03",
        instances=[
            AntibodyInstance(
                instance_id=f"pdb_0000{pdb_id}-B-A",
                sabdab_id="sabdab2_H000EL0014",
                antibody_type="FV",
                heavy_chain="B",
                light_chain="A",
                antigen_chains=["C"],
                antigen_types=["PROTEIN"],
            )
        ],
    )
