"""Stage 1: select antibody-antigen complexes from the SAbDab2 summary.

SAbDab2 (https://sabdab.opig.stats.ox.ac.uk, CC BY 4.0) publishes a summary
table with one row per antibody *instance* (one copy of the antibody in an
entry) including its heavy, light and antigen chains. We filter on method,
resolution, antibody type and antigen type and keep all instances of an entry;
the annotate stage picks one copy per entry once the structure is available.

Notes on the summary format:

* ``antigen_chain`` is ``|``-separated; ``antigen_type`` is the *set* of types
  of those chains (not aligned per chain), so chain-level filtering (e.g.
  dropping a hapten next to a protein) happens later on the mmCIF.
* chain-sharing constructs such as scFvs use segment ids like ``C1``/``A2``.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable
from pathlib import Path

import httpx

from fechy_cropy_emy.config import Config, HttpConfig, QueryConfig
from fechy_cropy_emy.http import get
from fechy_cropy_emy.manifest import DONE, AntibodyInstance, Entry, Manifest

log = logging.getLogger(__name__)

STAGE = "query"


def download_summary(client: httpx.Client, http_cfg: HttpConfig, url: str, path: Path) -> Path:
    response = get(client, url, http_cfg)
    if not response.text.startswith("INSTANCE,"):
        raise ValueError(f"unexpected SAbDab2 summary format from {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    return path


def short_pdb_id(sabdab_pdb: str) -> str:
    """'pdb_00001vfb' -> '1vfb'; extended ids without the 0000 prefix are kept."""
    pdb = sabdab_pdb.lower()
    prefix = "pdb_0000"
    return pdb[len(prefix) :] if pdb.startswith(prefix) else pdb  # noqa: E203


def _split(value: str) -> list[str]:
    return [v for v in value.split("|") if v]


def _float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _keep(row: dict[str, str], cfg: QueryConfig) -> bool:
    resolution = _float(row["resolution"])
    return (
        row["method"] in cfg.methods
        and resolution is not None
        and resolution <= cfg.max_resolution
        and row["type"] in cfg.antibody_types
        and bool(set(_split(row["antigen_type"])) & set(cfg.antigen_types))
        and bool(_split(row["antigen_chain"]))
    )


def _instance(row: dict[str, str]) -> AntibodyInstance:
    return AntibodyInstance(
        instance_id=row["INSTANCE"],
        sabdab_id=row["SABDAB_ID"],
        antibody_type=row["type"],
        heavy_chain=row["Hchain"] or None,
        light_chain=row["Lchain"] or None,
        antigen_chains=_split(row["antigen_chain"]),
        antigen_types=_split(row["antigen_type"]),
        construct=row["chainsharing_construct"] or None,
    )


def select_entries(rows: Iterable[dict[str, str]], cfg: QueryConfig) -> list[Entry]:
    entries: dict[str, Entry] = {}
    for row in rows:
        if not _keep(row, cfg):
            continue
        pdb_id = short_pdb_id(row["PDB"])
        entry = entries.get(pdb_id)
        if entry is None:
            entry = entries[pdb_id] = Entry(
                pdb_id=pdb_id,
                method=row["method"],
                resolution=_float(row["resolution"]),
                deposition_date=row["date"].replace("/", "-") or None,
            )
        entry.instances.append(_instance(row))
    return sorted(entries.values(), key=lambda e: e.pdb_id)


def read_summary(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def run(cfg: Config, manifest: Manifest, client: httpx.Client, refresh: bool = False) -> int:
    """Select entries from the (cached) SAbDab2 summary and add them to the manifest."""
    path = cfg.summary_path
    if refresh or not path.exists():
        log.info("downloading SAbDab2 summary to %s", path)
        download_summary(client, cfg.http, cfg.query.summary_url, path)
    rows = read_summary(path)
    entries = select_entries(rows, cfg.query)
    log.info(
        "%d of %d instances pass the filters (%d entries)",
        sum(len(e.instances) for e in entries),
        len(rows),
        len(entries),
    )
    manifest.upsert_entries(entries)
    for entry in entries:
        manifest.set_status(entry.pdb_id, STAGE, DONE)
    return len(entries)
