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

SAbDab2 only has deposition dates and the PDBe *updated* mmCIF files carry no
dates at all, so PDB release dates (needed for the split against the
OpenFold3 training cutoff) are looked up in the PDBe search index.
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
PDBE_SEARCH_URL = "https://www.ebi.ac.uk/pdbe/search/pdb/select"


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


CDR_COLUMNS = {
    "H1": "CDR-H1", "H2": "CDR-H2", "H3": "CDR-H3",
    "L1": "CDR-L1", "L2": "CDR-L2", "L3": "CDR-L3",
}  # fmt: skip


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
        vh_seq=row["VH"],
        vl_seq=row["VL"],
        cdrs={key: row[column] for key, column in CDR_COLUMNS.items() if row[column]},
    )


def select_entries(rows: Iterable[dict[str, str]], cfg: QueryConfig) -> list[Entry]:
    rows = list(rows)
    antibody_chains: dict[str, set[str]] = {}
    for row in rows:
        chains = antibody_chains.setdefault(short_pdb_id(row["PDB"]), set())
        chains.update(c for c in (row["Hchain"], row["Lchain"]) if c)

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
                antibody_chains=sorted(antibody_chains[pdb_id]),
            )
        entry.instances.append(_instance(row))
    return sorted(entries.values(), key=lambda e: e.pdb_id)


def release_dates(
    client: httpx.Client, http_cfg: HttpConfig, pdb_ids: list[str], batch_size: int = 100
) -> dict[str, str]:
    """PDB release dates (YYYY-MM-DD) from the PDBe search index."""
    dates: dict[str, str] = {}
    for i in range(0, len(pdb_ids), batch_size):
        batch = pdb_ids[i : i + batch_size]  # noqa: E203
        params = {
            "q": f"pdb_id:({' OR '.join(batch)})",
            "fl": "pdb_id,release_date",
            # one document per entity, enough rows for large cryo-EM entries
            "rows": 100 * len(batch),
            "wt": "json",
        }
        data = get(client, PDBE_SEARCH_URL, http_cfg, params=params).json()
        for doc in data["response"]["docs"]:
            if doc.get("release_date"):
                dates[doc["pdb_id"].lower()] = doc["release_date"][:10]
    return dates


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
    dates = release_dates(client, cfg.http, [e.pdb_id for e in entries])
    for entry in entries:
        entry.release_date = dates.get(entry.pdb_id)
    missing = sum(e.release_date is None for e in entries)
    if missing:
        log.warning("%d entries without a PDBe release date", missing)
    manifest.upsert_entries(entries)
    for entry in entries:
        manifest.set_status(entry.pdb_id, STAGE, DONE)
    return len(entries)
