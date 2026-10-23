"""Stage 1 of the `pdb` dataset: sample entries by protein sequence cluster.

The PDBe search index has one document per polymer entity with its
experimental method, resolution, release date and sequence cluster. All
protein entities passing method and resolution are downloaded once (about
450k documents) and cached in ``<work_dir>/pdbe_entities.csv``.

Every cluster contributes one entry, so popular proteins (lysozyme, kinases,
...) do not dominate. Training entries (released on or before the split
cutoff) and evaluation entries (released later) are sampled from separate
pools with their own cluster counts; otherwise a random sample holds only
~5 % evaluation candidates. Evaluation clusters with no entity released before
the cutoff (any method, i.e. new to the model) come first.

Clusters and their members are ordered by a hash of the seed, and clusters
already sampled into the manifest keep their entry, so raising a count or
refreshing the cached index only adds entries. Entries of SAbDab2 (the
antibody dataset) are left out so that the two datasets can be merged.
"""

from __future__ import annotations

import csv
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

from fechy_cropy_emy.config import Config, HttpConfig, PdbQueryConfig
from fechy_cropy_emy.http import get
from fechy_cropy_emy.manifest import DONE, Entry, Manifest
from fechy_cropy_emy.query import (
    PDBE_SEARCH_URL,
    download_summary,
    read_summary,
    short_pdb_id,
)

log = logging.getLogger(__name__)

STAGE = "query"
TRAIN = "train"
EVAL = "eval"
METHODS = {"X-ray diffraction": "XRAY", "Electron Microscopy": "ELECTRON_MICROSCOPY"}
COLUMNS = ["pdb_id", "entity_id", "cluster", "release_date", "resolution", "method"]


@dataclass
class EntityRow:
    pdb_id: str
    entity_id: int
    cluster: str
    release_date: str
    resolution: float
    method: str  # manifest name, e.g. XRAY


def _method(methods: list[str]) -> str:
    """X-ray wins in joint refinements (X-ray + neutron), as in the B-factor logic."""
    for name in ("X-ray diffraction", *methods):
        if name in methods:
            return METHODS.get(name, name)
    return ""


def _selection_query(cfg: PdbQueryConfig) -> str:
    methods = " OR ".join(f'"{m}"' for m in cfg.methods)
    return (
        f'molecule_type:"Protein" AND experimental_method:({methods}) '
        f"AND resolution:[0 TO {cfg.max_resolution}]"
    )


def download_entities(
    client: httpx.Client, http_cfg: HttpConfig, cfg: PdbQueryConfig, path: Path
) -> list[EntityRow]:
    """All protein entities passing method and resolution, paged and cached."""
    field_name = f"seq_{cfg.cluster_identity}_cluster_number"
    rows: list[EntityRow] = []
    start = 0
    while True:
        params = {
            "q": _selection_query(cfg),
            "fl": f"pdb_id,entity_id,{field_name},release_date,resolution,experimental_method",
            # a stable order is needed for offset paging
            "sort": "pdb_id asc,entity_id asc",
            "start": start,
            "rows": cfg.page_size,
            "wt": "json",
        }
        data = get(client, PDBE_SEARCH_URL, http_cfg, params=params).json()["response"]
        for doc in data["docs"]:
            if not doc.get(field_name) or not doc.get("release_date"):
                continue
            rows.append(
                EntityRow(
                    pdb_id=doc["pdb_id"].lower(),
                    entity_id=int(doc["entity_id"]),
                    cluster=str(doc[field_name]),
                    release_date=doc["release_date"][:10],
                    resolution=float(doc["resolution"]),
                    method=_method(doc.get("experimental_method", [])),
                )
            )
        start += len(data["docs"])
        log.info("PDBe entities: %d of %d", start, data["numFound"])
        if not data["docs"] or start >= data["numFound"]:
            break
    write_entities(rows, path)
    return rows


def write_entities(rows: list[EntityRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with open(tmp, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([getattr(r, c) for c in COLUMNS])
    tmp.replace(path)


def read_entities(path: Path) -> list[EntityRow]:
    with open(path, newline="") as fh:
        return [
            EntityRow(
                pdb_id=r["pdb_id"],
                entity_id=int(r["entity_id"]),
                cluster=r["cluster"],
                release_date=r["release_date"],
                resolution=float(r["resolution"]),
                method=r["method"],
            )
            for r in csv.DictReader(fh)
        ]


def known_clusters(
    client: httpx.Client, http_cfg: HttpConfig, identity: int, cutoff: str
) -> set[str]:
    """Clusters with a protein entity of any method released on or before `cutoff`."""
    field_name = f"seq_{identity}_cluster_number"
    params = {
        "q": f'molecule_type:"Protein" AND release_date:[* TO {cutoff}T23:59:59Z]',
        "rows": 0,
        "facet": "true",
        "facet.field": field_name,
        "facet.limit": -1,
        "facet.mincount": 1,
        "wt": "json",
    }
    data = get(client, PDBE_SEARCH_URL, http_cfg, params=params).json()
    return set(data["facet_counts"]["facet_fields"][field_name][::2])


def _rank(*parts: object) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def sample(
    rows: list[EntityRow],
    cfg: PdbQueryConfig,
    cutoff: str,
    known: set[str],
    exclude: set[str] = frozenset(),
    previous: dict[tuple[str, str], str] | None = None,
) -> dict[tuple[str, str], str]:
    """(pool, cluster) -> pdb_id of the sampled entry.

    `previous` holds earlier picks; they are kept while still candidates.
    """
    previous = previous or {}
    members: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        if r.pdb_id in exclude:
            continue
        pool = TRAIN if r.release_date <= cutoff else EVAL
        members.setdefault((pool, r.cluster), set()).add(r.pdb_id)

    picks: dict[tuple[str, str], str] = {}
    for pool, count in ((TRAIN, cfg.train_clusters), (EVAL, cfg.eval_clusters)):
        clusters = [c for p, c in members if p == pool]
        # new clusters first for evaluation (False sorts before True)
        clusters.sort(key=lambda c: (pool == EVAL and c in known, _rank(cfg.seed, c)))
        for cluster in clusters[:count]:
            candidates = members[(pool, cluster)]
            pick = previous.get((pool, cluster))
            if pick not in candidates:
                pick = min(candidates, key=lambda p: _rank(cfg.seed, cluster, p))
            picks[(pool, cluster)] = pick
    return picks


def antibody_entries(cfg: Config, client: httpx.Client, refresh: bool) -> set[str]:
    """PDB ids of every SAbDab2 row (the cached summary of the antibody route)."""
    path = cfg.summary_path
    if refresh or not path.exists():
        log.info("downloading SAbDab2 summary to %s", path)
        download_summary(client, cfg.http, cfg.query.summary_url, path)
    return {short_pdb_id(row["PDB"]) for row in read_summary(path)}


def _previous(manifest: Manifest) -> dict[tuple[str, str], str]:
    picks = {}
    for pdb_id in manifest.pdb_ids():
        result = manifest.get_result(pdb_id, STAGE) or {}
        for pool, cluster in result.get("clusters", []):
            picks[(pool, cluster)] = pdb_id
    return picks


def run(cfg: Config, manifest: Manifest, client: httpx.Client, refresh: bool = False) -> int:
    """Sample entries from the (cached) PDBe entity index into the manifest."""
    qcfg = cfg.pdb_query
    path = cfg.pdbe_entities_path
    if refresh or not path.exists():
        log.info("downloading PDBe protein entities to %s", path)
        rows = download_entities(client, cfg.http, qcfg, path)
    else:
        rows = read_entities(path)
    cutoff = cfg.split.cutoff_date
    known = known_clusters(client, cfg.http, qcfg.cluster_identity, cutoff)
    exclude = antibody_entries(cfg, client, refresh) if qcfg.exclude_antibodies else set()
    picks = sample(rows, qcfg, cutoff, known, exclude, _previous(manifest))

    by_entry: dict[str, list[tuple[str, str]]] = {}
    for key, pdb_id in sorted(picks.items()):
        by_entry.setdefault(pdb_id, []).append(key)
    first = {}
    for r in rows:
        first.setdefault(r.pdb_id, r)
    entries = [
        Entry(
            pdb_id=pdb_id,
            method=first[pdb_id].method,
            resolution=first[pdb_id].resolution,
            # the PDBe index has release dates only
            deposition_date=None,
            release_date=first[pdb_id].release_date,
        )
        for pdb_id in sorted(by_entry)
    ]
    n_new = sum(1 for pool, c in picks if pool == EVAL and c not in known)
    log.info(
        "%d entries from %d clusters (%d training, %d evaluation of which %d new)",
        len(entries),
        len(picks),
        sum(pool == TRAIN for pool, _ in picks),
        sum(pool == EVAL for pool, _ in picks),
        n_new,
    )
    manifest.upsert_entries(entries)
    for pdb_id, clusters in by_entry.items():
        pool = clusters[0][0]
        manifest.put_result(pdb_id, STAGE, {"pool": pool, "clusters": clusters})
        manifest.set_status(pdb_id, STAGE, DONE)
    return len(entries)
