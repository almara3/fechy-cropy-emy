"""Stage 1: find antibody-antigen complexes with the PDBe search API.

The PDBe Solr index has one document per polymer entity. Antibody entities
carry ``antibody_flag: Y``. We

1. collect all antibody entities from entries that pass the method and
   resolution filters, then
2. look up the non-antibody protein entities (>= ``min_antigen_length``) of
   those entries; entries without one are dropped.

Which chain is heavy/light/VHH is decided later by sequence numbering.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import httpx

from fechy_cropy_emy.config import Config, HttpConfig, QueryConfig
from fechy_cropy_emy.http import get
from fechy_cropy_emy.manifest import DONE, EntityInfo, Entry, Manifest

log = logging.getLogger(__name__)

STAGE = "query"
PDBE_SEARCH_URL = "https://www.ebi.ac.uk/pdbe/search/pdb/select"

ENTITY_FIELDS = [
    "pdb_id",
    "entity_id",
    "molecule_name",
    "molecule_sequence_length",
    "struct_asym_id",
    "chain_id",
    "experimental_method",
    "resolution",
    "release_date",
]


def _or_clause(field_name: str, values: list[str]) -> str:
    quoted = " OR ".join(f'"{v}"' for v in values)
    return f"{field_name}:({quoted})"


def solr_docs(
    client: httpx.Client,
    http_cfg: HttpConfig,
    q: str,
    fq: list[str],
    fl: list[str],
    page_size: int,
) -> Iterator[dict[str, Any]]:
    """Yield all documents of a Solr query, paging with start/rows."""
    start = 0
    while True:
        params = {
            "q": q,
            "fq": fq,
            "fl": ",".join(fl),
            "sort": "pdb_id asc,entity_id asc",
            "rows": page_size,
            "start": start,
            "wt": "json",
        }
        data = get(client, PDBE_SEARCH_URL, http_cfg, params=params).json()
        docs = data["response"]["docs"]
        yield from docs
        start += len(docs)
        if not docs or start >= data["response"]["numFound"]:
            return


def _entity(doc: dict[str, Any]) -> EntityInfo:
    return EntityInfo(
        entity_id=int(doc["entity_id"]),
        name=(doc.get("molecule_name") or [""])[0],
        length=int(doc.get("molecule_sequence_length", 0)),
        asym_ids=list(doc.get("struct_asym_id", [])),
        auth_chain_ids=list(doc.get("chain_id", [])),
    )


def query_entries(client: httpx.Client, cfg: QueryConfig, http_cfg: HttpConfig) -> list[Entry]:
    entry_fq = [
        _or_clause("experimental_method", cfg.methods),
        f"resolution:[0 TO {cfg.max_resolution}]",
    ]

    entries: dict[str, Entry] = {}
    antibody_q = "antibody_flag:Y AND molecule_type:Protein"
    for doc in solr_docs(client, http_cfg, antibody_q, entry_fq, ENTITY_FIELDS, cfg.page_size):
        pdb_id = doc["pdb_id"].lower()
        entry = entries.get(pdb_id)
        if entry is None:
            release = doc.get("release_date")
            entry = entries[pdb_id] = Entry(
                pdb_id=pdb_id,
                methods=list(doc.get("experimental_method", [])),
                resolution=doc.get("resolution"),
                release_date=release[:10] if release else None,
            )
        entry.antibody_entities.append(_entity(doc))
    log.info("%d entries with antibody entities", len(entries))

    ids = sorted(entries)
    antigen_q = (
        "molecule_type:Protein AND NOT antibody_flag:Y "
        f"AND molecule_sequence_length:[{cfg.min_antigen_length} TO *]"
    )
    for i in range(0, len(ids), cfg.id_batch_size):
        batch = ids[i : i + cfg.id_batch_size]  # noqa: E203
        fq = [f"pdb_id:({' OR '.join(batch)})"]
        for doc in solr_docs(client, http_cfg, antigen_q, fq, ENTITY_FIELDS, cfg.page_size):
            entries[doc["pdb_id"].lower()].antigen_entities.append(_entity(doc))

    result = [e for e in entries.values() if e.antigen_entities]
    log.info("%d entries with a protein antigen", len(result))
    return sorted(result, key=lambda e: e.pdb_id)


def run(cfg: Config, manifest: Manifest, client: httpx.Client) -> int:
    """Query PDBe and add/refresh all matching entries in the manifest."""
    entries = query_entries(client, cfg.query, cfg.http)
    manifest.upsert_entries(entries)
    for entry in entries:
        manifest.set_status(entry.pdb_id, STAGE, DONE)
    return len(entries)
