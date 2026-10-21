"""Stage 2: download PDBe *updated* mmCIF files.

The updated mmCIF contains the full deposited sequence (``entity_poly_seq``)
and SIFTS mappings, which later stages need to handle unresolved residues.
Files are stored gzipped and sharded like the PDB archive
(``cif/vf/1vfb_updated.cif.gz``).
"""

from __future__ import annotations

import gzip
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from fechy_cropy_emy.config import Config, HttpConfig
from fechy_cropy_emy.http import get
from fechy_cropy_emy.manifest import DONE, FAILED, Manifest

log = logging.getLogger(__name__)

STAGE = "fetch"
PDBE_CIF_URL = "https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id}_updated.cif.gz"


def cif_path(cif_dir: Path, pdb_id: str) -> Path:
    pdb_id = pdb_id.lower()
    return cif_dir / pdb_id[1:3] / f"{pdb_id}_updated.cif.gz"


def _validate(content: bytes) -> None:
    try:
        head = gzip.decompress(content)[:1000].lstrip()
    except (OSError, EOFError) as exc:
        raise ValueError(f"not a valid gzip file: {exc}") from exc
    if not head.startswith(b"data_"):
        raise ValueError("downloaded file is not an mmCIF file")


def fetch_one(
    client: httpx.Client, http_cfg: HttpConfig, pdb_id: str, cif_dir: Path, overwrite: bool = False
) -> Path:
    path = cif_path(cif_dir, pdb_id)
    if path.exists() and not overwrite:
        return path
    response = get(client, PDBE_CIF_URL.format(pdb_id=pdb_id.lower()), http_cfg)
    _validate(response.content)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(response.content)
    tmp.replace(path)
    return path


def run(
    cfg: Config,
    manifest: Manifest,
    client: httpx.Client,
    retry_failed: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """Download all entries that passed the query stage and are not fetched yet."""
    pdb_ids = manifest.pending(STAGE, requires="query", retry_failed=retry_failed)[:limit]
    counts = {DONE: 0, FAILED: 0}
    log.info("fetching %d entries", len(pdb_ids))
    with ThreadPoolExecutor(max_workers=cfg.fetch.workers) as pool:
        futures = {
            pool.submit(
                fetch_one, client, cfg.http, pdb_id, cfg.cif_dir, cfg.fetch.overwrite
            ): pdb_id
            for pdb_id in pdb_ids
        }
        # manifest writes stay in this thread; sqlite connections are not shared
        for future in as_completed(futures):
            pdb_id = futures[future]
            try:
                path = future.result()
            except (httpx.HTTPError, ValueError, OSError) as exc:
                log.warning("%s: %s", pdb_id, exc)
                manifest.set_status(pdb_id, STAGE, FAILED, str(exc))
                counts[FAILED] += 1
            else:
                manifest.set_status(pdb_id, STAGE, DONE, str(path))
                counts[DONE] += 1
    return counts
