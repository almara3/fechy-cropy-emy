"""Stage 4: crop the antibody-antigen interface of the annotated copy.

The antibody chains (heavy/light, or their variable-domain segments for
chain-sharing constructs) form one group, the kept antigen chains the other;
the generic interface crop in :mod:`fechy_cropy_emy.cropping` does the rest.
Disulfide bonds from the mmCIF connections are kept whole.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fechy_cropy_emy.annotate import ANTIGEN, Annotation
from fechy_cropy_emy.annotate import STAGE as ANNOTATE
from fechy_cropy_emy.config import Config, CropConfig
from fechy_cropy_emy.cropping import ChainSelection, NoInterface, crop_interface
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, Manifest
from fechy_cropy_emy.structure import disulfide_bonds, polymer_chains, read_structure

log = logging.getLogger(__name__)

STAGE = "crop"
ANTIBODY_GROUP, ANTIGEN_GROUP = "antibody", "antigen"


def selections(annotation: Annotation) -> list[ChainSelection]:
    return [
        ChainSelection(
            auth_chain=c.auth_chain,
            group=ANTIGEN_GROUP if c.role == ANTIGEN else ANTIBODY_GROUP,
            seq_start=c.seq_start,
            seq_end=c.seq_end,
            role=c.role,
        )
        for c in annotation.chains
    ]


def _work(annotation: dict, path: Path, cfg: CropConfig) -> tuple[str, dict | str]:
    try:
        st = read_structure(path)
        crop = crop_interface(
            polymer_chains(st),
            selections(Annotation.from_dict(annotation)),
            cfg,
            bonds=disulfide_bonds(st),
        )
        return DONE, crop.to_dict()
    except NoInterface as exc:
        return SKIPPED, str(exc)
    except Exception as exc:  # noqa: BLE001 - recorded per entry, the run continues
        return FAILED, f"{type(exc).__name__}: {exc}"


def run(
    cfg: Config, manifest: Manifest, retry_failed: bool = False, limit: int | None = None
) -> dict[str, int]:
    pdb_ids = manifest.pending(STAGE, requires=ANNOTATE, retry_failed=retry_failed)[:limit]
    counts = {DONE: 0, SKIPPED: 0, FAILED: 0}
    log.info("cropping %d entries", len(pdb_ids))
    with ProcessPoolExecutor(max_workers=cfg.crop.workers) as pool:
        futures = {
            pool.submit(
                _work,
                manifest.get_result(pdb_id, ANNOTATE),
                cif_path(cfg.cif_dir, pdb_id),
                cfg.crop,
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_result(pdb_id, STAGE, result)
                message = f"{result['n_tokens']} tokens, {result['n_fragments']} fragments"
                manifest.set_status(pdb_id, STAGE, DONE, message)
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1
    return counts
