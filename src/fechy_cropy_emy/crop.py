"""Stage 4: crop the antibody-antigen interface of the annotated copy.

The antibody chains (heavy/light, or their variable-domain segments for
chain-sharing constructs) form one group, the kept antigen chains and ligand
antigens the other; the generic interface crop in
:mod:`fechy_cropy_emy.cropping` does the rest. Other ligands are included as
in OpenFold3 (no waters, no crystallization aids in X-ray structures):
ligands covalently attached to a chain of the complex (glycans) belong to that
chain's group, free ones are context. Disulfide bonds are kept whole. Token
costs follow OpenFold3 (:mod:`fechy_cropy_emy.tokenisation`), using CCD
definitions downloaded to `<work_dir>/ccd/`.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fechy_cropy_emy.annotate import ANTIGEN, Annotation
from fechy_cropy_emy.annotate import STAGE as ANNOTATE
from fechy_cropy_emy.ccd import component_path, fetch_components
from fechy_cropy_emy.config import Config, CropConfig, HttpConfig
from fechy_cropy_emy.cropping import (
    ChainSelection,
    Crop,
    LigandSelection,
    NoInterface,
    crop_interface,
)
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import DONE, FAILED, SKIPPED, CropRecord, Manifest
from fechy_cropy_emy.structure import (
    CRYSTALLIZATION_AIDS,
    LigandGroup,
    LigandResidue,
    disulfide_bonds,
    ligand_groups,
    ligand_residues,
    polymer_chains,
    read_structure,
)
from fechy_cropy_emy.tokenisation import atomizing_links, required_components, unit_tokens

log = logging.getLogger(__name__)

STAGE = "crop"
# the antibody dataset has one crop per entry, named like the entry
KIND = "interface"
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


def ligand_selections(
    annotation: Annotation,
    chain_selections: list[ChainSelection],
    ligands: dict[tuple, LigandResidue],
    groups: list[LigandGroup],
) -> list[LigandSelection]:
    antigen_residues = {
        ("ligand", label_asym, seq_id)
        for lig in annotation.ligands
        for label_asym, seq_id, _name in lig.residues
    }
    out = []
    for group in groups:
        if group.attached_to:
            # inherit the group of the chain the ligand hangs on; ligands attached
            # to chains outside the complex are dropped by the crop (parent missing)
            chain = group.attached_to[0][0]
            owner = next((s for s in chain_selections if s.auth_chain == chain), None)
            for key in group.residues:
                out.append(
                    LigandSelection(
                        residue=ligands[key],
                        group=owner.group if owner else None,
                        requires=[group.parents[key]],
                        role=owner.role if owner else "",
                    )
                )
            continue
        is_antigen = any(key in antigen_residues for key in group.residues)
        for key in group.residues:
            out.append(
                LigandSelection(
                    residue=ligands[key],
                    group=ANTIGEN_GROUP if is_antigen else None,
                    # free groups are kept whole
                    requires=[k for k in group.residues if k != key],
                    role=ANTIGEN if is_antigen else "context",
                )
            )
    return out


def crop_entry(
    annotation: Annotation,
    path: Path,
    method: str,
    cfg: CropConfig,
    ccd_dir: Path | None = None,
    http: HttpConfig | None = None,
) -> Crop:
    """Crop one entry; with `ccd_dir` token costs follow the CCD (OpenFold3 rules).

    Missing CCD definitions are downloaded into `ccd_dir` if `http` is given.
    """
    st = read_structure(path)
    # OpenFold3 removes crystallization aids from X-ray structures only
    ligands = ligand_residues(st, CRYSTALLIZATION_AIDS if method == "XRAY" else frozenset())
    chains = polymer_chains(st)
    groups = ligand_groups(st, ligands)
    tokens = None
    if ccd_dir is not None:
        links = atomizing_links(st, groups)
        if http is not None:
            names = required_components(chains, ligands, links)
            missing = {n for n in names if not component_path(ccd_dir, n).exists()}
            if missing:
                with make_client(http) as client:
                    fetch_components(client, http, missing, ccd_dir)
        tokens = unit_tokens(chains, ligands, groups, links, ccd_dir)
    chain_selections = selections(annotation)
    return crop_interface(
        chains,
        chain_selections,
        cfg,
        bonds=disulfide_bonds(st),
        ligands=ligand_selections(annotation, chain_selections, ligands, groups),
        unit_tokens=tokens,
    )


def _work(
    annotation: dict, path: Path, method: str, cfg: Config
) -> tuple[str, dict | str]:
    try:
        crop = crop_entry(
            Annotation.from_dict(annotation), path, method, cfg.crop, cfg.ccd_dir, cfg.http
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
                manifest.get_entry(pdb_id).method,
                cfg,
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_crops(pdb_id, [CropRecord(pdb_id, pdb_id, KIND, result)])
                message = f"{result['n_tokens']} tokens, {result['n_fragments']} fragments"
                manifest.set_status(pdb_id, STAGE, DONE, message)
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1
    return counts
