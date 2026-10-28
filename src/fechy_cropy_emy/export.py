"""Stage 6: export the minimised crops in the format of a training framework.

The output format is chosen with ``export.target``; every target is an
exporter class in :mod:`fechy_cropy_emy.exporters` with its own optional
dependencies, imported only when that target is used:

* ``openfold3==0.5.0``: OpenFold3 0.5.0 preprocessed training data
  (``pip install -e .[openfold3-0.5]``)

Target-independent part: every exporter starts from a copy of the deposited
mmCIF in which the minimised coordinates of crop and shell replace the
deposited ones (:func:`minimised_mmcif`). Only the first alternative
conformation is kept (the one that was minimised), a release date record is
added (PDBe's updated mmCIF files have none) and the assembly records are
removed, so that the asymmetric unit is used as it is.
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

import gemmi

from fechy_cropy_emy.config import Config, ExportConfig
from fechy_cropy_emy.cropping import Crop
from fechy_cropy_emy.crop import STAGE as CROP
from fechy_cropy_emy.fetch import cif_path
from fechy_cropy_emy.manifest import DONE, FAILED, Manifest
from fechy_cropy_emy.minimise import STAGE as MINIMISE
from fechy_cropy_emy.minimise import output_path as minimised_path

log = logging.getLogger(__name__)

STAGE = "export"
# target -> "module:class"
TARGETS = {
    "openfold3==0.5.0": "fechy_cropy_emy.exporters.openfold3:OpenFold3Exporter",
}
ASSEMBLY_CATEGORIES = (
    "_pdbx_struct_assembly.",
    "_pdbx_struct_assembly_gen.",
    "_pdbx_struct_assembly_prop.",
    "_pdbx_struct_oper_list.",
)


class ExportError(Exception):
    """The entry cannot be exported."""


class Exporter(Protocol):
    def __init__(self, cfg: ExportConfig, out_dir: Path) -> None: ...

    def export_entry(self, pdb_id: str, document: gemmi.cif.Document, crop: Crop) -> dict:
        """Write the entry's training data; returns what the manifest stores."""

    def finalize(self, results: dict[str, dict]) -> None:
        """Write files that combine all entries (e.g. a metadata index)."""


def exporter_class(target: str) -> type:
    if target not in TARGETS:
        raise ValueError(f"unknown export target {target!r}, available: {sorted(TARGETS)}")
    module, name = TARGETS[target].split(":")
    return getattr(importlib.import_module(module), name)


def _null(value: str) -> bool:
    """mmCIF null ('.' or '?'); gemmi returns them as empty strings."""
    return value in ("", ".", "?")


def minimised_mmcif(
    original: Path, minimised: Path, release_date: str | None
) -> gemmi.cif.Document:
    """Deposited mmCIF with the minimised polymer coordinates of crop and shell."""
    st = gemmi.read_structure(str(minimised))
    new_xyz = {
        (chain.name, residue.label_seq, atom.name): atom.pos
        for chain in st[0]
        for residue in chain
        if residue.label_seq is not None
        for atom in residue
    }
    doc = gemmi.cif.read(str(original))
    block = doc.sole_block()
    table = block.find(
        "_atom_site.",
        ["auth_asym_id", "label_seq_id", "auth_seq_id", "label_asym_id", "label_atom_id",
         "label_alt_id", "pdbx_PDB_model_num", "Cartn_x", "Cartn_y", "Cartn_z"],
    )  # fmt: skip
    seen: set = set()
    alternatives = []
    updated = 0
    for i, row in enumerate(table):
        model = row.str(6)
        atom_key = (model, row.str(3), row.str(1), row.str(2), row.str(4))
        if not _null(row.str(5)):
            # keep the first conformation of every atom, as the minimisation did
            if atom_key in seen:
                alternatives.append(i)
                continue
            seen.add(atom_key)
        if model != "1" or _null(row.str(1)):
            continue
        pos = new_xyz.get((row.str(0), int(row.str(1)), row.str(4)))
        if pos is not None:
            row[7], row[8], row[9] = f"{pos.x:.3f}", f"{pos.y:.3f}", f"{pos.z:.3f}"
            updated += 1
    if not updated:
        raise ExportError("no minimised atom matches the deposited structure")
    for i in reversed(alternatives):
        table.remove_row(i)
    for category in ASSEMBLY_CATEGORIES:
        block.find_mmcif_category(category).erase()
    if release_date and not block.find_mmcif_category("_pdbx_audit_revision_history."):
        history = block.init_mmcif_loop(
            "_pdbx_audit_revision_history.",
            ["ordinal", "data_content_type", "major_revision", "minor_revision", "revision_date"],
        )
        history.add_row(["1", "'Structure model'", "1", "0", release_date])
    return doc


# stage runner ----------------------------------------------------------------

_exporter = None


def _init_worker(cfg: Config) -> None:
    global _exporter
    _exporter = exporter_class(cfg.export.target)(cfg.export, cfg.export_dir)


def _work(
    pdb_id: str, crop: dict, original: Path, minimised: Path, release_date: str | None
) -> tuple[str, dict | str]:
    try:
        document = minimised_mmcif(original, minimised, release_date)
        return DONE, _exporter.export_entry(pdb_id, document, Crop.from_dict(crop))
    except ExportError as exc:
        return FAILED, str(exc)
    except Exception as exc:  # noqa: BLE001 - recorded per entry, the run continues
        # innermost frame, so that an unexpected error can be located without a rerun
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
        return FAILED, f"{type(exc).__name__}: {exc} [{where}]"


def run(
    cfg: Config, manifest: Manifest, retry_failed: bool = False, limit: int | None = None
) -> dict[str, int]:
    exporter_class(cfg.export.target)  # fail early on a missing optional dependency
    pdb_ids = manifest.pending(STAGE, requires=MINIMISE, retry_failed=retry_failed)[:limit]
    counts = {DONE: 0, FAILED: 0}
    log.info("exporting %d entries to %s", len(pdb_ids), cfg.export_dir)
    # fresh worker processes: forking after loading OpenMM/torch can deadlock
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=cfg.export.workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(cfg,),
    ) as pool:
        futures = {
            pool.submit(
                _work,
                pdb_id,
                manifest.get_result(pdb_id, CROP),
                cif_path(cfg.cif_dir, pdb_id),
                minimised_path(cfg.minimised_dir, pdb_id),
                manifest.get_entry(pdb_id).release_date,
            ): pdb_id
            for pdb_id in pdb_ids
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            status, result = future.result()
            if status == DONE:
                manifest.put_result(pdb_id, STAGE, result)
                manifest.set_status(pdb_id, STAGE, DONE, result.get("message", ""))
            else:
                log.info("%s %s: %s", pdb_id, status, result)
                manifest.set_status(pdb_id, STAGE, status, result)
            counts[status] += 1

    # combined files cover every exported entry, also from earlier runs
    done = {
        pdb_id: manifest.get_result(pdb_id, STAGE)
        for pdb_id in manifest.pdb_ids()
        if manifest.get_status(pdb_id, STAGE) == DONE
    }
    exporter_class(cfg.export.target)(cfg.export, cfg.export_dir).finalize(done)
    return counts
