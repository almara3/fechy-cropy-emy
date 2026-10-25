"""Remove files of crops that are no longer in the manifest.

Cropping an entry again replaces its crops in the manifest; files of crop ids
that disappeared stay on disk: ``minimised/<crop_id>.cif.gz`` and the per-crop
output of every export target (e.g. ``structure_files/<crop_id>/``). Nothing
reads them (indexes and caches are built from the manifest), but they take
space. Files of crops still in the manifest are kept, also unfinished ones,
whose files are overwritten when they are redone. Shared files (reference
molecules, metadata.json) are left alone.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fechy_cropy_emy.config import Config
from fechy_cropy_emy.export import TARGETS, exporter_class
from fechy_cropy_emy.manifest import Manifest

MINIMISED_SUFFIX = ".cif.gz"


class PruneError(Exception):
    pass


def stale_files(cfg: Config, manifest: Manifest) -> list[Path]:
    """Files and folders of crop ids that are not in the manifest."""
    crops = set(manifest.crop_ids())
    if not crops:
        # a missing or wrong manifest would make every file stale
        raise PruneError(f"{manifest.path} has no crops; refusing to prune")
    stale = []
    if cfg.minimised_dir.is_dir():
        for path in sorted(cfg.minimised_dir.glob(f"*{MINIMISED_SUFFIX}")):
            if path.name[: -len(MINIMISED_SUFFIX)] not in crops:
                stale.append(path)
    for target in TARGETS:
        out_dir = cfg.target_dir(target)
        if out_dir.is_dir():
            outputs = exporter_class(target).crop_outputs(out_dir)
            stale += [path for crop_id, path in sorted(outputs.items()) if crop_id not in crops]
    return stale


def remove(paths: list[Path]) -> None:
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
