"""Command line interface: one sub-command per pipeline stage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
import yaml

from fechy_cropy_emy import (
    annotate, clean, crop, export, fetch, minimise, pdb_query, prune, query, split
)
from fechy_cropy_emy.config import Config, load_config
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import Manifest

app = typer.Typer(no_args_is_help=True, help="Interface and binding-site crop dataset pipeline.")

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML config file.")
WorkDirOpt = typer.Option(None, "--work-dir", "-w", help="Overrides work_dir from the config.")


def _setup(config: Optional[Path], work_dir: Optional[Path]) -> Config:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return load_config(config, work_dir=work_dir)


def _manifest(cfg: Config) -> Manifest:
    """The manifest of the work_dir, checked to belong to `cfg.dataset`."""
    manifest = Manifest(cfg.manifest_path)
    try:
        manifest.bind_dataset(cfg.dataset)
    except ValueError as exc:
        manifest.close()
        raise typer.BadParameter(str(exc)) from exc
    return manifest


@app.command("query")
def query_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    refresh: bool = typer.Option(
        False, help="Re-download the SAbDab2 summary (and the PDBe entity index)."
    ),
) -> None:
    """Stage 1: select entries (SAbDab2 antibody complexes or PDB clusters)."""
    cfg = _setup(config, work_dir)
    stage = pdb_query if cfg.dataset == "pdb" else query
    with _manifest(cfg) as manifest, make_client(cfg.http) as client:
        n = stage.run(cfg, manifest, client, refresh=refresh)
    typer.echo(f"{n} {cfg.dataset} entries in {cfg.manifest_path}")


@app.command("fetch")
def fetch_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Fetch at most this many entries."),
) -> None:
    """Stage 2: download updated mmCIF files from PDBe."""
    cfg = _setup(config, work_dir)
    with _manifest(cfg) as manifest, make_client(cfg.http) as client:
        counts = fetch.run(cfg, manifest, client, retry_failed=retry_failed, limit=limit)
    typer.echo(f"fetched: {counts['done']}, failed: {counts['failed']}")


@app.command("annotate")
def annotate_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Annotate at most this many entries."),
) -> None:
    """Stage 3: resolve antibody/antigen chains and pick one copy per entry."""
    cfg = _setup(config, work_dir)
    if cfg.dataset != "antibody":
        raise typer.BadParameter(f"dataset {cfg.dataset!r} uses `fce clean` instead of annotate")
    with _manifest(cfg) as manifest:
        counts = annotate.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("clean")
def clean_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Clean at most this many entries."),
) -> None:
    """Stage 3 (pdb dataset): keep the chains and ligands OpenFold3 keeps."""
    cfg = _setup(config, work_dir)
    if cfg.dataset != "pdb":
        raise typer.BadParameter(f"dataset {cfg.dataset!r} uses `fce annotate` instead of clean")
    with _manifest(cfg) as manifest:
        counts = clean.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("crop")
def crop_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Crop at most this many entries."),
) -> None:
    """Stage 4: crop the antibody-antigen interface and its minimisation shell."""
    cfg = _setup(config, work_dir)
    with _manifest(cfg) as manifest:
        counts = crop.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("minimise")
def minimise_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Minimise at most this many crops."),
) -> None:
    """Stage 5: restrained energy minimisation of crop and shell."""
    cfg = _setup(config, work_dir)
    with _manifest(cfg) as manifest, make_client(cfg.http) as client:
        counts = minimise.run(cfg, manifest, client, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("export")
def export_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Export at most this many crops."),
) -> None:
    """Stage 6: write the minimised crops in the format of `export.target`."""
    cfg = _setup(config, work_dir)
    with _manifest(cfg) as manifest:
        counts = export.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()) + f" -> {cfg.export_dir}")


@app.command("split")
def split_cmd(config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt) -> None:
    """Stage 7: train/validation/test split against the training cutoff (+ caches)."""
    cfg = _setup(config, work_dir)
    with _manifest(cfg) as manifest, make_client(cfg.http) as client:
        counts = split.run(cfg, manifest, client)
    for key, n in counts.items():
        typer.echo(f"{key:>28}: {n}")
    typer.echo(f"-> {cfg.split_dir / 'split.csv'}")


@app.command("prune")
def prune_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    yes: bool = typer.Option(False, "--yes", help="Delete; without it only list the files."),
) -> None:
    """Remove files of crops that are no longer in the manifest (e.g. after re-cropping)."""
    cfg = load_config(config, work_dir=work_dir)
    if not cfg.manifest_path.exists():
        raise typer.BadParameter(f"no manifest at {cfg.manifest_path}")
    with Manifest(cfg.manifest_path) as manifest:
        try:
            stale = prune.stale_files(cfg, manifest)
        except prune.PruneError as exc:
            raise typer.BadParameter(str(exc)) from exc
    for path in stale:
        typer.echo(path)
    if not stale:
        typer.echo("nothing to prune")
    elif yes:
        prune.remove(stale)
        typer.echo(f"removed {len(stale)} files/folders")
    else:
        typer.echo(f"{len(stale)} files/folders would be removed; rerun with --yes")


@app.command("status")
def status_cmd(config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt) -> None:
    """Show per-stage counts from the manifest."""
    cfg = load_config(config, work_dir=work_dir)
    with Manifest(cfg.manifest_path) as manifest:
        typer.echo(f"dataset: {manifest.dataset() or '-'}")
        typer.echo(f"entries: {len(manifest.pdb_ids())}")
        for stage, counts in sorted(manifest.summary().items()):
            typer.echo(f"{stage:>10}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        typer.echo(f"crops: {len(manifest.crop_ids())}")
        for stage, counts in sorted(manifest.crop_summary().items()):
            typer.echo(f"{stage:>10}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


@app.command("show-config")
def show_config_cmd(
    config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt
) -> None:
    """Print the effective config (defaults merged with the YAML file)."""
    typer.echo(yaml.safe_dump(load_config(config, work_dir=work_dir).to_dict(), sort_keys=False))


if __name__ == "__main__":
    app()
