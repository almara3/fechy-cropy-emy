"""Command line interface: one sub-command per pipeline stage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
import yaml

from fechy_cropy_emy import annotate, crop, export, fetch, minimise, query, split
from fechy_cropy_emy.config import Config, load_config
from fechy_cropy_emy.http import make_client
from fechy_cropy_emy.manifest import Manifest

app = typer.Typer(no_args_is_help=True, help="Antibody-antigen interface dataset pipeline.")

ConfigOpt = typer.Option(None, "--config", "-c", help="YAML config file.")
WorkDirOpt = typer.Option(None, "--work-dir", "-w", help="Overrides work_dir from the config.")


def _setup(config: Optional[Path], work_dir: Optional[Path]) -> Config:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return load_config(config, work_dir=work_dir)


@app.command("query")
def query_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    refresh: bool = typer.Option(False, help="Re-download the SAbDab2 summary."),
) -> None:
    """Stage 1: select antibody-antigen entries from the SAbDab2 summary."""
    cfg = _setup(config, work_dir)
    with Manifest(cfg.manifest_path) as manifest, make_client(cfg.http) as client:
        n = query.run(cfg, manifest, client, refresh=refresh)
    typer.echo(f"{n} antibody-antigen entries in {cfg.manifest_path}")


@app.command("fetch")
def fetch_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Fetch at most this many entries."),
) -> None:
    """Stage 2: download updated mmCIF files from PDBe."""
    cfg = _setup(config, work_dir)
    with Manifest(cfg.manifest_path) as manifest, make_client(cfg.http) as client:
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
    with Manifest(cfg.manifest_path) as manifest:
        counts = annotate.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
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
    with Manifest(cfg.manifest_path) as manifest:
        counts = crop.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("minimise")
def minimise_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Minimise at most this many entries."),
) -> None:
    """Stage 5: restrained energy minimisation of crop and shell."""
    cfg = _setup(config, work_dir)
    with Manifest(cfg.manifest_path) as manifest, make_client(cfg.http) as client:
        counts = minimise.run(cfg, manifest, client, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()))


@app.command("export")
def export_cmd(
    config: Optional[Path] = ConfigOpt,
    work_dir: Optional[Path] = WorkDirOpt,
    retry_failed: bool = typer.Option(False, help="Retry entries that failed before."),
    limit: Optional[int] = typer.Option(None, help="Export at most this many entries."),
) -> None:
    """Stage 6: write the minimised crops in the format of `export.target`."""
    cfg = _setup(config, work_dir)
    with Manifest(cfg.manifest_path) as manifest:
        counts = export.run(cfg, manifest, retry_failed=retry_failed, limit=limit)
    typer.echo(", ".join(f"{k}: {v}" for k, v in counts.items()) + f" -> {cfg.export_dir}")


@app.command("split")
def split_cmd(config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt) -> None:
    """Stage 7: train/validation/test split against the training cutoff (+ caches)."""
    cfg = _setup(config, work_dir)
    with Manifest(cfg.manifest_path) as manifest, make_client(cfg.http) as client:
        counts = split.run(cfg, manifest, client)
    for key, n in counts.items():
        typer.echo(f"{key:>28}: {n}")
    typer.echo(f"-> {cfg.split_dir / 'split.csv'}")


@app.command("status")
def status_cmd(config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt) -> None:
    """Show per-stage counts from the manifest."""
    cfg = load_config(config, work_dir=work_dir)
    with Manifest(cfg.manifest_path) as manifest:
        typer.echo(f"entries: {len(manifest.pdb_ids())}")
        for stage, counts in sorted(manifest.summary().items()):
            typer.echo(f"{stage:>10}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


@app.command("show-config")
def show_config_cmd(
    config: Optional[Path] = ConfigOpt, work_dir: Optional[Path] = WorkDirOpt
) -> None:
    """Print the effective config (defaults merged with the YAML file)."""
    typer.echo(yaml.safe_dump(load_config(config, work_dir=work_dir).to_dict(), sort_keys=False))


if __name__ == "__main__":
    app()
