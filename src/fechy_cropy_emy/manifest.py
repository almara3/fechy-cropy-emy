"""SQLite manifest: one row per PDB entry plus a status per pipeline stage.

The manifest makes every stage resumable: a stage asks for the entries that
are not yet done (and whose prerequisite stage is done) and records the
outcome for each entry.

The crop stage turns an entry into one or more crops (antibody dataset: one,
with the PDB id as crop id; pdb dataset: one per ligand site, interface tile
and random crop). Crops have their own status and results for the stages that
follow (minimise, export). Re-cropping an entry replaces its crops and drops
what was computed from them.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DONE = "done"
FAILED = "failed"
SKIPPED = "skipped"
STATUSES = (DONE, FAILED, SKIPPED)


@dataclass
class AntibodyInstance:
    """One copy of an antibody in an entry, as annotated by SAbDab2."""

    instance_id: str  # e.g. pdb_00001vfb-B-A
    # identical variable regions share a SAbDab2 id (used for deduplication)
    sabdab_id: str
    antibody_type: str  # FAB, FV, SD-H, SD-L, VNAR, FAB+FC
    heavy_chain: str | None
    light_chain: str | None
    antigen_chains: list[str] = field(default_factory=list)
    # set of antigen types of the instance, not aligned with antigen_chains
    antigen_types: list[str] = field(default_factory=list)
    construct: str | None = None  # SCFV, DIABODY, ... for chain-sharing constructs
    # variable domain and IMGT CDR sequences from SAbDab2 (keys H1..H3, L1..L3)
    vh_seq: str = ""
    vl_seq: str = ""
    cdrs: dict[str, str] = field(default_factory=dict)


@dataclass
class Entry:
    pdb_id: str
    method: str
    resolution: float | None
    deposition_date: str | None
    instances: list[AntibodyInstance] = field(default_factory=list)
    release_date: str | None = None
    # every heavy/light chain id SAbDab2 lists for the entry, including copies that
    # were filtered out; used to recognise antigen chains that are antibodies
    antibody_chains: list[str] = field(default_factory=list)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    pdb_id TEXT PRIMARY KEY,
    method TEXT NOT NULL,
    resolution REAL,
    deposition_date TEXT,
    instances TEXT NOT NULL,
    antibody_chains TEXT NOT NULL,
    release_date TEXT
);
CREATE TABLE IF NOT EXISTS stages (
    pdb_id TEXT NOT NULL REFERENCES entries(pdb_id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (pdb_id, stage)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    pdb_id TEXT NOT NULL REFERENCES entries(pdb_id),
    stage TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (pdb_id, stage)
);
CREATE TABLE IF NOT EXISTS crops (
    crop_id TEXT PRIMARY KEY,
    pdb_id TEXT NOT NULL REFERENCES entries(pdb_id),
    kind TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS crops_pdb_id ON crops(pdb_id);
CREATE TABLE IF NOT EXISTS crop_stages (
    crop_id TEXT NOT NULL REFERENCES crops(crop_id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (crop_id, stage)
);
CREATE TABLE IF NOT EXISTS crop_results (
    crop_id TEXT NOT NULL REFERENCES crops(crop_id),
    stage TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (crop_id, stage)
);
"""

# stages that work on crops, and the kind of the single crop of older manifests
CROP_STAGES = ("minimise", "export")
LEGACY_CROP_KIND = "interface"


@dataclass
class CropRecord:
    crop_id: str
    pdb_id: str
    kind: str  # e.g. interface, ligand, random
    data: dict  # cropping.Crop.to_dict()


def _instances_from_json(text: str) -> list[AntibodyInstance]:
    return [AntibodyInstance(**i) for i in json.loads(text)]


class Manifest:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.path)
        self._con.executescript(_SCHEMA)
        self._migrate_single_crops()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Manifest:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _migrate_single_crops(self) -> None:
        """Manifests from before crop tables: the entry's crop becomes crop `pdb_id`."""
        legacy = self._con.execute(
            "SELECT r.pdb_id, r.data FROM results r WHERE r.stage = 'crop' "
            "AND NOT EXISTS (SELECT 1 FROM crops c WHERE c.pdb_id = r.pdb_id)"
        ).fetchall()
        if not legacy:
            return
        marks = ",".join("?" * len(CROP_STAGES))
        with self._con:
            for pdb_id, data in legacy:
                self._con.execute(
                    "INSERT INTO crops VALUES (?, ?, ?, ?)", (pdb_id, pdb_id, LEGACY_CROP_KIND, data)
                )
                self._con.execute(
                    "INSERT INTO crop_stages SELECT pdb_id, stage, status, message, updated_at "
                    f"FROM stages WHERE pdb_id = ? AND stage IN ({marks})",
                    (pdb_id, *CROP_STAGES),
                )
                self._con.execute(
                    "INSERT INTO crop_results SELECT pdb_id, stage, data "
                    f"FROM results WHERE pdb_id = ? AND stage IN ({marks})",
                    (pdb_id, *CROP_STAGES),
                )
                for table in ("stages", "results"):
                    self._con.execute(
                        f"DELETE FROM {table} WHERE pdb_id = ? AND stage IN ({marks})",
                        (pdb_id, *CROP_STAGES),
                    )
                self._con.execute(
                    "DELETE FROM results WHERE pdb_id = ? AND stage = 'crop'", (pdb_id,)
                )

    def dataset(self) -> str | None:
        row = self._con.execute("SELECT value FROM meta WHERE key = 'dataset'").fetchone()
        return row[0] if row else None

    def bind_dataset(self, dataset: str) -> None:
        """Record the dataset of this manifest; a work_dir holds only one."""
        bound = self.dataset()
        if bound is None:
            with self._con:
                self._con.execute("INSERT INTO meta VALUES ('dataset', ?)", (dataset,))
        elif bound != dataset:
            raise ValueError(
                f"{self.path} belongs to dataset {bound!r}, not {dataset!r}; "
                "use a separate work_dir per dataset"
            )

    # entries -----------------------------------------------------------

    def upsert_entries(self, entries: list[Entry]) -> None:
        rows = [
            (
                e.pdb_id,
                e.method,
                e.resolution,
                e.deposition_date,
                json.dumps([asdict(x) for x in e.instances]),
                json.dumps(e.antibody_chains),
                e.release_date,
            )
            for e in entries
        ]
        with self._con:
            self._con.executemany(
                "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(pdb_id) DO UPDATE SET method=excluded.method, "
                "resolution=excluded.resolution, deposition_date=excluded.deposition_date, "
                "instances=excluded.instances, antibody_chains=excluded.antibody_chains, "
                "release_date=excluded.release_date",
                rows,
            )

    def get_entry(self, pdb_id: str) -> Entry | None:
        row = self._con.execute(
            "SELECT * FROM entries WHERE pdb_id = ?", (pdb_id,)
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def entries(self) -> list[Entry]:
        rows = self._con.execute("SELECT * FROM entries ORDER BY pdb_id").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def pdb_ids(self) -> list[str]:
        return [r[0] for r in self._con.execute("SELECT pdb_id FROM entries ORDER BY pdb_id")]

    @staticmethod
    def _row_to_entry(row: tuple) -> Entry:
        pdb_id, method, resolution, deposition_date, instances, antibody_chains, release = row
        return Entry(
            pdb_id=pdb_id,
            method=method,
            resolution=resolution,
            deposition_date=deposition_date,
            instances=_instances_from_json(instances),
            antibody_chains=json.loads(antibody_chains),
            release_date=release,
        )

    # stage status --------------------------------------------------------

    def set_status(self, pdb_id: str, stage: str, status: str, message: str = "") -> None:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status!r}, expected one of {STATUSES}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._con:
            self._con.execute(
                "INSERT INTO stages VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(pdb_id, stage) DO UPDATE SET status=excluded.status, "
                "message=excluded.message, updated_at=excluded.updated_at",
                (pdb_id, stage, status, message, now),
            )

    def get_status(self, pdb_id: str, stage: str) -> str | None:
        row = self._con.execute(
            "SELECT status FROM stages WHERE pdb_id = ? AND stage = ?", (pdb_id, stage)
        ).fetchone()
        return row[0] if row else None

    def pending(
        self, stage: str, requires: str | None = None, retry_failed: bool = False
    ) -> list[str]:
        """PDB ids not yet done for `stage` (optionally requiring `requires` done)."""
        skip = (DONE, SKIPPED) if retry_failed else STATUSES
        query = (
            "SELECT e.pdb_id FROM entries e "
            "LEFT JOIN stages s ON s.pdb_id = e.pdb_id AND s.stage = ? "
            f"WHERE (s.status IS NULL OR s.status NOT IN ({','.join('?' * len(skip))}))"
        )
        params: list = [stage, *skip]
        if requires is not None:
            query += (
                " AND EXISTS (SELECT 1 FROM stages r WHERE r.pdb_id = e.pdb_id "
                "AND r.stage = ? AND r.status = ?)"
            )
            params += [requires, DONE]
        query += " ORDER BY e.pdb_id"
        return [r[0] for r in self._con.execute(query, params)]

    # per-stage results ---------------------------------------------------

    def put_result(self, pdb_id: str, stage: str, data: dict) -> None:
        with self._con:
            self._con.execute(
                "INSERT INTO results VALUES (?, ?, ?) "
                "ON CONFLICT(pdb_id, stage) DO UPDATE SET data=excluded.data",
                (pdb_id, stage, json.dumps(data)),
            )

    def get_result(self, pdb_id: str, stage: str) -> dict | None:
        row = self._con.execute(
            "SELECT data FROM results WHERE pdb_id = ? AND stage = ?", (pdb_id, stage)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def summary(self) -> dict[str, dict[str, int]]:
        """{stage: {status: count}} of entries"""
        out: dict[str, dict[str, int]] = {}
        for stage, status, n in self._con.execute(
            "SELECT stage, status, COUNT(*) FROM stages GROUP BY stage, status"
        ):
            out.setdefault(stage, {})[status] = n
        return out

    # crops ---------------------------------------------------------------

    def put_crops(self, pdb_id: str, crops: list[CropRecord]) -> None:
        """Replace the crops of an entry; results of its old crops are dropped."""
        if any(c.pdb_id != pdb_id for c in crops):
            raise ValueError(f"crops of another entry passed for {pdb_id}")
        with self._con:
            old = "SELECT crop_id FROM crops WHERE pdb_id = ?"
            for table in ("crop_stages", "crop_results"):
                self._con.execute(f"DELETE FROM {table} WHERE crop_id IN ({old})", (pdb_id,))
            self._con.execute("DELETE FROM crops WHERE pdb_id = ?", (pdb_id,))
            self._con.executemany(
                "INSERT INTO crops VALUES (?, ?, ?, ?)",
                [(c.crop_id, c.pdb_id, c.kind, json.dumps(c.data)) for c in crops],
            )

    def get_crop(self, crop_id: str) -> CropRecord | None:
        row = self._con.execute(
            "SELECT crop_id, pdb_id, kind, data FROM crops WHERE crop_id = ?", (crop_id,)
        ).fetchone()
        return CropRecord(row[0], row[1], row[2], json.loads(row[3])) if row else None

    def crops(self, pdb_id: str | None = None) -> list[CropRecord]:
        query = "SELECT crop_id, pdb_id, kind, data FROM crops"
        params: tuple = ()
        if pdb_id is not None:
            query += " WHERE pdb_id = ?"
            params = (pdb_id,)
        rows = self._con.execute(query + " ORDER BY crop_id", params).fetchall()
        return [CropRecord(r[0], r[1], r[2], json.loads(r[3])) for r in rows]

    def crop_ids(self, pdb_id: str | None = None) -> list[str]:
        query = "SELECT crop_id FROM crops"
        params: tuple = ()
        if pdb_id is not None:
            query += " WHERE pdb_id = ?"
            params = (pdb_id,)
        return [r[0] for r in self._con.execute(query + " ORDER BY crop_id", params)]

    def set_crop_status(self, crop_id: str, stage: str, status: str, message: str = "") -> None:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status!r}, expected one of {STATUSES}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._con:
            self._con.execute(
                "INSERT INTO crop_stages VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(crop_id, stage) DO UPDATE SET status=excluded.status, "
                "message=excluded.message, updated_at=excluded.updated_at",
                (crop_id, stage, status, message, now),
            )

    def get_crop_status(self, crop_id: str, stage: str) -> str | None:
        row = self._con.execute(
            "SELECT status FROM crop_stages WHERE crop_id = ? AND stage = ?", (crop_id, stage)
        ).fetchone()
        return row[0] if row else None

    def pending_crops(
        self, stage: str, requires: str | None = None, retry_failed: bool = False
    ) -> list[str]:
        """Crop ids not yet done for `stage` (optionally requiring crop stage `requires`)."""
        skip = (DONE, SKIPPED) if retry_failed else STATUSES
        query = (
            "SELECT c.crop_id FROM crops c "
            "LEFT JOIN crop_stages s ON s.crop_id = c.crop_id AND s.stage = ? "
            f"WHERE (s.status IS NULL OR s.status NOT IN ({','.join('?' * len(skip))}))"
        )
        params: list = [stage, *skip]
        if requires is not None:
            query += (
                " AND EXISTS (SELECT 1 FROM crop_stages r WHERE r.crop_id = c.crop_id "
                "AND r.stage = ? AND r.status = ?)"
            )
            params += [requires, DONE]
        query += " ORDER BY c.crop_id"
        return [r[0] for r in self._con.execute(query, params)]

    def put_crop_result(self, crop_id: str, stage: str, data: dict) -> None:
        with self._con:
            self._con.execute(
                "INSERT INTO crop_results VALUES (?, ?, ?) "
                "ON CONFLICT(crop_id, stage) DO UPDATE SET data=excluded.data",
                (crop_id, stage, json.dumps(data)),
            )

    def get_crop_result(self, crop_id: str, stage: str) -> dict | None:
        row = self._con.execute(
            "SELECT data FROM crop_results WHERE crop_id = ? AND stage = ?", (crop_id, stage)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def crop_results(self, stage: str) -> dict[str, dict]:
        """crop_id -> result of every crop done for `stage`."""
        rows = self._con.execute(
            "SELECT r.crop_id, r.data FROM crop_results r JOIN crop_stages s "
            "ON s.crop_id = r.crop_id AND s.stage = r.stage "
            "WHERE r.stage = ? AND s.status = ? ORDER BY r.crop_id",
            (stage, DONE),
        )
        return {crop_id: json.loads(data) for crop_id, data in rows}

    def crop_summary(self) -> dict[str, dict[str, int]]:
        """{stage: {status: count}} of crops"""
        out: dict[str, dict[str, int]] = {}
        for stage, status, n in self._con.execute(
            "SELECT stage, status, COUNT(*) FROM crop_stages GROUP BY stage, status"
        ):
            out.setdefault(stage, {})[status] = n
        return out
