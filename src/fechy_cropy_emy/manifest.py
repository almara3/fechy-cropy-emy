"""SQLite manifest: one row per PDB entry plus a status per pipeline stage.

The manifest makes every stage resumable: a stage asks for the entries that
are not yet done (and whose prerequisite stage is done) and records the
outcome for each entry.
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
class EntityInfo:
    entity_id: int
    name: str
    length: int
    # label_asym_id (struct_asym_id) and auth_asym_id of every copy
    asym_ids: list[str] = field(default_factory=list)
    auth_chain_ids: list[str] = field(default_factory=list)


@dataclass
class Entry:
    pdb_id: str
    methods: list[str]
    resolution: float | None
    release_date: str | None
    antibody_entities: list[EntityInfo] = field(default_factory=list)
    antigen_entities: list[EntityInfo] = field(default_factory=list)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    pdb_id TEXT PRIMARY KEY,
    methods TEXT NOT NULL,
    resolution REAL,
    release_date TEXT,
    antibody_entities TEXT NOT NULL,
    antigen_entities TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stages (
    pdb_id TEXT NOT NULL REFERENCES entries(pdb_id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (pdb_id, stage)
);
"""


def _entities_from_json(text: str) -> list[EntityInfo]:
    return [EntityInfo(**e) for e in json.loads(text)]


class Manifest:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.path)
        self._con.executescript(_SCHEMA)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Manifest:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # entries -----------------------------------------------------------

    def upsert_entries(self, entries: list[Entry]) -> None:
        rows = [
            (
                e.pdb_id,
                json.dumps(e.methods),
                e.resolution,
                e.release_date,
                json.dumps([asdict(x) for x in e.antibody_entities]),
                json.dumps([asdict(x) for x in e.antigen_entities]),
            )
            for e in entries
        ]
        with self._con:
            self._con.executemany(
                "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(pdb_id) DO UPDATE SET methods=excluded.methods, "
                "resolution=excluded.resolution, release_date=excluded.release_date, "
                "antibody_entities=excluded.antibody_entities, "
                "antigen_entities=excluded.antigen_entities",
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
        pdb_id, methods, resolution, release_date, ab, ag = row
        return Entry(
            pdb_id=pdb_id,
            methods=json.loads(methods),
            resolution=resolution,
            release_date=release_date,
            antibody_entities=_entities_from_json(ab),
            antigen_entities=_entities_from_json(ag),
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

    def summary(self) -> dict[str, dict[str, int]]:
        """{stage: {status: count}}"""
        out: dict[str, dict[str, int]] = {}
        for stage, status, n in self._con.execute(
            "SELECT stage, status, COUNT(*) FROM stages GROUP BY stage, status"
        ):
            out.setdefault(stage, {})[status] = n
        return out
