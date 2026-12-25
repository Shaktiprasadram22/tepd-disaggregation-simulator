"""SQLite persistence for simulation runs (stdlib sqlite3, no ORM)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "runs.db"


class RunStore:
    """Thread-safe-enough run store: one connection, one lock, JSON blobs.

    Runs are write-once/read-many documents, so config and results are
    stored as JSON text rather than normalised tables.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        path = Path(db_path or os.environ.get("TEPD_DB_PATH", _DEFAULT_DB))
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS runs (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       created_at TEXT NOT NULL,
                       config TEXT NOT NULL,
                       results TEXT NOT NULL
                   )""")

    def create(self, config: dict, results: list[dict]) -> dict:
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO runs (created_at, config, results) VALUES (?, ?, ?)",
                (created_at, json.dumps(config), json.dumps(results)))
            run_id = cursor.lastrowid
        return {"id": run_id, "created_at": created_at,
                "config": config, "results": results}

    def get(self, run_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._to_dict(row) if row else None

    def list(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?",
                (limit,)).fetchall()
        summaries = []
        for row in rows:
            run = self._to_dict(row)
            headline = {
                f"{r['architecture']}_ttft_p95_ms": r["ttft_p95_ms"]
                for r in run["results"]
            }
            summaries.append({"id": run["id"],
                              "created_at": run["created_at"],
                              "config": run["config"],
                              "headline": headline})
        return summaries

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict:
        return {"id": row["id"], "created_at": row["created_at"],
                "config": json.loads(row["config"]),
                "results": json.loads(row["results"])}
