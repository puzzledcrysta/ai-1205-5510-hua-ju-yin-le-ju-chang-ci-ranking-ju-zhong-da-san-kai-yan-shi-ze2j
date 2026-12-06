from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class StageRankError(Exception):
    """Base exception for theater stage ranking subsystems."""


class StalePolicyRevisionError(StageRankError):
    """Raised when an optimistic version check fails during policy update."""


class InvalidShowInputError(StageRankError):
    """Raised when candidate show records violate structural constraints."""


class CityQuotaIncompatibleError(StageRankError):
    """Raised when a new city's venue composition cannot carry the city policy quota."""

    def __init__(
        self,
        message: str,
        *,
        policy_id: str = "",
        missing_venue_types: tuple[str, ...] = (),
        capacity_shortfalls: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.policy_id = policy_id
        self.missing_venue_types = missing_venue_types
        self.capacity_shortfalls = capacity_shortfalls


def compute_digest(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json_file(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise InvalidShowInputError(f"Expected JSON object in {target}")
    return data


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target)
    return target


class StageLedgerDB:
    """SQLite WAL backing store for stage ranking policies and audit trails."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        finally:
            conn.close()

    def _bootstrap_schema(self) -> None:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS stage_policy_revisions (
                        policy_id TEXT NOT NULL,
                        version_id INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        operator_note TEXT NOT NULL DEFAULT '',
                        is_active INTEGER NOT NULL DEFAULT 0,
                        created_at INTEGER NOT NULL,
                        PRIMARY KEY (policy_id, version_id)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS stage_audit_events (
                        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        policy_id TEXT NOT NULL,
                        version_id INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        status_code TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        ranked_ids_json TEXT NOT NULL,
                        created_at INTEGER NOT NULL
                    );
                    """
                )
                revision_columns = {
                    str(row[1]) for row in conn.execute("PRAGMA table_info(stage_policy_revisions);").fetchall()
                }
                for column, ddl in (
                    ("origin_policy_id", "TEXT NOT NULL DEFAULT ''"),
                    ("origin_version_id", "INTEGER NOT NULL DEFAULT 0"),
                    ("origin_config_hash", "TEXT NOT NULL DEFAULT ''"),
                ):
                    if column not in revision_columns:
                        conn.execute(f"ALTER TABLE stage_policy_revisions ADD COLUMN {column} {ddl};")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def fetch_wal_mode(self) -> str:
        with self.connection() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
