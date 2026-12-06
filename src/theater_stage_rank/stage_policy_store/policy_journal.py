from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:  # pragma: no cover - fcntl is available on the supported Linux runtime
    import fcntl
except ImportError:  # pragma: no cover - graceful fallback for non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

from theater_stage_rank.core.stage_ledger import (
    CityQuotaIncompatibleError,
    InvalidShowInputError,
    StageLedgerDB,
    StalePolicyRevisionError,
    atomic_write_json,
    compute_digest,
)
from theater_stage_rank.stage_policy_store.capacity import evaluate_city_capacity
from theater_stage_rank.stage_policy_store.contracts import (
    CityCapacityDecision,
    CurtainDecayConfig,
    GenreWindowConfig,
    PolicyRevisionMeta,
    StagePolicySnapshot,
    VenueQuotaConfig,
)

DEFAULT_MAIN_POLICY_ID = "city_stage_main"


@contextmanager
def _exclusive_file_lock(path: Path) -> Iterator[None]:
    """Serialize snapshot publication so a city never overwrites a newer active snapshot."""

    if fcntl is None:  # pragma: no cover - non-POSIX hosts simply skip cross-process locking
        yield
        return
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _safe_policy_slug(policy_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", policy_id).strip("._") or "policy"


class StagePolicyJournal:
    """Versioned stage ranking policy store backed by SQLite WAL and atomic JSON snapshots."""

    def __init__(
        self,
        db: StageLedgerDB,
        snapshot_path: Path | str,
        main_policy_id: str = DEFAULT_MAIN_POLICY_ID,
    ) -> None:
        self.db = db
        self.snapshot_path = Path(snapshot_path)
        self.main_policy_id = main_policy_id

    # ------------------------------------------------------------------ helpers

    def snapshot_path_for(self, policy_id: str) -> Path:
        """Return the per-city snapshot path.

        The primary/main city keeps the configured snapshot path for backwards
        compatibility; every other city gets its own sibling file so concurrent
        multi-city revisions never overwrite each other's read-back artifact.
        """

        if policy_id == self.main_policy_id:
            return self.snapshot_path
        return self.snapshot_path.with_name(
            f"{self.snapshot_path.stem}.{_safe_policy_slug(policy_id)}{self.snapshot_path.suffix}"
        )

    @staticmethod
    def canonicalize_body(raw: dict[str, Any], policy_id: str, version_id: int) -> dict[str, Any]:
        weights_raw = raw.get("feature_weights", {})
        if not isinstance(weights_raw, dict) or not weights_raw:
            raise InvalidShowInputError("feature_weights must be a non-empty mapping")
        weights = {str(k): float(v) for k, v in weights_raw.items()}
        temp = float(raw.get("calibration_temperature", 1.0))
        if temp <= 0.0:
            raise InvalidShowInputError("calibration_temperature must be strictly positive")
        floor = float(raw.get("ips_propensity_floor", 0.08))
        if not (0.0 < floor <= 1.0):
            raise InvalidShowInputError("ips_propensity_floor must lie in (0, 1]")
        curtain = CurtainDecayConfig.from_dict(dict(raw.get("curtain_decay", {})))
        genre_win = GenreWindowConfig.from_dict(dict(raw.get("genre_window", {})))
        venue_q = VenueQuotaConfig.from_dict(dict(raw.get("venue_quota", {})))
        return {
            "policy_id": policy_id,
            "version_id": version_id,
            "feature_weights": dict(sorted(weights.items())),
            "ips_propensity_floor": floor,
            "calibration_temperature": temp,
            "ood_entropy_ceiling": max(0.05, float(raw.get("ood_entropy_ceiling", 1.85))),
            "min_confidence_floor": min(0.95, max(0.01, float(raw.get("min_confidence_floor", 0.14)))),
            "curtain_decay": curtain.to_dict(),
            "genre_window": genre_win.to_dict(),
            "venue_quota": venue_q.to_dict(),
        }

    @staticmethod
    def build_snapshot(
        canonical: dict[str, Any],
        config_hash: str,
        origin_policy_id: str = "",
        origin_version_id: int = 0,
        origin_config_hash: str = "",
    ) -> StagePolicySnapshot:
        return StagePolicySnapshot(
            policy_id=str(canonical["policy_id"]),
            version_id=int(canonical["version_id"]),
            config_hash=config_hash,
            feature_weights={str(k): float(v) for k, v in canonical["feature_weights"].items()},
            ips_propensity_floor=float(canonical["ips_propensity_floor"]),
            calibration_temperature=float(canonical["calibration_temperature"]),
            ood_entropy_ceiling=float(canonical["ood_entropy_ceiling"]),
            min_confidence_floor=float(canonical["min_confidence_floor"]),
            curtain_decay=CurtainDecayConfig.from_dict(canonical["curtain_decay"]),
            genre_window=GenreWindowConfig.from_dict(canonical["genre_window"]),
            venue_quota=VenueQuotaConfig.from_dict(canonical["venue_quota"]),
            origin_policy_id=origin_policy_id,
            origin_version_id=int(origin_version_id),
            origin_config_hash=origin_config_hash,
        )

    @staticmethod
    def _compute_config_hash(canonical: dict[str, Any], origin_policy_id: str, origin_version_id: int, origin_config_hash: str) -> str:
        material: dict[str, Any] = {"version_id": canonical["version_id"]}
        for key, value in canonical.items():
            if key != "version_id":
                material[key] = value
        if origin_policy_id:
            material["origin_policy_id"] = origin_policy_id
            material["origin_version_id"] = int(origin_version_id)
            material["origin_config_hash"] = origin_config_hash
        return compute_digest(material)

    def write_active_snapshot(self, policy_id: str) -> StagePolicySnapshot:
        """Publish the currently active revision for ``policy_id`` to its atomic JSON file.

        The active row is re-read under an exclusive file lock so that concurrent
        city writers can never leave a snapshot older than the database state.
        """

        target = self.snapshot_path_for(policy_id)
        with _exclusive_file_lock(target):
            snapshot = self.fetch_active(policy_id)
            atomic_write_json(target, {"config_hash": snapshot.config_hash, **snapshot.to_payload()})
        return snapshot

    @staticmethod
    def _row_to_snapshot(row: Any) -> StagePolicySnapshot:
        payload = json.loads(row["payload_json"])
        return StagePolicyJournal.build_snapshot(
            payload,
            str(row["config_hash"]),
            str(row["origin_policy_id"]),
            int(row["origin_version_id"]),
            str(row["origin_config_hash"]),
        )

    # -------------------------------------------------------------- public API

    def seed_if_empty(self, raw_policy: dict[str, Any], note: str = "initial_seed") -> StagePolicySnapshot:
        policy_id = str(raw_policy.get("policy_id", self.main_policy_id))
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT payload_json, config_hash, origin_policy_id, origin_version_id, origin_config_hash
                FROM stage_policy_revisions WHERE policy_id = ? AND is_active = 1
                """,
                (policy_id,),
            ).fetchone()
            if row is not None:
                return self._row_to_snapshot(row)
        return self.publish_revision(
            policy_id=policy_id,
            raw_updates=raw_policy,
            expected_version=0,
            operator_note=note,
        )

    def publish_revision(
        self,
        policy_id: str,
        raw_updates: dict[str, Any],
        expected_version: int,
        operator_note: str = "",
        timestamp_ts: int | None = None,
    ) -> StagePolicySnapshot:
        """Publish a new revision by continuing from the *currently active* revision.

        Version numbers stay monotonic (``latest + 1``) while the payload base is
        always the active revision, so changes that were explicitly rolled away
        are never resurrected by a follow-up publish. An interrupted transaction
        rolls back and keeps the previous active revision untouched.
        """

        now_val = int(time.time()) if timestamp_ts is None else int(timestamp_ts)
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                active_row = conn.execute(
                    """
                    SELECT version_id, payload_json, origin_policy_id, origin_version_id, origin_config_hash
                    FROM stage_policy_revisions
                    WHERE policy_id = ? AND is_active = 1
                    """,
                    (policy_id,),
                ).fetchone()
                latest_row = conn.execute(
                    """
                    SELECT version_id, payload_json, origin_policy_id, origin_version_id, origin_config_hash
                    FROM stage_policy_revisions
                    WHERE policy_id = ?
                    ORDER BY version_id DESC
                    LIMIT 1
                    """,
                    (policy_id,),
                ).fetchone()
                active_version = int(active_row["version_id"]) if active_row is not None else 0
                latest_version = int(latest_row["version_id"]) if latest_row is not None else 0
                if expected_version not in (active_version, latest_version):
                    raise StalePolicyRevisionError(
                        f"Expected version {expected_version} for {policy_id}, "
                        f"active={active_version}, latest={latest_version}"
                    )
                base_row = active_row if active_row is not None else latest_row
                if base_row is None:
                    if expected_version != 0:
                        raise InvalidShowInputError(f"No active or historical policy for {policy_id}")
                    base_payload: dict[str, Any] = {}
                    origin_policy_id, origin_version_id, origin_config_hash = "", 0, ""
                else:
                    base_payload = json.loads(base_row["payload_json"])
                    origin_policy_id = str(base_row["origin_policy_id"])
                    origin_version_id = int(base_row["origin_version_id"])
                    origin_config_hash = str(base_row["origin_config_hash"])
                merged = dict(base_payload)
                merged.pop("version_id", None)
                merged.update(raw_updates)
                next_version = latest_version + 1
                canonical = self.canonicalize_body(merged, policy_id=policy_id, version_id=next_version)
                config_hash = self._compute_config_hash(
                    canonical, origin_policy_id, origin_version_id, origin_config_hash
                )
                conn.execute(
                    "UPDATE stage_policy_revisions SET is_active = 0 WHERE policy_id = ?",
                    (policy_id,),
                )
                conn.execute(
                    """
                    INSERT INTO stage_policy_revisions (
                        policy_id, version_id, config_hash, payload_json,
                        operator_note, is_active, created_at,
                        origin_policy_id, origin_version_id, origin_config_hash
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        policy_id,
                        next_version,
                        config_hash,
                        json.dumps(canonical, sort_keys=True, ensure_ascii=False),
                        operator_note,
                        now_val,
                        origin_policy_id,
                        origin_version_id,
                        origin_config_hash,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return self.write_active_snapshot(policy_id)

    def provision_inherited_city(
        self,
        city_policy_id: str,
        source_policy_id: str,
        city_venue_capacity: Any,
        expected_version: int = 0,
        operator_note: str = "inherit_source_policy",
        timestamp_ts: int | None = None,
    ) -> tuple[StagePolicySnapshot, CityCapacityDecision]:
        """Open sales for a new city by pinning the source city's active policy.

        The source revision is read inside the same ``BEGIN IMMEDIATE`` transaction
        that writes the new city row, so a concurrent source publish/rollback can
        never change the version or hash the new city inherits. The city's theatre
        composition must first be able to carry the source quota allocation,
        otherwise go-live is blocked with ``CityQuotaIncompatibleError``.
        """

        if city_policy_id == source_policy_id:
            raise InvalidShowInputError("A city policy cannot inherit from itself")
        now_val = int(time.time()) if timestamp_ts is None else int(timestamp_ts)
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                city_row = conn.execute(
                    """
                    SELECT version_id, payload_json, config_hash,
                           origin_policy_id, origin_version_id, origin_config_hash
                    FROM stage_policy_revisions
                    WHERE policy_id = ? AND is_active = 1
                    """,
                    (city_policy_id,),
                ).fetchone()
                city_version = int(city_row["version_id"]) if city_row is not None else 0
                if city_version != int(expected_version):
                    raise StalePolicyRevisionError(
                        f"City {city_policy_id} active version is {city_version}, expected {expected_version}"
                    )
                if city_row is not None:
                    raise StalePolicyRevisionError(f"City {city_policy_id} already has an active policy")

                source_row = conn.execute(
                    """
                    SELECT payload_json, config_hash
                    FROM stage_policy_revisions
                    WHERE policy_id = ? AND is_active = 1
                    """,
                    (source_policy_id,),
                ).fetchone()
                if source_row is None:
                    raise InvalidShowInputError(f"Source policy {source_policy_id} has no active revision")
                source_payload = json.loads(source_row["payload_json"])
                source_snapshot = self.build_snapshot(source_payload, str(source_row["config_hash"]))
                decision = evaluate_city_capacity(
                    city_policy_id=city_policy_id,
                    source_snapshot=source_snapshot,
                    city_venue_capacity=city_venue_capacity,
                )
                if not decision.compatible:
                    raise CityQuotaIncompatibleError(
                        f"City {city_policy_id} cannot carry the venue quota of "
                        f"{source_policy_id} v{source_snapshot.version_id}: {decision.reason}",
                        policy_id=city_policy_id,
                        missing_venue_types=decision.missing_venue_types,
                        capacity_shortfalls=decision.capacity_shortfalls,
                    ) from None

                inherited_body = dict(source_payload)
                inherited_body.pop("version_id", None)
                canonical = self.canonicalize_body(
                    inherited_body, policy_id=city_policy_id, version_id=1
                )
                origin_policy_id = source_snapshot.policy_id
                origin_version_id = source_snapshot.version_id
                origin_config_hash = source_snapshot.config_hash
                config_hash = self._compute_config_hash(
                    canonical, origin_policy_id, origin_version_id, origin_config_hash
                )
                conn.execute(
                    "UPDATE stage_policy_revisions SET is_active = 0 WHERE policy_id = ?",
                    (city_policy_id,),
                )
                conn.execute(
                    """
                    INSERT INTO stage_policy_revisions (
                        policy_id, version_id, config_hash, payload_json,
                        operator_note, is_active, created_at,
                        origin_policy_id, origin_version_id, origin_config_hash
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        city_policy_id,
                        1,
                        config_hash,
                        json.dumps(canonical, sort_keys=True, ensure_ascii=False),
                        operator_note,
                        now_val,
                        origin_policy_id,
                        origin_version_id,
                        origin_config_hash,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        snapshot = self.write_active_snapshot(city_policy_id)
        return snapshot, decision

    def activate_version(self, policy_id: str, target_version: int, expected_active_version: int) -> StagePolicySnapshot:
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                active_row = conn.execute(
                    "SELECT version_id FROM stage_policy_revisions WHERE policy_id = ? AND is_active = 1",
                    (policy_id,),
                ).fetchone()
                active_ver = int(active_row["version_id"]) if active_row is not None else 0
                if active_ver != expected_active_version:
                    raise StalePolicyRevisionError(
                        f"Active version mismatch: expected {expected_active_version}, got {active_ver}"
                    )
                target_row = conn.execute(
                    "SELECT payload_json, config_hash FROM stage_policy_revisions WHERE policy_id = ? AND version_id = ?",
                    (policy_id, target_version),
                ).fetchone()
                if target_row is None:
                    raise InvalidShowInputError(f"Policy {policy_id} v{target_version} does not exist")
                conn.execute(
                    "UPDATE stage_policy_revisions SET is_active = 0 WHERE policy_id = ?",
                    (policy_id,),
                )
                conn.execute(
                    "UPDATE stage_policy_revisions SET is_active = 1 WHERE policy_id = ? AND version_id = ?",
                    (policy_id, target_version),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return self.write_active_snapshot(policy_id)

    def try_fetch_active(self, policy_id: str) -> StagePolicySnapshot | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT payload_json, config_hash, origin_policy_id, origin_version_id, origin_config_hash
                FROM stage_policy_revisions WHERE policy_id = ? AND is_active = 1
                """,
                (policy_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_snapshot(row)

    def fetch_active(self, policy_id: str) -> StagePolicySnapshot:
        snapshot = self.try_fetch_active(policy_id)
        if snapshot is None:
            raise InvalidShowInputError(f"No active policy for {policy_id}")
        return snapshot

    def read_snapshot_file(self, policy_id: str) -> dict[str, Any] | None:
        path = self.snapshot_path_for(policy_id)
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None

    def list_revisions(self, policy_id: str) -> list[PolicyRevisionMeta]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT policy_id, version_id, config_hash, operator_note, is_active, created_at,
                       origin_policy_id, origin_version_id, origin_config_hash
                FROM stage_policy_revisions
                WHERE policy_id = ?
                ORDER BY version_id ASC
                """,
                (policy_id,),
            ).fetchall()
        return [
            PolicyRevisionMeta(
                policy_id=str(row["policy_id"]),
                version_id=int(row["version_id"]),
                config_hash=str(row["config_hash"]),
                operator_note=str(row["operator_note"]),
                is_active=bool(row["is_active"]),
                created_at=int(row["created_at"]),
                origin_policy_id=str(row["origin_policy_id"]),
                origin_version_id=int(row["origin_version_id"]),
                origin_config_hash=str(row["origin_config_hash"]),
            )
            for row in rows
        ]
