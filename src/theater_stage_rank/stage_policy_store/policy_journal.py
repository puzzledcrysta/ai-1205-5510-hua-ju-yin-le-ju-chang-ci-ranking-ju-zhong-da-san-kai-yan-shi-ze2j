from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from theater_stage_rank.core.stage_ledger import (
    InvalidShowInputError,
    StageLedgerDB,
    StalePolicyRevisionError,
    atomic_write_json,
    compute_digest,
)
from theater_stage_rank.stage_policy_store.contracts import (
    CurtainDecayConfig,
    GenreWindowConfig,
    PolicyRevisionMeta,
    StagePolicySnapshot,
    VenueQuotaConfig,
)


class StagePolicyJournal:
    """Versioned stage ranking policy store backed by SQLite WAL and atomic JSON snapshots."""

    def __init__(self, db: StageLedgerDB, snapshot_path: Path | str) -> None:
        self.db = db
        self.snapshot_path = Path(snapshot_path)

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
    def build_snapshot(canonical: dict[str, Any], config_hash: str) -> StagePolicySnapshot:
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
        )

    def seed_if_empty(self, raw_policy: dict[str, Any], note: str = "initial_seed") -> StagePolicySnapshot:
        policy_id = str(raw_policy.get("policy_id", "city_stage_main"))
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT payload_json, config_hash FROM stage_policy_revisions WHERE policy_id = ? AND is_active = 1",
                (policy_id,),
            ).fetchone()
            if row is not None:
                payload = json.loads(row["payload_json"])
                return self.build_snapshot(payload, str(row["config_hash"]))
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
        now_val = int(time.time()) if timestamp_ts is None else int(timestamp_ts)
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_row = conn.execute(
                    """
                    SELECT version_id, payload_json
                    FROM stage_policy_revisions
                    WHERE policy_id = ?
                    ORDER BY version_id DESC
                    LIMIT 1
                    """,
                    (policy_id,),
                ).fetchone()
                current_version = int(cur_row["version_id"]) if cur_row is not None else 0
                if current_version != expected_version:
                    raise StalePolicyRevisionError(
                        f"Expected version {expected_version} for {policy_id}, found {current_version}"
                    )
                base_payload: dict[str, Any] = json.loads(cur_row["payload_json"]) if cur_row else {}
                merged = dict(base_payload)
                merged.update(raw_updates)
                next_version = current_version + 1
                canonical = self.canonicalize_body(merged, policy_id=policy_id, version_id=next_version)
                hash_material = dict(canonical)
                hash_material.pop("version_id", None)
                config_hash = compute_digest({"version_id": next_version, **hash_material})
                conn.execute(
                    "UPDATE stage_policy_revisions SET is_active = 0 WHERE policy_id = ?",
                    (policy_id,),
                )
                conn.execute(
                    """
                    INSERT INTO stage_policy_revisions (
                        policy_id, version_id, config_hash, payload_json,
                        operator_note, is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        policy_id,
                        next_version,
                        config_hash,
                        json.dumps(canonical, sort_keys=True, ensure_ascii=False),
                        operator_note,
                        now_val,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        snapshot = self.build_snapshot(canonical, config_hash)
        atomic_write_json(
            self.snapshot_path,
            {
                "config_hash": config_hash,
                **snapshot.to_payload(),
            },
        )
        return snapshot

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
                canonical = json.loads(target_row["payload_json"])
                config_hash = str(target_row["config_hash"])
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        snapshot = self.build_snapshot(canonical, config_hash)
        atomic_write_json(self.snapshot_path, {"config_hash": config_hash, **snapshot.to_payload()})
        return snapshot

    def fetch_active(self, policy_id: str) -> StagePolicySnapshot:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT payload_json, config_hash FROM stage_policy_revisions WHERE policy_id = ? AND is_active = 1",
                (policy_id,),
            ).fetchone()
        if row is None:
            raise InvalidShowInputError(f"No active policy for {policy_id}")
        return self.build_snapshot(json.loads(row["payload_json"]), str(row["config_hash"]))

    def list_revisions(self, policy_id: str) -> list[PolicyRevisionMeta]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT policy_id, version_id, config_hash, operator_note, is_active, created_at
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
            )
            for row in rows
        ]
