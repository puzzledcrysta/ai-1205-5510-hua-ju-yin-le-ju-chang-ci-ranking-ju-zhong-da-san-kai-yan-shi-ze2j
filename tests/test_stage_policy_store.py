from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from theater_stage_rank.core.stage_ledger import (
    InvalidShowInputError,
    StageLedgerDB,
    StalePolicyRevisionError,
)
from theater_stage_rank.stage_policy_store import StagePolicyStoreService


def _base_policy() -> dict[str, object]:
    return {
        "policy_id": "city_stage_main",
        "feature_weights": {"historical_cvr": 1.35, "cast_popularity": 0.65},
        "ips_propensity_floor": 0.08,
        "calibration_temperature": 1.25,
        "ood_entropy_ceiling": 1.85,
        "min_confidence_floor": 0.14,
        "curtain_decay": {
            "half_life_hours": 18.0,
            "urgent_window_hours": 6.0,
            "urgent_boost": 0.42,
            "min_remaining_seats": 1,
        },
        "genre_window": {
            "window_size": 4,
            "max_per_genre_in_window": 2,
            "rule_priorities": {"sold_out_veto": 100, "curtain_urgent_lock": 80},
        },
        "venue_quota": {
            "total_slots": 10,
            "venue_shares": {"grand_theatre": 0.5, "musical_hall": 0.5},
        },
    }


class TestStagePolicyStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = StageLedgerDB(root / "stage.db")
        self.snapshot_path = root / "snapshot.json"
        self.store = StagePolicyStoreService(self.db, self.snapshot_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sqlite_wal_mode_enabled_and_atomic_snapshot_written(self) -> None:
        self.assertEqual(self.db.fetch_wal_mode(), "wal")
        snap = self.store.bootstrap_from_dict(_base_policy())
        self.assertEqual(snap.version_id, 1)
        self.assertTrue(self.snapshot_path.is_file())
        disk = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["config_hash"], snap.config_hash)

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.4}, expected_version=1)
        with self.assertRaises(StalePolicyRevisionError):
            self.store.update_policy("city_stage_main", {"calibration_temperature": 1.8}, expected_version=1)

    def test_update_and_rollback_change_active_hash_and_notify_listeners(self) -> None:
        observed: list[tuple[int, str]] = []
        self.store.register_listener(lambda snap: observed.append((snap.version_id, snap.config_hash)))
        v1 = self.store.bootstrap_from_dict(_base_policy())
        v2 = self.store.update_policy("city_stage_main", {"calibration_temperature": 1.55}, expected_version=1)
        self.assertNotEqual(v1.config_hash, v2.config_hash)
        rolled = self.store.rollback_policy("city_stage_main", target_version=1, expected_active_version=2)
        self.assertEqual(rolled.version_id, 1)
        self.assertEqual(rolled.config_hash, v1.config_hash)
        self.assertEqual(len(observed), 3)

    def test_invalid_temperature_or_empty_weights_rejected(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        with self.assertRaises(InvalidShowInputError):
            self.store.update_policy("city_stage_main", {"calibration_temperature": -0.5}, expected_version=1)
        with self.assertRaises(InvalidShowInputError):
            self.store.update_policy("city_stage_main", {"feature_weights": {}}, expected_version=1)

    def test_revision_history_tracks_active_flag_accurately(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.6}, expected_version=1)
        history = self.store.revision_history("city_stage_main")
        self.assertEqual([h.version_id for h in history], [1, 2])
        self.assertFalse(history[0].is_active)
        self.assertTrue(history[1].is_active)

    def test_bootstrap_is_idempotent_across_restarts(self) -> None:
        v1 = self.store.bootstrap_from_dict(_base_policy())
        v2 = self.store.update_policy("city_stage_main", {"calibration_temperature": 1.75}, expected_version=1)
        restarted = StagePolicyStoreService(self.db, self.snapshot_path)
        again = restarted.bootstrap_from_dict(_base_policy())
        self.assertEqual(again.version_id, v2.version_id)
        self.assertEqual(again.config_hash, v2.config_hash)
        self.assertNotEqual(again.config_hash, v1.config_hash)


if __name__ == "__main__":
    unittest.main()
