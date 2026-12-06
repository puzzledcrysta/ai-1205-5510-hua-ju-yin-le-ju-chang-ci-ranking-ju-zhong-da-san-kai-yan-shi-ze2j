from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from theater_stage_rank import TheaterStagePipeline, default_sample_dir
from theater_stage_rank.core.stage_ledger import (
    CityQuotaIncompatibleError,
    InvalidShowInputError,
    StageLedgerDB,
    StalePolicyRevisionError,
    read_json_file,
)
from theater_stage_rank.stage_policy_store import StagePolicyStoreService
from theater_stage_rank.stage_policy_store.capacity import normalize_venue_capacity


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
            "venue_shares": {
                "grand_theatre": 0.35,
                "black_box_hub": 0.25,
                "musical_hall": 0.25,
                "chamber_stage": 0.15,
            },
        },
    }


# Hamilton allocation of the default 10-slot quota.
_FULL_CAPACITY = {"grand_theatre": 4, "black_box_hub": 3, "musical_hall": 2, "chamber_stage": 1}


class TestMultiCityPolicyLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = StageLedgerDB(self.root / "stage.db")
        self.store = StagePolicyStoreService(self.db, self.root / "snapshot.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # ----------------------------------------------------------- capacity gate

    def test_capable_city_inherits_source_policy_and_pins_version(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        snap, decision = self.store.provision_city_policy(
            city_policy_id="city_stage_beijing",
            city_venue_capacity=_FULL_CAPACITY,
            source_policy_id="city_stage_main",
        )
        self.assertTrue(decision.compatible)
        self.assertEqual(decision.reason, "city_capacity_carries_source_quota")
        self.assertEqual(snap.policy_id, "city_stage_beijing")
        self.assertEqual(snap.version_id, 1)
        self.assertEqual(snap.origin_policy_id, "city_stage_main")
        self.assertEqual(snap.origin_version_id, 1)
        source = self.store.current_policy("city_stage_main")
        self.assertEqual(snap.origin_config_hash, source.config_hash)
        self.assertTrue(snap.inherited_from_other_city)

    def test_incapable_city_is_blocked_instead_of_mismatched_ratio(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        with self.assertRaises(CityQuotaIncompatibleError) as ctx:
            self.store.provision_city_policy(
                city_policy_id="city_stage_small",
                city_venue_capacity={"grand_theatre": 10},
                source_policy_id="city_stage_main",
            )
        self.assertEqual(ctx.exception.policy_id, "city_stage_small")
        self.assertIn("black_box_hub", ctx.exception.missing_venue_types)
        # No half-written city revision should remain behind the block.
        self.assertIsNone(self.store.try_current_policy("city_stage_small"))
        self.assertEqual(self.store.revision_history("city_stage_small"), [])

    def test_shortfall_city_is_blocked_even_when_every_type_present(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        decision = self.store.evaluate_city_capacity(
            city_policy_id="city_stage_short",
            city_venue_capacity={"grand_theatre": 3, "black_box_hub": 3, "musical_hall": 1, "chamber_stage": 1},
        )
        self.assertFalse(decision.compatible)
        self.assertEqual(decision.reason, "insufficient_venue_capacity")
        self.assertEqual(decision.capacity_shortfalls, ("grand_theatre", "musical_hall"))

    def test_inherited_city_snapshot_reads_back_effective_version(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        snap, _ = self.store.provision_city_policy(
            city_policy_id="city_stage_hangzhou",
            city_venue_capacity={"venues": ["grand_theatre"] * 4 + ["black_box_hub"] * 3 + ["musical_hall"] * 2 + ["chamber_stage"]},
        )
        readback = self.store.read_back_snapshot("city_stage_hangzhou")
        self.assertEqual(readback["config_hash"], snap.config_hash)
        self.assertEqual(readback["version_id"], snap.version_id)
        self.assertEqual(readback["origin_policy_id"], "city_stage_main")
        path = self.store.snapshot_path_for("city_stage_hangzhou")
        self.assertTrue(path.is_file())
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["config_hash"], snap.config_hash)

    def test_main_city_revision_after_go_live_does_not_bleed_into_new_city(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        city, _ = self.store.provision_city_policy(
            city_policy_id="city_stage_suzhou",
            city_venue_capacity=_FULL_CAPACITY,
        )
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.9}, expected_version=1)
        current_city = self.store.current_policy("city_stage_suzhou")
        self.assertEqual(current_city.config_hash, city.config_hash)
        self.assertEqual(current_city.origin_version_id, 1)
        self.assertEqual(current_city.origin_config_hash, city.origin_config_hash)
        self.assertEqual(current_city.calibration_temperature, city.calibration_temperature)

    def test_city_policy_updates_advance_independently_of_main(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.provision_city_policy("city_stage_beijing", _FULL_CAPACITY)
        self.store.update_policy("city_stage_beijing", {"calibration_temperature": 1.4}, expected_version=1)
        bj = self.store.current_policy("city_stage_beijing")
        main = self.store.current_policy("city_stage_main")
        self.assertEqual(bj.version_id, 2)
        self.assertEqual(main.version_id, 1)
        self.assertNotEqual(bj.config_hash, main.config_hash)

    def test_normalizes_alternate_capacity_shapes(self) -> None:
        mapping = normalize_venue_capacity({"grand_theatre": ["v1", "v2"], "musical_hall": 2})
        self.assertEqual(mapping, {"grand_theatre": 2, "musical_hall": 2})
        sequence = normalize_venue_capacity(
            [{"venue_type": "grand_theatre", "capacity": 3}, {"venue_type": "musical_hall", "slots": 2}]
        )
        self.assertEqual(sequence, {"grand_theatre": 3, "musical_hall": 2})
        with self.assertRaises(InvalidShowInputError):
            normalize_venue_capacity(None)

    # ------------------------------------------------ rollback continuation

    def test_rollback_then_republish_continues_active_version_and_drops_discarded_changes(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.update_policy(
            "city_stage_main",
            {"calibration_temperature": 1.55, "genre_window": {"window_size": 3, "max_per_genre_in_window": 1}},
            expected_version=1,
        )
        rolled = self.store.rollback_policy("city_stage_main", target_version=1, expected_active_version=2)
        self.assertEqual(rolled.version_id, 1)
        self.assertEqual(rolled.calibration_temperature, 1.25)
        self.assertEqual(rolled.genre_window.window_size, 4)

        resupplied = self.store.update_policy(
            "city_stage_main", {"calibration_temperature": 1.7}, expected_version=1
        )
        self.assertEqual(resupplied.version_id, 3)
        self.assertEqual(resupplied.calibration_temperature, 1.7)
        # Discarded v2 genre window must not come back through the re-publish.
        self.assertEqual(resupplied.genre_window.window_size, 4)
        history = self.store.revision_history("city_stage_main")
        self.assertEqual([h.version_id for h in history], [1, 2, 3])
        self.assertTrue(history[-1].is_active)

    def test_revision_hash_is_deterministic_across_restarts(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.55}, expected_version=1)
        restarted = StagePolicyStoreService(self.db, self.root / "snapshot.json")
        again = restarted.current_policy("city_stage_main")
        self.assertEqual(again.version_id, 2)
        self.assertEqual(again.config_hash, self.store.current_policy("city_stage_main").config_hash)

    def test_stale_publish_after_rollback_rejected(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.55}, expected_version=1)
        self.store.update_policy("city_stage_main", {"calibration_temperature": 1.7}, expected_version=2)
        self.store.rollback_policy("city_stage_main", target_version=1, expected_active_version=3)
        with self.assertRaises(StalePolicyRevisionError):
            self.store.update_policy("city_stage_main", {"calibration_temperature": 1.2}, expected_version=2)
        # expected_version == active(1) is permitted and continues from active.
        snap = self.store.update_policy("city_stage_main", {"calibration_temperature": 1.2}, expected_version=1)
        self.assertEqual(snap.version_id, 4)
        self.assertEqual(snap.calibration_temperature, 1.2)

    # ---------------------------------------------------- concurrent isolation

    def test_concurrent_city_and_main_updates_do_not_cross_version_or_origin(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.provision_city_policy("city_stage_beijing", _FULL_CAPACITY)
        errors: list[Exception] = []

        def bump_main() -> None:
            try:
                self.store.update_policy("city_stage_main", {"calibration_temperature": 1.61}, expected_version=1)
            except Exception as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        def bump_city() -> None:
            try:
                self.store.update_policy("city_stage_beijing", {"calibration_temperature": 1.31}, expected_version=1)
            except Exception as exc:  # pragma: no cover - failure capture
                errors.append(exc)

        threads = [threading.Thread(target=bump_main), threading.Thread(target=bump_city)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])
        bj = self.store.current_policy("city_stage_beijing")
        main = self.store.current_policy("city_stage_main")
        self.assertEqual(bj.version_id, 2)
        self.assertEqual(main.version_id, 2)
        self.assertEqual(bj.policy_id, "city_stage_beijing")
        self.assertEqual(main.policy_id, "city_stage_main")
        self.assertEqual(bj.origin_policy_id, "city_stage_main")
        self.assertEqual(bj.origin_version_id, 1)
        self.assertEqual(bj.origin_config_hash, self.store.revision_history("city_stage_main")[0].config_hash)
        self.assertEqual(self.store.read_back_snapshot("city_stage_beijing")["policy_id"], "city_stage_beijing")
        self.assertEqual(self.store.read_back_snapshot("city_stage_main")["policy_id"], "city_stage_main")

    def test_two_city_snapshot_paths_are_distinct(self) -> None:
        self.store.bootstrap_from_dict(_base_policy())
        self.store.provision_city_policy("city_stage_beijing", _FULL_CAPACITY)
        self.store.provision_city_policy("city_stage_guangzhou", _FULL_CAPACITY)
        main_path = self.store.snapshot_path_for("city_stage_main")
        bj_path = self.store.snapshot_path_for("city_stage_beijing")
        gz_path = self.store.snapshot_path_for("city_stage_guangzhou")
        self.assertNotEqual(bj_path, gz_path)
        self.assertNotEqual(bj_path, main_path)
        self.assertEqual(self.store.read_back_snapshot("city_stage_beijing")["policy_id"], "city_stage_beijing")
        self.assertEqual(self.store.read_back_snapshot("city_stage_guangzhou")["policy_id"], "city_stage_guangzhou")


class TestMultiCityPipelineGoLive(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pipeline = TheaterStagePipeline(self.root / "pipeline.db", self.root / "snapshot.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rank_pool_inherits_main_for_capable_city(self) -> None:
        pool = read_json_file(default_sample_dir() / "stage_shows_pool.json")
        out = self.pipeline.rank_pool(
            dict(pool, city_venue_capacity=_FULL_CAPACITY), policy_id="city_stage_beijing"
        )
        self.assertEqual(out["policy_id"], "city_stage_beijing")
        self.assertEqual(out["version_id"], 1)
        self.assertEqual(out["origin_policy_id"], "city_stage_main")
        self.assertEqual(out["origin_version_id"], 1)
        self.assertTrue(out["inherited_from_other_city"])
        self.assertTrue(out["capacity_decision"]["compatible"])

    def test_rank_pool_blocks_incapable_city(self) -> None:
        pool = read_json_file(default_sample_dir() / "stage_shows_pool.json")
        with self.assertRaises(CityQuotaIncompatibleError):
            self.pipeline.rank_pool(dict(pool, city_venue_capacity={"grand_theatre": 2}), policy_id="city_stage_low")
        self.assertIsNone(self.pipeline.policy_store.try_current_policy("city_stage_low"))

    def test_rank_pool_without_city_or_capacity_is_rejected(self) -> None:
        pool = read_json_file(default_sample_dir() / "stage_shows_pool.json")
        with self.assertRaises(CityQuotaIncompatibleError):
            self.pipeline.rank_pool(pool, policy_id="city_stage_unknown")


if __name__ == "__main__":
    unittest.main()
