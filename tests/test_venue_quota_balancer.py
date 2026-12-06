from __future__ import annotations

import unittest

from theater_stage_rank.curtain_decay_model import CurtainDecayModelService
from theater_stage_rank.genre_window_diversify import GenreWindowDiversifyService
from theater_stage_rank.show_feature_scorer import ShowCandidate, ShowFeatureScorerService
from theater_stage_rank.stage_policy_store.contracts import (
    CurtainDecayConfig,
    GenreWindowConfig,
    StagePolicySnapshot,
    VenueQuotaConfig,
)
from theater_stage_rank.ticket_cvr_calibrator import TicketCvrCalibratorService
from theater_stage_rank.venue_quota_balancer import VenueQuotaBalancerService


def _make_diversified_slots(venue_types: list[str], now_ts: int = 1733400000):
    scorer = ShowFeatureScorerService()
    cal = TicketCvrCalibratorService()
    decay = CurtainDecayModelService()
    div = GenreWindowDiversifyService()
    cands = [
        ShowCandidate.from_dict(
            {
                "show_id": f"s_{i}",
                "title": f"Show {i}",
                "genre": f"genre_{i % 3}",
                "venue_type": vt,
                "venue_id": f"v_{i}",
                "curtain_ts": now_ts + 7200 + i * 300,
                "remaining_seats": 20,
                "total_seats": 200,
                "exposure_pos": 1,
                "historical_cvr": 0.32 - i * 0.01,
                "cast_popularity": 0.8,
                "price_fit": 0.8,
                "venue_rating": 0.85,
                "distance_km": 2.0,
            }
        )
        for i, vt in enumerate(venue_types)
    ]
    decayed = decay.apply_curtain_decay(cal.calibrate_batch(scorer.score_candidates(cands)), now_ts=now_ts)
    return div.diversify_shows(decayed).ordered_slots


class TestVenueQuotaBalancer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = VenueQuotaBalancerService()

    def test_largest_remainder_conserves_exact_total_slots(self) -> None:
        # naive rounding of [0.333, 0.333, 0.334] for 10 slots loses or gains slots; Hamilton conserves sum == 10
        plan = self.svc.compute_quota_plan(
            total_slots=10,
            venue_shares={"grand_theatre": 1.0, "black_box_hub": 1.0, "musical_hall": 1.0},
        )
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocated_sum, 10)
        allocs = sorted(e.allocated_slots for e in plan.entries.values())
        self.assertEqual(allocs, [3, 3, 4])

    def test_unusual_fractional_shares_conserve_total_for_many_sizes(self) -> None:
        # across prime and odd slot counts conservation must always hold
        shares = {"grand_theatre": 0.35, "black_box_hub": 0.25, "musical_hall": 0.25, "chamber_stage": 0.15}
        for total in (1, 3, 7, 10, 13, 19, 37):
            plan = self.svc.compute_quota_plan(total_slots=total, venue_shares=shares)
            self.assertTrue(plan.conserved)
            self.assertEqual(plan.allocated_sum, total)

    def test_zero_total_slots_returns_zero_conserved_plan(self) -> None:
        plan = self.svc.compute_quota_plan(total_slots=0, venue_shares={"grand_theatre": 0.5, "musical_hall": 0.5})
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.allocated_sum, 0)

    def test_rebalance_enforces_venue_caps_and_backfills_shortfall(self) -> None:
        slots = _make_diversified_slots(
            ["grand_theatre", "grand_theatre", "grand_theatre", "grand_theatre", "black_box_hub", "musical_hall"]
        )
        policy = StagePolicySnapshot(
            policy_id="city_stage_main",
            version_id=1,
            config_hash="q1",
            feature_weights={"historical_cvr": 1.0},
            ips_propensity_floor=0.08,
            calibration_temperature=1.2,
            ood_entropy_ceiling=1.8,
            min_confidence_floor=0.14,
            curtain_decay=CurtainDecayConfig(18.0, 6.0, 0.4, 1),
            genre_window=GenreWindowConfig(4, 2, {}),
            venue_quota=VenueQuotaConfig(
                total_slots=5,
                venue_shares={"grand_theatre": 0.4, "black_box_hub": 0.2, "musical_hall": 0.2, "chamber_stage": 0.2},
            ),
        )
        res = self.svc.balance_ranking(slots, policy=policy, target_slots=5)
        self.assertEqual(len(res.final_slots), 5)
        self.assertGreaterEqual(res.overflow_backfilled, 1)
        self.assertEqual([s.rank_position for s in res.final_slots], [1, 2, 3, 4, 5])

    def test_rebalance_on_empty_slots_is_safe(self) -> None:
        res = self.svc.balance_ranking([], target_slots=5)
        self.assertEqual(res.final_slots, [])
        self.assertEqual(res.quota_plan.allocated_sum, 0)

    def test_quota_cache_invalidates_on_policy_hash_change(self) -> None:
        slots = _make_diversified_slots(["grand_theatre", "black_box_hub", "musical_hall"])
        p1 = StagePolicySnapshot(
            policy_id="city_stage_main",
            version_id=1,
            config_hash="qh1",
            feature_weights={"historical_cvr": 1.0},
            ips_propensity_floor=0.08,
            calibration_temperature=1.2,
            ood_entropy_ceiling=1.8,
            min_confidence_floor=0.14,
            curtain_decay=CurtainDecayConfig(18.0, 6.0, 0.4, 1),
            genre_window=GenreWindowConfig(4, 2, {}),
            venue_quota=VenueQuotaConfig(3, {"grand_theatre": 0.5, "black_box_hub": 0.5}),
        )
        p2 = StagePolicySnapshot(
            policy_id="city_stage_main",
            version_id=2,
            config_hash="qh2",
            feature_weights={"historical_cvr": 1.0},
            ips_propensity_floor=0.08,
            calibration_temperature=1.2,
            ood_entropy_ceiling=1.8,
            min_confidence_floor=0.14,
            curtain_decay=CurtainDecayConfig(18.0, 6.0, 0.4, 1),
            genre_window=GenreWindowConfig(4, 2, {}),
            venue_quota=VenueQuotaConfig(3, {"grand_theatre": 0.2, "black_box_hub": 0.8}),
        )
        self.svc.balance_ranking(slots, policy=p1, target_slots=3)
        self.svc.balance_ranking(slots, policy=p1, target_slots=3)
        self.assertEqual(self.svc.cache_invalidations, 1)
        self.svc.balance_ranking(slots, policy=p2, target_slots=3)
        self.assertEqual(self.svc.cache_invalidations, 2)


if __name__ == "__main__":
    unittest.main()
