from __future__ import annotations

import unittest

from theater_stage_rank.curtain_decay_model import CurtainDecayModelService, StageTimeWindow
from theater_stage_rank.show_feature_scorer import ShowCandidate, ShowFeatureScorerService
from theater_stage_rank.stage_policy_store.contracts import (
    CurtainDecayConfig,
    GenreWindowConfig,
    StagePolicySnapshot,
    VenueQuotaConfig,
)
from theater_stage_rank.ticket_cvr_calibrator import TicketCvrCalibratorService


def _build_calibrated(show_id: str, curtain_ts: int, remaining_seats: int = 20):
    scorer = ShowFeatureScorerService()
    cal = TicketCvrCalibratorService()
    cand = ShowCandidate.from_dict(
        {
            "show_id": show_id,
            "title": show_id,
            "genre": "drama",
            "venue_type": "grand_theatre",
            "venue_id": "v_1",
            "curtain_ts": curtain_ts,
            "remaining_seats": remaining_seats,
            "total_seats": 300,
            "exposure_pos": 2,
            "historical_cvr": 0.25,
            "cast_popularity": 0.80,
            "price_fit": 0.80,
            "venue_rating": 0.90,
            "distance_km": 2.0,
        }
    )
    return cal.calibrate_batch(scorer.score_candidates([cand]))[0]


class TestCurtainDecayModel(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CurtainDecayModelService()
        self.now_ts = 1733400000

    def test_half_open_curtain_boundary_excludes_exact_now_ts(self) -> None:
        # exact curtain_ts == now_ts is excluded under half-open (now_ts, curtain_ts) eligibility
        exact_now = _build_calibrated("exact", curtain_ts=self.now_ts)
        one_sec_past = _build_calibrated("past", curtain_ts=self.now_ts - 1)
        one_sec_future = _build_calibrated("future", curtain_ts=self.now_ts + 1)
        results = self.service.apply_curtain_decay([exact_now, one_sec_past, one_sec_future], now_ts=self.now_ts)
        self.assertFalse(results[0].is_eligible)
        self.assertEqual(results[0].exclusion_reason, "curtain_started_or_expired")
        self.assertFalse(results[1].is_eligible)
        self.assertTrue(results[2].is_eligible)

    def test_adjacent_session_windows_partition_without_overlap(self) -> None:
        # adjacent [start_ts, end_ts) windows assign boundary timestamp to exactly one bucket
        boundary = self.now_ts + 6 * 3600
        w1 = StageTimeWindow("matinee_urgent", self.now_ts, boundary)
        w2 = StageTimeWindow("evening_prime", boundary, self.now_ts + 24 * 3600)
        self.assertFalse(w1.contains(boundary))
        self.assertTrue(w2.contains(boundary))
        counts = self.service.partition_windows(self.now_ts, [self.now_ts, boundary, boundary + 1])
        self.assertEqual(counts["matinee_urgent"], 1)
        self.assertEqual(counts["evening_prime"], 2)

    def test_urgent_curtain_receives_higher_multiplier_than_far_show(self) -> None:
        urgent = _build_calibrated("urgent", curtain_ts=self.now_ts + 2 * 3600)
        distant = _build_calibrated("distant", curtain_ts=self.now_ts + 48 * 3600)
        res = self.service.apply_curtain_decay([urgent, distant], now_ts=self.now_ts)
        self.assertGreater(res[0].urgency_multiplier, res[1].urgency_multiplier)
        self.assertGreater(res[0].urgency_adjusted_score, res[1].urgency_adjusted_score)

    def test_sold_out_show_is_excluded_even_when_future(self) -> None:
        sold_out = _build_calibrated("sold_out", curtain_ts=self.now_ts + 3600, remaining_seats=0)
        res = self.service.apply_curtain_decay([sold_out], now_ts=self.now_ts)
        self.assertFalse(res[0].is_eligible)
        self.assertEqual(res[0].exclusion_reason, "sold_out")

    def test_ood_rejected_show_receives_damped_multiplier(self) -> None:
        scorer = ShowFeatureScorerService()
        cal = TicketCvrCalibratorService()
        ood = ShowCandidate.from_dict(
            {
                "show_id": "ood_curtain",
                "title": "OOD",
                "genre": "drama",
                "venue_type": "grand_theatre",
                "venue_id": "v_1",
                "curtain_ts": self.now_ts + 3600,
                "remaining_seats": 10,
                "total_seats": 100,
                "exposure_pos": 1,
                "historical_cvr": 120.0,
                "cast_popularity": 90.0,
                "price_fit": -30.0,
                "venue_rating": 0.5,
                "distance_km": 1.0,
            }
        )
        normal = _build_calibrated("norm", curtain_ts=self.now_ts + 3600)
        ood_cal = cal.calibrate_batch(scorer.score_candidates([ood]))[0]
        res = self.service.apply_curtain_decay([normal, ood_cal], now_ts=self.now_ts)
        self.assertLess(res[1].urgency_multiplier, res[0].urgency_multiplier)

    def test_policy_hash_change_invalidates_decay_cache(self) -> None:
        item = _build_calibrated("p_test", curtain_ts=self.now_ts + 3600)
        pol_v1 = StagePolicySnapshot(
            policy_id="city_stage_main",
            version_id=1,
            config_hash="hash_v1",
            feature_weights={"historical_cvr": 1.0},
            ips_propensity_floor=0.08,
            calibration_temperature=1.2,
            ood_entropy_ceiling=1.8,
            min_confidence_floor=0.14,
            curtain_decay=CurtainDecayConfig(18.0, 6.0, 0.4, 1),
            genre_window=GenreWindowConfig(4, 2, {}),
            venue_quota=VenueQuotaConfig(10, {"grand_theatre": 1.0}),
        )
        pol_v2 = StagePolicySnapshot(
            policy_id="city_stage_main",
            version_id=2,
            config_hash="hash_v2",
            feature_weights={"historical_cvr": 1.0},
            ips_propensity_floor=0.08,
            calibration_temperature=1.2,
            ood_entropy_ceiling=1.8,
            min_confidence_floor=0.14,
            curtain_decay=CurtainDecayConfig(12.0, 8.0, 0.8, 1),
            genre_window=GenreWindowConfig(4, 2, {}),
            venue_quota=VenueQuotaConfig(10, {"grand_theatre": 1.0}),
        )
        self.service.apply_curtain_decay([item], now_ts=self.now_ts, policy=pol_v1)
        self.service.apply_curtain_decay([item], now_ts=self.now_ts, policy=pol_v1)
        self.assertEqual(self.service.cache_invalidations, 1)
        res_v2 = self.service.apply_curtain_decay([item], now_ts=self.now_ts, policy=pol_v2)
        self.assertEqual(self.service.cache_invalidations, 2)
        self.assertEqual(res_v2[0].policy_hash, "hash_v2")


if __name__ == "__main__":
    unittest.main()
