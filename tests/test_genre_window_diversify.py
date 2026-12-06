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


def _make_decay_items(specs: list[tuple[str, str, str, int, float]], now_ts: int = 1733400000):
    scorer = ShowFeatureScorerService()
    cal = TicketCvrCalibratorService()
    decay = CurtainDecayModelService()
    cands = [
        ShowCandidate.from_dict(
            {
                "show_id": sid,
                "title": sid,
                "genre": genre,
                "venue_type": "grand_theatre",
                "venue_id": vid,
                "curtain_ts": now_ts + offset_sec,
                "remaining_seats": 25,
                "total_seats": 300,
                "exposure_pos": 1,
                "historical_cvr": cvr,
                "cast_popularity": 0.82,
                "price_fit": 0.80,
                "venue_rating": 0.88,
                "distance_km": 2.0,
            }
        )
        for sid, genre, vid, offset_sec, cvr in specs
    ]
    return decay.apply_curtain_decay(cal.calibrate_batch(scorer.score_candidates(cands)), now_ts=now_ts)


def _policy(priorities: dict[str, int], win_size: int = 4, max_genre: int = 1, ver: int = 1, h: str = "h1"):
    return StagePolicySnapshot(
        policy_id="city_stage_main",
        version_id=ver,
        config_hash=h,
        feature_weights={"historical_cvr": 1.2},
        ips_propensity_floor=0.08,
        calibration_temperature=1.2,
        ood_entropy_ceiling=1.8,
        min_confidence_floor=0.14,
        curtain_decay=CurtainDecayConfig(18.0, 6.0, 0.42, 1),
        genre_window=GenreWindowConfig(win_size, max_genre, priorities),
        venue_quota=VenueQuotaConfig(10, {"grand_theatre": 1.0}),
    )


class TestGenreWindowDiversify(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = GenreWindowDiversifyService()

    def test_deterministic_rule_priority_order_independent_of_dict_order(self) -> None:
        # changing rule insertion order in priorities dict or candidate list must yield identical ranking
        items = _make_decay_items(
            [
                ("s1", "drama", "v1", 7200, 0.35),
                ("s2", "drama", "v1", 7200, 0.33),
                ("s3", "musical", "v2", 14400, 0.31),
                ("s4", "suspense", "v3", 18000, 0.28),
            ]
        )
        p_a = _policy(
            {
                "sold_out_veto": 100,
                "curtain_urgent_lock": 80,
                "genre_window_cap": 60,
                "venue_repeat_damp": 40,
            }
        )
        p_b = _policy(
            {
                "venue_repeat_damp": 40,
                "genre_window_cap": 60,
                "curtain_urgent_lock": 80,
                "sold_out_veto": 100,
            }
        )
        res_a = self.svc.diversify_shows(items, policy=p_a)
        res_b = self.svc.diversify_shows(list(reversed(items)), policy=p_b)
        ids_a = [s.decay_result.calibrated.scored.candidate.show_id for s in res_a.ordered_slots]
        ids_b = [s.decay_result.calibrated.scored.candidate.show_id for s in res_b.ordered_slots]
        self.assertEqual(ids_a, ids_b)
        self.assertTrue(len(res_a.conflicts) >= 1)

    def test_urgent_curtain_rule_beats_genre_cap_when_priority_higher(self) -> None:
        # curtain_urgent_lock (80) outranks genre_window_cap (60) and logs conflict
        items = _make_decay_items(
            [
                ("d1", "drama", "v1", 3600, 0.36),
                ("d2", "drama", "v2", 5400, 0.34),
                ("m1", "musical", "v3", 36000, 0.26),
            ]
        )
        pol = _policy({"curtain_urgent_lock": 80, "genre_window_cap": 60}, win_size=3, max_genre=1)
        res = self.svc.diversify_shows(items, policy=pol)
        urgent_conflicts = [c for c in res.conflicts if c.show_id == "d2"]
        self.assertEqual(len(urgent_conflicts), 1)
        self.assertEqual(urgent_conflicts[0].winning_rule, "curtain_urgent_lock")

    def test_sliding_window_demotes_consecutive_same_genre(self) -> None:
        items = _make_decay_items(
            [
                ("d1", "drama", "v1", 36000, 0.36),
                ("d2", "drama", "v2", 36000, 0.34),
                ("m1", "musical", "v3", 36000, 0.31),
            ]
        )
        pol = _policy({"genre_window_cap": 90, "curtain_urgent_lock": 50}, win_size=3, max_genre=1)
        res = self.svc.diversify_shows(items, policy=pol)
        ordered_ids = [s.decay_result.calibrated.scored.candidate.show_id for s in res.ordered_slots]
        self.assertEqual(ordered_ids[:2], ["d1", "m1"])

    def test_ineligible_items_are_separated_to_excluded_list(self) -> None:
        items = _make_decay_items(
            [
                ("expired", "drama", "v1", -100, 0.45),
                ("live", "musical", "v2", 7200, 0.25),
            ]
        )
        res = self.svc.diversify_shows(items)
        self.assertEqual(len(res.ordered_slots), 1)
        self.assertEqual(len(res.excluded_items), 1)

    def test_top_k_limits_output_length(self) -> None:
        items = _make_decay_items(
            [
                ("a", "drama", "v1", 7200, 0.30),
                ("b", "musical", "v2", 7200, 0.28),
                ("c", "suspense", "v3", 7200, 0.26),
            ]
        )
        res = self.svc.diversify_shows(items, top_k=2)
        self.assertEqual(len(res.ordered_slots), 2)

    def test_cache_invalidates_on_policy_version_change(self) -> None:
        items = _make_decay_items([("a", "drama", "v1", 7200, 0.30)])
        self.svc.diversify_shows(items, policy=_policy({"genre_window_cap": 60}, ver=1, h="h1"))
        self.svc.diversify_shows(items, policy=_policy({"genre_window_cap": 60}, ver=1, h="h1"))
        self.assertEqual(self.svc.cache_invalidations, 1)
        self.svc.diversify_shows(items, policy=_policy({"genre_window_cap": 95}, ver=2, h="h2"))
        self.assertEqual(self.svc.cache_invalidations, 2)


if __name__ == "__main__":
    unittest.main()
