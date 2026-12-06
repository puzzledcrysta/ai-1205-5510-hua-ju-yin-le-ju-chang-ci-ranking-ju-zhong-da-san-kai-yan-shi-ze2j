from __future__ import annotations

import unittest

from theater_stage_rank.core.stage_ledger import InvalidShowInputError
from theater_stage_rank.show_feature_scorer import ShowCandidate, ShowFeatureScorerService


def _make_show(
    show_id: str,
    exposure_pos: int = 1,
    historical_cvr: float = 0.22,
    cast_popularity: float = 0.80,
    remaining_seats: int = 40,
    total_seats: int = 400,
    price_fit: float = 0.78,
) -> dict[str, object]:
    return {
        "show_id": show_id,
        "title": f"Show {show_id}",
        "genre": "musical",
        "venue_type": "musical_hall",
        "venue_id": "v_lyceum",
        "curtain_ts": 1733420000,
        "remaining_seats": remaining_seats,
        "total_seats": total_seats,
        "exposure_pos": exposure_pos,
        "historical_cvr": historical_cvr,
        "cast_popularity": cast_popularity,
        "price_fit": price_fit,
        "venue_rating": 0.88,
        "distance_km": 2.5,
    }


class TestShowFeatureScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ShowFeatureScorerService()

    def test_ips_position_debiasing_lifts_deep_position_tail_item(self) -> None:
        # identical historical CVR at position 8 receives higher IPS weight than position 1
        head_show = ShowCandidate.from_dict(_make_show("head", exposure_pos=1, historical_cvr=0.22))
        tail_show = ShowCandidate.from_dict(_make_show("tail", exposure_pos=8, historical_cvr=0.22))
        scored = self.svc.score_candidates([head_show, tail_show])
        self.assertGreater(scored[1].ips_weight, scored[0].ips_weight)
        self.assertGreater(scored[1].debiased_cvr, scored[0].debiased_cvr)
        self.assertGreater(scored[1].raw_logit, scored[0].raw_logit)

    def test_batch_one_vs_batch_n_scoring_invariance(self) -> None:
        # scoring a single show alone must match its score inside a mixed extreme batch
        target = ShowCandidate.from_dict(_make_show("target", exposure_pos=3, historical_cvr=0.25))
        distractor_high = ShowCandidate.from_dict(_make_show("high", exposure_pos=1, historical_cvr=0.95, cast_popularity=1.0))
        distractor_low = ShowCandidate.from_dict(_make_show("low", exposure_pos=12, historical_cvr=0.02, cast_popularity=0.1))

        single_out = self.svc.score_single_show(target)
        batch_out = self.svc.score_candidates([distractor_high, target, distractor_low])
        matched = [item for item in batch_out if item.candidate.show_id == "target"][0]
        self.assertAlmostEqual(single_out.raw_logit, matched.raw_logit, places=9)
        self.assertAlmostEqual(single_out.debiased_cvr, matched.debiased_cvr, places=9)

    def test_ips_propensity_floor_bounds_weight(self) -> None:
        extreme_pos = ShowCandidate.from_dict(_make_show("deep", exposure_pos=500, historical_cvr=0.20))
        scored = self.svc.score_single_show(extreme_pos)
        self.assertLessEqual(scored.ips_weight, 6.0)
        self.assertGreater(scored.ips_weight, 1.0)

    def test_scarcity_signal_increases_as_seats_shrink(self) -> None:
        plenty = ShowCandidate.from_dict(_make_show("plenty", remaining_seats=380, total_seats=400))
        scarce = ShowCandidate.from_dict(_make_show("scarce", remaining_seats=10, total_seats=400))
        res = self.svc.score_candidates([plenty, scarce])
        self.assertGreater(res[1].feature_vector["seat_scarcity"], res[0].feature_vector["seat_scarcity"])
        self.assertGreater(res[1].raw_logit, res[0].raw_logit)

    def test_non_finite_feature_raises_invalid_show_input(self) -> None:
        bad = _make_show("nan_show")
        bad["historical_cvr"] = float("nan")
        with self.assertRaises(InvalidShowInputError):
            self.svc.parse_shows([bad])

    def test_anomalous_feature_magnitude_sets_anomaly_flag(self) -> None:
        spike = ShowCandidate.from_dict(_make_show("spike", historical_cvr=80.0, price_fit=-35.0))
        res = self.svc.score_single_show(spike)
        self.assertTrue(res.is_anomalous)


if __name__ == "__main__":
    unittest.main()
