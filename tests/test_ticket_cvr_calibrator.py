from __future__ import annotations

import math
import unittest

from theater_stage_rank.show_feature_scorer import ShowCandidate, ShowFeatureScorerService
from theater_stage_rank.ticket_cvr_calibrator import TicketCvrCalibratorService


class TestTicketCvrCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self.scorer = ShowFeatureScorerService()
        self.calibrator = TicketCvrCalibratorService()

    def test_extreme_logits_softmax_stability_and_decimal_parity(self) -> None:
        # extreme +/-500 logits must never overflow to NaN/Inf and must match Decimal oracle
        logits = [500.0, 498.5, -500.0, 497.0]
        probs = self.calibrator.softmax_distribution(logits, temperature=1.0)
        ref = self.calibrator.softmax_fp_reference(logits, temperature=1.0)
        self.assertEqual(len(probs), len(logits))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, r in zip(probs, ref):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - r), 1e-6)

    def test_negative_extreme_logits_no_underflow_nan(self) -> None:
        # all deeply negative logits remain normalized
        logits = [-480.0, -481.0, -490.0]
        probs = self.calibrator.softmax_distribution(logits, temperature=1.5)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs))

    def test_temperature_fitting_reduces_calibration_ece(self) -> None:
        # overconfident uncalibrated logits have higher ECE before temperature scaling
        samples = [
            {"logits": [6.0, 1.0, 0.2], "label_idx": 0},
            {"logits": [5.2, 2.8, 0.1], "label_idx": 1},
            {"logits": [1.0, 5.5, 0.5], "label_idx": 1},
            {"logits": [4.9, 3.1, 0.2], "label_idx": 1},
            {"logits": [0.3, 0.4, 5.8], "label_idx": 2},
            {"logits": [4.5, 2.9, 0.5], "label_idx": 0},
            {"logits": [0.9, 4.7, 2.4], "label_idx": 2},
            {"logits": [5.6, 2.2, 0.4], "label_idx": 0},
        ]
        report = self.calibrator.fit_temperature(samples, n_bins=8)
        self.assertGreater(report.best_temperature, 1.0)
        self.assertLessEqual(report.ece_after, report.ece_before)
        self.assertLessEqual(report.nll_after, report.nll_before)

    def test_ood_extreme_input_triggers_rejection_fallback(self) -> None:
        # synthetic OOD extreme values trigger explicit ood_rejected instead of 0.999 confidence
        ood_cand = ShowCandidate.from_dict(
            {
                "show_id": "ood_999",
                "title": "OOD Spike",
                "genre": "experimental",
                "venue_type": "black_box_hub",
                "venue_id": "v_x",
                "curtain_ts": 1733420000,
                "remaining_seats": 10,
                "total_seats": 100,
                "exposure_pos": 1,
                "historical_cvr": 120.0,
                "cast_popularity": 90.0,
                "price_fit": -45.0,
                "venue_rating": 0.5,
                "distance_km": 1.0,
            }
        )
        scored = self.scorer.score_candidates([ood_cand])
        calibrated = self.calibrator.calibrate_batch(scored)
        self.assertTrue(calibrated[0].ood_rejected)
        self.assertEqual(calibrated[0].fallback_reason, "ood_extreme_feature")
        self.assertLess(calibrated[0].calibrated_cvr, 0.2)

    def test_empty_softmax_input_returns_empty_list(self) -> None:
        self.assertEqual(self.calibrator.softmax_distribution([]), [])

    def test_batch_invariance_through_calibrator(self) -> None:
        c1 = ShowCandidate.from_dict(
            {
                "show_id": "c1",
                "title": "Normal Show",
                "genre": "drama",
                "venue_type": "grand_theatre",
                "venue_id": "v1",
                "curtain_ts": 1733425000,
                "remaining_seats": 50,
                "total_seats": 500,
                "exposure_pos": 2,
                "historical_cvr": 0.24,
                "cast_popularity": 0.85,
                "price_fit": 0.80,
                "venue_rating": 0.90,
                "distance_km": 2.0,
            }
        )
        c2 = ShowCandidate.from_dict(
            {
                "show_id": "c2",
                "title": "OOD Show",
                "genre": "drama",
                "venue_type": "grand_theatre",
                "venue_id": "v2",
                "curtain_ts": 1733425000,
                "remaining_seats": 5,
                "total_seats": 100,
                "exposure_pos": 1,
                "historical_cvr": 100.0,
                "cast_popularity": 80.0,
                "price_fit": 0.1,
                "venue_rating": 0.5,
                "distance_km": 1.0,
            }
        )
        single = self.calibrator.calibrate_batch(self.scorer.score_candidates([c1]))[0]
        batch = self.calibrator.calibrate_batch(self.scorer.score_candidates([c2, c1]))[1]
        self.assertAlmostEqual(single.calibrated_cvr, batch.calibrated_cvr, places=9)


if __name__ == "__main__":
    unittest.main()
