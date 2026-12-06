from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from theater_stage_rank.core.stage_ledger import StageLedgerDB
from theater_stage_rank.curtain_decay_model import CurtainDecayModelService
from theater_stage_rank.curtain_rank_audit import CurtainRankAuditService
from theater_stage_rank.genre_window_diversify import GenreWindowDiversifyService
from theater_stage_rank.show_feature_scorer import ShowCandidate, ShowFeatureScorerService
from theater_stage_rank.ticket_cvr_calibrator import TicketCvrCalibratorService


def _build_slots(show_genres: list[tuple[str, str]], now_ts: int = 1733400000):
    scorer = ShowFeatureScorerService()
    cal = TicketCvrCalibratorService()
    decay = CurtainDecayModelService()
    div = GenreWindowDiversifyService()
    cands = [
        ShowCandidate.from_dict(
            {
                "show_id": sid,
                "title": sid,
                "genre": genre,
                "venue_type": "grand_theatre",
                "venue_id": f"v_{idx}",
                "curtain_ts": now_ts + 7200,
                "remaining_seats": 20,
                "total_seats": 200,
                "exposure_pos": 1,
                "historical_cvr": 0.30 - idx * 0.02,
                "cast_popularity": 0.85,
                "price_fit": 0.80,
                "venue_rating": 0.88,
                "distance_km": 2.0,
            }
        )
        for idx, (sid, genre) in enumerate(show_genres)
    ]
    return div.diversify_shows(decay.apply_curtain_decay(cal.calibrate_batch(scorer.score_candidates(cands)), now_ts=now_ts)).ordered_slots


class TestCurtainRankAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = StageLedgerDB(Path(self.tmp.name) / "audit.db")
        self.auditor = CurtainRankAuditService(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_zero_relevant_labels_guard_returns_status_without_zero_division(self) -> None:
        # empty relevant_ids must not divide by zero in NDCG/MRR and must return ZERO_RELEVANT_LABELS
        slots = _build_slots([("s1", "drama"), ("s2", "musical")])
        report, _ = self.auditor.evaluate_and_record(
            request_id="req-zero-rel",
            final_slots=slots,
            excluded_count=0,
            relevant_ids=[],
            policy_id="city_stage_main",
            policy_version=1,
            policy_hash="h1",
        )
        self.assertEqual(report.status_code, "ZERO_RELEVANT_LABELS")
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)
        self.assertEqual(report.empty_relevant_buckets, 1)

    def test_empty_ranking_pool_guard_returns_empty_pool_status(self) -> None:
        # completely empty ranked list returns explicit EMPTY_RANKING_POOL code
        report, _ = self.auditor.evaluate_and_record(
            request_id="req-empty-pool",
            final_slots=[],
            excluded_count=3,
            relevant_ids=["s1"],
            policy_id="city_stage_main",
            policy_version=1,
            policy_hash="h1",
        )
        self.assertEqual(report.status_code, "EMPTY_RANKING_POOL")
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertEqual(report.genre_entropy, 0.0)

    def test_perfect_ranking_produces_ndcg_one_and_mrr_one(self) -> None:
        slots = _build_slots([("s1", "drama"), ("s2", "musical"), ("s3", "suspense")])
        report, _ = self.auditor.evaluate_and_record(
            request_id="req-perfect",
            final_slots=slots,
            excluded_count=0,
            relevant_ids=["s1", "s2"],
            policy_id="city_stage_main",
            policy_version=1,
            policy_hash="h1",
        )
        self.assertEqual(report.status_code, "OK")
        self.assertAlmostEqual(report.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(report.mrr, 1.0, places=6)

    def test_no_relevant_hits_reports_explicit_status(self) -> None:
        slots = _build_slots([("s1", "drama"), ("s2", "musical")])
        report, _ = self.auditor.evaluate_and_record(
            request_id="req-miss",
            final_slots=slots,
            excluded_count=0,
            relevant_ids=["s999"],
            policy_id="city_stage_main",
            policy_version=1,
            policy_hash="h1",
        )
        self.assertEqual(report.status_code, "NO_RELEVANT_HITS")
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)

    def test_genre_entropy_higher_for_diverse_slate_than_monoculture(self) -> None:
        diverse = _build_slots([("a", "drama"), ("b", "musical"), ("c", "suspense"), ("d", "comedy")])
        mono = _build_slots([("a", "drama"), ("b", "drama"), ("c", "drama"), ("d", "drama")])
        rep_div, _ = self.auditor.evaluate_and_record(
            "div", diverse, 0, ["a"], "city_stage_main", 1, "h1", persist=False
        )
        rep_mono, _ = self.auditor.evaluate_and_record(
            "mono", mono, 0, ["a"], "city_stage_main", 1, "h1", persist=False
        )
        self.assertGreater(rep_div.genre_entropy, rep_mono.genre_entropy)
        self.assertEqual(rep_mono.genre_entropy, 0.0)

    def test_audit_records_persist_to_sqlite_wal_with_policy_hash(self) -> None:
        slots = _build_slots([("s1", "drama"), ("s2", "musical")])
        _, audit_id = self.auditor.evaluate_and_record(
            request_id="req-persist",
            final_slots=slots,
            excluded_count=1,
            relevant_ids=["s1"],
            policy_id="city_stage_main",
            policy_version=3,
            policy_hash="hash_v3",
        )
        self.assertIsNotNone(audit_id)
        rows = self.auditor.recent_audits(limit=5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].version_id, 3)
        self.assertEqual(rows[0].config_hash, "hash_v3")


if __name__ == "__main__":
    unittest.main()
