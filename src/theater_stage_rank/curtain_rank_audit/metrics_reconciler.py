from __future__ import annotations

import json
import math
import time

from theater_stage_rank.core.stage_ledger import StageLedgerDB
from theater_stage_rank.curtain_rank_audit.contracts import AuditEventRecord, CurtainRankEvalReport
from theater_stage_rank.genre_window_diversify.contracts import DiversifiedShowSlot


class CurtainMetricsReconciler:
    """Zero-relevant-safe ranking metrics evaluator and SQLite WAL audit writer."""

    @staticmethod
    def compute_genre_entropy(slots: list[DiversifiedShowSlot]) -> float:
        if not slots:
            return 0.0
        counts: dict[str, int] = {}
        for slot in slots:
            genre = slot.decay_result.calibrated.scored.candidate.genre
            counts[genre] = counts.get(genre, 0) + 1
        total = len(slots)
        entropy = 0.0
        for cnt in counts.values():
            p = cnt / total
            entropy -= p * math.log2(p)
        return round(entropy, 6)

    @staticmethod
    def compute_ndcg_and_mrr(
        ranked_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> tuple[float, float, str, int]:
        if not ranked_ids:
            return 0.0, 0.0, "EMPTY_RANKING_POOL", 1 if not relevant_ids else 0
        if not relevant_ids:
            return 0.0, 0.0, "ZERO_RELEVANT_LABELS", 1

        top_ids = ranked_ids[: max(1, k)]
        dcg = 0.0
        first_hit_rank = 0
        for idx, sid in enumerate(top_ids):
            if sid in relevant_ids:
                dcg += 1.0 / math.log2(idx + 2)
                if first_hit_rank == 0:
                    first_hit_rank = idx + 1

        ideal_hits = min(len(relevant_ids), len(top_ids))
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
        if idcg <= 0.0:
            return 0.0, 0.0, "ZERO_RELEVANT_LABELS", 1
        ndcg = dcg / idcg
        mrr = (1.0 / first_hit_rank) if first_hit_rank > 0 else 0.0
        status = "OK" if first_hit_rank > 0 else "NO_RELEVANT_HITS"
        return round(ndcg, 6), round(mrr, 6), status, 0

    def evaluate_slots(
        self,
        request_id: str,
        final_slots: list[DiversifiedShowSlot],
        excluded_count: int,
        relevant_ids: set[str],
        policy_version: int,
        policy_hash: str,
        k: int = 10,
    ) -> CurtainRankEvalReport:
        ranked_ids = [s.decay_result.calibrated.scored.candidate.show_id for s in final_slots]
        ood_count = sum(1 for s in final_slots if s.decay_result.calibrated.ood_rejected)
        ndcg, mrr, status, empty_rel = self.compute_ndcg_and_mrr(ranked_ids, relevant_ids, k=k)
        entropy = self.compute_genre_entropy(final_slots)
        return CurtainRankEvalReport(
            request_id=request_id,
            status_code=status,
            ndcg_at_k=ndcg,
            mrr=mrr,
            genre_entropy=entropy,
            ranked_count=len(final_slots),
            excluded_count=excluded_count,
            ood_rejected_count=ood_count,
            empty_relevant_buckets=empty_rel,
            policy_version=policy_version,
            policy_hash=policy_hash,
            ranked_ids=ranked_ids,
        )

    @staticmethod
    def record_audit(
        db: StageLedgerDB,
        report: CurtainRankEvalReport,
        policy_id: str,
        timestamp_ts: int | None = None,
    ) -> int:
        now_val = int(time.time()) if timestamp_ts is None else int(timestamp_ts)
        metrics_payload = {
            "ndcg_at_k": report.ndcg_at_k,
            "mrr": report.mrr,
            "genre_entropy": report.genre_entropy,
            "ranked_count": report.ranked_count,
            "excluded_count": report.excluded_count,
            "ood_rejected_count": report.ood_rejected_count,
            "empty_relevant_buckets": report.empty_relevant_buckets,
        }
        with db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute(
                    """
                    INSERT INTO stage_audit_events (
                        request_id, policy_id, version_id, config_hash,
                        status_code, metrics_json, ranked_ids_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.request_id,
                        policy_id,
                        report.policy_version,
                        report.policy_hash,
                        report.status_code,
                        json.dumps(metrics_payload, sort_keys=True),
                        json.dumps(report.ranked_ids),
                        now_val,
                    ),
                )
                conn.execute("COMMIT;")
                return int(cur.lastrowid or 0)
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    @staticmethod
    def fetch_recent_audits(db: StageLedgerDB, limit: int = 20) -> list[AuditEventRecord]:
        with db.connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, request_id, policy_id, version_id, config_hash,
                       status_code, metrics_json, ranked_ids_json, created_at
                FROM stage_audit_events
                ORDER BY audit_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            AuditEventRecord(
                audit_id=int(row["audit_id"]),
                request_id=str(row["request_id"]),
                policy_id=str(row["policy_id"]),
                version_id=int(row["version_id"]),
                config_hash=str(row["config_hash"]),
                status_code=str(row["status_code"]),
                metrics=json.loads(row["metrics_json"]),
                ranked_ids=json.loads(row["ranked_ids_json"]),
                created_at=int(row["created_at"]),
            )
            for row in rows
        ]
