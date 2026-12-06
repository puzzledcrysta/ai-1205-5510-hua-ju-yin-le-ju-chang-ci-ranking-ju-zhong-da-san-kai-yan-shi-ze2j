from __future__ import annotations

from theater_stage_rank.core.stage_ledger import StageLedgerDB
from theater_stage_rank.curtain_rank_audit.contracts import AuditEventRecord, CurtainRankEvalReport
from theater_stage_rank.curtain_rank_audit.metrics_reconciler import CurtainMetricsReconciler
from theater_stage_rank.genre_window_diversify.contracts import DiversifiedShowSlot


class CurtainRankAuditService:
    """Public service for evaluating stage ranking quality and persisting WAL audit records."""

    def __init__(self, db: StageLedgerDB | None = None) -> None:
        self._db = db
        self._reconciler = CurtainMetricsReconciler()

    def evaluate_and_record(
        self,
        request_id: str,
        final_slots: list[DiversifiedShowSlot],
        excluded_count: int,
        relevant_ids: list[str] | set[str],
        policy_id: str,
        policy_version: int,
        policy_hash: str,
        k: int = 10,
        persist: bool = True,
        timestamp_ts: int | None = None,
    ) -> tuple[CurtainRankEvalReport, int | None]:
        report = self._reconciler.evaluate_slots(
            request_id=request_id,
            final_slots=final_slots,
            excluded_count=excluded_count,
            relevant_ids=set(relevant_ids),
            policy_version=policy_version,
            policy_hash=policy_hash,
            k=k,
        )
        audit_id: int | None = None
        if persist and self._db is not None:
            audit_id = self._reconciler.record_audit(
                db=self._db,
                report=report,
                policy_id=policy_id,
                timestamp_ts=timestamp_ts,
            )
        return report, audit_id

    def recent_audits(self, limit: int = 20) -> list[AuditEventRecord]:
        if self._db is None:
            return []
        return self._reconciler.fetch_recent_audits(self._db, limit=limit)
