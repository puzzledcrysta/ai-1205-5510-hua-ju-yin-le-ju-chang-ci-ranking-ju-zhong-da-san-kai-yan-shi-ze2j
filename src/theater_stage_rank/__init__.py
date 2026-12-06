from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from theater_stage_rank.core.stage_ledger import (
    CityQuotaIncompatibleError,
    InvalidShowInputError,
    StageLedgerDB,
    read_json_file,
)
from theater_stage_rank.curtain_decay_model.service import CurtainDecayModelService
from theater_stage_rank.curtain_rank_audit.service import CurtainRankAuditService
from theater_stage_rank.genre_window_diversify.service import GenreWindowDiversifyService
from theater_stage_rank.show_feature_scorer.service import ShowFeatureScorerService
from theater_stage_rank.stage_policy_store.contracts import StagePolicySnapshot
from theater_stage_rank.stage_policy_store.service import StagePolicyStoreService
from theater_stage_rank.ticket_cvr_calibrator.service import TicketCvrCalibratorService
from theater_stage_rank.venue_quota_balancer.service import VenueQuotaBalancerService


def default_config_path() -> Path:
    env_cfg = os.environ.get("THEATER_RANK_CONFIG")
    if env_cfg:
        return Path(env_cfg)
    return Path(__file__).resolve().parents[2] / "configs" / "stage_rank_defaults.json"


def default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


class TheaterStagePipeline:
    """Orchestrator connecting all 7 independent stage ranking modules."""

    def __init__(
        self,
        db_path: Path | str,
        snapshot_path: Path | str,
        config_path: Path | str | None = None,
    ) -> None:
        self.db = StageLedgerDB(db_path)
        self.policy_store = StagePolicyStoreService(self.db, snapshot_path)
        self.scorer = ShowFeatureScorerService()
        self.calibrator = TicketCvrCalibratorService()
        self.decay_model = CurtainDecayModelService()
        self.diversifier = GenreWindowDiversifyService()
        self.quota_balancer = VenueQuotaBalancerService()
        self.auditor = CurtainRankAuditService(self.db)
        self.cache_epoch_log: list[dict[str, Any]] = []
        self.policy_store.register_listener(self._on_policy_change)
        cfg = Path(config_path) if config_path is not None else default_config_path()
        self.policy_store.bootstrap_from_file(cfg)

    def _on_policy_change(self, snapshot: StagePolicySnapshot) -> None:
        self.cache_epoch_log.append(
            {
                "policy_id": snapshot.policy_id,
                "version_id": snapshot.version_id,
                "config_hash": snapshot.config_hash,
            }
        )

    def _resolve_city_policy(
        self,
        policy_id: str,
        city_venue_capacity: Any,
        payload: dict[str, Any],
    ) -> tuple[StagePolicySnapshot, dict[str, Any] | None]:
        """Resolve the policy for a city, adjudicating go-live when it has no local revision.

        With no local revision the city may reuse the main city's active policy only
        when its theatre composition can carry the inherited quota. The inherited
        snapshot pins the source version and hash at provision time, so later main
        city revisions never bleed into this city. Otherwise go-live is blocked.
        """

        existing = self.policy_store.try_current_policy(policy_id)
        if existing is not None:
            return existing, None

        if policy_id == self.policy_store.main_policy_id:
            raise InvalidShowInputError(f"Main city policy {policy_id} is not bootstrapped")

        raw_capacity = city_venue_capacity
        if raw_capacity is None:
            for key in ("city_venue_capacity", "venue_capacity", "venue_capacities", "venue_composition", "city_venues", "venues"):
                if key in payload:
                    raw_capacity = payload[key]
                    break
        if raw_capacity is None:
            raise CityQuotaIncompatibleError(
                f"City {policy_id} has no local policy and no venue composition to adjudicate go-live",
                policy_id=policy_id,
                missing_venue_types=(),
                capacity_shortfalls=(),
            )
        snapshot, decision = self.policy_store.provision_city_policy(
            city_policy_id=policy_id,
            city_venue_capacity=raw_capacity,
            source_policy_id=self.policy_store.main_policy_id,
            expected_version=0,
            operator_note="auto_go_live_inherited",
        )
        return snapshot, decision.to_payload()

    def rank_pool(
        self,
        payload: dict[str, Any],
        policy_id: str = "city_stage_main",
        persist_audit: bool = True,
        city_venue_capacity: Any = None,
    ) -> dict[str, Any]:
        policy, capacity_decision = self._resolve_city_policy(policy_id, city_venue_capacity, payload)
        request_id = str(payload.get("request_id", "req-stage-adhoc"))
        now_ts = int(payload.get("now_ts", 0))
        top_k = int(payload.get("top_k", policy.venue_quota.total_slots))
        relevant_ids = [str(x) for x in payload.get("relevant_show_ids", [])]

        candidates = self.scorer.parse_shows(list(payload.get("shows", [])))
        scored = self.scorer.score_candidates(candidates, policy=policy)
        calibrated = self.calibrator.calibrate_batch(scored, policy=policy)
        decayed = self.decay_model.apply_curtain_decay(calibrated, now_ts=now_ts, policy=policy)
        diversified = self.diversifier.diversify_shows(decayed, policy=policy, top_k=top_k)
        balanced = self.quota_balancer.balance_ranking(
            diversified.ordered_slots,
            policy=policy,
            target_slots=top_k,
        )
        eval_report, audit_id = self.auditor.evaluate_and_record(
            request_id=request_id,
            final_slots=balanced.final_slots,
            excluded_count=len(diversified.excluded_items),
            relevant_ids=relevant_ids,
            policy_id=policy.policy_id,
            policy_version=policy.version_id,
            policy_hash=policy.config_hash,
            k=top_k,
            persist=persist_audit,
        )
        ranked_view = [
            {
                "rank": slot.rank_position,
                "show_id": slot.decay_result.calibrated.scored.candidate.show_id,
                "title": slot.decay_result.calibrated.scored.candidate.title,
                "genre": slot.decay_result.calibrated.scored.candidate.genre,
                "venue_type": slot.decay_result.calibrated.scored.candidate.venue_type,
                "hours_to_curtain": slot.decay_result.hours_to_curtain,
                "window_label": slot.decay_result.window_label,
                "ips_weight": slot.decay_result.calibrated.scored.ips_weight,
                "calibrated_cvr": slot.decay_result.calibrated.calibrated_cvr,
                "ood_rejected": slot.decay_result.calibrated.ood_rejected,
                "fallback_reason": slot.decay_result.calibrated.fallback_reason,
                "effective_score": slot.effective_score,
                "was_demoted": slot.was_demoted,
                "conflict_rule": slot.conflict_record.winning_rule if slot.conflict_record else None,
            }
            for slot in balanced.final_slots
        ]
        excluded_view = [
            {
                "show_id": item.calibrated.scored.candidate.show_id,
                "exclusion_reason": item.exclusion_reason,
                "hours_to_curtain": item.hours_to_curtain,
            }
            for item in diversified.excluded_items
        ]
        return {
            "request_id": request_id,
            "policy_id": policy.policy_id,
            "version_id": policy.version_id,
            "config_hash": policy.config_hash,
            "origin_policy_id": policy.origin_policy_id,
            "origin_version_id": policy.origin_version_id,
            "origin_config_hash": policy.origin_config_hash,
            "inherited_from_other_city": policy.inherited_from_other_city,
            "capacity_decision": capacity_decision,
            "audit_id": audit_id,
            "ranked_shows": ranked_view,
            "excluded_shows": excluded_view,
            "venue_counts": balanced.venue_counts,
            "quota_conserved": balanced.quota_plan.conserved,
            "quota_allocations": {
                k: v.allocated_slots for k, v in balanced.quota_plan.entries.items()
            },
            "eval_report": asdict(eval_report),
            "cache_invalidations": {
                "curtain_decay": self.decay_model.cache_invalidations,
                "genre_diversify": self.diversifier.cache_invalidations,
                "venue_quota": self.quota_balancer.cache_invalidations,
            },
        }

    def run_sample_file(self, sample_filename: str) -> dict[str, Any]:
        payload = read_json_file(default_sample_dir() / sample_filename)
        return self.rank_pool(payload)


__all__ = [
    "TheaterStagePipeline",
    "default_config_path",
    "default_sample_dir",
]
