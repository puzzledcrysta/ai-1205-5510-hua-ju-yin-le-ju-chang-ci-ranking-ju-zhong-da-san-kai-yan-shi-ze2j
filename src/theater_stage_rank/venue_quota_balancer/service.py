from __future__ import annotations

from theater_stage_rank.genre_window_diversify.contracts import DiversifiedShowSlot
from theater_stage_rank.stage_policy_store.contracts import StagePolicySnapshot, VenueQuotaConfig
from theater_stage_rank.venue_quota_balancer.contracts import QuotaAllocationPlan, VenueBalancedResult
from theater_stage_rank.venue_quota_balancer.largest_remainder import LargestRemainderQuotaEngine


class VenueQuotaBalancerService:
    """Public service for largest-remainder venue quota planning and slot balancing."""

    def __init__(self) -> None:
        self._engine = LargestRemainderQuotaEngine()

    @property
    def cache_invalidations(self) -> int:
        return self._engine.cache_invalidations

    def compute_quota_plan(
        self,
        total_slots: int,
        venue_shares: dict[str, float],
        policy_version: int = 0,
        policy_hash: str = "ad_hoc",
    ) -> QuotaAllocationPlan:
        return self._engine.allocate_integer_slots(
            total_slots=total_slots,
            weights=venue_shares,
            version_id=policy_version,
            config_hash=policy_hash,
        )

    def balance_ranking(
        self,
        diversified_slots: list[DiversifiedShowSlot],
        policy: StagePolicySnapshot | None = None,
        target_slots: int | None = None,
    ) -> VenueBalancedResult:
        if policy is not None:
            cfg = policy.venue_quota
            ver = policy.version_id
            cfg_hash = policy.config_hash
        else:
            cfg = VenueQuotaConfig(
                total_slots=10,
                venue_shares={
                    "grand_theatre": 0.35,
                    "black_box_hub": 0.25,
                    "musical_hall": 0.25,
                    "chamber_stage": 0.15,
                },
            )
            ver = 0
            cfg_hash = "default"
        return self._engine.rebalance_slots(
            diversified_slots=diversified_slots,
            cfg=cfg,
            version_id=ver,
            config_hash=cfg_hash,
            target_slots=target_slots,
        )
