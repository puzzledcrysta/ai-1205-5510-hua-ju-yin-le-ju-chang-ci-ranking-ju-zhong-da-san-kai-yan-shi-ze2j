from __future__ import annotations

from dataclasses import dataclass, field

from theater_stage_rank.genre_window_diversify.contracts import DiversifiedShowSlot


@dataclass(frozen=True)
class VenueQuotaEntry:
    venue_type: str
    share_weight: float
    exact_quota: str
    allocated_slots: int
    remainder_fraction: str


@dataclass(frozen=True)
class QuotaAllocationPlan:
    total_slots: int
    allocated_sum: int
    conserved: bool
    entries: dict[str, VenueQuotaEntry]
    policy_version: int
    policy_hash: str


@dataclass(frozen=True)
class VenueBalancedResult:
    final_slots: list[DiversifiedShowSlot]
    quota_plan: QuotaAllocationPlan
    venue_counts: dict[str, int] = field(default_factory=dict)
    overflow_backfilled: int = 0
