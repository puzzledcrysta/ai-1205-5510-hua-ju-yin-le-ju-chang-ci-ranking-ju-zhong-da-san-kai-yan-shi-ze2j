from __future__ import annotations

from dataclasses import dataclass, field

from theater_stage_rank.curtain_decay_model.contracts import CurtainDecayResult


@dataclass(frozen=True)
class RuleConflictRecord:
    show_id: str
    triggered_rules: tuple[str, ...]
    winning_rule: str
    winning_priority: int
    reason_summary: str


@dataclass(frozen=True)
class DiversifiedShowSlot:
    rank_position: int
    decay_result: CurtainDecayResult
    effective_score: float
    window_genre_count: int
    was_demoted: bool
    conflict_record: RuleConflictRecord | None = None


@dataclass(frozen=True)
class DiversifyBatchSummary:
    ordered_slots: list[DiversifiedShowSlot]
    excluded_items: list[CurtainDecayResult]
    conflicts: list[RuleConflictRecord] = field(default_factory=list)
    policy_version: int = 0
    policy_hash: str = ""
