from __future__ import annotations

from dataclasses import dataclass

from theater_stage_rank.ticket_cvr_calibrator.contracts import CalibratedShowScore


@dataclass(frozen=True)
class StageTimeWindow:
    label: str
    start_ts: int
    end_ts: int

    def contains(self, instant_ts: int) -> bool:
        return self.start_ts <= instant_ts < self.end_ts


@dataclass(frozen=True)
class CurtainDecayResult:
    calibrated: CalibratedShowScore
    hours_to_curtain: float
    urgency_multiplier: float
    urgency_adjusted_score: float
    is_eligible: bool
    exclusion_reason: str
    window_label: str
    policy_version: int
    policy_hash: str
