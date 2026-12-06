from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from theater_stage_rank.show_feature_scorer.contracts import ScoredShowCandidate


@dataclass(frozen=True)
class CalibrationSample:
    logits: tuple[float, ...]
    label_idx: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CalibrationSample":
        logits = tuple(float(x) for x in raw.get("logits", []))
        return cls(logits=logits, label_idx=int(raw.get("label_idx", 0)))


@dataclass(frozen=True)
class CalibrationFitReport:
    best_temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    sample_count: int


@dataclass(frozen=True)
class CalibratedShowScore:
    scored: ScoredShowCandidate
    calibrated_cvr: float
    entropy_proxy: float
    ood_rejected: bool
    fallback_reason: str
