from __future__ import annotations

from typing import Any

from theater_stage_rank.show_feature_scorer.contracts import ScoredShowCandidate
from theater_stage_rank.stage_policy_store.contracts import StagePolicySnapshot
from theater_stage_rank.ticket_cvr_calibrator.contracts import (
    CalibratedShowScore,
    CalibrationFitReport,
    CalibrationSample,
)
from theater_stage_rank.ticket_cvr_calibrator.temperature_ece import (
    TemperatureCalibratorEngine,
    stable_softmax,
    stable_softmax_decimal_reference,
)


class TicketCvrCalibratorService:
    """Public service for temperature calibration, ECE diagnostics, and OOD fallback."""

    def __init__(self) -> None:
        self._engine = TemperatureCalibratorEngine()

    def calibrate_batch(
        self,
        scored_items: list[ScoredShowCandidate],
        policy: StagePolicySnapshot | None = None,
    ) -> list[CalibratedShowScore]:
        temp = policy.calibration_temperature if policy is not None else 1.25
        ood_ceil = policy.ood_entropy_ceiling if policy is not None else 1.85
        conf_floor = policy.min_confidence_floor if policy is not None else 0.14
        return [
            self._engine.calibrate_candidate(
                item,
                temperature=temp,
                ood_entropy_ceiling=ood_ceil,
                min_confidence_floor=conf_floor,
            )
            for item in scored_items
        ]

    def fit_temperature(self, raw_samples: list[dict[str, Any]], n_bins: int = 10) -> CalibrationFitReport:
        samples = [CalibrationSample.from_dict(s) for s in raw_samples]
        return self._engine.fit_temperature(samples, n_bins=n_bins)

    def softmax_distribution(self, logits: list[float], temperature: float = 1.0) -> list[float]:
        return stable_softmax(logits, temperature=temperature)

    def softmax_fp_reference(self, logits: list[float], temperature: float = 1.0) -> list[float]:
        return stable_softmax_decimal_reference(logits, temperature=temperature)
