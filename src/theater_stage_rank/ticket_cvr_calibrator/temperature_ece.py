from __future__ import annotations

import math
from decimal import Decimal, getcontext

from theater_stage_rank.show_feature_scorer.contracts import ScoredShowCandidate
from theater_stage_rank.ticket_cvr_calibrator.contracts import (
    CalibratedShowScore,
    CalibrationFitReport,
    CalibrationSample,
)


def stable_softmax(logits: list[float] | tuple[float, ...], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    temp = max(1e-4, float(temperature))
    scaled = [float(x) / temp for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [val / denom for val in exps]


def stable_softmax_decimal_reference(logits: list[float] | tuple[float, ...], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    getcontext().prec = 50
    temp = Decimal(str(max(1e-4, float(temperature))))
    scaled = [Decimal(str(x)) / temp for x in logits]
    peak = max(scaled)
    exps = [(x - peak).exp() for x in scaled]
    denom = sum(exps)
    return [float(val / denom) for val in exps]


def stable_sigmoid(logit: float) -> float:
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def binary_entropy(prob: float) -> float:
    p = min(1.0 - 1e-12, max(1e-12, prob))
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


class TemperatureCalibratorEngine:
    """Temperature scaling, ECE computation, and OOD confidence guard."""

    @staticmethod
    def expected_calibration_error(
        samples: list[CalibrationSample],
        temperature: float,
        n_bins: int = 10,
    ) -> tuple[float, float]:
        if not samples:
            return 0.0, 0.0
        bins: list[list[tuple[float, int]]] = [[] for _ in range(max(2, n_bins))]
        nll_sum = 0.0
        for sample in samples:
            probs = stable_softmax(sample.logits, temperature=temperature)
            if not probs:
                continue
            pred_idx = max(range(len(probs)), key=lambda idx: probs[idx])
            conf = probs[pred_idx]
            correct = 1 if pred_idx == sample.label_idx else 0
            target_prob = probs[sample.label_idx] if 0 <= sample.label_idx < len(probs) else 1e-12
            nll_sum += -math.log(max(1e-12, target_prob))
            bin_idx = min(len(bins) - 1, int(conf * len(bins)))
            bins[bin_idx].append((conf, correct))
        total = len(samples)
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
        return ece, nll_sum / total

    def fit_temperature(self, samples: list[CalibrationSample], n_bins: int = 10) -> CalibrationFitReport:
        if not samples:
            return CalibrationFitReport(
                best_temperature=1.0,
                ece_before=0.0,
                ece_after=0.0,
                nll_before=0.0,
                nll_after=0.0,
                sample_count=0,
            )
        ece_before, nll_before = self.expected_calibration_error(samples, temperature=1.0, n_bins=n_bins)
        best_temp = 1.0
        best_nll = nll_before
        best_ece = ece_before
        best_obj = ece_before + 0.2 * nll_before
        for step in range(40, 405, 5):
            candidate_t = step / 100.0
            ece_t, nll_t = self.expected_calibration_error(samples, temperature=candidate_t, n_bins=n_bins)
            obj = ece_t + 0.2 * nll_t
            if obj < best_obj and nll_t <= nll_before + 0.05:
                best_temp = candidate_t
                best_nll = nll_t
                best_ece = ece_t
                best_obj = obj
        return CalibrationFitReport(
            best_temperature=round(best_temp, 4),
            ece_before=round(ece_before, 6),
            ece_after=round(best_ece, 6),
            nll_before=round(nll_before, 6),
            nll_after=round(best_nll, 6),
            sample_count=len(samples),
        )

    def calibrate_candidate(
        self,
        scored: ScoredShowCandidate,
        temperature: float,
        ood_entropy_ceiling: float,
        min_confidence_floor: float,
    ) -> CalibratedShowScore:
        temp = max(0.05, float(temperature))
        scaled_logit = scored.raw_logit / temp
        prob = stable_sigmoid(scaled_logit)
        # Multi-head pseudo-logit for local uncertainty estimation (pointwise, batch-invariant)
        local_heads = (scored.raw_logit, scored.debiased_cvr * 2.0 - 0.5, -abs(scored.raw_logit) * 0.25)
        head_probs = stable_softmax(local_heads, temperature=temp)
        entropy = -sum(p * math.log(max(1e-12, p)) for p in head_probs)
        ood_by_feature = scored.is_anomalous or abs(scored.raw_logit) > 20.0
        ood_by_entropy = entropy > ood_entropy_ceiling
        low_conf = prob < min_confidence_floor
        if ood_by_feature or ood_by_entropy:
            reason = "ood_extreme_feature" if ood_by_feature else "ood_high_entropy"
            fallback_prob = min(min_confidence_floor, 0.12)
            return CalibratedShowScore(
                scored=scored,
                calibrated_cvr=round(fallback_prob, 6),
                entropy_proxy=round(entropy, 6),
                ood_rejected=True,
                fallback_reason=reason,
            )
        if low_conf:
            return CalibratedShowScore(
                scored=scored,
                calibrated_cvr=round(min_confidence_floor * 0.85, 6),
                entropy_proxy=round(entropy, 6),
                ood_rejected=False,
                fallback_reason="low_confidence_floor_clamp",
            )
        return CalibratedShowScore(
            scored=scored,
            calibrated_cvr=round(prob, 6),
            entropy_proxy=round(entropy, 6),
            ood_rejected=False,
            fallback_reason="",
        )
