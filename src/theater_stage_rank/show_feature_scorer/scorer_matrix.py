from __future__ import annotations

import math

from theater_stage_rank.show_feature_scorer.contracts import ScoredShowCandidate, ShowCandidate


class StageScorerMatrix:
    """Pointwise feature builder and IPS-debiased logit scorer (batch-invariant)."""

    DEFAULT_WEIGHTS: dict[str, float] = {
        "historical_cvr": 1.35,
        "cast_popularity": 0.65,
        "seat_scarcity": 0.90,
        "price_fit": 0.70,
        "venue_rating": 0.45,
        "distance_penalty": -0.55,
    }

    @staticmethod
    def compute_ips_weight(exposure_pos: int, propensity_floor: float) -> float:
        pos = max(1, int(exposure_pos))
        floor = min(1.0, max(0.01, float(propensity_floor)))
        propensity = max(floor, 1.0 / (1.0 + 0.35 * (pos - 1)))
        return min(6.0, 1.0 / propensity)

    @staticmethod
    def extract_item_features(candidate: ShowCandidate, ips_floor: float) -> tuple[dict[str, float], float, float, bool]:
        ips_weight = StageScorerMatrix.compute_ips_weight(candidate.exposure_pos, ips_floor)
        debiased_cvr = candidate.historical_cvr * (1.0 + 0.18 * math.log1p(ips_weight - 1.0))
        seat_ratio = candidate.remaining_seats / float(candidate.total_seats)
        scarcity_signal = 1.0 - min(1.0, max(0.0, seat_ratio))
        distance_penalty = math.log1p(candidate.distance_km) / 3.0
        features = {
            "historical_cvr": debiased_cvr,
            "cast_popularity": candidate.cast_popularity,
            "seat_scarcity": scarcity_signal,
            "price_fit": candidate.price_fit,
            "venue_rating": candidate.venue_rating,
            "distance_penalty": distance_penalty,
        }
        anomalous = any(
            abs(v) > 25.0
            for v in (
                candidate.historical_cvr,
                candidate.cast_popularity,
                candidate.price_fit,
                candidate.venue_rating,
            )
        )
        return features, debiased_cvr, ips_weight, anomalous

    def score_single(
        self,
        candidate: ShowCandidate,
        weights: dict[str, float] | None = None,
        ips_propensity_floor: float = 0.08,
    ) -> ScoredShowCandidate:
        active_weights = weights if weights else self.DEFAULT_WEIGHTS
        features, debiased_cvr, ips_weight, anomalous = self.extract_item_features(
            candidate,
            ips_floor=ips_propensity_floor,
        )
        raw_logit = 0.0
        for name, feat_val in features.items():
            raw_logit += float(active_weights.get(name, 0.0)) * feat_val
        if candidate.cast_popularity > 0.8 and candidate.price_fit > 0.75:
            raw_logit += 0.15
        return ScoredShowCandidate(
            candidate=candidate,
            debiased_cvr=round(debiased_cvr, 6),
            ips_weight=round(ips_weight, 6),
            raw_logit=raw_logit,
            feature_vector=features,
            is_anomalous=anomalous,
        )

    def score_batch(
        self,
        candidates: list[ShowCandidate],
        weights: dict[str, float] | None = None,
        ips_propensity_floor: float = 0.08,
    ) -> list[ScoredShowCandidate]:
        return [
            self.score_single(
                item,
                weights=weights,
                ips_propensity_floor=ips_propensity_floor,
            )
            for item in candidates
        ]
