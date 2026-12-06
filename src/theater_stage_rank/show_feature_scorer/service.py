from __future__ import annotations

from typing import Any

from theater_stage_rank.show_feature_scorer.contracts import ScoredShowCandidate, ShowCandidate
from theater_stage_rank.show_feature_scorer.scorer_matrix import StageScorerMatrix
from theater_stage_rank.stage_policy_store.contracts import StagePolicySnapshot


class ShowFeatureScorerService:
    """Public service for parsing show payloads and computing batch-invariant IPS logits."""

    def __init__(self) -> None:
        self._matrix = StageScorerMatrix()

    def parse_shows(self, raw_shows: list[dict[str, Any]]) -> list[ShowCandidate]:
        return [ShowCandidate.from_dict(item) for item in raw_shows]

    def score_candidates(
        self,
        candidates: list[ShowCandidate],
        policy: StagePolicySnapshot | None = None,
    ) -> list[ScoredShowCandidate]:
        weights = policy.feature_weights if policy is not None else None
        ips_floor = policy.ips_propensity_floor if policy is not None else 0.08
        return self._matrix.score_batch(
            candidates,
            weights=weights,
            ips_propensity_floor=ips_floor,
        )

    def score_single_show(
        self,
        candidate: ShowCandidate,
        policy: StagePolicySnapshot | None = None,
    ) -> ScoredShowCandidate:
        weights = policy.feature_weights if policy is not None else None
        ips_floor = policy.ips_propensity_floor if policy is not None else 0.08
        return self._matrix.score_single(
            candidate,
            weights=weights,
            ips_propensity_floor=ips_floor,
        )
