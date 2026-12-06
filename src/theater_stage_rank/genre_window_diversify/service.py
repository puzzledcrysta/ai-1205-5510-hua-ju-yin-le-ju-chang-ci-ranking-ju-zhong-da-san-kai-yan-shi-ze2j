from __future__ import annotations

from theater_stage_rank.curtain_decay_model.contracts import CurtainDecayResult
from theater_stage_rank.genre_window_diversify.contracts import DiversifyBatchSummary
from theater_stage_rank.genre_window_diversify.sliding_diversifier import SlidingGenreDiversifier
from theater_stage_rank.stage_policy_store.contracts import GenreWindowConfig, StagePolicySnapshot


class GenreWindowDiversifyService:
    """Public service for sliding-window genre diversification and deterministic rule conflict handling."""

    def __init__(self) -> None:
        self._diversifier = SlidingGenreDiversifier()

    @property
    def cache_invalidations(self) -> int:
        return self._diversifier.cache_invalidations

    def diversify_shows(
        self,
        decay_results: list[CurtainDecayResult],
        policy: StagePolicySnapshot | None = None,
        top_k: int | None = None,
    ) -> DiversifyBatchSummary:
        if policy is not None:
            cfg = policy.genre_window
            urgent_hours = policy.curtain_decay.urgent_window_hours
            ver = policy.version_id
            cfg_hash = policy.config_hash
        else:
            cfg = GenreWindowConfig(
                window_size=4,
                max_per_genre_in_window=2,
                rule_priorities=dict(SlidingGenreDiversifier.DEFAULT_PRIORITIES),
            )
            urgent_hours = 6.0
            ver = 0
            cfg_hash = "default"
        return self._diversifier.diversify(
            items=decay_results,
            cfg=cfg,
            urgent_hours=urgent_hours,
            version_id=ver,
            config_hash=cfg_hash,
            top_k=top_k,
        )
