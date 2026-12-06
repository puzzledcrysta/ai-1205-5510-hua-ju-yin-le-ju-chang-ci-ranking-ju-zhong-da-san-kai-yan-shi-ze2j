from __future__ import annotations

from theater_stage_rank.curtain_decay_model.contracts import CurtainDecayResult, StageTimeWindow
from theater_stage_rank.curtain_decay_model.countdown_decay import CurtainCountdownEngine
from theater_stage_rank.stage_policy_store.contracts import CurtainDecayConfig, StagePolicySnapshot
from theater_stage_rank.ticket_cvr_calibrator.contracts import CalibratedShowScore


class CurtainDecayModelService:
    """Public service for curtain-time half-open window filtering and urgency decay."""

    def __init__(self) -> None:
        self._engine = CurtainCountdownEngine()

    @property
    def cache_invalidations(self) -> int:
        return self._engine.cache_invalidations

    def apply_curtain_decay(
        self,
        calibrated_items: list[CalibratedShowScore],
        now_ts: int,
        policy: StagePolicySnapshot | None = None,
    ) -> list[CurtainDecayResult]:
        if policy is not None:
            cfg = policy.curtain_decay
            ver = policy.version_id
            cfg_hash = policy.config_hash
        else:
            cfg = CurtainDecayConfig(
                half_life_hours=18.0,
                urgent_window_hours=6.0,
                urgent_boost=0.42,
                min_remaining_seats=1,
            )
            ver = 0
            cfg_hash = "default"
        windows = self._engine.build_session_windows(now_ts)
        return [
            self._engine.evaluate_item(
                item=item,
                now_ts=now_ts,
                cfg=cfg,
                version_id=ver,
                config_hash=cfg_hash,
                windows=windows,
            )
            for item in calibrated_items
        ]

    def partition_windows(self, anchor_ts: int, timestamps: list[int]) -> dict[str, int]:
        windows: tuple[StageTimeWindow, ...] = self._engine.build_session_windows(anchor_ts)
        counts: dict[str, int] = {w.label: 0 for w in windows}
        counts["far_horizon"] = 0
        counts["expired"] = 0
        for ts in timestamps:
            if ts < anchor_ts:
                counts["expired"] += 1
            else:
                label = self._engine.classify_window(windows, ts)
                counts[label] += 1
        return counts
