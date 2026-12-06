from __future__ import annotations

import math

from theater_stage_rank.curtain_decay_model.contracts import CurtainDecayResult, StageTimeWindow
from theater_stage_rank.stage_policy_store.contracts import CurtainDecayConfig
from theater_stage_rank.ticket_cvr_calibrator.contracts import CalibratedShowScore


class CurtainCountdownEngine:
    """Half-open curtain window filter and urgency decay calculator with versioned cache."""

    def __init__(self) -> None:
        self._cache_key: tuple[int, str] | None = None
        self._decay_lut: dict[int, float] = {}
        self.cache_invalidations: int = 0

    def ensure_cache_for_policy(self, version_id: int, config_hash: str, cfg: CurtainDecayConfig) -> None:
        target_key = (version_id, config_hash)
        if self._cache_key == target_key:
            return
        self._decay_lut.clear()
        for hour_bucket in range(0, 169):
            base_decay = math.pow(0.5, hour_bucket / cfg.half_life_hours)
            boost = cfg.urgent_boost if hour_bucket <= int(cfg.urgent_window_hours) else 0.0
            self._decay_lut[hour_bucket] = round(base_decay + boost, 6)
        self._cache_key = target_key
        self.cache_invalidations += 1

    @staticmethod
    def build_session_windows(anchor_ts: int) -> tuple[StageTimeWindow, ...]:
        return (
            StageTimeWindow("matinee_urgent", anchor_ts, anchor_ts + 6 * 3600),
            StageTimeWindow("evening_prime", anchor_ts + 6 * 3600, anchor_ts + 24 * 3600),
            StageTimeWindow("upcoming_week", anchor_ts + 24 * 3600, anchor_ts + 168 * 3600),
        )

    @staticmethod
    def classify_window(windows: tuple[StageTimeWindow, ...], curtain_ts: int) -> str:
        for win in windows:
            if win.contains(curtain_ts):
                return win.label
        return "far_horizon"

    def evaluate_item(
        self,
        item: CalibratedShowScore,
        now_ts: int,
        cfg: CurtainDecayConfig,
        version_id: int,
        config_hash: str,
        windows: tuple[StageTimeWindow, ...],
    ) -> CurtainDecayResult:
        self.ensure_cache_for_policy(version_id, config_hash, cfg)
        show = item.scored.candidate
        delta_seconds = show.curtain_ts - now_ts
        if delta_seconds <= 0:
            return CurtainDecayResult(
                calibrated=item,
                hours_to_curtain=round(delta_seconds / 3600.0, 4),
                urgency_multiplier=0.0,
                urgency_adjusted_score=0.0,
                is_eligible=False,
                exclusion_reason="curtain_started_or_expired",
                window_label="expired",
                policy_version=version_id,
                policy_hash=config_hash,
            )
        if show.remaining_seats < cfg.min_remaining_seats:
            return CurtainDecayResult(
                calibrated=item,
                hours_to_curtain=round(delta_seconds / 3600.0, 4),
                urgency_multiplier=0.0,
                urgency_adjusted_score=0.0,
                is_eligible=False,
                exclusion_reason="sold_out",
                window_label=self.classify_window(windows, show.curtain_ts),
                policy_version=version_id,
                policy_hash=config_hash,
            )
        hours = delta_seconds / 3600.0
        base_decay = math.pow(0.5, hours / cfg.half_life_hours)
        urgent_extra = cfg.urgent_boost if hours <= cfg.urgent_window_hours else 0.0
        multiplier = 0.65 + 0.55 * base_decay + urgent_extra
        if item.ood_rejected:
            multiplier *= 0.5
        adjusted = item.calibrated_cvr * multiplier
        return CurtainDecayResult(
            calibrated=item,
            hours_to_curtain=round(hours, 4),
            urgency_multiplier=round(multiplier, 6),
            urgency_adjusted_score=round(adjusted, 6),
            is_eligible=True,
            exclusion_reason="",
            window_label=self.classify_window(windows, show.curtain_ts),
            policy_version=version_id,
            policy_hash=config_hash,
        )
