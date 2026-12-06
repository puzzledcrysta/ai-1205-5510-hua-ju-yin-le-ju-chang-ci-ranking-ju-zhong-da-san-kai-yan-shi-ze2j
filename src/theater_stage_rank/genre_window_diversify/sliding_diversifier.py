from __future__ import annotations

from theater_stage_rank.curtain_decay_model.contracts import CurtainDecayResult
from theater_stage_rank.genre_window_diversify.contracts import (
    DiversifiedShowSlot,
    DiversifyBatchSummary,
    RuleConflictRecord,
)
from theater_stage_rank.stage_policy_store.contracts import GenreWindowConfig


class SlidingGenreDiversifier:
    """Sliding-window genre diversifier with deterministic rule-priority conflict resolution."""

    DEFAULT_PRIORITIES: dict[str, int] = {
        "sold_out_veto": 100,
        "curtain_urgent_lock": 80,
        "genre_window_cap": 60,
        "venue_repeat_damp": 40,
    }

    def __init__(self) -> None:
        self._cache_key: tuple[int, str] | None = None
        self._ordered_priorities: list[tuple[str, int]] = []
        self.cache_invalidations: int = 0

    def _refresh_rule_cache(self, version_id: int, config_hash: str, cfg: GenreWindowConfig) -> dict[str, int]:
        key = (version_id, config_hash)
        merged = dict(self.DEFAULT_PRIORITIES)
        merged.update(cfg.rule_priorities)
        if self._cache_key != key:
            self._ordered_priorities = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
            self._cache_key = key
            self.cache_invalidations += 1
        return dict(self._ordered_priorities)

    @staticmethod
    def _resolve_candidate_rules(
        item: CurtainDecayResult,
        genre_breached: bool,
        venue_repeated: bool,
        priority_map: dict[str, int],
        urgent_hours: float,
    ) -> tuple[float, RuleConflictRecord | None]:
        show = item.calibrated.scored.candidate
        triggered: list[str] = []
        if not item.is_eligible:
            triggered.append("sold_out_veto")
        if 0.0 < item.hours_to_curtain <= urgent_hours:
            triggered.append("curtain_urgent_lock")
        if genre_breached:
            triggered.append("genre_window_cap")
        if venue_repeated:
            triggered.append("venue_repeat_damp")

        if not triggered:
            return item.urgency_adjusted_score, None

        ranked_rules = sorted(
            triggered,
            key=lambda rule: (-priority_map.get(rule, 0), rule),
        )
        winner = ranked_rules[0]
        win_prio = priority_map.get(winner, 0)
        score = item.urgency_adjusted_score
        if winner == "sold_out_veto":
            score = 0.0
        elif winner == "curtain_urgent_lock":
            # Urgent lock preserves eligibility and softens downstream damping
            if genre_breached:
                score *= 0.92
        elif winner == "genre_window_cap":
            score *= 0.62
        elif winner == "venue_repeat_damp":
            score *= 0.85

        conflict = RuleConflictRecord(
            show_id=show.show_id,
            triggered_rules=tuple(ranked_rules),
            winning_rule=winner,
            winning_priority=win_prio,
            reason_summary=f"{winner}(prio={win_prio}) over {','.join(ranked_rules)}",
        )
        return round(score, 6), conflict

    def diversify(
        self,
        items: list[CurtainDecayResult],
        cfg: GenreWindowConfig,
        urgent_hours: float,
        version_id: int,
        config_hash: str,
        top_k: int | None = None,
    ) -> DiversifyBatchSummary:
        priority_map = self._refresh_rule_cache(version_id, config_hash, cfg)
        eligible = [item for item in items if item.is_eligible]
        excluded = [item for item in items if not item.is_eligible]

        # Canonical initial order guarantees permutation invariance regardless of input shuffling
        remaining = sorted(
            eligible,
            key=lambda x: (
                -x.urgency_adjusted_score,
                x.hours_to_curtain,
                x.calibrated.scored.candidate.show_id,
            ),
        )
        limit = len(remaining) if top_k is None else max(0, min(int(top_k), len(remaining)))
        selected: list[DiversifiedShowSlot] = []
        conflicts: list[RuleConflictRecord] = []
        recent_genres: list[str] = []
        recent_venues: list[str] = []
        win_span = max(1, cfg.window_size)
        genre_cap = max(1, cfg.max_per_genre_in_window)

        for rank_idx in range(1, limit + 1):
            window_slice = recent_genres[-(win_span - 1) :] if win_span > 1 else []
            last_venue = recent_venues[-1] if recent_venues else ""
            best_idx = 0
            best_key: tuple[float, float, str] | None = None
            best_score = 0.0
            best_conflict: RuleConflictRecord | None = None
            best_genre_count = 0
            best_demoted = False

            for idx, cand in enumerate(remaining):
                show = cand.calibrated.scored.candidate
                in_win_count = sum(1 for g in window_slice if g == show.genre)
                genre_breached = in_win_count >= genre_cap
                venue_repeated = bool(last_venue and show.venue_id == last_venue)
                adj_score, conflict = self._resolve_candidate_rules(
                    item=cand,
                    genre_breached=genre_breached,
                    venue_repeated=venue_repeated,
                    priority_map=priority_map,
                    urgent_hours=urgent_hours,
                )
                sort_key = (-adj_score, cand.hours_to_curtain, show.show_id)
                if best_key is None or sort_key < best_key:
                    best_key = sort_key
                    best_idx = idx
                    best_score = adj_score
                    best_conflict = conflict
                    best_genre_count = in_win_count + 1
                    best_demoted = genre_breached or venue_repeated

            chosen = remaining.pop(best_idx)
            chosen_show = chosen.calibrated.scored.candidate
            recent_genres.append(chosen_show.genre)
            recent_venues.append(chosen_show.venue_id)
            if best_conflict is not None:
                conflicts.append(best_conflict)
            selected.append(
                DiversifiedShowSlot(
                    rank_position=rank_idx,
                    decay_result=chosen,
                    effective_score=best_score,
                    window_genre_count=best_genre_count,
                    was_demoted=best_demoted,
                    conflict_record=best_conflict,
                )
            )

        return DiversifyBatchSummary(
            ordered_slots=selected,
            excluded_items=excluded,
            conflicts=conflicts,
            policy_version=version_id,
            policy_hash=config_hash,
        )
