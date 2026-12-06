from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, ROUND_FLOOR

from theater_stage_rank.genre_window_diversify.contracts import DiversifiedShowSlot
from theater_stage_rank.stage_policy_store.contracts import VenueQuotaConfig
from theater_stage_rank.venue_quota_balancer.contracts import (
    QuotaAllocationPlan,
    VenueBalancedResult,
    VenueQuotaEntry,
)


class LargestRemainderQuotaEngine:
    """Hamilton largest-remainder venue slot allocator with strict conservation."""

    def __init__(self) -> None:
        self._cache_key: tuple[int, str, int] | None = None
        self._cached_plan: QuotaAllocationPlan | None = None
        self.cache_invalidations: int = 0

    @staticmethod
    def allocate_integer_slots(
        total_slots: int,
        weights: dict[str, float],
        version_id: int,
        config_hash: str,
    ) -> QuotaAllocationPlan:
        slots = max(0, int(total_slots))
        clean_weights = {k: Decimal(str(max(0.0, v))) for k, v in sorted(weights.items()) if v > 0.0}
        if slots == 0 or not clean_weights:
            empty_entries = {
                k: VenueQuotaEntry(
                    venue_type=k,
                    share_weight=float(v),
                    exact_quota="0",
                    allocated_slots=0,
                    remainder_fraction="0",
                )
                for k, v in sorted(weights.items())
            }
            return QuotaAllocationPlan(
                total_slots=slots,
                allocated_sum=0,
                conserved=(slots == 0),
                entries=empty_entries,
                policy_version=version_id,
                policy_hash=config_hash,
            )

        weight_sum = sum(clean_weights.values(), Decimal("0"))
        exact_map: dict[str, Decimal] = {}
        floor_map: dict[str, int] = {}
        rem_map: dict[str, Decimal] = {}

        for venue_type, weight_dec in clean_weights.items():
            exact = (Decimal(slots) * weight_dec) / weight_sum
            floored = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            exact_map[venue_type] = exact
            floor_map[venue_type] = floored
            rem_map[venue_type] = exact - Decimal(floored)

        remaining = slots - sum(floor_map.values())
        ranked_by_rem = sorted(
            clean_weights.keys(),
            key=lambda vt: (-rem_map[vt], -clean_weights[vt], vt),
        )
        for idx in range(remaining):
            target_vt = ranked_by_rem[idx % len(ranked_by_rem)]
            floor_map[target_vt] += 1

        entries: dict[str, VenueQuotaEntry] = {}
        for vt in sorted(weights.keys()):
            if vt in clean_weights:
                entries[vt] = VenueQuotaEntry(
                    venue_type=vt,
                    share_weight=float(clean_weights[vt]),
                    exact_quota=str(exact_map[vt].quantize(Decimal("0.0001"))),
                    allocated_slots=floor_map[vt],
                    remainder_fraction=str(rem_map[vt].quantize(Decimal("0.0001"))),
                )
            else:
                entries[vt] = VenueQuotaEntry(
                    venue_type=vt,
                    share_weight=0.0,
                    exact_quota="0.0000",
                    allocated_slots=0,
                    remainder_fraction="0.0000",
                )

        allocated_sum = sum(e.allocated_slots for e in entries.values())
        return QuotaAllocationPlan(
            total_slots=slots,
            allocated_sum=allocated_sum,
            conserved=(allocated_sum == slots),
            entries=entries,
            policy_version=version_id,
            policy_hash=config_hash,
        )

    def get_or_build_plan(
        self,
        cfg: VenueQuotaConfig,
        target_slots: int | None,
        version_id: int,
        config_hash: str,
    ) -> QuotaAllocationPlan:
        effective_slots = cfg.total_slots if target_slots is None else max(0, int(target_slots))
        cache_key = (version_id, config_hash, effective_slots)
        if self._cache_key == cache_key and self._cached_plan is not None:
            return self._cached_plan
        plan = self.allocate_integer_slots(
            total_slots=effective_slots,
            weights=cfg.venue_shares,
            version_id=version_id,
            config_hash=config_hash,
        )
        self._cache_key = cache_key
        self._cached_plan = plan
        self.cache_invalidations += 1
        return plan

    def rebalance_slots(
        self,
        diversified_slots: list[DiversifiedShowSlot],
        cfg: VenueQuotaConfig,
        version_id: int,
        config_hash: str,
        target_slots: int | None = None,
    ) -> VenueBalancedResult:
        requested = len(diversified_slots) if target_slots is None else min(len(diversified_slots), max(0, target_slots))
        plan = self.get_or_build_plan(
            cfg=cfg,
            target_slots=requested,
            version_id=version_id,
            config_hash=config_hash,
        )
        selected: list[DiversifiedShowSlot] = []
        deferred: list[DiversifiedShowSlot] = []
        venue_counts: dict[str, int] = {}

        for slot in diversified_slots:
            if len(selected) >= requested:
                break
            vt = slot.decay_result.calibrated.scored.candidate.venue_type
            cap = plan.entries[vt].allocated_slots if vt in plan.entries else requested
            used = venue_counts.get(vt, 0)
            if used < cap:
                selected.append(slot)
                venue_counts[vt] = used + 1
            else:
                deferred.append(slot)

        backfilled = 0
        for slot in deferred:
            if len(selected) >= requested:
                break
            vt = slot.decay_result.calibrated.scored.candidate.venue_type
            selected.append(slot)
            venue_counts[vt] = venue_counts.get(vt, 0) + 1
            backfilled += 1

        renumbered = [
            replace(slot, rank_position=idx + 1)
            for idx, slot in enumerate(selected)
        ]
        return VenueBalancedResult(
            final_slots=renumbered,
            quota_plan=plan,
            venue_counts=venue_counts,
            overflow_backfilled=backfilled,
        )
