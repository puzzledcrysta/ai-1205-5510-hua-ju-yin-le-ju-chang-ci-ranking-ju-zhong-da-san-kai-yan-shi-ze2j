from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
from typing import Any, Iterable, Mapping

from theater_stage_rank.core.stage_ledger import InvalidShowInputError
from theater_stage_rank.stage_policy_store.contracts import CityCapacityDecision, StagePolicySnapshot

# Wrapper keys accepted by the public go-live entry points. A new city may describe
# its theatre composition either as a capacity map or as a list of actual venues.
CAPACITY_KEYS: tuple[str, ...] = (
    "city_venue_capacity",
    "venue_capacity",
    "venue_capacities",
    "venue_composition",
    "city_venues",
    "venues",
)


def _as_non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise InvalidShowInputError(f"{label} must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidShowInputError(f"{label} must be a non-negative integer") from exc
    if parsed < 0:
        raise InvalidShowInputError(f"{label} must be a non-negative integer")
    return parsed


def normalize_venue_capacity(raw: Any) -> dict[str, int]:
    """Normalize several city theatre-composition shapes into ``venue_type -> slots``.

    Accepted shapes:
    - ``{"grand_theatre": 4, "musical_hall": 2}`` (explicit carrying capacity)
    - ``{"grand_theatre": ["venue_a", "venue_b"]}`` (a list is counted as venue count)
    - ``[{"venue_type": "grand_theatre", "capacity": 3}, ...]``
    - ``["grand_theatre", "grand_theatre", "musical_hall"]``
    - ``{"venues": [...]}`` / ``{"venue_composition": [...]}`` wrapped forms
    """

    if raw is None:
        raise InvalidShowInputError("city venue composition is required to adjudicate city go-live")
    if isinstance(raw, Mapping):
        for key in CAPACITY_KEYS:
            if key in raw:
                return normalize_venue_capacity(raw[key])
        return _normalize_mapping(raw)
    if isinstance(raw, (list, tuple, set, frozenset)):
        return _normalize_sequence(raw)
    raise InvalidShowInputError("city venue composition must be a mapping or a sequence")


def _normalize_mapping(raw: Mapping[Any, Any]) -> dict[str, int]:
    capacity: dict[str, int] = {}
    for venue_type_raw, value in raw.items():
        venue_type = str(venue_type_raw).strip()
        if not venue_type:
            raise InvalidShowInputError("venue_type names must be non-empty")
        if isinstance(value, (list, tuple, set, frozenset)):
            count = len(value)
        elif isinstance(value, Mapping):
            count = _as_non_negative_int(
                value.get("capacity", value.get("slots", value.get("count", len(value)))),
                f"capacity for {venue_type}",
            )
        else:
            count = _as_non_negative_int(value, f"capacity for {venue_type}")
        capacity[venue_type] = capacity.get(venue_type, 0) + count
    return capacity


def _normalize_sequence(items: Iterable[Any]) -> dict[str, int]:
    capacity: dict[str, int] = {}
    for index, item in enumerate(items):
        if isinstance(item, str):
            venue_type = item.strip()
            count = 1
        elif isinstance(item, Mapping):
            venue_type = str(item.get("venue_type") or item.get("type") or item.get("venue") or "").strip()
            slots_raw = item.get("capacity", item.get("slots", item.get("count", 1)))
            count = _as_non_negative_int(slots_raw, f"venues[{index}].capacity")
        else:
            raise InvalidShowInputError(f"venue composition entry {index} must be a string or mapping")
        if not venue_type:
            raise InvalidShowInputError(f"venue composition entry {index} has an empty venue_type")
        capacity[venue_type] = capacity.get(venue_type, 0) + count
    return capacity


def allocate_slots(total_slots: int, shares: Mapping[str, float]) -> dict[str, int]:
    """Hamilton largest-remainder allocation matching the venue quota engine's tie-break."""

    slots = max(0, int(total_slots))
    clean = {str(k): Decimal(str(max(0.0, float(v)))) for k, v in sorted(shares.items()) if float(v) > 0.0}
    if slots == 0 or not clean:
        return {str(k): 0 for k in sorted(shares.keys())}
    weight_sum = sum(clean.values(), Decimal("0"))
    floors: dict[str, int] = {}
    remainders: dict[str, Decimal] = {}
    for venue_type, weight in clean.items():
        exact = (Decimal(slots) * weight) / weight_sum
        floored = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        floors[venue_type] = floored
        remainders[venue_type] = exact - Decimal(floored)
    remaining = slots - sum(floors.values())
    ranked = sorted(clean.keys(), key=lambda vt: (-remainders[vt], -clean[vt], vt))
    for idx in range(remaining):
        floors[ranked[idx % len(ranked)]] += 1
    allocation = {str(k): 0 for k in sorted(shares.keys())}
    allocation.update(floors)
    return allocation


def evaluate_city_capacity(
    city_policy_id: str,
    source_snapshot: StagePolicySnapshot,
    city_venue_capacity: Any,
    total_slots: int | None = None,
) -> CityCapacityDecision:
    """Decide whether a new city's theatre mix can carry the source city's quota.

    The source quota allocates integer slots per venue type. A city can inherit the
    source policy only when every venue type receiving a slot is present with at
    least that many carrying slots. Otherwise go-live must be blocked instead of
    silently producing a mismatched theatre ratio.
    """

    capacity = normalize_venue_capacity(city_venue_capacity)
    quota_cfg = source_snapshot.venue_quota
    effective_slots = quota_cfg.total_slots if total_slots is None else max(0, int(total_slots))
    required = allocate_slots(effective_slots, quota_cfg.venue_shares)
    required_positive = {vt: slots for vt, slots in required.items() if slots > 0}

    missing = [vt for vt, slots in required_positive.items() if capacity.get(vt, 0) <= 0]
    shortfalls = [
        vt
        for vt, slots in required_positive.items()
        if vt not in missing and capacity.get(vt, 0) < slots
    ]
    compatible = not missing and not shortfalls
    if compatible:
        reason = "city_capacity_carries_source_quota"
    elif missing:
        reason = "missing_required_venue_types"
    else:
        reason = "insufficient_venue_capacity"

    return CityCapacityDecision(
        city_policy_id=city_policy_id,
        source_policy_id=source_snapshot.policy_id,
        source_version_id=source_snapshot.version_id,
        source_config_hash=source_snapshot.config_hash,
        compatible=compatible,
        required_allocations=required_positive,
        available_capacity={vt: capacity.get(vt, 0) for vt in sorted(required_positive)},
        missing_venue_types=tuple(sorted(missing)),
        capacity_shortfalls=tuple(sorted(shortfalls)),
        reason=reason,
    )
