from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CurtainDecayConfig:
    half_life_hours: float
    urgent_window_hours: float
    urgent_boost: float
    min_remaining_seats: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CurtainDecayConfig":
        return cls(
            half_life_hours=max(0.25, float(raw.get("half_life_hours", 18.0))),
            urgent_window_hours=max(0.0, float(raw.get("urgent_window_hours", 6.0))),
            urgent_boost=float(raw.get("urgent_boost", 0.42)),
            min_remaining_seats=max(1, int(raw.get("min_remaining_seats", 1))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_life_hours": self.half_life_hours,
            "urgent_window_hours": self.urgent_window_hours,
            "urgent_boost": self.urgent_boost,
            "min_remaining_seats": self.min_remaining_seats,
        }


@dataclass(frozen=True)
class GenreWindowConfig:
    window_size: int
    max_per_genre_in_window: int
    rule_priorities: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GenreWindowConfig":
        priorities = {str(k): int(v) for k, v in dict(raw.get("rule_priorities", {})).items()}
        return cls(
            window_size=max(1, int(raw.get("window_size", 4))),
            max_per_genre_in_window=max(1, int(raw.get("max_per_genre_in_window", 2))),
            rule_priorities=priorities,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_size": self.window_size,
            "max_per_genre_in_window": self.max_per_genre_in_window,
            "rule_priorities": dict(sorted(self.rule_priorities.items())),
        }


@dataclass(frozen=True)
class VenueQuotaConfig:
    total_slots: int
    venue_shares: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VenueQuotaConfig":
        shares = {str(k): max(0.0, float(v)) for k, v in dict(raw.get("venue_shares", {})).items()}
        return cls(
            total_slots=max(0, int(raw.get("total_slots", 10))),
            venue_shares=shares,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "venue_shares": dict(sorted(self.venue_shares.items())),
        }


@dataclass(frozen=True)
class StagePolicySnapshot:
    policy_id: str
    version_id: int
    config_hash: str
    feature_weights: dict[str, float]
    ips_propensity_floor: float
    calibration_temperature: float
    ood_entropy_ceiling: float
    min_confidence_floor: float
    curtain_decay: CurtainDecayConfig
    genre_window: GenreWindowConfig
    venue_quota: VenueQuotaConfig
    origin_policy_id: str = ""
    origin_version_id: int = 0
    origin_config_hash: str = ""

    @property
    def inherited_from_other_city(self) -> bool:
        return bool(self.origin_policy_id) and self.origin_policy_id != self.policy_id

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "policy_id": self.policy_id,
            "version_id": self.version_id,
            "feature_weights": dict(sorted(self.feature_weights.items())),
            "ips_propensity_floor": self.ips_propensity_floor,
            "calibration_temperature": self.calibration_temperature,
            "ood_entropy_ceiling": self.ood_entropy_ceiling,
            "min_confidence_floor": self.min_confidence_floor,
            "curtain_decay": self.curtain_decay.to_dict(),
            "genre_window": self.genre_window.to_dict(),
            "venue_quota": self.venue_quota.to_dict(),
        }
        if self.origin_policy_id:
            payload["origin_policy_id"] = self.origin_policy_id
            payload["origin_version_id"] = self.origin_version_id
            payload["origin_config_hash"] = self.origin_config_hash
        return payload


@dataclass(frozen=True)
class PolicyRevisionMeta:
    policy_id: str
    version_id: int
    config_hash: str
    operator_note: str
    is_active: bool
    created_at: int
    origin_policy_id: str = ""
    origin_version_id: int = 0
    origin_config_hash: str = ""


@dataclass(frozen=True)
class CityCapacityDecision:
    """Verdict on whether a new city's theatre mix can carry the source city's quota."""

    city_policy_id: str
    source_policy_id: str
    source_version_id: int
    source_config_hash: str
    compatible: bool
    required_allocations: dict[str, int]
    available_capacity: dict[str, int]
    missing_venue_types: tuple[str, ...]
    capacity_shortfalls: tuple[str, ...]
    reason: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "city_policy_id": self.city_policy_id,
            "source_policy_id": self.source_policy_id,
            "source_version_id": self.source_version_id,
            "source_config_hash": self.source_config_hash,
            "compatible": self.compatible,
            "required_allocations": dict(sorted(self.required_allocations.items())),
            "available_capacity": dict(sorted(self.available_capacity.items())),
            "missing_venue_types": list(self.missing_venue_types),
            "capacity_shortfalls": list(self.capacity_shortfalls),
            "reason": self.reason,
        }
