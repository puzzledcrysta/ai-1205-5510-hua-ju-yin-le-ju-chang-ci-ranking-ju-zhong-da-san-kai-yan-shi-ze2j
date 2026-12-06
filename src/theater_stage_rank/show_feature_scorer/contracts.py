from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from theater_stage_rank.core.stage_ledger import InvalidShowInputError


@dataclass(frozen=True)
class ShowCandidate:
    show_id: str
    title: str
    genre: str
    venue_type: str
    venue_id: str
    curtain_ts: int
    remaining_seats: int
    total_seats: int
    exposure_pos: int
    historical_cvr: float
    cast_popularity: float
    price_fit: float
    venue_rating: float
    distance_km: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ShowCandidate":
        show_id = str(raw.get("show_id", "")).strip()
        if not show_id:
            raise InvalidShowInputError("Show candidate missing show_id")
        total_seats = max(1, int(raw.get("total_seats", 100)))
        remaining_seats = max(0, int(raw.get("remaining_seats", 0)))
        exposure_pos = max(1, int(raw.get("exposure_pos", 1)))
        numeric_fields = {
            "historical_cvr": float(raw.get("historical_cvr", 0.0)),
            "cast_popularity": float(raw.get("cast_popularity", 0.0)),
            "price_fit": float(raw.get("price_fit", 0.0)),
            "venue_rating": float(raw.get("venue_rating", 0.0)),
            "distance_km": float(raw.get("distance_km", 0.0)),
        }
        for fname, val in numeric_fields.items():
            if not math.isfinite(val):
                raise InvalidShowInputError(f"Non-finite {fname} for show {show_id}")
        return cls(
            show_id=show_id,
            title=str(raw.get("title", show_id)),
            genre=str(raw.get("genre", "unknown")).strip().lower(),
            venue_type=str(raw.get("venue_type", "general_stage")).strip().lower(),
            venue_id=str(raw.get("venue_id", "unknown_venue")).strip(),
            curtain_ts=int(raw.get("curtain_ts", 0)),
            remaining_seats=remaining_seats,
            total_seats=total_seats,
            exposure_pos=exposure_pos,
            historical_cvr=numeric_fields["historical_cvr"],
            cast_popularity=numeric_fields["cast_popularity"],
            price_fit=numeric_fields["price_fit"],
            venue_rating=numeric_fields["venue_rating"],
            distance_km=max(0.0, numeric_fields["distance_km"]),
        )


@dataclass(frozen=True)
class ScoredShowCandidate:
    candidate: ShowCandidate
    debiased_cvr: float
    ips_weight: float
    raw_logit: float
    feature_vector: dict[str, float] = field(default_factory=dict)
    is_anomalous: bool = False
