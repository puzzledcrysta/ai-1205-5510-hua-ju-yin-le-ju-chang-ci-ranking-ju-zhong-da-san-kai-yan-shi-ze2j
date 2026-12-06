from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CurtainRankEvalReport:
    request_id: str
    status_code: str
    ndcg_at_k: float
    mrr: float
    genre_entropy: float
    ranked_count: int
    excluded_count: int
    ood_rejected_count: int
    empty_relevant_buckets: int
    policy_version: int
    policy_hash: str
    ranked_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AuditEventRecord:
    audit_id: int
    request_id: str
    policy_id: str
    version_id: int
    config_hash: str
    status_code: str
    metrics: dict[str, object]
    ranked_ids: list[str]
    created_at: int
