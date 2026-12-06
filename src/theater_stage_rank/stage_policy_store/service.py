from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from theater_stage_rank.core.stage_ledger import StageLedgerDB, read_json_file
from theater_stage_rank.stage_policy_store.contracts import PolicyRevisionMeta, StagePolicySnapshot
from theater_stage_rank.stage_policy_store.policy_journal import StagePolicyJournal


class StagePolicyStoreService:
    """Public facade for stage policy revisions, optimistic locking, and listener notification."""

    def __init__(self, db: StageLedgerDB, snapshot_path: Path | str) -> None:
        self._journal = StagePolicyJournal(db=db, snapshot_path=snapshot_path)
        self._listeners: list[Callable[[StagePolicySnapshot], None]] = []

    def register_listener(self, callback: Callable[[StagePolicySnapshot], None]) -> None:
        self._listeners.append(callback)

    def _notify_listeners(self, snapshot: StagePolicySnapshot) -> None:
        for cb in self._listeners:
            cb(snapshot)

    def bootstrap_from_file(self, config_path: Path | str) -> StagePolicySnapshot:
        raw = read_json_file(config_path)
        snapshot = self._journal.seed_if_empty(raw, note="bootstrap_default")
        self._notify_listeners(snapshot)
        return snapshot

    def bootstrap_from_dict(self, raw_policy: dict[str, Any]) -> StagePolicySnapshot:
        snapshot = self._journal.seed_if_empty(raw_policy, note="bootstrap_inline")
        self._notify_listeners(snapshot)
        return snapshot

    def update_policy(
        self,
        policy_id: str,
        updates: dict[str, Any],
        expected_version: int,
        operator_note: str = "policy_update",
        timestamp_ts: int | None = None,
    ) -> StagePolicySnapshot:
        snapshot = self._journal.publish_revision(
            policy_id=policy_id,
            raw_updates=updates,
            expected_version=expected_version,
            operator_note=operator_note,
            timestamp_ts=timestamp_ts,
        )
        self._notify_listeners(snapshot)
        return snapshot

    def rollback_policy(
        self,
        policy_id: str,
        target_version: int,
        expected_active_version: int,
    ) -> StagePolicySnapshot:
        snapshot = self._journal.activate_version(
            policy_id=policy_id,
            target_version=target_version,
            expected_active_version=expected_active_version,
        )
        self._notify_listeners(snapshot)
        return snapshot

    def current_policy(self, policy_id: str = "city_stage_main") -> StagePolicySnapshot:
        return self._journal.fetch_active(policy_id)

    def revision_history(self, policy_id: str = "city_stage_main") -> list[PolicyRevisionMeta]:
        return self._journal.list_revisions(policy_id)
