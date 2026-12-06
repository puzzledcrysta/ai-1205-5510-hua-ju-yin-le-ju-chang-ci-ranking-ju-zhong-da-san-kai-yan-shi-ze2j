from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from theater_stage_rank.core.stage_ledger import StageLedgerDB, read_json_file
from theater_stage_rank.stage_policy_store.capacity import evaluate_city_capacity
from theater_stage_rank.stage_policy_store.contracts import (
    CityCapacityDecision,
    PolicyRevisionMeta,
    StagePolicySnapshot,
)
from theater_stage_rank.stage_policy_store.policy_journal import DEFAULT_MAIN_POLICY_ID, StagePolicyJournal


class StagePolicyStoreService:
    """Public facade for stage policy revisions, optimistic locking, and listener notification."""

    def __init__(
        self,
        db: StageLedgerDB,
        snapshot_path: Path | str,
        main_policy_id: str = DEFAULT_MAIN_POLICY_ID,
    ) -> None:
        self._journal = StagePolicyJournal(db=db, snapshot_path=snapshot_path, main_policy_id=main_policy_id)
        self._listeners: list[Callable[[StagePolicySnapshot], None]] = []

    @property
    def main_policy_id(self) -> str:
        return self._journal.main_policy_id

    def register_listener(self, callback: Callable[[StagePolicySnapshot], None]) -> None:
        self._listeners.append(callback)

    def _notify_listeners(self, snapshot: StagePolicySnapshot) -> None:
        for cb in self._listeners:
            cb(snapshot)

    def snapshot_path_for(self, policy_id: str) -> Path:
        return self._journal.snapshot_path_for(policy_id)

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

    def evaluate_city_capacity(
        self,
        city_policy_id: str,
        city_venue_capacity: Any,
        source_policy_id: str | None = None,
        total_slots: int | None = None,
    ) -> CityCapacityDecision:
        """Dry-run the go-live capacity adjudication without creating a city revision."""

        source_id = source_policy_id or self.main_policy_id
        source_snapshot = self._journal.fetch_active(source_id)
        return evaluate_city_capacity(
            city_policy_id=city_policy_id,
            source_snapshot=source_snapshot,
            city_venue_capacity=city_venue_capacity,
            total_slots=total_slots,
        )

    def provision_city_policy(
        self,
        city_policy_id: str,
        city_venue_capacity: Any,
        source_policy_id: str | None = None,
        expected_version: int = 0,
        operator_note: str = "city_go_live_inherited",
        timestamp_ts: int | None = None,
    ) -> tuple[StagePolicySnapshot, CityCapacityDecision]:
        """Open sales for a new city, either inheriting the source policy or blocking go-live."""

        source_id = source_policy_id or self.main_policy_id
        snapshot, decision = self._journal.provision_inherited_city(
            city_policy_id=city_policy_id,
            source_policy_id=source_id,
            city_venue_capacity=city_venue_capacity,
            expected_version=expected_version,
            operator_note=operator_note,
            timestamp_ts=timestamp_ts,
        )
        self._notify_listeners(snapshot)
        return snapshot, decision

    def current_policy(self, policy_id: str | None = None) -> StagePolicySnapshot:
        return self._journal.fetch_active(policy_id or self.main_policy_id)

    def try_current_policy(self, policy_id: str) -> StagePolicySnapshot | None:
        return self._journal.try_fetch_active(policy_id)

    def read_back_snapshot(self, policy_id: str | None = None) -> dict[str, Any] | None:
        """Read the persisted snapshot artifact so callers can verify the effective version.

        If the artifact is missing or lags the active database revision, it is
        regenerated from the active revision before being returned.
        """

        resolved = policy_id or self.main_policy_id
        payload = self._journal.read_snapshot_file(resolved)
        active = self._journal.fetch_active(resolved)
        if payload is None or str(payload.get("config_hash")) != active.config_hash:
            self._journal.write_active_snapshot(resolved)
            payload = self._journal.read_snapshot_file(resolved)
        return payload

    def revision_history(self, policy_id: str | None = None) -> list[PolicyRevisionMeta]:
        return self._journal.list_revisions(policy_id or self.main_policy_id)
