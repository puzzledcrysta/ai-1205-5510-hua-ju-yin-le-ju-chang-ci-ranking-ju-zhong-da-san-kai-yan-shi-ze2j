from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from theater_stage_rank import TheaterStagePipeline, default_config_path, default_sample_dir
from theater_stage_rank.core.stage_ledger import StageRankError, read_json_file


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _with_pipeline(db_arg: str | None, snapshot_arg: str | None, config_arg: str | None) -> tuple[TheaterStagePipeline, tempfile.TemporaryDirectory[str] | None]:
    if db_arg:
        db_path = Path(db_arg)
        snap_path = Path(snapshot_arg) if snapshot_arg else db_path.with_suffix(".snapshot.json")
        return TheaterStagePipeline(db_path=db_path, snapshot_path=snap_path, config_path=config_arg), None
    tmp_dir = tempfile.TemporaryDirectory(prefix="theater_stage_rank_")
    tmp_root = Path(tmp_dir.name)
    pipe = TheaterStagePipeline(
        db_path=tmp_root / "stage_rank.db",
        snapshot_path=tmp_root / "stage_policy_snapshot.json",
        config_path=config_arg or default_config_path(),
    )
    return pipe, tmp_dir


def handle_demo(args: argparse.Namespace) -> int:
    pipe, tmp_dir = _with_pipeline(args.db, args.snapshot, args.config)
    try:
        v1_result = pipe.run_sample_file("stage_shows_pool.json")
        cal_payload = read_json_file(default_sample_dir() / "calibration_records.json")
        fit_report = pipe.calibrator.fit_temperature(cal_payload["samples"])
        updated_policy = pipe.policy_store.update_policy(
            policy_id="city_stage_main",
            updates={
                "calibration_temperature": fit_report.best_temperature,
                "genre_window": {
                    "window_size": 3,
                    "max_per_genre_in_window": 1,
                    "rule_priorities": {
                        "sold_out_veto": 100,
                        "curtain_urgent_lock": 80,
                        "genre_window_cap": 60,
                        "venue_repeat_damp": 40,
                    },
                },
            },
            expected_version=1,
            operator_note="cli_demo_recalibrate",
        )
        v2_result = pipe.run_sample_file("stage_shows_pool.json")
        _emit(
            {
                "mode": "demo",
                "wal_mode": pipe.db.fetch_wal_mode(),
                "calibration_fit": asdict(fit_report),
                "v1_ranking": v1_result,
                "v2_policy_hash": updated_policy.config_hash,
                "v2_ranking": v2_result,
            }
        )
        return 0
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def handle_degraded(args: argparse.Namespace) -> int:
    pipe, tmp_dir = _with_pipeline(args.db, args.snapshot, args.config)
    try:
        degraded_result = pipe.run_sample_file("degraded_shows_pool.json")
        empty_pool_result = pipe.rank_pool(
            {"request_id": "req-empty-pool", "now_ts": 1733400000, "top_k": 5, "shows": [], "relevant_show_ids": []},
        )
        _emit(
            {
                "mode": "degraded",
                "degraded_pool_result": degraded_result,
                "empty_pool_result": empty_pool_result,
            }
        )
        return 0
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def handle_rank_shows(args: argparse.Namespace) -> int:
    pipe, tmp_dir = _with_pipeline(args.db, args.snapshot, args.config)
    try:
        payload = read_json_file(args.input_file)
        result = pipe.rank_pool(payload, policy_id=args.policy_id)
        _emit(result)
        return 0
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def handle_publish_policy(args: argparse.Namespace) -> int:
    pipe, tmp_dir = _with_pipeline(args.db, args.snapshot, args.config)
    try:
        updates = read_json_file(args.patch_file)
        snapshot = pipe.policy_store.update_policy(
            policy_id=args.policy_id,
            updates=updates,
            expected_version=args.expected_version,
            operator_note=args.note,
        )
        _emit(
            {
                "status": "published",
                "policy_id": snapshot.policy_id,
                "version_id": snapshot.version_id,
                "config_hash": snapshot.config_hash,
            }
        )
        return 0
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def handle_inspect_audit(args: argparse.Namespace) -> int:
    pipe, tmp_dir = _with_pipeline(args.db, args.snapshot, args.config)
    try:
        audits = [asdict(item) for item in pipe.auditor.recent_audits(limit=args.limit)]
        revisions = [asdict(item) for item in pipe.policy_store.revision_history(args.policy_id)]
        _emit({"revisions": revisions, "audits": audits})
        return 0
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="theater-stage-rank", description="Theater stage ranking & diversification CLI")
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database")
    parser.add_argument("--snapshot", default=None, help="Path to atomic JSON policy snapshot")
    parser.add_argument("--config", default=None, help="Path to default JSON policy file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full ranking and policy update demonstration")
    p_demo.set_defaults(handler=handle_demo)

    p_deg = sub.add_parser("degraded", help="Run boundary/OOD/empty degraded show scenario")
    p_deg.set_defaults(handler=handle_degraded)

    p_rank = sub.add_parser("rank-shows", help="Rank a candidate show JSON pool")
    p_rank.add_argument("--input-file", required=True, help="JSON file with candidate shows")
    p_rank.add_argument("--policy-id", default="city_stage_main")
    p_rank.set_defaults(handler=handle_rank_shows)

    p_pub = sub.add_parser("publish-policy", help="Publish a new stage policy revision")
    p_pub.add_argument("--patch-file", required=True, help="JSON patch file")
    p_pub.add_argument("--policy-id", default="city_stage_main")
    p_pub.add_argument("--expected-version", type=int, required=True)
    p_pub.add_argument("--note", default="cli_publish")
    p_pub.set_defaults(handler=handle_publish_policy)

    p_audit = sub.add_parser("inspect-audit", help="Inspect policy revisions and audit events")
    p_audit.add_argument("--policy-id", default="city_stage_main")
    p_audit.add_argument("--limit", type=int, default=10)
    p_audit.set_defaults(handler=handle_inspect_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except StageRankError as exc:
        _emit({"error": type(exc).__name__, "detail": str(exc)})
        return 2


if __name__ == "__main__":
    sys.exit(main())
