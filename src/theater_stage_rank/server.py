from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from theater_stage_rank import TheaterStagePipeline, default_config_path
from theater_stage_rank.core.stage_ledger import (
    CityQuotaIncompatibleError,
    InvalidShowInputError,
    StalePolicyRevisionError,
)
from theater_stage_rank.stage_policy_store.capacity import normalize_venue_capacity


ROUTE_TABLE: dict[tuple[str, str], str] = {
    ("GET", "/healthz"): "handle_healthz",
    ("GET", "/routes"): "handle_routes",
    ("POST", "/api/v1/shows/rank"): "handle_rank_shows",
    ("POST", "/api/v1/cvr/calibrate"): "handle_calibrate_cvr",
    ("GET", "/api/v1/policy/current"): "handle_get_policy",
    ("POST", "/api/v1/policy/publish"): "handle_publish_policy",
    ("POST", "/api/v1/policy/rollback"): "handle_rollback_policy",
    ("GET", "/api/v1/policy/history"): "handle_policy_history",
    ("POST", "/api/v1/policy/city/provision"): "handle_provision_city_policy",
    ("GET", "/api/v1/policy/city/capacity"): "handle_city_capacity_check",
    ("GET", "/api/v1/audit/events"): "handle_audit_events",
}


class TheaterRankServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server holding the shared TheaterStagePipeline."""

    def __init__(self, server_address: tuple[str, int], pipeline: TheaterStagePipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, TheaterRequestHandler)


class TheaterRequestHandler(BaseHTTPRequestHandler):
    server: TheaterRankServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise InvalidShowInputError("JSON body must be an object")
        return data

    def _dispatch(self, method: str) -> None:
        parsed = urlsplit(self.path)
        handler_name = ROUTE_TABLE.get((method, parsed.path))
        if handler_name is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": parsed.path})
            return
        query = parse_qs(parsed.query)
        try:
            body = self._read_json_body() if method == "POST" else {}
            handler = getattr(self, handler_name)
            status, result = handler(query=query, body=body)
            self._send_json(status, result)
        except StalePolicyRevisionError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "stale_policy_revision", "detail": str(exc)})
        except CityQuotaIncompatibleError as exc:
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {
                    "error": "city_quota_incompatible",
                    "policy_id": exc.policy_id,
                    "detail": str(exc),
                    "missing_venue_types": list(exc.missing_venue_types),
                    "capacity_shortfalls": list(exc.capacity_shortfalls),
                },
            )
        except (InvalidShowInputError, ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def handle_healthz(self, **_: Any) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "theater_stage_rank",
            "wal_mode": self.server.pipeline.db.fetch_wal_mode(),
        }

    def handle_routes(self, **_: Any) -> tuple[int, dict[str, Any]]:
        routes = [{"method": m, "path": p} for m, p in sorted(ROUTE_TABLE.keys())]
        return HTTPStatus.OK, {"routes": routes}

    def handle_rank_shows(self, body: dict[str, Any], **_: Any) -> tuple[int, dict[str, Any]]:
        policy_id = str(body.get("policy_id", "city_stage_main"))
        capacity = None
        for key in ("city_venue_capacity", "venue_capacity", "venue_capacities", "venue_composition", "city_venues", "venues"):
            if key in body:
                capacity = body[key]
                break
        result = self.server.pipeline.rank_pool(body, policy_id=policy_id, city_venue_capacity=capacity)
        return HTTPStatus.OK, result

    def handle_calibrate_cvr(self, body: dict[str, Any], **_: Any) -> tuple[int, dict[str, Any]]:
        samples = list(body.get("samples", []))
        n_bins = int(body.get("n_bins", 10))
        report = self.server.pipeline.calibrator.fit_temperature(samples, n_bins=n_bins)
        return HTTPStatus.OK, {"calibration_report": asdict(report)}

    def handle_get_policy(self, query: dict[str, list[str]], **_: Any) -> tuple[int, dict[str, Any]]:
        policy_id = query.get("policy_id", ["city_stage_main"])[0]
        snap = self.server.pipeline.policy_store.current_policy(policy_id)
        payload = {"config_hash": snap.config_hash, **snap.to_payload()}
        if "readback" in query and query["readback"][0].lower() in {"1", "true", "yes"}:
            payload["snapshot_readback"] = self.server.pipeline.policy_store.read_back_snapshot(policy_id)
        return HTTPStatus.OK, payload

    def handle_policy_history(self, query: dict[str, list[str]], **_: Any) -> tuple[int, dict[str, Any]]:
        policy_id = query.get("policy_id", ["city_stage_main"])[0]
        history = [asdict(item) for item in self.server.pipeline.policy_store.revision_history(policy_id)]
        return HTTPStatus.OK, {"policy_id": policy_id, "revisions": history}

    def handle_publish_policy(self, body: dict[str, Any], **_: Any) -> tuple[int, dict[str, Any]]:
        policy_id = str(body.get("policy_id", "city_stage_main"))
        expected_version = int(body["expected_version"])
        updates = dict(body.get("updates", {}))
        note = str(body.get("operator_note", "http_publish"))
        snap = self.server.pipeline.policy_store.update_policy(
            policy_id=policy_id,
            updates=updates,
            expected_version=expected_version,
            operator_note=note,
        )
        return HTTPStatus.OK, {
            "config_hash": snap.config_hash,
            **snap.to_payload(),
            "snapshot_readback": self.server.pipeline.policy_store.read_back_snapshot(policy_id),
        }

    def handle_rollback_policy(self, body: dict[str, Any], **_: Any) -> tuple[int, dict[str, Any]]:
        policy_id = str(body.get("policy_id", "city_stage_main"))
        target_version = int(body["target_version"])
        expected_active = int(body["expected_active_version"])
        snap = self.server.pipeline.policy_store.rollback_policy(
            policy_id=policy_id,
            target_version=target_version,
            expected_active_version=expected_active,
        )
        return HTTPStatus.OK, {
            "config_hash": snap.config_hash,
            **snap.to_payload(),
            "snapshot_readback": self.server.pipeline.policy_store.read_back_snapshot(policy_id),
        }

    def handle_provision_city_policy(self, body: dict[str, Any], **_: Any) -> tuple[int, dict[str, Any]]:
        city_policy_id = str(body.get("city_policy_id") or body.get("policy_id") or "")
        if not city_policy_id:
            raise InvalidShowInputError("city_policy_id is required")
        source_policy_id = body.get("source_policy_id") or self.server.pipeline.policy_store.main_policy_id
        capacity_raw = None
        for key in ("city_venue_capacity", "venue_capacity", "venue_capacities", "venue_composition", "city_venues", "venues"):
            if key in body:
                capacity_raw = body[key]
                break
        expected_version = int(body.get("expected_version", 0))
        note = str(body.get("operator_note", "city_go_live_inherited"))
        snap, decision = self.server.pipeline.policy_store.provision_city_policy(
            city_policy_id=city_policy_id,
            city_venue_capacity=capacity_raw,
            source_policy_id=str(source_policy_id),
            expected_version=expected_version,
            operator_note=note,
        )
        return HTTPStatus.CREATED, {
            "status": "live",
            "config_hash": snap.config_hash,
            **snap.to_payload(),
            "capacity_decision": decision.to_payload(),
            "snapshot_readback": self.server.pipeline.policy_store.read_back_snapshot(city_policy_id),
        }

    def handle_city_capacity_check(self, query: dict[str, list[str]], **_: Any) -> tuple[int, dict[str, Any]]:
        city_policy_id = query.get("city_policy_id", ["city_stage_new"])[0]
        source_policy_id = query.get("source_policy_id", [self.server.pipeline.policy_store.main_policy_id])[0]
        raw_capacity = query.get("venue_capacity", query.get("capacity", [None]))[0]
        if raw_capacity is None:
            raise InvalidShowInputError("venue_capacity query parameter is required")
        capacity = normalize_venue_capacity(json.loads(raw_capacity))
        decision = self.server.pipeline.policy_store.evaluate_city_capacity(
            city_policy_id=city_policy_id,
            city_venue_capacity=capacity,
            source_policy_id=source_policy_id,
        )
        return HTTPStatus.OK, {"capacity_decision": decision.to_payload()}

    def handle_audit_events(self, query: dict[str, list[str]], **_: Any) -> tuple[int, dict[str, Any]]:
        limit = int(query.get("limit", ["20"])[0])
        events = [asdict(item) for item in self.server.pipeline.auditor.recent_audits(limit=limit)]
        return HTTPStatus.OK, {"events": events}


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: Path | str | None = None,
    snapshot_path: Path | str | None = None,
    config_path: Path | str | None = None,
) -> TheaterRankServer:
    resolved_db = db_path or os.environ.get("THEATER_RANK_DB") or str(Path(tempfile.gettempdir()) / "stage_rank.db")
    resolved_snap = snapshot_path or os.environ.get("THEATER_RANK_SNAPSHOT") or str(
        Path(tempfile.gettempdir()) / "stage_policy_snapshot.json"
    )
    pipeline = TheaterStagePipeline(
        db_path=resolved_db,
        snapshot_path=resolved_snap,
        config_path=config_path or default_config_path(),
    )
    return TheaterRankServer((host, port), pipeline)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Theater stage rank HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=None)
    parser.add_argument("--snapshot", default=None)
    args = parser.parse_args(argv)
    server = create_server(host=args.host, port=args.port, db_path=args.db, snapshot_path=args.snapshot)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
