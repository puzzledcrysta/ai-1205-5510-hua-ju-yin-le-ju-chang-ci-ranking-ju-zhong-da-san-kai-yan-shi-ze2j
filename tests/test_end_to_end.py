from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from theater_stage_rank import TheaterStagePipeline, default_sample_dir
from theater_stage_rank.core.stage_ledger import read_json_file
from theater_stage_rank.server import create_server


class TestEndToEndTheaterStageRank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "e2e_stage.db"
        self.snap_path = self.root / "e2e_snapshot.json"
        self.pipeline = TheaterStagePipeline(self.db_path, self.snap_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_pipeline_ranks_sample_pool_and_conserves_venue_quotas(self) -> None:
        out = self.pipeline.run_sample_file("stage_shows_pool.json")
        self.assertEqual(out["version_id"], 1)
        self.assertTrue(out["quota_conserved"])
        self.assertGreater(len(out["ranked_shows"]), 0)
        self.assertEqual(out["eval_report"]["status_code"], "OK")

    def test_policy_update_propagates_across_downstream_modules_and_invalidates_caches(self) -> None:
        out_v1 = self.pipeline.run_sample_file("stage_shows_pool.json")
        inv_before = dict(out_v1["cache_invalidations"])

        new_snap = self.pipeline.policy_store.update_policy(
            policy_id="city_stage_main",
            updates={
                "curtain_decay": {
                    "half_life_hours": 10.0,
                    "urgent_window_hours": 8.0,
                    "urgent_boost": 0.90,
                    "min_remaining_seats": 1,
                },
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
                "venue_quota": {
                    "total_slots": 8,
                    "venue_shares": {
                        "grand_theatre": 0.25,
                        "black_box_hub": 0.50,
                        "musical_hall": 0.25,
                    },
                },
            },
            expected_version=1,
            operator_note="e2e_propagation",
        )
        out_v2 = self.pipeline.run_sample_file("stage_shows_pool.json")
        self.assertEqual(out_v2["version_id"], 2)
        self.assertEqual(out_v2["config_hash"], new_snap.config_hash)
        self.assertNotEqual(out_v1["config_hash"], out_v2["config_hash"])
        for mod_key in ("curtain_decay", "genre_diversify", "venue_quota"):
            self.assertGreater(out_v2["cache_invalidations"][mod_key], inv_before[mod_key])
        audits = self.pipeline.auditor.recent_audits(limit=5)
        self.assertEqual(audits[0].version_id, 2)
        self.assertEqual(audits[0].config_hash, new_snap.config_hash)

    def test_degraded_pool_handles_boundary_sold_out_ood_and_zero_labels(self) -> None:
        out = self.pipeline.run_sample_file("degraded_shows_pool.json")
        excluded_ids = {item["show_id"]: item["exclusion_reason"] for item in out["excluded_shows"]}
        self.assertEqual(excluded_ids["show_expired_boundary"], "curtain_started_or_expired")
        self.assertEqual(excluded_ids["show_sold_out"], "sold_out")
        ranked_by_id = {item["show_id"]: item for item in out["ranked_shows"]}
        self.assertTrue(ranked_by_id["show_ood_spike"]["ood_rejected"])
        self.assertEqual(out["eval_report"]["status_code"], "ZERO_RELEVANT_LABELS")

    def test_cli_demo_and_degraded_commands_output_valid_json(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        env = {"PYTHONPATH": str(repo_root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
        for subcmd in ("demo", "degraded"):
            proc = subprocess.run(
                [sys.executable, "-m", "theater_stage_rank.cli", subcmd],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["mode"], subcmd)

    def test_http_server_healthz_routes_and_domain_endpoints(self) -> None:
        srv = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.root / "http.db",
            snapshot_path=self.root / "http_snap.json",
        )
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            def call(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            st, health = call("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["wal_mode"], "wal")

            st, routes_doc = call("GET", "/routes")
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(routes_doc["routes"]), 8)

            sample_pool = read_json_file(default_sample_dir() / "stage_shows_pool.json")
            st, ranked = call("POST", "/api/v1/shows/rank", sample_pool)
            self.assertEqual(st, 200)
            self.assertEqual(ranked["version_id"], 1)

            cal_samples = read_json_file(default_sample_dir() / "calibration_records.json")
            st, cal_rep = call("POST", "/api/v1/cvr/calibrate", cal_samples)
            self.assertEqual(st, 200)
            self.assertIn("best_temperature", cal_rep["calibration_report"])

            st, pub = call(
                "POST",
                "/api/v1/policy/publish",
                {"policy_id": "city_stage_main", "expected_version": 1, "updates": {"calibration_temperature": 1.6}},
            )
            self.assertEqual(st, 200)
            self.assertEqual(pub["version_id"], 2)

            st, audits = call("GET", "/api/v1/audit/events?limit=5")
            self.assertEqual(st, 200)
            self.assertEqual(len(audits["events"]), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_server_returns_409_on_stale_policy_publish(self) -> None:
        srv = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.root / "http_conflict.db",
            snapshot_path=self.root / "http_conflict_snap.json",
        )
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps(
                {"policy_id": "city_stage_main", "expected_version": 99, "updates": {"calibration_temperature": 1.5}}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/policy/publish",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 409)
            ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_city_go_live_capacity_gate_pin_and_readback(self) -> None:
        srv = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.root / "http_city.db",
            snapshot_path=self.root / "http_city_snap.json",
        )
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            def call(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            def call_error(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                headers = {"Content-Type": "application/json"} if body is not None else {}
                req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
                try:
                    urllib.request.urlopen(req, timeout=5)
                except urllib.error.HTTPError as exc:
                    payload = json.loads(exc.read().decode("utf-8"))
                    exc.close()
                    return exc.code, payload
                raise AssertionError("expected HTTP error")

            capable = {"grand_theatre": 4, "black_box_hub": 3, "musical_hall": 2, "chamber_stage": 1}
            st, live = call(
                "POST",
                "/api/v1/policy/city/provision",
                {"city_policy_id": "city_stage_beijing", "city_venue_capacity": capable},
            )
            self.assertEqual(st, 201)
            self.assertEqual(live["policy_id"], "city_stage_beijing")
            self.assertEqual(live["origin_policy_id"], "city_stage_main")
            self.assertEqual(live["snapshot_readback"]["config_hash"], live["config_hash"])

            st, blocked = call_error(
                "POST",
                "/api/v1/policy/city/provision",
                {"city_policy_id": "city_stage_small", "city_venue_capacity": {"grand_theatre": 1}},
            )
            self.assertEqual(st, 422)
            self.assertEqual(blocked["error"], "city_quota_incompatible")

            st, history = call("GET", "/api/v1/policy/history?policy_id=city_stage_small")
            self.assertEqual(st, 200)
            self.assertEqual(history["revisions"], [])

            # After go-live, publish a main change and confirm the city stays pinned.
            st, _ = call(
                "POST",
                "/api/v1/policy/publish",
                {"policy_id": "city_stage_main", "expected_version": 1, "updates": {"calibration_temperature": 1.7}},
            )
            self.assertEqual(st, 200)
            st, bj = call("GET", "/api/v1/policy/current?policy_id=city_stage_beijing&readback=1")
            self.assertEqual(st, 200)
            self.assertEqual(bj["origin_version_id"], 1)
            self.assertEqual(bj["config_hash"], live["config_hash"])
            self.assertEqual(bj["snapshot_readback"]["version_id"], 1)

            # Rollback the main city, then republish from the active revision.
            st, rolled = call(
                "POST",
                "/api/v1/policy/rollback",
                {"policy_id": "city_stage_main", "target_version": 1, "expected_active_version": 2},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rolled["snapshot_readback"]["version_id"], 1)
            st, republished = call(
                "POST",
                "/api/v1/policy/publish",
                {"policy_id": "city_stage_main", "expected_version": 1, "updates": {"calibration_temperature": 1.4}},
            )
            self.assertEqual(st, 200)
            self.assertEqual(republished["version_id"], 3)
            self.assertEqual(republished["calibration_temperature"], 1.4)
            self.assertEqual(republished["snapshot_readback"]["config_hash"], republished["config_hash"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
