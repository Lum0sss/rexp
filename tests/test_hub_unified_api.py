"""End-to-end integration tests for the unified Hub HTTP/SSE server, Slurm API, Cloud API, and MCP."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rexp.hub.http_api import make_hub_server
from rexp.hub.mcp import build_hub_mcp


class TestHubUnifiedApi(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.hub_dir = Path(self.tmp.name) / "hub"
        self.server = make_hub_server(
            str(self.hub_dir),
            "127.0.0.1",
            0,
            mock_mode=True,
            monitoring_mode="on-demand",
            standby_grace_s=0.15,
            sse_coalesce_ms=100,
            sse_heartbeat_ms=500,
        )
        self.port = self.server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server._hub_store.close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_default_no_auth_access_and_core_endpoints(self):
        # No Authorization header required in default v1 `none` auth mode
        code, healthz = self._req("GET", "/api/healthz")
        self.assertEqual(code, 200)
        self.assertTrue(healthz["ok"])
        self.assertEqual(healthz["activeSshProcesses"], 0)

        code, v1_health = self._req("GET", "/api/v1/hub/health")
        self.assertEqual(code, 200)
        self.assertEqual(v1_health["status"], "ok")

        code, me = self._req("GET", "/api/me")
        self.assertEqual(code, 200)
        self.assertEqual(me["authStrategy"], "none")
        self.assertEqual(me["user"]["role"], "admin")

        code, plugins = self._req("GET", "/api/plugins")
        self.assertEqual(code, 200)
        for key in ("auth", "schedulers", "providers", "collectors", "modules", "manifest"):
            self.assertIn(key, plugins)

        code, snap = self._req("GET", "/api/plugins/monitor/snapshot")
        self.assertEqual(code, 200)
        self.assertEqual(len(snap["nodes"]), 4)
        # node-kss GPU 0 (V100) is excluded, so totalGpus = 4 + 8 + 1 + 1 = 14 (not 15!)
        self.assertEqual(snap["summary"]["totalGpus"], 14)
        self.assertEqual(snap["summary"]["excludedGpus"], 1)
        self.assertGreaterEqual(snap["summary"]["stalledGpus"], 1)

    def test_real_sse_stream_wakes_monitoring_and_returns_to_standby_on_disconnect(self):
        # Initially 0 viewers -> standby
        _, st0 = self._req("GET", "/api/plugins/monitor/status")
        self.assertEqual(st0["mode"], "on-demand")
        self.assertFalse(st0["active"])
        self.assertEqual(st0["viewers"], 0)
        self.assertEqual(st0["activeSshProcesses"], 0)

        # Connect real SSE client to /api/stream
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/api/stream")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
        self.assertEqual(resp.getheader("X-Accel-Buffering"), "no")

        # Read initial `snapshot` + `plugins` SSE events (monitoring wake may also emit `event`)
        seen_events: set[str] = set()
        deadline = time.monotonic() + 3.0
        while not {"snapshot", "plugins"}.issubset(seen_events) and time.monotonic() < deadline:
            chunk = resp.readline()
            if not chunk:
                break
            if chunk.startswith(b"event: "):
                seen_events.add(chunk.decode("utf-8").split(":", 1)[1].strip())

        self.assertIn("snapshot", seen_events)
        self.assertIn("plugins", seen_events)

        # While SSE client is open -> monitoring MUST be active with 1 viewer
        _, st1 = self._req("GET", "/api/plugins/monitor/status")
        self.assertTrue(st1["active"])
        self.assertEqual(st1["viewers"], 1)

        # Disconnect SSE client (close both HTTPResponse and HTTPConnection so socket sends FIN immediately)
        resp.close()
        conn.close()
        deadline = time.monotonic() + 3.0
        st2 = st1
        while time.monotonic() < deadline:
            _, st2 = self._req("GET", "/api/plugins/monitor/status")
            if not st2["active"] and st2["viewers"] == 0:
                break
            time.sleep(0.08)

        self.assertEqual(st2["viewers"], 0)
        self.assertFalse(st2["active"])
        self.assertEqual(st2["activeSshProcesses"], 0)

    def test_jobs_picker_submit_interactive_cancel_and_manual_gpu_exclude(self):
        code, caps = self._req("GET", "/api/plugins/jobs/capabilities")
        self.assertEqual(code, 200)
        self.assertTrue(caps["available"])
        self.assertIn("zone-a", caps["partitions"])
        self.assertIn("bf16", caps["features"]["precision"])
        self.assertIn("fp8", caps["features"]["precision"])
        self.assertIn("nvlink", caps["features"]["interconnect"])

        # Submit job selecting precision features & excluding a node
        code, sub = self._req(
            "POST",
            "/api/plugins/jobs/submit",
            {
                "jobKind": "command",
                "name": "sft-fp8-test",
                "command": "python train.py",
                "gpuCount": 1,
                "features": ["bf16", "fp8"],
                "excludeFeatures": ["v100"],
                "excludeNodes": ["node-kss"],
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(sub["ok"])
        self.assertEqual(sub["details"]["assignedNode"], "node-flagship")
        job_id = sub["jobId"]

        # Interactive session returns VS Code Remote-SSH URI
        code, inter = self._req(
            "POST",
            "/api/plugins/jobs/interactive",
            {
                "name": "vscode-dev",
                "nodelist": ["node-win-b"],
                "gpuCount": 1,
                "gpuType": "rtx3090",
                "workdir": "/srv/workspace",
            },
        )
        self.assertEqual(code, 200)
        self.assertIn("vscode://vscode-remote/ssh-remote+", inter["details"]["interactive"]["vscodeUri"])
        self.assertIn("srun --jobid=", inter["details"]["interactive"]["srunAttachCommand"])

        # Injection attempt MUST be rejected with HTTP 400
        code, bad = self._req(
            "POST",
            "/api/plugins/jobs/submit",
            {"name": "evil", "command": "echo hi", "nodelist": ["node-kss;id"]},
        )
        self.assertEqual(code, 400)
        self.assertFalse(bad["ok"])

        # Cancel submitted job
        code, cancelled = self._req("POST", f"/api/plugins/jobs/{job_id}/cancel", {})
        self.assertEqual(code, 200)
        self.assertEqual(cancelled["state"], "cancelled")

        # Manual single-GPU Drain (auto-prefixed manual_exclude:) & Resume
        code, dr = self._req("POST", "/api/plugins/jobs/nodes/node-win-b/gpus/0/drain", {"reason": "bench_maint"})
        self.assertEqual(code, 200)
        self.assertEqual(dr["details"]["reason"], "manual_exclude:bench_maint")

        code, res = self._req("POST", "/api/plugins/jobs/nodes/node-win-b/gpus/0/resume", {})
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])

        # Hardware-fault drain refuses resume without force=True (409), succeeds with force=True
        code, _ = self._req(
            "POST",
            "/api/plugins/jobs/nodes/node-win-b/gpus/0/drain",
            {"reason": "bad_vram", "kind": "hardware_fault"},
        )
        self.assertEqual(code, 200)
        code, blocked = self._req("POST", "/api/plugins/jobs/nodes/node-win-b/gpus/0/resume", {})
        self.assertEqual(code, 409)
        self.assertFalse(blocked["ok"])
        code, forced = self._req("POST", "/api/plugins/jobs/nodes/node-win-b/gpus/0/resume", {"force": True})
        self.assertEqual(code, 200)
        self.assertTrue(forced["ok"])

    def test_health_cloud_nodes_admin_and_mcp_tools(self):
        # Health check on node-kss respects GPU 0 excluded + GPU 1 P8 healthy
        code, hres = self._req("POST", "/api/plugins/health/check/node-kss", {})
        self.assertEqual(code, 200)
        self.assertEqual(hres["report"]["status"], "healthy")
        self.assertTrue(hres["report"]["gpus"][0]["excluded"])

        # Cloud providers & instances (graceful unconfigured + mock cloud instances)
        code, provs = self._req("GET", "/api/plugins/cloud/providers")
        self.assertEqual(code, 200)
        self.assertEqual([p["id"] for p in provs["providers"]], ["autodl", "scnet", "mornai"])

        code, insts = self._req("GET", "/api/plugins/cloud/instances")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(insts["instances"]), 2)

        # Static host admin CRUD + static GPU exclusion
        code, saved = self._req(
            "POST",
            "/api/plugins/nodes-admin/hosts",
            {"id": "lab-box", "name": "Lab Box", "alias": "lab-box", "zone": "zone-a", "excludedGpus": [0]},
        )
        self.assertEqual(code, 200)
        self.assertTrue(saved["ok"])

        code, hosts = self._req("GET", "/api/plugins/nodes-admin/hosts")
        self.assertEqual(code, 200)
        self.assertTrue(any(h["id"] == "lab-box" for h in hosts["hosts"]))
        # Already-live cloud providers (AutoDL/SCNet/MornAI) must NOT appear as "future" blueprints
        self.assertEqual(hosts["futureProviders"], [])

        code, excl = self._req(
            "POST",
            "/api/plugins/nodes-admin/nodes/node-win-b/exclude-gpu",
            {"excludedGpus": [0], "reasons": {"0": "manual_exclude"}},
        )
        self.assertEqual(code, 200)
        self.assertEqual(excl["excludedGpus"], [0])

        # MCP registers all new unified tools cleanly
        mcp = build_hub_mcp(base_url=self.base_url)
        tool_names = set(mcp._tool_manager._tools.keys())
        for expected in (
            "monitor_snapshot",
            "node_health_check",
            "slurm_capabilities",
            "slurm_jobs",
            "slurm_history",
            "slurm_submit_job",
            "slurm_cancel_job",
            "slurm_drain_gpu",
            "slurm_resume_gpu",
            "slurm_report_job",
            "cloud_instances",
            "cloud_wallet",
        ):
            self.assertIn(expected, tool_names)

        # Persistent telemetry SQLite DB defaults to <hub_dir>/telemetry.db
        self.assertTrue((self.hub_dir / "telemetry.db").is_file())

    def test_node_kss_physical_to_slurm_mapping_drain_reconcile_and_job_report(self):
        # Verify node-kss physical GPU 0 (excluded V100) has slurmIndex=None,
        # and physical GPU 1 (4080S) maps to slurmIndex=0 and shows drained from Slurm IDX:0!
        code, snap = self._req("GET", "/api/plugins/monitor/snapshot")
        self.assertEqual(code, 200)
        kss = next(n for n in snap["nodes"] if n["id"] == "node-kss")
        g0, g1 = kss["gpus"]
        self.assertEqual(g0["index"], 0)
        self.assertIsNone(g0["slurmIndex"])
        self.assertTrue(g0["excluded"])
        self.assertFalse(g0["drained"])

        self.assertEqual(g1["index"], 1)
        self.assertEqual(g1["slurmIndex"], 0)
        self.assertFalse(g1["excluded"])
        self.assertTrue(g1["drained"])
        self.assertIn("external_process:", g1["drainReason"])

        # Attempting to drain statically excluded physical GPU 0 returns 409!
        code, excl_err = self._req("POST", "/api/plugins/jobs/nodes/node-kss/gpus/0/drain", {"reason": "test"})
        self.assertEqual(code, 409)
        self.assertFalse(excl_err["ok"])

        # Draining physical GPU 1 maps transparently to Slurm IDX 0 (and case-insensitive HARDWARE_FAULT: blocks resume!)
        code, dr = self._req(
            "POST",
            "/api/plugins/jobs/nodes/node-kss/gpus/1/drain",
            {"reason": "HARDWARE_FAULT:ecc_test"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(dr["details"]["physicalIndex"], 1)
        self.assertEqual(dr["details"]["slurmIndex"], 0)

        code, blocked = self._req("POST", "/api/plugins/jobs/nodes/node-kss/gpus/1/resume", {})
        self.assertEqual(code, 409)
        code, forced = self._req("POST", "/api/plugins/jobs/nodes/node-kss/gpus/1/resume", {"force": True})
        self.assertEqual(code, 200)
        self.assertEqual(forced["details"]["slurmIndex"], 0)

        # Drain Guard reconcile maps node-kss physical GPU 1 -> Slurm IDX 0 cleanly
        code, rec = self._req("POST", "/api/plugins/jobs/drain-guard/reconcile", {})
        self.assertEqual(code, 200)
        self.assertTrue(rec["ok"])

        # Lightweight job self-report endpoint merges into /api/plugins/jobs/list
        code, rep = self._req(
            "POST",
            "/api/plugins/jobs/101/report",
            {"progress": 42.5, "stage": "epoch-2", "metrics": {"loss": 0.37}},
        )
        self.assertEqual(code, 200)
        code, jobs_res = self._req("GET", "/api/plugins/jobs/list")
        self.assertEqual(code, 200)
        j101 = next(j for j in jobs_res["jobs"] if j["jobId"] == "101")
        self.assertEqual(j101["report"]["progress"], 42.5)
        self.assertEqual(j101["report"]["stage"], "epoch-2")
        self.assertEqual(j101["report"]["metrics"]["loss"], 0.37)

    def test_nodes_admin_input_hardening_and_viewer_write_forbid_under_forward_auth(self):
        # SSH option injection & invalid regex/port MUST be rejected with HTTP 400
        for bad_host in (
            {"id": "-leading-dash", "alias": "ok"},
            {"id": "good-id", "alias": "-oProxyCommand=evil"},
            {"id": "good-id", "host": "example.invalid", "port": 99999},
            {"id": "good-id", "alias": "ok", "gpuFilter": "[unclosed-regex"},
        ):
            with self.subTest(bad_host=bad_host):
                code, res = self._req("POST", "/api/plugins/nodes-admin/hosts", bad_host)
                self.assertEqual(code, 400)
                self.assertFalse(res["ok"])

        # Spin up a forward-auth server and verify `viewer` gets 403 on all job write endpoints
        with tempfile.TemporaryDirectory() as tmp2:
            srv2 = make_hub_server(
                str(Path(tmp2) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                kernel_config={
                    "auth": {"strategy": "forward-auth"},
                    "plugins": {"auth": {"forward-auth": {"enabled": True, "trustProxyHeaders": True}}},
                },
            )
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            try:
                base2 = f"http://127.0.0.1:{srv2.server_port}"

                def _req2(method, path, body=None, headers=None):
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    hdrs = {"Content-Type": "application/json", **(headers or {})}
                    r = Request(f"{base2}{path}", data=data, headers=hdrs, method=method)
                    try:
                        with urlopen(r, timeout=5) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except HTTPError as exc:
                        return exc.code, json.loads(exc.read().decode("utf-8"))

                viewer_hdrs = {"X-Auth-Request-User": "student1", "X-Auth-Request-Groups": "students"}
                # Unauthenticated -> 401
                self.assertEqual(_req2("GET", "/api/plugins/jobs/list")[0], 401)
                # Viewer can read jobs -> 200
                self.assertEqual(_req2("GET", "/api/plugins/jobs/list", headers=viewer_hdrs)[0], 200)
                # Viewer CANNOT submit, interactive, cancel, drain, resume, or report -> 403!
                self.assertEqual(
                    _req2("POST", "/api/plugins/jobs/submit", {"name": "j", "command": "echo 1"}, headers=viewer_hdrs)[0],
                    403,
                )
                self.assertEqual(
                    _req2("POST", "/api/plugins/jobs/interactive", {"name": "j"}, headers=viewer_hdrs)[0],
                    403,
                )
                self.assertEqual(
                    _req2("POST", "/api/plugins/jobs/101/cancel", {}, headers=viewer_hdrs)[0],
                    403,
                )
                self.assertEqual(
                    _req2("POST", "/api/plugins/jobs/101/report", {"progress": 10}, headers=viewer_hdrs)[0],
                    403,
                )
            finally:
                srv2.shutdown()
                srv2.server_close()
                srv2._hub_store.close()
                t2.join(timeout=3)

    def test_active_sse_socket_unblocks_and_closes_cleanly_on_server_shutdown_and_tls_check(self):
        import ssl as _ssl

        # Verify server_close() actively unblocks an open SSE connection without hanging
        with tempfile.TemporaryDirectory() as tmp3:
            srv3 = make_hub_server(
                str(Path(tmp3) / "hub"),
                "127.0.0.1",
                0,
                mock_mode=True,
                monitoring_mode="on-demand",
                sse_heartbeat_ms=20000,
            )
            t3 = threading.Thread(target=srv3.serve_forever, daemon=True)
            t3.start()
            conn = http.client.HTTPConnection("127.0.0.1", srv3.server_port, timeout=5)
            conn.request("GET", "/api/stream")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            # Read one line to confirm stream is live
            line = resp.readline()
            self.assertTrue(line)

            t0 = time.monotonic()
            srv3.shutdown()
            srv3.server_close()
            srv3._hub_store.close()
            t3.join(timeout=3)
            elapsed = time.monotonic() - t0
            resp.close()
            conn.close()
            self.assertLess(elapsed, 3.0)
            self.assertEqual(srv3._hub_kernel.sse_hub.client_count, 0)

        # Verify ssl.SSLSocket guard and handler-thread TLS handshake are present
        import inspect
        import rexp.hub.http_api as _http_api
        src = inspect.getsource(_http_api.make_hub_server)
        self.assertIn("isinstance(self.connection, ssl.SSLSocket)", src)
        self.assertIn("self.connection.settimeout(15.0)", src)
        self.assertIn("do_handshake()", src)
        serve_src = inspect.getsource(_http_api.serve_hub)
        self.assertIn("do_handshake_on_connect=False", serve_src)
        self.assertTrue(hasattr(_ssl, "SSLSocket"))

        # Behavioral check: Handler.setup() sets handshake timeout and absorbs SSLError cleanly
        from unittest import mock as _mock

        bad_sock = _mock.MagicMock(spec=_ssl.SSLSocket)
        bad_sock.do_handshake.side_effect = _ssl.SSLError("simulated half-open handshake timeout")
        handler_cls = self.server.RequestHandlerClass
        h = handler_cls(bad_sock, ("127.0.0.1", 55555), self.server)
        self.assertTrue(getattr(h, "_tls_handshake_failed", False))
        bad_sock.settimeout.assert_called_once_with(10.0)
        bad_sock.do_handshake.assert_called_once()

    def test_csrf_origin_content_type_host_allowlist_and_insecure_banner(self):
        import io
        import os
        from unittest import mock as _mock
        from rexp.hub.http_api import _warn_if_insecure_exposure

        def _raw(method: str, path: str, *, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request(method, path, body=body, headers=dict(headers or {}))
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
            finally:
                conn.close()

        submit_bytes = json.dumps({"name": "csrf-test", "command": "echo hi"}).encode("utf-8")

        # 1. Cross-origin text/plain CSRF to /api/plugins/jobs/submit -> 403/415
        code, _ = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={"Content-Type": "text/plain", "Origin": "https://evil.example"},
        )
        self.assertIn(code, (403, 415))
        self.assertEqual(code, 403)

        # 2. Same-origin / no-Origin text/plain body -> 415 UNSUPPORTED_MEDIA_TYPE
        code, err = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(code, 415)
        self.assertEqual(err["errorDetail"]["code"], "UNSUPPORTED_MEDIA_TYPE")

        # 3. Sec-Fetch-Site: cross-site -> 403
        code, _ = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(code, 403)

        # 4. Different-port Origin -> 403
        code, _ = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:9999"},
        )
        self.assertEqual(code, 403)

        # 5. DNS rebinding malicious Host -> 403 on GET and POST
        code, _ = _raw("GET", "/api/me", headers={"Host": "evil.rebind.example"})
        self.assertEqual(code, 403)
        code, _ = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={"Host": "evil.rebind.example", "Content-Type": "application/json"},
        )
        self.assertEqual(code, 403)

        # 6. Allowlisted Host via REXP_ALLOWED_HOSTS -> 200
        with _mock.patch.dict(os.environ, {"REXP_ALLOWED_HOSTS": "hub.lab.example"}):
            code, me = _raw("GET", "/api/me", headers={"Host": "hub.lab.example:8443"})
            self.assertEqual(code, 200)
            self.assertEqual(me["authStrategy"], "none")

        # 7. Legitimate same-origin application/json; charset=utf-8 -> 200
        code, ok_sub = _raw(
            "POST",
            "/api/plugins/jobs/submit",
            body=submit_bytes,
            headers={
                "Origin": f"http://127.0.0.1:{self.port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(ok_sub["ok"])

        # 8. Out-of-bounds GPU index on MockSlurmSchedulerPlugin.drain_gpu -> 400
        code, oob = self._req("POST", "/api/plugins/jobs/nodes/node-win-b/gpus/99/drain", {"reason": "test"})
        self.assertEqual(code, 400)
        self.assertFalse(oob["ok"])

        # 9. Non-loopback + auth.strategy='none' emits prominent warning banner to stderr
        buf = io.StringIO()
        warned = _warn_if_insecure_exposure("0.0.0.0", 8800, self.server._hub_kernel, stream=buf)
        self.assertTrue(warned)
        self.assertIn("SECURITY WARNING", buf.getvalue())
        self.assertIn("auth.strategy='none'", buf.getvalue())

        # Loopback does NOT emit warning
        buf_lo = io.StringIO()
        self.assertFalse(_warn_if_insecure_exposure("127.0.0.1", 8800, self.server._hub_kernel, stream=buf_lo))
        self.assertEqual(buf_lo.getvalue(), "")

    def test_jobs_history_graceful_degradation_when_sacct_unavailable(self):
        sched = self.server._hub_kernel.plugin_host.get_active_scheduler()
        orig = sched.job_history
        try:
            def _failing_history(limit: int = 50):
                sched.last_history_warning = "Slurm accounting storage is disabled"
                return []

            sched.job_history = _failing_history
            code, payload = self._req("GET", "/api/plugins/jobs/history")
            self.assertEqual(code, 200)
            self.assertTrue(payload["available"])
            self.assertFalse(payload["historyAvailable"])
            self.assertIn("accounting storage is disabled", payload["warning"])
            self.assertEqual(payload["jobs"], [])
        finally:
            sched.job_history = orig
            sched.last_history_warning = None


if __name__ == "__main__":
    unittest.main()
