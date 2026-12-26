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
            "cloud_instances",
            "cloud_wallet",
        ):
            self.assertIn(expected, tool_names)


if __name__ == "__main__":
    unittest.main()
