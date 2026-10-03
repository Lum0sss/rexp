"""Server HTTP API surface (`lab server`)."""

from __future__ import annotations

import json
import urllib.request

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.api import PlatformApiServer
from tests.helpers import PlatformTestCase


class TestApi(PlatformTestCase):
    def _start_api(self):
        paths = Paths(self.root)
        store = StateStore(paths)
        self.api = PlatformApiServer(paths, store, scheduler=None)
        self.api.start(host="127.0.0.1", port=0)
        self.port = self.api._httpd.server_address[1]
        self.api_store = store

    def tearDown(self):
        if getattr(self, "api", None) is not None:
            self.api.stop()
            self.api_store.close()
        super().tearDown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path, payload):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_platform_info_runs_and_submit(self):
        self.create_project()
        self._start_api()

        info = self._get("/api/v1/platform/info")
        self.assertEqual(info["platform_root"], str(self.root.resolve()))
        self.assertIn("node", info)
        self.assertIn("platform_runtime", info)
        self.assertNotIn("torch", info["node"])
        doctor = self._get("/api/v1/doctor")
        self.assertIn("platform_runtime", doctor)
        self.assertNotIn("torch", doctor["platform_runtime"])
        self.assertNotIn("cuda", doctor["node"])
        node = self._get("/api/v1/node")
        self.assertIn("gpu_count", node)
        self.assertNotIn("torch", node)

        health = self._get("/api/v1/health")
        self.assertTrue(health["ok"])

        config_path = self.write_config("p1", "v1", "smoke")
        rec = self._post(
            "/api/v1/runs",
            {"project": "p1", "version": "v1", "config_path": str(config_path)},
        )
        self.assertEqual(rec["run_id"], "run_001")

        runs = self._get("/api/v1/runs")["runs"]
        self.assertEqual(len(runs), 1)
        self.assertEqual(self._get("/api/v1/runs/run_001")["status"], "PENDING")
