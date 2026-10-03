"""Remote API full surface via PlatformClient (server without scheduler)."""

from __future__ import annotations

import base64
import socket
import unittest

from rexp.client.api import PlatformClient
from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.api import PlatformApiServer
from tests.helpers import PlatformTestCase


class TestRemoteApi(PlatformTestCase):
    def _start(self) -> PlatformClient:
        paths = Paths(self.root)
        store = StateStore(paths)
        self.api = PlatformApiServer(paths, store, scheduler=None)
        self.api.start(host="127.0.0.1", port=0)
        self.port = self.api._httpd.server_address[1]
        self.api_store = store
        return PlatformClient(f"http://127.0.0.1:{self.port}")

    def tearDown(self):
        if getattr(self, "api", None) is not None:
            self.api.stop()
            self.api_store.close()
        super().tearDown()

    def test_full_remote_surface(self):
        client = self._start()

        cfg = client.platform_config()
        # platform_config reports the configured port (from configs/platform.yaml),
        # not the ephemeral test port.
        self.assertEqual(cfg["server"]["port"], 8765)
        skills = client.skills()
        self.assertIn("experiment-authoring", skills)
        self.assertIn("platform-operations", skills)
        self.assertEqual(client.node_info()["hostname"], socket.gethostname())
        self.assertIsInstance(client.envs()["environments"], list)
        doctor = client.doctor()
        self.assertIn("platform_runtime", doctor)
        self.assertIn("node", doctor)
        self.assertNotIn("torch", doctor["node"])

        client.create_project("p1", "v1")
        projects = client.projects()["projects"]
        self.assertIn("p1", [p["project"] for p in projects])

        files = {
            "experiment/experiment.py": base64.b64encode(
                b"class Experiment:\n    def __init__(self, config, ctx): pass\n"
            ).decode(),
            "configs/smoke.yaml": base64.b64encode(
                b"experiment:\n  name: toy\n  version: 1\n  target: {node: auto}\n  resources: {gpu_count: 0}\n"
            ).decode(),
        }
        upload = client.upload("p1", "v1", files)
        self.assertEqual(upload["count"], 2)
        self.assertTrue(
            (self.root / "research" / "p1" / "v1" / "experiment" / "experiment.py").exists()
        )

        config_path = str(self.root / "research" / "p1" / "v1" / "configs" / "smoke.yaml")
        rec = client.submit("p1", "v1", config_path)
        self.assertEqual(rec["run_id"], "run_001")
        self.assertIn("run_001", [r["run_id"] for r in client.queue()["runs"]])
        self.assertEqual(client.get_run("run_001")["status"], "PENDING")

        client.cancel("run_001")
        self.assertEqual(client.get_run("run_001")["status"], "CANCELLED")
        new = client.retry("run_001")
        self.assertEqual(new["run_id"], "run_002")
        self.assertEqual(client.get_run("run_002")["status"], "PENDING")


class TestMCPModule(unittest.TestCase):
    def test_mcp_module_imports(self):
        from rexp.client import mcp as mcp_module

        self.assertTrue(hasattr(mcp_module, "_run"))
        self.assertTrue(hasattr(mcp_module, "_client"))


if __name__ == "__main__":
    unittest.main()
