"""Server/client network configuration (machine config in ~/.rexp)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.api import PlatformApiServer
from tests.helpers import PlatformTestCase, REPO


class TestServerConfig(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self._rexp_home = tempfile.mkdtemp(prefix="rexp_home_")
        os.environ["REXP_HOME"] = self._rexp_home

    def tearDown(self):
        os.environ.pop("REXP_HOME", None)
        super().tearDown()

    def _machine_cfg(self) -> dict:
        path = Path(self._rexp_home) / "config.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {}

    def test_server_port_config(self):
        # platform.yaml still carries the init defaults
        cfg = yaml.safe_load(
            (self.root / "configs" / "platform.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(cfg["server"]["port"], 8765)

        self.run_cli("server", "set-port", "9500")
        self.run_cli("server", "set-host", "0.0.0.0")
        r = self.run_cli("server", "config")
        self.assertIn("0.0.0.0:9500", r.stdout)

        machine_cfg = self._machine_cfg()
        self.assertEqual(machine_cfg["server"]["port"], 9500)
        self.assertEqual(machine_cfg["server"]["host"], "0.0.0.0")

    def test_init_writes_full_machine_config(self):
        env = {**os.environ}
        env.pop("PLATFORM_ROOT", None)
        new_root = Path(tempfile.mkdtemp(prefix="rexp_init_")) / "root"
        r = subprocess.run(
            [sys.executable, str(REPO / "lab.py"), "init",
             "--root", str(new_root), "--yes", "--port", "9000", "--host", "0.0.0.0"],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        machine_cfg = self._machine_cfg()
        self.assertEqual(machine_cfg["platform_root"], str(new_root))
        self.assertEqual(machine_cfg["server"]["port"], 9000)
        self.assertEqual(machine_cfg["server"]["host"], "0.0.0.0")
        self.assertIn("node_id", machine_cfg)

    def test_server_set_port_rejects_bad_port(self):
        r = self.run_cli("server", "set-port", "99999", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("1 and 65535", r.stdout + r.stderr)


class TestClientConfig(PlatformTestCase):
    def setUp(self):
        super().setUp()
        self._client_cfg = tempfile.mkdtemp(prefix="rexp_client_") + "/client.yaml"
        os.environ["REXP_CLIENT_CONFIG"] = self._client_cfg

    def tearDown(self):
        os.environ.pop("REXP_CLIENT_CONFIG", None)
        super().tearDown()

    def test_set_show_ping_info(self):
        self.run_cli("client", "config", "set", "--url", "http://10.0.0.5:9999")
        r = self.run_cli("client", "config", "show")
        self.assertIn("10.0.0.5:9999", r.stdout)

        self.run_cli("client", "config", "set", "--port", "8888")
        r = self.run_cli("client", "config", "show")
        self.assertIn("10.0.0.5:8888", r.stdout)

        self.run_cli("client", "config", "set", "--host", "192.168.1.7")
        r = self.run_cli("client", "config", "show")
        self.assertIn("192.168.1.7:8888", r.stdout)

        paths = Paths(self.root)
        store = StateStore(paths)
        api = PlatformApiServer(paths, store, scheduler=None)
        api.start(host="127.0.0.1", port=0)
        try:
            port = api._httpd.server_address[1]
            self.run_cli("client", "config", "set", "--url", f"http://127.0.0.1:{port}")
            r = self.run_cli("client", "ping")
            self.assertIn("OK", r.stdout)
        finally:
            api.stop()
            store.close()
