"""Server/client network configuration (`lab server set-port`, `lab client config`)."""

from __future__ import annotations

import os
import tempfile

import yaml

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore
from rexp.server.api import PlatformApiServer
from tests.helpers import PlatformTestCase


class TestServerConfig(PlatformTestCase):
    def test_server_port_config(self):
        cfg = yaml.safe_load(
            (self.root / "configs" / "platform.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(cfg["server"]["port"], 8765)  # init default
        self.assertEqual(cfg["server"]["host"], "127.0.0.1")

        self.run_cli("server", "set-port", "9500")
        self.run_cli("server", "set-host", "0.0.0.0")
        r = self.run_cli("server", "config")
        self.assertIn("0.0.0.0:9500", r.stdout)
        cfg = yaml.safe_load(
            (self.root / "configs" / "platform.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(cfg["server"]["port"], 9500)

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

        # live round-trip against an in-process API server
        paths = Paths(self.root)
        store = StateStore(paths)
        api = PlatformApiServer(paths, store, scheduler=None)
        api.start(host="127.0.0.1", port=0)
        try:
            port = api._httpd.server_address[1]
            self.run_cli("client", "config", "set", "--url", f"http://127.0.0.1:{port}")
            r = self.run_cli("client", "ping")
            self.assertIn("OK", r.stdout)
            r = self.run_cli("client", "info")
            import json

            facts = json.loads(r.stdout)
            self.assertEqual(facts["platform_root"], str(self.root))
        finally:
            api.stop()
            store.close()
