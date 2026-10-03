"""Server network configuration (machine config in ~/.rexp)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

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
