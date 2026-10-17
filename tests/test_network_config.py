"""Machine config compatibility after removing the unused HTTP listener."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from rexp.server.services import platform_config
from rexp.core.paths import Paths
from tests.helpers import PlatformTestCase, REPO


class TestMachineConfig(PlatformTestCase):
    def setUp(self):
        self._old_home = os.environ.get("REXP_HOME")
        self._home = tempfile.TemporaryDirectory(prefix="rexp_home_")
        os.environ["REXP_HOME"] = self._home.name
        super().setUp()

    def tearDown(self):
        super().tearDown()
        if self._old_home is None:
            os.environ.pop("REXP_HOME", None)
        else:
            os.environ["REXP_HOME"] = self._old_home
        self._home.cleanup()

    def test_init_writes_only_machine_identity(self):
        new_root = Path(self._home.name) / "new-root"
        env = {**os.environ}
        env.pop("PLATFORM_ROOT", None)
        result = subprocess.run(
            [sys.executable, str(REPO / "lab.py"), "init", "--root", str(new_root), "--yes", "--skip-default-env"],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        machine = yaml.safe_load((Path(self._home.name) / "config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(machine["platform_root"], str(new_root.resolve()))
        self.assertIn("node_id", machine)
        self.assertNotIn("server", machine)
        platform = yaml.safe_load((new_root / "configs" / "platform.yaml").read_text(encoding="utf-8"))
        self.assertNotIn("server", platform)
        self.assertNotIn("platform_repo", platform)

    def test_legacy_machine_server_settings_are_removed_on_read(self):
        machine_path = Path(self._home.name) / "config.yaml"
        machine_path.write_text(yaml.safe_dump({
            "platform_root": str(self.root),
            "node_id": "legacy-node",
            "server": {"host": "127.0.0.1", "port": 8765},
        }), encoding="utf-8")
        env = {**os.environ}
        env.pop("PLATFORM_ROOT", None)
        result = subprocess.run(
            [sys.executable, str(REPO / "lab.py"), "status"],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        machine = yaml.safe_load(machine_path.read_text(encoding="utf-8"))
        self.assertEqual(machine, {"platform_root": str(self.root), "node_id": "legacy-node"})

    def test_old_http_settings_do_not_appear_in_platform_facts(self):
        config_file = self.root / "configs" / "platform.yaml"
        old = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        old["server"] = {"host": "0.0.0.0", "port": 9000}
        old["platform_repo"] = "/obsolete/source/checkout"
        config_file.write_text(yaml.safe_dump(old), encoding="utf-8")
        facts = platform_config(Paths(self.root))
        cleaned = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        self.assertNotIn("server", cleaned)
        self.assertNotIn("platform_repo", cleaned)
        self.assertNotIn("server", facts)
        self.assertEqual(facts["platform_root"], str(self.root.resolve()))
        info = json.loads(self.run_cli("platform", "info", "--json").stdout)
        self.assertNotIn("server", info)

    def test_removed_commands_are_absent(self):
        for command in ("repo", "agent-kit"):
            missing = self.run_cli(command, "--help", check=False)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("No such command", missing.stdout + missing.stderr)
        init_help = self.run_cli("init", "--help").stdout
        self.assertNotIn("--repo", init_help)

    def test_http_commands_are_absent(self):
        self.assertNotIn("--host", self.run_cli("init", "--help").stdout)
        self.assertNotIn("--port", self.run_cli("init", "--help").stdout)
        missing = self.run_cli("server", "--help", check=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("No such command", missing.stdout + missing.stderr)
