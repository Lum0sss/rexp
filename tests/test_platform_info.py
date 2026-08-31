"""Platform facts interface (`lab platform info --json`)."""

from __future__ import annotations

import json
import os

import yaml

from rexp.core.config import load_platform_config
from rexp.core.paths import Paths
from rexp.version import __version__ as installed_version
from tests.helpers import PlatformTestCase, find_conda_exe


class TestPlatformInfo(PlatformTestCase):
    def run_cli(self, *args, root=None, timeout=180, check=True):
        return super().run_cli(*args, root=root, timeout=timeout, check=check)

    def test_json_schema(self):
        r = self.run_cli("platform", "info", "--json")
        facts = json.loads(r.stdout)
        for key in ("schema_version", "platform_version", "platform_root", "node_id",
                    "timezone", "node", "schedule", "environments"):
            self.assertIn(key, facts)
        self.assertEqual(facts["platform_root"], str(self.root))
        for key in ("gpu_count", "gpu_name", "gpu_vram_mb", "cpu_cores", "ram_gb",
                    "cuda", "torch", "python", "hostname"):
            self.assertIn(key, facts["node"])
        self.assertIn("enabled", facts["schedule"])
        self.assertIsInstance(facts["environments"], list)

    def test_platform_version_syncs_on_load(self):
        cfg_path = self.root / "configs" / "platform.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        raw["platform_version"] = "0.0.1"
        cfg_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

        cfg = load_platform_config(Paths(self.root))
        self.assertEqual(cfg.platform_version, installed_version)

        again = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(again["platform_version"], installed_version)

    def test_stale_env_probe_does_not_block(self):
        import sqlite3
        import sys
        import time
        from unittest import mock

        from rexp.core import provenance
        from rexp.core.config import load_nodes_config
        from rexp.core.paths import Paths
        from rexp.core.state_store import StateStore
        from rexp.server import envprobe

        nodes_path = self.root / "configs" / "nodes.yaml"
        nodes = yaml.safe_load(nodes_path.read_text(encoding="utf-8"))
        nodes.setdefault("environments", {})["default"] = {"name": "default", "python": sys.executable}
        nodes_path.write_text(yaml.safe_dump(nodes, allow_unicode=True), encoding="utf-8")

        paths = Paths(self.root)
        store = StateStore(paths)
        node_cfg = load_nodes_config(paths)
        store.set_env_cache("default", python=sys.executable, python_version="3", torch=None, cuda=None, cuda_available=0)
        conn = sqlite3.connect(str(paths.state_db()))
        try:
            conn.execute(
                "UPDATE env_cache SET detected_at = ? WHERE name = 'default'",
                ("2000-01-01T00:00:00+00:00",),
            )
            conn.commit()
        finally:
            conn.close()

        slow = {"done": False}

        def fake_snapshot(py):
            time.sleep(0.4)
            slow["done"] = True
            return {"python": "3.x", "torch": "2.0", "cuda": "12", "cuda_available": True}

        with mock.patch.object(provenance, "environment_snapshot", side_effect=fake_snapshot):
            t0 = time.time()
            envprobe.probe_env(store, node_cfg, "default", paths)
            elapsed = time.time() - t0
            self.assertLess(elapsed, 0.25)  # stale cache must not block the caller

            deadline = time.time() + 5
            cache = None
            while time.time() < deadline:
                cache = store.get_env_cache("default")
                if cache and cache.get("torch") == "2.0":
                    break
                time.sleep(0.1)
            self.assertIsNotNone(cache)
            self.assertEqual(cache.get("torch"), "2.0")
            # give the background thread a moment to close its own store
            time.sleep(0.3)
        store.close()

    def test_env_add_stores_resolved_python(self):
        # simulate a conda-activated shell so the env name resolves to a python path
        conda = find_conda_exe()
        if not conda:
            self.skipTest("no conda executable found for this test")
        os.environ["CONDA_EXE"] = conda
        self.run_cli("node", "env", "add", "default", "--conda-env", "dream")
        nodes = yaml.safe_load(
            (self.root / "configs" / "nodes.yaml").read_text(encoding="utf-8")
        )
        python = nodes["environments"]["default"].get("python")
        self.assertTrue(
            python and python.replace("\\", "/").endswith("envs/dream/python.exe"),
            python,
        )

