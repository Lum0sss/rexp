"""Platform facts interface (`lab platform info --json`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import yaml

from rexp.core.config import load_platform_config
from rexp.core.paths import Paths
from rexp.version import __version__ as installed_version
from tests.helpers import PlatformTestCase, REPO, find_conda_exe


class TestPlatformInfo(PlatformTestCase):
    def test_experiment_registration_readiness_and_init_guidance(self):
        from rexp.server.services import doctor_info, experiment_setup

        before = doctor_info(Paths(self.root))["experiment_setup"]
        self.assertEqual(before["status"], "needs_environment")
        self.assertEqual(before["registered_count"], 0)
        self.assertTrue(before["environment_required"])
        text = self.run_cli("init", "--root", str(self.root.parent / "another-root"), "--yes", "--skip-default-env").stdout
        self.assertIn("Experiment setup incomplete", text)
        self.assertEqual(experiment_setup([{"name": "research"}])["status"], "registered")
        self.assertFalse(experiment_setup([{"name": "research"}])["default_registered"])
        self.assertTrue(experiment_setup([{"name": "default"}])["default_registered"])

    def test_json_stays_parseable_with_narrow_terminal_and_multiline_error(self):
        asset = self.root / "models_store" / "broken"
        asset.mkdir(parents=True)
        error = "下载失败：" + "very-long-error-" * 30 + "\nsecond line\twith tab"
        (asset / "asset.yaml").write_text(
            yaml.safe_dump({"name": "broken", "status": "failed", "download": {"error": error}}),
            encoding="utf-8",
        )
        env = {**os.environ, "PLATFORM_ROOT": str(self.root), "COLUMNS": "20", "FORCE_COLOR": "1"}
        result = subprocess.run(
            [sys.executable, str(REPO / "lab.py"), "platform", "info", "--json"],
            env=env, cwd=REPO, capture_output=True, text=True, check=True,
        )
        facts = json.loads(result.stdout)
        self.assertEqual(facts["models"][0]["download"]["error"], error)

    def run_cli(self, *args, root=None, timeout=180, check=True):
        return super().run_cli(*args, root=root, timeout=timeout, check=check)

    def test_json_schema(self):
        r = self.run_cli("platform", "info", "--json")
        facts = json.loads(r.stdout)
        for key in ("schema_version", "platform_version", "platform_root", "node_id",
                    "timezone", "platform_runtime", "node", "schedule", "environments",
                    "default_experiment_environment"):
            self.assertIn(key, facts)
        self.assertEqual(facts["schema_version"], "0.2")
        self.assertEqual(facts["platform_root"], str(self.root.resolve()))
        self.assertTrue(facts["auto_evaluate"])
        self.assertIn("python_executable", facts["platform_runtime"])
        self.assertIn("python_version", facts["platform_runtime"])
        for key in ("gpu_count", "gpu_name", "gpu_vram_mb", "cpu_cores", "ram_gb",
                    "gpu_driver", "gpu_devices", "hostname"):
            self.assertIn(key, facts["node"])
        for key in ("cuda", "torch", "python"):
            self.assertNotIn(key, facts["node"])
        self.assertTrue(facts["default_experiment_environment"]["uses_platform_runtime"])
        self.assertIn("enabled", facts["schedule"])
        self.assertIsInstance(facts["environments"], list)

    def test_doctor_scopes_runtime_hardware_and_experiment_env(self):
        import sys

        from rexp.server.services import doctor_info

        self.run_cli("node", "env", "add", "test-env", "--python", sys.executable)
        info = doctor_info(Paths(self.root))
        self.assertEqual(info["platform_runtime"]["python_executable"], sys.executable)
        self.assertEqual(info["platform_root"], str(self.root.resolve()))
        self.assertNotIn("torch", info["platform_runtime"])
        self.assertNotIn("cuda", info["node"])
        self.assertNotIn("torch", info["node"])
        self.assertEqual(info["environments"][0]["name"], "test-env")
        self.assertIn("python_version", info["environments"][0])
        self.assertIn("cuda_available", info["environments"][0])

    def test_doctor_finds_conda_in_platform_prefix_without_path(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock

        from rexp.server.services import doctor_info

        with tempfile.TemporaryDirectory() as tmp:
            conda = Path(tmp) / ("Scripts/conda.exe" if os.name == "nt" else "bin/conda")
            conda.parent.mkdir(parents=True)
            conda.touch()
            with mock.patch.dict(os.environ, {"CONDA_EXE": ""}), \
                 mock.patch("shutil.which", return_value=None), \
                 mock.patch.object(sys, "prefix", tmp):
                info = doctor_info()
            self.assertEqual(info["conda_executable"], str(conda))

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
        from rexp.server.scheduler import resolve_conda_python

        if not resolve_conda_python("dream"):
            self.skipTest("dream conda env is not installed")
        self.run_cli("node", "env", "add", "default", "--conda-env", "dream")
        nodes = yaml.safe_load(
            (self.root / "configs" / "nodes.yaml").read_text(encoding="utf-8")
        )
        python = nodes["environments"]["default"].get("python")
        expected = "python.exe" if os.name == "nt" else "bin/python"
        self.assertTrue(
            python and python.replace("\\", "/").endswith(f"envs/dream/{expected}"),
            python,
        )
