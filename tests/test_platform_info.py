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

