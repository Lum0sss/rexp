"""Experiment environment selection (conda env) and provenance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.helpers import PlatformTestCase, find_conda_exe

def _dream_py() -> Path:
    try:
        from rexp.server.scheduler import resolve_conda_python

        resolved = resolve_conda_python("dream")
        return Path(resolved) if resolved else Path("")
    except Exception:
        return Path("")


DREAM_PY = _dream_py()


def _dream_ready() -> bool:
    if not DREAM_PY.exists():
        return False
    try:
        out = subprocess.run(
            [str(DREAM_PY), "-c",
             "import yaml, pydantic, typer, rich; assert int(pydantic.__version__.split('.')[0]) >= 2"],
            capture_output=True, text=True, timeout=30,
        )
        return out.returncode == 0
    except Exception:
        return False


class TestEnvSelection(PlatformTestCase):
    def test_experiment_uses_selected_env(self):
        if not _dream_ready():
            self.skipTest("dream conda env is not ready (missing deps)")
        conda = find_conda_exe()
        if conda:
            os.environ["CONDA_EXE"] = conda
        else:
            self.skipTest("no conda executable found for this test")
        self.create_project()
        self.run_cli("node", "env", "add", "dream-env", "--conda-env", "dream")
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.environment": "dream-env",
               "experiment.generation.total_samples": 20},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"COMPLETED"})
            self.assertTrue(
                r["python_executable"].replace("\\", "/").endswith("envs/dream/python.exe"),
                r["python_executable"],
            )
        finally:
            self.stop_scheduler()
        env = self.read_json(f"runs/p1/v1/{run_id}/metadata/environment.json")
        self.assertIn("dream", env["python_path"])

    def test_default_env_is_platform_python(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 20},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"COMPLETED"})
            self.assertEqual(r["python_executable"], sys.executable)
        finally:
            self.stop_scheduler()

