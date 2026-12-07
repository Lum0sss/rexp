"""Experiment environment selection (conda env) and provenance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.helpers import PlatformTestCase, find_conda_exe


def _packaged_import_root(root: Path) -> Path:
    from rexp.core.paths import Paths
    from rexp.server.scheduler import runner_import_root

    return runner_import_root(Paths(root), str(root / "foreign-site-packages"))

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
    def test_multiuser_packaged_import_is_readable_under_private_service_umask(self):
        from rexp.core.paths import Paths
        paths = Paths(self.root)
        paths.internal_dir().chmod(0o700)
        (paths.internal_dir() / 'lab-control.json').write_text(json.dumps({'multi_user': True}))
        previous = os.umask(0o077)
        try:
            import_root = _packaged_import_root(self.root)
        finally:
            os.umask(previous)
        for directory in (import_root.parent, import_root):
            self.assertEqual(directory.stat().st_mode & 0o777, 0o755)
        self.assertFalse(paths.internal_dir().stat().st_mode & 0o077)

    def test_packaged_runner_exposes_only_platform_package(self):
        import_root = _packaged_import_root(self.root)
        self.assertEqual((import_root / "rexp").resolve(), Path(__file__).resolve().parents[1] / "rexp")
        self.assertFalse((import_root / "pydantic").exists())

    def test_packaged_runner_uses_selected_python(self):
        target_python = os.environ.get("REXP_CROSS_ENV_PY")
        if not target_python or not Path(target_python).is_file():
            self.skipTest("REXP_CROSS_ENV_PY is not set to a second Python interpreter")
        self.create_project()
        self.run_cli("node", "env", "add", "cross", "--python", target_python)
        cfg = self.write_config("p1", "v1", "cross", **{
            "experiment.environment": "cross",
            "experiment.generation.total_samples": 10,
        })
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            run = self.wait_status(run_id, {"COMPLETED"})
            self.assertEqual(run["python_executable"], target_python)
        finally:
            self.stop_scheduler()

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
            expected = "python.exe" if os.name == "nt" else "bin/python"
            self.assertTrue(
                r["python_executable"].replace("\\", "/").endswith(f"envs/dream/{expected}"),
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
