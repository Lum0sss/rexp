"""Shared test helpers: temp platform root + CLI + scheduler control."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]

def find_conda_exe() -> str | None:
    """Locate a conda executable for tests (CONDA_EXE > PATH > sys.prefix)."""
    import shutil

    candidates = [
        os.environ.get("CONDA_EXE", ""),
        shutil.which("conda") or "",
        str(Path(sys.prefix) / "Scripts" / "conda.exe"),
        str(Path(sys.prefix) / "Scripts" / "conda"),
        str(Path(sys.prefix) / "bin" / "conda"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


class PlatformTestCase(unittest.TestCase):
    root: Path
    sched = None

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "root"
        r = self.run_cli("init", "--root", str(self.root), "--yes", "--skip-default-env")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def tearDown(self):
        try:
            self.stop_scheduler()
        except Exception:
            pass
        self._tmp.cleanup()

    # ---- CLI ---------------------------------------------------------
    def run_cli(self, *args, root=None, timeout=180, check=True):
        cmd = [sys.executable, "-m", "rexp", *args]
        env = {**os.environ, "PLATFORM_ROOT": str(root or self.root)}
        env.pop("FORCE_COLOR", None)
        env.pop("CLICOLOR_FORCE", None)
        env["NO_COLOR"] = "1"
        env["CLICOLOR"] = "0"
        env["TERM"] = "dumb"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("REXP_HOME", str(Path(self._tmp.name) / "user-config"))
        r = subprocess.run(
            cmd,
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if check:
            self.assertEqual(
                r.returncode, 0,
                f"cli failed: {args}\nstdout={r.stdout}\nstderr={r.stderr}",
            )
        return r

    # ---- store / scheduler -------------------------------------------
    def store(self):
        from rexp.core.paths import Paths
        from rexp.core.state_store import StateStore

        return StateStore(Paths(self.root))

    def start_scheduler(self):
        from rexp.core.paths import Paths
        from rexp.core.state_store import StateStore
        from rexp.server.scheduler import Scheduler

        self._sched_store = StateStore(Paths(self.root))
        self.sched = Scheduler(Paths(self.root), self._sched_store)
        self.sched.start()

    def stop_scheduler(self):
        if getattr(self, "sched", None):
            self.sched.stop(timeout=90)
            self.sched = None
        if getattr(self, "_sched_store", None):
            self._sched_store.close()
            self._sched_store = None

    # ---- project / config / submit -----------------------------------
    def create_project(self, project="p1", version="v1"):
        self.run_cli("project", "create", project, "--version", version)

    def write_config(self, project="p1", version="v1", name="smoke", **overrides):
        cfg = {
            "experiment": {
                "name": "toy",
                "description": "验证测试实验的逐样本执行与进度记录。",
                "version": 1,
                "seed": 42,
                "domain": ["demo"],
                "target": {"node": "auto"},
                "resources": {
                    "gpu_count": 0,
                    "cpu_cores": 1,
                    "ram_gb": 1,
                    "estimated_minutes": 5,
                },
                "generation": {"total_samples": 40, "sleep_seconds": 0.01},
                "checkpoint": {"enabled": True, "interval_samples": 1},
                "evaluation": ["summarize"],
                "analysis": ["analyze"],
            }
        }

        def deep_set(d, dotted, value):
            keys = dotted.split(".")
            for key in keys[:-1]:
                d = d.setdefault(key, {})
            d[keys[-1]] = value

        for dotted, value in overrides.items():
            deep_set(cfg, dotted, value)
        if "experiment.total_samples" not in overrides:
            cfg["experiment"]["total_samples"] = cfg["experiment"]["generation"]["total_samples"]
        path = self.root / "research" / project / version / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    def submit(self, project="p1", version="v1", config_path=None):
        if config_path is None:
            config_path = self.write_config(project, version)
        self.run_cli("submit", project, version, "--config", str(config_path))
        store = self.store()
        runs = store.list_runs(project=project, version=version)
        store.close()
        self.assertEqual(len(runs), 1)
        return runs[0]["run_id"]

    def wait_status(self, run_id, statuses, timeout=180):
        store = self.store()
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            r = store.get_run(run_id)
            last = r
            if r and r["status"] in statuses:
                store.close()
                return r
            time.sleep(0.5)
        store.close()
        self.fail(f"run {run_id} did not reach {statuses}; last={last}")

    def wait_running_progress(self, run_id, min_progress, timeout=180):
        store = self.store()
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            r = store.get_run(run_id)
            last = r
            if r and r["status"] == "RUNNING" and (r.get("progress") or 0) >= min_progress:
                store.close()
                return r
            time.sleep(0.5)
        store.close()
        self.fail(f"run {run_id} did not reach progress {min_progress}; last={last}")

    def read_json(self, rel):
        with open(self.root / rel, encoding="utf-8") as f:
            return json.load(f)

