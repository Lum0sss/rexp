"""End-to-end lifecycle: init -> project -> submit -> start -> complete."""

from __future__ import annotations

import json
import time

from rexp.core.provenance import get_git_commit
from tests.helpers import PlatformTestCase, REPO


class TestLifecycle(PlatformTestCase):
    def test_full_run_flow_and_no_pollution(self):
        self.create_project()
        run_id = self.submit()
        run_dir = self.root / "runs" / "p1" / "v1" / run_id
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"COMPLETED"})
            self.assertEqual(r["progress"], 40)
            metrics_file = run_dir / "evaluation" / "metrics.json"
            deadline = time.time() + 15
            while not metrics_file.exists() and time.time() < deadline:
                time.sleep(0.5)
            self.assertTrue(metrics_file.exists(), "auto-evaluation should write metrics.json")
        finally:
            self.stop_scheduler()

        run_dir = self.root / "runs" / "p1" / "v1" / run_id
        for sub in (
            "metadata", "logs", "checkpoints", "artifacts",
            "evaluation", "analysis", "analysis/plots",
        ):
            self.assertTrue((run_dir / sub).is_dir(), sub)
        self.assertTrue((run_dir / "metadata" / "config.yaml").exists())
        self.assertTrue((run_dir / "metadata" / "provenance.json").exists())
        self.assertTrue((run_dir / "metadata" / "environment.json").exists())
        self.assertTrue((run_dir / "logs" / "experiment.log").exists())

        prov = self.read_json(f"runs/p1/v1/{run_id}/metadata/provenance.json")
        self.assertEqual(prov["run_id"], run_id)
        self.assertEqual(prov["project"], "p1")
        self.assertEqual(prov["platform_git_commit"], get_git_commit(REPO))
        self.assertTrue(prov["python_executable"])

        env = self.read_json(f"runs/p1/v1/{run_id}/metadata/environment.json")
        self.assertIn("python", env)
        self.assertIn("packages", env)

        metrics = self.read_json(f"runs/p1/v1/{run_id}/evaluation/metrics.json")
        self.assertIn("summarize", metrics)
        self.assertEqual(metrics["summarize"]["samples"], 40)

        # pollution checks: no runtime files in research/ or root
        research_files = list((self.root / "research").rglob("*"))
        for f in research_files:
            self.assertNotIn(f.suffix, {".log", ".pt", ".npy", ".csv"}, f)
        stray = [p for p in self.root.iterdir() if p.name not in
                 {"configs", "research", "runs", "models_store", "datasets_store",
                  "cache", "tmp", "docs", "skills", ".platform"}]
        self.assertEqual(stray, [])
        self.assertFalse((self.root / "plugins").exists())
        self.assertTrue((self.root / "tmp").is_dir())
        self.assertEqual([p.name for p in (self.root / "tmp").iterdir() if p.name != "README.txt"], [])

    def test_multiple_runs_and_versions_coexist(self):
        self.create_project("p1", "v1")
        self.create_project("p1", "v2")
        run_a = self.submit("p1", "v1")
        run_b = self.submit("p1", "v2")
        self.assertEqual(run_a, "run_001")
        self.assertEqual(run_b, "run_002")
        self.assertTrue((self.root / "research" / "p1" / "v1").exists())
        self.assertTrue((self.root / "research" / "p1" / "v2").exists())
