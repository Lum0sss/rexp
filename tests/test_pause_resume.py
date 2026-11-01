"""Graceful pause (rexp stop) then resume from checkpoint."""

from __future__ import annotations

from tests.helpers import PlatformTestCase


class TestPauseResume(PlatformTestCase):
    def test_stop_pauses_then_start_automatically_resumes(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 400,
               "experiment.generation.sleep_seconds": 0.02,
               "experiment.checkpoint.interval_samples": 25},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            self.wait_running_progress(run_id, 30)
        finally:
            self.stop_scheduler()

        r = self.wait_status(run_id, {"PAUSED"}, timeout=60)
        self.assertLess(r["progress"], 400)
        ckpt_dir = self.root / "runs" / "p1" / "v1" / run_id / "checkpoints"
        self.assertTrue((ckpt_dir / "manifest.jsonl").exists())

        # Starting the scheduler resumes the paused run without a separate command.
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"COMPLETED"})
        finally:
            self.stop_scheduler()
        self.assertEqual(r["progress"], 400)
        log = (self.root / "runs" / "p1" / "v1" / run_id / "logs" / "experiment.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("resuming from", log)
        self.assertLess(len((ckpt_dir / "manifest.jsonl").read_text().splitlines()), 30)

