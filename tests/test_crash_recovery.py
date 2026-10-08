"""Simulated power loss: kill runner, restart platform, RECOVERABLE, resume."""

from __future__ import annotations

from rexp.core.process import kill_process_tree
from tests.helpers import PlatformTestCase


class TestCrashRecovery(PlatformTestCase):
    def test_kill_recover_resume(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 600,
               "experiment.generation.sleep_seconds": 0.02},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        store = self.store()
        try:
            running = self.wait_running_progress(run_id, 20)
            pid = running["pid"]
            self.assertIsNotNone(pid)
        finally:
            store.close()
        self.sched.halt()
        self.sched = None
        self._sched_store.close()
        self._sched_store = None
        kill_process_tree(pid)

        # restart = "next morning"; crashed RUNNING run must become RECOVERABLE
        self.start_scheduler()
        try:
            rec = self.wait_status(run_id, {"RECOVERABLE"})
            self.assertTrue(rec["checkpoint_meta"])
        finally:
            self.stop_scheduler()

        self.run_cli("run", "resume", run_id)
        self.start_scheduler()
        try:
            done = self.wait_status(run_id, {"COMPLETED"})
        finally:
            self.stop_scheduler()
        self.assertEqual(done["progress"], 600)
        log = (self.root / "runs" / "p1" / "v1" / run_id / "logs" / "experiment.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("Resuming run", log)
        self.assertIn("resuming from", log)

