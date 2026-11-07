"""Restart recovery validates checkpoints and never revives finished/cancelled runs."""

import json
from unittest import mock

from rexp.core.paths import Paths
from rexp.core.storage import create_run_dirs, save_checkpoint
from rexp.server.runner import ExperimentContext
from rexp.server.scheduler import Scheduler
from tests.helpers import PlatformTestCase


class TestStartupResume(PlatformTestCase):
    def record(self, status="PAUSED", checkpoint=True, run_id="run_001"):
        store = self.store()
        record = {"run_id": run_id, "project": "p1", "version": "v1", "status": status,
                  "progress": 9, "pid": 99999999, "allocated_gpu_ids": "[1]",
                  "submitted_at": "2026-10-16T08:00:00+00:00"}
        run_dir = create_run_dirs(Paths(self.root), "p1", "v1", run_id)
        if checkpoint:
            meta = save_checkpoint(run_dir, 5, {"completed": 5})
            record["checkpoint_meta"] = json.dumps(meta)
        store.add_run(record)
        return store, Scheduler(Paths(self.root), store)

    def test_resume_rewinds_to_saved_progress_and_releases_old_allocation(self):
        for status in ("PAUSED", "RECOVERABLE"):
            with self.subTest(status=status):
                store, scheduler = self.record(status, run_id=f"run_{status}")
                try:
                    scheduler._resume_startup_runs({f"run_{status}"})
                    run = store.get_run(f"run_{status}")
                    self.assertEqual(run["status"], "PENDING")
                    self.assertEqual(run["resume_requested"], 1)
                    self.assertEqual(run["progress"], 5)
                    self.assertIsNone(run["pid"])
                    self.assertIsNone(run["allocated_gpu_ids"])
                finally:
                    store.close()

    def test_missing_or_corrupt_checkpoint_stays_paused_with_reason(self):
        for checkpoint in (False, True):
            run_id = f"run_{checkpoint}"
            store, scheduler = self.record(checkpoint=checkpoint, run_id=run_id)
            try:
                if checkpoint:
                    meta = json.loads(store.get_run(run_id)["checkpoint_meta"])
                    (Paths(self.root).run_dir("p1", "v1", run_id) / "checkpoints" / meta["file"]).write_text("corrupted")
                scheduler._resume_startup_runs({run_id})
                run = store.get_run(run_id)
                self.assertEqual(run["status"], "PAUSED")
                self.assertIn("no valid checkpoint", run["wait_reason"])
            finally:
                store.close()

    def test_terminal_runs_and_concurrent_cancellation_are_never_resumed(self):
        for status in ("FAILED", "CANCELLED", "COMPLETED"):
            store, scheduler = self.record(status, run_id=f"run_{status}")
            try:
                scheduler._resume_startup_runs({f"run_{status}"})
                self.assertEqual(store.get_run(f"run_{status}")["status"], status)
            finally:
                store.close()
        store, scheduler = self.record()
        try:
            def cancelled_during_probe(_run_dir):
                store.update_run("run_001", status="CANCELLED")
                return {"progress": 5, "payload": {}}
            with mock.patch("rexp.server.scheduler.latest_checkpoint", side_effect=cancelled_during_probe):
                scheduler._resume_startup_runs({"run_001"})
            self.assertEqual(store.get_run("run_001")["status"], "CANCELLED")
        finally:
            store.close()

    def test_previous_runner_must_finish_cleanup_before_requeue(self):
        store, scheduler = self.record()
        candidates = {"run_001"}
        try:
            with mock.patch("rexp.server.scheduler.is_process_group_alive", return_value=True):
                scheduler._resume_startup_runs(candidates)
            self.assertEqual(store.get_run("run_001")["status"], "PAUSED")
            self.assertEqual(candidates, {"run_001"})
            with mock.patch("rexp.server.scheduler.is_process_group_alive", return_value=False):
                scheduler._resume_startup_runs(candidates)
            self.assertEqual(store.get_run("run_001")["status"], "PENDING")
            self.assertEqual(candidates, set())
        finally:
            store.close()

    def test_manual_resume_uses_the_same_checkpoint_validation(self):
        store, _scheduler = self.record()
        store.close()
        self.run_cli("run", "resume", "run_001")
        store, _scheduler = self.record(checkpoint=False, run_id="run_002")
        store.close()
        response = self.run_cli("run", "resume", "run_002", check=False)
        self.assertNotEqual(response.returncode, 0)
        store = self.store()
        self.assertEqual(store.get_run("run_002")["status"], "PAUSED")
        store.close()

    def test_progress_updates_display_without_creating_checkpoint(self):
        store, _scheduler = self.record(checkpoint=False)
        record = store.get_run("run_001")
        record["config_snapshot"] = "experiment:\n  name: progress-test\n"
        ctx = ExperimentContext(Paths(self.root), store, record)
        try:
            ctx.report_progress(10)
            self.assertEqual(store.get_run("run_001")["progress"], 10)
            self.assertIsNone(store.get_run("run_001")["checkpoint_meta"])
            self.assertFalse((ctx.run_dir / "checkpoints/manifest.jsonl").exists())
        finally:
            ctx.close()
            store.close()

    def test_service_recovery_only_resumes_interrupted_work(self):
        store,scheduler=self.record(run_id='run_manual')
        store.close()
        store,scheduler=self.record(run_id='run_shutdown')
        try:
            store.update_run('run_shutdown',resume_on_start=1)
            scheduler.resume_interrupted=True
            scheduler._resume_startup_runs({'run_manual','run_shutdown'})
            self.assertEqual(store.get_run('run_manual')['status'],'PAUSED')
            self.assertEqual(store.get_run('run_shutdown')['status'],'PENDING')
            self.assertEqual(store.get_run('run_shutdown')['resume_on_start'],0)
        finally: store.close()

    def test_manual_pause_is_not_reclassified_by_scheduler_shutdown(self):
        store,scheduler=self.record(status='RUNNING')
        try:
            from rexp.server.services import pause_run
            pause_run(Paths(self.root),'run_001')
            scheduler._request_pause(store.get_run('run_001'),resume_after_start=True)
            self.assertEqual(store.get_run('run_001')['resume_on_start'],0)
        finally: store.close()

    def test_crash_recovery_marks_active_work_for_service_restart(self):
        from rexp.core.config import load_platform_config
        store,scheduler=self.record(status='RUNNING')
        try:
            scheduler._recover_crashes(load_platform_config(Paths(self.root)))
            self.assertEqual(store.get_run('run_001')['resume_on_start'],1)
            scheduler.resume_interrupted=True
            scheduler._resume_startup_runs({'run_001'})
            self.assertEqual(store.get_run('run_001')['status'],'PENDING')
        finally: store.close()
