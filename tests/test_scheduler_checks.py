"""Scheduler precondition checks: resource / node / schedule / env."""

from __future__ import annotations

from unittest import mock

from tests.helpers import PlatformTestCase


class TestSchedulerChecks(PlatformTestCase):
    def test_resource_mismatch_waits(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.resources.gpu_count": 1,
               "experiment.resources.min_vram_gb": 99999},
        )
        run_id = self.submit(config_path=cfg)
        from rexp.server import node as node_local

        hardware = node_local.detect_local_node()
        hardware.update(gpu_count=1, gpu_vram_mb=8192,
                        gpu_devices='[{"index":0,"name":"test","memory_mb":8192}]')
        with mock.patch.object(node_local, "detect_local_node", return_value=hardware), \
             mock.patch.object(node_local, "_detect_nvidia_gpus", return_value=("test", 1, 8192, "", [{"index": 0, "name": "test", "memory_mb": 8192}])):
            self.start_scheduler()
            try:
                r = self.wait_status(run_id, {"WAITING_FOR_RESOURCE"})
                self.assertIn("VRAM", r["wait_reason"])
            finally:
                self.stop_scheduler()

    def test_target_node_waits(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.target.node": "lab-workstation"},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"WAITING_FOR_NODE"})
            self.assertIn("lab-workstation", r["wait_reason"])
        finally:
            self.stop_scheduler()

    def test_unknown_environment_waits(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.environment": "nope"},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"WAITING_FOR_RESOURCE"})
            self.assertIn("nope", r["wait_reason"])
        finally:
            self.stop_scheduler()

    def test_schedule_window_waits(self):
        self.create_project()
        self.run_cli(
            "node", "schedule-set", "--enabled",
            "--latest-run-time", "23:59",
            "--pause-before-minutes", "5",
        )
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.estimated_minutes": 9999},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            r = self.wait_status(run_id, {"WAITING_FOR_SCHEDULE"})
            self.assertIn("latest run time", r["wait_reason"])
        finally:
            self.stop_scheduler()

    def test_auto_pause_at_window_cutoff(self):
        # Deterministic: let the run start with no schedule, then enable a
        # schedule whose pause cutoff is already in the past. The scheduler
        # reloads nodes.yaml every tick, so the running experiment gets paused.
        import datetime
        from zoneinfo import ZoneInfo

        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 500,
               "experiment.generation.sleep_seconds": 0.02},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            self.wait_running_progress(run_id, 10)
            # Match the schedule's timezone, which can differ from the host's.
            now = datetime.datetime.now(ZoneInfo("Asia/Shanghai"))
            # Keep the cutoff in the past even across midnight: latest is
            # twenty minutes ahead, and pausing starts sixty minutes before it.
            latest = (now + datetime.timedelta(minutes=20)).strftime("%H:%M")
            self.run_cli(
                "node", "schedule-set", "--enabled",
                "--latest-run-time", latest,
                "--pause-before-minutes", "60",
            )
            self.wait_status(run_id, {"PAUSED"}, timeout=90)
        finally:
            self.stop_scheduler()
