"""CLI smoke tests."""

from __future__ import annotations

from tests.helpers import PlatformTestCase


class TestCLI(PlatformTestCase):
    def test_version_and_doctor(self):
        r = self.run_cli("version")
        self.assertIn("REXP", r.stdout)
        r = self.run_cli("doctor")
        self.assertIn("Platform root", r.stdout)

    def test_status_queue_runs_run_show(self):
        self.create_project()
        run_id = self.submit()
        self.run_cli("queue")
        r = self.run_cli("runs")
        self.assertIn(run_id, r.stdout)
        r = self.run_cli("run-show", run_id)
        self.assertIn("status: PENDING", r.stdout)
        r = self.run_cli("status")
        self.assertIn("PENDING", r.stdout)

