"""POSIX runner isolation and Linux child-process recovery."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

from rexp.core.process import is_process_alive, kill_process_tree
from tests.helpers import PlatformTestCase


class TestProcessHelpers(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux /proc semantics")
    def test_unreaped_zombie_is_not_alive(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            time.sleep(0.2)
            self.assertFalse(is_process_alive(proc.pid))
        finally:
            proc.wait(timeout=5)

    @unittest.skipIf(os.name == "nt", "POSIX process groups")
    def test_kill_tree_does_not_signal_another_group_leader(self):
        with (
            mock.patch("rexp.core.process.os.getpgid", return_value=456),
            mock.patch("rexp.core.process.os.killpg") as kill_group,
            mock.patch("rexp.core.process.os.kill") as kill_one,
        ):
            kill_process_tree(123)
        kill_one.assert_called_once_with(123, signal.SIGKILL)
        kill_group.assert_not_called()


@unittest.skipIf(os.name == "nt", "POSIX process groups")
class TestLinuxRunnerRecovery(PlatformTestCase):
    def test_runner_has_own_group_and_crash_is_recovered(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 600,
               "experiment.generation.sleep_seconds": 0.02},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            running = self.wait_running_progress(run_id, 20)
            pid = running["pid"]
            self.assertEqual(os.getpgid(pid), pid)
            os.kill(pid, signal.SIGKILL)
            recovered = self.wait_status(run_id, {"RECOVERABLE"}, timeout=30)
            self.assertTrue(recovered["checkpoint_meta"])
            deadline = time.time() + 10
            while run_id in self.sched._procs and time.time() < deadline:
                time.sleep(0.1)
            self.assertNotIn(run_id, self.sched._procs)
        finally:
            self.stop_scheduler()
