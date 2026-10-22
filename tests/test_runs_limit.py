"""Recent-run selection, filters and the complete machine-readable history."""

import json
import re

from rexp.core.config import load_nodes_config
from rexp.core.paths import Paths
from tests.helpers import PlatformTestCase


class TestRunsLimit(PlatformTestCase):
    def seed_runs(self, count=40):
        store = self.store()
        for number in range(1, count + 1):
            store.add_run({
                "run_id": f"run_{number:03d}",
                "project": "baseline" if number % 2 == 0 else "comparison",
                "version": "v1", "status": "COMPLETED" if number % 4 == 0 else "FAILED",
                "description": f"验证样本 {number}",
                "submitted_at": f"2026-10-16T08:00:{number:02d}+00:00",
            })
        store.close()

    def ids(self, *args):
        return [r["run_id"] for r in json.loads(self.run_cli("runs", "--json", *args).stdout)["runs"]]

    def test_terminal_defaults_to_latest_thirty_and_all_restores_history(self):
        self.seed_runs()
        recent = re.findall(r"run_\d+", self.run_cli("runs").stdout)
        self.assertEqual(recent, [f"run_{n:03d}" for n in range(40, 10, -1)])
        all_rows = re.findall(r"run_\d+", self.run_cli("runs", "--all").stdout)
        self.assertEqual(all_rows, [f"run_{n:03d}" for n in range(40, 0, -1)])
        self.assertEqual(self.ids(), all_rows)

    def test_limit_applies_after_filters_to_terminal_and_json(self):
        self.seed_runs()
        args = ("--project", "baseline", "--status", "COMPLETED", "--limit", "3")
        expected = ["run_040", "run_036", "run_032"]
        self.assertEqual(self.ids(*args), expected)
        self.assertEqual(re.findall(r"run_\d+", self.run_cli("runs", *args).stdout), expected)
        self.assertEqual(self.ids("-n", "1"), ["run_040"])
        self.assertEqual(self.ids("--project", "absent", "--limit", "2"), [])

    def test_invalid_or_conflicting_limits_are_rejected(self):
        for args in (("--limit", "0"), ("--limit", "-1"), ("--all", "--limit", "3")):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_cli("runs", *args, check=False).returncode, 0)

    def test_same_second_runs_use_submission_order(self):
        store = self.store()
        for name in ("run_998", "run_999", "run_1000"):
            store.add_run({"run_id": name, "project": "baseline", "version": "v1",
                           "status": "PENDING", "submitted_at": "2026-10-16T08:00:00+00:00"})
        store.close()
        self.assertEqual(self.ids("--limit", "2"), ["run_1000", "run_999"])
        self.assertEqual(self.ids(), ["run_1000", "run_999", "run_998"])
        self.assertEqual(re.findall(r"run_\d+", self.run_cli("runs", "--all").stdout),
                         ["run_1000", "run_999", "run_998"])

    def test_daily_window_query_does_not_rewrite_configuration(self):
        path = Paths(self.root).nodes_config()
        # A query must not enable the daily cutoff or alter node configuration.
        before = path.read_bytes()
        self.run_cli("node", "schedule-set")
        self.assertEqual(path.read_bytes(), before)
        self.run_cli("node", "schedule-set", "--enabled", "--latest-run-time", "23:00", "--timezone", "UTC")
        schedule = load_nodes_config(Paths(self.root)).schedule
        self.assertTrue(schedule.enabled)
        self.assertEqual(schedule.latest_run_time, "23:00")
        facts = json.loads(self.run_cli("platform", "info", "--json").stdout)
        self.assertEqual(facts["schedule"]["timezone"], "UTC")
        self.run_cli("platform", "info")
        before = path.read_bytes()
        self.run_cli("node", "schedule-set")
        self.assertEqual(path.read_bytes(), before)
