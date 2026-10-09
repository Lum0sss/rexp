"""CLI smoke tests."""

from __future__ import annotations

from tests.helpers import PlatformTestCase


class TestCLI(PlatformTestCase):
    def test_version_and_doctor(self):
        r = self.run_cli("version")
        self.assertIn("REXP", r.stdout)
        r = self.run_cli("doctor")
        self.assertIn("Platform root", r.stdout)
        self.assertIn("Platform runtime", r.stdout)
        self.assertIn("Host hardware", r.stdout)
        self.assertIn("Experiment environments", r.stdout)
        self.assertNotIn("Git", r.stdout)

    def test_local_mcp_command_matches_documentation(self):
        self.assertEqual(self.run_cli("mcp", "--help").returncode, 0)
        legacy = self.run_cli("server-mcp", "--help", check=False)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("No such command", legacy.stdout + legacy.stderr)

    def test_node_info_only_shows_hardware(self):
        r = self.run_cli("node", "info")
        self.assertIn("Host hardware", r.stdout)
        self.assertIn("gpu_name", r.stdout)
        self.assertNotIn("│ torch", r.stdout)
        self.assertNotIn("│ cuda", r.stdout)
        self.assertNotIn("│ python", r.stdout)

    def test_status_queue_runs_run_show(self):
        self.create_project()
        run_id = self.submit()
        self.run_cli("queue")
        r = self.run_cli("runs")
        self.assertIn(run_id, r.stdout)
        r = self.run_cli("run", "show", run_id)
        self.assertIn("status: PENDING", r.stdout)
        self.assertIn("evaluation: waiting for execution to complete", r.stdout)
        r = self.run_cli("status")
        self.assertIn("PENDING", r.stdout)
        self.assertIn("Automatic evaluation: on", r.stdout)

    def test_project_create_only_has_nested_entry(self):
        self.assertEqual(self.run_cli("project", "create", "--help").returncode, 0)
        legacy = self.run_cli("project-create", "--help", check=False)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("No such command", legacy.stdout + legacy.stderr)

    def test_run_flat_aliases_are_not_exposed(self):
        for command in ("run-show", "resume", "cancel", "retry", "eval", "analyze"):
            with self.subTest(command=command):
                result = self.run_cli(command, "--help", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No such command", result.stdout + result.stderr)

    def test_analyze_without_default_lists_available_scripts(self):
        self.create_project()
        config = self.write_config(**{"experiment.analysis": []})
        run_id = self.submit(config_path=config)
        result = self.run_cli("run", "analyze", run_id, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no default analysis", result.stdout)
        self.assertIn("analyze", result.stdout)
        self.assertIn("--script", result.stdout)
