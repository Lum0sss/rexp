"""User-facing command checks and safe project upload boundaries."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rexp.core.config import load_nodes_config
from rexp.core.paths import Paths
from rexp.core.schemas import NodeEnvironment
from rexp.server.scheduler import resolve_env_python
from rexp.server.services import upload_project_files
from tests.helpers import PlatformTestCase, REPO


class TestCommandAudit(PlatformTestCase):
    def test_start_recovers_stale_scheduler_state(self):
        from rexp.cli.main import start

        store = self.store()
        store.set_platform_status("RUNNING", scheduler_pid=99999999)
        store.close()
        stop_request = Paths(self.root).stop_request()
        stop_request.write_text("old request", encoding="utf-8")

        observed = []
        def fake_run_forever(_scheduler):
            check = self.store()
            observed.append(check.get_platform_status()["status"])
            check.close()

        with mock.patch.dict(os.environ, {"PLATFORM_ROOT": str(self.root)}), mock.patch(
            "rexp.server.scheduler.Scheduler.run_forever", fake_run_forever
        ):
            start()
        self.assertEqual(observed, ["OFF"])
        self.assertFalse(stop_request.exists())

    def test_client_commands_are_absent_on_ssh_branch(self):
        help_text = self.run_cli("--help").stdout
        self.assertNotIn("client", help_text)
        missing = self.run_cli("client", "--help", check=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("No such command", missing.stdout + missing.stderr)

    def test_project_status_and_run_output_discovery(self):
        empty = self.run_cli("project", "list")
        self.assertIn("No projects", empty.stdout)
        self.create_project()
        self.assertIn("p1", self.run_cli("project", "list").stdout)
        self.assertIn(str(self.root.resolve()), self.run_cli("status").stdout)

        run_id = self.submit()
        submitted = self.run_cli("submit", "p1", "v1", "--config", str(self.write_config(name="second")))
        self.assertIn("platform Python", submitted.stdout)
        shown = self.run_cli("run", "show", run_id)
        self.assertIn("run_dir:", shown.stdout)
        self.assertIn("experiment.log", shown.stdout)
        self.assertIn("artifacts", shown.stdout)

        self.assertIn("No experiment log yet", self.run_cli("run", "logs", run_id).stdout)
        log = self.root / "runs" / "p1" / "v1" / run_id / "logs" / "experiment.log"
        log.write_text("first\nsecond\nthird\n", encoding="utf-8")
        tail = self.run_cli("run", "logs", run_id, "--lines", "2")
        self.assertEqual(tail.stdout, "second\nthird\n")

    def test_readding_environment_clears_old_probe(self):
        store = self.store()
        store.set_env_cache("sample", python="/old/python", python_version="0", torch="old")
        store.close()
        self.run_cli("node", "env", "add", "sample", "--python", sys.executable)
        store = self.store()
        self.assertIsNone(store.get_env_cache("sample"))
        store.set_env_cache("sample", python=sys.executable)
        store.close()
        self.run_cli("node", "env", "remove", "sample")
        store = self.store()
        self.assertIsNone(store.get_env_cache("sample"))
        store.close()

    def test_install_deps_clears_probe_after_success(self):
        from rexp.cli.main import node_env_install_deps

        self.run_cli("node", "env", "add", "sample", "--python", sys.executable)
        store = self.store()
        store.set_env_cache("sample", python=sys.executable, torch="old")
        store.close()
        with mock.patch.dict(os.environ, {"PLATFORM_ROOT": str(self.root)}), mock.patch(
            "rexp.server.dependencies.subprocess.run", return_value=SimpleNamespace(returncode=0)
        ), mock.patch(
            "rexp.server.dependencies.environment_mutation_info", return_value={
                "python": sys.executable, "environment": "sample", "active_runs": [],
                "scheduler_status": "OFF", "is_platform_python": False,
            }
        ):
            node_env_install_deps("sample", research=False, yes=True)
        store = self.store()
        self.assertIsNone(store.get_env_cache("sample"))
        store.close()

    def test_broken_registered_default_does_not_use_platform_python(self):
        nodes = load_nodes_config(Paths(self.root))
        nodes.environments["default"] = NodeEnvironment(name="default", python="/missing/python")
        self.assertIsNone(resolve_env_python(nodes, "default"))
        del nodes.environments["default"]
        self.assertEqual(resolve_env_python(nodes, "default"), sys.executable)

    def test_schedule_command_cannot_rename_node(self):
        before = load_nodes_config(Paths(self.root)).node_id
        result = self.run_cli("node", "schedule-set", "--node-id", "other", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(load_nodes_config(Paths(self.root)).node_id, before)

    def test_init_override_keeps_saved_root_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "user"
            home.mkdir()
            saved = "/previous/platform"
            (home / "config.yaml").write_text(f"platform_root: {saved}\n", encoding="utf-8")
            temporary_root = Path(tmp) / "temporary"
            env = {**os.environ, "REXP_HOME": str(home), "PLATFORM_ROOT": str(temporary_root)}
            completed = subprocess.run(
                [sys.executable, str(REPO / "lab.py"), "init", "--root", str(temporary_root), "--yes", "--skip-default-env"],
                env=env, cwd=REPO, text=True, capture_output=True, check=True,
            )
            self.assertIn("saved platform root remains", completed.stdout)
            self.assertIn(saved, (home / "config.yaml").read_text(encoding="utf-8"))

    def test_upload_rejects_paths_outside_project(self):
        paths = Paths(self.root)
        payload = base64.b64encode(b"unexpected").decode("ascii")
        for rel in ("../v1-sibling/file.txt", "../../outside.txt", "/tmp/outside.txt"):
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                upload_project_files(paths, "p1", "v1", {rel: payload})
        self.assertFalse((self.root / "research" / "p1" / "v1").exists())
        with self.assertRaises(ValueError):
            upload_project_files(paths, "../outside", "v1", {"file.txt": payload})
        with self.assertRaises(ValueError):
            upload_project_files(paths, "p1", "../outside", {"file.txt": payload})
        uploaded = upload_project_files(paths, "中文项目", "版本一", {"file.txt": payload})
        self.assertEqual(uploaded["count"], 1)
        self.assertTrue((self.root / "research" / "中文项目" / "版本一" / "file.txt").is_file())
