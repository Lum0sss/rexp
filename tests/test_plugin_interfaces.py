"""Release skills, shared interfaces and safe experiment environment maintenance."""
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rexp.core.paths import Paths
from rexp.core.storage import save_checkpoint, latest_checkpoint
from rexp.server import services
from rexp.server.dependencies import install_environment_dependencies, environment_mutation_info
from rexp.server.mcp import build_mcp
from tests.helpers import PlatformTestCase, REPO


class TestPluginInterfaces(PlatformTestCase):
    def test_skills_need_no_initialized_root_and_match_native_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "REXP_HOME": tmp, "PLATFORM_ROOT": str(Path(tmp) / "not-initialized")}
            result = subprocess.run([sys.executable, str(REPO / "lab.py"), "skills", "list", "--json"],
                                    cwd=REPO, env=env, capture_output=True, text=True, check=True)
        catalog = json.loads(result.stdout)
        self.assertEqual(catalog, services.skill_catalog())
        self.assertEqual({s["name"] for s in catalog["skills"]}, {"experiment-authoring", "platform-operations"})
        for content in services.list_skills().values():
            self.assertNotIn("rexp.inspect", content)
            self.assertNotIn("rexp.*", content)
            self.assertNotIn("pathsByConnection", content)
        name = "platform-operations"
        document = json.loads(self.run_cli("skills", "show", name, "--json").stdout)
        self.assertEqual(document["content"], services.list_skills()[name])
        self.assertEqual(document["sha256"], hashlib.sha256(document["content"].encode()).hexdigest())
        self.assertEqual(self.run_cli("skills", "show", name).stdout, document["content"])
        self.assertNotEqual(self.run_cli("skills", "show", "../outside", check=False).returncode, 0)
        mcp = build_mcp(Paths(self.root))
        raw = asyncio.run(mcp._tool_manager.call_tool("read_skill", {"name": name}))
        self.assertEqual(raw, document)

    def test_status_queue_details_logs_and_scheduler_feedback(self):
        self.create_project()
        run_id = self.submit()
        status = json.loads(self.run_cli("status", "--json").stdout)
        self.assertEqual(status["runs_by_status"], {"PENDING": 1})
        self.assertFalse(status["scheduler"]["alive"])
        queued = json.loads(self.run_cli("queue", "--json").stdout)
        self.assertEqual(queued["runs"][0]["run_id"], run_id)
        text = self.run_cli("queue").stdout
        self.assertIn("desc", text)
        self.assertIn("request", text)
        shown = json.loads(self.run_cli("run", "show", run_id, "--json").stdout)
        self.assertIsNone(shown["checkpoint"]["latest"])
        self.assertFalse(shown["checkpoint"]["can_resume"])
        self.assertTrue(shown["log"].endswith("experiment.log"))
        self.assertEqual(len(shown["results"]), 3)
        logs = json.loads(self.run_cli("run", "logs", run_id, "--json").stdout)
        self.assertFalse(logs["exists"])
        submit = self.run_cli("submit", "p1", "v1", "-c", str(self.write_config(name="another"))).stdout
        self.assertIn("Submission queued only", submit)
        store = self.store()
        store.set_platform_status("IDLE", scheduler_pid=99999999)
        store.close()
        self.assertTrue(services.scheduler_info(Paths(self.root))["stale"])
        self.assertEqual(services.scheduler_info(Paths(self.root))["status"], "OFF")
        self.assertEqual(len(services.list_runs(Paths(self.root), limit=1)), 1)
        with self.assertRaises(ValueError):
            services.list_runs(Paths(self.root), limit=0)

    def test_checkpoint_metadata_integrity_and_resume_reason(self):
        self.create_project()
        run_id = self.submit()
        paths = Paths(self.root)
        directory = paths.run_dir("p1", "v1", run_id)
        save_checkpoint(directory, 10, {"sample": 10})
        newest = save_checkpoint(directory, 20, b"tensor bytes")
        (directory / "checkpoints" / newest["file"]).write_bytes(b"corrupted")
        with (directory / "checkpoints" / "manifest.jsonl").open("a") as f:
            f.write('{}\n{"file":"../../outside"}\nnot-json\n')
        store = self.store()
        store.update_run(run_id, status="PAUSED", progress=25)
        store.close()
        info = services.get_run(paths, run_id)["checkpoint"]
        self.assertEqual(info["latest"]["progress"], 10)
        self.assertEqual(info["progress_since_checkpoint"], 15)
        self.assertTrue(info["can_resume"])
        self.assertEqual(latest_checkpoint(directory)["progress"], 10)
        with mock.patch("rexp.core.process.is_process_group_alive", return_value=True):
            self.assertIn("still alive", services.get_run(paths, run_id)["checkpoint"]["resume_blocked_reason"])

    def test_cancel_reports_process_exit_separately(self):
        self.create_project()
        run_id = self.submit()
        with mock.patch("rexp.core.process.is_process_group_alive", return_value=True):
            result = services.cancel_run(Paths(self.root), run_id)
        self.assertEqual(result["status"], "CANCELLED")
        self.assertEqual(result["cancellation"], {"requested": True, "process_alive": True})
        self.assertTrue((Paths(self.root).run_dir("p1", "v1", run_id) / "logs" / "pause.request").exists())

    def test_single_run_pause_resume_lifecycle_leaves_scheduler_running(self):
        self.create_project()
        run_id = self.submit(config_path=self.write_config(**{
            "experiment.generation.total_samples": 100, "experiment.generation.sleep_seconds": .04,
        }))
        paths = Paths(self.root)
        self.start_scheduler()
        self.wait_running_progress(run_id, 2)
        result = json.loads(self.run_cli("run", "pause", run_id, "--json").stdout)
        self.assertTrue(result["pause"]["cooperative"])
        self.wait_status(run_id, {"PAUSED"})
        self.assertTrue(services.scheduler_info(paths)["accepting_work"])
        # The runner may take a moment to exit after committing PAUSED.
        import time
        for _ in range(60):
            if services.get_run(paths, run_id)["checkpoint"]["can_resume"]:
                break
            time.sleep(.1)
        result = json.loads(self.run_cli("run", "resume", run_id, "--json").stdout)
        self.assertIn(result["status"], {"PENDING", "RUNNING"})
        self.assertTrue(result["scheduler"]["accepting_work"])
        self.wait_status(run_id, {"COMPLETED"})

    def test_pause_validates_state_is_idempotent_and_does_not_revive_cancelled_run(self):
        self.create_project()
        run_id = self.submit()
        paths = Paths(self.root)
        with self.assertRaises(ValueError):
            services.pause_run(paths, run_id)
        store = self.store()
        store.update_run(run_id, status="RUNNING")
        self.assertEqual(services.pause_run(paths, run_id)["status"], "PAUSING")
        self.assertEqual(services.pause_run(paths, run_id)["status"], "PAUSING")
        store.update_run(run_id, status="CANCELLED")
        self.assertFalse(store.update_run_if_status(run_id, ("RUNNING",), status="PAUSING"))
        with self.assertRaises(ValueError):
            services.pause_run(paths, run_id)
        self.assertEqual(store.get_run(run_id)["status"], "CANCELLED")
        actions = services.get_run(paths, run_id)["management"]["actions"]
        self.assertFalse(actions["pause"]["enabled"])
        self.assertTrue(actions["clean"]["enabled"])
        store.close()

    def test_pause_signal_failure_rolls_back_request(self):
        self.create_project()
        run_id = self.submit()
        store = self.store()
        store.update_run(run_id, status="RUNNING")
        with mock.patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                services.pause_run(Paths(self.root), run_id)
        self.assertEqual(store.get_run(run_id)["status"], "RUNNING")
        store.close()

    def test_environment_rebind_and_removal_protect_unfinished_runs(self):
        self.run_cli("node", "env", "add", "work", "--python", sys.executable)
        self.create_project()
        self.submit(config_path=self.write_config(**{"experiment.environment": "work"}))
        for args in (("remove", "work"), ("add", "work", "--python", "/another/python")):
            result = self.run_cli("node", "env", *args, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unfinished runs", result.stdout)
        self.run_cli("node", "env", "update", "work", "--description", "相同依赖可复用")
        # Same interpreter binding is safe; changing metadata does not move queued work.
        self.run_cli("node", "env", "add", "work", "--python", sys.executable)

    def test_install_guards_apply_to_both_dependency_entrypoints(self):
        paths = Paths(self.root)
        self.run_cli("node", "env", "add", "work", "--python", sys.executable)
        info = {"environment": "work", "python": sys.executable, "scheduler_status": "OFF",
                "active_runs": [], "is_platform_python": False}
        for patch in ({"is_platform_python": True}, {"active_runs": ["run_001"]}, {"scheduler_status": "IDLE"}):
            with self.subTest(patch=patch), mock.patch(
                "rexp.server.dependencies.environment_mutation_info", return_value={**info, **patch}
            ), mock.patch("rexp.server.dependencies.subprocess.run") as pip:
                with self.assertRaises(RuntimeError):
                    install_environment_dependencies(paths, "work")
                pip.assert_not_called()
        denied = self.run_cli("node", "env", "install-deps", "work", check=False)
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("--yes", denied.stdout)

    def test_environment_alias_checks_live_cancelled_process(self):
        self.run_cli("node", "env", "add", "work", "--python", sys.executable)
        self.run_cli("node", "env", "add", "alias", "--python", sys.executable)
        self.create_project()
        run_id = self.submit(config_path=self.write_config(**{"experiment.environment": "work"}))
        store = self.store()
        store.update_run(run_id, status="CANCELLED", pid=12345)
        store.close()
        with mock.patch("rexp.core.process.is_process_group_alive", return_value=True):
            info = environment_mutation_info(Paths(self.root), "alias", facts={"prefix": sys.prefix})
        self.assertEqual(info["active_runs"], [run_id])

    def test_policy_validation_matches_native_and_cli(self):
        paths = Paths(self.root)
        for kwargs in ({"timezone": "Not/AZone"}, {"latest_run_time": "25:00"}, {"pause_before_minutes": -1}):
            with self.assertRaises(ValueError):
                services.node_schedule(paths, **kwargs)
        for args in (("--timezone", "Not/AZone"), ("--latest-run-time", "25:00"), ("--pause-before-minutes", "-1")):
            self.assertNotEqual(self.run_cli("node", "schedule-set", *args, check=False).returncode, 0)
        self.assertNotEqual(self.run_cli("project", "create", "p1", "--domain", "unused", check=False).returncode, 0)
        tools = {tool.name for tool in asyncio.run(build_mcp(paths).list_tools())}
        self.assertTrue({"status", "read_skill", "skill_catalog", "logs", "env_show", "node_schedule", "node_gpu_limit"} <= tools)
