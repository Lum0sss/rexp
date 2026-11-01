"""Fixed-scope cleanup preserves run history and cannot delete external files."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from rexp.core.config import init_platform
from rexp.core.run_lock import run_operation_lock
from rexp.core.state_store import StateStore
from rexp.core.storage import create_run_dirs, save_checkpoint
from rexp.server import services
from rexp.server.mcp import build_mcp
from tests.helpers import REPO


class TestRunCleanup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = init_platform(Path(self.tmp.name) / "platform")
        self.run_id = "run_001"
        store = StateStore(self.paths)
        store.add_run({"run_id": self.run_id, "project": "p", "version": "v1", "status": "FAILED",
                       "description": "采集失败测试", "progress": 3, "total_samples": 10})
        store.close()
        self.directory = create_run_dirs(self.paths, "p", "v1", self.run_id)
        self.put("artifacts/steps/a.bin", b"a" * 2048)
        self.put("artifacts/steps/b.bin", b"b" * 1024)
        self.put("artifacts/summary.json", b"temporary summary")
        self.put("artifacts/.hidden", b"temporary hidden file")
        self.put("artifacts/preflight/report.json", b"temporary preflight")
        self.put("checkpoints/.hidden", b"old checkpoint")
        save_checkpoint(self.directory, 3, {"sample": 3})
        self.kept = ["metadata/config.yaml", "logs/experiment.log", "evaluation/metrics.json", "analysis/report.md"]
        for name in self.kept:
            self.put(name, b"preserve")
        self.script = self.paths.project_dir("p", "v1") / "experiment" / "experiment.py"
        self.script.parent.mkdir(parents=True)
        self.script.write_text("# keep script")

    def put(self, relative, content):
        target = self.directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def status(self, value, pid=None):
        store = StateStore(self.paths)
        store.update_run(self.run_id, status=value, pid=pid)
        store.close()

    def test_fixed_scope_deletes_all_contents_keeps_shells_history_and_results(self):
        preview = services.clean_run(self.paths, self.run_id)
        self.assertTrue(preview["dry_run"])
        self.assertEqual([e["path"] for e in preview["entries"]], ["checkpoints", "artifacts"])
        self.assertTrue(preview["eligible"])
        self.assertGreater(preview["bytes"], 3072)
        self.assertTrue((self.directory / "artifacts/steps/a.bin").exists())
        self.assertEqual(services.get_run(self.paths, self.run_id)["storage_cleanup"], [])
        result = services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertFalse(result["dry_run"])
        for name in ("artifacts", "checkpoints"):
            self.assertTrue((self.directory / name).is_dir())
            self.assertEqual(list((self.directory / name).iterdir()), [])
        for relative in self.kept:
            self.assertEqual((self.directory / relative).read_bytes(), b"preserve")
        self.assertEqual(self.script.read_text(), "# keep script")
        run = services.get_run(self.paths, self.run_id)
        self.assertEqual((run["status"], run["progress"], run["description"]), ("FAILED", 3, "采集失败测试"))
        self.assertIsNone(run["checkpoint"]["latest"])
        self.assertFalse(run["checkpoint"]["can_resume"])
        self.assertEqual([r["state"] for r in run["storage_cleanup"]], ["started", "completed"])
        self.assertEqual(run["storage_cleanup"][-1]["cleared_directories"], ["checkpoints", "artifacts"])
        repeated = services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertEqual(repeated["bytes"], 0)

    def test_active_recoverable_and_queued_runs_cannot_be_cleaned(self):
        for status in ["RUNNING", "PAUSING", "PENDING", "WAITING_FOR_NODE", "WAITING_FOR_RESOURCE", "WAITING_FOR_SCHEDULE", "PAUSED", "RECOVERABLE"]:
            self.status(status)
            self.assertFalse(services.clean_run(self.paths, self.run_id)["eligible"])
            with self.subTest(status=status), self.assertRaises(ValueError):
                services.clean_run(self.paths, self.run_id, confirm=True)
        self.status("CANCELLED", os.getpid())
        with mock.patch("rexp.server.run_cleanup.is_process_group_alive", return_value=True), self.assertRaisesRegex(ValueError, "still alive"):
            services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertTrue((self.directory / "artifacts/steps/a.bin").exists())

    def test_completed_cancelled_missing_empty_and_unknown_runs(self):
        for status in ("COMPLETED", "CANCELLED"):
            self.status(status)
            self.assertTrue(services.clean_run(self.paths, self.run_id, confirm=True)["eligible"])
        (self.directory / "checkpoints").rmdir()
        result = services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertEqual(result["bytes"], 0)
        self.assertFalse(result["entries"][0]["exists"])
        with self.assertRaises(FileNotFoundError):
            services.clean_run(self.paths, "run_999", confirm=True)

    def test_linked_target_nested_links_and_mounts_never_delete_external_data(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (outside / "data.bin").write_bytes(b"important")
        try:
            (self.directory / "artifacts/link").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "linked"):
            services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertEqual((outside / "data.bin").read_bytes(), b"important")
        (self.directory / "artifacts/link").unlink()
        (self.directory / "checkpoints").rename(self.directory / "saved-checkpoints")
        (self.directory / "checkpoints").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "linked"):
            services.clean_run(self.paths, self.run_id, confirm=True)
        (self.directory / "checkpoints").unlink()
        (self.directory / "saved-checkpoints").rename(self.directory / "checkpoints")
        original = os.path.ismount
        with mock.patch("os.path.ismount", side_effect=lambda p: Path(p) == self.directory / "artifacts/steps" or original(p)), self.assertRaisesRegex(ValueError, "mounted"):
            services.clean_run(self.paths, self.run_id, confirm=True)
        self.assertTrue((self.directory / "checkpoints/manifest.jsonl").exists())

    def test_failed_deletion_is_audited_without_claiming_success(self):
        with mock.patch("rexp.server.run_cleanup.shutil.rmtree", side_effect=PermissionError("test denied")), self.assertRaises(PermissionError):
            services.clean_run(self.paths, self.run_id, confirm=True)
        history = services.get_run(self.paths, self.run_id)["storage_cleanup"]
        self.assertEqual(history[-1]["state"], "failed")
        self.assertEqual(history[-1]["cleared_directories"], ["checkpoints"])
        self.assertTrue((self.directory / "artifacts/steps/a.bin").exists())

    def test_same_run_cleanup_eval_and_analysis_cannot_overlap(self):
        from rexp.server.analysis import run_analysis
        from rexp.server.evaluation import run_evaluations
        with run_operation_lock(self.paths, self.run_id):
            for operation in [lambda: services.clean_run(self.paths, self.run_id, confirm=True),
                              lambda: run_analysis(self.paths, {"run_id": self.run_id}, []),
                              lambda: run_evaluations(self.paths, {"run_id": self.run_id}, [])]:
                with self.assertRaisesRegex(ValueError, "busy"):
                    operation()
        self.assertTrue(services.clean_run(self.paths, self.run_id)["dry_run"])

    def test_cli_and_native_mcp_preview_match_and_one_command_can_clean(self):
        env = {**os.environ, "PLATFORM_ROOT": str(self.paths.root), "REXP_HOME": str(Path(self.tmp.name) / "home")}
        base = [sys.executable, "-m", "rexp", "run", "clean", self.run_id]
        result = subprocess.run(base + ["--json"], cwd=REPO, env=env, text=True, capture_output=True, check=True)
        preview = json.loads(result.stdout)
        mcp = build_mcp(self.paths)
        native = asyncio.run(mcp._tool_manager.call_tool("clean_run", {"run_id": self.run_id}))
        self.assertEqual(native, preview)
        self.assertTrue((self.directory / "artifacts/steps/a.bin").exists())
        text = subprocess.run(base, cwd=REPO, env=env, text=True, capture_output=True, check=True)
        self.assertIn("nothing deleted", text.stdout)
        self.assertIn("checkpoints", text.stdout)
        self.assertIn("artifacts", text.stdout)
        deleted = subprocess.run(base + ["--yes", "--json"], cwd=REPO, env=env, text=True, capture_output=True, check=True)
        self.assertFalse(json.loads(deleted.stdout)["dry_run"])
        self.assertEqual(list((self.directory / "artifacts").iterdir()), [])

    def test_malformed_stored_paths_and_non_directory_targets_are_rejected(self):
        store = StateStore(self.paths)
        store.update_run(self.run_id, project="../escape")
        store.close()
        with self.assertRaises(ValueError):
            services.clean_run(self.paths, self.run_id, confirm=True)
        store = StateStore(self.paths)
        store.update_run(self.run_id, project="p")
        store.close()
        (self.directory / "artifacts").rename(self.directory / "saved-artifacts")
        self.put("artifacts", b"wrong layout")
        with self.assertRaisesRegex(ValueError, "Expected a directory"):
            services.clean_run(self.paths, self.run_id, confirm=True)
