"""Failed run -> retry creates a NEW run; old run preserved."""

from __future__ import annotations

from tests.helpers import PlatformTestCase


class TestRetry(PlatformTestCase):
    def test_retry_creates_new_run(self):
        self.create_project()
        cfg = self.write_config(
            "p1", "v1", "smoke",
            **{"experiment.generation.total_samples": 40,
               "experiment.generation.sleep_seconds": 0.01,
               "experiment.generation.fail_after": 5},
        )
        run_id = self.submit(config_path=cfg)
        self.start_scheduler()
        try:
            failed = self.wait_status(run_id, {"FAILED"})
            self.assertIn("intentional failure", failed["error_message"])
        finally:
            self.stop_scheduler()

        ok_cfg = self.write_config(
            "p1", "v1", "ok",
            **{"experiment.generation.total_samples": 40,
               "experiment.generation.sleep_seconds": 0.01},
        )
        self.run_cli("run", "retry", run_id, "--config", str(ok_cfg))
        store = self.store()
        runs = store.list_runs(project="p1", version="v1")
        store.close()
        self.assertEqual(len(runs), 2)
        new_id = [r["run_id"] for r in runs if r["run_id"] != run_id][0]
        self.assertEqual(new_id, "run_002")
        self.assertEqual([r for r in runs if r["run_id"] == new_id][0]["prev_run_id"], run_id)

        self.start_scheduler()
        try:
            done = self.wait_status(new_id, {"COMPLETED"})
            self.assertEqual(done["progress"], 40)
        finally:
            self.stop_scheduler()
        store = self.store()
        old = store.get_run(run_id)
        store.close()
        self.assertEqual(old["status"], "FAILED")

    def test_retry_replaces_environment_from_new_config(self):
        self.create_project()
        cfg = self.write_config("p1", "v1", "smoke", **{"experiment.environment": "some-env"})
        self.submit(config_path=cfg)
        ok_cfg = self.write_config("p1", "v1", "ok", **{
            "experiment.description": "使用新环境验证修复后的缓存休眠信号。",
            "experiment.total_samples": 72,
        })
        self.run_cli("run", "retry", "run_001", "--config", str(ok_cfg))
        store = self.store()
        new_run = store.get_run("run_002")
        store.close()
        self.assertIsNone(new_run["environment"])
        self.assertEqual(new_run["description"], "使用新环境验证修复后的缓存休眠信号。")
        self.assertEqual(new_run["total_samples"], 72)

