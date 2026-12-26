"""Mock fleet stays coherent with the mock Slurm scheduler across single-GPU Drain / Resume.

The unified web UI (`web/src/plugins/monitor/NodeDrawer.tsx`) offers in-place "手动排除 / 恢复调度"
buttons. In `rexp hub serve --mock` (CI screenshots, offline UI work) the mock telemetry tick must
read the drained state back from the scheduler instead of re-seeding static lists every tick.
"""
from __future__ import annotations

import unittest

from rexp.hub.kernel.app import create_hub_kernel


def _gpu(snapshot: dict, node_id: str, index: int) -> dict:
    node = next(n for n in snapshot["nodes"] if n["id"] == node_id)
    return next(g for g in node["gpus"] if g["index"] == index)


class TestMockFleetDrainSync(unittest.TestCase):
    def setUp(self) -> None:
        self.kernel = create_hub_kernel(mock_mode=True, sqlite_path=":memory:", discover_entry_points=False)
        self.user = self.kernel.plugin_host.authenticate({})
        self.assertIsNotNone(self.user)
        entry = self.kernel.plugin_host.providers["mock"]
        self.mock = entry["plugin"]

    def tearDown(self) -> None:
        self.kernel.stop()

    def _post(self, path: str, body: dict) -> dict:
        handled, payload = self.kernel.router.dispatch("POST", path, body=body, user=self.user)
        self.assertTrue(handled, path)
        return payload

    def _tick_snapshot(self) -> dict:
        self.mock._emit_tick(self.mock._ctx)
        return self.kernel.store.build_snapshot()

    def test_seed_state_matches_static_fixture(self):
        snap = self._tick_snapshot()
        rogue = _gpu(snap, "node-main", 5)
        self.assertTrue(rogue["drained"])
        self.assertTrue(str(rogue["drainReason"]).startswith("external_process:"))
        self.assertEqual(rogue["owner"]["source"], "external")
        fault = _gpu(snap, "node-kss", 0)
        self.assertTrue(fault["excluded"])
        self.assertIsNone(fault["slurmIndex"])
        self.assertFalse(fault["drained"])
        self.assertIsNone(fault["idleSince"], "a fault-masked GPU must never be reported idle")
        # node-flagship: GPU 0 (4090) -> job 104, GPU 2 (5090) -> job 102 (matches MockSlurmSchedulerPlugin)
        self.assertEqual(_gpu(snap, "node-flagship", 0)["owner"]["jobId"], "104")
        self.assertEqual(_gpu(snap, "node-flagship", 2)["owner"]["jobId"], "102")

    def test_manual_drain_survives_mock_ticks_and_resume_clears_it(self):
        res = self._post(
            "/api/plugins/jobs/nodes/node-main/gpus/4/drain",
            {"reason": "web_ui", "kind": "manual", "indexSpace": "physical"},
        )
        self.assertTrue(res["ok"])
        for _ in range(3):
            snap = self._tick_snapshot()
        gpu4 = _gpu(snap, "node-main", 4)
        self.assertTrue(gpu4["drained"])
        self.assertEqual(gpu4["drainReason"], "manual_exclude:web_ui")
        node = next(n for n in snap["nodes"] if n["id"] == "node-main")
        self.assertIn("DEGRADED", node["slurmState"])
        self.assertTrue(_gpu(snap, "node-main", 5)["drained"], "unrelated drain must be preserved")

        res = self._post("/api/plugins/jobs/nodes/node-main/gpus/4/resume", {"indexSpace": "physical"})
        self.assertTrue(res["ok"])
        snap = self._tick_snapshot()
        self.assertFalse(_gpu(snap, "node-main", 4)["drained"])
        self.assertTrue(_gpu(snap, "node-main", 5)["drained"])

    def test_physical_index_maps_past_fault_masked_gpu(self):
        # node-kss: physical 0 is the masked V100, physical 1 (4080S) is Slurm index 0.
        res = self._post(
            "/api/plugins/jobs/nodes/node-kss/gpus/1/resume",
            {"indexSpace": "physical"},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["details"]["slurmIndex"], 0)
        snap = self._tick_snapshot()
        self.assertFalse(_gpu(snap, "node-kss", 1)["drained"])
        self.assertTrue(_gpu(snap, "node-kss", 0)["excluded"])

    def test_running_mock_jobs_carry_seeded_progress_reports(self):
        handled, res = self.kernel.router.dispatch("GET", "/api/plugins/jobs/list", user=self.user)
        self.assertTrue(handled)
        jobs = {j["jobId"]: j for j in res["jobs"]}
        self.assertEqual(jobs["101"]["report"]["progress"], 62.5)
        self.assertEqual(jobs["101"]["report"]["stage"], "epoch 3/5")
        self.assertIn("acc", jobs["102"]["report"]["metrics"])
        self.assertNotIn("report", jobs["103"], "queued job without a self-report stays bare")


if __name__ == "__main__":
    unittest.main()
