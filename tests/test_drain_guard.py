"""Unit tests for SingleGpuDrainGuard safety invariants."""
from __future__ import annotations

import time
import unittest

from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.schedulers.drain_guard import (
    SingleGpuDrainGuard,
    is_external_managed_reason,
    is_protected_reason,
)


class _RecordingScheduler:
    def __init__(self, *, nodes: list[dict] | None = None, jobs: list[dict] | None = None, fail_nodes: set[str] | None = None) -> None:
        self.drained: list[tuple[str, int, str]] = []
        self.resumed: list[tuple[str, int]] = []
        self._nodes = list(nodes or [])
        self._jobs = list(jobs or [])
        self._fail_nodes = set(fail_nodes or set())

    def is_available(self) -> bool:
        return True

    def list_nodes(self) -> list[dict]:
        return list(self._nodes)

    def list_jobs(self) -> list[dict]:
        return list(self._jobs)

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict:
        if node in self._fail_nodes:
            raise RuntimeError(f"boom on {node}")
        self.drained.append((node, gpu_index, reason))
        return {"ok": True}

    def resume_gpu(self, node: str, gpu_index: int) -> dict:
        if node in self._fail_nodes:
            raise RuntimeError(f"boom on {node}")
        self.resumed.append((node, gpu_index))
        return {"ok": True}


class TestDrainGuard(unittest.TestCase):
    def test_reason_prefix_classifiers(self):
        self.assertTrue(is_protected_reason("manual_exclude:admin_check"))
        self.assertTrue(is_protected_reason("hardware_fault:v100_damaged"))
        self.assertFalse(is_protected_reason("external_process:alice_pid123"))
        self.assertTrue(is_external_managed_reason("external_process:alice_pid123"))
        self.assertFalse(is_external_managed_reason("manual_exclude:alice"))

    def test_auto_drains_external_process_and_resumes_when_exited(self):
        sched = _RecordingScheduler()
        guard = SingleGpuDrainGuard(sched)

        slurm_nodes = [
            {
                "name": "node-main",
                "allocatedGpuIndices": [0],
                "drainedGpus": [],
            }
        ]
        slurm_jobs = [
            {
                "jobId": "101",
                "name": "train",
                "user": "bob",
                "state": "running",
                "nodes": "node-main",
                "allocatedGpuIndices": [0],
            }
        ]
        # GPU 0 owned by Slurm job 101; GPU 1 occupied by unmanaged external process; GPU 2 idle
        gpus = [
            {"index": 0, "util": 95, "memUsedMiB": 21000, "processes": [{"pid": 5001, "user": "bob", "name": "python3"}]},
            {"index": 1, "util": 88, "memUsedMiB": 19000, "processes": [{"pid": 9999, "user": "alice", "name": "python3"}]},
            {"index": 2, "util": 0, "memUsedMiB": 16, "processes": []},
        ]

        res = guard.reconcile_node("node-main", gpus=gpus, slurm_nodes=slurm_nodes, slurm_jobs=slurm_jobs)
        # GPU 0 NOT drained (Slurm owned); GPU 1 drained with external_process prefix
        self.assertEqual(sched.drained, [("node-main", 1, "external_process:alice_pid9999")])
        self.assertEqual(sched.resumed, [])
        self.assertEqual(res["gpuOwners"]["0"]["source"], "slurm")
        self.assertEqual(res["gpuOwners"]["1"]["source"], "external")

        # Next tick: external process exits while GPU 1 is drained as external_process:... -> auto Resume!
        slurm_nodes_after_drain = [
            {
                "name": "node-main",
                "allocatedGpuIndices": [0],
                "drainedGpus": [{"index": 1, "reason": "external_process:alice_pid9999"}],
            }
        ]
        gpus_exited = [
            gpus[0],
            {"index": 1, "util": 0, "memUsedMiB": 18, "processes": []},
            gpus[2],
        ]
        sched.drained.clear()
        res2 = guard.reconcile_node("node-main", gpus=gpus_exited, slurm_nodes=slurm_nodes_after_drain, slurm_jobs=slurm_jobs)
        self.assertEqual(sched.drained, [])
        self.assertEqual(sched.resumed, [("node-main", 1)])
        self.assertEqual(res2["actions"][0]["action"], "resume")

    def test_never_auto_resumes_manual_exclude_or_hardware_fault(self):
        sched = _RecordingScheduler()
        guard = SingleGpuDrainGuard(sched)

        slurm_nodes = [
            {
                "name": "node-main",
                "allocatedGpuIndices": [],
                "drainedGpus": [
                    {"index": 0, "reason": "manual_exclude:reserved_for_demo"},
                    {"index": 1, "reason": "hardware_fault:ecc_uncorrectable"},
                    {"index": 2, "reason": "external_process:carol_pid444"},
                ],
            }
        ]
        idle_gpus = [
            {"index": 0, "util": 0, "memUsedMiB": 10, "processes": []},
            {"index": 1, "util": 0, "memUsedMiB": 10, "processes": []},
            {"index": 2, "util": 0, "memUsedMiB": 10, "processes": []},
        ]

        res = guard.reconcile_node("node-main", gpus=idle_gpus, slurm_nodes=slurm_nodes, slurm_jobs=[])
        # ONLY index 2 (external_process:) may auto-resume; 0 and 1 MUST stay drained!
        self.assertEqual(sched.resumed, [("node-main", 2)])
        skipped_reasons = {s["gpuIndex"]: s["reason"] for s in res["skipped"]}
        self.assertIn("protected_drain:manual_exclude:reserved_for_demo", skipped_reasons[0])
        self.assertIn("protected_drain:hardware_fault:ecc_uncorrectable", skipped_reasons[1])

    def test_static_hardware_fault_exclusion_and_physical_to_slurm_index_mapping(self):
        """Mirrors kss: physical GPU 0 is broken V100 excluded; physical GPU 1 (4080S) maps to Slurm IDX 0."""
        sched = _RecordingScheduler()
        guard = SingleGpuDrainGuard(
            sched,
            hardware_fault_gpus={"node-kss": [0]},
            physical_to_slurm_index={"node-kss": {1: 0}},
        )
        slurm_nodes = [
            {
                "name": "node-kss",
                "allocatedGpuIndices": [],
                "drainedGpus": [],
            }
        ]
        gpus = [
            {"index": 0, "util": 0, "memUsedMiB": 0, "processes": [], "excluded": True},
            {"index": 1, "util": 85, "memUsedMiB": 24000, "processes": [{"pid": 13138, "user": "researcher", "name": "python"}]},
        ]
        res = guard.reconcile_node("node-kss", gpus=gpus, slurm_nodes=slurm_nodes, slurm_jobs=[])
        self.assertEqual(sched.drained, [("node-kss", 0, "external_process:researcher_pid13138")])
        self.assertEqual(res["skipped"][0]["gpuIndex"], 0)
        self.assertEqual(res["skipped"][0]["reason"], "hardware_fault_static_exclusion")

    def test_auto_compressed_mapping_and_multinode_job_per_node_gpu_isolation(self):
        """Auto-compression works without explicit map, and multi-node jobs never leak GPU indices across nodes."""
        sched = _RecordingScheduler()
        guard = SingleGpuDrainGuard(sched, hardware_fault_gpus={"node-02": [0]})
        slurm_nodes = [
            {"name": "node-01", "allocatedGpuIndices": [], "drainedGpus": []},
            {"name": "node-02", "allocatedGpuIndices": [], "drainedGpus": []},
        ]
        # Multi-node job uses GPU [0] on node-01 and GPU [2] on node-02 (compressed hostlist!)
        slurm_jobs = [
            {
                "jobId": "501",
                "name": "ddp-multi",
                "user": "bob",
                "state": "running",
                "nodes": "node-[01-02]",
                "allocatedGpuIndices": [0, 2],
                "allocatedGpuIndicesByNode": {"node-01": [0], "node-02": [2]},
            }
        ]
        # On node-01: GPU 0 is Slurm-owned; GPU 2 has an EXTERNAL process (must be drained, NOT misattributed to job 501!)
        gpus_n1 = [
            {"index": 0, "util": 90, "memUsedMiB": 20000, "processes": [{"pid": 100, "user": "bob", "name": "python"}]},
            {"index": 2, "util": 85, "memUsedMiB": 18000, "processes": [{"pid": 200, "user": "carol", "name": "python"}]},
        ]
        res1 = guard.reconcile_node("node-01", gpus=gpus_n1, slurm_nodes=slurm_nodes, slurm_jobs=slurm_jobs)
        self.assertEqual(res1["gpuOwners"]["0"]["source"], "slurm")
        self.assertEqual(sched.drained, [("node-01", 2, "external_process:carol_pid200")])

        # On node-02: physical GPU 0 is hardware_fault -> auto-compressed physical GPU 1 maps to Slurm IDX 0!
        gpus_n2 = [
            {"index": 0, "util": 0, "memUsedMiB": 0, "processes": [], "excluded": True},
            {"index": 1, "util": 80, "memUsedMiB": 15000, "processes": [{"pid": 300, "user": "dave", "name": "python"}]},
        ]
        sched.drained.clear()
        guard.reconcile_node("node-02", gpus=gpus_n2, slurm_nodes=slurm_nodes, slurm_jobs=slurm_jobs)
        self.assertEqual(sched.drained, [("node-02", 0, "external_process:dave_pid300")])

    def test_reconcile_all_skips_standby_and_stale_nodes_and_isolates_node_errors(self):
        """Fresh connected nodes reconcile; idle/disconnected/stale nodes NEVER falsely auto-resume."""
        now_ms = 1_700_000_100_000
        slurm_nodes = [
            {
                "name": "node-fresh",
                "state": ["IDLE", "DEGRADED"],
                "features": ["bf16"],
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "reason": "external_process:alice_pid10"}],
            },
            {
                "name": "node-standby",
                "state": ["IDLE", "DEGRADED"],
                "features": ["bf16"],
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "reason": "external_process:bob_pid20"}],
            },
            {
                "name": "node-stale",
                "state": ["IDLE", "DEGRADED"],
                "features": ["bf16"],
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "reason": "external_process:carol_pid30"}],
            },
            {
                "name": "node-boom",
                "state": ["IDLE", "DEGRADED"],
                "features": ["bf16"],
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "reason": "external_process:dave_pid40"}],
            },
            {
                "name": "node-after-boom",
                "state": ["IDLE", "DEGRADED"],
                "features": ["bf16"],
                "allocatedGpuIndices": [],
                "drainedGpus": [{"index": 0, "reason": "external_process:erin_pid50"}],
            },
        ]
        sched = _RecordingScheduler(nodes=slurm_nodes, fail_nodes={"node-boom"})
        store = TelemetryStore(sqlite_path=":memory:")
        self.addCleanup(store.close)

        idle_gpu = [{"index": 0, "uuid": "G0", "name": "RTX 4090", "util": 0, "memUsedMiB": 10, "memTotalMiB": 24576, "processes": []}]
        for nid in ("node-fresh", "node-standby", "node-stale", "node-boom", "node-after-boom"):
            store.upsert_node({"id": nid, "provider": "static-ssh", "slurmNode": nid})

        # 1. Fresh connected node (5s old) -> MUST reconcile and resume GPU 0
        store.set_channel_status("node-fresh", "gpu", {"state": "connected", "error": "", "at": now_ms - 5_000})
        store.update_gpus("node-fresh", idle_gpu, now_ms=now_ms - 5_000)

        # 2. Standby node (gpu channel = idle, even with recent timestamp) -> MUST be skipped
        store.set_channel_status("node-standby", "gpu", {"state": "idle", "error": "", "at": now_ms - 1_000})
        store.update_gpus("node-standby", idle_gpu, now_ms=now_ms - 1_000)

        # 3. Stale connected node (45s old > 30s limit) -> MUST be skipped
        store.set_channel_status("node-stale", "gpu", {"state": "connected", "error": "", "at": now_ms - 45_000})
        store.update_gpus("node-stale", idle_gpu, now_ms=now_ms - 45_000)

        # 4. Failing node + subsequent healthy fresh node -> error isolated!
        store.set_channel_status("node-boom", "gpu", {"state": "connected", "error": "", "at": now_ms - 2_000})
        store.update_gpus("node-boom", idle_gpu, now_ms=now_ms - 2_000)
        store.set_channel_status("node-after-boom", "gpu", {"state": "connected", "error": "", "at": now_ms - 2_000})
        store.update_gpus("node-after-boom", idle_gpu, now_ms=now_ms - 2_000)

        guard = SingleGpuDrainGuard(sched)
        out = guard.reconcile_all(store, require_fresh=True, max_stale_ms=30_000, now_ms=now_ms)
        self.assertTrue(out["ok"])
        # ONLY node-fresh and node-after-boom resumed; standby and stale were NEVER touched!
        self.assertEqual(sched.resumed, [("node-fresh", 0), ("node-after-boom", 0)])
        by_node = {r["node"]: r for r in out["results"]}
        self.assertIn("channel_not_connected:idle", by_node["node-standby"]["skipped"][0]["reason"])
        self.assertIn("stale_telemetry:", by_node["node-stale"]["skipped"][0]["reason"])
        self.assertIn("boom on node-boom", by_node["node-boom"]["error"])

    def test_periodic_drain_guard_thread_and_slurm_overlay_refresh(self):
        """HubKernel periodic thread refreshes Slurm overlay & reconciles fresh nodes, stopping cleanly."""
        kernel = create_hub_kernel(
            mock_mode=True,
            sqlite_path=":memory:",
            drain_guard_interval_s=0.05,
            discover_entry_points=False,
        )
        try:
            self.assertIsNotNone(kernel._bg_thread)
            self.assertTrue(kernel._bg_thread.is_alive())
            # Simulate direct host-side `scontrol` single-GPU drain on node-win-b (bypasses HTTP API!)
            sched = kernel.plugin_host.get_active_scheduler()
            sched.drain_gpu("node-win-b", 0, "manual_exclude:direct_scontrol")

            # Wait for periodic loop to refresh SlurmNodesProvider overlay & reconcile fresh node-flagship GPU 1
            deadline = time.monotonic() + 3.0
            win_drained = False
            flagship_rogue_drained = False
            while time.monotonic() < deadline:
                snap = kernel.store.build_snapshot()
                win = next(n for n in snap["nodes"] if n["id"] == "node-win-b")
                fl = next(n for n in snap["nodes"] if n["id"] == "node-flagship")
                win_drained = bool(win["gpus"] and win["gpus"][0].get("drained"))
                fl_g1 = next((g for g in fl["gpus"] if g["index"] == 1), {})
                flagship_rogue_drained = bool(fl_g1.get("drained"))
                if win_drained and flagship_rogue_drained:
                    break
                time.sleep(0.03)

            self.assertTrue(win_drained, "Direct scontrol drain must appear in store via periodic overlay refresh")
            self.assertTrue(flagship_rogue_drained, "Fresh connected node rogue GPU must be auto-drained")
        finally:
            kernel.stop()
            if kernel._bg_thread is not None:
                self.assertFalse(kernel._bg_thread.is_alive())


if __name__ == "__main__":
    unittest.main()
