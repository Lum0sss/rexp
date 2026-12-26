"""Unit tests for SingleGpuDrainGuard safety invariants."""
from __future__ import annotations

import unittest

from rexp.hub.plugins.schedulers.drain_guard import (
    SingleGpuDrainGuard,
    is_external_managed_reason,
    is_protected_reason,
)


class _RecordingScheduler:
    def __init__(self) -> None:
        self.drained: list[tuple[str, int, str]] = []
        self.resumed: list[tuple[str, int]] = []

    def is_available(self) -> bool:
        return True

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict:
        self.drained.append((node, gpu_index, reason))
        return {"ok": True}

    def resume_gpu(self, node: str, gpu_index: int) -> dict:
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


if __name__ == "__main__":
    unittest.main()
