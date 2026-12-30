"""Tests for external-process free-VRAM availability threshold and real-time free-VRAM filtering.

Covers:
1. Policy evaluation math (12G/16G/24G/32G, util > 5%, memTotalMiB=0 fail-safe, strict mode, per-node overrides).
2. SingleGpuDrainGuard light-occupied non-drain, auto-resume of external_process drains, and protection of manual_exclude/hardware_fault.
3. TelemetryStore memFreeMiB, lightOccupied, stalled suppression, externalThreshold, and summary metrics.
4. rexp-preemptd invariant: light-occupied external GPU processes remain DISABLED and are never borrowed.
5. Real HTTP server & HubClient & Streamable HTTP MCP endpoints with min_free_vram_gb filtering and conservative standby exclusion.
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any
import unittest
from urllib.parse import urlencode

from rexp.hub.client import HubClient
from rexp.hub.http_api import make_hub_server
from rexp.hub.kernel.app import create_hub_kernel
from rexp.hub.kernel.contracts import (
    DEFAULT_EXTERNAL_FREE_MEM_MIB,
    DEFAULT_EXTERNAL_FREE_MEM_PCT,
    DEFAULT_EXTERNAL_MAX_MEM_PCT,
    DEFAULT_EXTERNAL_MAX_SM_PCT,
    DEFAULT_EXTERNAL_MAX_UTIL,
    ExternalThresholdPolicy,
    aggregate_process_compute_activity,
    evaluate_external_gpu_threshold,
    evaluate_node_free_vram,
    extract_external_threshold_overrides,
    parse_external_threshold_policy,
)
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST, PluginRegistry
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.collectors.nvidia_smi import (
    NvidiaSmiCollector,
    _PMON_MARKER,
    _PS_MARKER,
    parse_nvidia_smi_line,
)
from rexp.hub.plugins.modules.jobs import (
    GPU_TYPE_FEATURES,
    get_or_create_drain_guard,
    run_drain_guard_reconcile,
)
from rexp.hub.plugins.schedulers.drain_guard import SingleGpuDrainGuard, _is_windows_wddm_gui_proc
from rexp.hub.plugins.schedulers.preemption import MockPreemptionPlugin
from rexp.preempt.daemon import PreemptDaemon
from rexp.preempt.models import GpuPreemptState, PreemptConfig


class _InMemoryScheduler:
    """Plain in-memory scheduler double."""

    def __init__(self, nodes: list[dict[str, Any]] | None = None, jobs: list[dict[str, Any]] | None = None) -> None:
        self._nodes = [dict(n) for n in (nodes or [])]
        self._jobs = [dict(j) for j in (jobs or [])]
        self.drained_calls: list[tuple[str, int, str]] = []
        self.resumed_calls: list[tuple[str, int]] = []

    def is_available(self) -> bool:
        return True

    def list_nodes(self) -> list[dict[str, Any]]:
        return [dict(n) for n in self._nodes]

    def list_jobs(self) -> list[dict[str, Any]]:
        return [dict(j) for j in self._jobs]

    def drain_gpu(self, node: str, idx: int, reason: str) -> dict[str, Any]:
        self.drained_calls.append((node, idx, reason))
        for n in self._nodes:
            if n.get("name") == node:
                drained = list(n.get("drainedGpus") or [])
                drained.append({"index": idx, "reason": reason, "uuid": ""})
                n["drainedGpus"] = drained
        return {"ok": True}

    def resume_gpu(self, node: str, idx: int) -> dict[str, Any]:
        self.resumed_calls.append((node, idx))
        for n in self._nodes:
            if n.get("name") == node:
                n["drainedGpus"] = [
                    d for d in (n.get("drainedGpus") or []) if int(d.get("index", -1)) != idx
                ]
        return {"ok": True}


class TestExternalThresholdPolicyMath(unittest.TestCase):
    def test_defaults_and_manifest(self) -> None:
        self.assertEqual(DEFAULT_EXTERNAL_FREE_MEM_MIB, 16384.0)
        self.assertEqual(DEFAULT_EXTERNAL_FREE_MEM_PCT, 75.0)
        self.assertEqual(DEFAULT_EXTERNAL_MAX_SM_PCT, 5.0)
        self.assertEqual(DEFAULT_EXTERNAL_MAX_MEM_PCT, 5.0)
        self.assertEqual(DEFAULT_EXTERNAL_MAX_UTIL, 5.0)

        jobs_manifest = DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["jobs"]
        self.assertEqual(jobs_manifest["externalFreeMemMiB"], 16384)
        self.assertEqual(jobs_manifest["externalFreeMemPct"], 75)
        self.assertEqual(jobs_manifest["externalMaxSmPct"], 5)
        self.assertEqual(jobs_manifest["externalMaxMemPct"], 5)
        self.assertEqual(jobs_manifest["externalMaxUtil"], 5)
        self.assertEqual(jobs_manifest["externalThresholdOverrides"], {})
        self.assertEqual(
            DEFAULT_PLUGIN_MANIFEST["plugins"]["modules"]["cloud"]["slurmCloud"]["clusterName"],
            "rexp",
        )

        parsed = parse_external_threshold_policy(jobs_manifest)
        self.assertEqual(parsed, ExternalThresholdPolicy(16384.0, 75.0, 5.0, 5.0))
        self.assertEqual(
            parsed.to_dict(),
            {
                "freeMemMiB": 16384.0,
                "freeMemPct": 75.0,
                "maxSmPct": 5.0,
                "maxMemPct": 5.0,
                "maxUtil": 5.0,
            },
        )

    def test_24g_and_32g_absolute_threshold_boundaries(self) -> None:
        policy = ExternalThresholdPolicy()

        # 24 GiB card with healthy pmon (sm=0/mem=0 or `-`): 2048 MiB used => 22528 MiB free >= 16384 MiB -> light_occupied
        r_light = evaluate_external_gpu_threshold(2048, 24576, 0, True, policy, pmon_available=True)
        self.assertEqual(r_light["status"], "light_occupied")
        self.assertEqual(r_light["freeMiB"], 22528.0)
        self.assertEqual(r_light["smActive"], 0.0)
        self.assertEqual(r_light["dramActive"], 0.0)

        # Fail-closed P0: occupied GPU with pmon_available=False and no explicit sm/dram MUST return external!
        r_no_pmon = evaluate_external_gpu_threshold(2048, 24576, 0, True, policy, pmon_available=False)
        self.assertEqual(r_no_pmon["status"], "external")

        # 24 GiB exact boundary: 8192 used => 16384 free -> light_occupied
        r_exact = evaluate_external_gpu_threshold(8192, 24576, 5, True, policy, pmon_available=True)
        self.assertEqual(r_exact["status"], "light_occupied")
        self.assertEqual(r_exact["freeMiB"], 16384.0)

        # 24 GiB 1 MiB below threshold: 8193 used => 16383 free -> external
        r_below = evaluate_external_gpu_threshold(8193, 24576, 0, True, policy, pmon_available=True)
        self.assertEqual(r_below["status"], "external")

        # 32 GiB exact boundary: 16384 used => 16384 free -> light_occupied; 16385 -> external
        self.assertEqual(
            evaluate_external_gpu_threshold(16384, 32768, 0, True, policy, pmon_available=True)["status"],
            "light_occupied",
        )
        self.assertEqual(
            evaluate_external_gpu_threshold(16385, 32768, 0, True, policy, pmon_available=True)["status"],
            "external",
        )

    def test_12g_and_16g_percentage_degradation(self) -> None:
        policy = ExternalThresholdPolicy()

        # 16 GiB card (total == 16384 <= 16384): degrades to >= 75% free (>= 12288 MiB)
        r_16_ok = evaluate_external_gpu_threshold(4096, 16384, 0, True, policy, pmon_available=True)
        self.assertEqual(r_16_ok["status"], "light_occupied")
        self.assertEqual(r_16_ok["freePct"], 75.0)

        # 1 MiB past 75% boundary must NOT round up to pass
        r_16_fail = evaluate_external_gpu_threshold(4097, 16384, 0, True, policy, pmon_available=True)
        self.assertEqual(r_16_fail["status"], "external")

        # 12 GiB card (total == 12288 <= 16384): degrades to >= 75% free (>= 9216 MiB)
        r_12_ok = evaluate_external_gpu_threshold(3072, 12288, 2, True, policy, pmon_available=True)
        self.assertEqual(r_12_ok["status"], "light_occupied")
        self.assertEqual(r_12_ok["freePct"], 75.0)

        r_12_fail = evaluate_external_gpu_threshold(3073, 12288, 0, True, policy, pmon_available=True)
        self.assertEqual(r_12_fail["status"], "external")

    def test_util_cap_fail_safe_and_modes(self) -> None:
        policy = ExternalThresholdPolicy()

        # PRO 6000 Blackwell R595 idle scenario: device-level util=100 MUST NEVER cause external/drain
        # when has_procs=False, memUsedMiB=0, sm_active=0, dram_active=0!
        r_pro6000_idle = evaluate_external_gpu_threshold(
            0,
            97887,
            100.0,
            False,
            policy,
            sm_active=0.0,
            dram_active=0.0,
            pmon_available=True,
        )
        self.assertEqual(r_pro6000_idle["status"], "idle")
        self.assertEqual(r_pro6000_idle["freeMiB"], 97887.0)
        self.assertEqual(r_pro6000_idle["smActive"], 0.0)
        self.assertEqual(r_pro6000_idle["dramActive"], 0.0)

        # Light-occupied process with spurious device-level util=100 but pmon sm=0, mem=0 -> light_occupied!
        r_light_spurious_util = evaluate_external_gpu_threshold(
            2048,
            32768,
            100.0,
            True,
            policy,
            sm_active=0.0,
            dram_active=0.0,
            pmon_available=True,
        )
        self.assertEqual(r_light_spurious_util["status"], "light_occupied")
        self.assertEqual(r_light_spurious_util["freeMiB"], 30720.0)

        # High process-level pmon SM or DRAM activity ALWAYS counts as external regardless of abundant free VRAM
        r_active_sm = evaluate_external_gpu_threshold(
            1024,
            97887,
            0,
            True,
            policy,
            sm_active=85.0,
            dram_active=67.0,
            pmon_available=True,
        )
        self.assertEqual(r_active_sm["status"], "external")
        self.assertEqual(r_active_sm["smActive"], 85.0)
        self.assertEqual(r_active_sm["dramActive"], 67.0)

        self.assertEqual(
            evaluate_external_gpu_threshold(1024, 24576, 0, True, policy, sm_active=5.1, dram_active=0.0)["status"],
            "external",
        )
        self.assertEqual(
            evaluate_external_gpu_threshold(1024, 24576, 0, True, policy, sm_active=0.0, dram_active=5.1)["status"],
            "external",
        )
        self.assertEqual(
            evaluate_external_gpu_threshold(1024, 24576, 100.0, True, policy, sm_active=5.0, dram_active=5.0)["status"],
            "light_occupied",
        )

        # Unknown / zero / negative / NaN total VRAM MUST fail-safe to external
        for bad_total in (0, -100, None, float("nan")):
            res = evaluate_external_gpu_threshold(200, bad_total, 0, True, policy, sm_active=0.0, dram_active=0.0)
            self.assertEqual(res["status"], "external", f"bad total={bad_total!r} must fail-safe")
            self.assertIsNone(res["freeMiB"])

        # Idle card with no processes and low VRAM -> idle
        r_idle = evaluate_external_gpu_threshold(18, 24576, 0, False, policy, sm_active=0.0, dram_active=0.0)
        self.assertEqual(r_idle["status"], "idle")

        # Strict mode (both disabled) -> always external when occupied
        strict = ExternalThresholdPolicy(free_mem_mib=0, free_mem_pct=0, max_sm_pct=5.0, max_mem_pct=5.0)
        self.assertEqual(
            evaluate_external_gpu_threshold(1024, 24576, 0, True, strict, sm_active=0.0, dram_active=0.0)["status"],
            "external",
        )

        # Percentage-only policy & MiB-only policy
        pct_only = ExternalThresholdPolicy(free_mem_mib=None, free_mem_pct=80.0, max_sm_pct=5.0)
        self.assertEqual(
            evaluate_external_gpu_threshold(4000, 24576, 0, True, pct_only, sm_active=0.0, dram_active=0.0)["status"],
            "light_occupied",
        )
        self.assertEqual(
            evaluate_external_gpu_threshold(6000, 24576, 0, True, pct_only, sm_active=0.0, dram_active=0.0)["status"],
            "external",
        )

        mib_only = ExternalThresholdPolicy(free_mem_mib=16384.0, free_mem_pct=None, max_sm_pct=5.0)
        # 16 GiB card cannot satisfy 16384 MiB free when 1024 MiB is used and pct fallback is disabled
        self.assertEqual(
            evaluate_external_gpu_threshold(1024, 16384, 0, True, mib_only, sm_active=0.0, dram_active=0.0)["status"],
            "external",
        )

        # aggregate_process_compute_activity edge cases
        self.assertEqual(aggregate_process_compute_activity([]), (0.0, 0.0))
        self.assertEqual(aggregate_process_compute_activity([{"pid": 1}]), (None, None))
        self.assertEqual(
            aggregate_process_compute_activity([
                {"pid": 1, "smPct": 2.0, "memPct": None},
                {"pid": 2, "smPct": 85.0, "memPct": 67.0},
            ]),
            (85.0, 67.0),
        )

    def test_per_node_override_parsing(self) -> None:
        cfg = {
            "externalFreeMemMiB": 16384,
            "externalFreeMemPct": 75,
            "externalMaxUtil": 5,
            "externalThresholdOverrides": {
                "node-strict": {"freeMemMiB": 0, "freeMemPct": 0},
                "node-flex": {"externalFreeMemMiB": 8192, "externalMaxUtil": 10},
            },
        }
        self.assertEqual(
            parse_external_threshold_policy(cfg, "node-strict"),
            ExternalThresholdPolicy(0.0, 0.0, 5.0),
        )
        self.assertEqual(
            parse_external_threshold_policy(cfg, "node-flex"),
            ExternalThresholdPolicy(8192.0, 75.0, 10.0),
        )
        self.assertEqual(
            parse_external_threshold_policy(cfg, "node-default"),
            ExternalThresholdPolicy(16384.0, 75.0, 5.0),
        )

    def test_fail_closed_malformed_telemetry_overrides_and_unmapped_slurm_index(self) -> None:
        policy = ExternalThresholdPolicy()

        # Missing/bool/non-finite memUsedMiB or malformed pmon SM/DRAM MUST fail-closed to external
        r_none_used = evaluate_external_gpu_threshold(None, 24576, 0, True, policy)
        self.assertEqual(r_none_used["status"], "external")
        self.assertIsNone(r_none_used["freeMiB"])
        self.assertIsNone(r_none_used["freePct"])

        r_none_used_idle = evaluate_external_gpu_threshold(None, 24576, 0, False, policy)
        self.assertEqual(r_none_used_idle["status"], "external")

        for bad_compute in (False, True, float("nan"), float("inf"), "bad"):
            r_sm = evaluate_external_gpu_threshold(2048, 24576, 0, True, policy, sm_active=bad_compute)
            self.assertEqual(r_sm["status"], "external", f"bad sm_active={bad_compute!r} must fail-closed")
            r_dram = evaluate_external_gpu_threshold(2048, 24576, 0, True, policy, dram_active=bad_compute)
            self.assertEqual(r_dram["status"], "external", f"bad dram_active={bad_compute!r} must fail-closed")

        for bad_used in (False, True, float("nan"), float("inf"), "N/A"):
            r_m = evaluate_external_gpu_threshold(bad_used, 24576, 0, False, policy)
            self.assertEqual(r_m["status"], "external", f"bad memUsedMiB={bad_used!r} must fail-closed")
            self.assertIsNone(r_m["freeMiB"])

        # Malformed explicit config / per-node override keys MUST fail-closed to 0.0 (never loosen to defaults)
        bad_cfg = {
            "externalFreeMemMiB": True,
            "externalFreeMemPct": "not-a-number",
            "externalMaxUtil": float("nan"),
        }
        self.assertEqual(
            parse_external_threshold_policy(bad_cfg),
            ExternalThresholdPolicy(0.0, 0.0, 0.0),
        )
        snake_cfg = {
            "externalFreeMemMiB": 16384,
            "externalFreeMemPct": 75,
            "externalMaxUtil": 5,
            "external_threshold_overrides": {
                "node-bad": {"freeMemMiB": False, "freeMemPct": float("inf"), "maxUtil": "oops"},
                "node-custom": {"free_mem_mib": 8192},
            },
        }
        self.assertEqual(
            parse_external_threshold_policy(snake_cfg, "node-bad"),
            ExternalThresholdPolicy(0.0, 0.0, 0.0),
        )
        self.assertEqual(
            parse_external_threshold_policy(snake_cfg, "node-custom"),
            ExternalThresholdPolicy(8192.0, 75.0, 5.0),
        )
        self.assertIn("node-custom", extract_external_threshold_overrides(snake_cfg))

        # evaluate_node_free_vram: slurmIndex=None with exclude_slurm_allocated=True MUST skip GPU
        # instead of falling back to physical index; malformed VRAM values MUST NOT raise.
        node_doc = {
            "status": "running",
            "noGpu": False,
            "channels": {"gpu": {"state": "connected"}},
            "gpus": [
                {"index": 0, "slurmIndex": None, "memTotalMiB": 24576, "memUsedMiB": 100, "memFreeMiB": 24476},
                {"index": 1, "slurmIndex": 0, "memTotalMiB": "N/A", "memUsedMiB": float("nan"), "memFreeMiB": True},
                {"index": 2, "slurmIndex": 1, "memTotalMiB": 24576, "memUsedMiB": 2048, "memFreeMiB": 22528},
            ],
        }
        ev_jobs = evaluate_node_free_vram(
            node_doc,
            min_free_mib=16384.0,
            exclude_slurm_allocated=True,
            allocated_slurm_indices=set(),
        )
        self.assertTrue(ev_jobs["telemetryAvailable"])
        self.assertEqual(ev_jobs["usableGpus"], 1)
        self.assertEqual(ev_jobs["matchingGpus"], 1)
        self.assertEqual(ev_jobs["maxFreeVramMiB"], 22528)


class TestDrainGuardAndStoreThreshold(unittest.TestCase):
    def test_drain_guard_light_occupied_non_drain_and_safe_auto_resume(self) -> None:
        sched = _InMemoryScheduler(
            nodes=[{"name": "gpu-node", "gpusTotal": 5, "drainedGpus": [], "allocatedGpuIndices": []}]
        )
        guard = SingleGpuDrainGuard(sched)

        light_gpu = {
            "index": 0,
            "uuid": "GPU-0",
            "util": 0,
            "memUsedMiB": 2048,
            "memTotalMiB": 24576,
            "processes": [{"pid": 18299, "user": "carol", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0}],
        }
        heavy_gpu = {
            "index": 1,
            "uuid": "GPU-1",
            "util": 0,
            "memUsedMiB": 12000,
            "memTotalMiB": 24576,
            "processes": [{"pid": 18204, "user": "alice", "name": "python3", "usedMiB": 12000, "smPct": 0.0, "memPct": 0.0}],
        }
        active_pmon_gpu = {
            "index": 2,
            "uuid": "GPU-2",
            "util": 0,
            "memUsedMiB": 1024,
            "memTotalMiB": 24576,
            "processes": [{"pid": 19001, "user": "bob", "name": "python3", "usedMiB": 1024, "smPct": 85.0, "memPct": 67.0}],
        }
        # PRO 6000 Blackwell R595 idle card: spurious device-level util=100, 0 MiB VRAM, 0 procs -> MUST stay idle!
        pro6000_idle_gpu = {
            "index": 3,
            "uuid": "GPU-3",
            "util": 100,
            "memUsedMiB": 0,
            "memTotalMiB": 97887,
            "pmonAvailable": True,
            "pmonSmPct": 0.0,
            "pmonMemPct": 0.0,
            "processes": [],
        }
        # Light-occupied card with spurious device-level util=100 but pmon sm=0, mem=0 -> external_light, NOT drained!
        light_spurious_util_gpu = {
            "index": 4,
            "uuid": "GPU-4",
            "util": 100,
            "memUsedMiB": 2048,
            "memTotalMiB": 32768,
            "pmonAvailable": True,
            "pmonSmPct": 0.0,
            "pmonMemPct": 0.0,
            "processes": [{"pid": 19999, "user": "dave", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0}],
        }

        res = guard.reconcile_node(
            "gpu-node",
            gpus=[light_gpu, heavy_gpu, active_pmon_gpu, pro6000_idle_gpu, light_spurious_util_gpu],
            slurm_nodes=sched.list_nodes(),
            slurm_jobs=[],
        )
        # GPU 0, 3, 4 are NOT drained; GPU 1 (heavy VRAM) and GPU 2 (active pmon SM/MEM) ARE drained
        self.assertEqual([c[1] for c in sched.drained_calls], [1, 2])
        self.assertEqual(res["gpuOwners"]["0"]["source"], "external_light")
        self.assertEqual(res["gpuOwners"]["0"]["user"], "carol")
        self.assertEqual(res["gpuOwners"]["0"]["pids"], [18299])
        self.assertEqual(res["gpuOwners"]["0"]["processName"], "jupyter")
        self.assertEqual(res["gpuOwners"]["0"]["memUsedMiB"], 2048)
        self.assertEqual(res["gpuOwners"]["0"]["memFreeMiB"], 22528)
        self.assertEqual(res["gpuOwners"]["1"]["source"], "external")
        self.assertEqual(res["gpuOwners"]["2"]["source"], "external")
        self.assertNotIn("3", res["gpuOwners"])
        self.assertEqual(res["gpuOwners"]["4"]["source"], "external_light")

        # When GPU 1 drops to light occupancy (free VRAM >= 16 GiB, pmon sm/mem <= 5%), external_process: drain auto-resumes!
        gpu1_now_light = {
            "index": 1,
            "uuid": "GPU-1",
            "util": 100,
            "memUsedMiB": 2048,
            "memTotalMiB": 24576,
            "processes": [{"pid": 18204, "user": "alice", "name": "python3", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0}],
        }
        res2 = guard.reconcile_node(
            "gpu-node",
            gpus=[light_gpu, gpu1_now_light, active_pmon_gpu, pro6000_idle_gpu, light_spurious_util_gpu],
            slurm_nodes=sched.list_nodes(),
            slurm_jobs=[],
        )
        self.assertEqual(sched.resumed_calls, [("gpu-node", 1)])
        self.assertEqual(res2["gpuOwners"]["1"]["source"], "external_light")

        # Protected drains (manual_exclude: and hardware_fault:) MUST NEVER auto-resume on light_occupied!
        sched_prot = _InMemoryScheduler(
            nodes=[
                {
                    "name": "prot-node",
                    "gpusTotal": 2,
                    "drainedGpus": [
                        {"index": 0, "reason": "manual_exclude:maint", "uuid": "GPU-P0"},
                        {"index": 1, "reason": "hardware_fault:ecc", "uuid": "GPU-P1"},
                    ],
                    "allocatedGpuIndices": [],
                }
            ]
        )
        prot_guard = SingleGpuDrainGuard(sched_prot)
        prot_res = prot_guard.reconcile_node(
            "prot-node",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-P0",
                    "util": 0,
                    "memUsedMiB": 1024,
                    "memTotalMiB": 24576,
                    "pmonAvailable": True,
                    "processes": [{"pid": 3001, "user": "u1", "name": "jupyter", "usedMiB": 1024, "smPct": 0.0, "memPct": 0.0}],
                },
                {
                    "index": 1,
                    "uuid": "GPU-P1",
                    "util": 0,
                    "memUsedMiB": 1024,
                    "memTotalMiB": 24576,
                    "pmonAvailable": True,
                    "processes": [{"pid": 3002, "user": "u2", "name": "jupyter", "usedMiB": 1024, "smPct": 0.0, "memPct": 0.0}],
                },
            ],
            slurm_nodes=sched_prot.list_nodes(),
            slurm_jobs=[],
        )
        self.assertEqual(sched_prot.resumed_calls, [])
        self.assertEqual(len(prot_res["skipped"]), 2)
        # Protected drains MUST NOT be stamped with external_light owner
        self.assertNotIn("0", prot_res["gpuOwners"])
        self.assertNotIn("1", prot_res["gpuOwners"])

        # Unmanaged drains MUST NOT be stamped with external_light owner either
        sched_unm = _InMemoryScheduler(
            nodes=[
                {
                    "name": "unm-node",
                    "gpusTotal": 1,
                    "drainedGpus": [{"index": 0, "reason": "admin_custom_hold", "uuid": "GPU-U0"}],
                    "allocatedGpuIndices": [],
                }
            ]
        )
        unm_res = SingleGpuDrainGuard(sched_unm).reconcile_node(
            "unm-node",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-U0",
                    "util": 0,
                    "memUsedMiB": 1024,
                    "memTotalMiB": 24576,
                    "pmonAvailable": True,
                    "processes": [{"pid": 3003, "user": "u3", "name": "jupyter", "usedMiB": 1024, "smPct": 0.0, "memPct": 0.0}],
                }
            ],
            slurm_nodes=sched_unm.list_nodes(),
            slurm_jobs=[],
        )
        self.assertEqual(sched_unm.resumed_calls, [])
        self.assertNotIn("0", unm_res["gpuOwners"])

    def test_drain_guard_post_slurm_debounce_on_light_occupied_and_concurrent_sweeps(self) -> None:
        sched = _InMemoryScheduler(
            nodes=[{"name": "deb-node", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": [0]}]
        )
        guard = SingleGpuDrainGuard(sched, post_slurm_debounce_ticks=2)
        light_gpu = [
            {
                "index": 0,
                "uuid": "GPU-D0",
                "util": 0,
                "memUsedMiB": 2048,
                "memTotalMiB": 24576,
                "pmonAvailable": True,
                "processes": [{"pid": 7701, "user": "carol", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0}],
            }
        ]
        # Tick 0: GPU 0 allocated to Slurm
        r0 = guard.reconcile_node("deb-node", gpus=light_gpu, slurm_nodes=sched.list_nodes(), slurm_jobs=[])
        self.assertEqual(r0["gpuOwners"]["0"]["source"], "slurm")

        # Release Slurm allocation -> Tick 1 must debounce and NOT prematurely stamp external_light
        sched._nodes[0]["allocatedGpuIndices"] = []
        r1 = guard.reconcile_node("deb-node", gpus=light_gpu, slurm_nodes=sched.list_nodes(), slurm_jobs=[])
        self.assertNotIn("0", r1["gpuOwners"])
        self.assertTrue(any(s.get("reason") == "post_slurm_release_debounce" for s in r1["skipped"]))

        # Tick 2: debounce elapsed -> now stamped external_light (still no drain)
        r2 = guard.reconcile_node("deb-node", gpus=light_gpu, slurm_nodes=sched.list_nodes(), slurm_jobs=[])
        self.assertEqual(r2["gpuOwners"]["0"]["source"], "external_light")
        self.assertEqual(sched.drained_calls, [])

        # Concurrent reconcile_all sweeps serialize cleanly under _sweep_lock
        store = TelemetryStore(sqlite_path=":memory:")
        now = 1_700_000_000_000
        try:
            store.upsert_node({"id": "deb-node", "provider": "static-ssh", "slurmNode": "deb-node"})
            store.set_channel_status("deb-node", "gpu", {"state": "connected", "error": "", "at": now})
            store.update_processes(
                "deb-node",
                [{"gpuUuid": "GPU-D0", "pid": 7701, "user": "carol", "name": "jupyter", "usedMiB": 2048}],
                now_ms=now,
            )
            store.update_gpus("deb-node", light_gpu, now_ms=now)
            sweep_errors: list[Exception] = []

            def _run_sweep() -> None:
                try:
                    for _ in range(5):
                        res = guard.reconcile_all(store, require_fresh=True, now_ms=now)
                        assert res["ok"]
                except Exception as exc:
                    sweep_errors.append(exc)

            threads = [threading.Thread(target=_run_sweep) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(sweep_errors, [])
        finally:
            store.close()

    def test_drain_guard_per_node_override_and_store_reconcile(self) -> None:
        sched = _InMemoryScheduler(
            nodes=[
                {"name": "node-flex", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []},
                {"name": "node-strict", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []},
            ]
        )
        store = TelemetryStore(
            sqlite_path=":memory:",
            external_threshold=ExternalThresholdPolicy(16384.0, 75.0, 5.0),
            external_threshold_overrides={"node-strict": {"freeMemMiB": 0, "freeMemPct": 0}},
        )
        now = 1_700_000_000_000
        try:
            for nid in ("node-flex", "node-strict"):
                store.upsert_node({"id": nid, "provider": "static-ssh", "slurmNode": nid})
                store.set_channel_status(nid, "gpu", {"state": "connected", "error": "", "at": now})
                store.update_processes(
                    nid,
                    [{"gpuUuid": f"UUID-{nid}-0", "pid": 4001, "user": "carol", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0}],
                    now_ms=now,
                    pmon_available=True,
                )
                store.update_gpus(
                    nid,
                    [{"index": 0, "uuid": f"UUID-{nid}-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 2048, "memTotalMiB": 24576}],
                    now_ms=now,
                )

            run_drain_guard_reconcile(store, sched, require_fresh=True, now_ms=now)
            # node-strict drained; node-flex NOT drained
            self.assertEqual([(n, idx) for n, idx, _ in sched.drained_calls], [("node-strict", 0)])

            snap = store.build_snapshot(now_ms=now + 45 * 60 * 1000)
            by_id = {n["id"]: n for n in snap["nodes"]}
            flex_gpu = by_id["node-flex"]["gpus"][0]
            strict_gpu = by_id["node-strict"]["gpus"][0]
            self.assertTrue(flex_gpu["lightOccupied"])
            self.assertFalse(flex_gpu["drained"])
            self.assertFalse(flex_gpu["stalled"])
            self.assertEqual(flex_gpu["memFreeMiB"], 22528)
            self.assertEqual(flex_gpu["owner"]["source"], "external_light")

            self.assertFalse(strict_gpu["lightOccupied"])
            self.assertTrue(strict_gpu["drained"])
            self.assertEqual(strict_gpu["owner"]["source"], "external")
        finally:
            store.close()

    def test_store_stall_suppression_summary_and_unknown_vram(self) -> None:
        store = TelemetryStore(sqlite_path=":memory:", stall_threshold_ms=30 * 60 * 1000)
        t0 = 1_700_000_000_000
        t45 = t0 + 45 * 60 * 1000
        try:
            store.upsert_node({"id": "n1", "provider": "static-ssh", "slurmNode": "n1"})
            store.update_processes(
                "n1",
                [
                    {"gpuUuid": "U-0", "pid": 5001, "user": "carol", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-1", "pid": 5002, "user": "dave", "name": "python3", "usedMiB": 22000, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-2", "pid": 5003, "user": "alice", "name": "train", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-3", "pid": 5004, "user": "eve", "name": "mystery", "usedMiB": 1000, "smPct": 0.0, "memPct": 0.0},
                ],
                now_ms=t0,
                pmon_available=True,
            )
            store.update_slurm_node_state(
                "n1",
                gpu_owners={"2": {"source": "slurm", "jobId": "99", "user": "alice"}},
            )
            store.update_gpus(
                "n1",
                [
                    {"index": 0, "uuid": "U-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 2048, "memTotalMiB": 24576},
                    {"index": 1, "uuid": "U-1", "name": "RTX 3090", "util": 0, "memUsedMiB": 22000, "memTotalMiB": 24576},
                    {"index": 2, "uuid": "U-2", "name": "RTX 3090", "util": 0, "memUsedMiB": 2048, "memTotalMiB": 24576},
                    {"index": 3, "uuid": "U-3", "name": "RTX 3090", "util": 0, "memUsedMiB": 1000, "memTotalMiB": 0},
                ],
                now_ms=t0,
            )
            # Re-verify after update_processes at t0+1000 too
            store.update_processes(
                "n1",
                [
                    {"gpuUuid": "U-0", "pid": 5001, "user": "carol", "name": "jupyter", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-1", "pid": 5002, "user": "dave", "name": "python3", "usedMiB": 22000, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-2", "pid": 5003, "user": "alice", "name": "train", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0},
                    {"gpuUuid": "U-3", "pid": 5004, "user": "eve", "name": "mystery", "usedMiB": 1000, "smPct": 0.0, "memPct": 0.0},
                ],
                now_ms=t0 + 1000,
                pmon_available=True,
            )

            snap = store.build_snapshot(now_ms=t45)
            gpus = snap["nodes"][0]["gpus"]
            # GPU 0: light-occupied -> lightOccupied=True, NOT stalled
            self.assertTrue(gpus[0]["lightOccupied"])
            self.assertFalse(gpus[0]["stalled"])
            self.assertEqual(gpus[0]["memFreeMiB"], 22528)
            # GPU 1: heavy occupied at 0% util -> stalled=True, lightOccupied=False
            self.assertFalse(gpus[1]["lightOccupied"])
            self.assertTrue(gpus[1]["stalled"])
            self.assertEqual(gpus[1]["memFreeMiB"], 2576)
            # GPU 2: Slurm owner at 0% util -> stalled=True, lightOccupied=False
            self.assertFalse(gpus[2]["lightOccupied"])
            self.assertTrue(gpus[2]["stalled"])
            # GPU 3: memTotalMiB=0 fail-safe -> lightOccupied=False, memFreeMiB=None, stalled=True
            self.assertFalse(gpus[3]["lightOccupied"])
            self.assertIsNone(gpus[3]["memFreeMiB"])
            self.assertTrue(gpus[3]["stalled"])

            self.assertEqual(
                snap["externalThreshold"],
                {
                    "freeMemMiB": 16384.0,
                    "freeMemPct": 75.0,
                    "maxSmPct": 5.0,
                    "maxMemPct": 5.0,
                    "maxUtil": 5.0,
                },
            )
            self.assertEqual(snap["summary"]["lightOccupiedGpus"], 1)
            self.assertEqual(snap["summary"]["freeVramMiB"], 22528 + 2576 + 22528)
        finally:
            store.close()

    def test_store_stale_external_light_cleared_atomic_getter_falsy_zero_and_malformed_vram(self) -> None:
        bus = EventBus()
        emitted: list[dict[str, Any]] = []
        bus.on("slurm:update", lambda payload: emitted.append(dict(payload or {})))

        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus, stall_threshold_ms=1000)
        t0 = 1_700_000_000_000
        try:
            store.upsert_node({"id": "n-live", "provider": "static-ssh", "slurmNode": "n-live"})
            store.update_slurm_node_state(
                "n-live",
                gpu_owners={"0": {"source": "external_light", "user": "carol", "pids": [18299]}},
                drained_gpus=[{"index": 0, "uuid": "UUID-MISMATCH", "reason": "external_process:wrong"}],
            )
            store.update_processes("n-live", [], now_ms=t0, pmon_available=True)
            # Initially light-occupied (2048/24576, healthy pmon=0%); mismatched drain UUID must NOT mark drained
            store.update_gpus(
                "n-live",
                [{"index": 0, "uuid": "UUID-REAL-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 2048, "memTotalMiB": 24576}],
                idle_mem_mib_threshold=0.0,
                idle_util_threshold=0.0,
                now_ms=t0,
            )
            snap1 = store.build_snapshot(now_ms=t0 + 5000)
            g0_1 = snap1["nodes"][0]["gpus"][0]
            self.assertFalse(g0_1["drained"])
            self.assertTrue(g0_1["lightOccupied"])
            self.assertFalse(g0_1["stalled"])

            # Telemetry jumps to heavy 18000 MiB WITHOUT DrainGuard refreshing gpuOwners:
            # stale owner.source=="external_light" MUST NOT keep lightOccupied=True!
            store.update_gpus(
                "n-live",
                [{"index": 0, "uuid": "UUID-REAL-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 18000, "memTotalMiB": 24576}],
                idle_mem_mib_threshold=0.0,
                idle_util_threshold=0.0,
                now_ms=t0 + 6000,
            )
            snap2 = store.build_snapshot(now_ms=t0 + 10000)
            g0_2 = snap2["nodes"][0]["gpus"][0]
            self.assertFalse(g0_2["lightOccupied"])
            self.assertTrue(g0_2["stalled"])

            # Back to light occupancy, then tighten threshold via set_external_threshold -> clears lightOccupied,
            # starts stall_tracker, and emits slurm:update for SSE refresh.
            store.update_gpus(
                "n-live",
                [{"index": 0, "uuid": "UUID-REAL-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 2048, "memTotalMiB": 24576}],
                idle_mem_mib_threshold=0.0,
                idle_util_threshold=0.0,
                now_ms=t0 + 11000,
            )
            self.assertTrue(store.build_snapshot(now_ms=t0 + 11000)["nodes"][0]["gpus"][0]["lightOccupied"])
            emitted.clear()
            store.set_external_threshold(ExternalThresholdPolicy(0.0, 0.0, 5.0), {"n-live": {"freeMemMiB": 0}})
            pol, ov = store.get_external_threshold()
            self.assertEqual(pol, ExternalThresholdPolicy(0.0, 0.0, 5.0))
            self.assertEqual(ov, {"n-live": {"freeMemMiB": 0}})
            self.assertTrue(any("externalThreshold" in e for e in emitted))
            self.assertIn(("n-live", 0), store.stall_tracker)
            self.assertFalse(store.build_snapshot(now_ms=t0 + 15000)["nodes"][0]["gpus"][0]["lightOccupied"])

            # Malformed VRAM/util values (bool, NaN, inf, non-numeric string) MUST NOT crash store or summary
            store.update_gpus(
                "n-live",
                [
                    {"index": 0, "uuid": "UUID-REAL-0", "name": "RTX 3090", "util": True, "memUsedMiB": float("nan"), "memTotalMiB": 24576},
                    {"index": 1, "uuid": "UUID-REAL-1", "name": "RTX 3090", "util": "bad", "memUsedMiB": "N/A", "memTotalMiB": float("inf")},
                ],
                now_ms=t0 + 16000,
            )
            snap_bad = store.build_snapshot(now_ms=t0 + 16000)
            self.assertIsNone(snap_bad["nodes"][0]["gpus"][0]["memFreeMiB"])
            self.assertIsNone(snap_bad["nodes"][0]["gpus"][1]["memFreeMiB"])
            self.assertFalse(snap_bad["nodes"][0]["gpus"][0]["lightOccupied"])
            self.assertEqual(snap_bad["summary"]["freeVramMiB"], 0)
        finally:
            store.close()

    def test_hot_reload_manifest_clears_light_occupied_and_updates_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "plugins.yaml"
            cfg_path.write_text(
                "schemaVersion: 1\n"
                "plugins:\n"
                "  modules:\n"
                "    jobs:\n"
                "      enabled: true\n"
                "      externalFreeMemMiB: 16384\n"
                "      externalFreeMemPct: 75\n"
                "      externalMaxUtil: 5\n",
                encoding="utf-8",
            )
            kernel = create_hub_kernel(
                mock_mode=True,
                monitoring_mode="always",
                plugins_config_path=cfg_path,
                sqlite_path=":memory:",
            )
            try:
                snap1 = kernel.store.build_snapshot()
                n_main1 = next(n for n in snap1["nodes"] if n["id"] == "node-main")
                self.assertTrue(n_main1["gpus"][7]["lightOccupied"])

                # Tighten via hot-reloaded plugins.yaml using snake_case override
                cfg_path.write_text(
                    "schemaVersion: 1\n"
                    "plugins:\n"
                    "  modules:\n"
                    "    jobs:\n"
                    "      enabled: true\n"
                    "      externalFreeMemMiB: 16384\n"
                    "      externalFreeMemPct: 75\n"
                    "      externalMaxUtil: 5\n"
                    "      external_threshold_overrides:\n"
                    "        node-main:\n"
                    "          freeMemMiB: 0\n"
                    "          freeMemPct: 0\n",
                    encoding="utf-8",
                )
                kernel.plugin_host.reload_manifest()
                snap2 = kernel.store.build_snapshot()
                n_main2 = next(n for n in snap2["nodes"] if n["id"] == "node-main")
                self.assertFalse(n_main2["gpus"][7]["lightOccupied"])
            finally:
                kernel.stop()

    def test_drain_guard_standby_probe_with_pmon_and_pro6000_idle(self) -> None:
        seen_cmds: list[str] = []

        class _PmonStandbyRunner:
            def exec(self, _ssh: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                _ = timeout_s
                seen_cmds.append(cmd)
                if "--query-gpu=" in cmd:
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": "\n".join(
                            [
                                "0, GPU-PRO6K-0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 100, 0, 97887, 25.0, 600.0, 34, 30, 210, P8",
                                "1, GPU-PRO6K-1, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 0, 1024, 97887, 140.0, 600.0, 52, 40, 2200, P0",
                                "2, GPU-32G-2, NVIDIA GeForce RTX 5090, 100, 2048, 32768, 38.0, 575.0, 38, 30, 210, P8",
                            ]
                        )
                        + "\n",
                        "stderr": "",
                    }
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": (
                        "GPU-PRO6K-1, 22222, /usr/bin/python3, 1024\n"
                        "GPU-32G-2, 33333, /usr/bin/jupyter, 2048\n"
                        f"{_PS_MARKER}:0\n"
                        "22222 alice\n"
                        "33333 carol\n"
                        f"{_PMON_MARKER}\n"
                        "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
                        "# Idx           #    C/G      %      %      %      %      %      %  name\n"
                        "    0           -      -      -      -      -      -      -      -  -\n"
                        "    1       22222      C     85     67      0      0      0      0  python3\n"
                        "    2       33333      C      0      0      0      0      0      0  jupyter\n"
                    ),
                    "stderr": "",
                }

        sched = _InMemoryScheduler(
            nodes=[
                {
                    "name": "node-blackwell",
                    "gpusTotal": 3,
                    "drainedGpus": [],
                    "allocatedGpuIndices": [],
                    "state": ["IDLE"],
                    "features": ["zone-a"],
                }
            ]
        )
        store = TelemetryStore(sqlite_path=":memory:", stall_threshold_ms=1000)
        now = 1_700_000_000_000
        try:
            store.upsert_node(
                {
                    "id": "node-blackwell",
                    "provider": "static-ssh",
                    "slurmNode": "node-blackwell",
                    "os": "linux",
                    "accelerator": "nvidia",
                    "ssh": {"host": "198.51.100.40", "user": "tester"},
                }
            )
            guard = SingleGpuDrainGuard(sched, ssh_runner=_PmonStandbyRunner())
            res = guard.reconcile_all(store, require_fresh=True, now_ms=now)
            self.assertTrue(res["ok"])
            self.assertTrue(any("pmon -c 1 -s u" in c for c in seen_cmds))

            # Only GPU 1 (pmon sm=85, mem=67) is drained; GPU 0 (util=100 idle) and GPU 2 (util=100 light) are NOT drained!
            self.assertEqual([c[1] for c in sched.drained_calls], [1])
            self.assertIn("external_process:alice_pid22222", sched.drained_calls[0][2])

            snap = store.build_snapshot(now_ms=now + 60_000)
            gpus = snap["nodes"][0]["gpus"]
            # GPU 0: idle despite util=100
            self.assertFalse(gpus[0]["drained"])
            self.assertFalse(gpus[0]["lightOccupied"])
            self.assertFalse(gpus[0]["stalled"])
            self.assertIsNotNone(gpus[0]["idleSince"])
            self.assertTrue(gpus[0]["pmonAvailable"])
            self.assertEqual(gpus[0]["pmonSmPct"], 0.0)
            self.assertEqual(gpus[0]["pmonMemPct"], 0.0)
            # GPU 1: active external compute (sm=85, mem=67) -> drained, NOT stalled
            self.assertTrue(gpus[1]["drained"])
            self.assertFalse(gpus[1]["lightOccupied"])
            self.assertFalse(gpus[1]["stalled"])
            self.assertEqual(gpus[1]["pmonSmPct"], 85.0)
            self.assertEqual(gpus[1]["pmonMemPct"], 67.0)
            # GPU 2: light-occupied (sm=0, mem=0, 30720 MiB free despite util=100) -> lightOccupied, NOT drained/stalled
            self.assertFalse(gpus[2]["drained"])
            self.assertTrue(gpus[2]["lightOccupied"])
            self.assertFalse(gpus[2]["stalled"])
            self.assertEqual(gpus[2]["owner"]["source"], "external_light")
            # Summary: idle PRO 6000 is counted in idleGpus, NOT activeGpus
            self.assertEqual(snap["summary"]["idleGpus"], 1)
            self.assertEqual(snap["summary"]["activeGpus"], 2)
        finally:
            store.close()

    def test_windows_wddm_elevated_used_mib_not_ignored(self) -> None:
        # P1 fix: _is_windows_wddm_gui_proc MUST read `usedMiB` (collector field name), not only `memMiB`!
        elevated_proc = {"pid": 4444, "name": "[Insufficient Permissions]", "usedMiB": 600}
        dwm_heavy = {"pid": 2080, "name": r"C:\Windows\System32\dwm.exe", "usedMiB": 600}
        dwm_benign = {"pid": 2080, "name": r"C:\Windows\System32\dwm.exe", "usedMiB": 120}
        elevated_compute = {"pid": 5555, "name": "[Insufficient Permissions]", "usedMiB": 0, "pmonType": "C", "smPct": 72.0, "memPct": 40.0}
        self.assertFalse(_is_windows_wddm_gui_proc(elevated_proc))
        self.assertFalse(_is_windows_wddm_gui_proc(dwm_heavy))
        self.assertTrue(_is_windows_wddm_gui_proc(dwm_benign))
        self.assertFalse(_is_windows_wddm_gui_proc(elevated_compute))

        sched = _InMemoryScheduler(
            nodes=[{"name": "win-ws", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        )
        strict_guard = SingleGpuDrainGuard(
            sched,
            external_threshold=ExternalThresholdPolicy(free_mem_mib=0, free_mem_pct=0),
        )
        strict_guard.reconcile_node(
            "win-ws",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-WIN-0",
                    "util": 0,
                    "memUsedMiB": 1800,
                    "memTotalMiB": 24576,
                    "processes": [elevated_proc],
                }
            ],
            slurm_nodes=sched.list_nodes(),
            slurm_jobs=[],
            node_os="windows",
        )
        self.assertEqual([(n, idx) for n, idx, _ in sched.drained_calls], [("win-ws", 0)])

    def test_store_persist_rollup_handles_none_telemetry_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rollup.db"
            store = TelemetryStore(sqlite_path=db_path, retention_days=1)
            now = 1_700_000_000_000
            old_ts = now - 5 * 86400 * 1000
            try:
                store.upsert_node({"id": "n-na", "provider": "static-ssh", "slurmNode": "n-na"})
                # Feed a real [N/A] line parsed by parse_nvidia_smi_line -> util=None, memUsedMiB=None
                na_gpu = parse_nvidia_smi_line(
                    "0, GPU-NA-0, NVIDIA RTX 4090, [N/A], [N/A], 24576, [N/A], 450.0, [N/A], [N/A], [N/A], [N/A]"
                )
                self.assertIsNotNone(na_gpu)
                assert na_gpu is not None
                self.assertIsNone(na_gpu["util"])
                self.assertIsNone(na_gpu["memUsedMiB"])

                store.update_gpus("n-na", [na_gpu], now_ms=now)
                store.update_cpu(
                    "n-na",
                    {"usedCores": None, "cores": 16, "memUsedBytes": None, "memTotalBytes": 64 * 1024**3},
                    now_ms=now,
                )
                # Insert an expired rollup row to verify pruning still runs cleanly
                with store._db_lock:
                    with store._conn:
                        store._conn.execute(
                            "INSERT INTO rollup_1m (ts, node_id, cpu_pct, mem_pct, gpu_avg_util, gpu_avg_mem_pct, gpu_max_temp, gpu_total_power, gpus_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (old_ts, "stale-node", 10.0, 20.0, 30.0, 40.0, 50.0, 100.0, "[]"),
                        )

                written = store.persist_rollup(now_ms=now)
                self.assertEqual(written, 1)
                snap = store.build_snapshot(now_ms=now)
                self.assertEqual(snap["nodes"][0]["gpus"][0]["util"], None)
                self.assertEqual(snap["nodes"][0]["gpus"][0]["memUsedMiB"], None)
            finally:
                store.close()

            conn = sqlite3.connect(str(db_path))
            try:
                rows = conn.execute("SELECT node_id, cpu_pct, gpu_avg_util, gpu_avg_mem_pct FROM rollup_1m").fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0], ("n-na", None, None, None))
            finally:
                conn.close()

    def test_nvidia_smi_collector_no_double_flush_and_pmon_integration(self) -> None:
        bus = EventBus()
        gpu_events: list[dict[str, Any]] = []
        bus.on("telemetry:gpu", lambda ev: gpu_events.append(dict(ev)))
        store = TelemetryStore(sqlite_path=":memory:", event_bus=bus)
        registry = PluginRegistry(inline_overrides={})

        stream_callbacks: dict[str, Any] = {}
        exec_cmds: list[str] = []
        proc_polled = threading.Event()

        class _DeterministicRunner:
            def stream(self, _target: Any, _cmd: str, *, on_line: Any, on_state: Any, on_error: Any) -> Any:
                stream_callbacks["on_line"] = on_line
                stream_callbacks["on_state"] = on_state
                stream_callbacks["on_error"] = on_error
                on_state("connected", {})

                class _Handle:
                    def stop(self) -> None:
                        pass

                return _Handle()

            def exec(self, _target: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                _ = timeout_s
                exec_cmds.append(cmd)
                proc_polled.set()
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": (
                        "GPU-C-1, 41001, /usr/bin/python3, 4096\n"
                        f"{_PS_MARKER}:0\n"
                        "41001 alice\n"
                        f"{_PMON_MARKER}\n"
                        "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa  command\n"
                        "# Idx           #    C/G      %      %      %      %      %      %  name\n"
                        "    0           -      -      -      -      -      -      -      -  -\n"
                        "    1       41001      C     74     51      0      0      0      0  python3\n"
                    ),
                    "stderr": "",
                }

        class _Ctx:
            def __init__(self) -> None:
                self.store = store
                self.registry = registry
                self.ssh_runner = _DeterministicRunner()

            def get_plugin_config(self) -> dict[str, Any]:
                return {"intervalMs": 2000, "processPollMs": 20000}

        try:
            node = {
                "id": "n-stream",
                "provider": "static-ssh",
                "slurmNode": "n-stream",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": {"host": "198.51.100.41", "user": "tester"},
            }
            store.upsert_node(node)
            handle = NvidiaSmiCollector().attach(node, _Ctx())
            try:
                on_line = stream_callbacks["on_line"]
                # Cycle 1: GPU 0 and GPU 1 arrive
                on_line("0, GPU-C-0, NVIDIA RTX PRO 6000, 100, 0, 97887, 25.0, 600.0, 32, 30, 210, P8")
                on_line("1, GPU-C-1, NVIDIA RTX PRO 6000, 75, 4096, 97887, 220.0, 600.0, 62, 50, 2400, P0")
                # Wait past 120ms batch flush timer -> Cycle 1 flushes ONCE
                time.sleep(0.24)
                self.assertEqual(len(gpu_events), 1, f"Cycle 1 should flush exactly once, got {len(gpu_events)}")
                self.assertTrue(proc_polled.wait(timeout=3.0))

                # Cycle 2: GPU 0 arrives (idx <= last_idx) -> MUST NOT re-flush Cycle 1!
                on_line("0, GPU-C-0, NVIDIA RTX PRO 6000, 100, 0, 97887, 26.0, 600.0, 33, 30, 210, P8")
                self.assertEqual(
                    len(gpu_events),
                    1,
                    f"Cycle 2 GPU 0 must NOT re-flush already-flushed Cycle 1 (double-flush bug!), got {len(gpu_events)}",
                )
                on_line("1, GPU-C-1, NVIDIA RTX PRO 6000, 78, 4096, 97887, 225.0, 600.0, 63, 50, 2400, P0")
                time.sleep(0.24)
                self.assertEqual(len(gpu_events), 2, f"Expected exactly 2 total flushes for 2 cycles, got {len(gpu_events)}")

                # Verify pmon command & per-GPU pmon state in snapshot
                self.assertTrue(exec_cmds and "pmon -c 1 -s u" in exec_cmds[0])
                snap = store.build_snapshot()
                gpus = snap["nodes"][0]["gpus"]
                self.assertTrue(gpus[0]["pmonAvailable"])
                self.assertEqual(gpus[0]["pmonSmPct"], 0.0)
                self.assertEqual(gpus[0]["pmonMemPct"], 0.0)
                self.assertIsNotNone(gpus[0]["idleSince"])
                self.assertTrue(gpus[1]["pmonAvailable"])
                self.assertEqual(gpus[1]["pmonSmPct"], 74.0)
                self.assertEqual(gpus[1]["pmonMemPct"], 51.0)
                self.assertEqual(gpus[1]["processes"][0]["smPct"], 74.0)
                self.assertEqual(gpus[1]["processes"][0]["memPct"], 51.0)
                # 120ms timer partial-cycle arrival must NOT prune unreceived GPU 1 (zero flicker!)
                on_line("0, GPU-C-0, NVIDIA RTX PRO 6000, 100, 0, 97887, 27.0, 600.0, 34, 30, 210, P8")
                time.sleep(0.24)
                snap_partial = store.build_snapshot()
                self.assertEqual(
                    [g["index"] for g in snap_partial["nodes"][0]["gpus"]],
                    [0, 1],
                    "120ms timer flush MUST NOT prune GPU 1 that has not arrived yet in Cycle 3!",
                )
            finally:
                handle.stop()
        finally:
            store.close()

    def test_pmon_fail_closed_blackwell_zombie_rollup_win99_and_standby_threshold_preservation(self) -> None:
        # 1. pmon_available=False + 2 GiB external process MUST fail-closed to external & drain!
        sched_fc = _InMemoryScheduler(
            nodes=[{"name": "fc-node", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        )
        guard_fc = SingleGpuDrainGuard(sched_fc)
        fc_res = guard_fc.reconcile_node(
            "fc-node",
            gpus=[
                {
                    "index": 0,
                    "uuid": "GPU-FC-0",
                    "util": 0,
                    "memUsedMiB": 2048,
                    "memTotalMiB": 24576,
                    "pmonAvailable": False,
                    "processes": [{"pid": 7777, "user": "alice", "name": "python3", "usedMiB": 2048}],
                }
            ],
            slurm_nodes=sched_fc.list_nodes(),
            slurm_jobs=[],
        )
        self.assertEqual([(n, idx) for n, idx, _ in sched_fc.drained_calls], [("fc-node", 0)])
        self.assertEqual(fc_res["gpuOwners"]["0"]["source"], "external")

        # 2. Blackwell zombie deadlock: pmonAvailable=True + 60 GiB VRAM + pmon `-` (None) + spurious device util=100
        # MUST trigger stalled=True (never fall back to raw util=100!), while idle PRO 6000 records 0.0 in sparkline & rollup!
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "bw_rollup.db"
            store = TelemetryStore(
                sqlite_path=db_path,
                stall_threshold_ms=1000,
                idle_util_threshold=5.0,
                idle_mem_mib_threshold=500.0,
            )
            t0 = 1_700_000_000_000
            try:
                store.upsert_node({"id": "bw-node", "provider": "static-ssh", "slurmNode": "bw-node"})
                store.update_slurm_node_state(
                    "bw-node",
                    gpu_owners={"1": {"source": "slurm", "jobId": "42", "user": "bob"}},
                )
                store.update_processes(
                    "bw-node",
                    [
                        {"gpuUuid": "GPU-BW-ZOMBIE", "pid": 8888, "user": "bob", "name": "python3", "usedMiB": 61440, "smPct": None, "memPct": None},
                        {"gpuUuid": "GPU-BW-EXT-ZOMBIE", "pid": 8889, "user": "carol", "name": "python3", "usedMiB": 87040, "smPct": None, "memPct": None},
                    ],
                    now_ms=t0,
                    pmon_available=True,
                )
                store.update_gpus(
                    "bw-node",
                    [
                        {"index": 0, "uuid": "GPU-BW-IDLE", "name": "RTX PRO 6000", "util": 100, "memUsedMiB": 0, "memTotalMiB": 97887, "tempC": 33, "powerW": 25.0},
                        {"index": 1, "uuid": "GPU-BW-ZOMBIE", "name": "RTX PRO 6000", "util": 100, "memUsedMiB": 61440, "memTotalMiB": 97887, "tempC": 44, "powerW": 48.0},
                        {"index": 2, "uuid": "GPU-BW-EXT-ZOMBIE", "name": "RTX PRO 6000", "util": 100, "memUsedMiB": 87040, "memTotalMiB": 97887, "tempC": 46, "powerW": 52.0},
                    ],
                    now_ms=t0,
                )
                snap = store.build_snapshot(now_ms=t0 + 5000)
                bw_gpus = snap["nodes"][0]["gpus"]
                self.assertIsNotNone(bw_gpus[0]["idleSince"])
                self.assertFalse(bw_gpus[0]["stalled"])
                # GPU 1 (Slurm-owned 60 GiB deadlock) & GPU 2 (external 85 GiB deadlock) with pmon `-` MUST be flagged stalled despite util=100!
                self.assertTrue(bw_gpus[1]["stalled"], f"Blackwell Slurm zombie GPU must be stalled: {bw_gpus[1]}")
                self.assertFalse(bw_gpus[1]["lightOccupied"])
                self.assertTrue(bw_gpus[2]["stalled"], f"Blackwell heavy external zombie GPU must be stalled: {bw_gpus[2]}")
                self.assertFalse(bw_gpus[2]["lightOccupied"])

                # Sparkline & 1m SQLite rollup MUST record effective compute 0.0 (NOT spurious 100.0)!
                hist = store.get_recent_history("bw-node", limit=5)
                self.assertEqual([g["util"] for g in hist[-1]["gpus"]], [0.0, 0.0, 0.0])
                self.assertEqual(store.persist_rollup(now_ms=t0), 1)
            finally:
                store.close()

            conn = sqlite3.connect(str(db_path))
            try:
                row = conn.execute("SELECT gpu_avg_util, gpus_json FROM rollup_1m WHERE node_id = 'bw-node'").fetchone()
                self.assertIsNotNone(row)
                assert row is not None
                self.assertEqual(row[0], 0.0)
                rolled_gpus = json.loads(row[1])
                self.assertEqual([g["util"] for g in rolled_gpus], [0.0, 0.0, 0.0])
            finally:
                conn.close()

        # 3. Real Windows WDDM raw format: Taskmgr.exe / WUDFHost.exe / dwm.exe (C+G sm=12%) -> ZERO drain;
        # adding python.exe (C+G sm=65%) -> MUST drain!
        sched_w = _InMemoryScheduler(
            nodes=[{"name": "win-99", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
        )
        guard_w = SingleGpuDrainGuard(sched_w)
        desktop_only_gpu = [
            {
                "index": 0,
                "uuid": "GPU-W99-0",
                "util": 0,
                "memUsedMiB": 2200,
                "memTotalMiB": 24576,
                "pmonAvailable": True,
                "processes": [
                    {"pid": 1200, "name": "Taskmgr.exe", "fullName": r"C:\Windows\System32\Taskmgr.exe", "usedMiB": 0, "pmonType": "C+G", "smPct": 8.0, "memPct": 3.0},
                    {"pid": 1400, "name": "WUDFHost.exe", "fullName": r"C:\Windows\System32\WUDFHost.exe", "usedMiB": 0, "pmonType": "C+G", "smPct": 0.0, "memPct": 0.0},
                    {"pid": 2080, "name": "dwm.exe", "fullName": r"C:\Windows\System32\dwm.exe", "usedMiB": 0, "pmonType": "C+G", "smPct": 12.0, "memPct": 5.0},
                ],
            }
        ]
        guard_w.reconcile_node("win-99", gpus=desktop_only_gpu, slurm_nodes=sched_w.list_nodes(), slurm_jobs=[], node_os="windows")
        self.assertEqual(sched_w.drained_calls, [])

        with_python_gpu = [
            {
                **desktop_only_gpu[0],
                "processes": [
                    *desktop_only_gpu[0]["processes"],
                    {"pid": 9876, "name": "python.exe", "fullName": r"C:\venv\python.exe", "usedMiB": 0, "pmonType": "C+G", "smPct": 65.0, "memPct": 38.0},
                ],
            }
        ]
        guard_w.reconcile_node("win-99", gpus=with_python_gpu, slurm_nodes=sched_w.list_nodes(), slurm_jobs=[], node_os="windows")
        self.assertEqual([(n, idx) for n, idx, _ in sched_w.drained_calls], [("win-99", 0)])

        # 4. _standby_probe_node preserves non-default idle thresholds & get_or_create_drain_guard propagates busy thresholds
        class _ProbeRunner:
            def exec(self, _ssh: Any, cmd: str, timeout_s: float = 10.0) -> dict[str, Any]:
                _ = timeout_s
                if "--query-gpu=" in cmd:
                    return {
                        "ok": True,
                        "returncode": 0,
                        "stdout": "0, GPU-STBY-TH, NVIDIA RTX 4090, 0, 100, 24576, 30.0, 450.0, 35, 30, 210, P8\n",
                        "stderr": "",
                    }
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": f"{_PS_MARKER}:0\n{_PMON_MARKER}:0\n# gpu pid type sm mem enc dec jpg ofa command\n0 - - - - - - - - -\n",
                    "stderr": "",
                }

        st_th = TelemetryStore(
            sqlite_path=":memory:",
            idle_util_threshold=7.0,
            idle_mem_mib_threshold=1200.0,
            external_threshold=ExternalThresholdPolicy(16384.0, 75.0, 8.0, 9.0),
        )
        try:
            st_th.upsert_node(
                {
                    "id": "stby-th",
                    "provider": "static-ssh",
                    "slurmNode": "stby-th",
                    "os": "linux",
                    "accelerator": "nvidia",
                    "ssh": {"host": "198.51.100.55", "user": "tester"},
                }
            )
            st_th.update_gpus(
                "stby-th",
                [{"index": 0, "uuid": "GPU-STBY-TH", "name": "RTX 4090", "util": 0, "memUsedMiB": 100, "memTotalMiB": 24576}],
                idle_util_threshold=7.0,
                idle_mem_mib_threshold=1500.0,
                now_ms=1_700_000_000_000,
            )
            sched_th = _InMemoryScheduler(
                nodes=[{"name": "stby-th", "gpusTotal": 1, "drainedGpus": [], "allocatedGpuIndices": []}]
            )
            dg = get_or_create_drain_guard(st_th, sched_th, ssh_runner=_ProbeRunner())
            self.assertEqual(dg.busy_mem_mib, 1200.0)
            self.assertEqual(dg.busy_sm_pct, 8.0)
            self.assertEqual(dg.busy_mem_pct, 9.0)
            dg._standby_probe_node(st_th.get_node("stby-th"), st_th, now_ms=1_700_000_005_000)  # type: ignore[arg-type]
            self.assertEqual(st_th.get_idle_thresholds("stby-th"), (7.0, 1500.0))
        finally:
            st_th.close()

        # 5. GPU_TYPE_FEATURES includes rtx_pro_6000 (vram96g + fp4) and bw1000 (vram64g)
        self.assertIn("vram96g", GPU_TYPE_FEATURES["rtx_pro_6000"])
        self.assertIn("fp4", GPU_TYPE_FEATURES["rtx_pro_6000"])
        self.assertIn("vram64g", GPU_TYPE_FEATURES["bw1000"])


class TestPreemptDaemonNeverBorrowsLightExternalGpu(unittest.TestCase):
    def test_real_preempt_daemon_marks_light_external_gpu_disabled(self) -> None:
        class _LightExternalProbe:
            def probe(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
                gpus = [
                    {
                        "index": 0,
                        "uuid": "GPU-PREEMPT-0",
                        "name": "RTX 3090",
                        "util": 0,
                        "memUsedMiB": 2048,
                        "memTotalMiB": 24576,
                    }
                ]
                procs = [
                    {
                        "gpuIndex": 0,
                        "gpuUuid": "GPU-PREEMPT-0",
                        "pid": 18299,
                        "name": "jupyter",
                        "usedMiB": 2048,
                    }
                ]
                return gpus, procs, True

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cfg = PreemptConfig.from_dict(
                {
                    "node_id": "preempt-node",
                    "slurm_node": "preempt-node",
                    "runtime_dir": str(tmp / "rt"),
                    "state_db_path": str(tmp / "state.db"),
                    "borrow_log_dir": str(tmp / "logs"),
                    "enabled_gpus": [0],
                    "use_systemd_scope": False,
                }
            )
            daemon = PreemptDaemon(cfg)
            try:
                daemon.gpu_probe = _LightExternalProbe()  # type: ignore[assignment]
                # 2-tick external confirmation counter: tick 1 skips borrow without false disable; tick 2 disables
                daemon.poll_once()
                daemon.poll_once()
                sm = daemon._machines[0]
                self.assertEqual(sm.state, GpuPreemptState.DISABLED)
                self.assertEqual(sm.disabled_reason, "external_process:pid=18299")
            finally:
                daemon.db.close()

    def test_mock_preemption_plugin_keeps_node_main_gpu7_disabled(self) -> None:
        mock_preempt = MockPreemptionPlugin()
        status = mock_preempt.get_cluster_status(None)
        mn = next(n for n in status["nodes"] if n["nodeId"] == "node-main")
        gpu7 = mn["gpus"][7]
        self.assertEqual(gpu7["state"], GpuPreemptState.DISABLED.value)
        self.assertFalse(gpu7["eligible"])
        self.assertEqual(gpu7["disabledReason"], "external_process:carol_pid18299")

        with self.assertRaises(ValueError):
            mock_preempt.submit_borrow(
                None,
                {"name": "should-fail", "command": "echo hi", "node": "node-main", "gpuIndex": 7},
                user="tester",
            )


class TestHttpAndMcpFreeVramFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.kernel = create_hub_kernel(mock_mode=True, monitoring_mode="always", sqlite_path=":memory:")
        self.server = make_hub_server(
            str(Path(self._tmp.name) / "hub"),
            "127.0.0.1",
            0,
            kernel=self.kernel,
        )
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.kernel.stop()
        self._thread.join(timeout=3.0)
        self._tmp.cleanup()

    def _get_json(self, path: str, query: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        full_path = f"{path}?{urlencode(query)}" if query else path
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", full_path)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def _mcp_rpc(
        self,
        payload: dict[str, Any],
        *,
        sid: str | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if sid:
            headers["Mcp-Session-Id"] = sid
        try:
            conn.request("POST", "/mcp", body=json.dumps(payload).encode("utf-8"), headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, (json.loads(raw) if raw else {})
        finally:
            conn.close()

    def test_mock_snapshot_light_occupied_and_rest_filtering(self) -> None:
        st, snap = self._get_json("/api/plugins/monitor/snapshot")
        self.assertEqual(st, 200)
        self.assertEqual(
            snap["externalThreshold"],
            {
                "freeMemMiB": 16384.0,
                "freeMemPct": 75.0,
                "maxSmPct": 5.0,
                "maxMemPct": 5.0,
                "maxUtil": 5.0,
            },
        )
        self.assertGreaterEqual(snap["summary"]["lightOccupiedGpus"], 1)
        self.assertGreater(snap["summary"]["freeVramMiB"], 0)

        by_id = {n["id"]: n for n in snap["nodes"]}
        gpu7 = by_id["node-main"]["gpus"][7]
        self.assertTrue(gpu7["lightOccupied"])
        self.assertFalse(gpu7["drained"])
        self.assertFalse(gpu7["stalled"])
        self.assertEqual(gpu7["memUsedMiB"], 2048)
        self.assertEqual(gpu7["memFreeMiB"], 22528)
        self.assertEqual(gpu7["owner"]["source"], "external_light")
        self.assertEqual(gpu7["owner"]["user"], "carol")
        self.assertEqual(gpu7["owner"]["processName"], "jupyter")

        # Register a standby/no-telemetry node and an offline node to verify conservative exclusion
        self.kernel.store.upsert_node(
            {"id": "node-standby", "provider": "static-ssh", "slurmNode": "node-standby", "status": "running"}
        )
        self.kernel.store.set_channel_status("node-standby", "gpu", {"state": "standby", "error": ""})
        self.kernel.store.upsert_node(
            {"id": "node-offline", "provider": "static-ssh", "slurmNode": "node-offline", "status": "stopped"}
        )

        # >= 30 GiB: only node-flagship (5090 with 32756 MiB free)
        st30, snap30 = self._get_json("/api/plugins/monitor/snapshot", {"min_free_vram_gb": "30"})
        self.assertEqual(st30, 200)
        self.assertEqual(snap30["filter"], {"minFreeVramGb": 30.0})
        self.assertEqual([n["id"] for n in snap30["nodes"]], ["node-flagship"])
        self.assertEqual(snap30["nodes"][0]["matchingFreeVramGpus"], 1)
        self.assertEqual(snap30["nodes"][0]["maxFreeVramMiB"], 32756)
        self.assertEqual(snap30["summary"]["totalNodes"], 1)

        # >= 16 GiB via minFreeVramGb alias: includes flagship, main (3 GPUs incl. light-occupied GPU 7), win-b;
        # excludes mixed-a (drained/excluded), node-standby (standby), node-offline (offline)
        st16, snap16 = self._get_json("/api/plugins/monitor/snapshot", {"minFreeVramGb": "16"})
        self.assertEqual(st16, 200)
        ids16 = {n["id"] for n in snap16["nodes"]}
        self.assertEqual(ids16, {"node-flagship", "node-main", "node-win-b"})
        main16 = next(n for n in snap16["nodes"] if n["id"] == "node-main")
        self.assertEqual(main16["matchingFreeVramGpus"], 3)
        self.assertEqual(main16["maxFreeVramMiB"], 24558)

        # min_free_vram_gb=0 keeps all nodes and attaches filter metadata
        st0, snap0 = self._get_json("/api/plugins/monitor/snapshot", {"min_free_vram_gb": "0"})
        self.assertEqual(st0, 200)
        self.assertEqual(snap0["filter"], {"minFreeVramGb": 0.0})
        self.assertGreaterEqual(len(snap0["nodes"]), 4)

        # Invalid min_free_vram_gb -> 400 INVALID_MIN_FREE_VRAM
        for bad in ("-1", "1025", "nan", "inf", "abc"):
            st_bad, err_bad = self._get_json("/api/plugins/monitor/snapshot", {"min_free_vram_gb": bad})
            self.assertEqual(st_bad, 400, f"expected 400 for {bad!r}")
            self.assertEqual((err_bad.get("errorDetail") or {}).get("code"), "INVALID_MIN_FREE_VRAM")

    def test_jobs_capabilities_free_vram_enrichment_and_filtering(self) -> None:
        # Inject an extra Slurm node with NO live telemetry in TelemetryStore (standby/uncollected)
        sched = self.kernel.plugin_host.get_active_scheduler()
        sched._nodes["node-no-telemetry"] = {  # type: ignore[attr-defined]
            "name": "node-no-telemetry",
            "hostname": "standby-gpu",
            "state": ["IDLE"],
            "partitions": ["zone-a"],
            "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "activeFeatures": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "cpus": 32,
            "allocCpus": 0,
            "idleCpus": 32,
            "realMemoryMb": 128000,
            "allocMemoryMb": 0,
            "freeMemoryMb": 120000,
            "cpuLoad": 10,
            "gres": "gpu:rtx3090:2",
            "gresUsed": "gpu:rtx3090:0",
            "gpusTotal": 2,
            "gpusAllocated": 0,
            "gpuTypes": {"rtx3090": 2},
            "availableGpuTypes": {"rtx3090": 2},
            "allocatedGpuIndices": [],
            "drainedGpus": [],
            "availableGpus": 2,
            "reason": "",
            "version": "26.11.1",
        }

        st, caps = self._get_json("/api/plugins/jobs/capabilities")
        self.assertEqual(st, 200)
        cap_by_name = {n["name"]: n for n in caps["nodes"]}
        self.assertTrue(cap_by_name["node-main"]["telemetryAvailable"])
        self.assertEqual(cap_by_name["node-main"]["maxFreeVramMiB"], 24558)
        self.assertEqual(cap_by_name["node-main"]["freeVramGpus"], 3)
        self.assertFalse(cap_by_name["node-no-telemetry"]["telemetryAvailable"])
        self.assertIsNone(cap_by_name["node-no-telemetry"]["maxFreeVramMiB"])
        self.assertEqual(cap_by_name["node-no-telemetry"]["freeVramGpus"], 0)

        # Filter >= 16 GiB: node-main counts 3 GPUs (including light-occupied GPU 7);
        # node-no-telemetry is conservatively excluded with reason="no_live_telemetry";
        # node-mixed-a is excluded with reason="insufficient_free_vram".
        st16, caps16 = self._get_json("/api/plugins/jobs/capabilities", {"min_free_vram_gb": "16"})
        self.assertEqual(st16, 200)
        self.assertEqual(caps16["filter"], {"minFreeVramGb": 16.0})
        names16 = {n["name"] for n in caps16["nodes"]}
        self.assertEqual(names16, {"node-flagship", "node-main", "node-win-b"})
        excl_by_name = {e["name"]: e for e in caps16["excludedByFreeVram"]}
        self.assertEqual(excl_by_name["node-no-telemetry"]["reason"], "no_live_telemetry")
        self.assertIsNone(excl_by_name["node-no-telemetry"]["maxFreeVramMiB"])
        self.assertEqual(excl_by_name["node-mixed-a"]["reason"], "insufficient_free_vram")

        # Filter >= 23 GiB: node-main GPU 7 (22528 MiB < 23552 MiB) drops out -> freeVramGpus == 2
        st23, caps23 = self._get_json("/api/plugins/jobs/capabilities", {"minFreeVramGb": "23"})
        self.assertEqual(st23, 200)
        main23 = next(n for n in caps23["nodes"] if n["name"] == "node-main")
        self.assertEqual(main23["freeVramGpus"], 2)

        # DOWN / DRAIN nodes and clean_avail_total <= 0 nodes MUST report freeVramGpus=0 and be excluded under min_free_vram_gb > 0
        self.kernel.store.upsert_node({"id": "node-down", "provider": "static-ssh", "slurmNode": "node-down"})
        self.kernel.store.set_channel_status("node-down", "gpu", {"state": "connected", "error": ""})
        self.kernel.store.update_gpus(
            "node-down",
            [{"index": 0, "uuid": "GPU-DN-0", "name": "RTX 3090", "util": 0, "memUsedMiB": 100, "memTotalMiB": 24576}],
        )
        sched._nodes["node-down"] = {  # type: ignore[attr-defined]
            "name": "node-down",
            "hostname": "down-gpu",
            "state": ["IDLE", "DOWN"],
            "partitions": ["zone-a"],
            "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "activeFeatures": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "cpus": 32,
            "allocCpus": 0,
            "idleCpus": 32,
            "realMemoryMb": 128000,
            "allocMemoryMb": 0,
            "freeMemoryMb": 120000,
            "cpuLoad": 0,
            "gres": "gpu:rtx3090:1",
            "gresUsed": "gpu:rtx3090:0",
            "gpusTotal": 1,
            "gpusAllocated": 0,
            "gpuTypes": {"rtx3090": 1},
            "availableGpuTypes": {"rtx3090": 0},
            "allocatedGpuIndices": [],
            "drainedGpus": [],
            "availableGpus": 0,
            "reason": "maintenance",
            "version": "26.11.1",
        }
        self.kernel.store.upsert_node({"id": "node-full", "provider": "static-ssh", "slurmNode": "node-full"})
        self.kernel.store.set_channel_status("node-full", "gpu", {"state": "connected", "error": ""})
        self.kernel.store.update_gpus(
            "node-full",
            [{"index": 0, "uuid": "GPU-FL-Z", "name": "RTX 3090", "util": 0, "memUsedMiB": 100, "memTotalMiB": 24576}],
        )
        sched._nodes["node-full"] = {  # type: ignore[attr-defined]
            "name": "node-full",
            "hostname": "full-gpu",
            "state": ["ALLOCATED"],
            "partitions": ["zone-a"],
            "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "activeFeatures": ["fp16", "bf16", "vram24g", "rtx3090", "zone-a"],
            "cpus": 32,
            "allocCpus": 32,
            "idleCpus": 0,
            "realMemoryMb": 128000,
            "allocMemoryMb": 128000,
            "freeMemoryMb": 0,
            "cpuLoad": 100,
            "gres": "gpu:rtx3090:1",
            "gresUsed": "gpu:rtx3090:1",
            "gpusTotal": 1,
            "gpusAllocated": 1,
            "gpuTypes": {"rtx3090": 1},
            "availableGpuTypes": {"rtx3090": 0},
            "allocatedGpuIndices": [],
            "drainedGpus": [],
            "availableGpus": 0,
            "reason": "",
            "version": "26.11.1",
        }

        st_all, caps_all = self._get_json("/api/plugins/jobs/capabilities")
        self.assertEqual(st_all, 200)
        all_by_name = {n["name"]: n for n in caps_all["nodes"]}
        self.assertEqual(all_by_name["node-down"]["freeVramGpus"], 0)
        self.assertEqual(all_by_name["node-full"]["freeVramGpus"], 0)

        st_f, caps_f = self._get_json("/api/plugins/jobs/capabilities", {"min_free_vram_gb": "16"})
        self.assertEqual(st_f, 200)
        excl_f = {e["name"]: e for e in caps_f["excludedByFreeVram"]}
        self.assertEqual(excl_f["node-down"]["reason"], "node_unavailable")
        self.assertEqual(excl_f["node-full"]["reason"], "insufficient_free_vram")
        self.assertNotIn("node-down", {n["name"] for n in caps_f["nodes"]})
        self.assertNotIn("node-full", {n["name"] for n in caps_f["nodes"]})

        # Invalid min_free_vram_gb -> 400 INVALID_MIN_FREE_VRAM
        for bad in ("-0.5", "2000", "NaN", "bad"):
            st_bad, err_bad = self._get_json("/api/plugins/jobs/capabilities", {"min_free_vram_gb": bad})
            self.assertEqual(st_bad, 400)
            self.assertEqual((err_bad.get("errorDetail") or {}).get("code"), "INVALID_MIN_FREE_VRAM")

    def test_mcp_and_client_min_free_vram_and_skill_copy(self) -> None:
        # 1. MCP initialize & tools/list (must keep 30 tools: 14 read / 10 write / 6 admin)
        st, hdrs, init_res = self._mcp_rpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
        )
        self.assertEqual(st, 200)
        sid = hdrs["mcp-session-id"]
        self.assertIn("result", init_res)

        st, _, list_res = self._mcp_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, sid=sid)
        self.assertEqual(st, 200)
        tools = list_res["result"]["tools"]
        self.assertEqual(len(tools), 32)
        tools_by_name = {t["name"]: t for t in tools}
        self.assertIn("min_free_vram_gb", tools_by_name["monitor_snapshot"]["inputSchema"]["properties"])
        self.assertIn("min_free_vram_gb", tools_by_name["slurm_capabilities"]["inputSchema"]["properties"])

        # 2. MCP monitor_snapshot with min_free_vram_gb=30
        st, _, snap_call = self._mcp_rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "monitor_snapshot", "arguments": {"min_free_vram_gb": 30}},
            },
            sid=sid,
        )
        self.assertEqual(st, 200)
        self.assertFalse(snap_call["result"]["isError"])
        snap_payload = json.loads(snap_call["result"]["content"][0]["text"])
        self.assertEqual([n["id"] for n in snap_payload["nodes"]], ["node-flagship"])
        self.assertEqual(snap_payload["filter"], {"minFreeVramGb": 30.0})

        # 3. MCP slurm_capabilities with min_free_vram_gb=30
        st, _, caps_call = self._mcp_rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "slurm_capabilities", "arguments": {"min_free_vram_gb": 30}},
            },
            sid=sid,
        )
        self.assertEqual(st, 200)
        self.assertFalse(caps_call["result"]["isError"])
        caps_payload = json.loads(caps_call["result"]["content"][0]["text"])
        self.assertEqual([n["name"] for n in caps_payload["nodes"]], ["node-flagship"])
        self.assertTrue(len(caps_payload["excludedByFreeVram"]) >= 2)

        # 4. MCP invalid min_free_vram_gb -> JSON-RPC -32602
        st, _, bad_call = self._mcp_rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "monitor_snapshot", "arguments": {"min_free_vram_gb": -1}},
            },
            sid=sid,
        )
        self.assertEqual(st, 200)
        self.assertEqual(bad_call["error"]["code"], -32602)

        # 5. Dynamic SKILL.md uses direct technical terms (no metaphors) and documents pmon SM/MEM policy
        st_sk, sk_json = self._get_json("/api/ai/skill", {"format": "json"})
        self.assertEqual(st_sk, 200)
        md = sk_json["markdown"]
        self.assertIn("min_free_vram_gb", md)
        self.assertIn("external_light", md)
        self.assertIn("pmon", md)
        self.assertNotIn("水位", md)
        self.assertNotIn("watermark", md.lower())

        # 6. HubClient real HTTP calls with min_free_vram_gb
        client = HubClient(base_url=self.base_url)
        c_snap = client.monitor_snapshot(min_free_vram_gb=30)
        self.assertEqual([n["id"] for n in c_snap["nodes"]], ["node-flagship"])
        c_caps = client.slurm_capabilities(min_free_vram_gb=30)
        self.assertEqual([n["name"] for n in c_caps["nodes"]], ["node-flagship"])

    def test_kernel_config_propagates_custom_external_threshold(self) -> None:
        custom_kernel = create_hub_kernel(
            mock_mode=True,
            monitoring_mode="always",
            sqlite_path=":memory:",
            config_dict={
                "plugins": {
                    "modules": {
                        "jobs": {
                            "externalFreeMemMiB": 8192,
                            "externalFreeMemPct": 60,
                            "externalMaxUtil": 10,
                        }
                    }
                }
            },
        )
        try:
            snap = custom_kernel.store.build_snapshot()
            self.assertEqual(
                snap["externalThreshold"],
                {
                    "freeMemMiB": 8192.0,
                    "freeMemPct": 60.0,
                    "maxSmPct": 10.0,
                    "maxMemPct": 5.0,
                    "maxUtil": 10.0,
                },
            )
        finally:
            custom_kernel.stop()


if __name__ == "__main__":
    unittest.main()
