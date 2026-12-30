"""4-node heterogeneous Mock Provider for CI Playwright visual QA and offline UI dev.

Simulates:
1. `node-flagship` (Zone A): 2x RTX 4090 + 2x RTX 5090, Slurm running job + 30min+ stalled zombie GPU
2. `node-main` (Zone A): 8x RTX 3090 NVLink, Slurm 4-GPU job + external non-Slurm process triggering single-GPU Drain
3. `node-mixed-a` (Zone A): GPU 0 V100 16G permanently excluded (`hardware_fault`), GPU 1 RTX 4080S 32G P8 Gen1 idle power-saving
4. `node-win-b` (Zone B): Win11 RTX 3090 workstation
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any

from rexp.hub.kernel.contracts import parse_strict_int, validate_slurm_ident
from rexp.hub.kernel.ssh_runner import validate_ssh_host, validate_ssh_jump_host, validate_ssh_user
from rexp.hub.plugins.collectors.health_probe import parse_gpu_health_output
from rexp.hub.plugins.providers.scnet import (
    BW1000_MIN_PPN,
    _HPC_WALLTIME_RE,
    _is_bw1000_target,
    _validate_efile_path,
    _validate_hpc_ident,
)
from rexp.hub.slurm_cloud import (
    CloudSlurmConflictError,
    DEFAULT_CLOUD_PARTITION,
    _ACTIVE_SLURM_JOB_STATES,
    infer_slurm_gpu_type,
    sanitize_cloud_node_name,
    validate_cloud_instance_id,
    validate_cloud_provider,
    validate_slurm_gpu_type,
    validate_ssh_identity_path,
)

_MOCK_NODE_IDS = ("node-flagship", "node-main", "node-mixed-a", "node-win-b")
_MOCK_SCNET_CLUSTER_ID = "mock-bw1000"
_MOCK_SCNET_CLUSTER_NAME = "Mock BW1000 Supercomputing Center"
_MOCK_SCNET_JM_ID = "mock-slurm-01"
_MOCK_SCNET_USER = "demo_user"
_MOCK_SCNET_HOME = f"/public/home/{_MOCK_SCNET_USER}"


class MockProvider:
    id = "mock"
    name = "Mock Heterogeneous Fleet Simulator"
    version = "0.2.0"
    description = "模拟 4 节点异构算力（Zone A/B、坏卡屏蔽、4080S P8 节能、30min 僵尸卡、野进程单卡 Drain、模拟云实例）。"
    capabilities = {
        "listInstances": True,
        "telemetryGpu": True,
        "telemetryCpu": True,
        "healthCheck": True,
        "market": False,
        "billing": False,
        "create": False,
        "power": False,
        "release": False,
        "nonGpu": False,
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._tick = 0
        self._ctx: Any = None
        self._slurm_attachments: dict[tuple[str, str], dict[str, Any]] = {}
        self._slurm_next_port = 16818
        self._slurm_node_ids: set[str] = set()
        self._scnet_next_job_id = 900103
        self._scnet_jobs: list[dict[str, Any]] = [
            {
                "jobId": "900101",
                "name": "bw1000-sft-demo",
                "queue": "kshdnormal",
                "state": "RUNNING",
                "user": _MOCK_SCNET_USER,
                "nodes": 1,
                "ppn": 16,
                "dcu": 4,
                "workDir": f"{_MOCK_SCNET_HOME}/work/bw1000-sft",
                "submitTime": "2026-04-01 09:00:00",
                "startTime": "2026-04-01 09:01:12",
                "endTime": None,
                "clusterId": _MOCK_SCNET_CLUSTER_ID,
                "jobManagerId": _MOCK_SCNET_JM_ID,
            },
            {
                "jobId": "900102",
                "name": "bw1000-eval-demo",
                "queue": "kshddebug",
                "state": "PENDING",
                "user": _MOCK_SCNET_USER,
                "nodes": 1,
                "ppn": 15,
                "dcu": 1,
                "workDir": f"{_MOCK_SCNET_HOME}/work/bw1000-eval",
                "submitTime": "2026-04-01 09:15:00",
                "startTime": None,
                "endTime": None,
                "clusterId": _MOCK_SCNET_CLUSTER_ID,
                "jobManagerId": _MOCK_SCNET_JM_ID,
            },
        ]
        self._scnet_dirs: dict[str, list[dict[str, Any]]] = {
            _MOCK_SCNET_HOME: [
                {
                    "name": "work",
                    "path": f"{_MOCK_SCNET_HOME}/work",
                    "isDir": True,
                    "size": 4096,
                    "lastModifiedTime": "2026-04-01 08:30:00",
                    "permission": "drwxr-xr-x",
                    "owner": _MOCK_SCNET_USER,
                },
                {
                    "name": "datasets",
                    "path": f"{_MOCK_SCNET_HOME}/datasets",
                    "isDir": True,
                    "size": 4096,
                    "lastModifiedTime": "2026-03-28 14:20:00",
                    "permission": "drwxr-xr-x",
                    "owner": _MOCK_SCNET_USER,
                },
                {
                    "name": "run_bw1000.sh",
                    "path": f"{_MOCK_SCNET_HOME}/run_bw1000.sh",
                    "isDir": False,
                    "size": 2048,
                    "lastModifiedTime": "2026-04-01 08:55:00",
                    "permission": "-rwxr-xr-x",
                    "owner": _MOCK_SCNET_USER,
                },
            ],
            f"{_MOCK_SCNET_HOME}/work": [
                {
                    "name": "bw1000-sft",
                    "path": f"{_MOCK_SCNET_HOME}/work/bw1000-sft",
                    "isDir": True,
                    "size": 4096,
                    "lastModifiedTime": "2026-04-01 09:00:00",
                    "permission": "drwxr-xr-x",
                    "owner": _MOCK_SCNET_USER,
                },
                {
                    "name": "bw1000-eval",
                    "path": f"{_MOCK_SCNET_HOME}/work/bw1000-eval",
                    "isDir": True,
                    "size": 4096,
                    "lastModifiedTime": "2026-04-01 09:15:00",
                    "permission": "drwxr-xr-x",
                    "owner": _MOCK_SCNET_USER,
                },
            ],
            f"{_MOCK_SCNET_HOME}/datasets": [
                {
                    "name": "demo-eval.jsonl",
                    "path": f"{_MOCK_SCNET_HOME}/datasets/demo-eval.jsonl",
                    "isDir": False,
                    "size": 1048576,
                    "lastModifiedTime": "2026-03-28 14:20:00",
                    "permission": "-rw-r--r--",
                    "owner": _MOCK_SCNET_USER,
                },
            ],
            f"{_MOCK_SCNET_HOME}/work/bw1000-sft": [],
            f"{_MOCK_SCNET_HOME}/work/bw1000-eval": [],
        }

    def _register_nodes(self, ctx: Any) -> None:
        now = int(time.time() * 1000)
        mock_local_images = [
            {
                "name": "pytorch-25.01-py3.sqsh",
                "path": "/mnt/zone-shared/images/pytorch-25.01-py3.sqsh",
                "sizeBytes": 6442450944,
                "mtime": 1739500000,
            },
            {
                "name": "vllm-openai-latest.sqsh",
                "path": "/mnt/zone-shared/images/vllm-openai-latest.sqsh",
                "sizeBytes": 5153960755,
                "mtime": 1739600000,
            },
        ]
        mock_supported_ct = {
            "supported": True,
            "engine": "enroot+pyxis",
            "pyxis": True,
            "enroot": True,
            "enrootVersion": "4.2.1",
            "imageDirs": ["/mnt/zone-shared/images"],
            "localImages": mock_local_images,
        }
        mock_unsupported_ct = {
            "supported": False,
            "engine": None,
            "pyxis": False,
            "enroot": False,
            "enrootVersion": None,
            "imageDirs": [],
            "localImages": [],
        }
        defs = [
            {
                "id": "node-flagship",
                "provider": self.id,
                "name": "Zone-A / Flagship 2×4090 + 2×5090",
                "group": "Zone A / 主力算力",
                "region": "Zone A",
                "zone": "zone-a",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-flagship",
                "features": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "tags": ["Mock", "Zone-A", "Ada", "Blackwell"],
                "meta": {"containerRuntime": mock_supported_ct},
                "capabilities": self.capabilities,
            },
            {
                "id": "node-main",
                "provider": self.id,
                "name": "Zone-A / Main 8×3090 NVLink",
                "group": "Zone A / 主力算力",
                "region": "Zone A",
                "zone": "zone-a",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-main",
                "features": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "tags": ["Mock", "Zone-A", "NVLink", "8x3090"],
                "meta": {"containerRuntime": mock_supported_ct},
                "capabilities": self.capabilities,
            },
            {
                "id": "node-mixed-a",
                "provider": self.id,
                "name": "Zone-A / Mixed-A (4080S 32G + 屏蔽坏卡 V100)",
                "group": "Zone A / 混合节点",
                "region": "Zone A",
                "zone": "zone-a",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-mixed-a",
                "features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "excludedGpus": [0],
                "excludedGpuReasons": {"0": "hardware_fault"},
                "physicalToSlurmIndex": {"1": 0},
                "tags": ["Mock", "Zone-A", "4080S", "FaultExcluded"],
                "meta": {"containerRuntime": mock_supported_ct},
                "capabilities": self.capabilities,
            },
            {
                "id": "node-win-b",
                "provider": self.id,
                "name": "Zone-B / Win11 3090",
                "group": "Zone B / 工作站",
                "region": "Zone B",
                "zone": "zone-b",
                "os": "windows",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-win-b",
                "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "tags": ["Mock", "Zone-B", "Windows"],
                "meta": {"containerRuntime": mock_unsupported_ct},
                "capabilities": self.capabilities,
            },
        ]
        for d in defs:
            ctx.upsert_node(d)
            ctx.store.set_channel_status(d["id"], "gpu", {"state": "connected", "error": "", "at": now})
            ctx.store.set_channel_status(d["id"], "cpu", {"state": "connected", "error": "", "at": now})

        mixed_csv = "\n".join(
            [
                "0, GPU-MIXED-V100-FAULT, Tesla V100-SXM2-16GB, 00000000:83:00.0, 1, 3, 16, 16, 42, 32.0, 0, 0x0000000000000001, P8",
                "1, GPU-MIXED-4080S, NVIDIA GeForce RTX 4080 SUPER, 00000000:86:00.0, 1, 4, 16, 16, 36, 16.5, 0, 0x0000000000000001, P8",
            ]
        )
        ctx.store.update_health(
            "node-mixed-a",
            parse_gpu_health_output(
                mixed_csv,
                "",
                excluded_gpus=[0],
                excluded_gpu_reasons={"0": "hardware_fault"},
            ),
        )

        existing_reports = ctx.store.get_job_reports()
        seeds = {
            "101": {
                "progress": 62.5,
                "stage": "epoch 3/5",
                "message": "loss 1.284, 2.1 it/s",
                "metrics": {"loss": 1.284, "lr": 2e-05, "tokens_per_s": 18400},
            },
            "102": {
                "progress": 34.0,
                "stage": "eval 340/1000",
                "message": "fp8 accuracy holding within 0.4% of bf16",
                "metrics": {"acc": 0.712, "fp8_delta": -0.004},
            },
        }
        for job_id, report in seeds.items():
            if job_id not in existing_reports:
                ctx.store.save_job_report(job_id, report)
        if ctx.store.get_job_meta("102") is None:
            ctx.store.save_job_meta(
                "102",
                node="node-flagship",
                job_kind="command",
                user="bob",
                workdir="/srv/rexp/projects/fp8-eval",
                meta={
                    "container": {
                        "image": "nvcr.io/nvidia/pytorch:25.01-py3",
                        "mounts": ["/mnt/zone-shared:/mnt/zone-shared:ro"],
                        "workdir": "/workspace",
                        "writable": True,
                        "remapRoot": False,
                        "name": None,
                        "save": None,
                        "mountHome": True,
                    }
                },
            )

    @staticmethod
    def _scheduler_overlay(ctx: Any) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        getter = getattr(ctx, "get_scheduler", None)
        if getter is None:
            return {}, []
        try:
            sched = getter()
            if sched is None or not sched.is_available():
                return {}, []
            nodes_map = {str(n.get("name")): n for n in sched.list_nodes() if n.get("name")}
            jobs = list(sched.list_jobs())
            return nodes_map, jobs
        except Exception:
            return {}, []

    @staticmethod
    def _derive_slurm_owners(
        slurm_name: str,
        jobs: list[dict[str, Any]],
        *,
        external_owners: dict[str, dict[str, Any]],
        slurm_to_phys: dict[int, int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        owners = dict(external_owners)
        for job in jobs:
            if job.get("state") not in ("running", "preparing", "verifying"):
                continue
            job_nodes = job.get("nodeList") or ([job["nodes"]] if job.get("nodes") else [])
            if slurm_name not in job_nodes:
                continue
            by_node = job.get("allocatedGpuIndicesByNode") or {}
            idxs = by_node.get(slurm_name) if slurm_name in by_node else (job.get("allocatedGpuIndices") or [])
            for s_idx in idxs:
                phys_idx = slurm_to_phys.get(int(s_idx), int(s_idx)) if slurm_to_phys else int(s_idx)
                owners[str(phys_idx)] = {
                    "source": "slurm",
                    "jobId": str(job.get("jobId") or ""),
                    "jobName": str(job.get("name") or ""),
                    "user": str(job.get("user") or ""),
                }
        return owners

    @staticmethod
    def _overlay_state(
        overlay: dict[str, dict[str, Any]],
        slurm_name: str,
        *,
        state: list[str],
        drained: list[dict[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        snode = overlay.get(slurm_name)
        if not snode:
            return state, drained
        return list(snode.get("state") or state), [dict(d) for d in (snode.get("drainedGpus") or [])]

    def _emit_tick(self, ctx: Any) -> None:
        self._tick += 1
        tick = self._tick
        now = int(time.time() * 1000)
        overlay, jobs = self._scheduler_overlay(ctx)

        def wave(phase: float, base: float, amp: float) -> int:
            return max(0, min(100, round(base + math.sin((tick + phase) * 0.35) * amp)))

        # 1. Flagship: 2x4090 + 2x5090; GPU 1 is a 45-min stalled zombie GPU!
        stalled_since = now - 45 * 60 * 1000
        ctx.store.update_processes(
            "node-flagship",
            [
                {"gpuUuid": "GPU-FL-0", "pid": 20101, "name": "python3", "user": "bob", "usedMiB": 21600, "smPct": 91.0, "memPct": 68.0, "pmonType": "C"},
                {"gpuUuid": "GPU-FL-1", "pid": 20109, "name": "python3", "user": "dave", "usedMiB": 22400, "smPct": 0.0, "memPct": 0.0, "pmonType": "C"},
                {"gpuUuid": "GPU-FL-2", "pid": 20102, "name": "python3", "user": "bob", "usedMiB": 28400, "smPct": 95.0, "memPct": 72.0, "pmonType": "C"},
            ],
            now_ms=now,
            pmon_available=True,
        )
        ctx.store.update_gpus(
            "node-flagship",
            [
                {"index": 0, "uuid": "GPU-FL-0", "name": "RTX 4090", "util": wave(0, 91, 6), "memUsedMiB": 21600, "memTotalMiB": 24576, "powerW": 385, "powerLimitW": 450, "tempC": 72, "fanPct": 78, "clockGrMHz": 2520, "pstate": "P0", "pmonAvailable": True},
                {"index": 1, "uuid": "GPU-FL-1", "name": "RTX 4090", "util": 0, "memUsedMiB": 22400, "memTotalMiB": 24576, "powerW": 42, "powerLimitW": 450, "tempC": 44, "fanPct": 35, "clockGrMHz": 210, "pstate": "P8", "stalledSince": stalled_since, "pmonAvailable": True},
                {"index": 2, "uuid": "GPU-FL-2", "name": "RTX 5090", "util": wave(2, 95, 4), "memUsedMiB": 28400, "memTotalMiB": 32768, "powerW": 495, "powerLimitW": 575, "tempC": 74, "fanPct": 82, "clockGrMHz": 2610, "pstate": "P0", "pmonAvailable": True},
                {"index": 3, "uuid": "GPU-FL-3", "name": "RTX 5090", "util": 0, "memUsedMiB": 12, "memTotalMiB": 32768, "powerW": 22, "powerLimitW": 575, "tempC": 33, "fanPct": 30, "clockGrMHz": 210, "pstate": "P8", "pmonAvailable": True},
            ],
            now_ms=now,
        )
        ctx.store.update_cpu(
            "node-flagship",
            {"usedCores": 18.4, "cores": 64, "memUsedBytes": 124 * 1024**3, "memTotalBytes": 512 * 1024**3, "load1": "17.80", "isContainer": False},
            now_ms=now,
        )
        fl_state, fl_drained = self._overlay_state(overlay, "node-flagship", state=["MIXED"], drained=[])
        fl_owners = self._derive_slurm_owners(
            "node-flagship",
            jobs,
            external_owners={"1": {"source": "external", "user": "dave", "pids": [20109], "processName": "python3"}},
        )
        ctx.store.update_slurm_node_state(
            "node-flagship",
            slurm_state=fl_state,
            drained_gpus=fl_drained,
            gpu_owners=fl_owners,
            gpus_total=4,
        )

        # 2. Main: 8x RTX 3090 NVLink (GPU 5 heavy external -> drained; GPU 7 light external -> external_light, not drained)
        ctx.store.update_processes(
            "node-main",
            [
                {"gpuUuid": "GPU-M8-0", "pid": 10801, "name": "torchrun", "user": "alice", "usedMiB": 21400, "smPct": 89.0, "memPct": 64.0, "pmonType": "C"},
                {"gpuUuid": "GPU-M8-1", "pid": 10802, "name": "torchrun", "user": "alice", "usedMiB": 21200, "smPct": 89.0, "memPct": 64.0, "pmonType": "C"},
                {"gpuUuid": "GPU-M8-2", "pid": 10803, "name": "torchrun", "user": "alice", "usedMiB": 19600, "smPct": 89.0, "memPct": 64.0, "pmonType": "C"},
                {"gpuUuid": "GPU-M8-3", "pid": 10804, "name": "torchrun", "user": "alice", "usedMiB": 19400, "smPct": 89.0, "memPct": 64.0, "pmonType": "C"},
                {"gpuUuid": "GPU-M8-5", "pid": 18204, "name": "python3", "user": "alice", "usedMiB": 18200, "smPct": 88.0, "memPct": 62.0, "pmonType": "C"},
                {"gpuUuid": "GPU-M8-7", "pid": 18299, "name": "jupyter", "user": "carol", "usedMiB": 2048, "smPct": 0.0, "memPct": 0.0, "pmonType": "C"},
            ],
            now_ms=now,
            pmon_available=True,
        )
        main_gpus = []
        for i in range(8):
            busy = i in (0, 1, 2, 3, 5)
            light = i == 7
            main_gpus.append(
                {
                    "index": i,
                    "uuid": f"GPU-M8-{i}",
                    "name": "RTX 3090",
                    "util": wave(i, 89 if busy else 0, 7 if busy else 0),
                    "memUsedMiB": 20500 if busy else (2048 if light else 18),
                    "memTotalMiB": 24576,
                    "powerW": 328 if busy else (32 if light else 24),
                    "powerLimitW": 350,
                    "tempC": 74 if busy else (35 if light else 32),
                    "fanPct": 90 if busy else 45,
                    "clockGrMHz": 1695 if busy else 210,
                    "pstate": "P2" if busy else "P8",
                    "pmonAvailable": True,
                }
            )
        ctx.store.update_gpus("node-main", main_gpus, now_ms=now)
        ctx.store.update_cpu(
            "node-main",
            {"usedCores": 36.2, "cores": 128, "memUsedBytes": 168 * 1024**3, "memTotalBytes": 512 * 1024**3, "load1": "34.12", "isContainer": False},
            now_ms=now,
        )
        main_state, main_drained = self._overlay_state(
            overlay,
            "node-main",
            state=["MIXED", "DEGRADED"],
            drained=[{"index": 5, "tresName": "gres/gpu:rtx3090", "gpuType": "rtx3090", "reason": "external_process:alice_pid18204"}],
        )
        main_owners = self._derive_slurm_owners(
            "node-main",
            jobs,
            external_owners={
                "5": {"source": "external", "user": "alice", "pids": [18204], "processName": "python3"},
                "7": {
                    "source": "external_light",
                    "user": "carol",
                    "pids": [18299],
                    "processName": "jupyter",
                    "memUsedMiB": 2048,
                    "memFreeMiB": 22528,
                },
            },
        )
        ctx.store.update_slurm_node_state(
            "node-main",
            slurm_state=main_state,
            drained_gpus=main_drained,
            gpu_owners=main_owners,
            gpus_total=8,
        )

        # 3. node-mixed-a: GPU 0 broken V100 (excluded), GPU 1 RTX 4080 SUPER 32G
        ctx.store.update_processes(
            "node-mixed-a",
            [{"gpuUuid": "GPU-MIXED-4080S", "pid": 13138, "name": "python3", "user": "researcher", "usedMiB": 24100, "smPct": 82.0, "memPct": 58.0, "pmonType": "C"}],
            now_ms=now,
            pmon_available=True,
        )
        ctx.store.update_gpus(
            "node-mixed-a",
            [
                {"index": 0, "uuid": "GPU-MIXED-V100-FAULT", "name": "Tesla V100-SXM2-16GB", "util": 0, "memUsedMiB": 0, "memTotalMiB": 16384, "powerW": 32, "powerLimitW": 300, "tempC": 41, "fanPct": None, "clockGrMHz": 135, "pstate": "P8", "pmonAvailable": True},
                {"index": 1, "uuid": "GPU-MIXED-4080S", "name": "RTX 4080 SUPER", "util": wave(1, 82, 8), "memUsedMiB": 24100, "memTotalMiB": 32760, "powerW": 288, "powerLimitW": 320, "tempC": 68, "fanPct": 62, "clockGrMHz": 2550, "pstate": "P2", "pmonAvailable": True},
            ],
            now_ms=now,
        )
        ctx.store.update_cpu(
            "node-mixed-a",
            {"usedCores": 6.4, "cores": 32, "memUsedBytes": 92 * 1024**3, "memTotalBytes": 503 * 1024**3, "load1": "5.20", "isContainer": False},
            now_ms=now,
        )
        mixed_state, mixed_drained = self._overlay_state(
            overlay,
            "node-mixed-a",
            state=["IDLE", "DEGRADED"],
            drained=[{"index": 0, "tresName": "gres/gpu:rtx4080s", "gpuType": "rtx4080s", "reason": "external_process:researcher_pid13138"}],
        )
        mixed_owners = self._derive_slurm_owners(
            "node-mixed-a",
            jobs,
            external_owners={"1": {"source": "external", "user": "researcher", "pids": [13138], "processName": "python3"}},
            slurm_to_phys={0: 1},
        )
        ctx.store.update_slurm_node_state(
            "node-mixed-a",
            slurm_state=mixed_state,
            drained_gpus=mixed_drained,
            gpu_owners=mixed_owners,
            gpus_total=1,
        )

        # 4. Win11 Zone-B workstation: 1x RTX 3090 idle
        ctx.store.update_processes("node-win-b", [], now_ms=now, pmon_available=True)
        ctx.store.update_gpus(
            "node-win-b",
            [
                {"index": 0, "uuid": "GPU-WIN-0", "name": "RTX 3090", "util": 1, "memUsedMiB": 420, "memTotalMiB": 24576, "powerW": 26, "powerLimitW": 350, "tempC": 36, "fanPct": 32, "clockGrMHz": 210, "pstate": "P8", "pmonAvailable": True},
            ],
            now_ms=now,
        )
        ctx.store.update_cpu(
            "node-win-b",
            {"usedCores": 2.4, "cores": 24, "memUsedBytes": 16 * 1024**3, "memTotalBytes": 64 * 1024**3, "load1": "-", "isContainer": False},
            now_ms=now,
        )
        win_state, win_drained = self._overlay_state(overlay, "node-win-b", state=["IDLE"], drained=[])
        win_owners = self._derive_slurm_owners("node-win-b", jobs, external_owners={})
        ctx.store.update_slurm_node_state(
            "node-win-b",
            slurm_state=win_state,
            drained_gpus=win_drained,
            gpu_owners=win_owners,
            gpus_total=1,
        )

    def get_mock_cloud_instances(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "autodl-mock-4090d",
                "provider": "autodl",
                "name": "autodl-4090d-sft",
                "region": "westDC3",
                "status": "running",
                "gpuName": "RTX 4090D",
                "gpuCount": 1,
                "hourlyPrice": 2.38,
                "currency": "CNY",
                "ssh": {"host": "gateway.example.invalid", "port": 27395, "user": "root", "commandHint": "ssh -p 27395 root@gateway.example.invalid"},
                "mock": True,
            },
            {
                "id": "scnet-mock-bw1",
                "provider": "scnet",
                "name": "scnet-bw1-eval",
                "region": "cluster-01",
                "status": "Running",
                "gpuName": "BW-1 DCU",
                "gpuCount": 4,
                "hourlyPrice": 0.0,
                "currency": "CNY",
                "ssh": {"commandHint": "jupyter-terminal"},
                "mock": True,
            },
        ]

    def list_mock_slurm_attachments(self, *, include_detached: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            rows = [
                dict(rec)
                for rec in self._slurm_attachments.values()
                if include_detached or rec.get("status") != "detached"
            ]
        rows.sort(key=lambda r: int(r.get("updatedAtMs") or 0), reverse=True)
        return rows

    @staticmethod
    def _ensure_mock_node_no_active_jobs(ctx: Any, node_name: str, *, force: bool = False) -> None:
        if force or ctx is None:
            return
        _overlay, jobs = MockProvider._scheduler_overlay(ctx)
        active = []
        for job in jobs:
            st = str(job.get("state") or "").strip().lower()
            if st not in _ACTIVE_SLURM_JOB_STATES:
                continue
            nodes = set(str(n) for n in (job.get("nodeList") or []) if n)
            if job.get("batchHost"):
                nodes.add(str(job["batchHost"]))
            if job.get("nodes"):
                nodes.update(t.strip() for t in str(job["nodes"]).split(",") if t.strip())
            if node_name in nodes:
                active.append(
                    {
                        "jobId": str(job.get("jobId") or ""),
                        "name": str(job.get("name") or ""),
                        "user": str(job.get("user") or ""),
                        "state": st,
                    }
                )
        if active:
            raise CloudSlurmConflictError(
                f"Refusing to disrupt Slurm node {node_name!r} while {len(active)} active job(s) are running; "
                "pass force=true to override",
                code="NODE_HAS_ACTIVE_JOBS",
                http_status=409,
                details={"nodeName": node_name, "activeJobs": active},
            )

    def mock_slurm_attach(
        self,
        ctx: Any,
        provider: str,
        instance_id: str,
        *,
        node_name: str | None = None,
        partition: str | None = None,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        jump_host: str | None = None,
        ssh_key: str | None = None,
        ssh_host: str | None = None,
        ssh_port: int | None = None,
        ssh_user: str | None = None,
        allow_non_running: bool = False,
        allow_non_gpu: bool = False,
        force: bool = False,
        created_by: str = "admin",
    ) -> dict[str, Any]:
        clean_prov = validate_cloud_provider(provider)
        clean_id = validate_cloud_instance_id(instance_id)
        clean_node = sanitize_cloud_node_name(clean_prov, clean_id, custom_name=node_name)
        clean_part = validate_slurm_ident(partition or DEFAULT_CLOUD_PARTITION, label="partition")

        mock_inst = next(
            (i for i in self.get_mock_cloud_instances() if i["provider"] == clean_prov and i["id"] == clean_id),
            None,
        )
        if mock_inst is not None:
            inst_status = str(mock_inst.get("status") or "").strip().lower()
            if inst_status and inst_status != "running" and not allow_non_running:
                raise ValueError(
                    f"Cloud instance {clean_prov}/{clean_id} is not running (status={mock_inst.get('status')!r}); "
                    "pass allowNonRunning=true to override"
                )
            is_non_gpu = bool(mock_inst.get("nonGpuMode")) or str(mock_inst.get("startMode") or "").strip().lower() == "non_gpu"
            if is_non_gpu and not allow_non_gpu:
                raise ValueError(
                    f"Cloud instance {clean_prov}/{clean_id} is in non-GPU mode; pass allowNonGpu=true to override"
                )

        inst_ssh = (mock_inst or {}).get("ssh") or {}
        eff_host_raw = str(ssh_host or inst_ssh.get("host") or f"{clean_node}.example.invalid").strip()
        eff_host = validate_ssh_host(eff_host_raw, "host")
        eff_port = parse_strict_int(ssh_port if ssh_port is not None else inst_ssh.get("port", 22), "port", default=22)
        if not (1 <= eff_port <= 65535):
            raise ValueError(f"SSH port out of range (1..65535): {eff_port}")
        eff_user = validate_ssh_user(str(ssh_user or inst_ssh.get("user") or "root").strip() or "root", "user")
        eff_jump = validate_ssh_jump_host(str(jump_host).strip(), "jumpHost") if str(jump_host or "").strip() else ""
        if ssh_key is not None and str(ssh_key).strip():
            validate_ssh_identity_path(str(ssh_key).strip(), "sshKey")

        eff_gpu_name = str((mock_inst or {}).get("gpuName") or "RTX 4090D")
        eff_gpu_count = parse_strict_int(
            gpu_count if gpu_count is not None else (mock_inst or {}).get("gpuCount", 1),
            "gpuCount",
            default=1,
        )
        if eff_gpu_count < 0 or eff_gpu_count > 64:
            raise ValueError(f"gpuCount must be between 0 and 64, got {eff_gpu_count}")
        if gpu_type is not None and str(gpu_type).strip() != "":
            eff_gpu_type = validate_slurm_gpu_type(gpu_type)
        elif eff_gpu_count > 0:
            eff_gpu_type = infer_slurm_gpu_type(eff_gpu_name)
        else:
            eff_gpu_type = ""

        now = int(time.time() * 1000)
        key = (clean_prov, clean_id)
        with self._lock:
            prev_check = self._slurm_attachments.get(key)
            prev_active_node = (
                str(prev_check.get("nodeName") or "")
                if prev_check is not None and prev_check.get("status") in ("attached", "attaching")
                else ""
            )
        if prev_active_node:
            self._ensure_mock_node_no_active_jobs(ctx, prev_active_node, force=force)
        if clean_node != prev_active_node:
            self._ensure_mock_node_no_active_jobs(ctx, clean_node, force=force)

        old_node_to_remove: str | None = None
        with self._lock:
            for other_key, other_rec in self._slurm_attachments.items():
                if (
                    other_key != key
                    and other_rec.get("status") in ("attached", "attaching")
                    and other_rec.get("nodeName") == clean_node
                ):
                    raise ValueError(f"Node name {clean_node!r} is already attached in mock mode")
            prev = self._slurm_attachments.get(key)
            if prev is not None and prev.get("status") in ("attached", "attaching"):
                local_port = int(prev["localPort"])
                prev_node = str(prev.get("nodeName") or "")
                if prev_node and prev_node != clean_node:
                    old_node_to_remove = prev_node
                    self._slurm_node_ids.discard(prev_node)
            else:
                local_port = self._slurm_next_port
                self._slurm_next_port += 1

            record = {
                "provider": clean_prov,
                "instanceId": clean_id,
                "nodeName": clean_node,
                "partition": clean_part,
                "localPort": local_port,
                "sshHost": eff_host,
                "sshPort": eff_port,
                "sshUser": eff_user,
                "jumpHost": eff_jump,
                "gpuType": eff_gpu_type,
                "gpuCount": eff_gpu_count,
                "status": "attached",
                "tunnelPid": 40000 + (local_port % 1000),
                "externalTunnel": False,
                "attachedAtMs": now,
                "updatedAtMs": now,
                "lastError": "",
                "createdBy": str(created_by or "admin"),
                "mock": True,
            }
            self._slurm_attachments[key] = record
            self._slurm_node_ids.add(clean_node)

        if ctx is not None:
            if old_node_to_remove:
                try:
                    ctx.remove_node(old_node_to_remove)
                except Exception:
                    pass
            feats = [clean_part, "cloud", clean_prov]
            if eff_gpu_type:
                feats.append(eff_gpu_type)
            ctx.upsert_node(
                {
                    "id": clean_node,
                    "provider": self.id,
                    "name": clean_node,
                    "group": f"Cloud / {clean_prov.upper()}",
                    "region": str((mock_inst or {}).get("region") or clean_prov),
                    "zone": clean_part,
                    "status": "running",
                    "os": "linux",
                    "accelerator": "dcu" if eff_gpu_type == "bw1000" else ("nvidia" if eff_gpu_count > 0 else "none"),
                    "noGpu": eff_gpu_count <= 0,
                    "protected": False,
                    "ssh": {"host": eff_host, "port": eff_port, "user": eff_user, "commandHint": f"ssh {clean_node}"},
                    "slurmNode": clean_node,
                    "features": feats,
                    "tags": ["cloud", clean_prov, "slurm-attached", "mock"],
                    "capabilities": self.capabilities,
                }
            )
            ctx.store.update_processes(clean_node, [], now_ms=now, pmon_available=True)
            if eff_gpu_count > 0:
                vram_mib = 98304 if eff_gpu_type == "rtx_pro_6000" else (65536 if eff_gpu_type == "bw1000" else 24576)
                mock_gpus = [
                    {
                        "index": idx,
                        "uuid": f"GPU-MOCK-CLOUD-{clean_node}-{idx}",
                        "name": eff_gpu_name,
                        "util": 0,
                        "memUsedMiB": 0,
                        "memTotalMiB": vram_mib,
                        "powerW": 35,
                        "powerLimitW": 450,
                        "tempC": 38,
                        "fanPct": 30,
                        "clockGrMHz": 210,
                        "pstate": "P8",
                        "pmonAvailable": True,
                    }
                    for idx in range(eff_gpu_count)
                ]
                ctx.store.update_gpus(clean_node, mock_gpus, now_ms=now)
            ctx.store.update_cpu(
                clean_node,
                {"usedCores": 1.2, "cores": 16, "memUsedBytes": 6 * 1024**3, "memTotalBytes": 64 * 1024**3, "load1": "0.18", "isContainer": True},
                now_ms=now,
            )
            ctx.store.update_slurm_node_state(
                clean_node,
                slurm_state=["IDLE"],
                features=feats,
                drained_gpus=[],
                gpu_owners={},
                gpus_total=eff_gpu_count,
                slurm_zone=clean_part,
            )
        return {"ok": True, "mock": True, "attachment": dict(record)}

    def mock_slurm_adopt(
        self,
        ctx: Any,
        provider: str,
        instance_id: str,
        *,
        node_name: str,
        local_port: int,
        partition: str | None = None,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        jump_host: str | None = None,
        ssh_host: str | None = None,
        ssh_port: int | None = None,
        ssh_user: str | None = None,
        tunnel_pid: int | None = None,
        external_tunnel: bool = True,
        created_by: str = "admin",
    ) -> dict[str, Any]:
        clean_prov = validate_cloud_provider(provider)
        clean_id = validate_cloud_instance_id(instance_id)
        clean_node = sanitize_cloud_node_name(clean_prov, clean_id, custom_name=node_name)
        clean_part = validate_slurm_ident(partition or DEFAULT_CLOUD_PARTITION, label="partition")
        clean_lport = parse_strict_int(local_port, "localPort")
        if not (1 <= clean_lport <= 65535):
            raise ValueError(f"localPort out of range (1..65535): {clean_lport}")
        eff_host = validate_ssh_host(str(ssh_host).strip(), "host") if str(ssh_host or "").strip() else ""
        eff_port = parse_strict_int(ssh_port if ssh_port is not None else 22, "port", default=22)
        if not (1 <= eff_port <= 65535):
            raise ValueError(f"SSH port out of range (1..65535): {eff_port}")
        eff_user = validate_ssh_user(str(ssh_user or "root").strip() or "root", "user")
        eff_jump = validate_ssh_jump_host(str(jump_host).strip(), "jumpHost") if str(jump_host or "").strip() else ""
        eff_gpu_count = parse_strict_int(gpu_count if gpu_count is not None else 0, "gpuCount", default=0)
        eff_gpu_type = validate_slurm_gpu_type(gpu_type) if str(gpu_type or "").strip() else ""
        clean_pid = parse_strict_int(tunnel_pid, "tunnelPid") if tunnel_pid is not None else None
        if clean_pid is not None and clean_pid <= 1:
            raise ValueError(f"tunnelPid must be > 1, got {clean_pid}")

        now = int(time.time() * 1000)
        key = (clean_prov, clean_id)
        with self._lock:
            for other_key, other_rec in self._slurm_attachments.items():
                if (
                    other_key != key
                    and other_rec.get("status") in ("attached", "attaching")
                    and other_rec.get("nodeName") == clean_node
                ):
                    raise ValueError(f"Node name {clean_node!r} is already attached in mock mode")
            record = {
                "provider": clean_prov,
                "instanceId": clean_id,
                "nodeName": clean_node,
                "partition": clean_part,
                "localPort": clean_lport,
                "sshHost": eff_host,
                "sshPort": eff_port,
                "sshUser": eff_user,
                "jumpHost": eff_jump,
                "gpuType": eff_gpu_type,
                "gpuCount": eff_gpu_count,
                "status": "attached",
                "tunnelPid": clean_pid,
                "externalTunnel": bool(external_tunnel),
                "attachedAtMs": now,
                "updatedAtMs": now,
                "lastError": "",
                "createdBy": str(created_by or "admin"),
                "mock": True,
            }
            self._slurm_attachments[key] = record
            self._slurm_node_ids.add(clean_node)

        if ctx is not None and ctx.store.get_node(clean_node) is None:
            feats = [clean_part, "cloud", clean_prov, *([eff_gpu_type] if eff_gpu_type else [])]
            ctx.upsert_node(
                {
                    "id": clean_node,
                    "provider": self.id,
                    "name": clean_node,
                    "group": f"Cloud / {clean_prov.upper()}",
                    "region": clean_prov,
                    "zone": clean_part,
                    "status": "running",
                    "os": "linux",
                    "accelerator": "dcu" if eff_gpu_type == "bw1000" else ("nvidia" if eff_gpu_count > 0 else "none"),
                    "noGpu": eff_gpu_count <= 0,
                    "protected": False,
                    "ssh": {"alias": clean_node, "commandHint": f"ssh {clean_node}"},
                    "slurmNode": clean_node,
                    "features": feats,
                    "tags": ["cloud", clean_prov, "slurm-attached", "mock"],
                    "capabilities": self.capabilities,
                }
            )
        return {"ok": True, "mock": True, "adopted": True, "attachment": dict(record)}

    def mock_slurm_detach(self, ctx: Any, provider: str, instance_id: str, *, force: bool = False) -> dict[str, Any]:
        clean_prov = validate_cloud_provider(provider)
        clean_id = validate_cloud_instance_id(instance_id)
        key = (clean_prov, clean_id)
        now = int(time.time() * 1000)
        with self._lock:
            existing = self._slurm_attachments.get(key)
            if existing is None or existing.get("status") == "detached":
                raise KeyError(f"Mock cloud Slurm attachment not found: {clean_prov}/{clean_id}")
            node_name = str(existing["nodeName"])
        self._ensure_mock_node_no_active_jobs(ctx, node_name, force=force)
        with self._lock:
            existing = self._slurm_attachments.get(key)
            if existing is None or existing.get("status") == "detached":
                raise KeyError(f"Mock cloud Slurm attachment not found: {clean_prov}/{clean_id}")
            updated = dict(existing)
            updated["status"] = "detached"
            updated["tunnelPid"] = None
            updated["updatedAtMs"] = now
            self._slurm_attachments[key] = updated
            self._slurm_node_ids.discard(node_name)

        if ctx is not None:
            try:
                ctx.remove_node(node_name)
            except Exception:
                pass
        return {
            "ok": True,
            "mock": True,
            "provider": clean_prov,
            "instanceId": clean_id,
            "nodeName": node_name,
            "attachment": dict(updated),
            "cleaned": {"nodeRemoved": True, "slurmReloaded": True, "remoteCleaned": True},
        }

    def get_mock_scnet_hpc_clusters(self, *, cluster_id: str | None = None) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId") if cluster_id else None
        regions = [{"clusterId": _MOCK_SCNET_CLUSTER_ID, "clusterName": _MOCK_SCNET_CLUSTER_NAME}]
        all_clusters = [
            {
                "jobManagerId": _MOCK_SCNET_JM_ID,
                "name": "BW1000-Slurm-Cluster",
                "schedulerType": "SLURM",
                "clusterId": _MOCK_SCNET_CLUSTER_ID,
                "clusterName": _MOCK_SCNET_CLUSTER_NAME,
            }
        ]
        clusters = [c for c in all_clusters if cid is None or c["clusterId"] == cid]
        out: dict[str, Any] = {
            "configured": True,
            "mock": True,
            "provider": "scnet",
            "regions": regions,
            "clusters": clusters,
        }
        if cid is not None:
            out["clusterId"] = cid
        return out

    def get_mock_scnet_hpc_queues(
        self,
        *,
        cluster_id: str | None = None,
        job_manager_id: str | None = None,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId") if cluster_id else _MOCK_SCNET_CLUSTER_ID
        jm_id = _validate_hpc_ident(job_manager_id, "jobManagerId") if job_manager_id else _MOCK_SCNET_JM_ID
        return {
            "configured": True,
            "mock": True,
            "provider": "scnet",
            "clusterId": cid,
            "jobManagerId": jm_id,
            "username": _MOCK_SCNET_USER,
            "queues": [
                {
                    "name": "kshdnormal",
                    "freeNodes": 14,
                    "totalNodes": 64,
                    "maxCpus": 64,
                    "maxDcu": 4,
                    "maxWallTime": "72:00:00",
                },
                {
                    "name": "kshddebug",
                    "freeNodes": 4,
                    "totalNodes": 8,
                    "maxCpus": 32,
                    "maxDcu": 4,
                    "maxWallTime": "02:00:00",
                },
                {
                    "name": "xahdnormal",
                    "freeNodes": 20,
                    "totalNodes": 128,
                    "maxCpus": 64,
                    "maxDcu": 0,
                    "maxWallTime": "168:00:00",
                },
            ],
        }

    def get_mock_scnet_hpc_jobs(
        self,
        *,
        cluster_id: str | None = None,
        job_manager_id: str | None = None,
        limit: int = 50,
        job_id: str | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId") if cluster_id else _MOCK_SCNET_CLUSTER_ID
        jm_id = _validate_hpc_ident(job_manager_id, "jobManagerId") if job_manager_id else _MOCK_SCNET_JM_ID
        lim = max(1, min(200, int(limit)))
        jid_filter = _validate_hpc_ident(job_id, "jobId") if job_id else None
        state_filter = str(state or "").strip().upper()
        with self._lock:
            rows = [dict(j) for j in self._scnet_jobs]
        if jid_filter:
            rows = [j for j in rows if j["jobId"] == jid_filter]
        if state_filter:
            rows = [j for j in rows if str(j.get("state") or "").upper() == state_filter]
        return {
            "configured": True,
            "mock": True,
            "provider": "scnet",
            "clusterId": cid,
            "jobManagerId": jm_id,
            "total": len(rows),
            "jobs": rows[:lim],
        }

    def mock_scnet_submit_hpc_job(
        self,
        cluster_id: str,
        job_manager_id: str | None,
        *,
        queue: str,
        cmd: str,
        work_dir: str,
        job_name: str = "rexp-hpc-job",
        nnodes: int = 1,
        ppn: int | None = None,
        dcu: int = 1,
        wall_time: str = "02:00:00",
        stdout_path: str | None = None,
        stderr_path: str | None = None,
        accelerator_type: str | None = None,
        allow_low_ppn: bool = False,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId")
        jm_id = _validate_hpc_ident(job_manager_id, "jobManagerId") if job_manager_id else _MOCK_SCNET_JM_ID
        clean_queue = _validate_hpc_ident(queue, "queue")
        clean_name = _validate_hpc_ident(job_name, "jobName")
        clean_work_dir = _validate_efile_path(work_dir)
        clean_cmd = str(cmd or "").strip()
        if not clean_cmd:
            raise ValueError("cmd is required for SCNet HPC job submission")
        if isinstance(nnodes, bool) or int(nnodes) < 1:
            raise ValueError(f"nnodes must be a positive integer (got {nnodes!r})")
        if isinstance(dcu, bool) or int(dcu) < 0:
            raise ValueError(f"dcu must be a non-negative integer (got {dcu!r})")
        nnodes_i = int(nnodes)
        dcu_i = int(dcu)
        clean_wall_time = str(wall_time or "02:00:00").strip()
        if not _HPC_WALLTIME_RE.fullmatch(clean_wall_time):
            raise ValueError(f"Invalid wall_time format: {wall_time!r} (expected HH:MM:SS)")
        if stdout_path:
            _validate_efile_path(stdout_path)
        if stderr_path:
            _validate_efile_path(stderr_path)

        is_bw1000 = _is_bw1000_target(clean_queue, accelerator_type, dcu_i)
        if ppn is None:
            effective_ppn = BW1000_MIN_PPN if is_bw1000 else 4
        else:
            if isinstance(ppn, bool) or int(ppn) < 1:
                raise ValueError(f"ppn must be a positive integer (got {ppn!r})")
            effective_ppn = int(ppn)

        if is_bw1000 and effective_ppn < BW1000_MIN_PPN and not allow_low_ppn:
            raise ValueError(
                f"BW1000 HPC jobs require ppn >= {BW1000_MIN_PPN} to prevent 4-core cgroup OOM "
                f"(got ppn={effective_ppn}); pass allow_low_ppn=True to override explicitly"
            )

        with self._lock:
            jid = str(self._scnet_next_job_id)
            self._scnet_next_job_id += 1
            self._scnet_jobs.insert(
                0,
                {
                    "jobId": jid,
                    "name": clean_name,
                    "queue": clean_queue,
                    "state": "PENDING",
                    "user": _MOCK_SCNET_USER,
                    "nodes": nnodes_i,
                    "ppn": effective_ppn,
                    "dcu": dcu_i,
                    "workDir": clean_work_dir,
                    "submitTime": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                    "startTime": None,
                    "endTime": None,
                    "clusterId": cid,
                    "jobManagerId": jm_id,
                },
            )
        return {
            "configured": True,
            "mock": True,
            "ok": True,
            "provider": "scnet",
            "clusterId": cid,
            "jobManagerId": jm_id,
            "jobId": jid,
            "jobName": clean_name,
            "queue": clean_queue,
            "nnodes": nnodes_i,
            "ppn": effective_ppn,
            "dcu": dcu_i,
            "ppnGuardApplied": is_bw1000,
            "ppnGuardOverridden": bool(is_bw1000 and effective_ppn < BW1000_MIN_PPN),
        }

    def mock_scnet_cancel_hpc_job(
        self,
        cluster_id: str,
        job_manager_id: str | None,
        job_id: str,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId")
        jm_id = _validate_hpc_ident(job_manager_id, "jobManagerId") if job_manager_id else _MOCK_SCNET_JM_ID
        jid = _validate_hpc_ident(job_id, "jobId")
        with self._lock:
            for row in self._scnet_jobs:
                if row["jobId"] == jid:
                    row["state"] = "CANCELLED"
                    break
        return {
            "configured": True,
            "mock": True,
            "ok": True,
            "provider": "scnet",
            "clusterId": cid,
            "jobManagerId": jm_id,
            "jobId": jid,
        }

    def mock_scnet_efile_ls(
        self,
        *,
        cluster_id: str | None = None,
        path: str | None = None,
        start: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId") if cluster_id else _MOCK_SCNET_CLUSTER_ID
        target_path = _validate_efile_path(path if path else _MOCK_SCNET_HOME)
        st = max(0, int(start))
        lim = max(1, min(1000, int(limit)))
        with self._lock:
            entries = [dict(e) for e in self._scnet_dirs.get(target_path, [])]
        entries.sort(key=lambda e: (not bool(e.get("isDir")), str(e.get("name") or "")))
        return {
            "configured": True,
            "mock": True,
            "provider": "scnet",
            "clusterId": cid,
            "path": target_path,
            "total": len(entries),
            "entries": entries[st : st + lim],
        }

    def mock_scnet_efile_mkdir(
        self,
        *,
        cluster_id: str | None = None,
        path: str,
        create_parents: bool = True,
    ) -> dict[str, Any]:
        cid = _validate_hpc_ident(cluster_id, "clusterId") if cluster_id else _MOCK_SCNET_CLUSTER_ID
        clean_path = _validate_efile_path(path)
        now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        with self._lock:
            self._scnet_dirs.setdefault(clean_path, [])
            parts = [p for p in clean_path.split("/") if p]
            if create_parents and len(parts) > 1:
                acc = ""
                for seg in parts:
                    parent = acc or "/"
                    acc = f"{acc}/{seg}"
                    self._scnet_dirs.setdefault(acc, [])
                    parent_entries = self._scnet_dirs.setdefault(parent, [])
                    if not any(e.get("path") == acc for e in parent_entries):
                        parent_entries.append(
                            {
                                "name": seg,
                                "path": acc,
                                "isDir": True,
                                "size": 4096,
                                "lastModifiedTime": now_str,
                                "permission": "drwxr-xr-x",
                                "owner": _MOCK_SCNET_USER,
                            }
                        )
            elif parts:
                parent = "/" + "/".join(parts[:-1]) if len(parts) > 1 else "/"
                parent_entries = self._scnet_dirs.setdefault(parent, [])
                if not any(e.get("path") == clean_path for e in parent_entries):
                    parent_entries.append(
                        {
                            "name": parts[-1],
                            "path": clean_path,
                            "isDir": True,
                            "size": 4096,
                            "lastModifiedTime": now_str,
                            "permission": "drwxr-xr-x",
                            "owner": _MOCK_SCNET_USER,
                        }
                    )
        return {
            "configured": True,
            "mock": True,
            "ok": True,
            "provider": "scnet",
            "clusterId": cid,
            "path": clean_path,
            "createParents": bool(create_parents),
        }

    def on_monitoring_active(self, active: bool, ctx: Any) -> None:
        self._ctx = ctx
        if active:
            self._active_event.set()
            self._emit_tick(ctx)
        else:
            self._active_event.clear()

    def start(self, ctx: Any) -> None:
        with self._lock:
            self._ctx = ctx
            if self._thread is not None and self._thread.is_alive():
                self._register_nodes(ctx)
                self._emit_tick(ctx)
                return
            self._stop_event.clear()
            self._register_nodes(ctx)
            self._emit_tick(ctx)

            interval_s = max(0.2, float((ctx.get_plugin_config() or {}).get("intervalMs", 2000)) / 1000.0)

            def _loop() -> None:
                while not self._stop_event.is_set():
                    if not self._active_event.wait(timeout=0.5):
                        continue
                    if self._stop_event.wait(timeout=interval_s):
                        break
                    if self._active_event.is_set() and self._ctx is not None:
                        try:
                            self._emit_tick(self._ctx)
                        except Exception:
                            pass

            self._thread = threading.Thread(target=_loop, name="rexp-mock-provider", daemon=True)
            self._thread.start()

    def refresh(self, ctx: Any) -> None:
        self._ctx = ctx
        self._emit_tick(ctx)

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._active_event.clear()
            t = self._thread
            self._thread = None
            ctx = self._ctx
        if t and t.is_alive():
            t.join(timeout=2.0)
        if ctx is not None:
            with self._lock:
                extra_ids = list(self._slurm_node_ids)
                self._slurm_node_ids.clear()
            for nid in (*_MOCK_NODE_IDS, *extra_ids):
                try:
                    ctx.remove_node(nid)
                except Exception:
                    pass
