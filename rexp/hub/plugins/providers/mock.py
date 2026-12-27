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

from rexp.hub.plugins.collectors.health_probe import parse_gpu_health_output

_MOCK_NODE_IDS = ("node-flagship", "node-main", "node-mixed-a", "node-win-b")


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

    def _register_nodes(self, ctx: Any) -> None:
        now = int(time.time() * 1000)
        defs = [
            {
                "id": "node-flagship",
                "provider": self.id,
                "name": "Zone-A · Flagship 2×4090 + 2×5090",
                "group": "Zone A · 主力算力",
                "region": "Zone A",
                "zone": "zone-a",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-flagship",
                "features": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "tags": ["Mock", "Zone-A", "Ada", "Blackwell"],
                "capabilities": self.capabilities,
            },
            {
                "id": "node-main",
                "provider": self.id,
                "name": "Zone-A · Main 8×3090 NVLink",
                "group": "Zone A · 主力算力",
                "region": "Zone A",
                "zone": "zone-a",
                "os": "linux",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-main",
                "features": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "tags": ["Mock", "Zone-A", "NVLink", "8x3090"],
                "capabilities": self.capabilities,
            },
            {
                "id": "node-mixed-a",
                "provider": self.id,
                "name": "Zone-A · Mixed-A (4080S 32G + 屏蔽坏卡 V100)",
                "group": "Zone A · 混合节点",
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
                "capabilities": self.capabilities,
            },
            {
                "id": "node-win-b",
                "provider": self.id,
                "name": "Zone-B · Win11 3090",
                "group": "Zone B · 工作站",
                "region": "Zone B",
                "zone": "zone-b",
                "os": "windows",
                "accelerator": "nvidia",
                "ssh": None,
                "slurmNode": "node-win-b",
                "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "tags": ["Mock", "Zone-B", "Windows"],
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
                "message": "loss 1.284 · 2.1 it/s",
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
                {"gpuUuid": "GPU-FL-0", "pid": 20101, "name": "python3", "user": "bob", "usedMiB": 21600},
                {"gpuUuid": "GPU-FL-1", "pid": 20109, "name": "python3", "user": "dave", "usedMiB": 22400},
                {"gpuUuid": "GPU-FL-2", "pid": 20102, "name": "python3", "user": "bob", "usedMiB": 28400},
            ],
            now_ms=now,
        )
        ctx.store.update_gpus(
            "node-flagship",
            [
                {"index": 0, "uuid": "GPU-FL-0", "name": "RTX 4090", "util": wave(0, 91, 6), "memUsedMiB": 21600, "memTotalMiB": 24576, "powerW": 385, "powerLimitW": 450, "tempC": 72, "fanPct": 78, "clockGrMHz": 2520, "pstate": "P0"},
                {"index": 1, "uuid": "GPU-FL-1", "name": "RTX 4090", "util": 0, "memUsedMiB": 22400, "memTotalMiB": 24576, "powerW": 42, "powerLimitW": 450, "tempC": 44, "fanPct": 35, "clockGrMHz": 210, "pstate": "P8", "stalledSince": stalled_since},
                {"index": 2, "uuid": "GPU-FL-2", "name": "RTX 5090", "util": wave(2, 95, 4), "memUsedMiB": 28400, "memTotalMiB": 32768, "powerW": 495, "powerLimitW": 575, "tempC": 74, "fanPct": 82, "clockGrMHz": 2610, "pstate": "P0"},
                {"index": 3, "uuid": "GPU-FL-3", "name": "RTX 5090", "util": 0, "memUsedMiB": 12, "memTotalMiB": 32768, "powerW": 22, "powerLimitW": 575, "tempC": 33, "fanPct": 30, "clockGrMHz": 210, "pstate": "P8"},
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
                {"gpuUuid": "GPU-M8-0", "pid": 10801, "name": "torchrun", "user": "alice", "usedMiB": 21400},
                {"gpuUuid": "GPU-M8-1", "pid": 10802, "name": "torchrun", "user": "alice", "usedMiB": 21200},
                {"gpuUuid": "GPU-M8-2", "pid": 10803, "name": "torchrun", "user": "alice", "usedMiB": 19600},
                {"gpuUuid": "GPU-M8-3", "pid": 10804, "name": "torchrun", "user": "alice", "usedMiB": 19400},
                {"gpuUuid": "GPU-M8-5", "pid": 18204, "name": "python3", "user": "alice", "usedMiB": 18200},
                {"gpuUuid": "GPU-M8-7", "pid": 18299, "name": "jupyter", "user": "carol", "usedMiB": 2048},
            ],
            now_ms=now,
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
            [{"gpuUuid": "GPU-MIXED-4080S", "pid": 13138, "name": "python3", "user": "researcher", "usedMiB": 24100}],
            now_ms=now,
        )
        ctx.store.update_gpus(
            "node-mixed-a",
            [
                {"index": 0, "uuid": "GPU-MIXED-V100-FAULT", "name": "Tesla V100-SXM2-16GB", "util": 0, "memUsedMiB": 0, "memTotalMiB": 16384, "powerW": 32, "powerLimitW": 300, "tempC": 41, "fanPct": None, "clockGrMHz": 135, "pstate": "P8"},
                {"index": 1, "uuid": "GPU-MIXED-4080S", "name": "RTX 4080 SUPER", "util": wave(1, 82, 8), "memUsedMiB": 24100, "memTotalMiB": 32760, "powerW": 288, "powerLimitW": 320, "tempC": 68, "fanPct": 62, "clockGrMHz": 2550, "pstate": "P2"},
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
        ctx.store.update_processes("node-win-b", [], now_ms=now)
        ctx.store.update_gpus(
            "node-win-b",
            [
                {"index": 0, "uuid": "GPU-WIN-0", "name": "RTX 3090", "util": 1, "memUsedMiB": 420, "memTotalMiB": 24576, "powerW": 26, "powerLimitW": 350, "tempC": 36, "fanPct": 32, "clockGrMHz": 210, "pstate": "P8"},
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
            for nid in _MOCK_NODE_IDS:
                try:
                    ctx.remove_node(nid)
                except Exception:
                    pass
