"""Canonical data models for event-driven transparent GPU borrowing & preemption."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
from typing import Any, Mapping
import yaml


class GpuPreemptState(str, Enum):
    """Per-GPU preemption lifecycle state."""

    IDLE_FREE = "IDLE_FREE"
    OWNER_ACTIVE = "OWNER_ACTIVE"
    BORROWED_FROM_FREE = "BORROWED_FROM_FREE"
    BORROWED_FROM_OWNER = "BORROWED_FROM_OWNER"
    RECLAIMING = "RECLAIMING"
    DISABLED = "DISABLED"


class BorrowJobState(str, Enum):
    """Borrowable job lifecycle state."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    FROZEN = "FROZEN"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_BORROW_STATES = frozenset(
    {BorrowJobState.COMPLETED, BorrowJobState.FAILED, BorrowJobState.CANCELLED}
)


@dataclass
class PreemptConfig:
    """Configuration for the per-node `rexp-preemptd` daemon."""

    node_id: str = ""
    slurm_node: str = ""
    enabled_gpus: list[int] | None = None
    excluded_gpus: list[int] = field(default_factory=list)
    poll_interval_s: float = 2.0
    min_idle_s: float = 60.0
    idle_util_threshold: float = 5.0
    swap_amortization_factor: float = 4.0
    reclaim_cooldown_s: float = 30.0
    mem_reserve_mib: int = 8192
    mem_multiplier: float = 1.5
    lock_timeout_ms: int = 5000
    cuda_checkpoint_bin: str = "/usr/local/bin/cuda-checkpoint"
    gate_lib_path: str = "/usr/local/lib/rexp/librexp_gpu_gate.so"
    gpu_probe_bin: str = "nvidia-smi"
    runtime_dir: str = "/run/rexp-preempt"
    state_db_path: str = "/var/lib/rexp-preempt/state.db"
    borrow_log_dir: str = "/var/log/rexp-preempt"
    use_systemd_scope: bool = True
    meminfo_path: str = "/proc/meminfo"
    gate_socket: str | None = None
    control_socket: str | None = None
    default_borrow_user: str = ""
    allow_root_borrow: bool = False
    slurm_to_physical_gpu: dict[int, int] = field(default_factory=dict)
    skip_gate_maps_check: bool = False
    external_confirm_ticks: int = 2

    @property
    def gate_socket_path(self) -> Path:
        if self.gate_socket:
            return Path(self.gate_socket)
        return Path(self.runtime_dir) / "gate.sock"

    @property
    def control_socket_path(self) -> Path:
        if self.control_socket:
            return Path(self.control_socket)
        return Path(self.runtime_dir) / "control.sock"

    @property
    def shm_dir(self) -> Path:
        return Path(self.runtime_dir) / "shm"

    def resolve_physical_gpu(self, gpu_index: int) -> int:
        return int(self.slurm_to_physical_gpu.get(int(gpu_index), int(gpu_index)))

    def is_gpu_allowed(self, gpu_index: int) -> bool:
        if gpu_index in self.excluded_gpus:
            return False
        if self.enabled_gpus is not None and gpu_index not in self.enabled_gpus:
            return False
        return True

    def resolve_borrow_gpu(self, gpu_index: int) -> int | None:
        """Resolve a physical or Slurm-mapped GPU index to an allowed physical GPU index."""
        raw = int(gpu_index)
        if self.is_gpu_allowed(raw):
            return raw
        if raw in self.slurm_to_physical_gpu:
            phys = int(self.slurm_to_physical_gpu[raw])
            if self.is_gpu_allowed(phys):
                return phys
        return None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PreemptConfig":
        enabled_raw = raw.get("enabled_gpus", raw.get("enabledGpus"))
        enabled_gpus: list[int] | None = None
        if isinstance(enabled_raw, (list, tuple)):
            enabled_gpus = [int(i) for i in enabled_raw if not isinstance(i, bool)]

        excl_raw = raw.get("excluded_gpus", raw.get("excludedGpus")) or []
        excluded_gpus = [int(i) for i in excl_raw if not isinstance(i, bool)]

        s2p_raw = raw.get("slurm_to_physical_gpu", raw.get("slurmToPhysicalGpu")) or {}
        slurm_to_phys: dict[int, int] = {}
        if isinstance(s2p_raw, Mapping):
            for k, v in s2p_raw.items():
                if not isinstance(k, bool) and not isinstance(v, bool):
                    slurm_to_phys[int(k)] = int(v)

        return cls(
            node_id=str(raw.get("node_id", raw.get("nodeId", "")) or ""),
            slurm_node=str(raw.get("slurm_node", raw.get("slurmNode", "")) or ""),
            enabled_gpus=enabled_gpus,
            excluded_gpus=excluded_gpus,
            poll_interval_s=max(0.1, float(raw.get("poll_interval_s", raw.get("pollIntervalSec", 2.0)))),
            min_idle_s=max(1.0, float(raw.get("min_idle_s", raw.get("minIdleSec", 60.0)))),
            idle_util_threshold=max(0.0, float(raw.get("idle_util_threshold", raw.get("idleUtilThreshold", 5.0)))),
            swap_amortization_factor=max(
                1.0, float(raw.get("swap_amortization_factor", raw.get("swapAmortizationFactor", 4.0)))
            ),
            reclaim_cooldown_s=max(
                0.0, float(raw.get("reclaim_cooldown_s", raw.get("reclaimCooldownSec", 30.0)))
            ),
            mem_reserve_mib=max(0, int(raw.get("mem_reserve_mib", raw.get("memReserveMiB", 8192)))),
            mem_multiplier=max(1.0, float(raw.get("mem_multiplier", raw.get("memMultiplier", 1.5)))),
            lock_timeout_ms=max(500, int(raw.get("lock_timeout_ms", raw.get("lockTimeoutMs", 5000)))),
            cuda_checkpoint_bin=str(
                raw.get("cuda_checkpoint_bin", raw.get("cudaCheckpointBin", "/usr/local/bin/cuda-checkpoint"))
            ),
            gate_lib_path=str(
                raw.get("gate_lib_path", raw.get("gateLibPath", "/usr/local/lib/rexp/librexp_gpu_gate.so"))
            ),
            gpu_probe_bin=str(raw.get("gpu_probe_bin", raw.get("gpuProbeBin", "nvidia-smi"))),
            runtime_dir=str(raw.get("runtime_dir", raw.get("runtimeDir", "/run/rexp-preempt"))),
            state_db_path=str(raw.get("state_db_path", raw.get("stateDbPath", "/var/lib/rexp-preempt/state.db"))),
            borrow_log_dir=str(raw.get("borrow_log_dir", raw.get("borrowLogDir", "/var/log/rexp-preempt"))),
            use_systemd_scope=bool(raw.get("use_systemd_scope", raw.get("useSystemdScope", True))),
            meminfo_path=str(raw.get("meminfo_path", raw.get("meminfoPath", "/proc/meminfo"))),
            gate_socket=raw.get("gate_socket", raw.get("gateSocket")),
            control_socket=raw.get("control_socket", raw.get("controlSocket")),
            default_borrow_user=str(
                raw.get("default_borrow_user", raw.get("defaultBorrowUser", "")) or ""
            ).strip(),
            allow_root_borrow=bool(raw.get("allow_root_borrow", raw.get("allowRootBorrow", False))),
            slurm_to_physical_gpu=slurm_to_phys,
            skip_gate_maps_check=bool(raw.get("skip_gate_maps_check", raw.get("skipGateMapsCheck", False))),
            external_confirm_ticks=max(
                1,
                int(raw.get("external_confirm_ticks", raw.get("externalConfirmTicks", 2))),
            ),
        )

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> "PreemptConfig":
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Preempt config file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, Mapping):
            raise ValueError(f"Preempt config root must be a mapping: {p}")
        return cls.from_dict(data)


@dataclass
class OwnerRecord:
    """Registered Slurm/gate-enrolled owner occupying a GPU."""

    gpu_index: int
    job_id: str
    uid: int
    pid: int | None = None
    pgid: int | None = None
    pid_starttime_ticks: int | None = None
    gpu_count: int = 1
    lending_eligible: bool = True
    shm_path: str = ""
    generation: int = 1
    lent: bool = False
    checkpointed: bool = False
    vram_mib: int = 0
    unsupported_flags: set[str] = field(default_factory=set)
    registered_at_ms: int = 0

    def is_lending_eligible(self) -> tuple[bool, str | None]:
        if self.gpu_count != 1:
            return False, f"multi_gpu_job(gpus={self.gpu_count})"
        if not self.lending_eligible:
            return False, "reserved_owner_only"
        if self.unsupported_flags:
            flags = ",".join(sorted(self.unsupported_flags))
            return False, f"unsupported_api:{flags}"
        if not self.shm_path or not os.path.isfile(self.shm_path):
            return False, "gate_shm_missing"
        return True, None


@dataclass
class BorrowJobRecord:
    """Persistent borrowable job record managed by `rexp-preemptd`."""

    borrow_id: str
    name: str
    node: str
    gpu_index: int | None
    state: BorrowJobState
    command: str
    workdir: str = ""
    log_path: str = ""
    user: str = ""
    auto_requeue: bool = True
    env: dict[str, str] = field(default_factory=dict)
    pid: int | None = None
    pgid: int | None = None
    pid_starttime_ticks: int | None = None
    cuda_pids: list[int] = field(default_factory=list)
    cuda_pid_starttimes: dict[int, int] = field(default_factory=dict)
    shm_path: str = ""
    scope_unit: str = ""
    boot_id: str = ""
    freeze_count: int = 0
    ever_restored: bool = False
    last_reclaim_ms: int | None = None
    last_error: str | None = None
    created_at_ms: int = 0
    started_at_ms: int | None = None
    updated_at_ms: int = 0
    finished_at_ms: int | None = None

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "borrowId": self.borrow_id,
            "name": self.name,
            "node": self.node,
            "gpuIndex": self.gpu_index,
            "state": self.state.value,
            "command": self.command,
            "workdir": self.workdir,
            "logPath": self.log_path,
            "user": self.user,
            "autoRequeue": bool(self.auto_requeue),
            "pid": self.pid,
            "cudaPids": list(self.cuda_pids),
            "freezeCount": int(self.freeze_count),
            "everRestored": bool(self.ever_restored),
            "lastReclaimMs": self.last_reclaim_ms,
            "lastError": self.last_error,
            "createdAt": self.created_at_ms,
            "startedAt": self.started_at_ms,
            "updatedAt": self.updated_at_ms,
            "finishedAt": self.finished_at_ms,
        }


@dataclass
class PreemptEvent:
    """Audit event emitted for lending, reclaim, resume, cancel, or unsupported API detection."""

    ts: int
    node: str
    gpu_index: int | None
    event: str
    trigger: str
    duration_ms: int | None = None
    borrow_id: str | None = None
    owner_job_id: str | None = None
    detail: str = ""

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "node": self.node,
            "gpuIndex": self.gpu_index,
            "event": self.event,
            "trigger": self.trigger,
            "durationMs": self.duration_ms,
            "borrowId": self.borrow_id,
            "ownerJobId": self.owner_job_id,
            "detail": self.detail,
        }
