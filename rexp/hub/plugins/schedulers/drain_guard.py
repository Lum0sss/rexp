"""Single-GPU Drain Guard for zero-disruption coexistence with external GPU processes.

Safety invariants:
1. Detects non-Slurm compute processes OR real compute/VRAM occupancy
   (`mem > busy_mem_mib`, non-exempt compute processes, or process-level `pmon`
   `smPct > busy_sm_pct` / `memPct > busy_mem_pct` — NEVER device-level `GPU-Util`
   or `POWER`) on a Slurm-managed GPU and automatically calls
   `scheduler.drain_gpu(node, slurm_idx, "external_process:<user>_pid<pid>")`.
2. When the external process exits (verified against fresh `gpuUpdatedAt` & `processesUpdatedAt`),
   automatically calls `scheduler.resume_gpu(...)` ONLY if the Drain reason starts with
   `external_process:`.
3. NEVER auto-resumes GPUs drained with `manual_exclude:` or `hardware_fault:`.
4. Works even in `on-demand` standby via lightweight one-shot `nvidia-smi` + `ps` + `pmon` probes.
5. Preserves 1-to-1 physical-to-Slurm mapping when `gres.conf` includes faulty GPUs
   (e.g. `v100_faulty` at idx 0 + healthy GPU at idx 1 -> `gpusTotal == 2`).
6. Applies a 2-tick post-Slurm release debounce so stale process readings right after a
   Slurm job exits do not falsely trigger `external_process:` drain.
"""
from __future__ import annotations

import logging
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import (
    ExternalThresholdPolicy,
    aggregate_process_compute_activity,
    compute_physical_to_slurm_index,
    evaluate_external_gpu_threshold,
    parse_external_threshold_policy,
    parse_finite_float,
)
from rexp.hub.plugins.collectors.nvidia_smi import (
    GPU_FIELDS,
    _NVML_ERROR_RE,
    _PMON_MARKER,
    _PS_MARKER,
    build_compute_apps_probe_cmd,
    parse_combined_compute_apps_and_pmon,
    parse_nvidia_smi_line,
)
from rexp.hub.plugins.schedulers.slurm import expand_slurm_hostlist

_LOG = logging.getLogger("rexp.hub.drain_guard")

EXTERNAL_PROCESS_PREFIX = "external_process:"
MANUAL_EXCLUDE_PREFIX = "manual_exclude:"
HARDWARE_FAULT_PREFIX = "hardware_fault:"
PROTECTED_DRAIN_PREFIXES = (MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)

# Windows WDDM desktop/browser processes that always appear in nvidia-smi with [N/A] VRAM
# (intentionally excludes `[insufficient permissions]`, which is checked separately for compute activity!)
_WIN_WDDM_DESKTOP_BASE_NAMES = frozenset({
    "dwm.exe",
    "csrss.exe",
    "logonui.exe",
    "explorer.exe",
    "taskmgr.exe",
    "wudfhost.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "shellhost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "tabtip.exe",
    "lockapp.exe",
    "applicationframehost.exe",
    "crossdeviceresume.exe",
    "systemsettings.exe",
    "windowsterminal.exe",
    "chrome.exe",
    "brave.exe",
    "msedge.exe",
    "msedgewebview2.exe",
    "code.exe",
    "awesun.exe",
    "twinkle tray.exe",
    "trafficmonitor.exe",
    "translucenttb.exe",
    "wiztree64.exe",
    "chatgpt.exe",
    "copilotapp.exe",
    "copilotapphost.exe",
})
_WIN_WDDM_BUSY_MEM_MIB = 4096.0


def _is_windows_wddm_gui_proc(proc: Mapping[str, Any]) -> bool:
    """Return True if a Windows WDDM process entry is benign desktop/GUI noise.

    Checks BOTH `fullName` (full Windows path from `parse_compute_apps_output`) and `name`:
    - Any process holding >500 MiB VRAM (`usedMiB` / `memMiB`) is NEVER ignored.
    - Explicit system/desktop/browser whitelist entries (excluding `[Insufficient Permissions]`)
      are exempt when `usedMiB <= 500`, even if Windows WDDM reports `C+G` transient rendering spikes.
    - `[Insufficient Permissions]` is ignored ONLY when both `usedMiB <= 500` AND `pmon` `smPct`/`memPct <= 5%`.
    - Unknown processes outside the desktop whitelist (e.g. `python.exe`, `ollama.exe`) are NEVER ignored.
    """
    raw_mem = proc.get("usedMiB")
    if raw_mem is None:
        raw_mem = proc.get("memMiB")
    mem = parse_finite_float(raw_mem)
    if mem is not None and mem > 500.0:
        return False

    raw_full = str(proc.get("fullName") or "").strip()
    raw_name = str(proc.get("name") or "").strip()
    full_path = raw_full or raw_name
    low_full = full_path.replace("/", "\\").lower()
    base = (raw_name or full_path).replace("\\", "/").rsplit("/", 1)[-1].lower()

    if (
        base in _WIN_WDDM_DESKTOP_BASE_NAMES
        or low_full.startswith("c:\\windows\\")
        or "\\windowsapps\\" in low_full
        or "\\systemapps\\" in low_full
    ):
        return True

    if base in ("", "[insufficient permissions]") or low_full == "[insufficient permissions]":
        sm = parse_finite_float(proc.get("smPct") if "smPct" in proc else proc.get("sm_pct"))
        dram = parse_finite_float(proc.get("memPct") if "memPct" in proc else proc.get("mem_pct"))
        if (sm is not None and sm > 5.0) or (dram is not None and dram > 5.0):
            return False
        return True

    return False
_STANDBY_CHANNEL_STATES = frozenset({"", "idle", "standby", "stopped", "paused", "missing"})

_SAFE_USER_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def is_protected_reason(reason: str | None) -> bool:
    """Return True if a Drain reason is protected (`manual_exclude:` or `hardware_fault:`)."""
    text = str(reason or "").strip().lower()
    return any(text.startswith(prefix) for prefix in PROTECTED_DRAIN_PREFIXES)


def is_external_managed_reason(reason: str | None) -> bool:
    """Return True if a Drain reason was created by Drain Guard (`external_process:`)."""
    text = str(reason or "").strip().lower()
    return text.startswith(EXTERNAL_PROCESS_PREFIX)


def _sanitize_user(user: str | None) -> str:
    cleaned = _SAFE_USER_RE.sub("_", str(user or "unknown").strip()).strip("_")
    return cleaned[:32] or "unknown"


def _is_pid_in_slurm_cgroup(pid: int) -> bool:
    """Return True if local `pid` is inside a Slurm job/step cgroup (`/proc/<pid>/cgroup`)."""
    if sys.platform != "linux" or pid <= 0:
        return False
    try:
        text = Path(f"/proc/{int(pid)}/cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return (
        "slurmstepd.scope" in text
        or "/slurm/uid_" in text
        or "/slurm/job_" in text
        or "slurmstepd" in text
    )


class SingleGpuDrainGuard:
    """Reconciles real-time GPU compute processes against Slurm single-GPU allocations."""

    def __init__(
        self,
        scheduler: Any,
        *,
        hardware_fault_gpus: Mapping[str, Sequence[int]] | None = None,
        physical_to_slurm_index: Mapping[str, Mapping[int, int]] | None = None,
        busy_mem_mib: float = 500.0,
        busy_util: float | None = None,
        busy_sm_pct: float = 5.0,
        busy_mem_pct: float = 5.0,
        external_threshold: ExternalThresholdPolicy | None = None,
        external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        ssh_runner: Any = None,
        post_slurm_debounce_ticks: int = 2,
        external_confirm_ticks: int = 1,
    ) -> None:
        _ = busy_util  # Deprecated; device-level GPU-Util is never used.
        self.scheduler = scheduler
        self.ssh_runner = ssh_runner
        self._init_faults: dict[str, set[int]] = {
            str(node): {int(i) for i in idxs}
            for node, idxs in (hardware_fault_gpus or {}).items()
        }
        self._init_phys_map: dict[str, dict[int, int]] = {
            str(node): {int(k): int(v) for k, v in mapping.items()}
            for node, mapping in (physical_to_slurm_index or {}).items()
        }
        self.hardware_fault_gpus: dict[str, set[int]] = {k: set(v) for k, v in self._init_faults.items()}
        self.physical_to_slurm_index: dict[str, dict[int, int]] = {k: dict(v) for k, v in self._init_phys_map.items()}
        self.busy_mem_mib = float(busy_mem_mib)
        self.busy_sm_pct = float(busy_sm_pct)
        self.busy_mem_pct = float(busy_mem_pct)
        self.external_threshold: ExternalThresholdPolicy = (
            external_threshold if external_threshold is not None else ExternalThresholdPolicy()
        )
        self.external_threshold_overrides: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (external_threshold_overrides or {}).items()
            if isinstance(v, Mapping)
        }
        self.post_slurm_debounce_ticks = max(1, int(post_slurm_debounce_ticks))
        self.external_confirm_ticks = max(1, int(external_confirm_ticks))
        self._last_slurm_alloc: dict[str, set[int]] = {}
        self._post_release_ticks: dict[tuple[str, int], int] = {}
        self._ext_confirm_ticks: dict[tuple[str, int], int] = {}
        self._state_lock = threading.RLock()
        self._sweep_lock = threading.RLock()

    def set_external_threshold(
        self,
        external_threshold: ExternalThresholdPolicy | None = None,
        external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Update the active external-process availability threshold and per-node overrides."""
        with self._state_lock:
            if external_threshold is not None:
                self.external_threshold = external_threshold
            if external_threshold_overrides is not None:
                self.external_threshold_overrides = {
                    str(k): dict(v)
                    for k, v in external_threshold_overrides.items()
                    if isinstance(v, Mapping)
                }

    def set_busy_thresholds(
        self,
        *,
        busy_mem_mib: float | None = None,
        busy_sm_pct: float | None = None,
        busy_mem_pct: float | None = None,
    ) -> None:
        """Update busy detection thresholds atomically under `_state_lock`."""
        with self._state_lock:
            if busy_mem_mib is not None:
                self.busy_mem_mib = max(0.0, float(busy_mem_mib))
            if busy_sm_pct is not None:
                self.busy_sm_pct = max(0.0, float(busy_sm_pct))
            if busy_mem_pct is not None:
                self.busy_mem_pct = max(0.0, float(busy_mem_pct))

    def _policy_for_node(self, node_name: str, *, node_id: str | None = None) -> ExternalThresholdPolicy:
        with self._state_lock:
            if not self.external_threshold_overrides:
                return self.external_threshold
            override_key = None
            if node_name in self.external_threshold_overrides:
                override_key = node_name
            elif node_id and node_id in self.external_threshold_overrides:
                override_key = node_id
            if override_key is None:
                return self.external_threshold
            base_cfg: dict[str, Any] = {
                "externalFreeMemMiB": self.external_threshold.free_mem_mib,
                "externalFreeMemPct": self.external_threshold.free_mem_pct,
                "externalMaxSmPct": self.external_threshold.max_sm_pct,
                "externalMaxMemPct": self.external_threshold.max_mem_pct,
                "externalThresholdOverrides": self.external_threshold_overrides,
            }
            return parse_external_threshold_policy(base_cfg, node_name=override_key)

    def _resolve_node_mapping(
        self,
        node_name: str,
        gpus: Sequence[Mapping[str, Any]],
        *,
        slurm_total_gpus: int | None = None,
    ) -> dict[int, int]:
        excluded = self.hardware_fault_gpus.get(node_name, set()) | {
            int(g["index"]) for g in gpus if g.get("excluded")
        }
        explicit = self.physical_to_slurm_index.get(node_name)
        phys_indices = [int(g["index"]) for g in gpus if "index" in g]
        return compute_physical_to_slurm_index(
            phys_indices,
            excluded,
            explicit,
            slurm_total_gpus=slurm_total_gpus,
        )

    def _collect_slurm_allocated_indices(
        self,
        node_name: str,
        slurm_node: Mapping[str, Any] | None,
        slurm_jobs: Sequence[Mapping[str, Any]],
    ) -> tuple[set[int], dict[int, dict[str, Any]]]:
        allocated: set[int] = set()
        owners: dict[int, dict[str, Any]] = {}
        if slurm_node:
            for idx in slurm_node.get("allocatedGpuIndices") or []:
                allocated.add(int(idx))

        for job in slurm_jobs:
            if job.get("state") not in ("running", "preparing", "verifying"):
                continue
            job_nodes = job.get("nodeList") if isinstance(job.get("nodeList"), list) else expand_slurm_hostlist(job.get("nodes"))
            if node_name not in job_nodes:
                continue
            by_node = job.get("allocatedGpuIndicesByNode")
            if isinstance(by_node, Mapping):
                node_indices = by_node.get(node_name) or []
            elif len(job_nodes) == 1:
                node_indices = job.get("allocatedGpuIndices") or []
            else:
                node_indices = []
            for idx in node_indices:
                i = int(idx)
                allocated.add(i)
                owners[i] = {
                    "source": "slurm",
                    "jobId": str(job.get("jobId") or ""),
                    "jobName": str(job.get("name") or ""),
                    "user": str(job.get("user") or ""),
                }
        return allocated, owners

    def _standby_probe_node(
        self,
        node: Mapping[str, Any],
        store: Any,
        *,
        now_ms: int,
    ) -> list[dict[str, Any]] | None:
        """One-shot lightweight `nvidia-smi` + `ps` probe when collectors are in standby."""
        ssh = node.get("ssh")
        if not self.ssh_runner or not ssh or node.get("noGpu") or node.get("accelerator") != "nvidia":
            return None
        is_windows = str(node.get("os") or "linux").lower() == "windows"
        gpu_cmd = f"nvidia-smi --query-gpu={GPU_FIELDS} --format=csv,noheader,nounits"
        gpu_res = self.ssh_runner.exec(ssh, gpu_cmd, timeout_s=10.0)
        if gpu_res.get("returncode") == -1:
            return None
        gpu_stdout = str(gpu_res.get("stdout") or "")
        excluded_gpus = list(node.get("excludedGpus") or [])
        excluded_reasons = dict(node.get("excludedGpuReasons") or {})
        gpus: list[dict[str, Any]] = []
        for raw_line in gpu_stdout.splitlines():
            parsed = parse_nvidia_smi_line(
                raw_line,
                excluded_gpus=excluded_gpus,
                excluded_gpu_reasons=excluded_reasons,
            )
            if not parsed:
                continue
            if "nvmlError" in parsed:
                return None
            gpus.append(parsed)
        if not gpus:
            return None

        # Only query healthy GPUs when excludedGpus is configured so broken cards are never poked
        healthy_idxs = sorted(int(g["index"]) for g in gpus if not g.get("excluded"))
        uuid_to_index = {
            str(g["uuid"]): int(g["index"])
            for g in gpus
            if g.get("uuid") and not g.get("excluded")
        }
        index_to_uuid = {idx_v: u for u, idx_v in uuid_to_index.items()}
        pmon_available = False
        if excluded_gpus and not healthy_idxs:
            procs: list[dict[str, Any]] = []
        else:
            target_indices = healthy_idxs if (excluded_gpus and healthy_idxs) else None
            proc_cmd = build_compute_apps_probe_cmd(target_indices, is_windows=is_windows)
            proc_res = self.ssh_runner.exec(ssh, proc_cmd, timeout_s=10.0)
            if proc_res.get("returncode") == -1:
                return None
            proc_out = str(proc_res.get("stdout") or "")
            if not is_windows and _PS_MARKER not in proc_out:
                return None
            procs, apps_rc, apps_part, _, pmon_available = parse_combined_compute_apps_and_pmon(
                proc_out,
                uuid_to_index=uuid_to_index,
                index_to_uuid=index_to_uuid,
            )
            if not procs:
                if is_windows:
                    if _NVML_ERROR_RE.search(apps_part):
                        return None
                    if _PMON_MARKER not in proc_out and not proc_res.get("ok"):
                        return None
                else:
                    if (apps_rc is not None and apps_rc != 0) or _NVML_ERROR_RE.search(apps_part):
                        return None

        node_id = str(node["id"])
        # Preserve node/store configured idle thresholds instead of resetting to 5/500 on standby probe!
        if hasattr(store, "get_idle_thresholds"):
            idle_util_th, idle_mem_th = store.get_idle_thresholds(node_id)
            store.update_processes(
                node_id,
                procs,
                idle_util_threshold=idle_util_th,
                idle_mem_mib_threshold=idle_mem_th,
                now_ms=now_ms,
                pmon_available=pmon_available,
            )
            store.update_gpus(
                node_id,
                gpus,
                idle_util_threshold=idle_util_th,
                idle_mem_mib_threshold=idle_mem_th,
                now_ms=now_ms,
            )
        else:
            store.update_processes(node_id, procs, now_ms=now_ms, pmon_available=pmon_available)
            store.update_gpus(node_id, gpus, now_ms=now_ms)
        if hasattr(store, "get_node_gpus"):
            return store.get_node_gpus(node_id, now_ms=now_ms)
        if hasattr(store, "get_node"):
            refreshed = store.get_node(node_id)
            if refreshed and isinstance(refreshed.get("gpus"), list):
                return list(refreshed["gpus"])
        return gpus

    def reconcile_node(
        self,
        node_name: str,
        *,
        gpus: Sequence[Mapping[str, Any]],
        slurm_nodes: Sequence[Mapping[str, Any]],
        slurm_jobs: Sequence[Mapping[str, Any]],
        node_os: str = "linux",
        exempt_pids: set[int] | None = None,
        node_id: str | None = None,
        is_local: bool = False,
    ) -> dict[str, Any]:
        """Reconcile one node's live GPUs against Slurm node/job state."""
        with self._state_lock:
            return self._reconcile_node_locked(
                node_name,
                gpus=gpus,
                slurm_nodes=slurm_nodes,
                slurm_jobs=slurm_jobs,
                node_os=node_os,
                exempt_pids=exempt_pids,
                node_id=node_id,
                is_local=is_local,
            )

    def _verify_live_slurm_before_drain(
        self,
        node_name: str,
        cache: dict[str, Any],
    ) -> dict[str, Any]:
        """Fetch live Slurm node/job state ONCE per reconcile_node call before draining (fail-closed)."""
        if "result" in cache:
            return cache["result"]
        try:
            fresh_nodes = self.scheduler.list_nodes()
            fresh_jobs = self.scheduler.list_jobs()
            fresh_snode = next((n for n in fresh_nodes if n.get("name") == node_name), None)
            fresh_alloc, fresh_owners = self._collect_slurm_allocated_indices(
                node_name, fresh_snode, fresh_jobs
            )
            fresh_drained_by_uuid: dict[str, dict[str, Any]] = {}
            fresh_drained_by_idx: dict[int, dict[str, Any]] = {}
            raw_drained = fresh_snode.get("drainedGpus") if isinstance(fresh_snode, Mapping) else None
            for d in raw_drained or []:
                if not isinstance(d, Mapping):
                    continue
                d_uuid = str(d.get("uuid") or "").strip()
                if d_uuid:
                    fresh_drained_by_uuid[d_uuid] = dict(d)
                raw_idx = d.get("index")
                if raw_idx is not None and not isinstance(raw_idx, bool):
                    try:
                        fresh_drained_by_idx[int(raw_idx)] = dict(d)
                    except (TypeError, ValueError):
                        pass
            res: dict[str, Any] = {
                "ok": True,
                "alloc": fresh_alloc,
                "owners": fresh_owners,
                "drained_by_uuid": fresh_drained_by_uuid,
                "drained_by_idx": fresh_drained_by_idx,
            }
        except Exception as exc:
            _LOG.warning("Pre-drain live Slurm recheck failed on %s (failing closed): %s", node_name, exc)
            res = {"ok": False, "error": str(exc)}
        cache["result"] = res
        return res

    def _reconcile_node_locked(
        self,
        node_name: str,
        *,
        gpus: Sequence[Mapping[str, Any]],
        slurm_nodes: Sequence[Mapping[str, Any]],
        slurm_jobs: Sequence[Mapping[str, Any]],
        node_os: str = "linux",
        exempt_pids: set[int] | None = None,
        node_id: str | None = None,
        is_local: bool = False,
    ) -> dict[str, Any]:
        slurm_node = next((n for n in slurm_nodes if n.get("name") == node_name), None)
        actions: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        gpu_owners: dict[str, dict[str, Any]] = {}

        if slurm_node is None:
            return {"node": node_name, "actions": actions, "skipped": skipped, "gpuOwners": gpu_owners}

        slurm_total_gpus = int(slurm_node.get("gpusTotal") or 0)
        phys_to_slurm = self._resolve_node_mapping(
            node_name,
            gpus,
            slurm_total_gpus=slurm_total_gpus if slurm_total_gpus > 0 else None,
        )
        slurm_alloc, slurm_owners = self._collect_slurm_allocated_indices(node_name, slurm_node, slurm_jobs)

        # Track GPUs that just left Slurm allocation for 2-tick post-release debounce
        prev_alloc = self._last_slurm_alloc.get(node_name, set())
        just_released = prev_alloc - slurm_alloc
        for rel_idx in just_released:
            self._post_release_ticks[(node_name, rel_idx)] = 0
        for still_alloc in slurm_alloc:
            self._post_release_ticks.pop((node_name, still_alloc), None)
        self._last_slurm_alloc[node_name] = set(slurm_alloc)

        drained_by_uuid: dict[str, dict[str, Any]] = {}
        drained_by_idx: dict[int, dict[str, Any]] = {}
        live_recheck_cache: dict[str, Any] = {}
        for d in slurm_node.get("drainedGpus") or []:
            if not isinstance(d, Mapping):
                continue
            d_uuid = str(d.get("uuid") or "").strip()
            if d_uuid:
                drained_by_uuid[d_uuid] = dict(d)
            raw_idx = d.get("index")
            if raw_idx is not None and not isinstance(raw_idx, bool):
                try:
                    drained_by_idx[int(raw_idx)] = dict(d)
                except (TypeError, ValueError):
                    pass

        for gpu in gpus:
            phys_idx = int(gpu["index"])
            if gpu.get("excluded") or phys_idx in self.hardware_fault_gpus.get(node_name, set()):
                skipped.append({"gpuIndex": phys_idx, "reason": "hardware_fault_static_exclusion"})
                continue

            slurm_idx = phys_to_slurm.get(phys_idx)
            if slurm_idx is None:
                skipped.append({"gpuIndex": phys_idx, "reason": "not_managed_by_slurm"})
                continue

            # Match drained_tres by UUID first; index fallback refuses mismatched non-empty UUIDs!
            gpu_uuid = str(gpu.get("uuid") or "").strip()
            drained_entry = None
            if gpu_uuid and gpu_uuid in drained_by_uuid:
                drained_entry = drained_by_uuid[gpu_uuid]
            elif slurm_idx in drained_by_idx:
                cand = drained_by_idx[slurm_idx]
                cand_uuid = str(cand.get("uuid") or "").strip()
                if not cand_uuid or not gpu_uuid or cand_uuid == gpu_uuid:
                    drained_entry = cand
            raw_drained_idx = drained_entry.get("index") if drained_entry is not None else None
            if raw_drained_idx is not None and not isinstance(raw_drained_idx, bool):
                try:
                    eff_slurm_idx = int(raw_drained_idx)
                except (TypeError, ValueError):
                    eff_slurm_idx = slurm_idx
            else:
                eff_slurm_idx = slurm_idx

            if slurm_idx in slurm_alloc or eff_slurm_idx in slurm_alloc:
                self._ext_confirm_ticks.pop((node_name, slurm_idx), None)
                owner = slurm_owners.get(slurm_idx) or slurm_owners.get(eff_slurm_idx)
                if owner:
                    gpu_owners[str(phys_idx)] = owner
                else:
                    gpu_owners[str(phys_idx)] = {"source": "slurm", "jobId": "", "user": ""}

                # Self-heal stale `external_process:` drains on Slurm-owned GPUs when no foreign process exists.
                # Protected drains (`hardware_fault:` / `manual_exclude:`) are NEVER touched.
                if drained_entry is not None:
                    cur_reason = str(drained_entry.get("reason") or "")
                    if is_external_managed_reason(cur_reason) and not is_protected_reason(cur_reason):
                        owner_user = str((owner or {}).get("user") or "").strip()
                        raw_procs = list(gpu.get("processes") or [])
                        is_windows_node = str(node_os or "").strip().lower() == "windows"
                        active_procs = (
                            [p for p in raw_procs if not _is_windows_wddm_gui_proc(p)]
                            if is_windows_node
                            else raw_procs
                        )
                        exempt_set = {int(pid) for pid in (exempt_pids or ()) if pid}
                        non_slurm_procs: list[Mapping[str, Any]] = []
                        for p in active_procs:
                            p_pid = p.get("pid")
                            if p_pid is not None and int(p_pid) in exempt_set:
                                continue
                            if p.get("inSlurmCgroup"):
                                continue
                            if is_local and p_pid is not None and _is_pid_in_slurm_cgroup(int(p_pid)):
                                continue
                            non_slurm_procs.append(p)

                        has_foreign_proc = False
                        if non_slurm_procs:
                            if not owner_user:
                                has_foreign_proc = True
                            else:
                                norm_owner = _sanitize_user(owner_user).lower()
                                for p in non_slurm_procs:
                                    p_user = str(p.get("user") or "").strip()
                                    if not p_user or _sanitize_user(p_user).lower() != norm_owner:
                                        has_foreign_proc = True
                                        break
                        if not has_foreign_proc:
                            self.scheduler.resume_gpu(node_name, eff_slurm_idx)
                            drained_by_idx.pop(eff_slurm_idx, None)
                            if gpu_uuid:
                                drained_by_uuid.pop(gpu_uuid, None)
                            actions.append(
                                {
                                    "action": "resume_slurm_owned_stale_external",
                                    "node": node_name,
                                    "physicalIndex": phys_idx,
                                    "slurmIndex": eff_slurm_idx,
                                    "previousReason": cur_reason,
                                }
                            )
                continue

            raw_procs = list(gpu.get("processes") or [])
            is_windows_node = str(node_os or "").strip().lower() == "windows"
            if is_windows_node:
                procs = [p for p in raw_procs if not _is_windows_wddm_gui_proc(p)]
                eff_busy_mem = max(self.busy_mem_mib, _WIN_WDDM_BUSY_MEM_MIB)
            else:
                procs = raw_procs
                eff_busy_mem = self.busy_mem_mib

            # Filter out processes confirmed to be inside a Slurm step cgroup (starting/exiting Slurm job)
            slurm_cgroup_procs: list[Mapping[str, Any]] = []
            non_slurm_cg_procs: list[Mapping[str, Any]] = []
            for p in procs:
                p_pid = p.get("pid")
                in_cg = bool(p.get("inSlurmCgroup")) or (
                    is_local and p_pid is not None and _is_pid_in_slurm_cgroup(int(p_pid))
                )
                if in_cg:
                    slurm_cgroup_procs.append(p)
                else:
                    non_slurm_cg_procs.append(p)

            # Exempt active `rexp-preemptd` borrower PIDs on free GPUs so Slurm does not
            # mistakenly treat managed borrow workloads as wild external processes.
            exempt_set = {int(pid) for pid in (exempt_pids or ()) if pid}
            if exempt_set:
                exempt_procs = [
                    p for p in non_slurm_cg_procs if p.get("pid") is not None and int(p["pid"]) in exempt_set
                ]
                non_exempt_procs = [
                    p for p in non_slurm_cg_procs if not (p.get("pid") is not None and int(p["pid"]) in exempt_set)
                ]
            else:
                exempt_procs = []
                non_exempt_procs = non_slurm_cg_procs

            preempt_info = gpu.get("preemption") if isinstance(gpu.get("preemption"), Mapping) else None
            preempt_state = str(preempt_info.get("state") or "") if preempt_info else ""
            managed_borrow_gpu = preempt_state in ("BORROWED_FROM_FREE", "RECLAIMING")

            is_light_occupied = False
            light_eval: dict[str, Any] | None = None
            if slurm_cgroup_procs and not non_exempt_procs:
                gpu_owners[str(phys_idx)] = {
                    "source": "slurm",
                    "jobId": "",
                    "user": str(slurm_cgroup_procs[0].get("user") or ""),
                }
                has_external = False
                procs = []
            elif (exempt_procs and not non_exempt_procs) or (managed_borrow_gpu and not non_exempt_procs):
                gpu_owners[str(phys_idx)] = {
                    "source": "preempt_borrower",
                    "pids": [int(p["pid"]) for p in exempt_procs if p.get("pid") is not None],
                }
                has_external = False
                procs = []
            else:
                procs = non_exempt_procs
                node_policy = self._policy_for_node(node_name, node_id=node_id)
                gpu_pmon_avail = bool(gpu.get("pmonAvailable")) or any(
                    isinstance(p, Mapping)
                    and (
                        (p.get("smPct") is not None)
                        or (p.get("memPct") is not None)
                        or (p.get("sm_pct") is not None)
                        or (p.get("mem_pct") is not None)
                    )
                    for p in procs
                )
                ext_sm_active, ext_dram_active = aggregate_process_compute_activity(
                    procs,
                    pmon_available=gpu_pmon_avail,
                )
                eval_res = evaluate_external_gpu_threshold(
                    gpu.get("memUsedMiB"),
                    gpu.get("memTotalMiB"),
                    None,
                    bool(procs),
                    node_policy,
                    busy_mem_mib=eff_busy_mem,
                    sm_active=ext_sm_active,
                    dram_active=ext_dram_active,
                    busy_sm_pct=self.busy_sm_pct,
                    busy_mem_pct=self.busy_mem_pct,
                    pmon_available=gpu_pmon_avail,
                )
                ext_status = eval_res["status"]
                if ext_status == "external":
                    has_external = True
                elif ext_status == "light_occupied":
                    has_external = False
                    is_light_occupied = True
                    light_eval = eval_res
                else:
                    has_external = False

            if has_external:
                # 2-tick debounce right after Slurm job exits so stale process snapshots settle
                deb_key = (node_name, slurm_idx)
                if deb_key in self._post_release_ticks:
                    self._post_release_ticks[deb_key] += 1
                    if self._post_release_ticks[deb_key] < self.post_slurm_debounce_ticks:
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": slurm_idx,
                                "reason": "post_slurm_release_debounce",
                            }
                        )
                        continue
                    self._post_release_ticks.pop(deb_key, None)

                # Optional symmetric confirmation debounce before draining
                if drained_entry is None and self.external_confirm_ticks > 1:
                    streak = self._ext_confirm_ticks.get(deb_key, 0) + 1
                    self._ext_confirm_ticks[deb_key] = streak
                    if streak < self.external_confirm_ticks:
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": slurm_idx,
                                "reason": "external_confirm_debounce",
                            }
                        )
                        continue
                    self._ext_confirm_ticks.pop(deb_key, None)

                first_proc = procs[0] if procs else {}
                user = _sanitize_user(first_proc.get("user") or first_proc.get("name"))
                pid = int(first_proc.get("pid") or 0)
                reason = f"{EXTERNAL_PROCESS_PREFIX}{user}_pid{pid}"
                if drained_entry is None:
                    # Pre-drain live re-verification (cached once per reconcile_node, fail-closed on error):
                    # defeat snapshot-vs-probe TOCTOU races for both Slurm allocations and fresh drains
                    # (e.g. hardware_fault:/manual_exclude:/existing external_process:).
                    if hasattr(self.scheduler, "list_nodes") and hasattr(self.scheduler, "list_jobs"):
                        live = self._verify_live_slurm_before_drain(node_name, live_recheck_cache)
                        if not live.get("ok"):
                            skipped.append(
                                {
                                    "gpuIndex": phys_idx,
                                    "slurmIndex": eff_slurm_idx,
                                    "reason": "slurm_recheck_failed",
                                }
                            )
                            continue
                        fresh_alloc = live["alloc"]
                        fresh_owners = live["owners"]
                        if slurm_idx in fresh_alloc or eff_slurm_idx in fresh_alloc:
                            self._last_slurm_alloc.setdefault(node_name, set()).add(slurm_idx)
                            self._last_slurm_alloc[node_name].add(eff_slurm_idx)
                            self._ext_confirm_ticks.pop(deb_key, None)
                            f_owner = fresh_owners.get(slurm_idx) or fresh_owners.get(eff_slurm_idx)
                            gpu_owners[str(phys_idx)] = (
                                f_owner if f_owner else {"source": "slurm", "jobId": "", "user": ""}
                            )
                            skipped.append(
                                {
                                    "gpuIndex": phys_idx,
                                    "slurmIndex": eff_slurm_idx,
                                    "reason": "slurm_alloc_recheck_race",
                                }
                            )
                            continue
                        fresh_d_uuid = live["drained_by_uuid"]
                        fresh_d_idx = live["drained_by_idx"]
                        fresh_drained_entry = None
                        if gpu_uuid and gpu_uuid in fresh_d_uuid:
                            fresh_drained_entry = fresh_d_uuid[gpu_uuid]
                        else:
                            for cand_idx in (eff_slurm_idx, slurm_idx):
                                if cand_idx in fresh_d_idx:
                                    cand = fresh_d_idx[cand_idx]
                                    cand_uuid = str(cand.get("uuid") or "").strip()
                                    if not cand_uuid or not gpu_uuid or cand_uuid == gpu_uuid:
                                        fresh_drained_entry = cand
                                        break
                        if fresh_drained_entry is not None:
                            f_idx_raw = fresh_drained_entry.get("index")
                            if f_idx_raw is not None and not isinstance(f_idx_raw, bool):
                                try:
                                    f_idx = int(f_idx_raw)
                                except (TypeError, ValueError):
                                    f_idx = eff_slurm_idx
                            else:
                                f_idx = eff_slurm_idx
                            synced_entry = dict(fresh_drained_entry)
                            drained_by_idx[f_idx] = synced_entry
                            f_uuid = str(synced_entry.get("uuid") or gpu_uuid or "").strip()
                            if f_uuid:
                                drained_by_uuid[f_uuid] = synced_entry
                            f_reason = str(synced_entry.get("reason") or "")
                            if is_external_managed_reason(f_reason):
                                gpu_owners[str(phys_idx)] = {
                                    "source": "external",
                                    "user": user,
                                    "pids": [int(p["pid"]) for p in procs if p.get("pid") is not None],
                                    "processName": str(first_proc.get("name") or ""),
                                }
                            skip_reason = (
                                f"protected_drain_recheck:{f_reason}"
                                if is_protected_reason(f_reason)
                                else f"already_drained_recheck:{f_reason}"
                            )
                            skipped.append(
                                {
                                    "gpuIndex": phys_idx,
                                    "slurmIndex": f_idx,
                                    "reason": skip_reason,
                                }
                            )
                            continue

                    gpu_owners[str(phys_idx)] = {
                        "source": "external",
                        "user": user,
                        "pids": [int(p["pid"]) for p in procs if p.get("pid") is not None],
                        "processName": str(first_proc.get("name") or ""),
                    }
                    self.scheduler.drain_gpu(node_name, eff_slurm_idx, reason)
                    new_entry = {
                        "index": eff_slurm_idx,
                        "tresName": "gres/gpu",
                        "gpuType": "",
                        "reason": reason,
                        "uuid": gpu_uuid,
                    }
                    drained_by_idx[eff_slurm_idx] = new_entry
                    if gpu_uuid:
                        drained_by_uuid[gpu_uuid] = new_entry
                    actions.append(
                        {
                            "action": "drain",
                            "node": node_name,
                            "physicalIndex": phys_idx,
                            "slurmIndex": eff_slurm_idx,
                            "reason": reason,
                        }
                    )
                else:
                    gpu_owners[str(phys_idx)] = {
                        "source": "external",
                        "user": user,
                        "pids": [int(p["pid"]) for p in procs if p.get("pid") is not None],
                        "processName": str(first_proc.get("name") or ""),
                    }
            else:
                deb_key = (node_name, slurm_idx)
                self._ext_confirm_ticks.pop(deb_key, None)
                if is_light_occupied:
                    if deb_key in self._post_release_ticks:
                        self._post_release_ticks[deb_key] += 1
                        if self._post_release_ticks[deb_key] < self.post_slurm_debounce_ticks:
                            skipped.append(
                                {
                                    "gpuIndex": phys_idx,
                                    "slurmIndex": slurm_idx,
                                    "reason": "post_slurm_release_debounce",
                                }
                            )
                            continue
                        self._post_release_ticks.pop(deb_key, None)
                else:
                    self._post_release_ticks.pop(deb_key, None)

                can_label_light = False
                if drained_entry is None:
                    can_label_light = True
                else:
                    cur_reason = str(drained_entry.get("reason") or "")
                    if is_protected_reason(cur_reason):
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": eff_slurm_idx,
                                "reason": f"protected_drain:{cur_reason}",
                            }
                        )
                    elif is_external_managed_reason(cur_reason):
                        self.scheduler.resume_gpu(node_name, eff_slurm_idx)
                        drained_by_idx.pop(eff_slurm_idx, None)
                        if gpu_uuid:
                            drained_by_uuid.pop(gpu_uuid, None)
                        actions.append(
                            {
                                "action": "resume",
                                "node": node_name,
                                "physicalIndex": phys_idx,
                                "slurmIndex": eff_slurm_idx,
                                "previousReason": cur_reason,
                            }
                        )
                        can_label_light = True
                    else:
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": eff_slurm_idx,
                                "reason": f"unmanaged_drain_reason:{cur_reason}",
                            }
                        )

                if is_light_occupied and can_label_light:
                    first_proc = procs[0] if procs else {}
                    user = _sanitize_user(first_proc.get("user") or first_proc.get("name"))
                    raw_used_f = parse_finite_float(gpu.get("memUsedMiB"))
                    mem_used_val = int(round(raw_used_f)) if raw_used_f is not None else 0
                    free_mib_val = (
                        int(round(float(light_eval["freeMiB"])))
                        if light_eval and light_eval.get("freeMiB") is not None
                        else None
                    )
                    gpu_owners[str(phys_idx)] = {
                        "source": "external_light",
                        "user": user,
                        "pids": [int(p["pid"]) for p in procs if p.get("pid") is not None],
                        "processName": str(first_proc.get("name") or ""),
                        "memUsedMiB": mem_used_val,
                        "memFreeMiB": free_mib_val,
                    }

        return {
            "node": node_name,
            "actions": actions,
            "skipped": skipped,
            "gpuOwners": gpu_owners,
            "drainedGpus": list(drained_by_idx.values()),
        }

    def reconcile_all(
        self,
        store: Any,
        *,
        require_fresh: bool = True,
        max_stale_ms: int = 30_000,
        now_ms: int | None = None,
        exempt_pids_by_node: Mapping[str, set[int]] | None = None,
    ) -> dict[str, Any]:
        """Run one reconciliation sweep across all nodes in TelemetryStore."""
        with self._sweep_lock:
            return self._reconcile_all_locked(
                store,
                require_fresh=require_fresh,
                max_stale_ms=max_stale_ms,
                now_ms=now_ms,
                exempt_pids_by_node=exempt_pids_by_node,
            )

    def _reconcile_all_locked(
        self,
        store: Any,
        *,
        require_fresh: bool = True,
        max_stale_ms: int = 30_000,
        now_ms: int | None = None,
        exempt_pids_by_node: Mapping[str, set[int]] | None = None,
    ) -> dict[str, Any]:
        if not self.scheduler or not self.scheduler.is_available():
            return {"ok": False, "reason": "scheduler_unavailable", "results": []}
        slurm_nodes = self.scheduler.list_nodes()
        slurm_jobs = self.scheduler.list_jobs()
        results: list[dict[str, Any]] = []
        snapshot = store.build_snapshot(now_ms=now_ms)
        snap_ts = int(now_ms if now_ms is not None else (snapshot.get("ts") or int(time.time() * 1000)))
        stale_limit = max(0, int(max_stale_ms))
        proc_stale_limit = max(stale_limit, 45_000)

        # Rebuild per-node fault & mapping overrides per sweep (preserving constructor defaults)
        fresh_faults: dict[str, set[int]] = {k: set(v) for k, v in self._init_faults.items()}
        fresh_explicit: dict[str, dict[int, int]] = {k: dict(v) for k, v in self._init_phys_map.items()}
        for node in snapshot.get("nodes") or []:
            sname = str(node.get("slurmNode") or node["id"])
            excl = node.get("excludedGpus") or []
            if excl:
                fresh_faults[sname] = {
                    int(i) for i in excl if i is not None and not isinstance(i, bool) and int(i) >= 0
                }
            raw_map = node.get("physicalToSlurmIndex") or {}
            if isinstance(raw_map, Mapping) and raw_map:
                fresh_explicit[sname] = {int(k): int(v) for k, v in raw_map.items()}
        with self._state_lock:
            self.hardware_fault_gpus = fresh_faults
            self.physical_to_slurm_index = fresh_explicit

        for node in snapshot.get("nodes") or []:
            slurm_name = str(node.get("slurmNode") or node["id"])
            matched_snode = next((sn for sn in slurm_nodes if sn.get("name") == slurm_name), None)
            try:
                live_gpus = list(node.get("gpus") or [])
                if require_fresh:
                    gpu_ch = (node.get("channels") or {}).get("gpu") or {}
                    gpu_state = str(gpu_ch.get("state") or "").strip().lower()
                    gpu_updated_at = int(node.get("gpuUpdatedAt") or 0)
                    proc_updated_at = int(node.get("processesUpdatedAt") or 0)
                    gpu_age = snap_ts - gpu_updated_at
                    proc_age = snap_ts - proc_updated_at

                    if gpu_state != "connected":
                        # Only run standby probe when channel is genuinely in standby/idle, NOT nvml-error/reconnecting
                        probed = None
                        if matched_snode is not None and gpu_state in _STANDBY_CHANNEL_STATES:
                            raw_node_desc = store.get_node(node["id"]) if hasattr(store, "get_node") else node
                            if raw_node_desc:
                                probed = self._standby_probe_node(raw_node_desc, store, now_ms=snap_ts)
                        if probed is not None:
                            live_gpus = probed
                        else:
                            results.append(
                                {
                                    "node": slurm_name,
                                    "actions": [],
                                    "skipped": [{"reason": f"channel_not_connected:{gpu_state or 'missing'}"}],
                                    "gpuOwners": {},
                                }
                            )
                            continue
                    elif gpu_updated_at <= 0 or gpu_age > stale_limit:
                        results.append(
                            {
                                "node": slurm_name,
                                "actions": [],
                                "skipped": [{"reason": f"stale_gpu_telemetry:age_ms={gpu_age}"}],
                                "gpuOwners": {},
                            }
                        )
                        continue
                    elif proc_updated_at <= 0 or proc_age > proc_stale_limit:
                        results.append(
                            {
                                "node": slurm_name,
                                "actions": [],
                                "skipped": [{"reason": f"stale_process_telemetry:age_ms={proc_age}"}],
                                "gpuOwners": {},
                            }
                        )
                        continue

                node_exempt: set[int] = set()
                if exempt_pids_by_node:
                    node_exempt |= set(exempt_pids_by_node.get(slurm_name) or ())
                    node_exempt |= set(exempt_pids_by_node.get(str(node["id"])) or ())

                node_ssh = node.get("ssh") if isinstance(node.get("ssh"), Mapping) else None
                is_local_node = bool(node_ssh and node_ssh.get("local"))
                res = self.reconcile_node(
                    slurm_name,
                    gpus=live_gpus,
                    slurm_nodes=slurm_nodes,
                    slurm_jobs=slurm_jobs,
                    node_os=str(node.get("os") or "linux"),
                    exempt_pids=node_exempt or None,
                    node_id=str(node["id"]),
                    is_local=is_local_node,
                )
                if matched_snode:
                    updated_drained = res.get("drainedGpus") if res.get("actions") else (matched_snode.get("drainedGpus") or [])
                    store.update_slurm_node_state(
                        node["id"],
                        slurm_state=matched_snode.get("state") or [],
                        features=matched_snode.get("features") or [],
                        drained_gpus=updated_drained,
                        gpu_owners=res["gpuOwners"],
                        gpus_total=matched_snode.get("gpusTotal"),
                    )
                results.append(
                    {
                        "node": res["node"],
                        "actions": res["actions"],
                        "skipped": res["skipped"],
                        "gpuOwners": res["gpuOwners"],
                    }
                )
            except Exception as exc:
                _LOG.warning("Drain guard reconcile failed on %s: %s", slurm_name, exc)
                results.append(
                    {
                        "node": slurm_name,
                        "actions": [],
                        "skipped": [],
                        "gpuOwners": {},
                        "error": str(exc),
                    }
                )
        active_slurm_names = {str(n.get("slurmNode") or n["id"]) for n in (snapshot.get("nodes") or [])}
        with self._state_lock:
            for old_node in [k for k in self._last_slurm_alloc if k not in active_slurm_names]:
                self._last_slurm_alloc.pop(old_node, None)
            for old_key in [k for k in self._post_release_ticks if k[0] not in active_slurm_names]:
                self._post_release_ticks.pop(old_key, None)
            for old_key in [k for k in self._ext_confirm_ticks if k[0] not in active_slurm_names]:
                self._ext_confirm_ticks.pop(old_key, None)
        return {"ok": True, "results": results}
