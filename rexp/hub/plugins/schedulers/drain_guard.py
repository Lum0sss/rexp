"""Single-GPU Drain Guard for zero-disruption coexistence with external GPU processes.

Safety invariants:
1. Detects non-Slurm compute processes occupying a Slurm-managed GPU and automatically
   calls `scheduler.drain_gpu(node, slurm_idx, "external_process:<user>_pid<pid>")`.
2. When the external process exits, automatically calls `scheduler.resume_gpu(...)`
   ONLY if the Drain reason starts with `external_process:`.
3. NEVER auto-resumes GPUs drained with `manual_exclude:` or `hardware_fault:`.
4. Permanently skips hardware-fault GPUs (e.g. `.2` GPU 0 V100 16G) via static exclusion map.
"""
from __future__ import annotations

import re
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import compute_physical_to_slurm_index
from rexp.hub.plugins.schedulers.slurm import expand_slurm_hostlist

EXTERNAL_PROCESS_PREFIX = "external_process:"
MANUAL_EXCLUDE_PREFIX = "manual_exclude:"
HARDWARE_FAULT_PREFIX = "hardware_fault:"
PROTECTED_DRAIN_PREFIXES = (MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)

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


class SingleGpuDrainGuard:
    """Reconciles real-time GPU compute processes against Slurm single-GPU allocations."""

    def __init__(
        self,
        scheduler: Any,
        *,
        hardware_fault_gpus: Mapping[str, Sequence[int]] | None = None,
        physical_to_slurm_index: Mapping[str, Mapping[int, int]] | None = None,
        busy_mem_mib: float = 500.0,
        busy_util: float = 5.0,
    ) -> None:
        self.scheduler = scheduler
        self.hardware_fault_gpus: dict[str, set[int]] = {
            str(node): {int(i) for i in idxs}
            for node, idxs in (hardware_fault_gpus or {}).items()
        }
        self.physical_to_slurm_index: dict[str, dict[int, int]] = {
            str(node): {int(k): int(v) for k, v in mapping.items()}
            for node, mapping in (physical_to_slurm_index or {}).items()
        }
        self.busy_mem_mib = float(busy_mem_mib)
        self.busy_util = float(busy_util)

    def _resolve_node_mapping(
        self,
        node_name: str,
        gpus: Sequence[Mapping[str, Any]],
    ) -> dict[int, int]:
        excluded = self.hardware_fault_gpus.get(node_name, set()) | {
            int(g["index"]) for g in gpus if g.get("excluded")
        }
        explicit = self.physical_to_slurm_index.get(node_name)
        phys_indices = [int(g["index"]) for g in gpus if "index" in g]
        return compute_physical_to_slurm_index(phys_indices, excluded, explicit)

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
                # Multi-node job without per-node gres_detail mapping: do not guess cross-node GPU indices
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

    def reconcile_node(
        self,
        node_name: str,
        *,
        gpus: Sequence[Mapping[str, Any]],
        slurm_nodes: Sequence[Mapping[str, Any]],
        slurm_jobs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Reconcile one node's live GPUs against Slurm node/job state."""
        slurm_node = next((n for n in slurm_nodes if n.get("name") == node_name), None)
        actions: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        gpu_owners: dict[str, dict[str, Any]] = {}

        if slurm_node is None:
            return {"node": node_name, "actions": actions, "skipped": skipped, "gpuOwners": gpu_owners}

        phys_to_slurm = self._resolve_node_mapping(node_name, gpus)
        slurm_alloc, slurm_owners = self._collect_slurm_allocated_indices(node_name, slurm_node, slurm_jobs)
        drained_map: dict[int, str] = {
            int(d["index"]): str(d.get("reason") or "")
            for d in (slurm_node.get("drainedGpus") or [])
            if "index" in d
        }

        for gpu in gpus:
            phys_idx = int(gpu["index"])
            if gpu.get("excluded") or phys_idx in self.hardware_fault_gpus.get(node_name, set()):
                skipped.append({"gpuIndex": phys_idx, "reason": "hardware_fault_static_exclusion"})
                continue

            slurm_idx = phys_to_slurm.get(phys_idx)
            if slurm_idx is None:
                skipped.append({"gpuIndex": phys_idx, "reason": "not_managed_by_slurm"})
                continue

            if slurm_idx in slurm_alloc:
                if slurm_idx in slurm_owners:
                    gpu_owners[str(phys_idx)] = slurm_owners[slurm_idx]
                else:
                    gpu_owners[str(phys_idx)] = {"source": "slurm", "jobId": "", "user": ""}
                continue

            procs = list(gpu.get("processes") or [])
            has_external = bool(procs) or (
                float(gpu.get("memUsedMiB") or 0) > self.busy_mem_mib
                and float(gpu.get("util") or 0) > self.busy_util
            )

            if has_external:
                first_proc = procs[0] if procs else {}
                user = _sanitize_user(first_proc.get("user") or first_proc.get("name"))
                pid = int(first_proc.get("pid") or 0)
                reason = f"{EXTERNAL_PROCESS_PREFIX}{user}_pid{pid}"
                gpu_owners[str(phys_idx)] = {
                    "source": "external",
                    "user": user,
                    "pids": [int(p["pid"]) for p in procs if p.get("pid") is not None],
                    "processName": str(first_proc.get("name") or ""),
                }
                if slurm_idx not in drained_map:
                    self.scheduler.drain_gpu(node_name, slurm_idx, reason)
                    actions.append(
                        {
                            "action": "drain",
                            "node": node_name,
                            "physicalIndex": phys_idx,
                            "slurmIndex": slurm_idx,
                            "reason": reason,
                        }
                    )
            else:
                if slurm_idx in drained_map:
                    cur_reason = drained_map[slurm_idx]
                    if is_protected_reason(cur_reason):
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": slurm_idx,
                                "reason": f"protected_drain:{cur_reason}",
                            }
                        )
                    elif is_external_managed_reason(cur_reason):
                        self.scheduler.resume_gpu(node_name, slurm_idx)
                        actions.append(
                            {
                                "action": "resume",
                                "node": node_name,
                                "physicalIndex": phys_idx,
                                "slurmIndex": slurm_idx,
                                "previousReason": cur_reason,
                            }
                        )
                    else:
                        skipped.append(
                            {
                                "gpuIndex": phys_idx,
                                "slurmIndex": slurm_idx,
                                "reason": f"unmanaged_drain_reason:{cur_reason}",
                            }
                        )

        return {"node": node_name, "actions": actions, "skipped": skipped, "gpuOwners": gpu_owners}

    def reconcile_all(
        self,
        store: Any,
        *,
        require_fresh: bool = True,
        max_stale_ms: int = 30_000,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Run one reconciliation sweep across all nodes in TelemetryStore.

        When `require_fresh=True` (default), nodes whose `gpu` telemetry channel is not
        `connected` or whose `updatedAt` is older than `max_stale_ms` are skipped so stale
        or standby readings NEVER falsely auto-resume a drained GPU.
        """
        if not self.scheduler or not self.scheduler.is_available():
            return {"ok": False, "reason": "scheduler_unavailable", "results": []}
        slurm_nodes = self.scheduler.list_nodes()
        slurm_jobs = self.scheduler.list_jobs()
        results: list[dict[str, Any]] = []
        snapshot = store.build_snapshot(now_ms=now_ms)
        snap_ts = int(now_ms if now_ms is not None else (snapshot.get("ts") or int(time.time() * 1000)))
        stale_limit = max(0, int(max_stale_ms))

        for node in snapshot.get("nodes") or []:
            slurm_name = str(node.get("slurmNode") or node["id"])
            try:
                if require_fresh:
                    gpu_ch = (node.get("channels") or {}).get("gpu") or {}
                    gpu_state = str(gpu_ch.get("state") or "").strip().lower()
                    updated_at = int(node.get("updatedAt") or 0)
                    age_ms = snap_ts - updated_at
                    if gpu_state != "connected":
                        results.append(
                            {
                                "node": slurm_name,
                                "actions": [],
                                "skipped": [{"reason": f"channel_not_connected:{gpu_state or 'missing'}"}],
                                "gpuOwners": {},
                            }
                        )
                        continue
                    if updated_at <= 0 or age_ms > stale_limit:
                        results.append(
                            {
                                "node": slurm_name,
                                "actions": [],
                                "skipped": [{"reason": f"stale_telemetry:age_ms={age_ms}"}],
                                "gpuOwners": {},
                            }
                        )
                        continue

                if hasattr(store, "get_node_gpu_mapping"):
                    mapping = store.get_node_gpu_mapping(node["id"])
                    if mapping.get("excludedGpus"):
                        self.hardware_fault_gpus.setdefault(slurm_name, set()).update(mapping["excludedGpus"])
                    if mapping.get("physicalToSlurm") and slurm_name not in self.physical_to_slurm_index:
                        self.physical_to_slurm_index[slurm_name] = dict(mapping["physicalToSlurm"])
                res = self.reconcile_node(
                    slurm_name,
                    gpus=node.get("gpus") or [],
                    slurm_nodes=slurm_nodes,
                    slurm_jobs=slurm_jobs,
                )
                matched_snode = next((sn for sn in slurm_nodes if sn.get("name") == slurm_name), None)
                if matched_snode:
                    store.update_slurm_node_state(
                        node["id"],
                        slurm_state=matched_snode.get("state") or [],
                        features=matched_snode.get("features") or [],
                        drained_gpus=matched_snode.get("drainedGpus") or [],
                        gpu_owners=res["gpuOwners"],
                    )
                results.append(res)
            except Exception as exc:
                results.append(
                    {
                        "node": slurm_name,
                        "actions": [],
                        "skipped": [],
                        "gpuOwners": {},
                        "error": str(exc),
                    }
                )
        return {"ok": True, "results": results}
