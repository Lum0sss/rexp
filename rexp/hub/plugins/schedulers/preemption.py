"""Hub PreemptionHook implementations: live `rexp-preemptd` bridge & deterministic `--mock` simulator."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import logging
from pathlib import Path
import re
import shlex
import threading
import time
from typing import Any, Mapping
import uuid

from rexp.hub.kernel.contracts import (
    parse_strict_bool,
    parse_strict_int,
    validate_job_name,
    validate_log_path,
    validate_workdir,
)
from rexp.preempt.daemon import GpuDisabledError, control_request, sanitize_borrow_env
from rexp.preempt.models import BorrowJobState, GpuPreemptState

_LOG = logging.getLogger("rexp.hub.preemption")


class OwnerRestoreFailedError(RuntimeError):
    """Raised when a lent State B owner fails to restore during GPU reclaim."""

DEFAULT_CONTROL_SOCKET = "/run/rexp-preempt/control.sock"
_STATUS_CACHE_TTL_S = 3.0
_BORROWER_PID_STALE_TTL_S = 60.0
_MAX_REMOTE_WORKERS = 8
_MAX_BORROW_NODE_MAP = 1000


def _now_ms() -> int:
    return int(time.time() * 1000)


def _gpu_overlay_from_node_status(node_status: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract additive `GpuMetric.preemption` overlay entries keyed by GPU index string."""
    overlay: dict[str, dict[str, Any]] = {}
    for g in node_status.get("gpus") or []:
        if not isinstance(g, Mapping) or g.get("index") is None:
            continue
        state = str(g.get("state") or "")
        if not state:
            continue
        entry: dict[str, Any] = {"state": state}
        if g.get("borrowerJobId"):
            entry["borrowerJobId"] = str(g["borrowerJobId"])
        if g.get("borrowerName"):
            entry["borrowerName"] = str(g["borrowerName"])
        if g.get("borrowerState"):
            entry["borrowerState"] = str(g["borrowerState"])
        if g.get("ownerJobId"):
            entry["ownerJobId"] = str(g["ownerJobId"])
        if g.get("ownerIdleStreakSec") is not None:
            entry["idleStreakSec"] = float(g["ownerIdleStreakSec"])
        if g.get("lastReclaimMs") is not None:
            entry["lastReclaimMs"] = int(g["lastReclaimMs"])
        overlay[str(int(g["index"]))] = entry
    return overlay


class CudaCheckpointPreemptionPlugin:
    """Live `PreemptionHook` bridging Hub <-> per-node `rexp-preemptd` over local Unix socket or SSH."""

    id = "cuda-checkpoint"
    name = "CUDA Checkpoint Transparent GPU Borrowing"
    version = "0.3.0"
    description = "事件触发式无感单卡借还（通过本地 control.sock 或现有 SshRunner 调度各计算节点 rexp-preemptd）。"

    def __init__(self, *, ctx_provider: Any = None) -> None:
        self._lock = threading.RLock()
        self._ctx_provider = ctx_provider
        self._borrow_node_map: dict[str, str] = {}
        # Maps node_id / slurm_node -> (active_borrower_pids, last_good_monotonic_s)
        self._cached_pids_by_node: dict[str, tuple[set[int], float]] = {}
        self._last_pid_refresh_s: float = 0.0
        self._status_cache: dict[str, Any] | None = None
        self._status_cache_ts: float = 0.0
        self._status_cache_started_at: float = 0.0
        self._status_cache_node_ids: tuple[str, ...] = ()
        self._synced_overlay_nodes: set[str] = set()
        self._remote_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._stopped: bool = False

    def _get_remote_executor(self) -> concurrent.futures.ThreadPoolExecutor | None:
        with self._lock:
            if self._stopped:
                return None
            if self._remote_executor is None:
                self._remote_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_MAX_REMOTE_WORKERS,
                    thread_name_prefix="rexp-preempt-rpc",
                )
            return self._remote_executor

    def _record_borrow_node_locked(self, borrow_id: str, node_id: str) -> None:
        if not borrow_id:
            return
        self._borrow_node_map.pop(borrow_id, None)
        self._borrow_node_map[borrow_id] = node_id
        while len(self._borrow_node_map) > _MAX_BORROW_NODE_MAP:
            self._borrow_node_map.pop(next(iter(self._borrow_node_map)), None)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            ex = self._remote_executor
            self._remote_executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=False)

    def _resolve_node_entries(self, ctx: Any) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Return `(store_node, preempt_cfg)` pairs for all nodes configured with preemption enabled."""
        plugin_cfg: Mapping[str, Any] = {}
        registry = getattr(ctx, "registry", None)
        if registry is not None and hasattr(registry, "get_plugin_config"):
            try:
                plugin_cfg = registry.get_plugin_config("schedulers", self.id) or {}
            except Exception:
                plugin_cfg = {}
        cfg_nodes = plugin_cfg.get("nodes") if isinstance(plugin_cfg.get("nodes"), Mapping) else {}

        entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        seen_ids: set[str] = set()

        store = getattr(ctx, "store", None)
        nodes = store.list_nodes() if store is not None and hasattr(store, "list_nodes") else []
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            nid = str(node.get("id") or "")
            sname = str(node.get("slurmNode") or nid)
            if not nid or nid in seen_ids:
                continue

            merged: dict[str, Any] = {}
            if isinstance(node.get("preemption"), Mapping):
                merged.update(dict(node["preemption"]))
            for key in (nid, sname):
                if key in cfg_nodes and isinstance(cfg_nodes[key], Mapping):
                    merged.update(dict(cfg_nodes[key]))

            if merged.get("enabled") is True:
                seen_ids.add(nid)
                entries.append((dict(node), merged))

        # Support standalone localControlSocket in plugin config even when no static node has preemption block
        local_sock = str(plugin_cfg.get("localControlSocket") or "").strip()
        if local_sock and not entries:
            synthetic = {
                "id": str(plugin_cfg.get("localNodeId") or "local"),
                "slurmNode": str(plugin_cfg.get("localSlurmNode") or plugin_cfg.get("localNodeId") or "local"),
                "os": "linux",
                "ssh": {"local": True},
            }
            entries.append((synthetic, {"enabled": True, "local": True, "controlSocket": local_sock}))

        return entries

    def _find_node_entry(self, ctx: Any, target: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        clean = str(target or "").strip()
        if not clean:
            return None
        for node, pcfg in self._resolve_node_entries(ctx):
            if clean in (str(node.get("id") or ""), str(node.get("slurmNode") or "")):
                return node, pcfg
        return None

    def _is_local_transport(self, node: Mapping[str, Any], pcfg: Mapping[str, Any]) -> bool:
        if pcfg.get("local") is True:
            return True
        ssh = node.get("ssh")
        if isinstance(ssh, Mapping) and ssh.get("local"):
            return True
        if ssh is None and pcfg.get("controlSocket"):
            return True
        return False

    @staticmethod
    def _build_gpu_disabled_error(
        err_msg: str,
        resp_obj: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> GpuDisabledError:
        raw_gpu_idx = resp_obj.get("gpuIndex")
        if raw_gpu_idx is None:
            raw_gpu_idx = resp_obj.get("gpu_index")
        if raw_gpu_idx is None:
            raw_gpu_idx = payload.get("gpu_index", payload.get("gpuIndex"))
        gpu_idx: int | None = None
        if raw_gpu_idx is not None and raw_gpu_idx != "" and not isinstance(raw_gpu_idx, bool):
            try:
                gpu_idx = int(raw_gpu_idx)
            except (TypeError, ValueError):
                gpu_idx = None
        raw_reason = resp_obj.get("disabledReason") or resp_obj.get("disabled_reason")
        reason = str(raw_reason).strip() if raw_reason else None
        if not reason or reason == "disabled":
            m = re.search(r"(external_process:[^\s)]+|excluded_by_config|hardware_fault)", err_msg)
            if m:
                reason = m.group(1)
        return GpuDisabledError(err_msg, gpu_index=gpu_idx, disabled_reason=reason)

    def _call_node_control(
        self,
        ctx: Any,
        node: Mapping[str, Any],
        pcfg: Mapping[str, Any],
        payload: Mapping[str, Any],
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        sock_path = str(pcfg.get("controlSocket") or pcfg.get("control_socket") or DEFAULT_CONTROL_SOCKET)
        if self._is_local_transport(node, pcfg):
            resp = control_request(sock_path, payload, timeout_s=timeout_s)
            if not resp.get("ok"):
                err = str(resp.get("error") or "daemon error")
                code = str(resp.get("code") or "")
                if code == "NOT_FOUND":
                    raise KeyError(err)
                if code == "FORBIDDEN":
                    raise PermissionError(err)
                if code == "INVALID_ARGS":
                    raise ValueError(err)
                if code == "GPU_DISABLED":
                    raise self._build_gpu_disabled_error(err, resp, payload)
                if code == "OWNER_RESTORE_FAILED":
                    raise OwnerRestoreFailedError(err)
                raise RuntimeError(err)
            return dict(resp.get("data") or {})

        # Remote Linux node over existing SshRunner using `rexp preempt ... --json`
        ssh_desc = node.get("ssh")
        ssh_runner = getattr(ctx, "ssh_runner", None)
        if not isinstance(ssh_desc, Mapping) or ssh_runner is None:
            raise RuntimeError(f"Node {node.get('id')} has no local socket or SSH transport configured")

        rexp_bin = str(pcfg.get("rexpBin") or pcfg.get("rexp_bin") or "rexp").strip() or "rexp"
        action = str(payload.get("action") or "").upper()
        parts: list[str] = [rexp_bin, "preempt"]
        stdin_payload: str | None = None

        if action == "STATUS":
            parts.extend(["status", "--socket", sock_path, "--json"])
        elif action == "RECLAIM":
            parts.extend(
                [
                    "reclaim",
                    "--gpu",
                    str(parse_strict_int(payload["gpu_index"], "gpu_index")),
                    f"--reason={payload.get('reason') or 'hub_reclaim'}",
                    f"--trigger={payload.get('trigger') or 'admin_api'}",
                    "--socket",
                    sock_path,
                    "--json",
                ]
            )
        elif action == "RELEASE":
            parts.extend(
                [
                    "release",
                    "--gpu",
                    str(parse_strict_int(payload["gpu_index"], "gpu_index")),
                    "--socket",
                    sock_path,
                    "--json",
                ]
            )
            if payload.get("job_id"):
                parts.append(f"--job-id={payload['job_id']}")
        elif action == "SUBMIT_BORROW":
            # Pass payload via stdin JSON so `--env` secrets NEVER appear in remote `ps` argv
            # and commands starting with `-` NEVER break CLI option parsing!
            parts.extend(["submit-borrow", "--socket", sock_path, "--json", "--json-stdin"])
            stdin_payload = json.dumps(
                {
                    "name": str(payload["name"]),
                    "command": str(payload["command"]),
                    "gpu_index": payload.get("gpu_index"),
                    "workdir": payload.get("workdir"),
                    "log_path": payload.get("log_path"),
                    "user": payload.get("user"),
                    "auto_requeue": parse_strict_bool(payload.get("auto_requeue", True), "auto_requeue", default=True),
                    "allow_queue_if_disabled": parse_strict_bool(
                        payload.get("allow_queue_if_disabled", False),
                        "allow_queue_if_disabled",
                        default=False,
                    ),
                    "env": dict(payload.get("env") or {}),
                },
                ensure_ascii=False,
            )
        elif action == "CANCEL_BORROW":
            parts.extend(["cancel-borrow", "--socket", sock_path, "--json", "--", str(payload["borrow_id"])])
        elif action == "BORROW_LOGS":
            parts.extend(
                [
                    "borrow-logs",
                    "--lines",
                    str(parse_strict_int(payload.get("lines"), "lines", default=200)),
                    "--socket",
                    sock_path,
                    "--json",
                    "--",
                    str(payload["borrow_id"]),
                ]
            )
        else:
            raise ValueError(f"Unsupported remote preemption action: {action}")

        cmd = " ".join(shlex.quote(p) for p in parts)
        if stdin_payload is not None:
            res = ssh_runner.exec(ssh_desc, cmd, timeout_s=timeout_s, stdin_data=stdin_payload)
        else:
            res = ssh_runner.exec(ssh_desc, cmd, timeout_s=timeout_s)
        if res.get("returncode") != 0:
            raw_stdout = (res.get("stdout") or "").strip()
            raw_stderr = (res.get("stderr") or "").strip()
            parsed_err: Mapping[str, Any] | None = None
            for candidate in (raw_stdout, raw_stderr):
                if not candidate:
                    continue
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, Mapping) and ("error" in obj or "code" in obj):
                        parsed_err = obj
                        break
                except Exception:
                    continue
            if parsed_err is not None:
                code = str(parsed_err.get("code") or "").strip().upper()
                err_msg = str(parsed_err.get("error") or raw_stderr or raw_stdout or f"rc={res.get('returncode')}")
                if code == "INVALID_ARGS":
                    raise ValueError(err_msg)
                if code == "NOT_FOUND":
                    raise KeyError(err_msg)
                if code == "FORBIDDEN":
                    raise PermissionError(err_msg)
                if code == "GPU_DISABLED":
                    raise self._build_gpu_disabled_error(err_msg, parsed_err, payload)
                if code == "OWNER_RESTORE_FAILED":
                    raise OwnerRestoreFailedError(err_msg)
                raise RuntimeError(f"Remote preemption call on {node.get('id')} failed: {err_msg}")

            err = (raw_stderr or raw_stdout or f"rc={res.get('returncode')}").strip()
            low = err.lower()
            if "not found" in low:
                raise KeyError(err)
            if "refused" in low or "outside allowed" in low or "forbidden" in low:
                raise PermissionError(err)
            raise RuntimeError(f"Remote preemption call on {node.get('id')} failed: {err}")
        raw_out = (res.get("stdout") or "").strip()
        if not raw_out:
            return {}
        parsed = json.loads(raw_out)
        return dict(parsed) if isinstance(parsed, Mapping) else {}

    def _sync_node_to_store(self, ctx: Any, node_id: str, node_status: Mapping[str, Any] | None) -> None:
        store = getattr(ctx, "store", None)
        if store is not None and hasattr(store, "update_preemption_state"):
            overlay = _gpu_overlay_from_node_status(node_status) if node_status else {}
            store.update_preemption_state(node_id, overlay)

    def _invalidate_status_cache(self) -> None:
        with self._lock:
            self._status_cache = None
            self._status_cache_ts = 0.0
            self._status_cache_started_at = time.monotonic()

    # ------------------------------------------------------------------
    # PreemptionHook protocol methods
    # ------------------------------------------------------------------

    def check_memory_headroom(
        self,
        node: str,
        required_mb: int,
        *,
        mem_multiplier: float | None = None,
    ) -> dict[str, Any]:
        """Verify host `MemAvailable >= int(mem_multiplier * required_mb) + mem_reserve_mib`."""
        ctx = self._ctx_provider() if callable(self._ctx_provider) else None
        vram = max(0, int(required_mb))
        if ctx is None:
            return {"ok": False, "node": node, "requiredMiB": vram, "reason": "no_hub_context"}
        found = self._find_node_entry(ctx, node)
        if found is None:
            return {"ok": False, "node": node, "requiredMiB": vram, "reason": "node_preemption_disabled"}
        node_desc, pcfg = found
        st = self._call_node_control(ctx, node_desc, pcfg, {"action": "STATUS"}, timeout_s=10.0)
        avail = st.get("memAvailableMiB")
        reserve = int(st.get("memReserveMiB") or 8192)
        mult = max(1.0, float(mem_multiplier if mem_multiplier is not None else st.get("memMultiplier", 1.5)))
        needed = int(mult * vram) + reserve
        ok = avail is not None and int(avail) >= needed
        return {
            "ok": ok,
            "node": node,
            "memAvailableMiB": avail,
            "requiredMiB": needed,
            "requiredVramMiB": vram,
            "memReserveMiB": reserve,
            "memMultiplier": mult,
            "reason": None if ok else f"insufficient_mem({avail}<{needed})",
        }

    def freeze_job_gpu(
        self,
        job_id: str,
        node: str,
        gpu_index: int,
        *,
        min_mem_available_mb: int = 0,
    ) -> dict[str, Any]:
        """Reclaim `gpu_index` on `node` (freezing any active borrower after checking host memory headroom)."""
        ctx = self._ctx_provider() if callable(self._ctx_provider) else None
        if ctx is None:
            raise RuntimeError("PreemptionHook requires Hub context")
        if min_mem_available_mb > 0:
            hr = self.check_memory_headroom(node, min_mem_available_mb)
            if not hr.get("ok"):
                raise RuntimeError(f"Host memory headroom check failed: {hr.get('reason')}")
        return self.reclaim_gpu(ctx, node, gpu_index, reason=f"freeze_job_gpu:{job_id}")

    def restore_job_gpu(self, job_id: str, node: str, gpu_index: int) -> dict[str, Any]:
        """Release owner reservation on `node`/`gpu_index` so any frozen borrower on that GPU can resume."""
        ctx = self._ctx_provider() if callable(self._ctx_provider) else None
        if ctx is None:
            raise RuntimeError("PreemptionHook requires Hub context")
        found = self._find_node_entry(ctx, node)
        if found is None:
            raise KeyError(f"Preemption not enabled on node: {node}")
        node_desc, pcfg = found
        self._invalidate_status_cache()
        return self._call_node_control(
            ctx,
            node_desc,
            pcfg,
            {"action": "RELEASE", "gpu_index": int(gpu_index), "job_id": str(job_id)},
            timeout_s=20.0,
        )

    # ------------------------------------------------------------------
    # Cluster REST / MCP / DrainGuard operations
    # ------------------------------------------------------------------

    def _query_single_node_status(
        self,
        ctx: Any,
        node_desc: dict[str, Any],
        pcfg: dict[str, Any],
    ) -> tuple[str, str, bool, dict[str, Any], set[int], list[dict[str, Any]], list[dict[str, Any]]]:
        nid = str(node_desc["id"])
        sname = str(node_desc.get("slurmNode") or nid)
        try:
            st = self._call_node_control(ctx, node_desc, pcfg, {"action": "STATUS"}, timeout_s=10.0)
            node_item = {
                "nodeId": nid,
                "slurmNode": sname,
                "available": bool(st.get("available", True)),
                "isolationMode": str(st.get("isolationMode") or "env-pgid"),
                "memAvailableMiB": st.get("memAvailableMiB"),
                "memReserveMiB": int(st.get("memReserveMiB") or 8192),
                "memMultiplier": float(st.get("memMultiplier") or 1.5),
                "cudaCheckpointAvailable": bool(st.get("cudaCheckpointAvailable", False)),
                "gateLibAvailable": bool(st.get("gateLibAvailable", False)),
                "error": st.get("error"),
                "gpus": list(st.get("gpus") or []),
            }
            pids = {int(p) for p in (st.get("activeBorrowerPids") or []) if p}
            jobs: list[dict[str, Any]] = []
            for bj in st.get("borrowJobs") or []:
                if isinstance(bj, Mapping):
                    bj_copy = dict(bj)
                    bj_copy["node"] = nid
                    jobs.append(bj_copy)
            events: list[dict[str, Any]] = []
            for ev in st.get("recentEvents") or []:
                if isinstance(ev, Mapping):
                    ev_copy = dict(ev)
                    ev_copy["node"] = nid
                    events.append(ev_copy)
            return nid, sname, True, node_item, pids, jobs, events
        except Exception as exc:
            err_item = {
                "nodeId": nid,
                "slurmNode": sname,
                "available": False,
                "isolationMode": "unknown",
                "memAvailableMiB": None,
                "memReserveMiB": 8192,
                "cudaCheckpointAvailable": False,
                "gateLibAvailable": False,
                "error": str(exc),
                "gpus": [],
            }
            return nid, sname, False, err_item, set(), [], []

    def get_cluster_status(self, ctx: Any, *, force_refresh: bool = False) -> dict[str, Any]:
        entries = self._resolve_node_entries(ctx)
        cur_node_ids = tuple(str(n["id"]) for n, _ in entries)
        started_at = time.monotonic()

        if not force_refresh:
            with self._lock:
                if (
                    self._status_cache is not None
                    and self._status_cache_node_ids == cur_node_ids
                    and (started_at - self._status_cache_ts) < _STATUS_CACHE_TTL_S
                ):
                    return copy.deepcopy(self._status_cache)

        # Clear stale overlays for any nodes that were disabled or removed since the previous refresh
        cur_id_set = set(cur_node_ids)
        active_pid_keys = set(cur_id_set)
        for nd, _ in entries:
            sname = str(nd.get("slurmNode") or nd["id"])
            if sname:
                active_pid_keys.add(sname)
        with self._lock:
            stale_nodes = list(self._synced_overlay_nodes - cur_id_set)
            for old_key in [k for k in self._cached_pids_by_node if k not in active_pid_keys]:
                self._cached_pids_by_node.pop(old_key, None)
        for old_nid in stale_nodes:
            self._sync_node_to_store(ctx, old_nid, None)

        nodes_out: list[dict[str, Any]] = []
        borrow_jobs: list[dict[str, Any]] = []
        recent_events: list[dict[str, Any]] = []
        new_borrow_map: dict[str, str] = {}

        if len(entries) <= 1:
            results = [self._query_single_node_status(ctx, nd, pc) for nd, pc in entries]
        else:
            pool = self._get_remote_executor()
            if pool is not None:
                futs: list[concurrent.futures.Future[Any]] = []
                try:
                    futs = [pool.submit(self._query_single_node_status, ctx, nd, pc) for nd, pc in entries]
                    results = [f.result() for f in futs]
                except (RuntimeError, concurrent.futures.CancelledError):
                    for fut in futs:
                        fut.cancel()
                    with self._lock:
                        stopped = self._stopped
                    if stopped:
                        results = []
                    else:
                        results = [self._query_single_node_status(ctx, nd, pc) for nd, pc in entries]
            else:
                results = [self._query_single_node_status(ctx, nd, pc) for nd, pc in entries]

        refreshed_mono = time.monotonic()
        with self._lock:
            is_stale_refresh = started_at < self._status_cache_started_at
            updated_pids: dict[str, tuple[set[int], float]] = dict(self._cached_pids_by_node)

        for nid, sname, ok, node_item, pids, jobs, events in results:
            nodes_out.append(node_item)
            if not is_stale_refresh:
                if ok and node_item.get("available"):
                    self._sync_node_to_store(ctx, nid, node_item)
                    updated_pids[nid] = (set(pids), refreshed_mono)
                    updated_pids[sname] = (set(pids), refreshed_mono)
                else:
                    # Clear stale GPU preemption overlay on unavailable node so Monitor never shows phantom state;
                    # KEEP last-known borrower PIDs up to 60s TTL so DrainGuard never falsely drains during SSH hiccups!
                    self._sync_node_to_store(ctx, nid, None)
            borrow_jobs.extend(jobs)
            for bj in jobs:
                bid = str(bj.get("borrowId") or "")
                if bid:
                    new_borrow_map[bid] = nid
            recent_events.extend(events)

        # Expire stale PID cache entries older than 60s and drop removed nodes
        cleaned_pids = {
            k: (v_pids, v_ts)
            for k, (v_pids, v_ts) in updated_pids.items()
            if k in active_pid_keys and (refreshed_mono - v_ts) <= _BORROWER_PID_STALE_TTL_S
        }

        recent_events.sort(key=lambda e: int(e.get("ts") or 0), reverse=True)
        borrow_jobs.sort(key=lambda j: int(j.get("createdAt") or 0), reverse=True)

        result_payload = {
            "enabled": len(entries) > 0,
            "nodes": nodes_out,
            "borrowJobs": borrow_jobs,
            "recentEvents": recent_events[:100],
        }

        with self._lock:
            for bid, b_nid in new_borrow_map.items():
                self._record_borrow_node_locked(bid, b_nid)
            if started_at >= self._status_cache_started_at:
                self._cached_pids_by_node = cleaned_pids
                self._last_pid_refresh_s = refreshed_mono
                self._synced_overlay_nodes = set(cur_id_set)
                self._status_cache = copy.deepcopy(result_payload)
                self._status_cache_ts = refreshed_mono
                self._status_cache_started_at = started_at
                self._status_cache_node_ids = cur_node_ids

        return result_payload

    def get_active_borrower_pids_by_node(
        self,
        ctx: Any,
        *,
        max_age_s: float = 10.0,
        force: bool = False,
    ) -> dict[str, set[int]]:
        entries = self._resolve_node_entries(ctx)
        if not entries:
            return {}
        if not force:
            now_mono = time.monotonic()
            with self._lock:
                age = now_mono - self._last_pid_refresh_s
                if age <= max_age_s and self._cached_pids_by_node:
                    return {
                        k: set(pids)
                        for k, (pids, ts) in self._cached_pids_by_node.items()
                        if pids and (now_mono - ts) <= _BORROWER_PID_STALE_TTL_S
                    }
        try:
            self.get_cluster_status(ctx, force_refresh=True)
        except Exception:
            pass
        now_after = time.monotonic()
        with self._lock:
            return {
                k: set(pids)
                for k, (pids, ts) in self._cached_pids_by_node.items()
                if pids and (now_after - ts) <= _BORROWER_PID_STALE_TTL_S
            }

    def _pick_target_node(
        self,
        ctx: Any,
        requested_node: str | None,
        requested_gpu: int | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        entries = self._resolve_node_entries(ctx)
        if not entries:
            raise RuntimeError("No preemption-enabled compute nodes are configured")
        if requested_node:
            found = self._find_node_entry(ctx, requested_node)
            if found is None:
                raise KeyError(f"Preemption is not enabled on node: {requested_node}")
            return found

        # Auto-pick an available node (preferring one with an eligible IDLE_FREE GPU)
        status = self.get_cluster_status(ctx)
        for nst in status.get("nodes") or []:
            if not nst.get("available"):
                continue
            for g in nst.get("gpus") or []:
                if not g.get("eligible"):
                    continue
                if requested_gpu is not None and int(g.get("index", -1)) != requested_gpu:
                    continue
                if g.get("state") == GpuPreemptState.IDLE_FREE.value:
                    found = self._find_node_entry(ctx, str(nst["nodeId"]))
                    if found is not None:
                        return found
        for nst in status.get("nodes") or []:
            if nst.get("available"):
                found = self._find_node_entry(ctx, str(nst["nodeId"]))
                if found is not None:
                    return found
        return entries[0]

    def submit_borrow(
        self,
        ctx: Any,
        payload: Mapping[str, Any],
        *,
        user: str | None = None,
    ) -> dict[str, Any]:
        name = validate_job_name(str(payload.get("name") or ""))
        command = str(payload.get("command") or "").strip()
        if not command or "\x00" in command:
            raise ValueError("command is required and must not contain NUL bytes")

        req_node = str(payload.get("node") or "").strip() or None
        raw_gpu = payload.get("gpuIndex", payload.get("gpu_index"))
        req_gpu: int | None = None
        if raw_gpu is not None and raw_gpu != "":
            req_gpu = parse_strict_int(raw_gpu, "gpuIndex")
            if req_gpu < 0 or req_gpu > 128:
                raise ValueError(f"Invalid gpuIndex: {req_gpu}")

        workdir = validate_workdir(payload.get("workdir"))
        log_path = validate_log_path(payload.get("logPath", payload.get("log_path")), label="logPath")
        raw_auto_requeue = payload["autoRequeue"] if "autoRequeue" in payload else payload.get("auto_requeue", True)
        auto_requeue = parse_strict_bool(raw_auto_requeue, "autoRequeue", default=True)
        raw_allow_disabled = (
            payload["allowQueueIfDisabled"]
            if "allowQueueIfDisabled" in payload
            else payload.get("allow_queue_if_disabled", False)
        )
        allow_queue_if_disabled = parse_strict_bool(
            raw_allow_disabled,
            "allowQueueIfDisabled",
            default=False,
        )
        clean_env = sanitize_borrow_env(payload.get("env"))

        node_desc, pcfg = self._pick_target_node(ctx, req_node, req_gpu)
        nid = str(node_desc["id"])

        data = self._call_node_control(
            ctx,
            node_desc,
            pcfg,
            {
                "action": "SUBMIT_BORROW",
                "name": name,
                "command": command,
                "gpu_index": req_gpu,
                "workdir": workdir,
                "log_path": log_path,
                "auto_requeue": auto_requeue,
                "allow_queue_if_disabled": allow_queue_if_disabled,
                "user": user or "rexp",
                "env": clean_env,
            },
            timeout_s=20.0,
        )
        bid = str(data.get("borrowId") or "")
        if bid:
            with self._lock:
                self._record_borrow_node_locked(bid, nid)
        data["node"] = nid
        if isinstance(data.get("job"), dict):
            data["job"]["node"] = nid
        self._invalidate_status_cache()
        try:
            self.get_cluster_status(ctx, force_refresh=True)
        except Exception:
            pass
        return data

    def _resolve_node_for_borrow(self, ctx: Any, borrow_id: str, node_hint: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        if node_hint:
            found = self._find_node_entry(ctx, node_hint)
            if found is None:
                raise KeyError(f"Preemption is not enabled on node: {node_hint}")
            return found
        with self._lock:
            cached = self._borrow_node_map.get(borrow_id)
        if cached:
            found = self._find_node_entry(ctx, cached)
            if found is not None:
                return found
        # Refresh cluster status to locate borrow_id across nodes
        status = self.get_cluster_status(ctx)
        for bj in status.get("borrowJobs") or []:
            if str(bj.get("borrowId") or "") == borrow_id:
                found = self._find_node_entry(ctx, str(bj.get("node") or ""))
                if found is not None:
                    return found
        raise KeyError(f"Borrow job not found: {borrow_id}")

    def cancel_borrow(self, ctx: Any, borrow_id: str, *, node: str | None = None) -> dict[str, Any]:
        bid = str(borrow_id or "").strip()
        if not bid or "/" in bid or ".." in bid:
            raise ValueError(f"Invalid borrow_id: {borrow_id!r}")
        node_desc, pcfg = self._resolve_node_for_borrow(ctx, bid, node)
        nid = str(node_desc["id"])
        data = self._call_node_control(ctx, node_desc, pcfg, {"action": "CANCEL_BORROW", "borrow_id": bid}, timeout_s=30.0)
        data["node"] = nid
        data.setdefault("borrowId", bid)
        data.setdefault("state", BorrowJobState.CANCELLED.value)
        data.setdefault("suspendBeforeKill", False)
        self._invalidate_status_cache()
        try:
            self.get_cluster_status(ctx, force_refresh=True)
        except Exception:
            pass
        return data

    def get_borrow_logs(
        self,
        ctx: Any,
        borrow_id: str,
        *,
        lines: int = 200,
        node: str | None = None,
    ) -> dict[str, Any]:
        bid = str(borrow_id or "").strip()
        if not bid or "/" in bid or ".." in bid:
            raise ValueError(f"Invalid borrow_id: {borrow_id!r}")
        clamped = max(1, min(2000, int(lines)))
        node_desc, pcfg = self._resolve_node_for_borrow(ctx, bid, node)
        nid = str(node_desc["id"])
        data = self._call_node_control(
            ctx,
            node_desc,
            pcfg,
            {"action": "BORROW_LOGS", "borrow_id": bid, "lines": clamped},
            timeout_s=15.0,
        )
        data["node"] = nid
        data.setdefault("borrowId", bid)
        return data

    def reclaim_gpu(
        self,
        ctx: Any,
        node: str,
        gpu_index: int,
        *,
        reason: str = "admin_reclaim",
    ) -> dict[str, Any]:
        found = self._find_node_entry(ctx, node)
        if found is None:
            raise KeyError(f"Preemption is not enabled on node: {node}")
        node_desc, pcfg = found
        nid = str(node_desc["id"])
        try:
            data = self._call_node_control(
                ctx,
                node_desc,
                pcfg,
                {
                    "action": "RECLAIM",
                    "gpu_index": int(gpu_index),
                    "reason": str(reason or "admin_reclaim"),
                    "trigger": "admin_api",
                },
                timeout_s=45.0,
            )
            data["node"] = nid
            return data
        finally:
            self._invalidate_status_cache()
            try:
                self.get_cluster_status(ctx, force_refresh=True)
            except Exception:
                pass


class MockPreemptionPlugin:
    """Deterministic in-memory `PreemptionHook` for `--mock` mode & Playwright UI smoke tests."""

    id = "cuda-checkpoint"
    name = "Mock Transparent GPU Borrowing Simulator"
    version = "0.3.0"
    description = "模拟事件触发借卡状态（含借卡运行中、已冻结任务、近期回收事件与可交互提交/取消/日志/回收）。"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        now = _now_ms()
        self._nodes: dict[str, dict[str, Any]] = {
            "node-flagship": {
                "nodeId": "node-flagship",
                "slurmNode": "node-flagship",
                "available": True,
                "isolationMode": "systemd-cgroup",
                "memAvailableMiB": 196608,
                "memReserveMiB": 8192,
                "cudaCheckpointAvailable": True,
                "gateLibAvailable": True,
                "error": None,
                "gpus": [
                    {
                        "index": 0,
                        "state": GpuPreemptState.BORROWED_FROM_OWNER.value,
                        "eligible": True,
                        "disabledReason": None,
                        "ownerJobId": "104",
                        "ownerPid": 20101,
                        "ownerVramMiB": 8192,
                        "ownerIdleStreakSec": 185.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": 240.0,
                        "borrowerJobId": "brw-mock-001",
                        "borrowerName": "eval-mmlu-borrow",
                        "borrowerPid": 31001,
                        "borrowerState": BorrowJobState.RUNNING.value,
                        "lastReclaimMs": 4210,
                        "lastReclaimTrigger": "cuda_gate",
                    },
                    {
                        "index": 1,
                        "state": GpuPreemptState.DISABLED.value,
                        "eligible": False,
                        "disabledReason": "external_process:dave_pid20109",
                        "ownerJobId": None,
                        "ownerPid": None,
                        "ownerVramMiB": 0,
                        "ownerIdleStreakSec": 0.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": None,
                        "lastReclaimTrigger": None,
                    },
                    {
                        "index": 2,
                        "state": GpuPreemptState.OWNER_ACTIVE.value,
                        "eligible": True,
                        "disabledReason": None,
                        "ownerJobId": "102",
                        "ownerPid": 20102,
                        "ownerVramMiB": 12288,
                        "ownerIdleStreakSec": 12.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": None,
                        "lastReclaimTrigger": None,
                    },
                    {
                        "index": 3,
                        "state": GpuPreemptState.IDLE_FREE.value,
                        "eligible": True,
                        "disabledReason": None,
                        "ownerJobId": None,
                        "ownerPid": None,
                        "ownerVramMiB": 0,
                        "ownerIdleStreakSec": 0.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": None,
                        "lastReclaimTrigger": None,
                    },
                ],
            },
            "node-main": {
                "nodeId": "node-main",
                "slurmNode": "node-main",
                "available": True,
                "isolationMode": "systemd-cgroup",
                "memAvailableMiB": 262144,
                "memReserveMiB": 8192,
                "cudaCheckpointAvailable": True,
                "gateLibAvailable": True,
                "error": None,
                "gpus": [
                    {
                        "index": i,
                        "state": (
                            GpuPreemptState.OWNER_ACTIVE.value
                            if i < 4
                            else (GpuPreemptState.DISABLED.value if i in (5, 7) else GpuPreemptState.IDLE_FREE.value)
                        ),
                        "eligible": i not in (5, 7),
                        "disabledReason": (
                            "external_process:alice_pid18204"
                            if i == 5
                            else ("external_process:carol_pid18299" if i == 7 else None)
                        ),
                        "ownerJobId": "101" if i < 4 else None,
                        "ownerPid": (10801 + i) if i < 4 else None,
                        "ownerVramMiB": 14336 if i < 4 else 0,
                        "ownerIdleStreakSec": 0.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": 5340 if i == 4 else None,
                        "lastReclaimTrigger": "slurm_prolog" if i == 4 else None,
                    }
                    for i in range(8)
                ],
            },
            "node-mixed-a": {
                "nodeId": "node-mixed-a",
                "slurmNode": "node-mixed-a",
                "available": True,
                "isolationMode": "env-pgid",
                "memAvailableMiB": 98304,
                "memReserveMiB": 8192,
                "cudaCheckpointAvailable": True,
                "gateLibAvailable": True,
                "error": None,
                "gpus": [
                    {
                        "index": 0,
                        "state": GpuPreemptState.DISABLED.value,
                        "eligible": False,
                        "disabledReason": "hardware_fault",
                        "ownerJobId": None,
                        "ownerPid": None,
                        "ownerVramMiB": 0,
                        "ownerIdleStreakSec": 0.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": None,
                        "lastReclaimTrigger": None,
                    },
                    {
                        "index": 1,
                        "state": GpuPreemptState.DISABLED.value,
                        "eligible": False,
                        "disabledReason": "external_process:researcher_pid13138",
                        "ownerJobId": None,
                        "ownerPid": None,
                        "ownerVramMiB": 0,
                        "ownerIdleStreakSec": 0.0,
                        "effectiveMinIdleSec": 60.0,
                        "predictedIdleSec": None,
                        "borrowerJobId": None,
                        "borrowerName": None,
                        "borrowerPid": None,
                        "borrowerState": None,
                        "lastReclaimMs": None,
                        "lastReclaimTrigger": None,
                    },
                ],
            },
        }
        self._jobs: dict[str, dict[str, Any]] = {
            "brw-mock-001": {
                "borrowId": "brw-mock-001",
                "name": "eval-mmlu-borrow",
                "node": "node-flagship",
                "gpuIndex": 0,
                "state": BorrowJobState.RUNNING.value,
                "command": "python eval_mmlu.py --batch-size 16",
                "workdir": "/tmp/rexp-mock-work",
                "logPath": "/var/log/rexp-preempt/brw-mock-001.log",
                "user": "researcher",
                "autoRequeue": True,
                "pid": 31001,
                "freezeCount": 0,
                "everRestored": False,
                "lastReclaimMs": 4210,
                "lastError": None,
                "createdAt": now - 600_000,
                "startedAt": now - 580_000,
                "updatedAt": now - 5_000,
                "finishedAt": None,
            },
            "brw-mock-002": {
                "borrowId": "brw-mock-002",
                "name": "embed-index-borrow",
                "node": "node-main",
                "gpuIndex": 4,
                "state": BorrowJobState.FROZEN.value,
                "command": "python build_embeddings.py --shard 2",
                "workdir": "/tmp/rexp-mock-work",
                "logPath": "/var/log/rexp-preempt/brw-mock-002.log",
                "user": "researcher",
                "autoRequeue": True,
                "pid": 31002,
                "freezeCount": 1,
                "everRestored": False,
                "lastReclaimMs": 5340,
                "lastError": None,
                "createdAt": now - 1_200_000,
                "startedAt": now - 1_100_000,
                "updatedAt": now - 120_000,
                "finishedAt": None,
            },
        }
        self._logs: dict[str, list[str]] = {
            "brw-mock-001": [
                "[rexp-preempt] launched borrower brw-mock-001 on node-flagship GPU 0",
                "[eval] loaded checkpoint weights in 1.4s (VRAM 6144 MiB)",
                "[eval] batch 12/40 acc=0.784",
                "[eval] batch 24/40 acc=0.791",
            ],
            "brw-mock-002": [
                "[rexp-preempt] launched borrower brw-mock-002 on node-main GPU 4",
                "[embed] encoded 128000/256000 docs",
                "[rexp-preempt] frozen into host RAM on Owner CUDA event (reclaim 5340ms)",
            ],
        }
        self._events: list[dict[str, Any]] = [
            {
                "ts": now - 120_000,
                "node": "node-main",
                "gpuIndex": 4,
                "event": "RECLAIM",
                "trigger": "slurm_prolog",
                "durationMs": 5340,
                "borrowId": "brw-mock-002",
                "ownerJobId": None,
                "detail": "Slurm Prolog reclaimed GPU 4; froze borrower brw-mock-002 (0 MiB VRAM)",
            }
        ]
        self._next_pid = 31010

    def sync_store_overlay(self, store: Any) -> None:
        if store is None or not hasattr(store, "update_preemption_state"):
            return
        with self._lock:
            for nid, nst in self._nodes.items():
                store.update_preemption_state(nid, _gpu_overlay_from_node_status(nst))

    # PreemptionHook methods
    def check_memory_headroom(
        self,
        node: str,
        required_mb: int,
        *,
        mem_multiplier: float = 1.5,
    ) -> dict[str, Any]:
        """Verify simulated node host `MemAvailable >= int(mem_multiplier * required_mb) + mem_reserve_mib`."""
        with self._lock:
            nst = self._nodes.get(node)
            vram = max(0, int(required_mb))
            if not nst:
                return {"ok": False, "node": node, "requiredMiB": vram, "reason": "node_not_found"}
            avail = int(nst["memAvailableMiB"])
            reserve = int(nst["memReserveMiB"])
            mult = max(1.0, float(mem_multiplier))
            needed = int(mult * vram) + reserve
            return {
                "ok": avail >= needed,
                "node": node,
                "memAvailableMiB": avail,
                "requiredMiB": needed,
                "requiredVramMiB": vram,
                "memReserveMiB": reserve,
                "memMultiplier": mult,
                "reason": None if avail >= needed else "insufficient_mem",
            }

    def freeze_job_gpu(
        self,
        job_id: str,
        node: str,
        gpu_index: int,
        *,
        min_mem_available_mb: int = 0,
    ) -> dict[str, Any]:
        """Reclaim `gpu_index` on `node` (freezing any active borrower after optional memory headroom check)."""
        if min_mem_available_mb > 0:
            hr = self.check_memory_headroom(node, min_mem_available_mb)
            if not hr.get("ok"):
                raise RuntimeError(f"Host memory headroom check failed: {hr.get('reason')}")
        return self.reclaim_gpu(None, node, gpu_index, reason=f"freeze_job_gpu:{job_id}")

    def restore_job_gpu(self, job_id: str, node: str, gpu_index: int) -> dict[str, Any]:
        """Release simulated owner reservation on `node`/`gpu_index` so any frozen borrower can resume."""
        return {"node": node, "gpuIndex": gpu_index, "jobId": job_id, "restored": True}

    def get_active_borrower_pids_by_node(
        self,
        _ctx: Any,
        *,
        max_age_s: float = 10.0,
        force: bool = False,
    ) -> dict[str, set[int]]:
        _ = (max_age_s, force)
        out: dict[str, set[int]] = {}
        with self._lock:
            for job in self._jobs.values():
                if job["state"] in (BorrowJobState.RUNNING.value, BorrowJobState.FROZEN.value) and job.get("pid"):
                    out.setdefault(job["node"], set()).add(int(job["pid"]))
        return out

    def get_cluster_status(self, ctx: Any) -> dict[str, Any]:
        store = getattr(ctx, "store", None) if ctx is not None else None
        if store is not None:
            self.sync_store_overlay(store)
        with self._lock:
            return {
                "enabled": True,
                "nodes": copy.deepcopy(list(self._nodes.values())),
                "borrowJobs": copy.deepcopy(sorted(self._jobs.values(), key=lambda j: int(j["createdAt"]), reverse=True)),
                "recentEvents": copy.deepcopy(self._events[:50]),
            }

    def submit_borrow(
        self,
        ctx: Any,
        payload: Mapping[str, Any],
        *,
        user: str | None = None,
    ) -> dict[str, Any]:
        name = validate_job_name(str(payload.get("name") or ""))
        command = str(payload.get("command") or "").strip()
        if not command or "\x00" in command:
            raise ValueError("command is required and must not contain NUL bytes")

        req_node = str(payload.get("node") or "").strip() or None
        raw_gpu = payload.get("gpuIndex", payload.get("gpu_index"))
        req_gpu: int | None = None
        if raw_gpu is not None and raw_gpu != "":
            req_gpu = parse_strict_int(raw_gpu, "gpuIndex")
        workdir = validate_workdir(payload.get("workdir")) or "/tmp/rexp-mock-work"
        sanitize_borrow_env(payload.get("env"))
        raw_auto_requeue = payload["autoRequeue"] if "autoRequeue" in payload else payload.get("auto_requeue", True)
        auto_requeue = parse_strict_bool(raw_auto_requeue, "autoRequeue", default=True)
        raw_allow_disabled = (
            payload["allowQueueIfDisabled"]
            if "allowQueueIfDisabled" in payload
            else payload.get("allow_queue_if_disabled", False)
        )
        allow_queue_if_disabled = parse_strict_bool(
            raw_allow_disabled,
            "allowQueueIfDisabled",
            default=False,
        )

        with self._lock:
            target_node_id = req_node
            target_gpu_obj: dict[str, Any] | None = None
            if target_node_id:
                if target_node_id not in self._nodes:
                    raise KeyError(f"Preemption node not found: {target_node_id}")
                gpus = self._nodes[target_node_id]["gpus"]
                if req_gpu is not None:
                    target_gpu_obj = next((g for g in gpus if g["index"] == req_gpu), None)
                    if target_gpu_obj is None:
                        raise ValueError(f"GPU {req_gpu} not found on {target_node_id}")
                    if (
                        target_gpu_obj.get("state") == GpuPreemptState.DISABLED.value
                        or not target_gpu_obj["eligible"]
                    ):
                        disabled_reason = str(target_gpu_obj.get("disabledReason") or "disabled")
                        if disabled_reason in ("excluded_by_config", "hardware_fault"):
                            raise ValueError(f"GPU {req_gpu} is ineligible ({disabled_reason})")
                        if not allow_queue_if_disabled:
                            raise GpuDisabledError(
                                f"GPU_DISABLED: GPU {req_gpu} on {target_node_id} is currently disabled ({disabled_reason})",
                                gpu_index=req_gpu,
                                disabled_reason=disabled_reason,
                            )
                else:
                    target_gpu_obj = next(
                        (g for g in gpus if g["eligible"] and g["state"] == GpuPreemptState.IDLE_FREE.value), None
                    )
            else:
                for nid, nst in self._nodes.items():
                    for g in nst["gpus"]:
                        if g["eligible"] and g["state"] == GpuPreemptState.IDLE_FREE.value:
                            if req_gpu is None or g["index"] == req_gpu:
                                target_node_id = nid
                                target_gpu_obj = g
                                break
                    if target_node_id:
                        break
                if not target_node_id:
                    target_node_id = "node-flagship"

            bid = f"brw-mock-{uuid.uuid4().hex[:6]}"
            now = _now_ms()
            log_path = f"/var/log/rexp-preempt/{bid}.log"
            can_start = target_gpu_obj is not None and target_gpu_obj["state"] == GpuPreemptState.IDLE_FREE.value
            state = BorrowJobState.RUNNING.value if can_start else BorrowJobState.QUEUED.value
            pid = None
            assigned_gpu = target_gpu_obj["index"] if target_gpu_obj is not None else req_gpu
            if can_start and target_gpu_obj is not None:
                self._next_pid += 1
                pid = self._next_pid
                target_gpu_obj["state"] = GpuPreemptState.BORROWED_FROM_FREE.value
                target_gpu_obj["borrowerJobId"] = bid
                target_gpu_obj["borrowerName"] = name
                target_gpu_obj["borrowerPid"] = pid
                target_gpu_obj["borrowerState"] = BorrowJobState.RUNNING.value

            job = {
                "borrowId": bid,
                "name": name,
                "node": target_node_id,
                "gpuIndex": assigned_gpu,
                "state": state,
                "command": command,
                "workdir": workdir,
                "logPath": log_path,
                "user": user or "researcher",
                "autoRequeue": auto_requeue,
                "pid": pid,
                "freezeCount": 0,
                "everRestored": False,
                "lastReclaimMs": None,
                "lastError": None,
                "createdAt": now,
                "startedAt": now if can_start else None,
                "updatedAt": now,
                "finishedAt": None,
            }
            self._jobs[bid] = job
            self._logs[bid] = [
                f"[rexp-preempt] submitted mock borrow job {bid} ({name}) on {target_node_id} GPU {assigned_gpu}",
                f"[rexp-preempt] state={state} command={command}",
            ]
            self._events.insert(
                0,
                {
                    "ts": now,
                    "node": target_node_id,
                    "gpuIndex": assigned_gpu,
                    "event": "START_BORROW" if can_start else "SUBMIT_BORROW",
                    "trigger": "api",
                    "durationMs": None,
                    "borrowId": bid,
                    "ownerJobId": None,
                    "detail": f"Submitted borrow job '{name}'",
                },
            )
            job_copy = copy.deepcopy(job)

        if ctx is not None and getattr(ctx, "store", None) is not None:
            self.sync_store_overlay(ctx.store)
        return {
            "borrowId": bid,
            "name": name,
            "node": target_node_id,
            "gpuIndex": assigned_gpu,
            "state": state,
            "logPath": log_path,
            "job": job_copy,
        }

    def cancel_borrow(self, ctx: Any, borrow_id: str, *, node: str | None = None) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(borrow_id)
            if job is None:
                raise KeyError(f"Borrow job not found: {borrow_id}")
            if node and job["node"] != node:
                raise KeyError(f"Borrow job {borrow_id} not found on node {node}")
            was_active = job["state"] in (BorrowJobState.RUNNING.value, BorrowJobState.FROZEN.value)
            now = _now_ms()
            job["state"] = BorrowJobState.CANCELLED.value
            job["pid"] = None
            job["finishedAt"] = now
            job["updatedAt"] = now
            nst = self._nodes.get(job["node"])
            if nst:
                for g in nst["gpus"]:
                    if g.get("borrowerJobId") == borrow_id:
                        g["borrowerJobId"] = None
                        g["borrowerName"] = None
                        g["borrowerPid"] = None
                        g["borrowerState"] = None
                        g["state"] = (
                            GpuPreemptState.OWNER_ACTIVE.value
                            if g.get("ownerJobId")
                            else GpuPreemptState.IDLE_FREE.value
                        )
            self._events.insert(
                0,
                {
                    "ts": now,
                    "node": job["node"],
                    "gpuIndex": job["gpuIndex"],
                    "event": "CANCEL_BORROW",
                    "trigger": "api",
                    "durationMs": None,
                    "borrowId": borrow_id,
                    "ownerJobId": None,
                    "detail": f"Cancelled borrow job {borrow_id}",
                },
            )
            res = {
                "borrowId": borrow_id,
                "node": job["node"],
                "state": BorrowJobState.CANCELLED.value,
                "suspendBeforeKill": was_active,
            }
        if ctx is not None and getattr(ctx, "store", None) is not None:
            self.sync_store_overlay(ctx.store)
        return res

    def get_borrow_logs(
        self,
        _ctx: Any,
        borrow_id: str,
        *,
        lines: int = 200,
        node: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(borrow_id)
            if job is None:
                raise KeyError(f"Borrow job not found: {borrow_id}")
            if node and job["node"] != node:
                raise KeyError(f"Borrow job {borrow_id} not found on node {node}")
            all_lines = list(self._logs.get(borrow_id) or [])
            clamped = max(1, min(2000, int(lines)))
            tail = all_lines[-clamped:]
            return {
                "borrowId": borrow_id,
                "node": job["node"],
                "path": job["logPath"],
                "lines": len(tail),
                "content": "\n".join(tail) + ("\n" if tail else ""),
                "truncated": len(all_lines) > clamped,
            }

    def reclaim_gpu(
        self,
        ctx: Any,
        node: str,
        gpu_index: int,
        *,
        reason: str = "admin_reclaim",
    ) -> dict[str, Any]:
        with self._lock:
            nst = self._nodes.get(node)
            if nst is None:
                raise KeyError(f"Preemption node not found: {node}")
            gpu = next((g for g in nst["gpus"] if g["index"] == int(gpu_index)), None)
            if gpu is None:
                raise KeyError(f"GPU {gpu_index} not found on {node}")
            now = _now_ms()
            bid = gpu.get("borrowerJobId")
            reclaimed = False
            if bid and bid in self._jobs:
                job = self._jobs[bid]
                job["state"] = BorrowJobState.FROZEN.value
                job["freezeCount"] = int(job.get("freezeCount") or 0) + 1
                job["lastReclaimMs"] = 3850
                job["updatedAt"] = now
                gpu["borrowerJobId"] = None
                gpu["borrowerName"] = None
                gpu["borrowerPid"] = None
                gpu["borrowerState"] = None
                gpu["lastReclaimMs"] = 3850
                gpu["lastReclaimTrigger"] = "admin_api"
                gpu["state"] = (
                    GpuPreemptState.OWNER_ACTIVE.value if gpu.get("ownerJobId") else GpuPreemptState.IDLE_FREE.value
                )
                self._events.insert(
                    0,
                    {
                        "ts": now,
                        "node": node,
                        "gpuIndex": int(gpu_index),
                        "event": "RECLAIM",
                        "trigger": "admin_api",
                        "durationMs": 3850,
                        "borrowId": bid,
                        "ownerJobId": gpu.get("ownerJobId"),
                        "detail": reason,
                    },
                )
                reclaimed = True
            res = {
                "node": node,
                "gpuIndex": int(gpu_index),
                "reclaimed": reclaimed,
                "durationMs": 3850 if reclaimed else 0,
                "state": gpu["state"],
            }
        if ctx is not None and getattr(ctx, "store", None) is not None:
            self.sync_store_overlay(ctx.store)
        return res
