"""Module 3: Unified Slurm 26.11 Jobs, Logs, GPU/Precision Picker, and Single-GPU Drain/Resume API."""
from __future__ import annotations

import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import errno
import math
import os
from pathlib import Path
import posixpath
try:
    import pwd
except ImportError:  # pragma: no cover - Windows
    pwd = None  # type: ignore[assignment]
import re
import secrets
import shlex
import shutil
import socket
import stat
import tempfile
import threading
import time
from typing import Any, Callable, Collection, Mapping, Sequence
from urllib.parse import unquote as _url_unquote
import weakref

from rexp.hub.job_staging import (
    DEFAULT_MAX_STAGE_BYTES,
    DEFAULT_STAGE_TTL_S,
    JobStageError,
    JobStageStore,
    StageDownloadServer,
    build_staged_job_command,
    validate_stage_id,
)

from rexp.hub.kernel.contracts import (
    ExternalThresholdPolicy,
    SubmitJobSpec,
    build_allowed_log_roots,
    build_safe_remote_log_tail_cmd,
    evaluate_node_free_vram,
    extract_external_threshold_overrides,
    is_container_rexp_comment,
    is_safe_local_log_path,
    is_safe_remote_log_path,
    is_strictly_pending_slurm_job,
    is_terminal_state,
    merge_rexp_user_comment,
    ok_envelope,
    parse_external_threshold_policy,
    parse_finite_float,
    parse_min_free_vram_gb,
    parse_rexp_comment,
    parse_strict_bool,
    parse_strict_int,
    read_local_log_tail,
    validate_gpu_index,
    validate_job_comment,
    validate_job_id,
    validate_node_list,
    validate_slurm_ident,
    validate_time_limit,
)
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ownership import (
    caller_identity,
    is_auth_enforced_non_admin,
    list_caller_node_bindings,
    resolve_caller_identities,
    resolve_node_aliases,
)
from rexp.hub.plugins.modules.account_bindings import _HUB_PROTECTED_USERS
from rexp.hub.plugins.schedulers.drain_guard import (
    HARDWARE_FAULT_PREFIX,
    MANUAL_EXCLUDE_PREFIX,
    SingleGpuDrainGuard,
)
from rexp.hub.plugins.schedulers.slurm import (
    ContainerSpec,
    JobNotPendingError,
    _UNAVAILABLE_NODE_STATES,
    _dir_is_same_or_inside,
    _expand_slurm_path_tokens,
    _normalize_dir_for_compare,
    _validate_clean_posix_container_path,
    attach_container_spec,
    build_interactive_session_info,
    build_pyxis_srun_command,
    collect_hub_protected_dirs,
    derive_sqsh_filename,
    expand_slurm_hostlist,
    is_forbidden_container_host_path,
    is_hub_sensitive_log_path,
    is_safe_cloud_user_nvme_dir,
    is_safe_default_workdir_log_root,
    normalize_enroot_import_uri,
    resolve_default_slurm_log_dir,
    resolve_local_os_user,
    validate_container_image,
)

# Known architecture capabilities per normalized Slurm gpuType for accurate
# heterogeneous node filtering (Contract 4).
GPU_TYPE_FEATURES: dict[str, list[str]] = {
    "v100": ["fp16", "vram32g"],
    "v100_16g": ["fp16", "vram16g"],
    "v100_32g": ["fp16", "vram32g"],
    "rtx2080ti": ["fp16", "vram22g"],
    "rtx3090": ["fp16", "bf16", "vram24g"],
    "rtx4070s": ["fp16", "bf16", "fp8", "vram12g"],
    "rtx4080s": ["fp16", "bf16", "fp8", "vram32g"],
    "rtx4090": ["fp16", "bf16", "fp8", "vram24g"],
    "rtx4090d": ["fp16", "bf16", "fp8", "vram24g"],
    "rtx5090": ["fp16", "bf16", "fp8", "fp4", "vram32g"],
    "rtx_pro_6000": ["fp16", "bf16", "fp8", "fp4", "vram96g"],
    "bw1000": ["fp16", "bf16", "vram64g"],
    "l40s": ["fp16", "bf16", "fp8", "vram48g"],
    "a100": ["fp16", "bf16", "vram80g"],
    "a100_40g": ["fp16", "bf16", "vram40g"],
    "a100_80g": ["fp16", "bf16", "vram80g"],
    "h100": ["fp16", "bf16", "fp8", "vram80g"],
    "h800": ["fp16", "bf16", "fp8", "vram80g"],
}

_FAULTY_GPU_TYPE_SUFFIXES = ("_faulty", "_broken", "_disabled")


def _require_scheduler(ctx: Any) -> Any:
    sched = ctx.get_scheduler()
    if sched is None:
        raise RouteError(503, "No scheduler plugin is enabled", code="SCHEDULER_UNAVAILABLE")
    return sched


def _require_authenticated(req: dict[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_admin(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")
    return user


def _require_writer(req: dict[str, Any]) -> Any:
    """Allow write actions for non-viewer authenticated callers (default `none` is admin)."""
    user = _require_authenticated(req)
    if getattr(user, "role", None) == "viewer":
        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")
    return user


def _is_fault_only_gpu_type(gtype: str, total_count: int, drained_gpus: list[dict[str, Any]]) -> bool:
    low = str(gtype or "").strip().lower()
    if any(low.endswith(sfx) for sfx in _FAULTY_GPU_TYPE_SUFFIXES):
        return True
    if total_count <= 0:
        return True
    hw_fault_count = sum(
        1
        for d in drained_gpus
        if str(d.get("gpuType") or "").strip().lower() == low
        and str(d.get("reason") or "").strip().lower().startswith(HARDWARE_FAULT_PREFIX)
    )
    return hw_fault_count >= total_count


def _check_slurm_node_registered_for_gpu_op(
    slurm_node: str,
    slurm_nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    matched = next((n for n in slurm_nodes if n.get("name") == slurm_node), None)
    if matched is None:
        raise RouteError(
            409,
            f"Slurm node '{slurm_node}' is not registered/responding (NOT_FOUND); "
            "start slurmd on this node before single-GPU Drain/Resume, or use static GPU exclusion in Host settings",
            code="SLURM_NODE_UNAVAILABLE",
        )
    states = [str(s).strip().upper() for s in (matched.get("state") or []) if str(s).strip()]
    norm_states = {s.rstrip("*+~#$@^!") for s in states}
    active_states = {"IDLE", "MIXED", "ALLOCATED", "COMPLETING"}
    never_booted = (
        "bootTime" in matched
        and matched.get("bootTime") is None
        and not (norm_states & active_states)
    )
    if ("UNKNOWN" in norm_states) or ("NOT_RESPONDING" in norm_states) or never_booted:
        state_desc = ",".join(states) or "UNKNOWN"
        raise RouteError(
            409,
            f"Slurm node '{slurm_node}' is not registered/responding ({state_desc}); "
            "start slurmd on this node before single-GPU Drain/Resume, or use static GPU exclusion in Host settings",
            code="SLURM_NODE_UNAVAILABLE",
        )
    return matched


def _resolve_target_slurm_node_and_gpu(
    ctx: Any,
    raw_node: str,
    requested_idx: int,
    *,
    index_space: str = "physical",
    slurm_nodes: list[dict[str, Any]] | None = None,
) -> tuple[str, int, int | None]:
    """Resolve `:node` (store node ID or Slurm node name) and translate GPU index."""
    mapping = ctx.store.get_node_gpu_mapping(raw_node)
    slurm_node_name = str(mapping.get("slurmNode") or raw_node)
    slurm_total = None
    if slurm_nodes:
        matched_sn = next((n for n in slurm_nodes if n.get("name") == slurm_node_name), None)
        if matched_sn and matched_sn.get("gpusTotal"):
            slurm_total = int(matched_sn["gpusTotal"])
            mapping = ctx.store.get_node_gpu_mapping(raw_node, slurm_total_gpus=slurm_total)

    if index_space == "slurm":
        return slurm_node_name, requested_idx, mapping["slurmToPhysical"].get(requested_idx)
    if mapping["nodeId"] is not None:
        if requested_idx in mapping["excludedGpus"]:
            raise RouteError(
                409,
                f"Physical GPU {requested_idx} on {slurm_node_name} is statically excluded (hardware_fault) and not managed by Slurm",
                code="EXCLUDED_GPU",
            )
        if mapping["physicalToSlurm"]:
            if requested_idx not in mapping["physicalToSlurm"]:
                raise RouteError(
                    400,
                    f"Physical GPU {requested_idx} on {slurm_node_name} has no mapped Slurm GRES index",
                    code="UNMAPPED_GPU_INDEX",
                )
            return slurm_node_name, mapping["physicalToSlurm"][requested_idx], requested_idx
    return slurm_node_name, requested_idx, requested_idx


def _extract_job_gpu_metrics(
    job: Mapping[str, Any],
    runtime_map: Mapping[str, Mapping[str, Any]],
    *,
    now_ms: int | None = None,
) -> tuple[list[dict[str, Any]], float | None, float | None, float | None]:
    """Join live per-GPU SM/VRAM/power telemetry onto a running Slurm job."""
    if not runtime_map or str(job.get("state") or "").strip().lower() != "running":
        return [], None, None, None
    jid = str(job.get("jobId") or "").strip()
    if not jid:
        return [], None, None, None

    eff_now_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
    job_start_ms = 0
    raw_start = job.get("startTime")
    if raw_start is not None and not isinstance(raw_start, bool):
        st_f = parse_finite_float(raw_start)
        if st_f is not None and st_f > 0:
            job_start_ms = int(st_f) if st_f >= 1e11 else int(st_f * 1000)

    job_nodes: list[str] = []
    for raw_n in job.get("nodeList") or ():
        n_str = str(raw_n or "").strip()
        if n_str and n_str not in job_nodes:
            job_nodes.append(n_str)
    bh = str(job.get("batchHost") or "").strip()
    if bh and bh not in job_nodes:
        job_nodes.append(bh)
    if not job_nodes:
        raw_nodes_field = str(job.get("nodes") or "").strip()
        if raw_nodes_field and raw_nodes_field in runtime_map:
            job_nodes.append(raw_nodes_field)
    if not job_nodes:
        return [], None, None, None

    alloc_by_node = job.get("allocatedGpuIndicesByNode")
    raw_alloc_indices = job.get("allocatedGpuIndices") or []

    def _to_int_set(vals: Any) -> set[int]:
        res: set[int] = set()
        if isinstance(vals, (list, tuple, set)):
            for v in vals:
                if isinstance(v, bool):
                    continue
                if isinstance(v, int):
                    res.add(v)
                elif isinstance(v, str) and v.strip().isdigit():
                    res.add(int(v.strip()))
        return res

    metrics: list[dict[str, Any]] = []
    seen_gpu_keys: set[tuple[str, int]] = set()
    for nname in job_nodes:
        rt_entry = runtime_map.get(nname)
        if not isinstance(rt_entry, Mapping):
            continue
        raw_updated = rt_entry.get("gpuUpdatedAt")
        try:
            gpu_updated_at = (
                int(raw_updated)
                if (raw_updated is not None and not isinstance(raw_updated, bool))
                else 0
            )
        except (TypeError, ValueError):
            gpu_updated_at = 0
        if gpu_updated_at <= 0:
            continue
        if (eff_now_ms - gpu_updated_at) > 120_000:
            continue
        if job_start_ms > 0 and gpu_updated_at < job_start_ms:
            continue

        gpus = rt_entry.get("gpus") or []
        gpu_owners = rt_entry.get("gpuOwners") or {}
        has_explicit_mapping = bool(rt_entry.get("hasExplicitMapping"))
        has_excluded_gpus = bool(rt_entry.get("excludedGpus"))
        raw_slurm_total = rt_entry.get("slurmGpusTotal")
        has_slurm_total_cap = (
            isinstance(raw_slurm_total, int)
            and not isinstance(raw_slurm_total, bool)
            and raw_slurm_total >= 0
        )
        node_pmon_avail = bool(rt_entry.get("pmonAvailable"))
        if isinstance(alloc_by_node, Mapping) and nname in alloc_by_node:
            node_alloc_idxs = _to_int_set(alloc_by_node.get(nname))
        elif len(job_nodes) == 1:
            node_alloc_idxs = _to_int_set(raw_alloc_indices)
        else:
            node_alloc_idxs = set()

        for g in gpus:
            if not isinstance(g, Mapping) or g.get("excluded") or "index" not in g:
                continue
            try:
                phys_idx = int(g["index"])
            except (TypeError, ValueError):
                continue
            slurm_idx_key_present = "slurmIndex" in g
            raw_s_idx = g.get("slurmIndex")
            slurm_idx: int | None = None
            if raw_s_idx is not None and not isinstance(raw_s_idx, bool):
                try:
                    slurm_idx = int(raw_s_idx)
                except (TypeError, ValueError):
                    slurm_idx = None

            # Strictly distinguish missing `slurmIndex` vs explicit `slurmIndex: None` (unmanaged GPU)
            is_unmanaged_slurm_gpu = slurm_idx is None and (
                slurm_idx_key_present or has_explicit_mapping or has_excluded_gpus or has_slurm_total_cap
            )

            owner_info = g.get("owner") if isinstance(g.get("owner"), Mapping) else gpu_owners.get(str(phys_idx))
            owner_job_id = str(
                g.get("ownerJobId")
                or (owner_info.get("jobId") if isinstance(owner_info, Mapping) else "")
                or (owner_info.get("ownerJobId") if isinstance(owner_info, Mapping) else "")
                or ""
            ).strip()

            if slurm_idx is not None:
                alloc_match_idx: int | None = slurm_idx
            elif is_unmanaged_slurm_gpu:
                alloc_match_idx = None
            else:
                alloc_match_idx = phys_idx

            matched_owner = bool(owner_job_id and owner_job_id == jid)
            matched_alloc = bool(
                alloc_match_idx is not None
                and alloc_match_idx in node_alloc_idxs
                and (not owner_job_id or owner_job_id == jid)
            )
            if not (matched_owner or matched_alloc):
                continue

            gkey = (str(rt_entry.get("id") or nname), phys_idx)
            if gkey in seen_gpu_keys:
                continue
            seen_gpu_keys.add(gkey)

            eff_idx = slurm_idx if slurm_idx is not None else phys_idx
            pmon_avail = bool(g.get("pmonAvailable") or node_pmon_avail)
            if pmon_avail:
                raw_pmon_sm = parse_finite_float(g.get("pmonSmPct"))
                sm_pct: float | None = raw_pmon_sm if raw_pmon_sm is not None else 0.0
                mem_pct = parse_finite_float(g.get("pmonMemPct"))
            else:
                sm_pct = parse_finite_float(g.get("pmonSmPct"))
                if sm_pct is None:
                    sm_pct = parse_finite_float(g.get("smPct"))
                mem_pct = parse_finite_float(g.get("pmonMemPct"))
                if mem_pct is None:
                    mem_pct = parse_finite_float(g.get("memPct"))
            util_pct = parse_finite_float(g.get("util"))
            if util_pct is None:
                util_pct = parse_finite_float(g.get("utilPct"))
            mem_used = parse_finite_float(g.get("memUsedMiB"))
            mem_total = parse_finite_float(g.get("memTotalMiB"))
            power_w = parse_finite_float(g.get("powerW"))
            power_limit_w = parse_finite_float(g.get("powerLimitW"))
            temp_c = parse_finite_float(g.get("tempC"))
            metrics.append(
                {
                    "node": nname,
                    "index": eff_idx,
                    "physicalIndex": phys_idx,
                    "name": str(g.get("name") or ""),
                    "smPct": round(sm_pct, 1) if sm_pct is not None else None,
                    "memPct": round(mem_pct, 1) if mem_pct is not None else None,
                    "utilPct": round(util_pct, 1) if util_pct is not None else None,
                    "memUsedMiB": round(mem_used, 1) if mem_used is not None else None,
                    "memTotalMiB": round(mem_total, 1) if mem_total is not None else None,
                    "powerW": round(power_w, 1) if power_w is not None else None,
                    "powerLimitW": round(power_limit_w, 1) if power_limit_w is not None else None,
                    "tempC": round(temp_c, 1) if temp_c is not None else None,
                    "pmonAvailable": pmon_avail,
                }
            )

    if not metrics:
        return [], None, None, None

    sm_samples: list[float] = []
    power_samples: list[float] = []
    mem_samples: list[float] = []
    for m in metrics:
        if m["pmonAvailable"]:
            eff_sm: float | None = m["smPct"] if m["smPct"] is not None else 0.0
        else:
            eff_sm = m["smPct"] if m["smPct"] is not None else m["utilPct"]
        if eff_sm is not None:
            sm_samples.append(float(eff_sm))
        if m["powerW"] is not None:
            power_samples.append(float(m["powerW"]))
        if m["memUsedMiB"] is not None:
            mem_samples.append(float(m["memUsedMiB"]))

    gpu_sm_pct = round(sum(sm_samples) / len(sm_samples), 1) if sm_samples else None
    gpu_power_w = round(sum(power_samples), 1) if power_samples else None
    gpu_mem_used_mib = round(sum(mem_samples), 1) if mem_samples else None
    return metrics, gpu_sm_pct, gpu_power_w, gpu_mem_used_mib


def _merge_job_reports_and_meta(
    jobs: list[dict[str, Any]],
    reports: dict[str, dict[str, Any]],
    meta_map: dict[str, dict[str, Any]],
    *,
    include_interactive: bool = False,
    store: Any = None,
) -> list[dict[str, Any]]:
    runtime_map: dict[str, dict[str, Any]] = {}
    if store is not None and hasattr(store, "get_node_runtime_map"):
        try:
            runtime_map = store.get_node_runtime_map() or {}
        except Exception:
            runtime_map = {}

    out: list[dict[str, Any]] = []
    for raw_j in jobs:
        j = dict(raw_j)
        jid = str(j.get("jobId") or "")
        stored_rep = reports.get(jid)
        if stored_rep:
            base_rep = dict(j.get("report") or {}) if isinstance(j.get("report"), dict) else {}
            j["report"] = {**base_rep, **stored_rep}
        meta = meta_map.get(jid)
        if meta:
            if not j.get("stdout") and meta.get("stdout"):
                j["stdout"] = meta["stdout"]
            if not j.get("stderr") and meta.get("stderr"):
                j["stderr"] = meta["stderr"]
            if not j.get("batchHost") and meta.get("node"):
                j["batchHost"] = meta["node"]
            if not j.get("workdir") and meta.get("workdir"):
                j["workdir"] = meta["workdir"]

        meta_extra = (
            meta.get("meta")
            if isinstance(meta, Mapping) and isinstance(meta.get("meta"), Mapping)
            else {}
        )
        if not j.get("container") and isinstance(meta_extra.get("container"), Mapping):
            j["container"] = dict(meta_extra["container"])
        j.setdefault("container", None)

        # Ensure Contract 2 canonical fields are always present
        j.setdefault("stdout", None)
        j.setdefault("stderr", None)
        j.setdefault("batchHost", None)
        j.setdefault("requiredFeatures", list(j.get("featureList") or []))
        j.setdefault("excludedFeatures", [])
        if not isinstance(j.get("comment"), str):
            j["comment"] = ""
        if str(j.get("stateReason") or "").strip().lower() == "none":
            j["stateReason"] = ""

        parsed_kind, parsed_proj = parse_rexp_comment(j.get("comment"))
        meta_proj = str(meta.get("project") or "").strip() if isinstance(meta, Mapping) else ""
        raw_proj = str(j.get("project") or "").strip()
        j["project"] = meta_proj or raw_proj or parsed_proj or None

        gpu_metrics, gpu_sm_pct, gpu_power_w, gpu_mem_used_mib = _extract_job_gpu_metrics(j, runtime_map)
        j["gpuMetrics"] = gpu_metrics
        j["gpuSmPct"] = gpu_sm_pct
        j["gpuPowerW"] = gpu_power_w
        j["gpuMemUsedMiB"] = gpu_mem_used_mib

        if include_interactive:
            is_interactive = (
                parsed_kind == "interactive"
                or str(j.get("comment") or "").strip() == "rexp:interactive"
                or (meta is not None and meta.get("jobKind") == "interactive")
            )
            if is_interactive:
                node_list = j.get("nodeList") or []
                alloc_node = j.get("batchHost") or (node_list[0] if node_list else None)
                j["interactive"] = build_interactive_session_info(
                    jid,
                    node=alloc_node,
                    workdir=j.get("workdir") or (meta.get("workdir") if meta else None),
                    user=j.get("user") or (meta.get("user") if meta else None),
                )
            else:
                j.setdefault("interactive", None)
        out.append(j)
    return out


def _sync_slurm_overlay(ctx: Any) -> None:
    prov = ctx.get_provider("slurm-nodes")
    if prov is not None and hasattr(prov, "refresh"):
        try:
            prov.refresh(ctx)
        except Exception:
            pass


def _allowed_log_roots(ctx: Any, sched: Any) -> list[str]:
    """Return strictly admin-configured Slurm log roots (NEVER include untrusted user workdir)."""
    log_dir = getattr(sched, "log_dir", None) or resolve_default_slurm_log_dir()
    extra: list[str] = list(getattr(sched, "extra_log_roots", None) or [])
    registry = getattr(ctx, "registry", None)
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            slurm_cfg = registry.get_plugin_config("schedulers", "slurm") or {}
            cfg_extra = slurm_cfg.get("extraLogRoots")
            if isinstance(cfg_extra, (list, tuple)):
                extra.extend(str(r).strip() for r in cfg_extra if str(r or "").strip())
        except Exception:
            pass
    return build_allowed_log_roots(log_dir=str(log_dir), extra_log_roots=extra)


_SHARED_TEMP_LOG_ROOTS = frozenset({"/", "/tmp", "/var/tmp", "/private/tmp"})


def _is_shared_temp_root(norm_path: str | None) -> bool:
    if not norm_path:
        return True
    return norm_path.lower() in _SHARED_TEMP_LOG_ROOTS


def _collect_hub_log_guards(ctx: Any, sched: Any) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return `(protected_dirs, hub_state_dirs, protected_files, explicit_admin_roots)` for Hub log isolation.

    Dynamically discovers runtime `stageDir`, `telemetry.db`, and Colab workdir (P1-10) so custom
    locations under `/tmp` or `/scratch` are always protected against confused-deputy log read/write.
    """
    log_dir = getattr(sched, "log_dir", None) or resolve_default_slurm_log_dir()
    explicit_admin_roots: list[str] = []
    if log_dir:
        explicit_admin_roots.append(str(log_dir))
    explicit_admin_roots.extend(str(r).strip() for r in (getattr(sched, "extra_log_roots", None) or []) if str(r or "").strip())

    hub_dir: str | Path | None = None
    extra_hub_dirs: list[str | Path] = []
    extra_protected_files: list[str | Path] = []
    explicit_stage_dirs: list[Path] = []

    def _add_db_path(raw_db: Any) -> None:
        nonlocal hub_dir
        if not raw_db or str(raw_db) == ":memory:":
            return
        db_p = Path(str(raw_db)).expanduser()
        extra_protected_files.append(db_p)
        extra_protected_files.append(Path(f"{db_p}-wal"))
        extra_protected_files.append(Path(f"{db_p}-shm"))
        parent_norm = _normalize_dir_for_compare(db_p.parent)
        if not _is_shared_temp_root(parent_norm):
            extra_hub_dirs.append(db_p.parent)
            if hub_dir is None:
                hub_dir = db_p.parent

    get_hub_store = getattr(ctx, "get_hub_store", None)
    if callable(get_hub_store):
        try:
            hs = get_hub_store()
        except Exception:
            hs = None
        if hs is not None:
            raw_hd = getattr(hs, "hub_dir", None)
            if raw_hd:
                hd_norm = _normalize_dir_for_compare(raw_hd)
                if not _is_shared_temp_root(hd_norm):
                    hub_dir = raw_hd
                    extra_hub_dirs.append(raw_hd)
            _add_db_path(getattr(hs, "db_path", None))

    # P1-10: Protect runtime TelemetryStore SQLite database path (`telemetry.db`)
    host, registry = _extract_host_and_registry(ctx)
    tel_store = getattr(ctx, "store", None) or (getattr(host, "store", None) if host is not None else None)
    if tel_store is not None:
        _add_db_path(getattr(tel_store, "sqlite_path", None))

    # P1-10: Protect runtime `stageDir` (configured via jobs module OR active cached JobStageStore)
    jobs_cfg = _jobs_module_config(ctx)
    raw_stage_dir = str(jobs_cfg.get("stageDir") or jobs_cfg.get("stage_dir") or "").strip()
    if raw_stage_dir:
        explicit_stage_dirs.append(Path(raw_stage_dir).expanduser())
    if host is not None:
        with _STAGE_STORES_LOCK:
            cached_st = _STAGE_STORES_BY_HOST.get(host)
        if cached_st is not None:
            cached_store = cached_st[1]
            explicit_stage_dirs.append(cached_store.stage_dir)
            _add_db_path(cached_store.db_path)
            extra_protected_files.append(cached_store.stage_dir / ".stage_hmac_key")

    for sd_path in explicit_stage_dirs:
        sd_norm = _normalize_dir_for_compare(sd_path)
        if not _is_shared_temp_root(sd_norm):
            extra_hub_dirs.append(sd_path)
        extra_protected_files.append(sd_path / ".stage_hmac_key")
        extra_protected_files.append(sd_path / "stages.db")
        extra_protected_files.append(sd_path / "stages.db-wal")
        extra_protected_files.append(sd_path / "stages.db-shm")

    # P1-10: Protect runtime Colab workdir (holds temporary scripts & session artifacts)
    colab_work_dirs: list[str | Path] = []
    if host is not None and isinstance(getattr(host, "modules", None), Mapping):
        colab_entry = host.modules.get("colab")
        colab_plugin = colab_entry.get("plugin") if isinstance(colab_entry, Mapping) else None
        if colab_plugin is not None:
            raw_exp_wd = getattr(colab_plugin, "_explicit_work_dir", None)
            if raw_exp_wd:
                colab_work_dirs.append(raw_exp_wd)
            runner = getattr(colab_plugin, "_runner", None)
            raw_run_wd = getattr(runner, "_work_dir", None) if runner is not None else None
            if raw_run_wd:
                colab_work_dirs.append(raw_run_wd)
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            colab_cfg = registry.get_plugin_config("modules", "colab") or {}
            if isinstance(colab_cfg, Mapping):
                cfg_cwd = str(colab_cfg.get("workDir") or colab_cfg.get("work_dir") or "").strip()
                if cfg_cwd:
                    colab_work_dirs.append(Path(cfg_cwd).expanduser())
        except Exception:
            pass
    for cwd_item in colab_work_dirs:
        cwd_norm = _normalize_dir_for_compare(cwd_item)
        if not _is_shared_temp_root(cwd_norm):
            extra_hub_dirs.append(cwd_item)

    config_path: str | Path | None = None
    if registry is not None:
        raw_cp = getattr(registry, "config_path", None)
        if raw_cp:
            config_path = raw_cp
        if hasattr(registry, "get_plugin_config"):
            try:
                slurm_cfg = registry.get_plugin_config("schedulers", "slurm") or {}
                cfg_extra = slurm_cfg.get("extraLogRoots")
                if isinstance(cfg_extra, (list, tuple)):
                    explicit_admin_roots.extend(str(r).strip() for r in cfg_extra if str(r or "").strip())
            except Exception:
                pass

    protected_dirs = collect_hub_protected_dirs(
        log_dir=str(log_dir) if log_dir else None,
        hub_dir=hub_dir,
        config_path=config_path,
    )
    hub_state_dirs: list[str] = []
    for cand in (
        *extra_hub_dirs,
        os.environ.get("REXP_HUB_DIR", "").strip() or None,
        Path.home() / ".rexp-hub",
        *((Path(str(d)) / "job-stages") for d in extra_hub_dirs),
    ):
        norm = _normalize_dir_for_compare(cand)
        if norm and not _is_shared_temp_root(norm) and norm not in hub_state_dirs:
            hub_state_dirs.append(norm)
    protected_files: list[str] = []
    for pf_cand in (config_path, *extra_protected_files):
        if pf_cand:
            norm_cp = _normalize_dir_for_compare(Path(str(pf_cand)).expanduser())
            if norm_cp and norm_cp not in protected_files:
                protected_files.append(norm_cp)
    for sd in list(hub_state_dirs):
        for fname in (
            "plugins.yaml",
            "hub.db",
            "hub.db-wal",
            "hub.db-shm",
            "telemetry.db",
            "telemetry.db-wal",
            "telemetry.db-shm",
            "cloud_slurm.db",
            "cloud_slurm.db-wal",
            "cloud_slurm.db-shm",
            "config.json",
            "stages.db",
            "stages.db-wal",
            "stages.db-shm",
            ".stage_hmac_key",
        ):
            fnorm = _normalize_dir_for_compare(f"{sd.rstrip('/')}/{fname}")
            if fnorm and fnorm not in protected_files:
                protected_files.append(fnorm)
    return protected_dirs, hub_state_dirs, protected_files, explicit_admin_roots


def _is_hub_sensitive_log_path(
    target_path: str,
    *,
    hub_state_dirs: Sequence[str],
    protected_files: Sequence[str],
    explicit_admin_roots: Sequence[str],
) -> bool:
    """Return True if `target_path` targets Hub config/state files outside dedicated admin log subdirs."""
    return is_hub_sensitive_log_path(
        target_path,
        hub_state_dirs=hub_state_dirs,
        protected_files=protected_files,
        explicit_log_dirs=explicit_admin_roots,
    )


# ---------------------------------------------------------------------------
# Slurm Job File Staging Store & Helpers (`rexp/hub/job_staging.py`)
# ---------------------------------------------------------------------------

STAGE_DOWNLOAD_TOKEN_RE = re.compile(r"^[0-9a-f]{64}\.[0-9]+\.[0-9a-f]{64}$")
_STAGE_STORES_LOCK = threading.RLock()
_STAGE_STORES_BY_HOST: "weakref.WeakKeyDictionary[Any, tuple[tuple[str, int, int], JobStageStore, Path | None]]" = (
    weakref.WeakKeyDictionary()
)
_STAGE_SERVERS_LOCK = threading.RLock()
_STAGE_SERVERS_BY_HOST: "weakref.WeakKeyDictionary[Any, tuple[tuple[str, int], StageDownloadServer]]" = (
    weakref.WeakKeyDictionary()
)


def _extract_host_and_registry(ctx_or_kernel: Any) -> tuple[Any, Any]:
    host = getattr(ctx_or_kernel, "plugin_host", None) or getattr(ctx_or_kernel, "host", None)
    if host is None and hasattr(ctx_or_kernel, "modules") and hasattr(ctx_or_kernel, "registry"):
        host = ctx_or_kernel
    registry = getattr(ctx_or_kernel, "registry", None)
    if registry is None and host is not None:
        registry = getattr(host, "registry", None)
    return host, registry


def _jobs_module_config(ctx_or_kernel: Any) -> dict[str, Any]:
    if hasattr(ctx_or_kernel, "get_plugin_config") and getattr(ctx_or_kernel, "plugin_id", None) == "jobs":
        try:
            cfg = ctx_or_kernel.get_plugin_config() or {}
            if isinstance(cfg, Mapping):
                return dict(cfg)
        except Exception:
            pass
    _, registry = _extract_host_and_registry(ctx_or_kernel)
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            cfg = registry.get_plugin_config("modules", "jobs") or {}
            if isinstance(cfg, Mapping):
                return dict(cfg)
        except Exception:
            pass
    return {}


def _resolve_stage_dir(ctx_or_kernel: Any, jobs_cfg: Mapping[str, Any]) -> tuple[Path, Path | None]:
    """Return `(stage_dir, owned_tmp_dir_or_None)`."""
    explicit = str(jobs_cfg.get("stageDir") or jobs_cfg.get("stage_dir") or "").strip()
    if explicit:
        return Path(explicit).expanduser(), None

    host, _ = _extract_host_and_registry(ctx_or_kernel)
    get_hs = getattr(ctx_or_kernel, "get_hub_store", None)
    if not callable(get_hs) and host is not None:
        get_hs = getattr(host, "get_hub_store", None)
    if callable(get_hs):
        try:
            hs = get_hs()
        except Exception:
            hs = None
        if hs is not None:
            raw_db = getattr(hs, "db_path", None)
            if raw_db and str(raw_db) != ":memory:":
                return Path(str(raw_db)).expanduser().parent / "job-stages", None

    tel_store = getattr(ctx_or_kernel, "store", None) or (getattr(host, "store", None) if host is not None else None)
    raw_tel_db = getattr(tel_store, "sqlite_path", None) if tel_store is not None else None
    if raw_tel_db and str(raw_tel_db) != ":memory:":
        return Path(str(raw_tel_db)).expanduser().parent / "job-stages", None

    sched = None
    if hasattr(ctx_or_kernel, "get_scheduler") and callable(ctx_or_kernel.get_scheduler):
        try:
            sched = ctx_or_kernel.get_scheduler()
        except Exception:
            sched = None
    elif host is not None and hasattr(host, "get_active_scheduler"):
        try:
            sched = host.get_active_scheduler()
        except Exception:
            sched = None
    raw_log_dir = getattr(sched, "log_dir", None) if sched is not None else None
    if raw_log_dir:
        ld_norm = _normalize_dir_for_compare(raw_log_dir)
        if ld_norm and ld_norm.lower() not in ("/tmp", "/var/tmp", "/private/tmp"):
            parent = Path(str(raw_log_dir)).expanduser().parent
            p_norm = _normalize_dir_for_compare(parent)
            if p_norm and p_norm not in ("/", "/tmp", "/var/tmp", "/private/tmp"):
                return parent / "job-stages", None

    owned_tmp = Path(tempfile.mkdtemp(prefix="rexp-job-stages-"))
    return owned_tmp, owned_tmp


def get_stage_store(ctx_or_kernel: Any) -> JobStageStore:
    """Return the lazily-created, config-aware `JobStageStore` for the Hub runtime."""
    host, _ = _extract_host_and_registry(ctx_or_kernel)
    jobs_cfg = _jobs_module_config(ctx_or_kernel)
    max_bytes = parse_strict_int(
        jobs_cfg.get("maxStageBytes", jobs_cfg.get("max_stage_bytes")),
        "maxStageBytes",
        default=DEFAULT_MAX_STAGE_BYTES,
    )
    ttl_s = parse_strict_int(
        jobs_cfg.get("stageTtlSeconds", jobs_cfg.get("stage_ttl_seconds")),
        "stageTtlSeconds",
        default=DEFAULT_STAGE_TTL_S,
    )
    explicit_dir = str(jobs_cfg.get("stageDir") or jobs_cfg.get("stage_dir") or "").strip()

    if host is None:
        stage_dir, _ = _resolve_stage_dir(ctx_or_kernel, jobs_cfg)
        return JobStageStore(stage_dir, max_stage_bytes=max_bytes, default_ttl_s=ttl_s)

    with _STAGE_STORES_LOCK:
        cached = _STAGE_STORES_BY_HOST.get(host)
        if cached is not None:
            cached_key, cached_store, _owned = cached
            if cached_key[1] == max_bytes and cached_key[2] == ttl_s and (
                not explicit_dir or cached_key[0] == str(Path(explicit_dir).expanduser())
            ):
                return cached_store
            try:
                cached_store.close()
            except Exception:
                pass
            if _owned is not None:
                shutil.rmtree(_owned, ignore_errors=True)
            _STAGE_STORES_BY_HOST.pop(host, None)

        stage_dir, owned_tmp = _resolve_stage_dir(ctx_or_kernel, jobs_cfg)
        store = JobStageStore(
            stage_dir,
            max_stage_bytes=max_bytes,
            default_ttl_s=ttl_s,
        )
        _STAGE_STORES_BY_HOST[host] = ((str(stage_dir), max_bytes, ttl_s), store, owned_tmp)
        return store


def close_stage_store_for_host(host: Any) -> None:
    """Close and release any cached `JobStageStore` attached to `host`."""
    if host is None:
        return
    with _STAGE_STORES_LOCK:
        cached = _STAGE_STORES_BY_HOST.pop(host, None)
    if cached is not None:
        _, store, owned_tmp = cached
        try:
            store.close()
        except Exception:
            pass
        if owned_tmp is not None:
            shutil.rmtree(owned_tmp, ignore_errors=True)


def get_stage_download_server(ctx_or_kernel: Any) -> StageDownloadServer | None:
    """Return the active dedicated `StageDownloadServer` for the Hub host, or `None`."""
    host, _ = _extract_host_and_registry(ctx_or_kernel)
    if host is None:
        return None
    with _STAGE_SERVERS_LOCK:
        cached = _STAGE_SERVERS_BY_HOST.get(host)
    return cached[1] if cached is not None else None


def ensure_stage_download_server(
    ctx_or_kernel: Any,
    *,
    force: bool = False,
) -> StageDownloadServer | None:
    """Start (or return) the dedicated stage-only download listener when configured or cloud Slurm needs it (P0-1)."""
    host, registry = _extract_host_and_registry(ctx_or_kernel)
    if host is None:
        return None
    if hasattr(host, "is_module_enabled"):
        try:
            if not host.is_module_enabled("jobs"):
                close_stage_download_server_for_host(host)
                return None
        except Exception:
            pass

    jobs_cfg = _jobs_module_config(ctx_or_kernel)
    listen_host = str(jobs_cfg.get("stageListenHost") or jobs_cfg.get("stage_listen_host") or "127.0.0.1").strip() or "127.0.0.1"
    try:
        listen_port = parse_strict_int(
            jobs_cfg.get("stageListenPort", jobs_cfg.get("stage_listen_port")),
            "stageListenPort",
            default=0,
        )
    except ValueError:
        listen_port = 0
    if listen_port < 0 or listen_port > 65535:
        listen_port = 0

    cloud_needs_listener = False
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            raw_cc = registry.get_plugin_config("modules", "cloud") or {}
            sc_cfg = raw_cc.get("slurmCloud") if isinstance(raw_cc, Mapping) and isinstance(raw_cc.get("slurmCloud"), Mapping) else {}
            if bool(sc_cfg.get("enabled", False)):
                fwd_port = parse_strict_int(sc_cfg.get("hubStageForwardPort"), "hubStageForwardPort", default=0)
                if fwd_port > 0:
                    cloud_needs_listener = True
        except Exception:
            pass

    should_run = bool(force or listen_port > 0 or cloud_needs_listener)
    cfg_key = (listen_host, listen_port)

    with _STAGE_SERVERS_LOCK:
        cached = _STAGE_SERVERS_BY_HOST.get(host)
        if not should_run:
            return cached[1] if cached is not None else None
        if cached is not None:
            cached_key, cached_srv = cached
            if cached_key == cfg_key and not getattr(cached_srv, "_stopped", False):
                return cached_srv
            _STAGE_SERVERS_BY_HOST.pop(host, None)
            try:
                cached_srv.stop()
            except Exception:
                pass

        host_ref = weakref.ref(host)

        def _store_getter() -> JobStageStore:
            h = host_ref()
            if h is None:
                raise RuntimeError("Hub host has been garbage-collected")
            return get_stage_store(h)

        def _is_enabled() -> bool:
            h = host_ref()
            if h is None:
                return False
            if hasattr(h, "is_module_enabled"):
                return bool(h.is_module_enabled("jobs"))
            return True

        srv = StageDownloadServer(
            _store_getter,
            host=listen_host,
            port=listen_port,
            is_enabled=_is_enabled,
        )
        srv.start()
        _STAGE_SERVERS_BY_HOST[host] = (cfg_key, srv)
        host.stage_download_host = srv.host  # type: ignore[attr-defined]
        host.stage_download_port = srv.port  # type: ignore[attr-defined]
        host.stage_download_server = srv  # type: ignore[attr-defined]
        return srv


def close_stage_download_server_for_host(host: Any) -> None:
    """Stop and clean up any dedicated `StageDownloadServer` bound to `host`."""
    if host is None:
        return
    with _STAGE_SERVERS_LOCK:
        cached = _STAGE_SERVERS_BY_HOST.pop(host, None)
    if cached is not None:
        _, srv = cached
        try:
            srv.stop()
        except Exception:
            pass
    for attr in ("stage_download_host", "stage_download_port", "stage_download_server"):
        if hasattr(host, attr):
            try:
                setattr(host, attr, None)
            except Exception:
                pass


def _translate_stage_error(exc: Exception) -> RouteError:
    if isinstance(exc, RouteError):
        return exc
    if isinstance(exc, JobStageError):
        return RouteError(exc.http_status, str(exc), code=exc.code, details=exc.details)
    if isinstance(exc, ValueError):
        return RouteError(400, str(exc), code="INVALID_STAGE_REQUEST")
    return RouteError(500, str(exc), code="STAGE_ERROR")


def check_stage_head(ctx_or_kernel: Any, stage_id: str, *, auth_user: Any) -> dict[str, Any]:
    """Verify caller auth, stage existence & ownership, refresh TTL, and return stage metadata (404 for non-owners)."""
    if auth_user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    try:
        clean_id = validate_stage_id(stage_id)
    except JobStageError as exc:
        raise _translate_stage_error(exc) from exc
    stage_store = get_stage_store(ctx_or_kernel)
    caller_id, _, is_admin = caller_identity(auth_user)
    owner_filter = None if is_admin else caller_id
    if not is_admin and not owner_filter:
        raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
    meta = stage_store.get_stage(clean_id, owner=owner_filter)
    if meta is None:
        raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
    if not stage_store.stage_exists(clean_id, owner=owner_filter):
        raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
    refreshed = stage_store.get_stage(clean_id, owner=owner_filter)
    return refreshed if refreshed is not None else meta


def handle_stage_download(
    ctx_or_kernel: Any,
    stage_id: str,
    *,
    auth_user: Any = None,
    raw_token: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Authorize stage download via scoped HMAC token OR authenticated owner/admin (404 for non-owners)."""
    try:
        clean_id = validate_stage_id(stage_id)
    except JobStageError as exc:
        raise _translate_stage_error(exc) from exc
    stage_store = get_stage_store(ctx_or_kernel)

    owner_filter: str | None = None
    token_ok = bool(raw_token and stage_store.verify_download_token(raw_token, clean_id))
    if not token_ok:
        if auth_user is None:
            raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
        caller_id, _, is_admin = caller_identity(auth_user)
        owner_filter = None if is_admin else caller_id
        if not is_admin and not owner_filter:
            raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
        meta = stage_store.get_stage(clean_id, owner=owner_filter)
        if meta is None:
            raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")

    blob_path = stage_store.get_stage_blob_path(clean_id)
    meta = stage_store.get_stage(clean_id, owner=owner_filter)
    if blob_path is None or meta is None:
        raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
    return blob_path, meta


def _is_cloud_stage_target(
    ctx: Any,
    *,
    cloud_cfg: Mapping[str, Any],
    partition: str | None = None,
    nodelist: Sequence[str] | str | None = None,
) -> tuple[bool, bool]:
    """Return `(is_cloud_target, is_local_hub_only)` for target `partition` / `nodelist`."""
    cloud_part = str(cloud_cfg.get("partition") or "zone-cloud").strip().rstrip("*").lower()
    req_part = str(partition or "").strip().rstrip("*").lower()

    req_nodes: list[str] = []
    if isinstance(nodelist, str):
        req_nodes = [n.strip() for n in nodelist.split(",") if n.strip()]
    elif isinstance(nodelist, (list, tuple, set)):
        req_nodes = [str(n).strip() for n in nodelist if str(n).strip()]

    store = getattr(ctx, "store", None)

    def _node_is_cloud(nname: str) -> bool:
        low = nname.lower()
        if low.startswith("cloud-"):
            return True
        if store is not None:
            sn = _find_store_node_for_slurm(store, nname)
            if isinstance(sn, Mapping):
                if str(sn.get("provider") or "").strip().lower() == "cloud-slurm":
                    return True
                if str(sn.get("zone") or "").strip().rstrip("*").lower() == cloud_part:
                    return True
                tags = [str(t).strip().lower() for t in (sn.get("tags") or ())]
                feats = [str(f).strip().lower() for f in (sn.get("features") or ())]
                if "cloud" in tags or "cloud" in feats or cloud_part in feats:
                    return True
        return False

    if req_part and req_part == cloud_part:
        return True, False
    if req_nodes and any(_node_is_cloud(n) for n in req_nodes):
        return True, False

    is_local_only = False
    if req_nodes:
        is_local_only = all(
            _is_local_node_name(n, _find_store_node_for_slurm(store, n) if store is not None else None)
            for n in req_nodes
        )
    elif store is not None and hasattr(store, "list_nodes"):
        try:
            stored_nodes = list(store.list_nodes() or [])
        except Exception:
            stored_nodes = []
        has_remote_node = False
        for sn in stored_nodes:
            if not isinstance(sn, Mapping):
                continue
            ssh_cfg = sn.get("ssh")
            has_ssh = isinstance(ssh_cfg, Mapping) and bool(
                str(ssh_cfg.get("host") or ssh_cfg.get("alias") or "").strip()
            )
            if not has_ssh:
                continue
            n_id = str(sn.get("slurmNode") or sn.get("id") or "").strip()
            if n_id and not _is_local_node_name(n_id, sn):
                has_remote_node = True
                break
        is_local_only = not has_remote_node
    else:
        is_local_only = True
    return False, is_local_only


def _resolve_stage_candidate_urls(
    ctx: Any,
    *,
    req_meta: Mapping[str, Any] | None = None,
    partition: str | None = None,
    nodelist: Sequence[str] | str | None = None,
) -> list[str]:
    """Build ordered, partition/nodelist-aware candidate Hub base URLs (P1-6).

    - Cloud jobs (`zone-cloud` or cloud nodes): include `http://127.0.0.1:<hubStageForwardPort>` FIRST
      (routed over SSH tunnel to the dedicated StageDownloadServer), then `stageBaseUrl`.
    - Non-cloud jobs: put configured `stageBaseUrl` FIRST, NEVER include cloud tunnel port or
      loopback `127.0.0.1` when `stageBaseUrl` or non-loopback controller address is configured,
      and NEVER emit an arbitrary hardcoded `127.0.0.1:8765` fallback!
    """
    host, registry = _extract_host_and_registry(ctx)
    jobs_cfg = _jobs_module_config(ctx)
    req_meta = req_meta or {}

    rt_scheme = str(
        getattr(host, "runtime_scheme", None)
        or req_meta.get("scheme")
        or "http"
    ).strip().lower()
    if rt_scheme not in ("http", "https"):
        rt_scheme = "http"

    rt_port_raw = getattr(host, "runtime_port", None) or req_meta.get("port")
    rt_port: int | None = None
    if isinstance(rt_port_raw, int) and not isinstance(rt_port_raw, bool) and 1 <= rt_port_raw <= 65535:
        rt_port = rt_port_raw

    rt_host = str(getattr(host, "runtime_host", None) or "").strip()

    urls: list[str] = []

    def _add(url: str | None) -> None:
        clean = str(url or "").strip().rstrip("/")
        if clean and clean not in urls:
            urls.append(clean)

    cloud_cfg: Mapping[str, Any] = {}
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            raw_cc = registry.get_plugin_config("modules", "cloud") or {}
            if isinstance(raw_cc, Mapping) and isinstance(raw_cc.get("slurmCloud"), Mapping):
                cloud_cfg = raw_cc["slurmCloud"]
        except Exception:
            pass

    is_cloud_target, is_local_hub_only = _is_cloud_stage_target(
        ctx,
        cloud_cfg=cloud_cfg,
        partition=partition,
        nodelist=nodelist,
    )

    explicit_base = str(jobs_cfg.get("stageBaseUrl") or jobs_cfg.get("stage_base_url") or "").strip()
    explicit_urls = [p.strip() for p in re.split(r"[\s,]+", explicit_base) if p.strip()] if explicit_base else []

    if is_cloud_target:
        # Cloud reverse SSH tunnel port FIRST (always HTTP to dedicated StageDownloadServer inside SSH tunnel)
        fwd_port = 0
        if host is not None and isinstance(getattr(host, "modules", None), Mapping):
            cloud_entry = host.modules.get("cloud")
            cloud_plugin = cloud_entry.get("plugin") if isinstance(cloud_entry, Mapping) else None
            mgr = getattr(cloud_plugin, "_slurm_manager", None) if cloud_plugin is not None else None
            if mgr is not None and hasattr(mgr, "effective_hub_stage_forward_port"):
                try:
                    fwd_port = int(mgr.effective_hub_stage_forward_port() or 0)
                except Exception:
                    fwd_port = 0
        if fwd_port <= 0 and cloud_cfg:
            try:
                cfg_fwd = parse_strict_int(cloud_cfg.get("hubStageForwardPort"), "hubStageForwardPort", default=0)
                cfg_loc = parse_strict_int(cloud_cfg.get("hubLocalPort"), "hubLocalPort", default=0)
                stage_srv = get_stage_download_server(ctx)
                if cfg_fwd > 0 and (
                    cfg_loc > 0
                    or stage_srv is not None
                    or bool(cloud_cfg.get("enabled", False))
                ):
                    fwd_port = cfg_fwd
            except ValueError:
                pass
        if fwd_port > 0:
            _add(f"http://127.0.0.1:{fwd_port}")

        for u in explicit_urls:
            _add(u)

        if rt_port is not None:
            ctrl_ip = str(cloud_cfg.get("controllerIp") or "").strip()
            if ctrl_ip and rt_host not in ("127.0.0.1", "localhost", "::1"):
                ctrl_bind = f"[{ctrl_ip}]" if ":" in ctrl_ip else ctrl_ip
                _add(f"{rt_scheme}://{ctrl_bind}:{rt_port}")
        return urls

    # Non-cloud target: put explicit admin-configured stageBaseUrl FIRST (NO 127.0.0.1 leakage!)
    for u in explicit_urls:
        _add(u)
    if urls:
        return urls

    # No explicit stageBaseUrl: prefer non-loopback reachable Hub endpoint
    if rt_port is not None:
        ctrl_ip = str(cloud_cfg.get("controllerIp") or "").strip()
        if ctrl_ip and rt_host not in ("127.0.0.1", "localhost", "::1"):
            ctrl_bind = f"[{ctrl_ip}]" if ":" in ctrl_ip else ctrl_ip
            _add(f"{rt_scheme}://{ctrl_bind}:{rt_port}")
        if rt_host and rt_host not in ("0.0.0.0", "::", "127.0.0.1", "localhost", "::1"):
            rt_bind = f"[{rt_host}]" if ":" in rt_host else rt_host
            _add(f"{rt_scheme}://{rt_bind}:{rt_port}")

    # Only fall back to bound loopback when targeting the Hub host itself or in single-node local Hub mode
    # (NEVER emit loopback 127.0.0.1 to remote bare-metal nodes or an arbitrary hardcoded port!)
    if not urls:
        stage_srv = get_stage_download_server(ctx)
        if stage_srv is not None and is_local_hub_only:
            _add(stage_srv.base_url)
        elif rt_port is not None and is_local_hub_only:
            _add(f"{rt_scheme}://127.0.0.1:{rt_port}")
    return urls


def _opportunistic_stage_cleanup(
    ctx: Any,
    stage_store: JobStageStore,
    *,
    preserve_job_ids: Sequence[str] = (),
) -> None:
    """Best-effort cleanup of expired stages preserving active Slurm jobs; never fails caller."""
    try:
        active_ids: set[str] | None = None
        sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
        if sched is not None and hasattr(sched, "is_available") and sched.is_available() and hasattr(sched, "list_jobs"):
            jobs = sched.list_jobs() or []
            active_ids = {
                str(j.get("jobId") or j.get("id") or "").strip()
                for j in jobs
                if isinstance(j, Mapping) and str(j.get("jobId") or j.get("id") or "").strip()
            }
            for pid in preserve_job_ids:
                clean_pid = str(pid or "").strip()
                if clean_pid:
                    active_ids.add(clean_pid)
        stage_store.cleanup_expired(active_job_ids=active_ids, min_ref_age_s=60.0)
    except Exception:
        pass


def _reconcile_stale_stage_pins(
    ctx: Any,
    stage_store: JobStageStore,
    stage_id: str,
    *,
    pin_grace_s: float = 30.0,
    sacct_end_grace_s: float = 30.0,
) -> int:
    """Lazily unpin stale non-pending job refs on `stage_id` whose jobs have finished in Slurm.

    Preserves in-flight `pending:*` submit placeholders, currently active `squeue` jobs,
    and brand-new pins within the short submit/end grace window (while `finalize_wait_result`
    and `cancel_job` continue to eagerly unpin immediately).
    """
    try:
        pinned_ids = [
            jid for jid in stage_store.list_pinned_jobs(stage_id)
            if jid and not jid.startswith("pending:")
        ]
    except Exception:
        return 0
    if not pinned_ids:
        return 0

    sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
    if sched is None or not (hasattr(sched, "is_available") and sched.is_available()) or not hasattr(sched, "list_jobs"):
        return 0

    try:
        active_jobs = sched.list_jobs() or []
    except Exception:
        return 0

    active_ids: set[str] = set()
    for item in active_jobs:
        if not isinstance(item, Mapping):
            continue
        jid = str(item.get("jobId") or item.get("id") or "").strip()
        if not jid:
            continue
        st = str(item.get("state") or "").strip().lower()
        if not st or not is_terminal_state(st):
            active_ids.add(jid)

    missing_ids = [jid for jid in pinned_ids if jid not in active_ids]
    if not missing_ids:
        return 0

    pin_created_at: dict[str, float] = {}
    if hasattr(stage_store, "_lock") and hasattr(stage_store, "_conn"):
        try:
            with stage_store._lock:
                rows = stage_store._conn.execute(
                    "SELECT job_id, created_at FROM stage_job_refs WHERE stage_id = ?",
                    (stage_id,),
                ).fetchall()
            for r in rows:
                try:
                    pin_created_at[str(r["job_id"])] = float(r["created_at"])
                except (TypeError, ValueError, KeyError):
                    continue
        except Exception:
            pass

    sacct_map = _batch_get_sacct_jobs(sched, missing_ids)
    now_s = float(time.time())
    unpinned = 0
    for jid in missing_ids:
        pin_ts = pin_created_at.get(jid)
        if pin_ts is None and hasattr(ctx, "store") and hasattr(ctx.store, "get_job_meta"):
            try:
                jmeta = ctx.store.get_job_meta(jid) or {}
                sub_ms = jmeta.get("submittedAt")
                if isinstance(sub_ms, (int, float)) and sub_ms > 0:
                    pin_ts = float(sub_ms) / 1000.0
            except Exception:
                pin_ts = None

        sacct_item = sacct_map.get(jid)
        sacct_state = (
            str(sacct_item.get("state") or "").strip().lower()
            if isinstance(sacct_item, Mapping)
            else ""
        )
        if sacct_state and not is_terminal_state(sacct_state):
            continue

        sacct_terminal = bool(sacct_state and is_terminal_state(sacct_state))
        sacct_end = sacct_item.get("endTime") if isinstance(sacct_item, Mapping) else None
        sacct_ended_past_grace = (
            sacct_terminal
            and isinstance(sacct_end, (int, float))
            and float(sacct_end) > 0
            and (now_s - float(sacct_end)) >= float(sacct_end_grace_s)
        )
        pin_past_grace = pin_ts is not None and (now_s - pin_ts) >= float(pin_grace_s)

        if pin_past_grace or sacct_ended_past_grace:
            try:
                if stage_store.unpin_job(jid) > 0:
                    unpinned += 1
            except Exception:
                continue
    return unpinned


def _is_auto_generated_workdir_log(
    target_path: str,
    *,
    job_id: str,
    meta_workdir: str,
    hub_protected_dirs: Sequence[str],
    owner_user: str | Collection[str] | None = None,
    check_local_fs: bool = True,
) -> str | None:
    """Return normalized safe log root iff `target_path` is an auto-generated `rexp-slurm-<jobId>.(out|err)`."""
    norm_t = _normalize_dir_for_compare(target_path)
    if not norm_t:
        return None
    expected_names = (f"rexp-slurm-{job_id}.out", f"rexp-slurm-{job_id}.err")
    if meta_workdir and is_safe_default_workdir_log_root(
        meta_workdir,
        hub_protected_dirs=hub_protected_dirs,
        sudo_user=owner_user,
        check_local_fs=check_local_fs,
    ):
        clean_wd = _normalize_dir_for_compare(meta_workdir)
        if clean_wd:
            expected = (
                f"{clean_wd.rstrip('/')}/rexp-slurm-{job_id}.out",
                f"{clean_wd.rstrip('/')}/rexp-slurm-{job_id}.err",
            )
            if norm_t in expected:
                return clean_wd
    if owner_user and posixpath.basename(norm_t) in expected_names:
        parent_dir = posixpath.dirname(norm_t)
        if is_safe_cloud_user_nvme_dir(parent_dir, owner_user) and is_safe_default_workdir_log_root(
            parent_dir,
            hub_protected_dirs=hub_protected_dirs,
            sudo_user=owner_user,
            check_local_fs=check_local_fs,
        ):
            return parent_dir
    return None


def _list_caller_bindings(ctx: Any, username: str) -> list[dict[str, Any]]:
    return list_caller_node_bindings(ctx, username)


_REXP_UID_PLACEHOLDER_RE = re.compile(r"^rexp_u([0-9]+)$")


def _extract_job_uid(detail: Mapping[str, Any] | None) -> int | None:
    if not isinstance(detail, Mapping):
        return None
    raw_job_uid = detail.get("userId")
    if raw_job_uid is None:
        raw_job_uid = detail.get("uid")
    if isinstance(raw_job_uid, int) and not isinstance(raw_job_uid, bool):
        return raw_job_uid
    if isinstance(raw_job_uid, float) and math.isfinite(raw_job_uid) and raw_job_uid.is_integer():
        return int(raw_job_uid)
    if isinstance(raw_job_uid, str):
        stripped = raw_job_uid.strip()
        if stripped and stripped.isascii() and stripped.isdigit():
            return int(stripped)
    return None


def _resolve_server_usernames_for_uid_on_node(
    ctx: Any,
    uid: int | None,
    node_name: str | None = None,
) -> set[str]:
    """Resolve bound `server_username`s matching `uid >= 1000` on `node_name` (or `*`) for admin log reads."""
    if uid is None or uid < 1000:
        return set()
    get_hub_store = getattr(ctx, "get_hub_store", None)
    if not callable(get_hub_store):
        return set()
    hub_store = get_hub_store()
    if hub_store is None or not hasattr(hub_store, "list_user_node_bindings"):
        return set()
    try:
        rows = hub_store.list_user_node_bindings() or []
    except Exception:
        return set()
    aliases = resolve_node_aliases(ctx, node_name) if node_name else set()
    exact_matches: set[str] = set()
    wildcard_matches: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if _extract_binding_uid(row) != uid:
            continue
        srv = str(row.get("server_username") or "").strip()
        if not srv:
            continue
        b_node = str(row.get("node_id") or "").strip()
        if not aliases or b_node in aliases:
            exact_matches.add(srv)
        elif b_node == "*":
            wildcard_matches.add(srv)
    return exact_matches if exact_matches else wildcard_matches


def _verify_slurm_job_ownership(
    ctx: Any,
    sched: Any,
    caller: Any,
    job_id: str,
    *,
    meta: Mapping[str, Any] | None = None,
    detail: Mapping[str, Any] | None = None,
    require_cancel_user: bool = False,
    allow_detail_lookup: bool = True,
) -> tuple[str | None, Mapping[str, Any] | None]:
    """Fail-closed Slurm job ownership check shared by `cancel_job`, `report_job_progress`, and workdir `get_job_logs`."""
    eff_meta = meta if meta is not None else (ctx.store.get_job_meta(job_id) or {})
    if detail is not None:
        eff_detail: Mapping[str, Any] | None = detail
    elif (
        allow_detail_lookup
        and sched is not None
        and hasattr(sched, "get_job_detail")
        and (not hasattr(sched, "is_available") or sched.is_available())
    ):
        eff_detail = sched.get_job_detail(job_id)
    else:
        eff_detail = None

    meta_user = str(eff_meta.get("user") or "").strip() or None
    detail_user = str((eff_detail or {}).get("user") or "").strip() or None
    job_os_user = detail_user or meta_user
    raw_job_uid = (eff_detail or {}).get("userId")
    if raw_job_uid is None:
        raw_job_uid = (eff_detail or {}).get("uid")
    job_uid: int | None = None
    if isinstance(raw_job_uid, int) and not isinstance(raw_job_uid, bool):
        job_uid = raw_job_uid
    elif isinstance(raw_job_uid, float) and math.isfinite(raw_job_uid) and raw_job_uid.is_integer():
        job_uid = int(raw_job_uid)
    elif isinstance(raw_job_uid, str):
        stripped_job_uid = raw_job_uid.strip()
        if stripped_job_uid and stripped_job_uid.isascii() and stripped_job_uid.isdigit():
            job_uid = int(stripped_job_uid)

    job_uid_user: str | None = None
    job_uid_local_uid: int | None = None
    if job_uid is not None and pwd is not None:
        try:
            pw_job_entry = pwd.getpwuid(job_uid)
        except KeyError:
            pw_job_entry = None
        if pw_job_entry is not None:
            job_uid_user = str(pw_job_entry.pw_name or "").strip() or None
            job_uid_local_uid = int(pw_job_entry.pw_uid)

    submit_as_user = bool(getattr(sched, "submit_as_user", False)) if sched is not None else False
    cancel_user = job_os_user or job_uid_user

    if is_auth_enforced_non_admin(caller):
        auth_user, _, _ = caller_identity(caller)
        if not auth_user:
            raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
        current_os_user = resolve_local_os_user()

        def _is_safe_non_admin_user(name: str | None) -> bool:
            clean = str(name or "").strip()
            if not clean:
                return False
            if clean.lower() in _HUB_PROTECTED_USERS or clean.lower() == "local-admin":
                return False
            if current_os_user and clean == current_os_user:
                return False
            return True

        def _is_safe_local_account_name(name: str) -> bool:
            if not _is_safe_non_admin_user(name):
                return False
            if pwd is not None:
                try:
                    entry = pwd.getpwnam(name)
                except KeyError:
                    entry = None
                if entry is not None:
                    pw_name = str(entry.pw_name or "").strip()
                    if int(entry.pw_uid) < 1000 or not _is_safe_non_admin_user(pw_name):
                        return False
            return True

        if meta_user is None and detail_user is None and job_uid is None:
            raise RouteError(403, f"Cannot verify ownership of job {job_id}", code="FORBIDDEN")

        bindings = _list_caller_bindings(ctx, auth_user)
        allowed_users: set[str] = set()
        allowed_uids: set[int] = set()
        if (not submit_as_user or not bindings) and _is_safe_local_account_name(auth_user):
            allowed_users.add(auth_user)
        for b in bindings:
            su = str(b.get("server_username") or "").strip()
            if su and _is_safe_local_account_name(su):
                allowed_users.add(su)
            b_uid = _extract_binding_uid(b)
            if b_uid is not None and b_uid >= 1000:
                if pwd is not None:
                    try:
                        pw_entry = pwd.getpwuid(b_uid)
                    except KeyError:
                        pw_entry = None
                    if pw_entry is not None:
                        pw_name = str(pw_entry.pw_name or "").strip()
                        pw_uid = int(pw_entry.pw_uid)
                        if pw_uid >= 1000 and _is_safe_non_admin_user(pw_name):
                            allowed_users.add(pw_name)
                            allowed_uids.add(b_uid)
                else:
                    allowed_uids.add(b_uid)
                    placeholder_name = f"rexp_u{b_uid}"
                    if _is_safe_non_admin_user(placeholder_name):
                        allowed_users.add(placeholder_name)

        # P2-15: When `submitAsUser=False`, Hub submits all jobs under the Hub service OS account
        # (`current_os_user` / `current_os_uid`) and records the authenticated Hub caller in `job_meta.user`.
        # Trust stored `meta_user` against the caller's allowed identities when live Slurm detail reports
        # the Hub service OS account, while still failing closed if `meta_user` is missing or mismatched!
        if not submit_as_user and meta_user is not None:
            if not _is_safe_local_account_name(meta_user) or meta_user not in allowed_users:
                raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
            current_os_uid: int | None = None
            if pwd is not None and current_os_user:
                try:
                    current_os_uid = int(pwd.getpwnam(current_os_user).pw_uid)
                except KeyError:
                    current_os_uid = None
            if current_os_uid is None and hasattr(os, "geteuid"):
                try:
                    current_os_uid = int(os.geteuid())
                except OSError:
                    current_os_uid = None
            detail_user_is_hub = bool(current_os_user and detail_user == current_os_user)
            detail_uid_is_hub = bool(current_os_uid is not None and job_uid is not None and job_uid == current_os_uid)
            if detail_user is not None and not detail_user_is_hub:
                if not _is_safe_local_account_name(detail_user) or detail_user not in allowed_users:
                    raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
            if job_uid is not None and not detail_uid_is_hub:
                if job_uid < 1000 or (job_uid_local_uid is not None and job_uid_local_uid < 1000):
                    raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
                if job_uid_user is not None and not _is_safe_non_admin_user(job_uid_user):
                    raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
                if job_uid not in allowed_uids and (job_uid_user is None or job_uid_user not in allowed_users):
                    raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
            return cancel_user, eff_detail

        if job_uid is not None and job_uid < 1000:
            raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
        if job_uid_local_uid is not None and job_uid_local_uid < 1000:
            raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
        if job_uid_user is not None and not _is_safe_non_admin_user(job_uid_user):
            raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
        for src_user in (meta_user, detail_user):
            if src_user is not None and not _is_safe_local_account_name(src_user):
                raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")

        # Require consistent ownership match across all present job identity sources
        if meta_user is not None and meta_user not in allowed_users:
            raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
        if detail_user is not None and detail_user not in allowed_users:
            raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")
        if job_uid is not None:
            if job_uid_user is not None:
                uid_matches = (job_uid in allowed_uids) or (job_uid_user in allowed_users)
                if uid_matches and pwd is not None:
                    for src_user in (detail_user, meta_user):
                        if not src_user:
                            continue
                        try:
                            src_pw = pwd.getpwnam(src_user)
                        except KeyError:
                            src_pw = None
                        if src_pw is not None and int(src_pw.pw_uid) != job_uid:
                            uid_matches = False
                            break
            else:
                if job_uid in allowed_uids:
                    uid_matches = True
                elif (meta_user is not None or detail_user is not None) and not allowed_uids:
                    uid_matches = True
                    if pwd is not None:
                        for src_user in (detail_user, meta_user):
                            if not src_user:
                                continue
                            try:
                                src_pw = pwd.getpwnam(src_user)
                            except KeyError:
                                src_pw = None
                            if src_pw is not None and int(src_pw.pw_uid) != job_uid:
                                uid_matches = False
                                break
                else:
                    uid_matches = False
            if not uid_matches:
                raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")

        if require_cancel_user and submit_as_user and not cancel_user and job_uid is not None:
            matching_su = sorted(
                {
                    str(b.get("server_username") or "").strip()
                    for b in bindings
                    if _extract_binding_uid(b) == job_uid
                    and _is_safe_local_account_name(str(b.get("server_username") or "").strip())
                }
            )
            if len(matching_su) == 1:
                cancel_user = matching_su[0]
        if require_cancel_user and submit_as_user and not cancel_user:
            raise RouteError(
                403,
                f"Cannot resolve target OS user to cancel job {job_id}",
                code="FORBIDDEN",
            )

    return cancel_user, eff_detail


def _verify_strict_own_pending_job(
    ctx: Any,
    sched: Any,
    caller: Any,
    job_id: str,
    *,
    meta: Mapping[str, Any] | None,
    live_job: Mapping[str, Any] | None,
) -> None:
    """Strictly verify caller owns a strictly-PENDING Slurm job (even for `admin` or `strategy=='none'`).

    Raises `RouteError(409, ..., code='CONFIRMATION_REQUIRED')` if the job is not strictly pending
    or does not strictly belong to `caller` across both `job_meta` and live Slurm detail.
    """
    if live_job is None or not is_strictly_pending_slurm_job(live_job):
        raise RouteError(
            409,
            "Job is not strictly PENDING; explicit confirm=true is required",
            code="CONFIRMATION_REQUIRED",
        )

    caller_id, strategy, _ = caller_identity(caller)
    eff_meta = meta if isinstance(meta, Mapping) else {}
    meta_user = str(eff_meta.get("user") or "").strip() or None
    live_user = str(live_job.get("user") or "").strip() or None
    live_uid = _extract_job_uid(live_job)
    current_os_user = resolve_local_os_user()
    current_os_uid: int | None = None
    if pwd is not None and current_os_user:
        try:
            current_os_uid = int(pwd.getpwnam(current_os_user).pw_uid)
        except KeyError:
            current_os_uid = None
    if current_os_uid is None and hasattr(os, "geteuid"):
        try:
            current_os_uid = int(os.geteuid())
        except OSError:
            current_os_uid = None

    def _deny_owner() -> None:
        raise RouteError(
            409,
            "Job does not strictly belong to caller; explicit confirm=true is required",
            code="CONFIRMATION_REQUIRED",
        )

    if strategy == "none":
        if meta_user is None and live_user is None:
            _deny_owner()
        allowed_meta = {"local-admin"}
        if current_os_user:
            allowed_meta.add(current_os_user)
        allowed_live = {"local-admin"}
        if current_os_user:
            allowed_live.add(current_os_user)
        if meta_user is not None:
            if meta_user not in allowed_meta:
                _deny_owner()
            if live_user is not None and live_user not in allowed_live:
                _deny_owner()
        else:
            if not live_user or live_user not in allowed_live:
                _deny_owner()
        return

    if not caller_id:
        _deny_owner()

    # Determine job's placement scope for binding lookup (never leak unrelated node bindings)
    scope_nodes: list[str] | None = None
    bh = str(live_job.get("batchHost") or "").strip()
    nlist = [str(n).strip() for n in (live_job.get("nodeList") or ()) if str(n).strip()]
    req_nodes = expand_slurm_hostlist(str(live_job.get("requiredNodes") or ""))
    part = str(live_job.get("partition") or "").strip()
    if bh:
        scope_nodes = [bh]
    elif nlist:
        scope_nodes = nlist
    elif req_nodes:
        scope_nodes = req_nodes
    elif part:
        part_nodes = _node_ids_for_partition(ctx, part)
        if not part_nodes and sched is not None and hasattr(sched, "list_nodes"):
            try:
                norm_part = part.rstrip("*").lower()
                for sn in sched.list_nodes() or ():
                    if not isinstance(sn, Mapping):
                        continue
                    sn_parts = [str(p or "").strip().rstrip("*").lower() for p in (sn.get("partitions") or ())]
                    if norm_part in sn_parts:
                        sn_name = str(sn.get("name") or "").strip()
                        if sn_name:
                            part_nodes.add(sn_name)
            except Exception:
                pass
        if part_nodes:
            scope_nodes = sorted(part_nodes)

    ident = resolve_caller_identities(ctx, caller_id, node_name=scope_nodes)
    allowed_names: set[str] = {caller_id} | set(ident["server_usernames"]) | set(ident["hub_placeholders"])
    allowed_uids: set[int] = set(ident["uids"])
    submit_as_user = bool(getattr(sched, "submit_as_user", False)) if sched is not None else False

    if not submit_as_user:
        # When submitAsUser=False and auth is enforced, require meta_user to exist and match caller,
        # AND require live_user (if present) to match either caller's allowed names or Hub service user.
        if not meta_user or meta_user not in allowed_names:
            _deny_owner()
        if live_user is not None and live_user not in allowed_names:
            if not (current_os_user and live_user == current_os_user):
                _deny_owner()
        if live_uid is not None:
            uid_is_hub = bool(current_os_uid is not None and live_uid == current_os_uid)
            if not uid_is_hub:
                if live_uid < 1000:
                    _deny_owner()
                live_uid_name: str | None = None
                if pwd is not None:
                    try:
                        live_uid_name = str(pwd.getpwuid(live_uid).pw_name or "").strip() or None
                    except KeyError:
                        live_uid_name = None
                if live_uid not in allowed_uids and (live_uid_name is None or live_uid_name not in allowed_names):
                    _deny_owner()
        return

    # submitAsUser=True with auth enforced: both meta_user and live_user (when present) must match caller!
    if meta_user is None and live_user is None and live_uid is None:
        _deny_owner()
    if meta_user is not None and meta_user not in allowed_names:
        _deny_owner()
    if live_user is not None and live_user not in allowed_names:
        _deny_owner()
    if live_uid is not None:
        if live_uid < 1000:
            _deny_owner()
        live_uid_name = None
        if pwd is not None:
            try:
                live_uid_name = str(pwd.getpwuid(live_uid).pw_name or "").strip() or None
            except KeyError:
                live_uid_name = None
        if live_uid in allowed_uids or (live_uid_name is not None and live_uid_name in allowed_names):
            pass
        elif not allowed_uids and (live_user is not None and live_user in allowed_names):
            if pwd is not None and live_uid_name is not None and live_uid_name != live_user:
                _deny_owner()
        else:
            _deny_owner()


def _extract_binding_uid(binding: Mapping[str, Any]) -> int | None:
    """Return recorded non-negative UID from a binding, ignoring None and negative sentinels (-1)."""
    raw = binding.get("uid")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    if raw < 0:
        return None
    return raw


def _store_nodes(ctx: Any) -> list[dict[str, Any]]:
    store = getattr(ctx, "store", None)
    if store is None:
        return []
    list_nodes = getattr(store, "list_nodes", None)
    if not callable(list_nodes):
        return []
    try:
        return [n for n in (list_nodes() or []) if isinstance(n, Mapping)]
    except Exception:
        return []


def _node_ids_for_partition(ctx: Any, partition: str) -> set[str]:
    """Return Hub node IDs / Slurm node names belonging to `partition` from `ctx.store`."""
    target = str(partition or "").strip().rstrip("*").lower()
    if not target:
        return set()
    matched: set[str] = set()
    for n in _store_nodes(ctx):
        hit = False
        zone = str(n.get("zone") or "").strip().rstrip("*").lower()
        if zone and zone == target:
            hit = True
        if not hit:
            raw_parts = n.get("partitions")
            if isinstance(raw_parts, (list, tuple, set)):
                for p in raw_parts:
                    if str(p or "").strip().rstrip("*").lower() == target:
                        hit = True
                        break
        if not hit:
            meta = n.get("meta")
            if isinstance(meta, Mapping):
                meta_parts = meta.get("partitions")
                if isinstance(meta_parts, (list, tuple, set)):
                    for p in meta_parts:
                        if str(p or "").strip().rstrip("*").lower() == target:
                            hit = True
                            break
        if not hit and target.startswith("zone-"):
            for feat in n.get("features") or []:
                if str(feat or "").strip().lower() == target:
                    hit = True
                    break
        if hit:
            nid = str(n.get("id") or "").strip()
            if nid:
                matched.add(nid)
            sname = str(n.get("slurmNode") or "").strip()
            if sname:
                matched.add(sname)
    return matched


def _resolve_hub_local_user_for_uid(
    uid: int,
    *,
    auth_user: str,
    is_admin: bool,
    current_os_user: str | None,
) -> str | None:
    """Resolve a recorded compute-node UID to the local Hub POSIX username (e.g. `rexp_u<uid>`)."""
    if uid < 1000:
        raise RouteError(
            403,
            f"Binding for user '{auth_user}' references protected system UID {uid}",
            code="FORBIDDEN_HUB_UID_CONFLICT",
        )
    if pwd is None:
        return None
    try:
        pw_entry = pwd.getpwuid(uid)
    except KeyError as exc:
        raise RouteError(
            409,
            f"Hub host is missing local placeholder account for UID {uid} "
            f"(run: sudo useradd -M -s /usr/sbin/nologin -u {uid} rexp_u{uid})",
            code="HUB_UID_PLACEHOLDER_MISSING",
        ) from exc
    hub_user = str(pw_entry.pw_name or "").strip()
    hub_uid = int(pw_entry.pw_uid)
    if not hub_user or hub_uid < 1000 or hub_user.lower() in _HUB_PROTECTED_USERS:
        raise RouteError(
            403,
            f"UID {uid} resolves to protected account '{hub_user or uid}' on Hub host",
            code="FORBIDDEN_HUB_UID_CONFLICT",
        )
    if current_os_user and hub_user == current_os_user and not is_admin:
        raise RouteError(
            403,
            f"UID {uid} conflicts with Hub service user '{current_os_user}'",
            code="FORBIDDEN_HUB_UID_CONFLICT",
        )
    return hub_user


def _resolve_submission_user(
    ctx: Any,
    sched: Any,
    caller: Any,
    body: dict[str, Any],
) -> None:
    """Resolve `body['user']` from caller identity and `user_node_bindings`."""
    if caller is None:
        return
    strategy = str(getattr(caller, "strategy", "none") or "none").strip().lower()
    if strategy == "none":
        return
    auth_user = str(getattr(caller, "user_id", "") or "").strip()
    if not auth_user:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")

    submit_as_user = bool(getattr(sched, "submit_as_user", False))
    explicit_user = str(body.get("user") or "").strip()
    is_admin = getattr(caller, "role", None) == "admin"
    admin_override = bool(is_admin and explicit_user)

    bindings = _list_caller_bindings(ctx, auth_user)
    by_node: dict[str, dict[str, Any]] = {}
    for b in bindings:
        nid = str(b.get("node_id") or "").strip()
        su = str(b.get("server_username") or "").strip()
        if nid and su:
            by_node[nid] = {
                "node_id": nid,
                "server_username": su,
                "uid": _extract_binding_uid(b),
            }
    wildcard_binding = by_node.get("*")

    node_aliases: dict[str, set[str]] = {}
    for n in _store_nodes(ctx):
        nid = str(n.get("id") or "").strip()
        sname = str(n.get("slurmNode") or "").strip()
        if nid and sname and nid != sname:
            node_aliases.setdefault(nid, set()).add(sname)
            node_aliases.setdefault(sname, set()).add(nid)

    # Read nodelist and candidate_nodes separately into normalized non-empty lists FIRST
    # so `{"nodelist": [], "candidate_nodes": ["node-flagship"]}` never bypasses node bindings!
    def _normalize_node_field(raw_val: Any, label: str) -> list[str]:
        if raw_val is None or raw_val == "":
            return []
        if isinstance(raw_val, str):
            return [n.strip() for n in raw_val.split(",") if n.strip()]
        if isinstance(raw_val, (list, tuple, set)):
            return [str(n).strip() for n in raw_val if str(n).strip()]
        raise RouteError(
            400,
            f"Expected string or list of strings for {label}, got {type(raw_val).__name__}",
            code="INVALID_JOB_SPEC",
        )

    raw_nodelist: Any = None
    for key in ("nodelist", "nodeList", "nodes"):
        if key in body and body[key] is not None:
            raw_nodelist = body[key]
            break
    raw_candidates: Any = None
    for key in ("candidate_nodes", "candidateNodes"):
        if key in body and body[key] is not None:
            raw_candidates = body[key]
            break
    norm_nl = _normalize_node_field(raw_nodelist, "nodelist")
    norm_cands = _normalize_node_field(raw_candidates, "candidate_nodes")
    req_nodes: list[str] = norm_nl or norm_cands

    raw_partition = body.get("partition")
    req_partition = str(raw_partition).strip() if raw_partition is not None else ""

    resolved_os_user: str | None = None
    resolved_uid: int | None = None
    matched_server_users: set[str] = set()

    if req_nodes:
        matched_bindings: list[dict[str, Any]] = []
        missing: list[str] = []
        for node in req_nodes:
            entry = by_node.get(node)
            if entry is None:
                for alias in node_aliases.get(node, ()):
                    if alias in by_node:
                        entry = by_node[alias]
                        break
            if entry is None:
                entry = wildcard_binding
            if entry is not None:
                matched_bindings.append(entry)
            else:
                missing.append(node)

        low_uids = [b["uid"] for b in matched_bindings if b["uid"] is not None and b["uid"] < 1000]
        if low_uids and submit_as_user and not admin_override:
            raise RouteError(
                403,
                f"Binding for user '{auth_user}' references protected system UID {low_uids[0]}",
                code="FORBIDDEN_HUB_UID_CONFLICT",
            )

        distinct_users = sorted({b["server_username"] for b in matched_bindings if b["server_username"]})
        distinct_uids = sorted({b["uid"] for b in matched_bindings if b["uid"] is not None and b["uid"] >= 1000})
        all_have_uid = bool(matched_bindings) and all(
            b["uid"] is not None and b["uid"] >= 1000 for b in matched_bindings
        )
        uniform_uid_resolves = bool(all_have_uid and len(distinct_uids) == 1 and submit_as_user and pwd is not None)

        if len(distinct_uids) > 1:
            raise RouteError(
                400,
                f"Conflicting Linux UID bindings for user '{auth_user}' across nodes {req_nodes}: {distinct_uids}",
                code="AMBIGUOUS_NODE_BINDING",
            )
        if len(distinct_users) > 1 and not uniform_uid_resolves:
            raise RouteError(
                400,
                f"Conflicting Linux account bindings for user '{auth_user}' across nodes {req_nodes}: {distinct_users}",
                code="AMBIGUOUS_NODE_BINDING",
            )
        if missing and submit_as_user and not admin_override:
            raise RouteError(
                403,
                f"No Linux account binding configured for user '{auth_user}' on node(s): {', '.join(missing)}",
                code="NO_NODE_BINDING",
            )
        if matched_bindings and not missing:
            resolved_os_user = distinct_users[0] if distinct_users else None
            resolved_uid = distinct_uids[0] if len(distinct_uids) == 1 else None
            matched_server_users = set(distinct_users)
    else:
        partition_scoped = False
        known_partition = False
        candidate_bindings: list[dict[str, Any]] = []
        if req_partition:
            part_node_ids = _node_ids_for_partition(ctx, req_partition)
            if part_node_ids:
                known_partition = True
                scoped = [b for nid, b in by_node.items() if nid != "*" and nid in part_node_ids]
                if scoped:
                    candidate_bindings = scoped
                    partition_scoped = True
                elif wildcard_binding is not None:
                    candidate_bindings = [wildcard_binding]
                    partition_scoped = True
                else:
                    candidate_bindings = []
                    partition_scoped = True
        if not known_partition and not candidate_bindings:
            candidate_bindings = list(by_node.values())

        if not candidate_bindings:
            if submit_as_user and not admin_override:
                msg = (
                    f"No Linux account binding configured for user '{auth_user}' on partition '{req_partition}'"
                    if known_partition
                    else f"No Linux account binding configured for user '{auth_user}'"
                )
                raise RouteError(403, msg, code="NO_NODE_BINDING")
        else:
            distinct_users = sorted({b["server_username"] for b in candidate_bindings if b["server_username"]})
            distinct_uids = sorted({b["uid"] for b in candidate_bindings if b["uid"] is not None and b["uid"] >= 1000})
            low_uids = [b["uid"] for b in candidate_bindings if b["uid"] is not None and b["uid"] < 1000]
            all_have_uid = all(b["uid"] is not None and b["uid"] >= 1000 for b in candidate_bindings)
            uniform_uid_resolves = bool(all_have_uid and len(distinct_uids) == 1 and submit_as_user and pwd is not None)

            is_ambiguous = len(distinct_uids) > 1 or (len(distinct_users) > 1 and not uniform_uid_resolves)
            if is_ambiguous:
                if not partition_scoped and wildcard_binding is not None:
                    wc_uid = wildcard_binding["uid"]
                    if wc_uid is not None and wc_uid < 1000 and submit_as_user and not admin_override:
                        raise RouteError(
                            403,
                            f"Binding for user '{auth_user}' references protected system UID {wc_uid}",
                            code="FORBIDDEN_HUB_UID_CONFLICT",
                        )
                    resolved_os_user = wildcard_binding["server_username"]
                    resolved_uid = wc_uid if (wc_uid is not None and wc_uid >= 1000) else None
                    matched_server_users = {resolved_os_user}
                elif submit_as_user and not admin_override:
                    raise RouteError(
                        400,
                        f"User '{auth_user}' has different Linux account bindings across nodes; specify nodelist or partition, or unify bindings",
                        code="AMBIGUOUS_NODE_BINDING",
                    )
            else:
                if low_uids and submit_as_user and not admin_override:
                    raise RouteError(
                        403,
                        f"Binding for user '{auth_user}' references protected system UID {low_uids[0]}",
                        code="FORBIDDEN_HUB_UID_CONFLICT",
                    )
                resolved_os_user = distinct_users[0] if distinct_users else None
                resolved_uid = distinct_uids[0] if len(distinct_uids) == 1 else None
                matched_server_users = set(distinct_users)

    current_os_user = resolve_local_os_user() if submit_as_user else None
    resolved_hub_user: str | None = None
    if submit_as_user and not admin_override and resolved_uid is not None:
        resolved_hub_user = _resolve_hub_local_user_for_uid(
            resolved_uid,
            auth_user=auth_user,
            is_admin=is_admin,
            current_os_user=current_os_user,
        )

    if submit_as_user and explicit_user and not is_admin:
        allowed_self: set[str] = set()
        if (
            auth_user.lower() not in _HUB_PROTECTED_USERS
            and auth_user.lower() != "local-admin"
            and (not current_os_user or auth_user != current_os_user)
        ):
            allowed_self.add(auth_user)
        allowed_self.update(matched_server_users)
        if resolved_os_user:
            allowed_self.add(resolved_os_user)
        if resolved_hub_user:
            allowed_self.add(resolved_hub_user)
        if explicit_user not in allowed_self:
            raise RouteError(
                403,
                f"Non-admin caller '{auth_user}' cannot submit job as '{explicit_user}'",
                code="FORBIDDEN_USER_SPOOF",
            )

    # P2-15: NEVER trust untrusted `body["user"]` from non-admins even when `submitAsUser=False`!
    if admin_override:
        target_user = explicit_user
    elif submit_as_user:
        target_user = resolved_hub_user or resolved_os_user or explicit_user or auth_user
    else:
        target_user = resolved_os_user or auth_user
    if submit_as_user:
        low_target = target_user.lower()
        if low_target == "root":
            raise RouteError(403, "Refused to submit Slurm job as root", code="FORBIDDEN_ROOT_USER")
        if low_target == "local-admin":
            raise RouteError(
                403,
                "Refused to submit Slurm job as synthetic user 'local-admin'",
                code="FORBIDDEN_HUB_UID_CONFLICT",
            )
        if low_target in _HUB_PROTECTED_USERS:
            raise RouteError(
                403,
                f"Refused to submit Slurm job as protected account '{target_user}'",
                code="FORBIDDEN_HUB_UID_CONFLICT",
            )
        if pwd is not None:
            try:
                target_pw = pwd.getpwnam(target_user)
            except KeyError:
                target_pw = None
            if target_pw is not None:
                target_pw_uid = int(target_pw.pw_uid)
                target_pw_name = str(target_pw.pw_name or "").strip()
                if (
                    target_pw_uid < 1000
                    or not target_pw_name
                    or target_pw_name.lower() in _HUB_PROTECTED_USERS
                ):
                    raise RouteError(
                        403,
                        f"Refused to submit Slurm job as protected system account '{target_user}' (uid={target_pw_uid})",
                        code="FORBIDDEN_HUB_UID_CONFLICT",
                    )
                if current_os_user and target_pw_name == current_os_user and not is_admin:
                    raise RouteError(
                        403,
                        f"User '{auth_user}' cannot submit job as Hub service user '{current_os_user}'",
                        code="FORBIDDEN_HUB_UID_CONFLICT",
                    )
        if current_os_user and target_user == current_os_user and not is_admin:
            raise RouteError(
                403,
                f"User '{auth_user}' cannot submit job as Hub service user '{current_os_user}'",
                code="FORBIDDEN_HUB_UID_CONFLICT",
            )
    body["user"] = target_user


def _is_local_node_name(node_name: str | None, store_node: Mapping[str, Any] | None) -> bool:
    if not node_name:
        return True
    if store_node and isinstance(store_node.get("ssh"), Mapping) and store_node["ssh"].get("local"):
        return True
    local_host = socket.gethostname().strip().lower()
    short_host = local_host.split(".", 1)[0]
    cand = str(node_name).strip().lower()
    return cand in (local_host, short_host, "localhost")


def _resolve_cloud_slurm_ssh_fallback(ctx: Any, target_node: str) -> dict[str, Any] | None:
    """Resolve SSH descriptor for a cloud Slurm node from `cloud` module's `slurm_manager` or config."""
    if ctx is None or not target_node:
        return None
    host, registry = _extract_host_and_registry(ctx)
    mgr: Any = None
    if host is not None and isinstance(getattr(host, "modules", None), Mapping):
        cloud_entry = host.modules.get("cloud")
        cloud_plugin = cloud_entry.get("plugin") if isinstance(cloud_entry, Mapping) else None
        if cloud_plugin is not None:
            mgr = getattr(cloud_plugin, "_slurm_manager", None)

    ssh_cfg_path_str = ""
    default_jump = ""
    if mgr is not None:
        raw_cfg = getattr(mgr, "ssh_config_path", None)
        if raw_cfg:
            ssh_cfg_path_str = str(raw_cfg).strip()
        default_jump = str(getattr(mgr, "jump_host", "") or "").strip()
        if hasattr(mgr, "list_attachments"):
            try:
                atts = mgr.list_attachments(include_detached=False) or []
            except Exception:
                atts = []
            for att in atts:
                if not isinstance(att, Mapping):
                    continue
                if str(att.get("nodeName") or "").strip() != target_node:
                    continue
                eff_jump = str(att.get("jumpHost") or default_jump or "").strip()
                if ssh_cfg_path_str:
                    desc: dict[str, Any] = {
                        "alias": target_node,
                        "configFile": ssh_cfg_path_str,
                        "commandHint": f"ssh -F {ssh_cfg_path_str} {target_node}",
                    }
                    if eff_jump:
                        desc["jumpHost"] = eff_jump
                    return desc
                if att.get("sshHost"):
                    desc = {
                        "host": str(att["sshHost"]).strip(),
                        "port": int(att.get("sshPort") or 22),
                        "user": str(att.get("sshUser") or "root").strip() or "root",
                    }
                    if eff_jump:
                        desc["jumpHost"] = eff_jump
                    return desc

    if not ssh_cfg_path_str and registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            raw_cc = registry.get_plugin_config("modules", "cloud") or {}
            sc_cfg = raw_cc.get("slurmCloud") if isinstance(raw_cc, Mapping) and isinstance(raw_cc.get("slurmCloud"), Mapping) else {}
            raw_path = str(sc_cfg.get("sshConfigPath") or "").strip()
            if raw_path:
                ssh_cfg_path_str = str(Path(raw_path).expanduser())
            if not default_jump:
                default_jump = str(sc_cfg.get("jumpHost") or "").strip()
        except Exception:
            pass

    if ssh_cfg_path_str:
        cfg_file = Path(ssh_cfg_path_str)
        try:
            if cfg_file.is_file():
                cfg_text = cfg_file.read_text(encoding="utf-8", errors="ignore")
                if re.search(rf"(?m)^\s*Host\s+(?:.*\s)?{re.escape(target_node)}(?:\s|$)", cfg_text):
                    desc = {
                        "alias": target_node,
                        "configFile": str(cfg_file),
                        "commandHint": f"ssh -F {cfg_file} {target_node}",
                    }
                    if default_jump:
                        desc["jumpHost"] = default_jump
                    return desc
        except OSError:
            pass
    return None


def _find_store_node_for_slurm(store: Any, slurm_node: str | None, *, ctx: Any = None) -> dict[str, Any] | None:
    if not slurm_node:
        return None
    target = str(slurm_node).strip()
    if not target:
        return None
    candidates: list[dict[str, Any]] = []
    if store is not None:
        direct = store.get_node(target) if hasattr(store, "get_node") else None
        if direct:
            candidates.append(direct)
        if hasattr(store, "list_nodes"):
            for n in store.list_nodes():
                if n is direct:
                    continue
                matched = False
                if str(n.get("slurmNode") or "").strip() == target:
                    matched = True
                elif str(n.get("nodeName") or "").strip() == target:
                    matched = True
                else:
                    att = n.get("slurmAttachment")
                    if isinstance(att, Mapping) and str(att.get("nodeName") or "").strip() == target:
                        matched = True
                    else:
                        meta = n.get("meta")
                        if isinstance(meta, Mapping):
                            ca = meta.get("cloudAttachment") or meta.get("slurmAttachment")
                            if isinstance(ca, Mapping) and str(ca.get("nodeName") or "").strip() == target:
                                matched = True
                if matched:
                    candidates.append(n)
    for n in candidates:
        if bool(n.get("ssh")):
            return n
    best = candidates[0] if candidates else None
    if ctx is not None and (best is None or not best.get("ssh")):
        fallback_ssh = _resolve_cloud_slurm_ssh_fallback(ctx, target)
        if fallback_ssh:
            if best is not None:
                merged = dict(best)
                merged["ssh"] = fallback_ssh
                return merged
            return {
                "id": target,
                "slurmNode": target,
                "zone": "zone-cloud",
                "ssh": fallback_ssh,
            }
    return best


# ---------------------------------------------------------------------------
# Candidate Node Set Expansion, Project Node Reservations, and Node Env Profiles
# ---------------------------------------------------------------------------

_RESERVATIONS_LOCK = threading.RLock()
_RESERVATIONS_KV_PLUGIN = "jobs"
_RESERVATIONS_KV_KEY = "node_reservations"
_MAX_RESERVATION_NOTE_LEN = 200


def _sanitize_reservation_note(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("note must be a string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("note must not contain control characters")
    clean = raw.strip()
    if len(clean) > _MAX_RESERVATION_NOTE_LEN:
        raise ValueError(f"note must be at most {_MAX_RESERVATION_NOTE_LEN} characters")
    return clean


def _load_node_reservations(store: Any) -> dict[str, dict[str, Any]]:
    if store is None or not hasattr(store, "get_plugin_kv"):
        return {}
    with _RESERVATIONS_LOCK:
        raw = store.get_plugin_kv(_RESERVATIONS_KV_PLUGIN, _RESERVATIONS_KV_KEY)
        if not isinstance(raw, Mapping):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for node_key, rec in raw.items():
            if not isinstance(rec, Mapping):
                continue
            n_name = str(rec.get("node") or node_key or "").strip()
            proj = str(rec.get("project") or "").strip()
            if not n_name or not proj:
                continue
            out[n_name] = {
                "node": n_name,
                "project": proj,
                "reservedBy": str(rec.get("reservedBy") or ""),
                "reservedAt": str(rec.get("reservedAt") or ""),
                "note": str(rec.get("note") or ""),
            }
        return out


def _save_node_reservations(store: Any, reservations: Mapping[str, Mapping[str, Any]]) -> None:
    if store is None or not hasattr(store, "set_plugin_kv"):
        return
    clean = {str(k): dict(v) for k, v in reservations.items()}
    store.set_plugin_kv(_RESERVATIONS_KV_PLUGIN, _RESERVATIONS_KV_KEY, clean)


def _node_partitions_normalized(node: Mapping[str, Any]) -> tuple[list[str], set[str]]:
    """Return `(normalized_partitions, default_marked_partitions)` for a Slurm node dict."""
    parts: list[str] = []
    defaults: set[str] = set()
    for raw_p in node.get("partitions") or ():
        txt = str(raw_p or "").strip()
        if not txt:
            continue
        is_def = txt.endswith("*")
        clean = txt.rstrip("*")
        if clean:
            if clean not in parts:
                parts.append(clean)
            if is_def:
                defaults.add(clean)
    return parts, defaults


def _expand_candidate_nodes(
    sched: Any,
    spec_or_candidates: Any,
    *,
    partition: str | None,
    exclude_nodes: Sequence[str],
    slurm_nodes: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str | None, list[str]]:
    """Expand `candidate_nodes` into `(effective_partition, merged_exclude_nodes)` so Slurm picks the first free candidate."""
    if isinstance(spec_or_candidates, SubmitJobSpec):
        raw_cands = list(spec_or_candidates.candidate_nodes)
    elif isinstance(spec_or_candidates, str):
        raw_cands = [s.strip() for s in spec_or_candidates.split(",") if s.strip()]
    elif isinstance(spec_or_candidates, (list, tuple, set)):
        raw_cands = [str(s).strip() for s in spec_or_candidates if str(s).strip()]
    else:
        raw_cands = []

    try:
        candidates = validate_node_list(raw_cands, label="candidate_nodes")
    except ValueError as exc:
        raise RouteError(400, str(exc), code="INVALID_CANDIDATE_NODES") from exc

    if not candidates:
        return partition, list(exclude_nodes)

    nodes = list(slurm_nodes) if slurm_nodes is not None else list(sched.list_nodes() or [])
    node_by_name: dict[str, Mapping[str, Any]] = {}
    parts_by_node: dict[str, list[str]] = {}
    defaults_by_node: dict[str, set[str]] = {}
    for n in nodes:
        if not isinstance(n, Mapping):
            continue
        n_name = str(n.get("name") or "").strip()
        if not n_name:
            continue
        node_by_name[n_name] = n
        p_list, p_defs = _node_partitions_normalized(n)
        parts_by_node[n_name] = p_list
        defaults_by_node[n_name] = p_defs

    missing = [c for c in candidates if c not in node_by_name]
    if missing:
        raise RouteError(
            400,
            f"Unknown candidate node(s) not registered in Slurm: {', '.join(missing)}",
            code="INVALID_CANDIDATE_NODES",
        )

    eff_partition: str | None = str(partition).strip().rstrip("*") if (partition is not None and str(partition).strip()) else None
    if eff_partition:
        outside = [c for c in candidates if eff_partition not in parts_by_node.get(c, ())]
        if outside:
            raise RouteError(
                400,
                f"Candidate node(s) {', '.join(outside)} do not belong to partition '{eff_partition}'",
                code="INVALID_CANDIDATE_NODES",
            )
    else:
        common_parts = set(parts_by_node.get(candidates[0], ()))
        for c in candidates[1:]:
            common_parts &= set(parts_by_node.get(c, ()))
        if not common_parts:
            raise RouteError(
                400,
                f"Candidate nodes ({', '.join(candidates)}) share no common Slurm partition; "
                "specify 'partition' explicitly or choose nodes in the same partition",
                code="INVALID_CANDIDATE_NODES",
            )
        if len(common_parts) == 1:
            eff_partition = next(iter(common_parts))
        else:
            default_hits = sorted(
                p for p in common_parts if any(p in defaults_by_node.get(c, set()) for c in candidates)
            )
            eff_partition = default_hits[0] if default_hits else sorted(common_parts)[0]

    candidate_set = set(candidates)
    partition_nodes = [n_name for n_name, p_list in parts_by_node.items() if eff_partition in p_list]
    auto_excluded = sorted(n_name for n_name in partition_nodes if n_name not in candidate_set)
    merged_exclude = list(dict.fromkeys([*exclude_nodes, *auto_excluded]))
    return eff_partition, merged_exclude


def _enforce_node_reservations(
    ctx: Any,
    *,
    project: str | None,
    nodelist: Sequence[str],
    candidate_nodes: Sequence[str],
    exclude_nodes: Sequence[str],
    ignore_reservation: bool,
    is_admin: bool,
    slurm_nodes: Sequence[Mapping[str, Any]] | None = None,
    partition: str | None = None,
) -> tuple[list[str], list[str]]:
    """Enforce project node reservations; returns `(allowed_candidates, merged_exclude_nodes)`."""
    if ignore_reservation:
        if not is_admin:
            raise RouteError(
                403,
                "Only admins may bypass project node reservations with ignoreReservation=true",
                code="FORBIDDEN",
            )
        return list(candidate_nodes), list(exclude_nodes)

    reservations = _load_node_reservations(getattr(ctx, "store", None))
    if not reservations:
        return list(candidate_nodes), list(exclude_nodes)

    clean_proj = str(project or "").strip() or None
    conflicting = {
        node: rec
        for node, rec in reservations.items()
        if rec.get("project") and rec.get("project") != clean_proj
    }
    if not conflicting:
        return list(candidate_nodes), list(exclude_nodes)

    for n in nodelist:
        if n in conflicting:
            res_proj = conflicting[n]["project"]
            raise RouteError(
                409,
                f"Node '{n}' is reserved for project '{res_proj}' (job project={clean_proj or 'none'}); "
                "set matching project or ask an admin to override with ignoreReservation=true",
                code="NODE_RESERVED_FOR_PROJECT",
                details={"node": n, "reservedProject": res_proj, "jobProject": clean_proj},
            )

    if candidate_nodes:
        allowed_cands = [n for n in candidate_nodes if n not in conflicting]
        blocked_cands = [n for n in candidate_nodes if n in conflicting]
        if not allowed_cands:
            first_n = blocked_cands[0]
            first_proj = conflicting[first_n]["project"]
            conflicts = [{"node": n, "reservedProject": conflicting[n]["project"]} for n in blocked_cands]
            raise RouteError(
                409,
                f"All candidate nodes ({', '.join(blocked_cands)}) are reserved for other projects "
                f"(e.g. '{first_n}' is reserved for project '{first_proj}')",
                code="NODE_RESERVED_FOR_PROJECT",
                details={"conflicts": conflicts, "jobProject": clean_proj},
            )
        merged_exclude = list(dict.fromkeys([*exclude_nodes, *blocked_cands]))
        return allowed_cands, merged_exclude

    # Partition-wide (or cluster-wide) placement: auto-exclude known Slurm nodes reserved for other projects
    if slurm_nodes is not None:
        known_names: set[str] = set()
        part_names: set[str] = set()
        clean_part = str(partition or "").strip().rstrip("*")
        for sn in slurm_nodes:
            if not isinstance(sn, Mapping):
                continue
            sn_name = str(sn.get("name") or "").strip()
            if not sn_name:
                continue
            known_names.add(sn_name)
            if clean_part:
                p_list, _ = _node_partitions_normalized(sn)
                if clean_part in p_list:
                    part_names.add(sn_name)
        target_pool = part_names if (clean_part and part_names) else known_names
        auto_exclude = sorted(n for n in conflicting if n in target_pool)
    else:
        auto_exclude = sorted(conflicting.keys())

    merged_exclude = list(dict.fromkeys([*exclude_nodes, *auto_exclude]))
    return [], merged_exclude


# ---------------------------------------------------------------------------
# Feature #7: Node Environment / Model Dir / Recommended Python Inventory
# ---------------------------------------------------------------------------

_ENV_PROBE_CACHE_LOCK = threading.RLock()
# WeakKeyDictionary keyed by scope_owner (e.g., TelemetryStore or HubHost) to eliminate id() reuse collisions.
# Inner dict maps `clean_name -> (cached_mono, fresh_ttl_s, probed_dict_or_None, stale_until_mono)`.
_ENV_PROBE_CACHE: weakref.WeakKeyDictionary[
    Any, dict[str, tuple[float, float, dict[str, Any] | None, float]]
] = weakref.WeakKeyDictionary()
_ENV_PROBE_INFLIGHT: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
_ENV_PROBE_STOPPED: weakref.WeakSet[Any] = weakref.WeakSet()
_ENV_PROBE_WARMUP_ENABLED: weakref.WeakSet[Any] = weakref.WeakSet()
_MAX_ENV_PROBE_CACHE = 256
_DEFAULT_ENV_PROBE_TTL_S = 300.0
_DEFAULT_ENV_PROBE_STALE_MAX_S = 86400.0
_MAX_ENV_PROBE_NEG_TTL_S = 30.0
_CLOUD_PROVIDER_NAMES = frozenset({"autodl", "scnet", "mornai", "cloud-slurm"})

DEFAULT_CONTAINER_IMAGE_DIRS: tuple[str, ...] = (
    "/mnt/zone-shared/images",
    "/var/lib/rexp/enroot/images",
)

CONTAINER_IMAGE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "ngc-pytorch-25.01",
        "label": "NVIDIA NGC PyTorch 25.01 (CUDA 12.8)",
        "image": "nvcr.io/nvidia/pytorch:25.01-py3",
        "category": "training",
        "tags": ["pytorch", "cuda12", "ngc", "bf16", "fp8"],
    },
    {
        "id": "pytorch-2.5.1-cu124",
        "label": "PyTorch 2.5.1 CUDA 12.4 Runtime",
        "image": "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
        "category": "training",
        "tags": ["pytorch", "cuda12.4", "cudnn9"],
    },
    {
        "id": "vllm-openai-latest",
        "label": "vLLM OpenAI Serving (latest)",
        "image": "vllm/vllm-openai:latest",
        "category": "serving",
        "tags": ["vllm", "inference", "openai"],
    },
    {
        "id": "nvidia-cuda-12.4-devel",
        "label": "NVIDIA CUDA 12.4.1 Devel (Ubuntu 22.04)",
        "image": "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        "category": "devel",
        "tags": ["cuda12.4", "nvcc", "ubuntu22.04"],
    },
    {
        "id": "python-3.12-slim",
        "label": "Python 3.12 Slim",
        "image": "python:3.12-slim",
        "category": "utility",
        "tags": ["python3.12", "cpu", "lightweight"],
    },
)


def _configured_container_image_dirs(ctx: Any) -> list[str]:
    jobs_cfg = _jobs_module_config(ctx)
    raw = jobs_cfg.get("containerImageDirs") or jobs_cfg.get("container_image_dirs") or ()
    out: list[str] = []
    if isinstance(raw, str):
        candidates: list[Any] = [raw]
    elif isinstance(raw, (list, tuple, set)):
        candidates = list(raw)
    else:
        candidates = []
    for item in (*candidates, *DEFAULT_CONTAINER_IMAGE_DIRS):
        norm = _normalize_dir_for_compare(str(item or "").strip())
        if norm and norm.startswith("/") and norm != "/" and ".." not in str(item).split("/") and norm not in out:
            out.append(norm)
    return out


def _is_shared_container_image_dir(ctx: Any, dir_path: str) -> bool:
    """Return True if `dir_path` resides inside a shared/zone storage mount rather than a node-local dir."""
    norm = _normalize_dir_for_compare(dir_path)
    if not norm:
        return False
    shared_roots: list[str] = ["/mnt/zone-shared"]
    registry = getattr(ctx, "registry", None)
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            zones_cfg = registry.get_plugin_config("modules", "zones") or {}
        except Exception:
            zones_cfg = {}
        if isinstance(zones_cfg, Mapping):
            def_mp = _normalize_dir_for_compare(zones_cfg.get("defaultMountPath"))
            if def_mp and def_mp != "/" and def_mp not in shared_roots:
                shared_roots.append(def_mp)
            raw_zones = zones_cfg.get("zones")
            if isinstance(raw_zones, Mapping):
                for z_val in raw_zones.values():
                    if isinstance(z_val, Mapping):
                        z_mp = _normalize_dir_for_compare(z_val.get("mountPath"))
                        if z_mp and z_mp != "/" and z_mp not in shared_roots:
                            shared_roots.append(z_mp)
    return any(_dir_is_same_or_inside(norm, root) for root in shared_roots)


def _slurm_node_state_tokens(sn: Mapping[str, Any] | None) -> set[str]:
    """Return normalized uppercase Slurm node state tokens from list or string `state` fields."""
    if not isinstance(sn, Mapping):
        return set()
    raw = sn.get("state")
    if isinstance(raw, str):
        return {tok.strip().upper() for tok in re.split(r"[+,\s]+", raw) if tok.strip()}
    if isinstance(raw, (list, tuple, set)):
        tokens: set[str] = set()
        for item in raw:
            for tok in re.split(r"[+,\s]+", str(item or "")):
                if tok.strip():
                    tokens.add(tok.strip().upper())
        return tokens
    return set()


def _build_env_probe_shell_cmd(image_dirs: Sequence[str] = DEFAULT_CONTAINER_IMAGE_DIRS) -> str:
    img_parts: list[str] = []
    for raw_d in image_dirs:
        norm_d = _normalize_dir_for_compare(raw_d)
        if not norm_d or norm_d == "/":
            continue
        qd = shlex.quote(norm_d)
        img_parts.append(
            f'if [ -d {qd} ]; then printf "IMGDIR:%s\\n" {qd}; '
            f'for f in {qd}/*.sqsh; do '
            '[ -f "$f" ] && [ ! -L "$f" ] && stat -c "SQSH:%n\t%s\t%Y" "$f" 2>/dev/null; '
            "done | head -n 100; fi;"
        )
    container_probe = (
        'enroot version 2>/dev/null | head -n 1 | while IFS= read -r v; do '
        '[ -n "$v" ] && printf "ENROOT_VER:%s\\n" "$v"; done; '
        "if srun --help 2>&1 | grep -q -- '--container-image' || "
        "grep -Eqs '^[[:space:]]*(required|optional)[[:space:]]+[^#]*spank_pyxis\\.so' "
        "/etc/slurm/plugstack.conf /etc/slurm/plugstack.conf.d/*.conf 2>/dev/null; then "
        'printf "PYXIS:1\\n"; else printf "PYXIS:0\\n"; fi; '
        + " ".join(img_parts)
    )
    return f"{_ENV_PROBE_SHELL_CMD}; {container_probe}"


def _normalize_container_runtime(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    raw_supported = raw.get("supported")
    pyxis = raw.get("pyxis")
    enroot = raw.get("enroot")
    enroot_ver = str(raw.get("enrootVersion") or raw.get("enroot_version") or "").strip() or None
    if raw_supported is None and pyxis is None and enroot is None and not enroot_ver:
        return None
    pyxis_b = bool(pyxis) if pyxis is not None else bool(raw_supported)
    enroot_b = bool(enroot) if enroot is not None else bool(raw_supported or enroot_ver)
    supported_b = bool(raw_supported) if raw_supported is not None else bool(pyxis_b and enroot_b)
    engine = str(raw.get("engine") or "").strip() or ("enroot+pyxis" if supported_b else None)
    img_dirs = _dedup_str_list(raw.get("imageDirs") or raw.get("image_dirs") or ())
    local_images: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for item in raw.get("localImages") or raw.get("local_images") or ():
        if not isinstance(item, Mapping):
            continue
        p = str(item.get("path") or "").strip()
        if not p or not p.startswith("/") or p in seen_paths:
            continue
        seen_paths.add(p)
        name = str(item.get("name") or posixpath.basename(p)).strip()
        size_b = item.get("sizeBytes") if item.get("sizeBytes") is not None else item.get("size_bytes")
        mtime = item.get("mtime")
        try:
            size_i = max(0, int(size_b)) if size_b is not None else 0
        except (TypeError, ValueError):
            size_i = 0
        try:
            mtime_i = int(mtime) if mtime is not None else 0
        except (TypeError, ValueError):
            mtime_i = 0
        local_images.append({
            "name": name,
            "path": p,
            "sizeBytes": size_i,
            "mtime": mtime_i,
        })
    return {
        "supported": supported_b,
        "engine": engine,
        "pyxis": pyxis_b,
        "enroot": enroot_b,
        "enrootVersion": enroot_ver,
        "imageDirs": img_dirs,
        "localImages": local_images,
    }

_ENV_PROBE_SHELL_CMD = (
    "for p in /root/autodl-tmp/*venv*/bin/python /root/autodl-tmp/*venv*/bin/python3 "
    "/root/miniconda3/bin/python /root/miniconda3/envs/*/bin/python "
    "/opt/conda/bin/python /opt/conda/envs/*/bin/python /usr/bin/python3; do "
    '[ -x "$p" ] && printf "PY:%s\\n" "$p"; '
    "done; "
    "for d in /autodl-fs/data/models /root/autodl-tmp/models /root/autodl-tmp "
    "/mnt/zone-shared/models /mnt/zone-shared; do "
    'if [ -d "$d" ]; then '
    'printf "DIR:%s\\n" "$d"; '
    'case "$d" in */models) '
    'ls -1 "$d" 2>/dev/null | head -n 50 | while IFS= read -r m; do '
    '[ -n "$m" ] && printf "MODEL:%s\\n" "$m"; '
    "done ;; esac; "
    "fi; done"
)


def _dedup_str_list(items: Sequence[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _is_cloud_env_node(node_name: str, store_node: Mapping[str, Any] | None) -> bool:
    low_name = str(node_name or "").strip().lower()
    if low_name.startswith("cloud-"):
        return True
    if not isinstance(store_node, Mapping):
        return False
    prov = str(store_node.get("provider") or "").strip().lower()
    if prov in _CLOUD_PROVIDER_NAMES:
        return True
    zone = str(store_node.get("zone") or "").strip().rstrip("*").lower()
    if zone in ("cloud", "zone-cloud") or zone.startswith("cloud-") or zone.startswith("zone-cloud-"):
        return True
    for raw in (
        *(store_node.get("features") or ()),
        *(store_node.get("tags") or ()),
        *(store_node.get("partitions") or ()),
    ):
        tok = str(raw or "").strip().rstrip("*").lower()
        if tok in ("cloud", "zone-cloud", "slurm-attached") or tok.startswith("zone-cloud-"):
            return True
    return False


def _extract_node_zone(store_node: Mapping[str, Any] | None) -> str:
    if not isinstance(store_node, Mapping):
        return ""
    z = str(store_node.get("zone") or "").strip().rstrip("*")
    if z:
        return z
    for p in store_node.get("partitions") or ():
        clean = str(p or "").strip().rstrip("*")
        if clean.lower().startswith("zone-"):
            return clean
    for f in store_node.get("features") or ():
        clean = str(f or "").strip()
        if clean.lower().startswith("zone-"):
            return clean
    for p in store_node.get("partitions") or ():
        clean = str(p or "").strip().rstrip("*")
        if clean:
            return clean
    return ""


def _parse_env_config_entry(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        return {}
    rec_py = str(entry.get("recommendedPython") or entry.get("recommended_python") or "").strip() or None
    py_cands = _dedup_str_list(entry.get("pythonCandidates") or entry.get("python_candidates") or ())
    venvs = _dedup_str_list(entry.get("venvs") or ())
    model_dirs = _dedup_str_list(entry.get("modelDirs") or entry.get("model_dirs") or ())
    models = _dedup_str_list(entry.get("models") or ())
    notes = str(entry.get("notes") or entry.get("note") or "").strip()
    container_rt = _normalize_container_runtime(
        entry.get("containerRuntime") or entry.get("container_runtime")
    )
    out = {
        "recommendedPython": rec_py,
        "pythonCandidates": py_cands,
        "venvs": venvs,
        "modelDirs": model_dirs,
        "models": models,
        "notes": notes,
    }
    if container_rt is not None:
        out["containerRuntime"] = container_rt
    return out


def _env_entry_has_data(entry: Mapping[str, Any]) -> bool:
    return bool(
        entry.get("recommendedPython")
        or entry.get("pythonCandidates")
        or entry.get("venvs")
        or entry.get("modelDirs")
        or entry.get("models")
        or entry.get("notes")
        or entry.get("containerRuntime")
    )


def is_env_profile_non_empty(profile: Mapping[str, Any] | None) -> bool:
    """Return True if an envProfile contains at least one non-empty inventory field."""
    if not isinstance(profile, Mapping):
        return False
    return _env_entry_has_data(profile)


def _parse_env_probe_output(stdout: str) -> dict[str, Any]:
    py_cands: list[str] = []
    venvs: list[str] = []
    model_dirs: list[str] = []
    models: list[str] = []
    enroot_ver: str | None = None
    saw_enroot = False
    pyxis_flag: bool | None = None
    img_dirs: list[str] = []
    local_images: list[dict[str, Any]] = []
    seen_sqsh: set[str] = set()
    for raw_line in str(stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("PY:"):
            p = line[3:].strip()
            if p.startswith("/") and "*" not in p and p not in py_cands:
                py_cands.append(p)
                if "venv" in p or "/envs/" in p:
                    # Extract venv root dir from `.../bin/python*`
                    venv_root = posixpath.dirname(posixpath.dirname(p))
                    if venv_root and venv_root != "/" and venv_root not in venvs:
                        venvs.append(venv_root)
        elif line.startswith("DIR:"):
            d = line[4:].strip()
            if d.startswith("/") and d not in model_dirs:
                model_dirs.append(d)
        elif line.startswith("MODEL:"):
            m = line[6:].strip()
            if m and not m.startswith(".") and "/" not in m and m not in models and len(models) < 50:
                models.append(m)
        elif line.startswith("ENROOT_VER:"):
            ver = line[len("ENROOT_VER:"):].strip()
            if ver:
                saw_enroot = True
                enroot_ver = ver
        elif line.startswith("PYXIS:"):
            flag = line[len("PYXIS:"):].strip()
            pyxis_flag = flag == "1"
        elif line.startswith("IMGDIR:"):
            d = line[len("IMGDIR:"):].strip()
            if d.startswith("/") and d not in img_dirs:
                img_dirs.append(d)
        elif line.startswith("SQSH:"):
            payload = line[len("SQSH:"):]
            cols = payload.split("\t")
            sq_path = cols[0].strip() if cols else ""
            if sq_path.startswith("/") and sq_path.endswith(".sqsh") and sq_path not in seen_sqsh:
                seen_sqsh.add(sq_path)
                try:
                    size_b = max(0, int(cols[1].strip())) if len(cols) > 1 and cols[1].strip() else 0
                except ValueError:
                    size_b = 0
                try:
                    mtime_i = int(float(cols[2].strip())) if len(cols) > 2 and cols[2].strip() else 0
                except ValueError:
                    mtime_i = 0
                local_images.append({
                    "name": posixpath.basename(sq_path),
                    "path": sq_path,
                    "sizeBytes": size_b,
                    "mtime": mtime_i,
                })
    rec_py = py_cands[0] if py_cands else None
    out: dict[str, Any] = {
        "recommendedPython": rec_py,
        "pythonCandidates": py_cands,
        "venvs": venvs,
        "modelDirs": model_dirs,
        "models": models,
        "notes": "",
    }
    if saw_enroot or pyxis_flag is not None or img_dirs or local_images:
        supported = bool(saw_enroot and (pyxis_flag is True))
        out["containerRuntime"] = {
            "supported": supported,
            "engine": "enroot+pyxis" if supported else None,
            "pyxis": bool(pyxis_flag),
            "enroot": bool(saw_enroot),
            "enrootVersion": enroot_ver,
            "imageDirs": img_dirs,
            "localImages": local_images,
        }
    return out


def _collect_zone_env_contribution(
    ctx: Any,
    node_zone: str,
    store_node: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Read non-cloud zone shared storage mountPath & cached model entries with ZERO SSH latency."""
    if not node_zone:
        return {}
    host, registry = _extract_host_and_registry(ctx)
    zones_cfg: Mapping[str, Any] = {}
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            raw_zc = registry.get_plugin_config("modules", "zones") or {}
            if isinstance(raw_zc, Mapping):
                zones_cfg = raw_zc
        except Exception:
            zones_cfg = {}

    default_mount = str(zones_cfg.get("defaultMountPath") or "/mnt/zone-shared").strip()
    zones_map = zones_cfg.get("zones") if isinstance(zones_cfg.get("zones"), Mapping) else {}
    alt_zone = node_zone[5:] if node_zone.lower().startswith("zone-") else f"zone-{node_zone}"
    z_entry = zones_map.get(node_zone) or zones_map.get(alt_zone)
    z_cfg = z_entry if isinstance(z_entry, Mapping) else {}

    mount_path = str(z_cfg.get("mountPath") or default_mount or "").strip()
    model_dirs: list[str] = []
    models: list[str] = []
    notes = str(z_cfg.get("note") or "").strip()

    if mount_path:
        model_dirs.append(mount_path)

    # Read cached entries from ZonesModulePlugin if already probed (zero SSH latency!)
    zones_plugin = None
    if host is not None and isinstance(getattr(host, "modules", None), Mapping):
        z_mod = host.modules.get("zones")
        zones_plugin = z_mod.get("plugin") if isinstance(z_mod, Mapping) else None
    if zones_plugin is not None and hasattr(zones_plugin, "_cache"):
        cache_lock = getattr(zones_plugin, "_cache_lock", None)
        try:
            if cache_lock is not None:
                with cache_lock:
                    cache_items = list(zones_plugin._cache.items())
            else:
                cache_items = list(zones_plugin._cache.items())
        except Exception:
            cache_items = []
        match_zids = {node_zone.lower(), alt_zone.lower()}
        models_sub_entries: list[str] = []
        has_models_subdir = False
        for ckey, cval in cache_items:
            if not isinstance(ckey, tuple) or len(ckey) < 3 or not isinstance(cval, tuple) or len(cval) < 2:
                continue
            czid = str(ckey[0] or "").strip().lower()
            if czid not in match_zids:
                continue
            cmount = str(ckey[1] or "").strip()
            probe = cval[1]
            if not isinstance(probe, Mapping):
                continue
            sub = str(probe.get("subpath") or "").strip().strip("/")
            entries = probe.get("entries") or []
            if cmount and cmount not in model_dirs:
                model_dirs.insert(0, cmount)
            if sub == "models":
                has_models_subdir = True
                for ent in entries:
                    if isinstance(ent, Mapping):
                        ename = str(ent.get("name") or "").strip()
                        if ename and not ename.startswith(".") and ename not in models_sub_entries:
                            models_sub_entries.append(ename)
            elif sub == "":
                for ent in entries:
                    if isinstance(ent, Mapping):
                        ename = str(ent.get("name") or "").strip()
                        ekind = str(ent.get("kind") or "").strip().lower()
                        if ename == "models" and ekind == "dir":
                            has_models_subdir = True
        if has_models_subdir and mount_path:
            models_dir = f"{mount_path.rstrip('/')}/models"
            if models_dir not in model_dirs:
                model_dirs.insert(0, models_dir)
        models.extend(models_sub_entries[:50])

    # Local filesystem fast-check for local mountPath/models when configured local
    if mount_path and not models and (
        bool(z_cfg.get("local"))
        or (isinstance(store_node, Mapping) and isinstance(store_node.get("ssh"), Mapping) and bool(store_node["ssh"].get("local")))
    ):
        models_p = Path(mount_path) / "models"
        try:
            if models_p.is_dir():
                models_dir_str = f"{mount_path.rstrip('/')}/models"
                if models_dir_str not in model_dirs:
                    model_dirs.insert(0, models_dir_str)
                with os.scandir(models_p) as it:
                    local_names = sorted(
                        e.name for e in it if e.name and not e.name.startswith(".")
                    )[:50]
                models.extend(local_names)
        except OSError:
            pass

    if not model_dirs and not models and not notes:
        return {}
    return {
        "recommendedPython": None,
        "pythonCandidates": [],
        "venvs": [],
        "modelDirs": _dedup_str_list(model_dirs),
        "models": _dedup_str_list(models),
        "notes": notes,
    }


def _is_windows_env_node(store_node: Mapping[str, Any] | None) -> bool:
    if not isinstance(store_node, Mapping):
        return False
    raw_os = str(store_node.get("os") or "").strip().lower()
    if raw_os in ("windows", "win32", "nt"):
        return True
    meta = store_node.get("meta")
    if isinstance(meta, Mapping):
        meta_os = str(meta.get("os") or "").strip().lower()
        if meta_os in ("windows", "win32", "nt"):
            return True
    return False


def _env_probe_scope_owner(ctx: Any) -> Any:
    host_obj, _ = _extract_host_and_registry(ctx)
    return getattr(ctx, "store", None) or host_obj or ctx


def _resolve_env_probe_ssh_target(
    ctx: Any,
    clean_name: str,
    store_node: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if isinstance(store_node, Mapping) and isinstance(store_node.get("ssh"), Mapping) and store_node["ssh"]:
        return store_node["ssh"]
    fallback_ssh = _resolve_cloud_slurm_ssh_fallback(ctx, clean_name)
    if fallback_ssh:
        return fallback_ssh
    if _is_local_node_name(clean_name, store_node):
        return {"local": True}
    return None


def _lookup_env_probe_cache_entry(
    ctx: Any,
    clean_name: str,
    now_mono: float,
) -> tuple[str, dict[str, Any] | None]:
    """Return `(state, payload_or_none)` where state is `'fresh'`, `'stale'`, or `'miss'`."""
    if not clean_name:
        return "miss", None
    scope_owner = _env_probe_scope_owner(ctx)
    with _ENV_PROBE_CACHE_LOCK:
        try:
            bucket = _ENV_PROBE_CACHE.get(scope_owner)
        except TypeError:
            bucket = None
        if not bucket:
            return "miss", None
        entry = bucket.get(clean_name)
        if entry is None:
            return "miss", None
        ts_mono, ttl_s, payload, stale_until_mono = entry
        if (now_mono - ts_mono) < ttl_s:
            return "fresh", (dict(payload) if payload is not None else None)
        if payload is not None and now_mono < stale_until_mono:
            return "stale", dict(payload)
    return "miss", None


def _get_env_probe_cache_entry(
    ctx: Any,
    clean_name: str,
    now_mono: float,
) -> tuple[bool, dict[str, Any] | None]:
    """Return `(fresh_hit, probed_layer_or_none)` for `clean_name` in `ctx`'s WeakKeyDictionary bucket."""
    state, payload = _lookup_env_probe_cache_entry(ctx, clean_name, now_mono)
    if state == "fresh":
        return True, payload
    return False, None


def _set_env_probe_cache_entry(
    ctx: Any,
    clean_name: str,
    *,
    ttl_s: float,
    payload: dict[str, Any] | None,
    stale_max_s: float = _DEFAULT_ENV_PROBE_STALE_MAX_S,
) -> None:
    if not clean_name:
        return
    scope_owner = _env_probe_scope_owner(ctx)
    now_mono = time.monotonic()
    with _ENV_PROBE_CACHE_LOCK:
        try:
            bucket = _ENV_PROBE_CACHE.get(scope_owner)
            if bucket is None:
                bucket = {}
                _ENV_PROBE_CACHE[scope_owner] = bucket
        except TypeError:
            return
        if payload is None:
            prev = bucket.get(clean_name)
            if prev is not None and prev[2] is not None and now_mono < prev[3]:
                # Preserve last-known-good positive probe during transient SSH errors while backing off retries.
                bucket[clean_name] = (now_mono, float(ttl_s), dict(prev[2]), prev[3])
                return
            stale_until = 0.0
            stored_payload: dict[str, Any] | None = None
        else:
            stale_until = now_mono + max(float(ttl_s), float(stale_max_s))
            stored_payload = dict(payload)
        if clean_name not in bucket and len(bucket) >= _MAX_ENV_PROBE_CACHE:
            bucket.pop(next(iter(bucket)), None)
        bucket[clean_name] = (now_mono, float(ttl_s), stored_payload, stale_until)


def _schedule_env_probe_background_refresh(
    ctx: Any,
    clean_name: str,
    store_node: Mapping[str, Any] | None,
) -> bool:
    """Trigger a deduplicated single-flight background refresh for a stale env-probe entry."""
    if not clean_name or getattr(ctx, "ssh_runner", None) is None:
        return False
    if _resolve_env_probe_ssh_target(ctx, clean_name, store_node) is None:
        return False
    scope_owner = _env_probe_scope_owner(ctx)
    with _ENV_PROBE_CACHE_LOCK:
        try:
            if scope_owner in _ENV_PROBE_STOPPED:
                return False
            inflight = _ENV_PROBE_INFLIGHT.get(scope_owner)
            if inflight is None:
                inflight = set()
                _ENV_PROBE_INFLIGHT[scope_owner] = inflight
        except TypeError:
            return False
        if clean_name in inflight:
            return False
        inflight.add(clean_name)

    node_copy = dict(store_node) if isinstance(store_node, Mapping) else None

    def _bg_worker() -> None:
        try:
            with _ENV_PROBE_CACHE_LOCK:
                try:
                    if scope_owner in _ENV_PROBE_STOPPED:
                        return
                except TypeError:
                    pass
            resolve_node_env_profile(
                ctx,
                clean_name,
                node_copy,
                probe_live=True,
                node_unavailable=False,
                force_refresh=True,
            )
        except Exception:
            pass
        finally:
            with _ENV_PROBE_CACHE_LOCK:
                try:
                    cur = _ENV_PROBE_INFLIGHT.get(scope_owner)
                    if cur is not None:
                        cur.discard(clean_name)
                except TypeError:
                    pass

    t = threading.Thread(
        target=_bg_worker,
        name=f"rexp-env-swr-{clean_name[:24]}",
        daemon=True,
    )
    t.start()
    return True


def invalidate_env_probe_cache(ctx: Any, node_name: str | None = None) -> None:
    """Evict one node or all nodes from the per-host `_ENV_PROBE_CACHE`."""
    scope_owner = _env_probe_scope_owner(ctx)
    clean_name = str(node_name or "").strip() if node_name is not None else ""
    with _ENV_PROBE_CACHE_LOCK:
        try:
            bucket = _ENV_PROBE_CACHE.get(scope_owner)
        except TypeError:
            bucket = None
        if not bucket:
            return
        if clean_name:
            bucket.pop(clean_name, None)
        else:
            bucket.clear()


def resolve_node_env_profile(
    ctx: Any,
    node_name: str,
    store_node: Mapping[str, Any] | None,
    *,
    probe_live: bool = False,
    node_unavailable: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Resolve merged environment / model dir / recommended Python inventory for a node.

    Precedence:
    (a) static `plugins.modules.jobs.nodeEnvironments` (`node_name` -> `zone` -> `*`),
    (b) `store_node["meta"]["envProfile"]`,
    (c) matching Zone's `zones/storage` mountPath & discovered models (non-cloud nodes),
    (d) cached read-only live probe via `SshRunner` (TTL `envProbeTtlSeconds`, negative TTL
        `min(30s, envProbeTtlSeconds)`) when `probe_live=True` or already warm in cache.
    """
    clean_name = str(node_name or "").strip()
    jobs_cfg = _jobs_module_config(ctx)
    node_zone = _extract_node_zone(store_node)
    is_cloud = _is_cloud_env_node(clean_name, store_node)

    # Determine probe TTL
    raw_ttl = jobs_cfg.get("envProbeTtlSeconds", jobs_cfg.get("env_probe_ttl_seconds"))
    ttl_f = parse_finite_float(raw_ttl)
    probe_ttl_s = max(5.0, min(86400.0, ttl_f)) if ttl_f is not None else _DEFAULT_ENV_PROBE_TTL_S
    neg_ttl_s = min(_MAX_ENV_PROBE_NEG_TTL_S, probe_ttl_s)

    rec_py: str | None = None
    py_cands: list[str] = []
    venvs: list[str] = []
    model_dirs: list[str] = []
    models: list[str] = []
    notes = ""
    container_rt: dict[str, Any] | None = None
    used_sources: set[str] = set()

    def _merge_layer(layer: Mapping[str, Any], source_tag: str) -> None:
        nonlocal rec_py, notes, container_rt
        if not layer or not _env_entry_has_data(layer):
            return
        used_sources.add(source_tag)
        if not rec_py and layer.get("recommendedPython"):
            rec_py = str(layer["recommendedPython"]).strip() or None
        for p in layer.get("pythonCandidates") or ():
            if p not in py_cands:
                py_cands.append(p)
        for v in layer.get("venvs") or ():
            if v not in venvs:
                venvs.append(v)
        for d in layer.get("modelDirs") or ():
            if d not in model_dirs:
                model_dirs.append(d)
        for m in layer.get("models") or ():
            if m not in models:
                models.append(m)
        if not notes and layer.get("notes"):
            notes = str(layer["notes"]).strip()
        layer_ct = _normalize_container_runtime(layer.get("containerRuntime"))
        if layer_ct is not None:
            if container_rt is None:
                container_rt = dict(layer_ct)
            else:
                # Merge discovered imageDirs & localImages without overriding higher-precedence support flag
                merged_dirs = _dedup_str_list([*(container_rt.get("imageDirs") or ()), *(layer_ct.get("imageDirs") or ())])
                seen_imgs = {str(img.get("path") or "") for img in (container_rt.get("localImages") or ())}
                merged_imgs = list(container_rt.get("localImages") or ())
                for img in layer_ct.get("localImages") or ():
                    p = str(img.get("path") or "")
                    if p and p not in seen_imgs:
                        seen_imgs.add(p)
                        merged_imgs.append(dict(img))
                container_rt["imageDirs"] = merged_dirs
                container_rt["localImages"] = merged_imgs
                if not container_rt.get("enrootVersion") and layer_ct.get("enrootVersion"):
                    container_rt["enrootVersion"] = layer_ct["enrootVersion"]

    # (a) Static config: plugins.modules.jobs.nodeEnvironments
    raw_node_envs = jobs_cfg.get("nodeEnvironments") or jobs_cfg.get("node_environments")
    if isinstance(raw_node_envs, Mapping):
        lookup_keys: list[str] = []
        if clean_name:
            lookup_keys.append(clean_name)
        if isinstance(store_node, Mapping):
            sid = str(store_node.get("id") or "").strip()
            if sid and sid not in lookup_keys:
                lookup_keys.append(sid)
        if node_zone and node_zone not in lookup_keys:
            lookup_keys.append(node_zone)
        if is_cloud and "zone-cloud" not in lookup_keys:
            lookup_keys.append("zone-cloud")
        if "*" not in lookup_keys:
            lookup_keys.append("*")
        for lk in lookup_keys:
            if lk in raw_node_envs:
                _merge_layer(_parse_env_config_entry(raw_node_envs.get(lk)), "config")

    # (b) store_node["meta"]["envProfile"] & store_node["meta"]["containerRuntime"]
    if isinstance(store_node, Mapping):
        meta = store_node.get("meta")
        if isinstance(meta, Mapping):
            meta_env = meta.get("envProfile") or meta.get("env_profile")
            if isinstance(meta_env, Mapping):
                _merge_layer(_parse_env_config_entry(meta_env), "config")
            meta_ct = meta.get("containerRuntime") or meta.get("container_runtime")
            if isinstance(meta_ct, Mapping):
                _merge_layer({"containerRuntime": _normalize_container_runtime(meta_ct)}, "config")

    # (c) Matching Zone's zones/storage mountPath & discovered models (non-cloud nodes)
    if not is_cloud and node_zone:
        zone_layer = _collect_zone_env_contribution(ctx, node_zone, store_node)
        if zone_layer:
            _merge_layer(zone_layer, "zone")

    # (d) Cached live probe via SshRunner (or local) with SWR retention, skipping unavailable & Windows nodes
    now_mono = time.monotonic()
    stale_fallback_layer: dict[str, Any] | None = None
    if force_refresh and probe_live:
        _, stale_fallback_layer = _lookup_env_probe_cache_entry(ctx, clean_name, now_mono)
        cache_state, probed_layer = "miss", None
    else:
        cache_state, probed_layer = _lookup_env_probe_cache_entry(ctx, clean_name, now_mono)
        if cache_state == "stale":
            stale_fallback_layer = probed_layer

    if (
        cache_state != "fresh"
        and probe_live
        and clean_name
        and not node_unavailable
        and not _is_windows_env_node(store_node)
    ):
        ssh_runner = getattr(ctx, "ssh_runner", None)
        ssh_target = _resolve_env_probe_ssh_target(ctx, clean_name, store_node)
        if ssh_runner is not None and ssh_target is not None:
            try:
                probe_cmd = _build_env_probe_shell_cmd(_configured_container_image_dirs(ctx))
                res = ssh_runner.exec(ssh_target, probe_cmd, timeout_s=6.0)
                if isinstance(res, Mapping) and res.get("ok"):
                    parsed = _parse_env_probe_output(str(res.get("stdout") or ""))
                    probed_layer = parsed
                    _set_env_probe_cache_entry(ctx, clean_name, ttl_s=probe_ttl_s, payload=parsed)
                else:
                    probed_layer = stale_fallback_layer
                    _set_env_probe_cache_entry(ctx, clean_name, ttl_s=neg_ttl_s, payload=None)
            except Exception:
                probed_layer = stale_fallback_layer
                _set_env_probe_cache_entry(ctx, clean_name, ttl_s=neg_ttl_s, payload=None)
    elif (
        cache_state == "stale"
        and not probe_live
        and clean_name
        and not node_unavailable
        and not _is_windows_env_node(store_node)
    ):
        # Serve last-known-good SWR payload immediately and refresh asynchronously in the background.
        _schedule_env_probe_background_refresh(ctx, clean_name, store_node)

    if probed_layer:
        _merge_layer(probed_layer, "probed")

    if container_rt is None and (is_cloud or _is_windows_env_node(store_node)):
        container_rt = {
            "supported": False,
            "engine": None,
            "pyxis": False,
            "enroot": False,
            "enrootVersion": None,
            "imageDirs": [],
            "localImages": [],
        }

    if rec_py and rec_py not in py_cands:
        py_cands.insert(0, rec_py)
    elif not rec_py and py_cands:
        rec_py = py_cands[0]

    if len(used_sources) > 1:
        source = "mixed"
    elif len(used_sources) == 1:
        source = next(iter(used_sources))
    else:
        source = "config"

    return {
        "recommendedPython": rec_py,
        "pythonCandidates": py_cands,
        "venvs": venvs,
        "modelDirs": model_dirs,
        "models": models,
        "notes": notes,
        "source": source,
        "containerRuntime": container_rt,
    }


def _is_under_tmp(path_str: str) -> bool:
    norm = posixpath.normpath(re.sub(r"/+", "/", str(path_str or "").strip().replace("\\", "/")))
    if norm == "/tmp" or norm.startswith("/tmp/"):
        return True
    try:
        resolved = Path(path_str).resolve()
        tmp_resolved = Path("/tmp").resolve()
        if resolved == tmp_resolved or resolved.is_relative_to(tmp_resolved):
            return True
    except OSError:
        pass
    return False


_DRAIN_GUARD_CACHE_LOCK = threading.Lock()
_DRAIN_GUARD_CACHE: "weakref.WeakKeyDictionary[Any, tuple[Any, SingleGpuDrainGuard]]" = weakref.WeakKeyDictionary()


def get_or_create_drain_guard(
    store: Any,
    sched: Any,
    *,
    ssh_runner: Any = None,
    external_threshold: ExternalThresholdPolicy | None = None,
    external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    busy_mem_mib: float | None = None,
    busy_sm_pct: float | None = None,
    busy_mem_pct: float | None = None,
    external_confirm_ticks: int | None = None,
) -> SingleGpuDrainGuard:
    """Return a persistent SingleGpuDrainGuard per `(store, sched)` so debounce state survives across sweeps."""
    eff_policy = external_threshold
    eff_overrides = external_threshold_overrides
    if (eff_policy is None or eff_overrides is None) and hasattr(store, "get_external_threshold"):
        store_policy, store_overrides = store.get_external_threshold()
        if eff_policy is None and isinstance(store_policy, ExternalThresholdPolicy):
            eff_policy = store_policy
        if eff_overrides is None and isinstance(store_overrides, Mapping):
            eff_overrides = store_overrides
    else:
        if eff_policy is None and hasattr(store, "external_threshold"):
            cand = getattr(store, "external_threshold", None)
            if isinstance(cand, ExternalThresholdPolicy):
                eff_policy = cand
        if eff_overrides is None and hasattr(store, "external_threshold_overrides"):
            cand_ov = getattr(store, "external_threshold_overrides", None)
            if isinstance(cand_ov, Mapping):
                eff_overrides = cand_ov

    eff_busy_mem = parse_finite_float(busy_mem_mib)
    if eff_busy_mem is None and hasattr(store, "get_idle_thresholds"):
        try:
            _, store_idle_mem = store.get_idle_thresholds()
            eff_busy_mem = parse_finite_float(store_idle_mem)
        except Exception:
            eff_busy_mem = None
    if eff_busy_mem is None:
        eff_busy_mem = 500.0

    eff_busy_sm = parse_finite_float(busy_sm_pct)
    if eff_busy_sm is None and isinstance(eff_policy, ExternalThresholdPolicy):
        eff_busy_sm = parse_finite_float(eff_policy.max_sm_pct)
    if eff_busy_sm is None:
        eff_busy_sm = 5.0

    eff_busy_mem_pct = parse_finite_float(busy_mem_pct)
    if eff_busy_mem_pct is None and isinstance(eff_policy, ExternalThresholdPolicy):
        eff_busy_mem_pct = parse_finite_float(eff_policy.max_mem_pct)
    if eff_busy_mem_pct is None:
        eff_busy_mem_pct = 5.0

    eff_confirm_ticks = max(1, int(external_confirm_ticks)) if external_confirm_ticks is not None else None

    with _DRAIN_GUARD_CACHE_LOCK:
        cached = _DRAIN_GUARD_CACHE.get(store)
        if cached is not None and cached[0] is sched:
            guard = cached[1]
            if ssh_runner is not None:
                guard.ssh_runner = ssh_runner
            if eff_policy is not None or eff_overrides is not None:
                guard.set_external_threshold(eff_policy, eff_overrides)
            guard.set_busy_thresholds(
                busy_mem_mib=eff_busy_mem,
                busy_sm_pct=eff_busy_sm,
                busy_mem_pct=eff_busy_mem_pct,
            )
            if eff_confirm_ticks is not None:
                state_lock = getattr(guard, "_state_lock", None)
                if state_lock is not None:
                    with state_lock:
                        guard.external_confirm_ticks = eff_confirm_ticks
                else:
                    guard.external_confirm_ticks = eff_confirm_ticks
            return guard
        guard = SingleGpuDrainGuard(
            sched,
            ssh_runner=ssh_runner,
            busy_mem_mib=eff_busy_mem,
            busy_sm_pct=eff_busy_sm,
            busy_mem_pct=eff_busy_mem_pct,
            external_threshold=eff_policy,
            external_threshold_overrides=eff_overrides,
            external_confirm_ticks=eff_confirm_ticks if eff_confirm_ticks is not None else 1,
        )
        try:
            _DRAIN_GUARD_CACHE[store] = (sched, guard)
        except TypeError:
            pass
        return guard


def run_drain_guard_reconcile(
    store: Any,
    sched: Any,
    *,
    ssh_runner: Any = None,
    require_fresh: bool = True,
    max_stale_ms: int = 30_000,
    now_ms: int | None = None,
    exempt_pids_by_node: Mapping[str, set[int]] | None = None,
    external_threshold: ExternalThresholdPolicy | None = None,
    external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    busy_mem_mib: float | None = None,
    busy_sm_pct: float | None = None,
    busy_mem_pct: float | None = None,
    external_confirm_ticks: int | None = None,
) -> dict[str, Any]:
    """Run one SingleGpuDrainGuard sweep with persistent per-store debounce state."""
    guard = get_or_create_drain_guard(
        store,
        sched,
        ssh_runner=ssh_runner,
        external_threshold=external_threshold,
        external_threshold_overrides=external_threshold_overrides,
        busy_mem_mib=busy_mem_mib,
        busy_sm_pct=busy_sm_pct,
        busy_mem_pct=busy_mem_pct,
        external_confirm_ticks=external_confirm_ticks,
    )
    return guard.reconcile_all(
        store,
        require_fresh=require_fresh,
        max_stale_ms=max_stale_ms,
        now_ms=now_ms,
        exempt_pids_by_node=exempt_pids_by_node,
    )


# ---------------------------------------------------------------------------
# P0-3 / P1-3: Shared JobWaitBroker + Composable Wait Helpers (Sync & ASGI Async)
# ---------------------------------------------------------------------------

_WAIT_BROKERS_LOCK = threading.RLock()
_WAIT_BROKERS_BY_HOST: weakref.WeakKeyDictionary[Any, "JobWaitBroker"] = weakref.WeakKeyDictionary()
_DEFAULT_WAIT_MAX_PER_USER = 8
_DEFAULT_WAIT_MAX_GLOBAL = 32
_DEFAULT_WAIT_CACHE_TTL_S = 0.5


class _SingleFlightRetry(Exception):
    """Internal signal telling single-flight followers to re-elect a leader when an async leader is cancelled."""


def _collect_container_node_support(
    _ctx: Any,
    *,
    slurm_nodes: Sequence[Mapping[str, Any]],
    probe_live: bool = False,
    force_refresh: bool = False,
    probe_cold_unknown: bool = False,
) -> tuple[list[str], list[str], list[str], dict[str, dict[str, Any] | None]]:
    """Collect Enroot+Pyxis container support status across Slurm nodes."""
    store_nodes_by_id: dict[str, Mapping[str, Any]] = {}
    store_nodes_by_slurm: dict[str, Mapping[str, Any]] = {}
    for sn in _ctx.store.list_nodes():
        if not isinstance(sn, Mapping):
            continue
        sid = str(sn.get("id") or "").strip()
        ss = str(sn.get("slurmNode") or sid).strip()
        if sid:
            store_nodes_by_id[sid] = sn
        if ss:
            store_nodes_by_slurm[ss] = sn

    prepared: list[tuple[str, dict[str, Any], bool]] = []
    for raw_n in slurm_nodes or ():
        if not isinstance(raw_n, Mapping):
            continue
        n_name = str(raw_n.get("name") or "").strip()
        if not n_name:
            continue
        st_node = store_nodes_by_slurm.get(n_name) or store_nodes_by_id.get(n_name)
        env_node_ctx: dict[str, Any] = dict(st_node) if isinstance(st_node, Mapping) else {}
        env_node_ctx.setdefault("id", n_name)
        if not env_node_ctx.get("partitions"):
            env_node_ctx["partitions"] = list(raw_n.get("partitions") or [])
        if not env_node_ctx.get("features"):
            env_node_ctx["features"] = list(raw_n.get("features") or [])
        raw_states = {str(s).upper() for s in (raw_n.get("state") or [])}
        node_unavail = bool(raw_states & _UNAVAILABLE_NODE_STATES)
        prepared.append((n_name, env_node_ctx, node_unavail))

    profiles: dict[str, dict[str, Any]] = {}
    if probe_live and len(prepared) > 1:
        probe_targets = [p for p in prepared if not p[2] and not _is_windows_env_node(p[1])]
        if len(probe_targets) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(probe_targets))) as pool:
                futs = [
                    (
                        pname,
                        pool.submit(
                            resolve_node_env_profile,
                            _ctx,
                            pname,
                            pctx,
                            probe_live=True,
                            node_unavailable=False,
                            force_refresh=force_refresh,
                        ),
                    )
                    for pname, pctx, _ in probe_targets
                ]
                for pname, fut in futs:
                    profiles[pname] = fut.result()

    def _classify() -> tuple[list[str], list[str], list[str], dict[str, dict[str, Any] | None]]:
        sup: list[str] = []
        unsup: list[str] = []
        unk: list[str] = []
        rt_map: dict[str, dict[str, Any] | None] = {}
        for n_name, env_node_ctx, node_unavail in prepared:
            prof = profiles.get(n_name)
            if prof is None:
                prof = resolve_node_env_profile(
                    _ctx,
                    n_name,
                    env_node_ctx,
                    probe_live=probe_live and not node_unavail,
                    node_unavailable=node_unavail,
                    force_refresh=force_refresh,
                )
                profiles[n_name] = prof
            ct_rt = prof.get("containerRuntime") if isinstance(prof, Mapping) else None
            rt_map[n_name] = dict(ct_rt) if isinstance(ct_rt, Mapping) else None
            if isinstance(ct_rt, Mapping) and ct_rt.get("supported") is True:
                sup.append(n_name)
            elif isinstance(ct_rt, Mapping) and ct_rt.get("supported") is False:
                unsup.append(n_name)
            else:
                unk.append(n_name)
        return sorted(sup), sorted(unsup), sorted(unk), rt_map

    supported, unsupported, unknown, rt_by_node = _classify()

    # Cold-cache auto-fill: when non-refresh container discovery encounters unprobed online bare-metal
    # Linux nodes (e.g. right after Hub startup or cache invalidation), probe only those cold misses once
    # so default GET /api/plugins/jobs/containers never degrades to available=False / supportedNodes=[].
    if probe_cold_unknown and not probe_live and unknown and getattr(_ctx, "ssh_runner", None) is not None:
        now_mono = time.monotonic()
        unknown_set = set(unknown)
        cold_targets: list[tuple[str, dict[str, Any]]] = []
        for n_name, env_node_ctx, node_unavail in prepared:
            if n_name not in unknown_set or node_unavail:
                continue
            if _is_windows_env_node(env_node_ctx) or _is_cloud_env_node(n_name, env_node_ctx):
                continue
            c_state, _ = _lookup_env_probe_cache_entry(_ctx, n_name, now_mono)
            if c_state != "miss":
                continue
            if _resolve_env_probe_ssh_target(_ctx, n_name, env_node_ctx) is None:
                continue
            cold_targets.append((n_name, env_node_ctx))

        if cold_targets:
            if len(cold_targets) > 1:
                with ThreadPoolExecutor(max_workers=min(6, len(cold_targets))) as pool:
                    futs = [
                        (
                            pname,
                            pool.submit(
                                resolve_node_env_profile,
                                _ctx,
                                pname,
                                pctx,
                                probe_live=True,
                                node_unavailable=False,
                                force_refresh=False,
                            ),
                        )
                        for pname, pctx in cold_targets
                    ]
                    for pname, fut in futs:
                        profiles[pname] = fut.result()
            else:
                pname, pctx = cold_targets[0]
                profiles[pname] = resolve_node_env_profile(
                    _ctx,
                    pname,
                    pctx,
                    probe_live=True,
                    node_unavailable=False,
                    force_refresh=False,
                )
            supported, unsupported, unknown, rt_by_node = _classify()

    return supported, unsupported, unknown, rt_by_node


def _validate_job_placement(
    ctx: Any,
    sched: Any,
    *,
    partition: str | None = None,
    nodelist: Sequence[str] = (),
    candidate_nodes: Sequence[str] = (),
    exclude_nodes: Sequence[str] = (),
    project: str | None = None,
    requires_container: bool = False,
    ignore_reservation: bool = False,
    is_admin: bool = False,
    slurm_nodes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unified placement validator shared by `submit_job`, `update_job`, and `import_container_image`.

    Enforces Enroot+Pyxis container support on target nodes/candidates/partitions,
    expands `candidate_nodes` into `(partition, exclude_nodes)`, and enforces project node reservations.
    """
    eff_part = partition
    eff_nl = list(nodelist)
    eff_cands = list(candidate_nodes)
    eff_ex = list(exclude_nodes)

    reservations = _load_node_reservations(ctx.store)
    nodes_list: list[Mapping[str, Any]] | None = list(slurm_nodes) if slurm_nodes is not None else None
    if nodes_list is None and (eff_cands or (reservations and not ignore_reservation) or requires_container):
        try:
            nodes_list = list(sched.list_nodes() or [])
        except Exception:
            nodes_list = None

    if requires_container:
        ct_supported, ct_unsupported, _ct_unknown, _ct_rt_map = _collect_container_node_support(
            ctx,
            slurm_nodes=nodes_list or [],
            probe_live=False,
        )
        unsupported_set = set(ct_unsupported)
        if eff_nl:
            bad_nodes = [n for n in eff_nl if n in unsupported_set]
            if bad_nodes:
                raise RouteError(
                    400,
                    f"Enroot+Pyxis container execution is not supported on node(s): {', '.join(bad_nodes)}. "
                    f"Supported nodes: {', '.join(ct_supported) or 'none'}",
                    code="CONTAINER_UNSUPPORTED_ON_NODE",
                    details={
                        "unsupportedNodes": bad_nodes,
                        "supportedNodes": ct_supported,
                    },
                )
        elif eff_cands:
            bad_cands = [n for n in eff_cands if n in unsupported_set]
            good_cands = [n for n in eff_cands if n not in unsupported_set]
            if not good_cands:
                raise RouteError(
                    400,
                    f"Enroot+Pyxis container execution is not supported on any candidate node "
                    f"({', '.join(bad_cands)}). Supported nodes: {', '.join(ct_supported) or 'none'}",
                    code="CONTAINER_UNSUPPORTED_ON_NODE",
                    details={
                        "unsupportedNodes": bad_cands,
                        "supportedNodes": ct_supported,
                    },
                )
            if bad_cands:
                eff_cands = good_cands
                eff_ex = list(dict.fromkeys([*eff_ex, *bad_cands]))
        elif nodes_list and unsupported_set:
            clean_part = str(eff_part or "").strip().rstrip("*")
            pool_nodes: list[str] = []
            for sn in nodes_list:
                if not isinstance(sn, Mapping):
                    continue
                sn_name = str(sn.get("name") or "").strip()
                if not sn_name:
                    continue
                if clean_part:
                    p_list, _ = _node_partitions_normalized(sn)
                    if clean_part not in p_list:
                        continue
                pool_nodes.append(sn_name)
            if pool_nodes and all(n in unsupported_set for n in pool_nodes):
                raise RouteError(
                    400,
                    f"Enroot+Pyxis container execution is not supported on any node in target partition "
                    f"'{clean_part or 'default'}' ({', '.join(pool_nodes)}). "
                    f"Supported nodes: {', '.join(ct_supported) or 'none'}",
                    code="CONTAINER_UNSUPPORTED_ON_NODE",
                    details={
                        "unsupportedNodes": pool_nodes,
                        "supportedNodes": ct_supported,
                    },
                )
            auto_excl_ct = sorted(n for n in pool_nodes if n in unsupported_set)
            if auto_excl_ct:
                eff_ex = list(dict.fromkeys([*eff_ex, *auto_excl_ct]))

    if eff_cands:
        cand_part, _ = _expand_candidate_nodes(
            sched,
            eff_cands,
            partition=eff_part,
            exclude_nodes=eff_ex,
            slurm_nodes=nodes_list,
        )
        allowed_cands, res_excluded = _enforce_node_reservations(
            ctx,
            project=project,
            nodelist=[],
            candidate_nodes=eff_cands,
            exclude_nodes=eff_ex,
            ignore_reservation=ignore_reservation,
            is_admin=is_admin,
            slurm_nodes=nodes_list,
            partition=cand_part,
        )
        cand_part, merged_excl = _expand_candidate_nodes(
            sched,
            allowed_cands,
            partition=cand_part,
            exclude_nodes=res_excluded,
            slurm_nodes=nodes_list,
        )
        eff_part = cand_part
        eff_nl = []
        eff_cands = allowed_cands
        eff_ex = merged_excl
    else:
        _, merged_excl = _enforce_node_reservations(
            ctx,
            project=project,
            nodelist=eff_nl,
            candidate_nodes=[],
            exclude_nodes=eff_ex,
            ignore_reservation=ignore_reservation,
            is_admin=is_admin,
            slurm_nodes=nodes_list,
            partition=eff_part,
        )
        eff_ex = merged_excl

    return {
        "partition": eff_part,
        "nodelist": eff_nl,
        "candidate_nodes": eff_cands,
        "exclude_nodes": eff_ex,
        "slurm_nodes": nodes_list,
    }


class _InFlightWaitPoll:
    __slots__ = (
        "event",
        "sched_id",
        "sched_ref",
        "started_at",
        "cache_gen",
        "result",
        "error",
        "_waiter_lock",
        "_async_waiters",
        "_done",
    )

    def __init__(self, sched: Any, *, started_at: float, cache_gen: int) -> None:
        self.event = threading.Event()
        self.sched_id = id(sched)
        try:
            self.sched_ref: Any = weakref.ref(sched)
        except TypeError:
            self.sched_ref = None
        self.started_at = float(started_at)
        self.cache_gen = int(cache_gen)
        self.result: dict[str, dict[str, Any]] = {}
        self.error: Exception | None = None
        self._waiter_lock = threading.Lock()
        self._async_waiters: list[tuple[Any, Any]] = []
        self._done = False

    def matches_sched(self, sched: Any) -> bool:
        if self.sched_ref is not None:
            return self.sched_ref() is sched
        return self.sched_id == id(sched)

    def _resolve_future(self, loop: Any, fut: Any) -> None:
        def _set() -> None:
            if fut.done():
                return
            if self.error is not None:
                fut.set_exception(self.error)
            else:
                fut.set_result(dict(self.result))

        try:
            loop.call_soon_threadsafe(_set)
        except RuntimeError:
            pass

    def add_async_waiter(self, loop: Any, fut: Any) -> None:
        with self._waiter_lock:
            if self._done:
                self._resolve_future(loop, fut)
            else:
                self._async_waiters.append((loop, fut))

    def finish(
        self,
        *,
        result: dict[str, dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        with self._waiter_lock:
            if result is not None:
                self.result = result
            self.error = error
            self._done = True
            waiters = list(self._async_waiters)
            self._async_waiters.clear()
        self.event.set()
        for loop, fut in waiters:
            self._resolve_future(loop, fut)


class JobWaitBroker:
    """Per-host waiter concurrency budget, single-flight `list_jobs()` cache, and shutdown signal."""

    def __init__(
        self,
        *,
        max_per_user: int = _DEFAULT_WAIT_MAX_PER_USER,
        max_global: int = _DEFAULT_WAIT_MAX_GLOBAL,
        cache_ttl_s: float = _DEFAULT_WAIT_CACHE_TTL_S,
    ) -> None:
        self.max_per_user = max(1, int(max_per_user))
        self.max_global = max(1, int(max_global))
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self.stop_event = threading.Event()
        self._slot_lock = threading.Lock()
        self._active_total = 0
        self._active_by_user: dict[str, int] = {}
        self._poll_lock = threading.Lock()
        self._cached_at = 0.0
        self._cached_sched_id = 0
        self._cached_sched_ref: Any = None
        self._cached_map: dict[str, dict[str, Any]] = {}
        self._cache_gen = 0
        self._inflight: _InFlightWaitPoll | None = None

    def _cache_matches_sched(self, sched: Any) -> bool:
        if self._cached_sched_ref is not None:
            return self._cached_sched_ref() is sched
        return self._cached_sched_id == id(sched)

    def _remember_cached_sched(self, sched: Any) -> None:
        self._cached_sched_id = id(sched)
        try:
            self._cached_sched_ref = weakref.ref(sched)
        except TypeError:
            self._cached_sched_ref = None

    def signal_stop(self) -> None:
        self.stop_event.set()

    def reset_stop(self) -> None:
        self.stop_event.clear()

    def invalidate_cache(self) -> None:
        with self._poll_lock:
            self._cached_at = 0.0
            self._cached_sched_id = 0
            self._cached_sched_ref = None
            self._cached_map = {}
            self._cache_gen += 1
            self._inflight = None

    def acquire_slot(self, caller_id: str) -> None:
        user_key = str(caller_id or "").strip() or "local-admin"
        with self._slot_lock:
            if self._active_total >= self.max_global:
                raise RouteError(
                    429,
                    "Too many concurrent wait requests",
                    code="TOO_MANY_REQUESTS",
                )
            user_cur = self._active_by_user.get(user_key, 0)
            if user_cur >= self.max_per_user:
                raise RouteError(
                    429,
                    "Too many concurrent wait requests",
                    code="TOO_MANY_REQUESTS",
                )
            self._active_total += 1
            self._active_by_user[user_key] = user_cur + 1

    def release_slot(self, caller_id: str) -> None:
        user_key = str(caller_id or "").strip() or "local-admin"
        with self._slot_lock:
            if self._active_total > 0:
                self._active_total -= 1
            user_cur = self._active_by_user.get(user_key, 0)
            if user_cur <= 1:
                self._active_by_user.pop(user_key, None)
            else:
                self._active_by_user[user_key] = user_cur - 1

    def list_active_jobs(self, sched: Any, *, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        """Single-flight cached `sched.list_jobs()` returning `{jobId: job_dict}`.

        When `force_refresh=True`, bypasses any warm cache entry and ensures the returned
        snapshot comes from a poll that started at or after this call on the current cache generation
        (allowing concurrent `force_refresh` callers to coalesce onto a fresh in-flight poll).
        """
        need_fresh = bool(force_refresh)
        caller_started_at = time.monotonic()
        while True:
            now = time.monotonic()
            flight_to_wait: _InFlightWaitPoll | None = None
            can_use_flight = False
            own_flight: _InFlightWaitPoll | None = None
            start_gen = 0

            with self._poll_lock:
                if (
                    not need_fresh
                    and self.cache_ttl_s > 0.0
                    and self._cache_matches_sched(sched)
                    and self._cached_at > 0.0
                    and (now - self._cached_at) < self.cache_ttl_s
                ):
                    return dict(self._cached_map)
                if self._inflight is not None and self._inflight.matches_sched(sched):
                    flight_to_wait = self._inflight
                    can_use_flight = (not need_fresh) or (
                        flight_to_wait.started_at >= caller_started_at
                        and flight_to_wait.cache_gen == self._cache_gen
                    )
                else:
                    own_flight = _InFlightWaitPoll(sched, started_at=now, cache_gen=self._cache_gen)
                    self._inflight = own_flight
                    start_gen = self._cache_gen

            if flight_to_wait is not None:
                flight_to_wait.event.wait()
                if not can_use_flight:
                    # Pre-existing flight started before our call or before an invalidation; loop for a fresh poll.
                    continue
                if flight_to_wait.error is not None:
                    if isinstance(flight_to_wait.error, _SingleFlightRetry):
                        # Async leader was cancelled; loop back to re-elect a fresh leader or read cache.
                        continue
                    raise flight_to_wait.error
                return dict(flight_to_wait.result)

            assert own_flight is not None
            try:
                active_list = sched.list_jobs() or []
                active_map = {
                    str(j.get("jobId") or ""): dict(j)
                    for j in active_list
                    if isinstance(j, Mapping) and str(j.get("jobId") or "")
                }
                with self._poll_lock:
                    if self._cache_gen == start_gen:
                        self._cached_at = time.monotonic()
                        self._remember_cached_sched(sched)
                        self._cached_map = dict(active_map)
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(result=active_map)
                return dict(active_map)
            except Exception as exc:
                with self._poll_lock:
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(error=exc)
                raise
            except BaseException as exc:
                with self._poll_lock:
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(error=RuntimeError(f"Wait poll aborted: {exc}"))
                raise

    async def list_active_jobs_async(self, sched: Any, *, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
        """Async single-flight cached `sched.list_jobs()` -- followers await on the event loop (0 worker threads)."""
        import asyncio
        import anyio

        need_fresh = bool(force_refresh)
        caller_started_at = time.monotonic()
        while True:
            now = time.monotonic()
            flight_to_wait: _InFlightWaitPoll | None = None
            can_use_flight = False
            own_flight: _InFlightWaitPoll | None = None
            start_gen = 0

            with self._poll_lock:
                if (
                    not need_fresh
                    and self.cache_ttl_s > 0.0
                    and self._cache_matches_sched(sched)
                    and self._cached_at > 0.0
                    and (now - self._cached_at) < self.cache_ttl_s
                ):
                    return dict(self._cached_map)
                if self._inflight is not None and self._inflight.matches_sched(sched):
                    flight_to_wait = self._inflight
                    can_use_flight = (not need_fresh) or (
                        flight_to_wait.started_at >= caller_started_at
                        and flight_to_wait.cache_gen == self._cache_gen
                    )
                else:
                    own_flight = _InFlightWaitPoll(sched, started_at=now, cache_gen=self._cache_gen)
                    self._inflight = own_flight
                    start_gen = self._cache_gen

            if flight_to_wait is not None:
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                flight_to_wait.add_async_waiter(loop, fut)
                try:
                    res = await fut
                except _SingleFlightRetry:
                    # Leader was cancelled; loop back to re-elect a fresh leader without failing followers.
                    continue
                if not can_use_flight:
                    continue
                return res

            assert own_flight is not None
            try:
                active_list = await anyio.to_thread.run_sync(lambda: sched.list_jobs() or [])
                active_map = {
                    str(j.get("jobId") or ""): dict(j)
                    for j in active_list
                    if isinstance(j, Mapping) and str(j.get("jobId") or "")
                }
                with self._poll_lock:
                    if self._cache_gen == start_gen:
                        self._cached_at = time.monotonic()
                        self._remember_cached_sched(sched)
                        self._cached_map = dict(active_map)
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(result=active_map)
                return dict(active_map)
            except asyncio.CancelledError:
                with self._poll_lock:
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(error=_SingleFlightRetry())
                raise
            except Exception as exc:
                with self._poll_lock:
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(error=exc)
                raise
            except BaseException as exc:
                with self._poll_lock:
                    if self._inflight is own_flight:
                        self._inflight = None
                own_flight.finish(error=RuntimeError(f"Wait poll aborted: {exc}"))
                raise


def get_job_wait_broker(ctx: Any) -> JobWaitBroker:
    """Return the per-host `JobWaitBroker` (keyed weakly by Hub host or store)."""
    host_obj, _ = _extract_host_and_registry(ctx)
    owner = host_obj if host_obj is not None else getattr(ctx, "store", None) or ctx
    with _WAIT_BROKERS_LOCK:
        try:
            broker = _WAIT_BROKERS_BY_HOST.get(owner)
        except TypeError:
            broker = None
        if broker is None:
            broker = JobWaitBroker()
            try:
                _WAIT_BROKERS_BY_HOST[owner] = broker
            except TypeError:
                pass
        return broker


def _batch_get_sacct_jobs(sched: Any, job_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    clean_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in job_ids or ():
        cid = str(raw_id or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            clean_ids.append(cid)
    if not clean_ids or sched is None:
        return {}
    if hasattr(sched, "get_sacct_jobs"):
        try:
            res = sched.get_sacct_jobs(clean_ids) or {}
            if isinstance(res, Mapping):
                return {str(k): dict(v) for k, v in res.items() if isinstance(v, Mapping)}
        except Exception:
            return {}
    out: dict[str, dict[str, Any]] = {}
    if hasattr(sched, "get_sacct_job"):
        for cid in clean_ids:
            try:
                item = sched.get_sacct_job(cid)
                if isinstance(item, Mapping):
                    out[cid] = dict(item)
            except Exception:
                continue
    return out


def acquire_waiter_slot(ctx: Any, caller_id: str) -> None:
    """Acquire a concurrency slot on the host's `JobWaitBroker` (or raise `429 TOO_MANY_REQUESTS`)."""
    get_job_wait_broker(ctx).acquire_slot(caller_id)


def release_waiter_slot(ctx: Any, caller_id: str) -> None:
    """Release a previously acquired concurrency slot on the host's `JobWaitBroker`."""
    get_job_wait_broker(ctx).release_slot(caller_id)


def validate_wait_request(
    ctx: Any,
    sched: Any,
    req: Mapping[str, Any],
    *,
    acquire_slot: bool = False,
) -> dict[str, Any]:
    """Validate `/api/plugins/jobs/wait` parameters & verify caller ownership with batch `squeue`+`sacct`.

    When `acquire_slot=True`, acquires the waiter concurrency slot immediately after lexical validation
    and BEFORE any `squeue`/`sacct` I/O (automatically releasing on any subsequent error).
    """
    req_dict = dict(req) if isinstance(req, Mapping) else {}
    caller = _require_authenticated(req_dict)
    eff_sched = sched if sched is not None else _require_scheduler(ctx)
    if not eff_sched.is_available():
        raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")

    body = req_dict.get("body") if isinstance(req_dict.get("body"), Mapping) else {}
    raw_ids = body.get("jobIds") if "jobIds" in body else body.get("job_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) == 0 or len(raw_ids) > 50:
        raise RouteError(
            400,
            "jobIds must be a non-empty list of 1..50 Slurm job IDs",
            code="INVALID_WAIT_REQUEST",
        )
    job_ids: list[str] = []
    seen_ids: set[str] = set()
    for raw_id in raw_ids:
        try:
            cid = validate_job_id(raw_id)
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc
        if cid not in seen_ids:
            seen_ids.add(cid)
            job_ids.append(cid)

    raw_timeout = body.get("timeoutSeconds") if "timeoutSeconds" in body else body.get("timeout_seconds")
    if raw_timeout is None:
        timeout_s = 60.0
    else:
        timeout_f = parse_finite_float(raw_timeout)
        if timeout_f is None or timeout_f < 1.0 or timeout_f > 300.0:
            raise RouteError(
                400,
                "timeoutSeconds must be a finite number between 1 and 300",
                code="INVALID_WAIT_REQUEST",
            )
        timeout_s = float(timeout_f)

    raw_poll = (
        body.get("pollIntervalSeconds")
        if "pollIntervalSeconds" in body
        else body.get("poll_interval_seconds")
    )
    if raw_poll is None:
        poll_s = 2.0
    else:
        poll_f = parse_finite_float(raw_poll)
        if poll_f is None or poll_f < 0.5 or poll_f > 10.0:
            raise RouteError(
                400,
                "pollIntervalSeconds must be a finite number between 0.5 and 10",
                code="INVALID_WAIT_REQUEST",
            )
        poll_s = float(poll_f)

    mode = str(body.get("mode") or "any").strip().lower()
    if mode not in ("any", "all"):
        raise RouteError(400, "mode must be 'any' or 'all'", code="INVALID_WAIT_REQUEST")

    caller_id, _, _ = caller_identity(caller)
    eff_caller_id = caller_id or "local-admin"
    broker = get_job_wait_broker(ctx)
    if acquire_slot:
        broker.acquire_slot(eff_caller_id)

    try:
        try:
            active_map = broker.list_active_jobs(eff_sched)
            # If any requested job is missing from a warm cache snapshot (e.g. submitted milliseconds ago
            # via another endpoint or out-of-band CLI sbatch), force one fresh squeue poll before concluding
            # it has already left the queue.
            if any(jid not in active_map for jid in job_ids):
                active_map = broker.list_active_jobs(eff_sched, force_refresh=True)
        except Exception as exc:
            raise RouteError(503, f"Slurm list_jobs failed: {exc}", code="SCHEDULER_ERROR") from exc

        sacct_map: dict[str, dict[str, Any]] = {}
        if is_auth_enforced_non_admin(caller):
            missing_ids = [jid for jid in job_ids if jid not in active_map]
            if missing_ids:
                sacct_map = _batch_get_sacct_jobs(eff_sched, missing_ids)
            for jid in job_ids:
                detail_for_check = active_map.get(jid) or sacct_map.get(jid)
                _verify_slurm_job_ownership(
                    ctx,
                    eff_sched,
                    caller,
                    jid,
                    detail=detail_for_check,
                    require_cancel_user=False,
                    allow_detail_lookup=False,
                )
    except BaseException:
        if acquire_slot:
            broker.release_slot(eff_caller_id)
        raise

    return {
        "caller_id": eff_caller_id,
        "job_ids": job_ids,
        "timeout_s": timeout_s,
        "poll_s": poll_s,
        "mode": mode,
        "active_map": active_map,
        "completed_map": dict(sacct_map),
        "stop_event": broker.stop_event,
        "slot_acquired": bool(acquire_slot),
    }


def _evaluate_wait_poll(
    active_map: dict[str, dict[str, Any]],
    *,
    job_ids: Sequence[str],
    mode: str,
    completed_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    done_count = 0
    remaining_count = 0
    for jid in job_ids:
        aj = active_map.get(jid)
        if aj is not None and not is_terminal_state(str(aj.get("state") or "").strip().lower()):
            remaining_count += 1
        else:
            done_count += 1
            if completed_map is not None and aj is not None:
                completed_map[jid] = dict(aj)

    if mode == "any":
        satisfied = done_count >= 1
    else:
        satisfied = remaining_count == 0
    return satisfied, active_map


def poll_jobs_wait_once(
    ctx: Any,
    sched: Any,
    *,
    job_ids: Sequence[str],
    mode: str,
    completed_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Run one shared single-flight `list_jobs()` check; return `(satisfied, active_map)`."""
    broker = get_job_wait_broker(ctx)
    try:
        active_map = broker.list_active_jobs(sched)
    except Exception as exc:
        raise RouteError(503, f"Slurm list_jobs failed: {exc}", code="SCHEDULER_ERROR") from exc
    return _evaluate_wait_poll(active_map, job_ids=job_ids, mode=mode, completed_map=completed_map)


async def async_poll_jobs_wait_once(
    ctx: Any,
    sched: Any,
    *,
    job_ids: Sequence[str],
    mode: str,
    completed_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Async single-flight `list_jobs()` check for ASGI waiters without blocking worker threads."""
    broker = get_job_wait_broker(ctx)
    try:
        active_map = await broker.list_active_jobs_async(sched)
    except Exception as exc:
        raise RouteError(503, f"Slurm list_jobs failed: {exc}", code="SCHEDULER_ERROR") from exc
    return _evaluate_wait_poll(active_map, job_ids=job_ids, mode=mode, completed_map=completed_map)


def finalize_wait_result(
    ctx: Any,
    sched: Any,
    *,
    job_ids: Sequence[str],
    mode: str,
    started_monotonic: float,
    timed_out: bool,
    active_map: Mapping[str, Mapping[str, Any]],
    completed_map: Mapping[str, Mapping[str, Any]] | None = None,
    sacct_retry_delays: Sequence[float] = (0.5, 1.0),
) -> dict[str, Any]:
    """Assemble final `/api/plugins/jobs/wait` payload using batch `get_sacct_jobs(done_ids)` with flush retry."""
    done_ids: list[str] = []
    remaining_ids: list[str] = []
    for jid in job_ids:
        aj = active_map.get(jid)
        if aj is not None and not is_terminal_state(str(aj.get("state") or "").strip().lower()):
            remaining_ids.append(jid)
        else:
            done_ids.append(jid)

    meta_map = ctx.store.list_job_meta(limit=500)
    need_sacct = [
        jid
        for jid in done_ids
        if jid not in active_map and not (completed_map is not None and jid in completed_map)
    ]
    sacct_by_id: dict[str, dict[str, Any]] = {}
    if need_sacct:
        sacct_by_id = _batch_get_sacct_jobs(sched, need_sacct)
        missing_sacct = [jid for jid in need_sacct if jid not in sacct_by_id]
        if missing_sacct and (hasattr(sched, "get_sacct_jobs") or hasattr(sched, "get_sacct_job")):
            stop_ev = get_job_wait_broker(ctx).stop_event
            for delay_s in sacct_retry_delays:
                if not missing_sacct or stop_ev.is_set():
                    break
                if delay_s > 0 and stop_ev.wait(float(delay_s)):
                    break
                retry_res = _batch_get_sacct_jobs(sched, missing_sacct)
                if retry_res:
                    sacct_by_id.update(retry_res)
                missing_sacct = [jid for jid in need_sacct if jid not in sacct_by_id]

    completed_out: list[dict[str, Any]] = []
    for jid in done_ids:
        meta = meta_map.get(jid) or ctx.store.get_job_meta(jid) or {}
        src: Mapping[str, Any] | None = (
            active_map.get(jid)
            or (completed_map.get(jid) if completed_map is not None else None)
            or sacct_by_id.get(jid)
        )
        if src is None and hasattr(sched, "get_job_detail"):
            try:
                src = sched.get_job_detail(jid)
            except Exception:
                src = None

        src_map = src if isinstance(src, Mapping) else {}
        node_list = src_map.get("nodeList") if isinstance(src_map.get("nodeList"), list) else []
        node_val = (
            src_map.get("batchHost")
            or (node_list[0] if node_list else None)
            or meta.get("node")
            or None
        )
        elapsed_val = src_map.get("elapsedSec")
        if elapsed_val is None:
            st_t = src_map.get("startTime")
            en_t = src_map.get("endTime")
            if isinstance(st_t, (int, float)) and isinstance(en_t, (int, float)) and en_t >= st_t:
                elapsed_val = int(en_t - st_t)
        _, parsed_proj = parse_rexp_comment(src_map.get("comment"))
        proj_val = (
            str(meta.get("project") or "").strip()
            or str(src_map.get("project") or "").strip()
            or parsed_proj
            or None
        )
        completed_out.append(
            {
                "jobId": jid,
                "state": str(src_map.get("state") or "unknown"),
                "exitCode": src_map.get("exitCode"),
                "node": str(node_val) if node_val else None,
                "elapsedSec": int(elapsed_val) if isinstance(elapsed_val, (int, float)) else None,
                "project": proj_val,
            }
        )

    terminal_done_ids = [
        str(item["jobId"])
        for item in completed_out
        if is_terminal_state(str(item.get("state") or "").strip().lower())
    ]
    if terminal_done_ids:
        try:
            st_store = get_stage_store(ctx)
            for tjid in terminal_done_ids:
                st_store.unpin_job(tjid)
        except Exception:
            pass

    remaining_out: list[dict[str, Any]] = []
    for jid in remaining_ids:
        aj = active_map.get(jid) or {}
        meta = meta_map.get(jid) or ctx.store.get_job_meta(jid) or {}
        node_list = aj.get("nodeList") if isinstance(aj.get("nodeList"), list) else []
        node_val = aj.get("batchHost") or (node_list[0] if node_list else None) or meta.get("node")
        _, parsed_proj = parse_rexp_comment(aj.get("comment"))
        proj_val = (
            str(meta.get("project") or "").strip()
            or str(aj.get("project") or "").strip()
            or parsed_proj
            or None
        )
        remaining_out.append(
            {
                "jobId": jid,
                "state": str(aj.get("state") or "queued"),
                "node": str(node_val) if node_val else None,
                "project": proj_val,
            }
        )

    return {
        "ok": True,
        "mode": mode,
        "timedOut": bool(timed_out),
        "elapsedSec": round(max(0.0, time.monotonic() - started_monotonic), 3),
        "completed": completed_out,
        "remaining": remaining_out,
    }


class JobsModulePlugin:
    id = "jobs"
    name = "Slurm Jobs & Single-GPU Scheduling"
    version = "0.2.0"
    description = "统一 Slurm 26.11 作业提交、作业日志查看、按机器/卡型/精度(fp16/bf16/fp8/nvlink)选卡与单卡手动排除/恢复。"

    def __init__(self) -> None:
        self._bound_host: Any = None
        self._bound_env_scope: Any = None
        self._warmup_stop = threading.Event()

    def _start_env_probe_warmup(self, ctx: Any) -> None:
        sched = ctx.get_scheduler()
        if sched is None or type(sched).__name__ == "MockSlurmSchedulerPlugin":
            return
        if getattr(ctx, "ssh_runner", None) is None:
            return
        jobs_cfg = _jobs_module_config(ctx)
        if jobs_cfg.get("envWarmupOnStart") is False or jobs_cfg.get("env_warmup_on_start") is False:
            return
        scope_owner = _env_probe_scope_owner(ctx)
        with _ENV_PROBE_CACHE_LOCK:
            try:
                _ENV_PROBE_WARMUP_ENABLED.add(scope_owner)
            except TypeError:
                pass
        stop_ev = self._warmup_stop

        def _warmup_worker() -> None:
            for delay_s in (0.3, 4.0):
                if stop_ev.wait(delay_s):
                    return
                with _ENV_PROBE_CACHE_LOCK:
                    try:
                        if scope_owner in _ENV_PROBE_STOPPED:
                            return
                    except TypeError:
                        pass
                try:
                    cur_sched = ctx.get_scheduler()
                    if cur_sched is None or not cur_sched.is_available():
                        continue
                    slurm_nodes = list(cur_sched.list_nodes() or [])
                    if not slurm_nodes:
                        continue
                    _, _, unknown, _ = _collect_container_node_support(
                        ctx,
                        slurm_nodes=slurm_nodes,
                        probe_live=False,
                        force_refresh=False,
                        probe_cold_unknown=True,
                    )
                    if not unknown:
                        return
                except Exception:
                    continue

        threading.Thread(target=_warmup_worker, name="rexp-env-warmup", daemon=True).start()

    def start(self, ctx: Any) -> None:
        host_ref, _ = _extract_host_and_registry(ctx)
        if host_ref is not None:
            self._bound_host = host_ref
        scope_owner = _env_probe_scope_owner(ctx)
        self._bound_env_scope = scope_owner
        self._warmup_stop.clear()
        with _ENV_PROBE_CACHE_LOCK:
            try:
                _ENV_PROBE_STOPPED.discard(scope_owner)
            except TypeError:
                pass
        get_job_wait_broker(ctx).reset_stop()
        ensure_stage_download_server(ctx)
        self._start_env_probe_warmup(ctx)

    def stop(self) -> None:
        self._warmup_stop.set()
        if self._bound_env_scope is not None:
            with _ENV_PROBE_CACHE_LOCK:
                try:
                    _ENV_PROBE_STOPPED.add(self._bound_env_scope)
                    _ENV_PROBE_WARMUP_ENABLED.discard(self._bound_env_scope)
                except TypeError:
                    pass
        if self._bound_host is not None:
            with _WAIT_BROKERS_LOCK:
                broker = _WAIT_BROKERS_BY_HOST.get(self._bound_host)
            if broker is not None:
                broker.signal_stop()
        close_stage_download_server_for_host(self._bound_host)
        close_stage_store_for_host(self._bound_host)

    def register_routes(self, router: Any, ctx: Any) -> None:
        host_ref, _ = _extract_host_and_registry(ctx)
        if host_ref is not None:
            self._bound_host = host_ref
        scope_owner = _env_probe_scope_owner(ctx)
        self._bound_env_scope = scope_owner
        with _ENV_PROBE_CACHE_LOCK:
            try:
                _ENV_PROBE_STOPPED.discard(scope_owner)
            except TypeError:
                pass

        def get_status(_req: dict[str, Any]) -> dict[str, Any]:
            sched = ctx.get_scheduler()
            if sched is None:
                return {"available": False, "backend": None, "reason": "No scheduler plugin registered"}
            try:
                return sched.status()
            except Exception as exc:
                return {"available": False, "backend": getattr(sched, "id", None), "reason": str(exc)}

        def get_nodes(_req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "nodes": [], "status": sched.status()}
            try:
                return {"available": True, "nodes": sched.list_nodes()}
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc

        def get_capabilities(req: dict[str, Any]) -> dict[str, Any]:
            """Aggregated machine / GPU model / precision / interconnect options (filtering fault-only types)."""
            q = req.get("query") or {}
            try:
                min_free_gb = parse_min_free_vram_gb(q)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_MIN_FREE_VRAM") from exc
            try:
                raw_inc_env = q.get("includeEnv") if "includeEnv" in q else q.get("include_env")
                include_env = parse_strict_bool(raw_inc_env, "includeEnv", default=False)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc

            sched = ctx.get_scheduler()
            try:
                nodes = sched.list_nodes() if (sched and sched.is_available()) else []
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc

            snapshot = ctx.store.build_snapshot()
            mon_state = snapshot.get("monitoring") if isinstance(snapshot.get("monitoring"), Mapping) else {}
            if not mon_state and hasattr(ctx, "host") and hasattr(ctx.host, "get_monitoring_state"):
                try:
                    mon_state = ctx.host.get_monitoring_state() or {}
                except Exception:
                    mon_state = {}
            monitoring_active = bool(mon_state.get("active", True))
            allow_standby_cache = not monitoring_active
            snap_ts = snapshot.get("ts")

            if (
                allow_standby_cache
                and min_free_gb is not None
                and min_free_gb > 0.0
                and hasattr(ctx, "host")
                and hasattr(ctx.host, "refresh_standby_telemetry")
            ):
                needs_refresh = False
                for sn in snapshot.get("nodes") or []:
                    if not isinstance(sn, Mapping):
                        continue
                    if str(sn.get("status") or "").strip().lower() != "running" or sn.get("noGpu"):
                        continue
                    sn_channels = sn.get("channels")
                    if isinstance(sn_channels, Mapping):
                        gpu_ch = sn_channels.get("gpu")
                        if isinstance(gpu_ch, Mapping):
                            g_state = str(gpu_ch.get("state") or "").strip().lower()
                            if g_state in ("error", "disconnected", "disabled"):
                                continue
                    if not evaluate_node_free_vram(
                        sn,
                        min_free_mib=0.0,
                        allow_standby_cache=True,
                        now_ms=snap_ts,
                    )["telemetryAvailable"]:
                        needs_refresh = True
                        break
                if needs_refresh:
                    try:
                        ctx.host.refresh_standby_telemetry()
                        snapshot = ctx.store.build_snapshot()
                        snap_ts = snapshot.get("ts")
                    except Exception:
                        pass

            store_by_slurm: dict[str, dict[str, Any]] = {}
            store_by_id: dict[str, dict[str, Any]] = {}
            for sn in snapshot.get("nodes") or []:
                sid = str(sn.get("id") or "")
                if sid:
                    store_by_id[sid] = sn
                sname_key = str(sn.get("slurmNode") or "").strip()
                if sname_key:
                    store_by_slurm[sname_key] = sn

            reservations = _load_node_reservations(ctx.store)
            min_free_mib = (min_free_gb * 1024.0) if (min_free_gb is not None and min_free_gb > 0.0) else 0.0
            partitions: set[str] = set()
            gpu_types: dict[str, int] = {}
            avail_gpu_types: dict[str, int] = {}
            all_features: set[str] = set()
            out_nodes: list[dict[str, Any]] = []
            excluded_by_free_vram: list[dict[str, Any]] = []

            prepared_nodes: list[dict[str, Any]] = []
            for n in nodes:
                n_name = str(n["name"])
                raw_drained = list(n.get("drainedGpus") or [])
                alloc_slurm_idxs: set[int] = set()
                for idx in n.get("allocatedGpuIndices") or []:
                    if idx is not None and not isinstance(idx, bool):
                        try:
                            alloc_slurm_idxs.add(int(idx))
                        except (TypeError, ValueError):
                            pass
                drain_slurm_idxs: set[int] = set()
                for d in raw_drained:
                    if not isinstance(d, Mapping):
                        continue
                    raw_d_idx = d.get("index")
                    if raw_d_idx is not None and not isinstance(raw_d_idx, bool):
                        try:
                            drain_slurm_idxs.add(int(raw_d_idx))
                        except (TypeError, ValueError):
                            pass

                raw_types = dict(n.get("gpuTypes") or {})
                raw_avail = dict(n.get("availableGpuTypes") or {})
                clean_types: dict[str, int] = {}
                clean_avail: dict[str, int] = {}
                faulty_slot_count = 0
                for gtype, cnt in raw_types.items():
                    cnt_int = int(cnt)
                    if _is_fault_only_gpu_type(gtype, cnt_int, raw_drained):
                        faulty_slot_count += cnt_int
                        continue
                    clean_types[gtype] = cnt_int
                    clean_avail[gtype] = int(raw_avail.get(gtype, 0))
                clean_total = max(0, int(n.get("gpusTotal", 0)) - faulty_slot_count)
                clean_avail_total = min(clean_total, sum(clean_avail.values())) if clean_types else 0

                raw_states = [
                    str(s).strip().upper().rstrip("*+~#$@^!")
                    for s in (n.get("state") or [])
                    if str(s).strip()
                ]
                node_unavailable = any(s in _UNAVAILABLE_NODE_STATES for s in raw_states)

                store_node = store_by_slurm.get(n_name) or store_by_id.get(n_name)
                vram_eval = evaluate_node_free_vram(
                    store_node,
                    min_free_mib=min_free_mib,
                    exclude_slurm_allocated=True,
                    allocated_slurm_indices=alloc_slurm_idxs,
                    drained_slurm_indices=drain_slurm_idxs,
                    exclude_heavy_external=True,
                    allow_standby_cache=allow_standby_cache,
                    now_ms=snap_ts,
                )
                telemetry_avail = bool(vram_eval["telemetryAvailable"])
                max_free_mib = vram_eval["maxFreeVramMiB"]
                raw_free_vram_gpus = int(vram_eval["matchingGpus"]) if telemetry_avail else 0
                if node_unavailable or clean_avail_total <= 0:
                    free_vram_gpus = 0
                else:
                    free_vram_gpus = min(raw_free_vram_gpus, clean_avail_total)

                if min_free_gb is not None and min_free_gb > 0.0:
                    if node_unavailable:
                        excluded_by_free_vram.append(
                            {
                                "name": n_name,
                                "reason": "node_unavailable",
                                "maxFreeVramMiB": max_free_mib,
                            }
                        )
                        continue
                    if not telemetry_avail:
                        excluded_by_free_vram.append(
                            {
                                "name": n_name,
                                "reason": str(vram_eval.get("reason") or "no_live_telemetry"),
                                "maxFreeVramMiB": None,
                            }
                        )
                        continue
                    if free_vram_gpus <= 0:
                        excluded_by_free_vram.append(
                            {
                                "name": n_name,
                                "reason": "insufficient_free_vram",
                                "maxFreeVramMiB": max_free_mib,
                            }
                        )
                        continue

                for p in n.get("partitions") or []:
                    partitions.add(p)
                for gtype, cnt_int in clean_types.items():
                    gpu_types[gtype] = gpu_types.get(gtype, 0) + cnt_int
                    avail_gpu_types[gtype] = avail_gpu_types.get(gtype, 0) + clean_avail.get(gtype, 0)

                for feat in n.get("features") or []:
                    all_features.add(feat)

                res_info = reservations.get(n_name)
                raw_store_node = _find_store_node_for_slurm(ctx.store, n_name, ctx=ctx if include_env else None)
                env_node_ctx: dict[str, Any] = dict(raw_store_node) if isinstance(raw_store_node, Mapping) else {}
                env_node_ctx.setdefault("id", n_name)
                env_node_ctx.setdefault("slurmNode", n_name)
                if not env_node_ctx.get("partitions"):
                    env_node_ctx["partitions"] = list(n.get("partitions") or [])
                if not env_node_ctx.get("features"):
                    env_node_ctx["features"] = list(n.get("features") or [])

                prepared_nodes.append(
                    {
                        "name": n_name,
                        "raw_node": n,
                        "clean_types": clean_types,
                        "clean_avail": clean_avail,
                        "clean_total": clean_total,
                        "clean_avail_total": clean_avail_total,
                        "raw_drained": raw_drained,
                        "telemetry_avail": telemetry_avail,
                        "max_free_mib": max_free_mib,
                        "free_vram_gpus": free_vram_gpus,
                        "res_info": res_info,
                        "env_node_ctx": env_node_ctx,
                        "node_unavailable": node_unavailable,
                    }
                )

            env_profiles_by_name: dict[str, dict[str, Any]] = {}
            if prepared_nodes:
                now_probe_mono = time.monotonic()
                probe_targets: list[dict[str, Any]] = []
                if include_env:
                    for item in prepared_nodes:
                        t_name = item["name"]
                        if item["node_unavailable"] or _is_windows_env_node(item["env_node_ctx"]):
                            continue
                        c_hit, _ = _get_env_probe_cache_entry(ctx, t_name, now_probe_mono)
                        if not c_hit:
                            probe_targets.append(item)
                else:
                    # On live (non-mock) hubs, auto-probe cold-miss bare-metal Linux nodes once so
                    # `containerSupported` / `containerRuntime` are never `null` on first call or
                    # immediately after cache invalidation.
                    scope_owner = _env_probe_scope_owner(ctx)
                    with _ENV_PROBE_CACHE_LOCK:
                        try:
                            warmup_enabled = scope_owner in _ENV_PROBE_WARMUP_ENABLED
                        except TypeError:
                            warmup_enabled = False
                    if warmup_enabled and getattr(ctx, "ssh_runner", None) is not None:
                        for item in prepared_nodes:
                            t_name = item["name"]
                            t_ctx = item["env_node_ctx"]
                            if item["node_unavailable"] or _is_windows_env_node(t_ctx) or _is_cloud_env_node(t_name, t_ctx):
                                continue
                            c_state, _ = _lookup_env_probe_cache_entry(ctx, t_name, now_probe_mono)
                            if c_state != "miss":
                                continue
                            if _resolve_env_probe_ssh_target(ctx, t_name, t_ctx) is None:
                                continue
                            # Skip nodes whose containerRuntime is already provided statically
                            base_prof = resolve_node_env_profile(
                                ctx,
                                t_name,
                                t_ctx,
                                probe_live=False,
                                node_unavailable=False,
                            )
                            if isinstance(base_prof.get("containerRuntime"), Mapping):
                                env_profiles_by_name[t_name] = base_prof
                                continue
                            probe_targets.append(item)

                if len(probe_targets) > 1:
                    with ThreadPoolExecutor(max_workers=min(6, len(probe_targets))) as pool:
                        futures = [
                            (
                                t["name"],
                                pool.submit(
                                    resolve_node_env_profile,
                                    ctx,
                                    t["name"],
                                    t["env_node_ctx"],
                                    probe_live=True,
                                    node_unavailable=False,
                                ),
                            )
                            for t in probe_targets
                        ]
                        for t_name, fut in futures:
                            env_profiles_by_name[t_name] = fut.result()
                elif len(probe_targets) == 1:
                    t = probe_targets[0]
                    env_profiles_by_name[t["name"]] = resolve_node_env_profile(
                        ctx,
                        t["name"],
                        t["env_node_ctx"],
                        probe_live=True,
                        node_unavailable=False,
                    )

            for item in prepared_nodes:
                n_name = item["name"]
                n = item["raw_node"]
                res_info = item["res_info"]
                env_profile = env_profiles_by_name.get(n_name)
                if env_profile is None:
                    env_profile = resolve_node_env_profile(
                        ctx,
                        n_name,
                        item["env_node_ctx"],
                        probe_live=False,
                        node_unavailable=item["node_unavailable"],
                    )
                ct_rt = env_profile.get("containerRuntime") if isinstance(env_profile, Mapping) else None
                ct_supported = (
                    bool(ct_rt["supported"])
                    if isinstance(ct_rt, Mapping) and ct_rt.get("supported") is not None
                    else None
                )
                out_nodes.append(
                    {
                        "name": n_name,
                        "partitions": n.get("partitions") or [],
                        "state": n.get("state") or [],
                        "features": n.get("features") or [],
                        "gpuTypes": item["clean_types"],
                        "availableGpuTypes": item["clean_avail"],
                        "gpusTotal": item["clean_total"],
                        "availableGpus": item["clean_avail_total"],
                        "drainedGpus": item["raw_drained"],
                        "telemetryAvailable": item["telemetry_avail"],
                        "maxFreeVramMiB": item["max_free_mib"],
                        "freeVramGpus": item["free_vram_gpus"],
                        "reservedProject": res_info["project"] if res_info else None,
                        "reservation": dict(res_info) if res_info else None,
                        "envProfile": env_profile,
                        "containerSupported": ct_supported,
                        "containerRuntime": ct_rt,
                    }
                )

            if min_free_gb is not None and min_free_gb > 0.0:
                out_nodes.sort(key=lambda item: (-(item.get("maxFreeVramMiB") or 0), str(item.get("name") or "")))

            precision = sorted(f for f in all_features if f in {"fp16", "bf16", "fp8", "fp4", "fp64"})
            interconnect = sorted(f for f in all_features if f in {"nvlink", "p2p", "pcie4", "pcie5"})
            vram = sorted(f for f in all_features if f.startswith("vram"))
            zones = sorted(f for f in all_features if f.startswith("zone-"))
            type_feats = {
                gt: list(GPU_TYPE_FEATURES[gt.lower()])
                for gt in sorted(gpu_types.keys())
                if gt.lower() in GPU_TYPE_FEATURES
            }
            # Include all canonical entries so frontend picker always has architecture feature definitions
            merged_type_feats = {**GPU_TYPE_FEATURES, **type_feats}

            resp: dict[str, Any] = {
                "available": bool(sched and sched.is_available()),
                "partitions": sorted(partitions),
                "gpuTypes": [
                    {"name": k, "total": v, "available": avail_gpu_types.get(k, 0)}
                    for k, v in sorted(gpu_types.items())
                ],
                "gpuTypeFeatures": merged_type_feats,
                "features": {
                    "all": sorted(all_features),
                    "precision": precision,
                    "interconnect": interconnect,
                    "vram": vram,
                    "zones": zones,
                },
                "nodes": out_nodes,
                "excludedByFreeVram": excluded_by_free_vram,
            }
            if min_free_gb is not None:
                resp["filter"] = {"minFreeVramGb": min_free_gb}
            return resp

        def list_jobs(_req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "jobs": [], "status": sched.status()}
            try:
                raw_jobs = sched.list_jobs()
            except Exception as exc:
                raise RouteError(503, f"Slurm list_jobs failed: {exc}", code="SCHEDULER_ERROR") from exc
            reports = ctx.store.get_job_reports()
            meta_map = ctx.store.list_job_meta(limit=500)
            return {
                "available": True,
                "jobs": _merge_job_reports_and_meta(
                    raw_jobs,
                    reports,
                    meta_map,
                    include_interactive=True,
                    store=ctx.store,
                ),
            }

        def list_history(req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "historyAvailable": False, "jobs": [], "status": sched.status()}
            try:
                limit = max(1, min(200, int(req["query"].get("limit", "50"))))
            except ValueError:
                limit = 50
            reports = ctx.store.get_job_reports()
            meta_map = ctx.store.list_job_meta(limit=500)
            try:
                raw_jobs = sched.job_history(limit=limit)
                warning = getattr(sched, "last_history_warning", None)
            except Exception as exc:
                raw_jobs = []
                warning = str(exc)
            if warning:
                return {
                    "available": True,
                    "historyAvailable": False,
                    "warning": str(warning),
                    "jobs": [],
                }
            return {
                "available": True,
                "historyAvailable": True,
                "jobs": _merge_job_reports_and_meta(raw_jobs, reports, meta_map, include_interactive=False),
            }

        def get_job_logs(req: dict[str, Any]) -> dict[str, Any]:
            """Contract 1: GET /api/plugins/jobs/:jobId/logs (local + safe remote SSH tail)."""
            _require_authenticated(req)
            sched = _require_scheduler(ctx)
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            q = req.get("query") or {}
            raw_lines = q.get("lines", "200")
            try:
                lines = max(1, min(2000, parse_strict_int(raw_lines, "lines", default=200)))
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_LINES") from exc

            stream = str(q.get("stream") or "stdout").strip().lower()
            if stream not in ("stdout", "stderr"):
                raise RouteError(400, "stream must be 'stdout' or 'stderr'", code="INVALID_STREAM")

            if getattr(sched, "supports_in_memory_logs", False) and hasattr(sched, "read_job_logs"):
                if is_auth_enforced_non_admin(req.get("user")):
                    _verify_slurm_job_ownership(
                        ctx,
                        sched,
                        req.get("user"),
                        job_id,
                        require_cancel_user=False,
                    )
                return sched.read_job_logs(job_id, lines=lines, stream=stream)

            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")

            # Resolution order: 1) live squeue/scontrol -> 2) persisted job_meta -> 3) sacct -> 4) deterministic fallback
            live_detail = sched.get_job_detail(job_id) if hasattr(sched, "get_job_detail") else None
            stored_meta = ctx.store.get_job_meta(job_id)
            sacct_detail = None
            non_admin_caller = is_auth_enforced_non_admin(req.get("user"))
            needs_sacct = (
                not live_detail
                and (
                    not stored_meta
                    or not stored_meta.get("node")
                    or not (stored_meta.get(stream) or stored_meta.get("stdout"))
                    or (non_admin_caller and not stored_meta.get("user"))
                )
            )
            if needs_sacct:
                sacct_detail = sched.get_sacct_job(job_id) if hasattr(sched, "get_sacct_job") else None

            def _pick_field(field: str) -> str | None:
                for src in (live_detail, stored_meta, sacct_detail):
                    if isinstance(src, Mapping):
                        val = src.get(field)
                        if val and str(val).strip():
                            return str(val).strip()
                return None

            def _pick_node() -> str | None:
                for src in (live_detail, stored_meta, sacct_detail):
                    if isinstance(src, Mapping):
                        bh = src.get("batchHost") or src.get("node")
                        if bh and str(bh).strip():
                            return str(bh).strip()
                        nlist = src.get("nodeList")
                        if isinstance(nlist, list) and nlist:
                            return str(nlist[0]).strip()
                return None

            log_dir = getattr(sched, "log_dir", None) or resolve_default_slurm_log_dir()
            target_path = _pick_field(stream)
            if not target_path and stream == "stderr":
                # Slurm combines stderr into stdout when --error is not explicitly specified
                target_path = _pick_field("stdout")
            if not target_path:
                ext = "err" if stream == "stderr" else "out"
                target_path = f"{str(log_dir).rstrip('/')}/rexp-slurm-{job_id}.{ext}"

            target_node = _pick_node()
            target_path = (
                _expand_slurm_path_tokens(
                    target_path,
                    job_id=job_id,
                    node=target_node or "",
                    name=_pick_field("name") or "",
                    user=_pick_field("user") or "",
                )
                or target_path
            )
            if target_node and (not stored_meta or stored_meta.get("node") != target_node):
                ctx.store.save_job_meta(job_id, node=target_node)

            meta_workdir = str((stored_meta or {}).get("workdir") or "").strip() or (_pick_field("workdir") or "")
            owner_user = _pick_field("user")
            meta_user_val = str((stored_meta or {}).get("user") or "").strip() or None
            caller_id_log, _, is_admin_log = caller_identity(req.get("user"))
            job_uid_for_log = _extract_job_uid(live_detail or sacct_detail)
            if job_uid_for_log is None and owner_user:
                m_ph = _REXP_UID_PLACEHOLDER_RE.fullmatch(owner_user)
                if m_ph:
                    job_uid_for_log = int(m_ph.group(1))
            log_owner_users: list[str] = []
            for raw_u in (owner_user, meta_user_val):
                if raw_u and raw_u not in log_owner_users:
                    log_owner_users.append(raw_u)
            caller_ident_log = resolve_caller_identities(ctx, caller_id_log, node_name=target_node) if caller_id_log else None
            if caller_ident_log is not None:
                for raw_u in sorted(caller_ident_log["server_usernames"] | caller_ident_log["hub_placeholders"]):
                    if raw_u not in log_owner_users:
                        log_owner_users.append(raw_u)
                if job_uid_for_log is None and not is_admin_log and len(caller_ident_log["uids"]) == 1:
                    job_uid_for_log = next(iter(caller_ident_log["uids"]))
            if job_uid_for_log is not None:
                for raw_u in sorted(_resolve_server_usernames_for_uid_on_node(ctx, job_uid_for_log, target_node)):
                    if raw_u not in log_owner_users:
                        log_owner_users.append(raw_u)

            # Build strictly job-scoped non-root remote owner list for root privilege dropping over SSH
            remote_owner_users: list[str] = []
            if owner_user and not _REXP_UID_PLACEHOLDER_RE.fullmatch(owner_user):
                remote_owner_users.append(owner_user)
            if job_uid_for_log is not None:
                for raw_u in sorted(_resolve_server_usernames_for_uid_on_node(ctx, job_uid_for_log, target_node)):
                    if raw_u not in remote_owner_users:
                        remote_owner_users.append(raw_u)
            if meta_user_val and meta_user_val not in remote_owner_users:
                remote_owner_users.append(meta_user_val)
            if not is_admin_log and caller_ident_log is not None:
                for raw_u in sorted(caller_ident_log["server_usernames"]):
                    if raw_u not in remote_owner_users:
                        remote_owner_users.append(raw_u)
            is_explicit_root_job = (
                (str(owner_user or "").strip().lower() == "root")
                or (job_uid_for_log is not None and int(job_uid_for_log) == 0)
            )
            allowed_roots = _allowed_log_roots(ctx, sched)
            protected_dirs, hub_state_dirs, protected_files, explicit_admin_roots = _collect_hub_log_guards(ctx, sched)
            store_node = _find_store_node_for_slurm(ctx.store, target_node, ctx=ctx)
            is_local = _is_local_node_name(target_node, store_node)

            # Never read Hub's own config/state files outside explicit admin log roots
            if _is_hub_sensitive_log_path(
                target_path,
                hub_state_dirs=hub_state_dirs,
                protected_files=protected_files,
                explicit_admin_roots=explicit_admin_roots,
            ):
                raise RouteError(
                    403,
                    f"Refused to read protected Hub path: {target_path}",
                    code="FORBIDDEN_LOG_PATH",
                )

            # P1-9: Uniform job ownership check for ALL non-admin callers regardless of log path
            # (`/tmp`, `/scratch`, `extraLogRoots`, or `workdir`)!
            if non_admin_caller:
                _verify_slurm_job_ownership(
                    ctx,
                    sched,
                    req.get("user"),
                    job_id,
                    meta=stored_meta or {},
                    detail=live_detail or sacct_detail,
                    require_cancel_user=False,
                )

            # Remote-first ordering when target_node is explicitly non-local and SSH is configured
            if not is_local and store_node and store_node.get("ssh"):
                effective_remote_roots = allowed_roots
                if not is_safe_remote_log_path(target_path, allowed_roots=allowed_roots):
                    safe_wd = _is_auto_generated_workdir_log(
                        target_path,
                        job_id=job_id,
                        meta_workdir=meta_workdir,
                        hub_protected_dirs=protected_dirs,
                        owner_user=log_owner_users,
                        check_local_fs=False,
                    )
                    if not safe_wd or not is_safe_remote_log_path(target_path, allowed_roots=[safe_wd]):
                        raise RouteError(
                            403,
                            f"Refused to read log path outside allowed roots: {target_path}",
                            code="FORBIDDEN_LOG_PATH",
                        )
                    effective_remote_roots = [safe_wd]
                is_cloud_user_root = any(
                    str(r or "").startswith("/root/autodl-tmp/rexp-users/") for r in effective_remote_roots
                )
                require_drop = (not is_explicit_root_job) and (
                    is_cloud_user_root or non_admin_caller or bool(remote_owner_users) or (job_uid_for_log is not None and job_uid_for_log >= 1000)
                )
                cmd = build_safe_remote_log_tail_cmd(
                    target_path,
                    lines,
                    allowed_roots=effective_remote_roots,
                    owner_users=None if is_explicit_root_job else remote_owner_users,
                    owner_uid=None if is_explicit_root_job else job_uid_for_log,
                    require_owner_drop=require_drop,
                    squashed_log_roots=getattr(sched, "squashed_log_roots", None) or [],
                )
                res = ctx.ssh_runner.exec(store_node["ssh"], cmd, timeout_s=10.0)
                if res.get("ok"):
                    raw_out = str(res.get("stdout") or "")
                    out_lines = raw_out.splitlines()
                    return {
                        "ok": True,
                        "jobId": job_id,
                        "stream": stream,
                        "path": target_path,
                        "node": target_node,
                        "lines": len(out_lines),
                        "truncated": len(out_lines) >= lines,
                        "content": "\n".join(out_lines),
                        "warning": None,
                    }
                if res.get("returncode") in (43, 44):
                    raise RouteError(
                        403,
                        f"Refused to read unsafe or unauthorized remote log path on {target_node}: {target_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                err_msg = (res.get("stderr") or res.get("stdout") or f"rc={res.get('returncode')}").strip()
                return {
                    "ok": True,
                    "jobId": job_id,
                    "stream": stream,
                    "path": target_path,
                    "node": target_node,
                    "lines": 0,
                    "truncated": False,
                    "content": "",
                    "warning": f"Remote log unavailable on {target_node}: {err_msg[:200]}",
                }

            if not is_local:
                return {
                    "ok": True,
                    "jobId": job_id,
                    "stream": stream,
                    "path": target_path,
                    "node": target_node,
                    "lines": 0,
                    "truncated": False,
                    "content": "",
                    "warning": f"Remote node {target_node} has no SSH access configured to read {target_path}",
                }

            matched_local_root: str | None = None
            if is_safe_local_log_path(target_path, allowed_roots=allowed_roots):
                # Prefer the most-specific (longest) matching configured root so an explicitly
                # allowed symlinked extraLogRoot (e.g. `/tmp/.../scratch_link` or `/mnt/zone-shared`)
                # is resolved at the root boundary rather than being shadowed by a broader root like `/tmp`.
                ranked_roots = sorted(
                    allowed_roots,
                    key=lambda r: len(posixpath.normpath(str(r or "").replace("\\", "/"))),
                    reverse=True,
                )
                for cand_root in ranked_roots:
                    if is_safe_local_log_path(target_path, allowed_roots=[cand_root]):
                        matched_local_root = cand_root
                        break
            else:
                safe_wd = _is_auto_generated_workdir_log(
                    target_path,
                    job_id=job_id,
                    meta_workdir=meta_workdir,
                    hub_protected_dirs=protected_dirs,
                    owner_user=log_owner_users,
                    check_local_fs=True,
                )
                if not safe_wd or not is_safe_local_log_path(target_path, allowed_roots=[safe_wd]):
                    raise RouteError(
                        403,
                        f"Refused to read log path outside allowed roots: {target_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                matched_local_root = safe_wd

            # Unplaced PENDING jobs (no compute node assigned yet) cannot have a legitimate output log;
            # never fall through to reading Hub's local filesystem as the Hub service account.
            if not target_node and live_detail is not None and is_strictly_pending_slurm_job(live_detail):
                return {
                    "ok": True,
                    "jobId": job_id,
                    "stream": stream,
                    "path": target_path,
                    "node": None,
                    "lines": 0,
                    "truncated": False,
                    "content": "",
                    "warning": "Job has not been assigned to a compute node yet",
                }

            # Enforce fd-level `st_uid == job_uid` on local reads when non-admin submitAsUser isolation is active
            # and a real non-root job UID is resolved (excluding the Hub service account UID), so a non-admin
            # writer can NEVER read files owned by the Hub service account or another user.
            local_expected_uids: set[int] | None = None
            if non_admin_caller and bool(getattr(sched, "submit_as_user", False)) and not is_explicit_root_job:
                resolved_local_uids: set[int] = set()
                hub_euid = os.geteuid() if hasattr(os, "geteuid") else -1
                if job_uid_for_log is not None and int(job_uid_for_log) >= 1000 and int(job_uid_for_log) != hub_euid:
                    resolved_local_uids.add(int(job_uid_for_log))
                if caller_ident_log is not None:
                    for uid_val in caller_ident_log["uids"]:
                        if isinstance(uid_val, int) and uid_val >= 1000 and uid_val != hub_euid:
                            resolved_local_uids.add(uid_val)
                try:
                    import pwd as _pwd_mod
                except ImportError:
                    _pwd_mod = None
                if _pwd_mod is not None:
                    for u_cand in remote_owner_users:
                        try:
                            pw_u = _pwd_mod.getpwnam(u_cand)
                            if pw_u.pw_uid >= 1000 and pw_u.pw_uid != hub_euid:
                                resolved_local_uids.add(int(pw_u.pw_uid))
                        except KeyError:
                            continue
                if resolved_local_uids:
                    local_expected_uids = resolved_local_uids
                elif live_detail is not None or sacct_detail is not None:
                    # Fail closed for real Slurm jobs when no non-Hub/non-root execution UID could be resolved
                    # so `read_local_log_tail` rejects any local file rather than silently failing open.
                    local_expected_uids = set()

            p_local = Path(target_path)
            try:
                local_is_file = p_local.is_file()
            except PermissionError as exc:
                raise RouteError(403, str(exc), code="FORBIDDEN_LOG_PATH") from exc
            except OSError:
                local_is_file = False
            if local_is_file:
                try:
                    content, count, truncated = read_local_log_tail(
                        target_path,
                        lines,
                        expected_uids=local_expected_uids,
                        allowed_root=matched_local_root,
                        squashed_log_roots=getattr(sched, "squashed_log_roots", None) or [],
                    )
                    return {
                        "ok": True,
                        "jobId": job_id,
                        "stream": stream,
                        "path": target_path,
                        "node": target_node,
                        "lines": count,
                        "truncated": truncated,
                        "content": content,
                        "warning": None,
                    }
                except PermissionError as exc:
                    raise RouteError(403, str(exc), code="FORBIDDEN_LOG_PATH") from exc
                except OSError as exc:
                    return {
                        "ok": True,
                        "jobId": job_id,
                        "stream": stream,
                        "path": target_path,
                        "node": target_node,
                        "lines": 0,
                        "truncated": False,
                        "content": "",
                        "warning": f"Failed to read local log file: {exc}",
                    }

            if not is_local:
                return {
                    "ok": True,
                    "jobId": job_id,
                    "stream": stream,
                    "path": target_path,
                    "node": target_node,
                    "lines": 0,
                    "truncated": False,
                    "content": "",
                    "warning": f"Log file not found locally and remote node '{target_node}' has no SSH access configured",
                }

            return {
                "ok": True,
                "jobId": job_id,
                "stream": stream,
                "path": target_path,
                "node": target_node,
                "lines": 0,
                "truncated": False,
                "content": "",
                "warning": f"Log file not found yet at {target_path}",
            }

        def stage_files_or_archive(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            caller_id, _, _ = caller_identity(req.get("user"))
            eff_creator = caller_id or "local-admin"
            stage_store = get_stage_store(ctx)
            req_meta = req.get("meta") if isinstance(req.get("meta"), Mapping) else {}
            raw_archive_path = req.get("_raw_archive_path") or req_meta.get("_raw_archive_path")
            headers = req.get("headers") if isinstance(req.get("headers"), Mapping) else {}

            try:
                if raw_archive_path:
                    raw_hdr_label = str(headers.get("x-rexp-stage-label") or "").strip()
                    label = _url_unquote(raw_hdr_label) if raw_hdr_label else ""
                    expected_sha = str(headers.get("x-rexp-stage-sha256") or "").strip()
                    raw_ttl = headers.get("x-rexp-stage-ttl")
                    ttl_s = parse_strict_int(raw_ttl, "X-REXP-Stage-TTL") if raw_ttl not in (None, "") else None
                    staged = stage_store.stage_archive_file(
                        Path(str(raw_archive_path)),
                        created_by=eff_creator,
                        label=label,
                        expected_sha256=expected_sha,
                        ttl_s=ttl_s,
                    )
                else:
                    body = req.get("body") if isinstance(req.get("body"), dict) else {}
                    has_files = "files" in body and body["files"] is not None
                    raw_b64 = body.get("archiveBase64") if "archiveBase64" in body else body.get("archive_base64")
                    has_b64 = raw_b64 is not None
                    if has_files == has_b64:
                        raise RouteError(
                            400,
                            "Provide exactly one of 'files' or 'archiveBase64'",
                            code="INVALID_STAGE_REQUEST",
                        )
                    label = str(body.get("label") or "").strip()
                    raw_ttl = body.get("ttlSeconds") if "ttlSeconds" in body else body.get("ttl_s")
                    ttl_s = parse_strict_int(raw_ttl, "ttlSeconds") if raw_ttl is not None else None
                    if has_files:
                        staged = stage_store.stage_files(
                            body["files"],
                            created_by=eff_creator,
                            label=label,
                            ttl_s=ttl_s,
                        )
                    else:
                        if not isinstance(raw_b64, str) or not raw_b64.strip():
                            raise RouteError(400, "archiveBase64 must be a non-empty base64 string", code="INVALID_BASE64")
                        try:
                            raw_bytes = base64.b64decode(raw_b64.encode("ascii"), validate=True)
                        except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
                            raise RouteError(400, f"Invalid archiveBase64: {exc}", code="INVALID_BASE64") from exc
                        expected_sha = str(body.get("expectedSha256") or body.get("sha256") or "").strip()
                        staged = stage_store.stage_archive_bytes(
                            raw_bytes,
                            created_by=eff_creator,
                            label=label,
                            expected_sha256=expected_sha,
                            ttl_s=ttl_s,
                        )
            except Exception as exc:
                raise _translate_stage_error(exc) from exc

            _opportunistic_stage_cleanup(ctx, stage_store)
            return {"ok": True, **staged}

        def list_stages(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            caller_id, _, is_admin = caller_identity(user)
            stage_store = get_stage_store(ctx)
            stages = stage_store.list_stages(created_by=None if is_admin else caller_id)
            return {"ok": True, "stages": stages}

        def get_stage(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            meta = check_stage_head(ctx, req["params"]["stageId"], auth_user=user)
            return {"ok": True, "exists": True, "stage": meta}

        def delete_stage(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            try:
                clean_id = validate_stage_id(req["params"]["stageId"])
            except JobStageError as exc:
                raise _translate_stage_error(exc) from exc
            stage_store = get_stage_store(ctx)
            caller_id, _, is_admin = caller_identity(user)
            owner_filter = None if is_admin else caller_id
            if not is_admin and not owner_filter:
                raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
            meta = stage_store.get_stage(clean_id, owner=owner_filter)
            if meta is None:
                raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
            try:
                deleted = stage_store.delete_stage(clean_id, owner=owner_filter)
            except JobStageError as exc:
                if exc.code == "STAGE_IN_USE" and _reconcile_stale_stage_pins(ctx, stage_store, clean_id) > 0:
                    try:
                        deleted = stage_store.delete_stage(clean_id, owner=owner_filter)
                    except JobStageError as retry_exc:
                        raise _translate_stage_error(retry_exc) from retry_exc
                else:
                    raise _translate_stage_error(exc) from exc
            if not deleted:
                raise RouteError(404, f"Stage not found: {clean_id}", code="STAGE_NOT_FOUND")
            return {"ok": True, "stageId": clean_id, "deleted": True}

        def submit_job(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = dict(req.get("body") if isinstance(req.get("body"), dict) else {})
            # Contract 3: NEVER inject synthetic 'local-admin' when auth.strategy == 'none'!
            caller = req.get("user")
            _resolve_submission_user(ctx, sched, caller, body)
            effective_stage_id: str | None = None
            stage_store: JobStageStore | None = None
            try:
                spec = SubmitJobSpec.from_dict(body)
                allowed_roots = _allowed_log_roots(ctx, sched)
                _, hub_state_dirs, protected_files, explicit_admin_roots = _collect_hub_log_guards(ctx, sched)
                if spec.output_path and (
                    not is_safe_local_log_path(spec.output_path, allowed_roots=allowed_roots)
                    or _is_hub_sensitive_log_path(
                        spec.output_path,
                        hub_state_dirs=hub_state_dirs,
                        protected_files=protected_files,
                        explicit_admin_roots=explicit_admin_roots,
                    )
                ):
                    raise RouteError(
                        400,
                        f"Refused outputPath outside allowed log roots: {spec.output_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                if spec.error_path and (
                    not is_safe_local_log_path(spec.error_path, allowed_roots=allowed_roots)
                    or _is_hub_sensitive_log_path(
                        spec.error_path,
                        hub_state_dirs=hub_state_dirs,
                        protected_files=protected_files,
                        explicit_admin_roots=explicit_admin_roots,
                    )
                ):
                    raise RouteError(
                        400,
                        f"Refused errorPath outside allowed log roots: {spec.error_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )

                caller_id, _, is_admin = caller_identity(caller)
                eff_creator = caller_id or "local-admin"
                configured_img_dirs = _configured_container_image_dirs(ctx)
                allowed_save_dirs = [*configured_img_dirs, *([spec.workdir] if spec.workdir else [])]
                container_spec = ContainerSpec.from_dict(
                    body,
                    hub_state_dirs=hub_state_dirs,
                    protected_files=protected_files,
                    allowed_save_dirs=allowed_save_dirs,
                )
                if container_spec is not None and spec.job_kind == "interactive":
                    raise RouteError(
                        400,
                        "Interactive jobs do not support Enroot+Pyxis containers; use job_kind='command' instead",
                        code="CONTAINER_INTERACTIVE_UNSUPPORTED",
                    )
                if spec.stage_target_dir:
                    if is_forbidden_container_host_path(
                        spec.stage_target_dir,
                        hub_state_dirs=hub_state_dirs,
                        protected_files=protected_files,
                    ):
                        raise RouteError(
                            400,
                            f"Refused stageTargetDir in protected or hub state directory: {spec.stage_target_dir}",
                            code="INVALID_STAGE_TARGET_DIR",
                        )
                    if container_spec is not None:
                        try:
                            spec.stage_target_dir = _validate_clean_posix_container_path(
                                spec.stage_target_dir,
                                label="stageTargetDir",
                            )
                        except ValueError as exc:
                            raise RouteError(400, str(exc), code="INVALID_STAGE_TARGET_DIR") from exc
                if container_spec is not None:
                    attach_container_spec(spec, container_spec)

                ignore_reservation = parse_strict_bool(
                    body.get("ignoreReservation") if "ignoreReservation" in body else body.get("ignore_reservation"),
                    "ignoreReservation",
                    default=False,
                )
                placed = _validate_job_placement(
                    ctx,
                    sched,
                    partition=spec.partition,
                    nodelist=spec.nodelist,
                    candidate_nodes=spec.candidate_nodes,
                    exclude_nodes=spec.exclude_nodes,
                    project=spec.project,
                    requires_container=(container_spec is not None),
                    ignore_reservation=ignore_reservation,
                    is_admin=is_admin,
                )
                spec.partition = placed["partition"]
                spec.nodelist = placed["nodelist"]
                spec.candidate_nodes = placed["candidate_nodes"]
                spec.exclude_nodes = placed["exclude_nodes"]

                pending_pin_id: str | None = None
                if spec.inline_files is not None:
                    stage_store = get_stage_store(ctx)
                    staged = stage_store.stage_files(
                        spec.inline_files,
                        created_by=eff_creator,
                        label=spec.name,
                    )
                    effective_stage_id = str(staged["stageId"])
                    # Inline files have now been promoted to content-addressed `stage_id`;
                    # clear `inline_files` before `sched.submit_job(spec)` re-validates the spec.
                    spec.inline_files = None
                elif spec.stage_id is not None:
                    stage_store = get_stage_store(ctx)
                    owner_filter = None if is_admin else caller_id
                    if not is_admin and not owner_filter:
                        raise RouteError(404, f"Stage not found: {spec.stage_id}", code="STAGE_NOT_FOUND")
                    stage_meta = stage_store.get_stage(spec.stage_id, owner=owner_filter)
                    if stage_meta is None:
                        raise RouteError(404, f"Stage not found: {spec.stage_id}", code="STAGE_NOT_FOUND")
                    effective_stage_id = spec.stage_id

                if effective_stage_id is not None and stage_store is not None:
                    # P2-13: Pin stage BEFORE sbatch so concurrent DELETE or GC cannot evict blob mid-submit
                    pending_pin_id = f"pending:{secrets.token_hex(12)}"
                    if not stage_store.pin_stage_for_job(effective_stage_id, pending_pin_id):
                        pending_pin_id = None
                        raise RouteError(404, f"Stage not found: {effective_stage_id}", code="STAGE_NOT_FOUND")
                    token_ttl = max(86400, min(int(stage_store.default_ttl_s), 7 * 86400))
                    stage_token = stage_store.issue_download_token(effective_stage_id, ttl_s=token_ttl)
                    stage_urls = _resolve_stage_candidate_urls(
                        ctx,
                        req_meta=req.get("meta") if isinstance(req.get("meta"), Mapping) else None,
                        partition=spec.partition,
                        nodelist=spec.nodelist or spec.candidate_nodes,
                    )
                    if not stage_urls and not bool(getattr(sched, "supports_in_memory_logs", False)):
                        if pending_pin_id is not None:
                            try:
                                stage_store.unpin_job(pending_pin_id)
                            except Exception:
                                pass
                            pending_pin_id = None
                        raise RouteError(
                            400,
                            "No reachable Hub stage download URL is configured for the target node(s); "
                            "configure plugins.modules.jobs.stageBaseUrl",
                            code="STAGE_URL_UNAVAILABLE",
                        )
                    spec.stage_id = effective_stage_id
                    post_extract_wd: str | None = None
                    if spec.workdir and spec.stage_target_dir:
                        norm_wd = _normalize_dir_for_compare(spec.workdir)
                        norm_target = _normalize_dir_for_compare(spec.stage_target_dir)
                        if norm_wd and norm_target and _dir_is_same_or_inside(norm_wd, norm_target) and norm_wd != norm_target:
                            if is_forbidden_container_host_path(
                                norm_wd,
                                hub_state_dirs=hub_state_dirs,
                                protected_files=protected_files,
                            ):
                                raise RouteError(
                                    400,
                                    f"Refused workdir in protected or hub state directory: {norm_wd}",
                                    code="INVALID_STAGE_TARGET_DIR",
                                )
                            if container_spec is not None:
                                try:
                                    norm_wd = _validate_clean_posix_container_path(norm_wd, label="workdir")
                                except ValueError as exc:
                                    raise RouteError(400, str(exc), code="INVALID_STAGE_TARGET_DIR") from exc
                            post_extract_wd = norm_wd
                    if container_spec is not None:
                        spec.command = build_staged_job_command(
                            user_command=spec.command,
                            stage_id=effective_stage_id,
                            stage_target_dir=spec.stage_target_dir,
                            post_extract_workdir=post_extract_wd if container_spec.container_workdir is None else None,
                            command_wrapper=lambda cmd: build_pyxis_srun_command(
                                container_spec,
                                cmd,
                                gpu_count=spec.gpu_count,
                                multi_node=(len(spec.nodelist) > 1),
                                stage_mount_var="_rexp_work_dir",
                                default_workdir=post_extract_wd,
                                hub_state_dirs=hub_state_dirs,
                                protected_files=protected_files,
                            ),
                        )
                        setattr(spec, "_container_wrapped", True)
                    else:
                        spec.command = build_staged_job_command(
                            user_command=spec.command,
                            stage_id=effective_stage_id,
                            stage_target_dir=spec.stage_target_dir,
                            post_extract_workdir=post_extract_wd,
                        )
                    spec._internal_env["REXP_STAGE_URLS"] = " ".join(stage_urls)
                    spec._internal_env["REXP_STAGE_TOKEN"] = stage_token
                    spec._internal_env["REXP_STAGE_SHA256"] = effective_stage_id
                    jobs_cfg = _jobs_module_config(ctx)
                    host_obj, _ = _extract_host_and_registry(ctx)
                    insecure_tls = parse_strict_bool(
                        jobs_cfg.get("stageInsecureTls", jobs_cfg.get("stage_insecure_tls")),
                        "stageInsecureTls",
                        default=False,
                    ) or bool(getattr(host_obj, "runtime_insecure_tls", False))
                    if insecure_tls:
                        spec._internal_env["REXP_STAGE_INSECURE_TLS"] = "1"

                workdir_log_users: list[str] = []
                if caller_id:
                    target_nodes_for_log = spec.nodelist or spec.candidate_nodes or None
                    submit_ident = resolve_caller_identities(ctx, caller_id, node_name=target_nodes_for_log)
                    workdir_log_users = sorted(submit_ident["server_usernames"] | submit_ident["hub_placeholders"])
                try:
                    try:
                        result = sched.submit_job(spec, workdir_log_users=workdir_log_users)
                    except TypeError:
                        result = sched.submit_job(spec)
                except Exception:
                    if pending_pin_id is not None and stage_store is not None:
                        try:
                            stage_store.unpin_job(pending_pin_id)
                        except Exception:
                            pass
                    raise
            except RouteError:
                raise
            except JobStageError as exc:
                raise _translate_stage_error(exc) from exc
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_SPEC") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="SUBMIT_FAILED") from exc

            job_id = str(result.get("jobId") or "")
            details = result.get("details") if isinstance(result.get("details"), dict) else {}
            if effective_stage_id is not None and stage_store is not None:
                if job_id:
                    stage_store.pin_stage_for_job(effective_stage_id, job_id)
                if pending_pin_id is not None:
                    stage_store.unpin_job(pending_pin_id)
                if not isinstance(result.get("details"), dict):
                    result["details"] = details
                details["stageId"] = effective_stage_id
                _opportunistic_stage_cleanup(ctx, stage_store, preserve_job_ids=(job_id,) if job_id else ())
            if container_spec is not None:
                if not isinstance(result.get("details"), dict):
                    result["details"] = details
                details["container"] = container_spec.to_dict()
            if job_id:
                ctx.store.save_job_meta(
                    job_id,
                    stdout=details.get("stdout"),
                    stderr=details.get("stderr"),
                    node=details.get("assignedNode") or result.get("node"),
                    job_kind=spec.job_kind,
                    user=result.get("user") or spec.user,
                    workdir=spec.workdir,
                    project=spec.project,
                    meta={"container": container_spec.to_dict()} if container_spec is not None else None,
                )

            # Redact extraEnv values so secrets NEVER enter SQLite `events` or SSE streams!
            safe_spec = spec.to_dict()
            if container_spec is not None:
                safe_spec["container"] = container_spec.to_dict()
            if safe_spec.get("extraEnv"):
                safe_spec["extraEnvKeys"] = sorted(safe_spec["extraEnv"].keys())
            safe_spec.pop("extraEnv", None)
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Submitted {spec.job_kind} job {job_id} ({spec.name})",
                meta={"spec": safe_spec},
            )
            get_job_wait_broker(ctx).invalidate_cache()
            _sync_slurm_overlay(ctx)
            return result

        def create_interactive(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            body = dict(req.get("body") or {})
            body["job_kind"] = "interactive"
            req_copy = {**req, "body": body}
            return submit_job(req_copy)

        def cancel_job(req: dict[str, Any]) -> dict[str, Any]:
            caller = _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            raw_own_pending = (
                body.get("onlyIfOwnPending")
                if "onlyIfOwnPending" in body
                else body.get("only_if_own_pending")
            )
            try:
                only_if_own_pending = parse_strict_bool(raw_own_pending, "onlyIfOwnPending", default=False)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc

            stored_meta = ctx.store.get_job_meta(job_id) or {}
            cancel_user, detail = _verify_slurm_job_ownership(
                ctx,
                sched,
                caller,
                job_id,
                meta=stored_meta,
                require_cancel_user=True,
            )

            live_job = detail
            if only_if_own_pending:
                if live_job is None:
                    try:
                        for item in sched.list_jobs() or []:
                            if isinstance(item, Mapping) and str(item.get("jobId") or "") == job_id:
                                live_job = item
                                break
                    except Exception:
                        live_job = None
                _verify_strict_own_pending_job(
                    ctx,
                    sched,
                    caller,
                    job_id,
                    meta=stored_meta,
                    live_job=live_job,
                )

            try:
                try:
                    result = sched.cancel_job(
                        job_id,
                        user=cancel_user,
                        detail=live_job or detail,
                        only_if_pending=only_if_own_pending,
                    )
                except TypeError:
                    if only_if_own_pending:
                        raise RouteError(
                            409,
                            "Scheduler backend does not support atomic pending-only cancel; explicit confirm=true is required",
                            code="CONFIRMATION_REQUIRED",
                        )
                    try:
                        result = sched.cancel_job(job_id, user=cancel_user, detail=detail)
                    except TypeError:
                        try:
                            result = sched.cancel_job(job_id, user=cancel_user)
                        except TypeError:
                            result = sched.cancel_job(job_id)
            except RouteError:
                raise
            except JobNotPendingError as exc:
                raise RouteError(
                    409,
                    f"Job {job_id} is no longer strictly PENDING; explicit confirm=true is required ({exc})",
                    code="CONFIRMATION_REQUIRED",
                ) from exc
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="JOB_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="CANCEL_FAILED") from exc
            try:
                get_stage_store(ctx).unpin_job(job_id)
            except Exception:
                pass
            ctx.store.record_event(level="info", source="module:jobs", message=f"Cancelled Slurm job {job_id}")
            get_job_wait_broker(ctx).invalidate_cache()
            _sync_slurm_overlay(ctx)
            return result

        def report_job_progress(req: dict[str, Any]) -> dict[str, Any]:
            """Lightweight self-report endpoint for Slurm jobs (`progress`, `stage`, `metrics`)."""
            _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
            _verify_slurm_job_ownership(
                ctx,
                sched,
                req.get("user"),
                job_id,
                require_cancel_user=False,
            )

            payload: dict[str, Any] = {}
            if "progress" in body and body["progress"] is not None:
                raw_prog = body["progress"]
                if isinstance(raw_prog, bool) or not isinstance(raw_prog, (int, float)):
                    raise RouteError(400, "progress must be a finite number", code="INVALID_REPORT")
                prog = float(raw_prog)
                if math.isnan(prog) or math.isinf(prog) or not (0.0 <= prog <= 100.0):
                    raise RouteError(400, "progress must be a finite number between 0 and 100", code="INVALID_REPORT")
                payload["progress"] = prog
            if "stage" in body and body["stage"] is not None:
                payload["stage"] = str(body["stage"]).strip()[:80]
            if "message" in body and body["message"] is not None:
                payload["message"] = str(body["message"]).strip()[:300]
            if "metrics" in body and body["metrics"] is not None:
                if not isinstance(body["metrics"], dict):
                    raise RouteError(400, "metrics must be a JSON object", code="INVALID_REPORT")
                if len(body["metrics"]) > 64:
                    raise RouteError(400, "metrics cannot exceed 64 keys", code="INVALID_REPORT")
                clean_metrics: dict[str, Any] = {}
                for mk, mv in body["metrics"].items():
                    key = str(mk).strip()[:64]
                    if not key:
                        continue
                    if mv is None or isinstance(mv, (bool, int, str)):
                        clean_metrics[key] = mv[:160] if isinstance(mv, str) else mv
                    elif isinstance(mv, float):
                        if math.isnan(mv) or math.isinf(mv):
                            raise RouteError(400, f"metric {key!r} must be finite", code="INVALID_REPORT")
                        clean_metrics[key] = mv
                    else:
                        raise RouteError(
                            400,
                            f"metric {key!r} must be a scalar (number, string, boolean, or null)",
                            code="INVALID_REPORT",
                        )
                payload["metrics"] = clean_metrics

            if not payload:
                raise RouteError(400, "Provide at least one of: progress, stage, message, metrics", code="INVALID_REPORT")

            saved = ctx.store.save_job_report(job_id, payload)
            return ok_envelope(job_id=job_id, message=f"Recorded progress report for job {job_id}", data=saved)

        def drain_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                force = parse_strict_bool(body.get("force"), "force", default=False)
                raw_node = validate_slurm_ident(req["params"]["node"], label="node")
                req_idx = validate_gpu_index(parse_strict_int(req["params"]["gpuIndex"], "gpuIndex"))
                index_space = str(body.get("indexSpace") or "physical").strip().lower()
                if index_space not in ("physical", "slurm"):
                    raise ValueError("indexSpace must be 'physical' or 'slurm'")
                slurm_nodes = sched.list_nodes()
                slurm_node, slurm_idx, phys_idx = _resolve_target_slurm_node_and_gpu(
                    ctx,
                    raw_node,
                    req_idx,
                    index_space=index_space,
                    slurm_nodes=slurm_nodes,
                )
                matched = _check_slurm_node_registered_for_gpu_op(slurm_node, slurm_nodes)
                raw_reason = str(body.get("reason") or "operator_excluded").strip()
                kind = str(body.get("kind") or "manual").strip().lower()
                low_reason = raw_reason.lower()
                if low_reason.startswith((MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)):
                    reason = raw_reason
                elif kind == "hardware_fault":
                    reason = f"{HARDWARE_FAULT_PREFIX}{raw_reason}"
                else:
                    reason = f"{MANUAL_EXCLUDE_PREFIX}{raw_reason}"
                # Refuse overwriting an existing hardware_fault drain reason with non-hardware_fault unless forced
                incoming_is_hw_fault = reason.lower().startswith(HARDWARE_FAULT_PREFIX)
                for d in matched.get("drainedGpus") or []:
                    if not isinstance(d, Mapping):
                        continue
                    raw_idx = d.get("index")
                    if raw_idx is None or isinstance(raw_idx, bool):
                        continue
                    try:
                        d_idx = int(raw_idx)
                    except (TypeError, ValueError):
                        continue
                    if d_idx == slurm_idx and str(d.get("reason") or "").strip().lower().startswith(HARDWARE_FAULT_PREFIX):
                        if not incoming_is_hw_fault and not force:
                            raise RouteError(
                                409,
                                f"GPU {slurm_idx} on {slurm_node} is marked hardware_fault; pass force=true or kind='hardware_fault' to override",
                                code="HARDWARE_FAULT_PROTECTED",
                            )
                result = sched.drain_gpu(slurm_node, slurm_idx, reason)
            except RouteError:
                raise
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_DRAIN_ARGS") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="DRAIN_FAILED") from exc
            if isinstance(result.get("details"), dict):
                result["details"]["slurmNode"] = slurm_node
                result["details"]["slurmIndex"] = slurm_idx
                result["details"]["physicalIndex"] = phys_idx
            ctx.store.record_event(
                level="warn",
                source="module:jobs",
                node_id=raw_node,
                message=f"Manually drained {slurm_node} Slurm GPU {slurm_idx} (physical={phys_idx}): {reason}",
            )
            _sync_slurm_overlay(ctx)
            return result

        def resume_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                force = parse_strict_bool(body.get("force"), "force", default=False)
                raw_node = validate_slurm_ident(req["params"]["node"], label="node")
                req_idx = validate_gpu_index(parse_strict_int(req["params"]["gpuIndex"], "gpuIndex"))
                index_space = str(body.get("indexSpace") or "physical").strip().lower()
                if index_space not in ("physical", "slurm"):
                    raise ValueError("indexSpace must be 'physical' or 'slurm'")
                nodes = sched.list_nodes()
                slurm_node, slurm_idx, phys_idx = _resolve_target_slurm_node_and_gpu(
                    ctx,
                    raw_node,
                    req_idx,
                    index_space=index_space,
                    slurm_nodes=nodes,
                )
            except RouteError:
                raise
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESUME_ARGS") from exc
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc

            matched = _check_slurm_node_registered_for_gpu_op(slurm_node, nodes)
            # Refuse resuming hardware_fault GPUs (case-insensitive) unless explicitly forced
            for d in matched.get("drainedGpus") or []:
                if not isinstance(d, Mapping):
                    continue
                raw_idx = d.get("index")
                if raw_idx is None or isinstance(raw_idx, bool):
                    continue
                try:
                    d_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if d_idx == slurm_idx and str(d.get("reason") or "").strip().lower().startswith(HARDWARE_FAULT_PREFIX):
                    if not force:
                        raise RouteError(
                            409,
                            f"GPU {slurm_idx} on {slurm_node} is marked hardware_fault; pass force=true to override",
                            code="HARDWARE_FAULT_PROTECTED",
                        )
            try:
                result = sched.resume_gpu(slurm_node, slurm_idx)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESUME_ARGS") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="RESUME_FAILED") from exc
            if isinstance(result.get("details"), dict):
                result["details"]["slurmNode"] = slurm_node
                result["details"]["slurmIndex"] = slurm_idx
                result["details"]["physicalIndex"] = phys_idx
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                node_id=raw_node,
                message=f"Resumed {slurm_node} Slurm GPU {slurm_idx} (physical={phys_idx})",
            )
            _sync_slurm_overlay(ctx)
            return result

        def reconcile_drain_guard(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            exempt_pids: dict[str, set[int]] | None = None
            preempt = ctx.get_preemption() if hasattr(ctx, "get_preemption") else None
            if preempt is not None and hasattr(preempt, "get_active_borrower_pids_by_node"):
                try:
                    exempt_pids = preempt.get_active_borrower_pids_by_node(ctx)
                except Exception:
                    exempt_pids = None
            jobs_cfg = ctx.get_plugin_config() if hasattr(ctx, "get_plugin_config") else {}
            if not isinstance(jobs_cfg, Mapping):
                jobs_cfg = {}
            mon_cfg = (
                ctx.registry.get_plugin_config("modules", "monitor")
                if hasattr(ctx, "registry") and hasattr(ctx.registry, "get_plugin_config")
                else {}
            )
            if not isinstance(mon_cfg, Mapping):
                mon_cfg = {}
            ext_policy = parse_external_threshold_policy(jobs_cfg)
            ext_overrides = extract_external_threshold_overrides(jobs_cfg)
            cfg_busy_mem = parse_finite_float(
                jobs_cfg.get("busyMemMiB", jobs_cfg.get("busy_mem_mib", mon_cfg.get("idleMemMiBThreshold")))
            )
            cfg_busy_sm = parse_finite_float(
                jobs_cfg.get("busySmPct", jobs_cfg.get("busy_sm_pct"))
            )
            cfg_busy_mem_pct = parse_finite_float(
                jobs_cfg.get("busyMemPct", jobs_cfg.get("busy_mem_pct"))
            )
            cfg_confirm_ticks: int | None = None
            raw_confirm_ticks = (
                jobs_cfg.get("externalConfirmTicks")
                if "externalConfirmTicks" in jobs_cfg
                else jobs_cfg.get("external_confirm_ticks")
            )
            if raw_confirm_ticks is not None:
                try:
                    parsed_ct = parse_strict_int(raw_confirm_ticks, "externalConfirmTicks")
                    if parsed_ct >= 1:
                        cfg_confirm_ticks = parsed_ct
                except ValueError:
                    cfg_confirm_ticks = None
            res = run_drain_guard_reconcile(
                ctx.store,
                sched,
                ssh_runner=ctx.ssh_runner,
                require_fresh=True,
                max_stale_ms=30_000,
                exempt_pids_by_node=exempt_pids,
                external_threshold=ext_policy,
                external_threshold_overrides=ext_overrides,
                busy_mem_mib=cfg_busy_mem,
                busy_sm_pct=cfg_busy_sm,
                busy_mem_pct=cfg_busy_mem_pct,
                external_confirm_ticks=cfg_confirm_ticks,
            )
            if res.get("ok") is False:
                raise RouteError(
                    503,
                    str(res.get("reason") or "Scheduler backend is unavailable"),
                    code="SCHEDULER_UNAVAILABLE",
                )
            results = res.get("results") or []
            action_count = sum(len(r.get("actions") or []) for r in results)
            skipped_count = sum(len(r.get("skipped") or []) for r in results)
            res["actionCount"] = action_count
            res["skippedCount"] = skipped_count
            if action_count > 0:
                _sync_slurm_overlay(ctx)
            return ok_envelope(
                data=res,
                message=f"Drain guard reconciliation completed (actions={action_count}, skipped={skipped_count})",
            )

        def list_reservations(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            res_map = _load_node_reservations(ctx.store)
            ordered = sorted(res_map.values(), key=lambda r: str(r.get("node") or ""))
            return {"ok": True, "reservations": ordered}

        def put_reservation(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                node = validate_slurm_ident(req["params"]["node"], label="node")
                project = validate_slurm_ident(body.get("project"), label="project")
                note = _sanitize_reservation_note(body.get("note"))
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESERVATION") from exc

            sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
            if sched is not None and hasattr(sched, "is_available") and sched.is_available():
                known_nodes: set[str] = set()
                try:
                    for sn in sched.list_nodes() or []:
                        if isinstance(sn, Mapping):
                            sn_name = str(sn.get("name") or "").strip()
                            if sn_name:
                                known_nodes.add(sn_name)
                except Exception as exc:
                    raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc
                for st_n in _store_nodes(ctx):
                    sname = str(st_n.get("slurmNode") or "").strip()
                    if sname:
                        known_nodes.add(sname)
                        nid = str(st_n.get("id") or "").strip()
                        if nid:
                            known_nodes.add(nid)
                if node not in known_nodes:
                    raise RouteError(
                        404,
                        f"Slurm node not found: {node}",
                        code="NODE_NOT_FOUND",
                    )

            caller_id, _, is_admin = caller_identity(user)
            eff_caller = caller_id or "local-admin"
            with _RESERVATIONS_LOCK:
                res_map = _load_node_reservations(ctx.store)
                existing = res_map.get(node)
                if existing is not None:
                    prev_owner = str(existing.get("reservedBy") or "").strip()
                    if prev_owner and prev_owner != eff_caller and not is_admin:
                        raise RouteError(
                            403,
                            f"Node '{node}' is already reserved by '{prev_owner}' for project '{existing.get('project')}'",
                            code="FORBIDDEN",
                        )
                rec = {
                    "node": node,
                    "project": project,
                    "reservedBy": eff_caller,
                    "reservedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "note": note,
                }
                res_map[node] = rec
                _save_node_reservations(ctx.store, res_map)
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                node_id=node,
                message=f"Reserved node {node} for project '{project}' by {eff_caller}",
                meta={"reservation": rec},
            )
            return {"ok": True, "reservation": rec}

        def delete_reservation(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            try:
                node = validate_slurm_ident(req["params"]["node"], label="node")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESERVATION") from exc

            caller_id, _, is_admin = caller_identity(user)
            eff_caller = caller_id or "local-admin"
            released = False
            with _RESERVATIONS_LOCK:
                res_map = _load_node_reservations(ctx.store)
                existing = res_map.get(node)
                if existing is not None:
                    prev_owner = str(existing.get("reservedBy") or "").strip()
                    if prev_owner and prev_owner != eff_caller and not is_admin:
                        raise RouteError(
                            403,
                            f"Node '{node}' reservation belongs to '{prev_owner}'; only the owner or an admin can release it",
                            code="FORBIDDEN",
                        )
                    res_map.pop(node, None)
                    _save_node_reservations(ctx.store, res_map)
                    released = True
            if released:
                ctx.store.record_event(
                    level="info",
                    source="module:jobs",
                    node_id=node,
                    message=f"Released project reservation on node {node} by {eff_caller}",
                )
            return {"ok": True, "node": node, "released": released}

        def update_job(req: dict[str, Any]) -> dict[str, Any]:
            """Modify a pending Slurm job (`PATCH /api/plugins/jobs/:jobId`)."""
            caller = _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            if not hasattr(sched, "update_job"):
                raise RouteError(501, "Scheduler backend does not support updating jobs", code="NOT_SUPPORTED")
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            body = req.get("body") if isinstance(req.get("body"), dict) else {}

            def _pick_present(*keys: str) -> tuple[bool, Any]:
                for k in keys:
                    if k in body:
                        return True, body[k]
                return False, None

            has_nl, raw_nl = _pick_present("nodelist", "nodeList", "nodes")
            has_cand, raw_cand = _pick_present("candidateNodes", "candidate_nodes")
            has_ex, raw_ex = _pick_present("excludeNodes", "exclude_nodes")
            has_part, raw_part = _pick_present("partition")
            has_tl, raw_tl = _pick_present("timeLimit", "time_limit")
            has_comment, raw_comment = _pick_present("comment")

            if not (has_nl or has_cand or has_ex or has_part or has_tl or has_comment):
                raise RouteError(
                    400,
                    "Provide at least one updatable field: nodelist, candidateNodes, excludeNodes, partition, timeLimit, comment",
                    code="INVALID_UPDATE_SPEC",
                )

            def _parse_node_seq(raw_val: Any, label: str) -> list[str]:
                if raw_val is None or raw_val == "":
                    return []
                if isinstance(raw_val, str):
                    items = [s.strip() for s in raw_val.split(",") if s.strip()]
                elif isinstance(raw_val, (list, tuple, set)):
                    items = [str(s).strip() for s in raw_val if str(s).strip()]
                else:
                    raise ValueError(f"{label} must be a list of node names or comma-separated string")
                return validate_node_list(items, label=label)

            try:
                ignore_reservation = parse_strict_bool(
                    body.get("ignoreReservation") if "ignoreReservation" in body else body.get("ignore_reservation"),
                    "ignoreReservation",
                    default=False,
                )
                req_nl = _parse_node_seq(raw_nl, "nodelist") if has_nl else None
                req_cand = _parse_node_seq(raw_cand, "candidate_nodes") if has_cand else None
                req_ex = _parse_node_seq(raw_ex, "exclude_nodes") if has_ex else None
                req_part: str | None = None
                if has_part:
                    if raw_part is None or str(raw_part).strip() == "":
                        raise ValueError("partition must be a non-empty Slurm identifier")
                    req_part = validate_slurm_ident(str(raw_part), label="partition")
                req_tl: str | None = None
                if has_tl:
                    req_tl = validate_time_limit(raw_tl)
                    if req_tl is None:
                        raise ValueError("timeLimit must be a valid Slurm duration string")
                req_comment: str | None = None
                if has_comment:
                    req_comment = validate_job_comment(raw_comment)
                if req_nl and req_cand:
                    raise ValueError("Cannot specify both nodelist and candidateNodes in the same update")
                if req_nl and req_ex and (set(req_nl) & set(req_ex)):
                    raise ValueError(f"Nodes cannot be both selected and excluded: {sorted(set(req_nl) & set(req_ex))}")
                if req_cand and req_ex and (set(req_cand) & set(req_ex)):
                    raise ValueError(
                        f"Nodes cannot be both in candidateNodes and excluded: {sorted(set(req_cand) & set(req_ex))}"
                    )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_UPDATE_SPEC") from exc

            # Fetch live job detail (falling back to list_jobs if scheduler lacks get_job_detail)
            live_detail: Mapping[str, Any] | None = None
            if hasattr(sched, "get_job_detail"):
                live_detail = sched.get_job_detail(job_id)
            if live_detail is None:
                try:
                    for item in sched.list_jobs() or []:
                        if str(item.get("jobId") or "") == job_id:
                            live_detail = item
                            break
                except Exception:
                    live_detail = None

            stored_meta = ctx.store.get_job_meta(job_id) or {}
            caller_id, _, is_admin = caller_identity(caller)
            target_user, eff_detail = _verify_slurm_job_ownership(
                ctx,
                sched,
                caller,
                job_id,
                meta=stored_meta,
                detail=live_detail,
                require_cancel_user=not is_admin,
            )
            job_info = eff_detail or live_detail
            if job_info is None:
                raise RouteError(404, f"Active Slurm job not found: {job_id}", code="JOB_NOT_FOUND")

            job_state = str(job_info.get("state") or "").strip().lower()
            is_pending = is_strictly_pending_slurm_job(job_info)
            modifies_placement = has_nl or has_cand or has_ex or has_part
            if modifies_placement and not is_pending:
                raise RouteError(
                    409,
                    f"Job {job_id} is in state '{job_state}'; nodelist, candidateNodes, excludeNodes, and partition can only be modified while PENDING",
                    code="JOB_NOT_PENDING",
                )
            if has_tl and not is_pending and not is_admin:
                raise RouteError(
                    409,
                    f"Job {job_id} is in state '{job_state}'; only admins can update timeLimit on non-pending jobs",
                    code="JOB_NOT_PENDING",
                )

            if has_nl and has_ex and req_nl and req_ex:
                overlap_req = sorted(set(req_nl) & set(req_ex))
                if overlap_req:
                    raise RouteError(
                        400,
                        f"Nodes cannot be both required and excluded: {overlap_req}",
                        code="INVALID_UPDATE_SPEC",
                    )
            if has_cand and has_ex and req_cand and req_ex:
                overlap_cand = sorted(set(req_cand) & set(req_ex))
                if overlap_cand:
                    raise RouteError(
                        400,
                        f"Nodes cannot be both in candidateNodes and excluded: {overlap_cand}",
                        code="INVALID_UPDATE_SPEC",
                    )

            # P1-1: Validate non-admin placement binding on the NEW nodelist/candidateNodes/partition target
            submit_as_user = bool(getattr(sched, "submit_as_user", False))
            if submit_as_user and is_auth_enforced_non_admin(caller) and (has_nl or has_cand or has_part):
                probe_body: dict[str, Any] = {}
                target_nodes_for_binding: list[str] | None = None
                if req_nl:
                    probe_body["nodelist"] = list(req_nl)
                    target_nodes_for_binding = list(req_nl)
                elif req_cand:
                    probe_body["candidate_nodes"] = list(req_cand)
                    target_nodes_for_binding = list(req_cand)
                if req_part:
                    probe_body["partition"] = req_part
                elif not req_nl and not req_cand:
                    existing_part = str(job_info.get("partition") or "").strip()
                    if existing_part:
                        probe_body["partition"] = existing_part

                _resolve_submission_user(ctx, sched, caller, probe_body)
                new_bound_user = str(probe_body.get("user") or "").strip()

                if target_nodes_for_binding is None and probe_body.get("partition"):
                    part_nids = _node_ids_for_partition(ctx, str(probe_body["partition"]))
                    if part_nids:
                        target_nodes_for_binding = sorted(part_nids)

                new_ident = resolve_caller_identities(ctx, caller_id, node_name=target_nodes_for_binding)
                orig_users = {
                    str(u).strip()
                    for u in (stored_meta.get("user"), job_info.get("user"), target_user)
                    if str(u or "").strip()
                }
                orig_uid = _extract_job_uid(job_info)
                new_allowed_names = (
                    ({new_bound_user} if new_bound_user else set())
                    | set(new_ident["server_usernames"])
                    | set(new_ident["hub_placeholders"])
                )
                uid_mismatch = bool(
                    orig_uid is not None
                    and new_ident["uids"]
                    and orig_uid not in new_ident["uids"]
                )
                name_match = bool(
                    (new_bound_user and new_bound_user in orig_users)
                    or (orig_users and bool(orig_users & new_allowed_names))
                )
                uid_match = bool(orig_uid is not None and orig_uid in new_ident["uids"])
                if uid_mismatch or not (name_match or uid_match):
                    raise RouteError(
                        403,
                        f"Caller '{caller_id}' Linux binding on target placement ('{new_bound_user}') does not match original job owner",
                        code="NO_NODE_BINDING",
                    )

            _, parsed_proj = parse_rexp_comment(job_info.get("comment"))
            job_project = (
                str(stored_meta.get("project") or "").strip()
                or str(job_info.get("project") or "").strip()
                or parsed_proj
                or None
            )

            # P1-2: Read baseline requiredNodes & excludedNodes from live Slurm job so exclusions
            # are never silently erased and ReqNodeList/ExcNodeList never collide.
            cur_nl = expand_slurm_hostlist(str(job_info.get("requiredNodes") or ""))
            cur_ex = expand_slurm_hostlist(str(job_info.get("excludedNodes") or ""))

            eff_nl = req_nl
            eff_ex = req_ex
            eff_part = req_part
            eff_cands: list[str] | None = None

            is_container_job = bool(
                stored_meta.get("container")
                or (isinstance(stored_meta.get("meta"), Mapping) and stored_meta["meta"].get("container"))
                or job_info.get("container")
                or is_container_rexp_comment(job_info.get("comment"))
                or "--container-image=" in str(job_info.get("command") or "")
                or "--container-image=" in str(job_info.get("submitLine") or "")
            )

            reservations = _load_node_reservations(ctx.store)
            slurm_nodes_cache: list[dict[str, Any]] | None = None
            if (
                (req_cand is not None and len(req_cand) > 0)
                or (modifies_placement and (is_container_job or (reservations and not ignore_reservation)))
            ):
                try:
                    slurm_nodes_cache = list(sched.list_nodes() or [])
                except Exception:
                    slurm_nodes_cache = None

            if req_cand is not None and len(req_cand) > 0:
                cand_base_ex = list(req_ex) if has_ex else [n for n in cur_ex if n not in set(req_cand)]
                # P2-4: When PATCH omits `partition`, keep the job's current partition if all candidates belong to it
                # rather than silently migrating the job to the cluster's default partition.
                preferred_part = req_part
                if not preferred_part:
                    cur_part = str(job_info.get("partition") or "").strip().rstrip("*")
                    if cur_part and slurm_nodes_cache:
                        parts_map = {
                            str(n.get("name") or "").strip(): set(_node_partitions_normalized(n)[0])
                            for n in slurm_nodes_cache
                            if isinstance(n, Mapping) and str(n.get("name") or "").strip()
                        }
                        if all(cur_part in parts_map.get(cn, set()) for cn in req_cand):
                            preferred_part = cur_part
                placed = _validate_job_placement(
                    ctx,
                    sched,
                    partition=preferred_part,
                    nodelist=[],
                    candidate_nodes=req_cand,
                    exclude_nodes=cand_base_ex,
                    project=job_project,
                    requires_container=is_container_job,
                    ignore_reservation=ignore_reservation,
                    is_admin=is_admin,
                    slurm_nodes=slurm_nodes_cache,
                )
                eff_nl = []
                eff_part = placed["partition"]
                eff_ex = placed["exclude_nodes"]
                eff_cands = placed["candidate_nodes"]
            elif modifies_placement:
                base_part = req_part or (str(job_info.get("partition") or "").strip() or None)
                effective_nl = list(req_nl) if has_nl else list(cur_nl)
                if has_ex:
                    effective_base_ex = list(req_ex or [])
                else:
                    if has_nl and req_nl:
                        req_nl_set = set(req_nl)
                        stripped_ex = [n for n in cur_ex if n not in req_nl_set]
                        effective_base_ex = stripped_ex
                        if stripped_ex != cur_ex:
                            eff_ex = stripped_ex
                    else:
                        effective_base_ex = list(cur_ex)

                if effective_nl and effective_base_ex:
                    overlap_eff = sorted(set(effective_nl) & set(effective_base_ex))
                    if overlap_eff:
                        raise RouteError(
                            400,
                            f"Nodes cannot be both required and excluded: {overlap_eff}",
                            code="INVALID_UPDATE_SPEC",
                        )

                placed = _validate_job_placement(
                    ctx,
                    sched,
                    partition=base_part,
                    nodelist=effective_nl,
                    candidate_nodes=[],
                    exclude_nodes=effective_base_ex,
                    project=job_project,
                    requires_container=is_container_job,
                    ignore_reservation=ignore_reservation,
                    is_admin=is_admin,
                    slurm_nodes=slurm_nodes_cache,
                )
                merged_ex = placed["exclude_nodes"]
                if not effective_nl and (has_ex or merged_ex != cur_ex):
                    eff_ex = merged_ex

            eff_comment: str | None = None
            if has_comment and req_comment is not None:
                try:
                    eff_comment = merge_rexp_user_comment(job_info.get("comment"), req_comment)
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_UPDATE_SPEC") from exc

            # Admin executes scontrol update directly as Hub Slurm operator (user=None);
            # non-admin executes as verified target_user with detail for rexp_u<uid> resolution.
            exec_update_user = None if is_admin else target_user
            exec_update_detail = None if is_admin else job_info
            base_update_kwargs: dict[str, Any] = {
                "nodelist": eff_nl,
                "exclude_nodes": eff_ex,
                "partition": eff_part,
                "time_limit": req_tl,
            }
            if eff_comment is not None:
                base_update_kwargs["comment"] = eff_comment
            try:
                try:
                    sched.update_job(
                        job_id,
                        **base_update_kwargs,
                        user=exec_update_user,
                        detail=exec_update_detail,
                    )
                except TypeError:
                    try:
                        sched.update_job(
                            job_id,
                            **base_update_kwargs,
                            user=exec_update_user,
                        )
                    except TypeError:
                        sched.update_job(
                            job_id,
                            **base_update_kwargs,
                        )
            except KeyError as exc:
                raise RouteError(404, str(exc), code="JOB_NOT_FOUND") from exc
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_UPDATE_SPEC") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="UPDATE_FAILED") from exc

            updated_out: dict[str, Any] = {}
            if eff_nl is not None:
                updated_out["nodelist"] = list(eff_nl)
            if eff_cands is not None:
                updated_out["candidateNodes"] = list(eff_cands)
            if eff_ex is not None:
                updated_out["excludeNodes"] = list(eff_ex)
            if eff_part is not None:
                updated_out["partition"] = eff_part
            if req_tl is not None:
                updated_out["timeLimit"] = req_tl
            if eff_comment is not None:
                updated_out["comment"] = eff_comment

            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Updated Slurm job {job_id}",
                meta={"jobId": job_id, "updated": updated_out},
            )
            get_job_wait_broker(ctx).invalidate_cache()
            _sync_slurm_overlay(ctx)
            return {"ok": True, "jobId": job_id, "updated": updated_out}

        def wait_jobs(req: dict[str, Any]) -> dict[str, Any]:
            """Wait for one (`any`) or all (`all`) Slurm jobs to finish (`POST /api/plugins/jobs/wait`)."""
            sched = _require_scheduler(ctx)
            validated = validate_wait_request(ctx, sched, req, acquire_slot=True)
            caller_id = validated["caller_id"]
            job_ids = validated["job_ids"]
            timeout_s = validated["timeout_s"]
            poll_s = validated["poll_s"]
            mode = validated["mode"]
            completed_map: dict[str, dict[str, Any]] = dict(validated.get("completed_map") or {})
            stop_event = validated["stop_event"]

            start_mono = time.monotonic()
            deadline = start_mono + timeout_s
            timed_out = False
            active_map: dict[str, dict[str, Any]] = dict(validated.get("active_map") or {})
            try:
                # Iter 0: evaluate the already-fetched validation snapshot before polling again.
                done, active_map = _evaluate_wait_poll(
                    active_map,
                    job_ids=job_ids,
                    mode=mode,
                    completed_map=completed_map,
                )
                while not done:
                    if stop_event.is_set():
                        timed_out = True
                        break
                    rem_s = deadline - time.monotonic()
                    if rem_s <= 0.0:
                        timed_out = True
                        break
                    if stop_event.wait(min(poll_s, rem_s)):
                        timed_out = True
                        break
                    done, active_map = poll_jobs_wait_once(
                        ctx,
                        sched,
                        job_ids=job_ids,
                        mode=mode,
                        completed_map=completed_map,
                    )
            finally:
                release_waiter_slot(ctx, caller_id)

            return finalize_wait_result(
                ctx,
                sched,
                job_ids=job_ids,
                mode=mode,
                started_monotonic=start_mono,
                timed_out=timed_out,
                active_map=active_map,
                completed_map=completed_map,
            )

        def get_containers(req: dict[str, Any]) -> dict[str, Any]:
            """GET /api/plugins/jobs/containers — Enroot+Pyxis node capabilities, local .sqsh catalog & presets."""
            _require_authenticated(req)
            sched = _require_scheduler(ctx)
            configured_dirs = _configured_container_image_dirs(ctx)
            if not sched.is_available():
                return {
                    "ok": True,
                    "available": False,
                    "engine": "enroot+pyxis",
                    "supportedNodes": [],
                    "unsupportedNodes": [],
                    "unknownNodes": [],
                    "imageDirs": configured_dirs,
                    "localImages": [],
                    "presets": [dict(p) for p in CONTAINER_IMAGE_PRESETS],
                }
            q = req.get("query") or {}
            refresh_raw = str(q.get("refresh") or q.get("includeEnv") or "").strip().lower()
            probe_live = refresh_raw in ("1", "true", "yes", "on")
            try:
                slurm_nodes = list(sched.list_nodes() or [])
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc

            supported, unsupported, unknown, rt_by_node = _collect_container_node_support(
                ctx,
                slurm_nodes=slurm_nodes,
                probe_live=probe_live,
                force_refresh=probe_live,
                probe_cold_unknown=not probe_live,
            )
            image_dirs = list(configured_dirs)
            images_by_path: dict[str, dict[str, Any]] = {}
            for n_name, rt in sorted(rt_by_node.items()):
                if not isinstance(rt, Mapping):
                    continue
                for d in rt.get("imageDirs") or ():
                    ds = str(d or "").strip()
                    if ds and ds not in image_dirs:
                        image_dirs.append(ds)
                for img in rt.get("localImages") or ():
                    if not isinstance(img, Mapping):
                        continue
                    p = str(img.get("path") or "").strip()
                    if not p:
                        continue
                    existing = images_by_path.get(p)
                    if existing is None:
                        images_by_path[p] = {
                            "name": str(img.get("name") or posixpath.basename(p)),
                            "path": p,
                            "sizeBytes": int(img.get("sizeBytes") or 0),
                            "mtime": int(img.get("mtime") or 0),
                            "nodes": [n_name],
                        }
                    else:
                        if n_name not in existing["nodes"]:
                            existing["nodes"].append(n_name)
                        if not existing["sizeBytes"] and img.get("sizeBytes"):
                            existing["sizeBytes"] = int(img["sizeBytes"])
                        if int(img.get("mtime") or 0) > existing["mtime"]:
                            existing["mtime"] = int(img["mtime"])

            # Also scan local existing configured dirs if readable on this host (fast, non-blocking).
            # Strictly scope shared/zone storage dir attribution to the Hub host's own zone(s), and
            # never overwrite an authoritative live per-node probe result that did not observe the file
            # (prevents cross-zone misattribution when e.g. zone-b mounts its own `/mnt/zone-shared`).
            store_nodes_by_id: dict[str, Mapping[str, Any]] = {}
            store_nodes_by_slurm: dict[str, Mapping[str, Any]] = {}
            slurm_nodes_by_name: dict[str, Mapping[str, Any]] = {}
            for raw_sn in slurm_nodes:
                if isinstance(raw_sn, Mapping):
                    sn_n = str(raw_sn.get("name") or "").strip()
                    if sn_n:
                        slurm_nodes_by_name[sn_n] = raw_sn
            for sn in ctx.store.list_nodes():
                if not isinstance(sn, Mapping):
                    continue
                sid = str(sn.get("id") or "").strip()
                ss = str(sn.get("slurmNode") or sid).strip()
                if sid:
                    store_nodes_by_id[sid] = sn
                if ss:
                    store_nodes_by_slurm[ss] = sn

            def _node_zone_for_attr(n_name: str) -> str:
                merged: dict[str, Any] = {}
                st_n = store_nodes_by_slurm.get(n_name) or store_nodes_by_id.get(n_name)
                if isinstance(st_n, Mapping):
                    merged.update(st_n)
                sl_n = slurm_nodes_by_name.get(n_name)
                if isinstance(sl_n, Mapping):
                    if not merged.get("partitions"):
                        merged["partitions"] = list(sl_n.get("partitions") or [])
                    if not merged.get("features"):
                        merged["features"] = list(sl_n.get("features") or [])
                return _extract_node_zone(merged)

            local_supported_nodes = [
                n for n in supported
                if _is_local_node_name(n, store_nodes_by_slurm.get(n) or store_nodes_by_id.get(n))
            ]
            local_zones: set[str] = set()
            for n in local_supported_nodes:
                z = _node_zone_for_attr(n)
                if z:
                    local_zones.add(z)
            if not local_zones:
                for sn in ctx.store.list_nodes():
                    if not isinstance(sn, Mapping):
                        continue
                    sn_name = str(sn.get("slurmNode") or sn.get("id") or "").strip()
                    if sn_name and _is_local_node_name(sn_name, sn):
                        z = _node_zone_for_attr(sn_name)
                        if z:
                            local_zones.add(z)

            now_attr_mono = time.monotonic()
            live_probed_nodes: set[str] = set()
            for n in supported:
                p_state, p_payload = _lookup_env_probe_cache_entry(ctx, n, now_attr_mono)
                if (
                    p_state in ("fresh", "stale")
                    and isinstance(p_payload, Mapping)
                    and isinstance(p_payload.get("containerRuntime"), Mapping)
                ):
                    live_probed_nodes.add(n)

            for d in configured_dirs:
                dp = Path(d)
                is_shared_dir = _is_shared_container_image_dir(ctx, d)
                if is_shared_dir:
                    attributed_nodes = []
                    for n in supported:
                        if n in local_supported_nodes:
                            attributed_nodes.append(n)
                            continue
                        if n in live_probed_nodes:
                            # Live per-node probe already reported the exact .sqsh files visible on `n`.
                            continue
                        n_zone = _node_zone_for_attr(n)
                        if local_zones:
                            if n_zone in local_zones:
                                attributed_nodes.append(n)
                        elif not n_zone:
                            attributed_nodes.append(n)
                else:
                    attributed_nodes = list(local_supported_nodes)
                try:
                    if not dp.is_dir() or dp.is_symlink():
                        continue
                    with os.scandir(dp) as it:
                        for ent in it:
                            if not ent.name.endswith(".sqsh"):
                                continue
                            try:
                                st = ent.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            if not stat.S_ISREG(st.st_mode):
                                continue
                            full_p = f"{d.rstrip('/')}/{ent.name}"
                            if full_p not in images_by_path:
                                images_by_path[full_p] = {
                                    "name": ent.name,
                                    "path": full_p,
                                    "sizeBytes": int(st.st_size),
                                    "mtime": int(st.st_mtime),
                                    "nodes": list(attributed_nodes),
                                }
                            else:
                                for attr_n in attributed_nodes:
                                    if attr_n not in images_by_path[full_p]["nodes"]:
                                        images_by_path[full_p]["nodes"].append(attr_n)
                except OSError:
                    continue

            local_images = sorted(images_by_path.values(), key=lambda x: (str(x["name"]).lower(), str(x["path"])))
            return {
                "ok": True,
                "available": len(supported) > 0,
                "engine": "enroot+pyxis",
                "supportedNodes": supported,
                "unsupportedNodes": unsupported,
                "unknownNodes": unknown,
                "imageDirs": image_dirs,
                "localImages": local_images,
                "presets": [dict(p) for p in CONTAINER_IMAGE_PRESETS],
            }

        def import_container_image(req: dict[str, Any]) -> dict[str, Any]:
            """POST /api/plugins/jobs/containers/import — Submit lightweight CPU Slurm job running atomic enroot import."""
            caller = _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = dict(req.get("body") if isinstance(req.get("body"), dict) else {})
            raw_image = body.get("image") or body.get("containerImage") or body.get("container_image")
            if not isinstance(raw_image, str) or not raw_image.strip():
                raise RouteError(400, "Missing required field 'image' (OCI image URI)", code="INVALID_CONTAINER_IMAGE")
            try:
                clean_image = validate_container_image(raw_image.strip())
                enroot_uri = normalize_enroot_import_uri(clean_image)
                req_name = body.get("name")
                if req_name is not None and not isinstance(req_name, str):
                    raise ValueError("name must be a string")
                filename = derive_sqsh_filename(clean_image, req_name)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_CONTAINER_IMAGE") from exc

            configured_dirs = _configured_container_image_dirs(ctx)
            raw_target_dir = body.get("targetDir") if "targetDir" in body else body.get("target_dir")
            if raw_target_dir is None or str(raw_target_dir).strip() == "":
                default_td = configured_dirs[0] if configured_dirs else DEFAULT_CONTAINER_IMAGE_DIRS[0]
                try:
                    target_dir = _validate_clean_posix_container_path(default_td, label="targetDir")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_TARGET_DIR") from exc
            else:
                if not isinstance(raw_target_dir, str):
                    raise RouteError(400, "targetDir must be a string", code="INVALID_TARGET_DIR")
                try:
                    norm_td = _validate_clean_posix_container_path(raw_target_dir, label="targetDir")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_TARGET_DIR") from exc
                if not any(_dir_is_same_or_inside(norm_td, allowed) for allowed in configured_dirs):
                    raise RouteError(
                        400,
                        f"targetDir ({norm_td}) must reside inside configured imageDirs ({', '.join(configured_dirs)})",
                        code="FORBIDDEN_TARGET_DIR",
                    )
                target_dir = norm_td

            _, hub_state_dirs, protected_files, _ = _collect_hub_log_guards(ctx, sched)
            output_path = f"{target_dir.rstrip('/')}/{filename}"
            if is_forbidden_container_host_path(
                output_path,
                hub_state_dirs=hub_state_dirs,
                protected_files=protected_files,
            ):
                raise RouteError(400, f"Refused forbidden output path: {output_path}", code="FORBIDDEN_TARGET_DIR")

            _, _, is_admin = caller_identity(caller)
            try:
                ignore_reservation = parse_strict_bool(
                    body.get("ignoreReservation") if "ignoreReservation" in body else body.get("ignore_reservation"),
                    "ignoreReservation",
                    default=False,
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_IMPORT_SPEC") from exc
            raw_project = body.get("project")
            import_project: str | None = None
            if raw_project is not None and str(raw_project).strip() != "":
                try:
                    import_project = validate_slurm_ident(str(raw_project).strip(), label="project")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_PROJECT") from exc

            raw_node = body.get("node")
            raw_partition = body.get("partition")
            target_partition: str | None = None
            if raw_partition is not None and str(raw_partition).strip() != "":
                try:
                    target_partition = validate_slurm_ident(str(raw_partition).strip(), label="partition")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_PARTITION") from exc

            try:
                slurm_nodes = list(sched.list_nodes() or [])
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc
            supported_nodes, unsupported_nodes, unknown_nodes, _ = _collect_container_node_support(
                ctx,
                slurm_nodes=slurm_nodes,
                probe_live=False,
            )
            slurm_node_map = {
                str(sn.get("name") or "").strip(): sn
                for sn in slurm_nodes
                if isinstance(sn, Mapping) and str(sn.get("name") or "").strip()
            }
            if raw_node is not None and str(raw_node).strip() != "":
                try:
                    target_node = validate_slurm_ident(str(raw_node).strip(), label="node")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_NODE") from exc
                if target_node not in slurm_node_map:
                    raise RouteError(404, f"Unknown Slurm node: {target_node}", code="NODE_NOT_FOUND")
                _validate_job_placement(
                    ctx,
                    sched,
                    partition=target_partition,
                    nodelist=[target_node],
                    project=import_project,
                    requires_container=True,
                    ignore_reservation=ignore_reservation,
                    is_admin=is_admin,
                    slurm_nodes=slurm_nodes,
                )
            else:
                candidates = [
                    n_name for n_name in supported_nodes
                    if n_name in slurm_node_map
                    and not (_slurm_node_state_tokens(slurm_node_map[n_name]) & _UNAVAILABLE_NODE_STATES)
                ]
                if not candidates:
                    # Fall back to online unknown-status bare-metal Linux nodes if not yet probed
                    candidates = [
                        n_name for n_name in unknown_nodes
                        if n_name in slurm_node_map
                        and not (_slurm_node_state_tokens(slurm_node_map[n_name]) & _UNAVAILABLE_NODE_STATES)
                    ]
                if target_partition:
                    filtered: list[str] = []
                    for n_name in candidates:
                        sn = slurm_node_map.get(n_name)
                        if sn is None:
                            continue
                        p_list, _ = _node_partitions_normalized(sn)
                        if target_partition in p_list:
                            filtered.append(n_name)
                    candidates = filtered
                if not candidates:
                    raise RouteError(
                        400,
                        "No Enroot+Pyxis container-capable node is available for image import",
                        code="NO_CONTAINER_CAPABLE_NODE",
                        details={"supportedNodes": supported_nodes, "unsupportedNodes": unsupported_nodes},
                    )
                allowed_candidates, _ = _enforce_node_reservations(
                    ctx,
                    project=import_project,
                    nodelist=[],
                    candidate_nodes=candidates,
                    exclude_nodes=[],
                    ignore_reservation=ignore_reservation,
                    is_admin=is_admin,
                    slurm_nodes=slurm_nodes,
                    partition=target_partition,
                )
                target_node = allowed_candidates[0]

            if target_partition is None:
                sn_target = slurm_node_map.get(target_node)
                if sn_target is not None:
                    node_parts, node_defaults = _node_partitions_normalized(sn_target)
                    if node_defaults:
                        target_partition = next(p for p in node_parts if p in node_defaults)
                    elif node_parts:
                        target_partition = node_parts[0]

            q_dir = shlex.quote(target_dir)
            q_out = shlex.quote(output_path)
            q_uri = shlex.quote(enroot_uri)
            q_tmpdir_tpl = shlex.quote(f"{target_dir.rstrip('/')}/.import-XXXXXX")
            q_fname = shlex.quote(filename)
            import_cmd = (
                f"set -eu; unset LD_PRELOAD; mkdir -p {q_dir}; "
                f'_tmpdir="$(mktemp -d {q_tmpdir_tpl})"; '
                'if [ -z "$_tmpdir" ] || [ -L "$_tmpdir" ]; then printf \'[rexp-container] ERROR: unsafe temp dir\\n\' >&2; exit 1; fi; '
                'chmod 0700 "$_tmpdir"; '
                'trap \'rm -rf "$_tmpdir"\' EXIT; '
                f'_tmp="${{_tmpdir}}/"{q_fname}; '
                'if [ -L "$_tmp" ]; then printf \'[rexp-container] ERROR: unsafe temp file\\n\' >&2; exit 1; fi; '
                f'enroot import -o "$_tmp" {q_uri}; '
                'if [ ! -f "$_tmp" ] || [ -L "$_tmp" ]; then printf \'[rexp-container] ERROR: imported artifact is not a regular file\\n\' >&2; exit 1; fi; '
                f'mv -f "$_tmp" {q_out}; '
                'rm -rf "$_tmpdir"; '
                'trap - EXIT; '
                f"printf '[rexp-container] imported %s\\n' {q_out}"
            )
            stem = re.sub(r"[^A-Za-z0-9._-]+", "-", filename[:-5]).strip(".-_")[:40] or "image"
            submit_body: dict[str, Any] = {
                "job_kind": "command",
                "name": f"enroot-import-{stem}"[:64],
                "command": import_cmd,
                "nodelist": [target_node],
                "partition": target_partition,
                "gpu_count": 0,
                "cpus": 4,
                "mem_mb": 8192,
                "time_limit": "01:00:00",
                "workdir": "/tmp",
            }
            _resolve_submission_user(ctx, sched, caller, submit_body)
            try:
                spec = SubmitJobSpec.from_dict(submit_body)
                result = sched.submit_job(spec)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_SPEC") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="SUBMIT_FAILED") from exc

            job_id = str(result.get("jobId") or "")
            details = result.get("details") if isinstance(result.get("details"), dict) else {}
            if job_id:
                ctx.store.save_job_meta(
                    job_id,
                    stdout=details.get("stdout"),
                    stderr=details.get("stderr"),
                    node=details.get("assignedNode") or target_node,
                    job_kind="command",
                    user=result.get("user") or spec.user,
                    workdir="/tmp",
                    meta={
                        "containerImport": {
                            "image": clean_image,
                            "enrootUri": enroot_uri,
                            "outputPath": output_path,
                            "node": target_node,
                        }
                    },
                )
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Submitted Enroot image import job {job_id} ({clean_image} -> {output_path})",
                meta={"jobId": job_id, "node": target_node, "image": clean_image, "outputPath": output_path},
            )
            _sync_slurm_overlay(ctx)
            get_job_wait_broker(ctx).invalidate_cache()
            invalidate_env_probe_cache(ctx)
            return {
                "ok": True,
                "jobId": job_id,
                "node": target_node,
                "image": clean_image,
                "enrootUri": enroot_uri,
                "outputPath": output_path,
                "state": result.get("state") or "queued",
                "nextAction": f"GET /api/plugins/jobs/{job_id}/logs" if job_id else "GET /api/plugins/jobs/list",
            }

        def delete_container_image(req: dict[str, Any]) -> dict[str, Any]:
            """DELETE /api/plugins/jobs/containers/images — Admin-only safe `.sqsh` deletion inside configured imageDirs."""
            _require_admin(req)
            q = req.get("query") or {}
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            raw_path = q.get("path") if q.get("path") is not None else body.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise RouteError(400, "Missing required parameter 'path'", code="INVALID_IMAGE_PATH")
            raw_node = q.get("node") if q.get("node") is not None else body.get("node")
            target_node: str | None = None
            if raw_node is not None and str(raw_node).strip() != "":
                try:
                    target_node = validate_slurm_ident(str(raw_node).strip(), label="node")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_NODE") from exc
            raw_path_s = raw_path.strip()
            if raw_path_s.endswith("/"):
                raise RouteError(
                    400,
                    f"Image path must be a clean absolute POSIX '.sqsh' path: {raw_path!r}",
                    code="INVALID_IMAGE_PATH",
                )
            try:
                norm_path = _validate_clean_posix_container_path(raw_path_s, label="path")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_IMAGE_PATH") from exc
            if not norm_path.endswith(".sqsh"):
                raise RouteError(
                    400,
                    f"Image path must be a clean absolute POSIX '.sqsh' path: {raw_path!r}",
                    code="INVALID_IMAGE_PATH",
                )
            configured_dirs = _configured_container_image_dirs(ctx)
            matching_roots = [
                root for root in configured_dirs
                if _dir_is_same_or_inside(norm_path, root) and norm_path != root
            ]
            if not matching_roots:
                raise RouteError(
                    400,
                    f"Refused to delete image outside configured imageDirs ({', '.join(configured_dirs)}): {raw_path_s}",
                    code="FORBIDDEN_IMAGE_PATH",
                )
            matched_root = max(matching_roots, key=len)
            rel_posix = posixpath.relpath(norm_path, matched_root)
            rel_parts = [seg for seg in rel_posix.split("/") if seg]
            if not rel_parts or any(seg in (".", "..") for seg in rel_parts) or not rel_parts[-1].endswith(".sqsh"):
                raise RouteError(
                    400,
                    f"Invalid relative container image path under {matched_root}: {raw_path!r}",
                    code="INVALID_IMAGE_PATH",
                )

            if target_node is not None:
                store_node = _find_store_node_for_slurm(ctx.store, target_node)
                if not _is_local_node_name(target_node, store_node):
                    if not (isinstance(store_node, Mapping) and store_node.get("ssh")):
                        raise RouteError(
                            400,
                            f"Remote node '{target_node}' has no SSH access configured for container image deletion",
                            code="REMOTE_SSH_UNAVAILABLE",
                        )
                    py_rm = (
                        "import errno, os, stat, sys; "
                        "root, rel = sys.argv[1], [s for s in sys.argv[2].split('/') if s]; "
                        "df = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW; "
                        "fd = -1\n"
                        "try:\n"
                        "    try:\n"
                        "        fd = os.open(root, df)\n"
                        "    except FileNotFoundError:\n"
                        "        sys.exit(42)\n"
                        "    except PermissionError:\n"
                        "        sys.exit(43)\n"
                        "    except OSError as e:\n"
                        "        sys.exit(44 if e.errno in (errno.ELOOP, errno.ENOTDIR) else 45)\n"
                        "    for seg in rel[:-1]:\n"
                        "        try:\n"
                        "            nfd = os.open(seg, df, dir_fd=fd)\n"
                        "        except FileNotFoundError:\n"
                        "            sys.exit(42)\n"
                        "        except PermissionError:\n"
                        "            sys.exit(43)\n"
                        "        except OSError as e:\n"
                        "            sys.exit(44 if e.errno in (errno.ELOOP, errno.ENOTDIR) else 45)\n"
                        "        os.close(fd); fd = nfd\n"
                        "    leaf = rel[-1]\n"
                        "    try:\n"
                        "        st = os.lstat(leaf, dir_fd=fd)\n"
                        "    except FileNotFoundError:\n"
                        "        sys.exit(42)\n"
                        "    except PermissionError:\n"
                        "        sys.exit(43)\n"
                        "    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):\n"
                        "        sys.exit(44)\n"
                        "    try:\n"
                        "        os.unlink(leaf, dir_fd=fd)\n"
                        "    except FileNotFoundError:\n"
                        "        sys.exit(42)\n"
                        "    except PermissionError:\n"
                        "        sys.exit(43)\n"
                        "finally:\n"
                        "    if fd >= 0:\n"
                        "        os.close(fd)\n"
                    )
                    rm_cmd = (
                        'IS_ROOT=$(id -u 2>/dev/null); '
                        'PY=; for c in /usr/bin/python3 /usr/local/bin/python3 /bin/python3 '
                        '/opt/conda/bin/python3 /usr/local/conda/bin/python3 /root/miniconda3/bin/python3 /opt/miniconda3/bin/python3; do '
                        'if [ -x "$c" ]; then '
                        'if [ "$IS_ROOT" = "0" ]; then PO=$(stat -Lc %u "$c" 2>/dev/null); if [ "$PO" != "0" ]; then continue; fi; fi; '
                        'PY=$c; break; fi; done; '
                        '[ -n "$PY" ] || exit 45; '
                        f'exec "$PY" -I -S -c {shlex.quote(py_rm)} {shlex.quote(matched_root)} {shlex.quote("/".join(rel_parts))}'
                    )
                    ssh_res = ctx.ssh_runner.exec(store_node["ssh"], rm_cmd, timeout_s=15.0)
                    if not ssh_res.get("ok"):
                        rc = int(ssh_res.get("returncode") or -1)
                        if rc == 42:
                            raise RouteError(404, f"Container image not found on {target_node}: {norm_path}", code="IMAGE_NOT_FOUND")
                        if rc == 43:
                            raise RouteError(403, f"Permission denied deleting image on {target_node}: {norm_path}", code="FORBIDDEN")
                        if rc == 44:
                            raise RouteError(400, f"Refused non-regular or symlinked image path on {target_node}: {norm_path}", code="SYMLINK_REFUSED")
                        err_txt = (ssh_res.get("stderr") or ssh_res.get("stdout") or f"rc={rc}").strip()
                        raise RouteError(500, f"Failed to delete image on {target_node}: {err_txt}", code="DELETE_FAILED")
                    invalidate_env_probe_cache(ctx, node_name=None if _is_shared_container_image_dir(ctx, matched_root) else target_node)
                    ctx.store.record_event(
                        level="info",
                        source="module:jobs",
                        message=f"Deleted container image {norm_path} on {target_node}",
                        meta={"path": norm_path, "node": target_node},
                    )
                    return {"ok": True, "path": norm_path, "node": target_node, "deleted": True}

            supports_dir_fd = getattr(os, "supports_dir_fd", set())
            o_directory = getattr(os, "O_DIRECTORY", 0)
            o_nofollow = getattr(os, "O_NOFOLLOW", 0)
            use_dir_fd = (
                bool(o_directory)
                and bool(o_nofollow)
                and os.open in supports_dir_fd
                and os.lstat in supports_dir_fd
                and os.unlink in supports_dir_fd
            )

            if use_dir_fd:
                dir_flags = os.O_RDONLY | o_directory | o_nofollow
                cur_fd = -1
                try:
                    try:
                        cur_fd = os.open(matched_root, dir_flags)
                    except FileNotFoundError as exc:
                        raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                    except PermissionError as exc:
                        raise RouteError(403, f"Permission denied opening image root: {matched_root}", code="FORBIDDEN") from exc
                    except OSError as exc:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                            raise RouteError(400, f"Refused symlinked image root: {matched_root}", code="SYMLINK_REFUSED") from exc
                        raise RouteError(500, f"Failed to open image root {matched_root}: {exc}", code="DELETE_FAILED") from exc

                    for seg in rel_parts[:-1]:
                        try:
                            next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
                        except FileNotFoundError as exc:
                            raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                        except PermissionError as exc:
                            raise RouteError(403, f"Permission denied traversing image directory: {norm_path}", code="FORBIDDEN") from exc
                        except OSError as exc:
                            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                                raise RouteError(
                                    400,
                                    f"Refused symlinked image directory segment: {seg}",
                                    code="SYMLINK_REFUSED",
                                ) from exc
                            raise RouteError(500, f"Failed to traverse image directory {norm_path}: {exc}", code="DELETE_FAILED") from exc
                        os.close(cur_fd)
                        cur_fd = next_fd

                    filename = rel_parts[-1]
                    try:
                        st = os.lstat(filename, dir_fd=cur_fd)
                    except FileNotFoundError as exc:
                        raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                    except PermissionError as exc:
                        raise RouteError(403, f"Permission denied inspecting image: {norm_path}", code="FORBIDDEN") from exc
                    except OSError as exc:
                        raise RouteError(500, f"Failed to inspect image {norm_path}: {exc}", code="DELETE_FAILED") from exc

                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                        raise RouteError(400, f"Refused non-regular or symlinked image path: {norm_path}", code="SYMLINK_REFUSED")

                    try:
                        os.unlink(filename, dir_fd=cur_fd)
                    except FileNotFoundError as exc:
                        raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                    except PermissionError as exc:
                        raise RouteError(403, f"Permission denied deleting image: {norm_path}", code="FORBIDDEN") from exc
                    except OSError as exc:
                        raise RouteError(500, f"Failed to delete image {norm_path}: {exc}", code="DELETE_FAILED") from exc
                finally:
                    if cur_fd >= 0:
                        try:
                            os.close(cur_fd)
                        except OSError:
                            pass
            else:
                # Non-dir_fd fallback (e.g. Windows dev/test environment)
                cur_p = Path(matched_root)
                if cur_p.is_symlink():
                    raise RouteError(400, f"Refused symlinked image root: {matched_root}", code="SYMLINK_REFUSED")
                for seg in rel_parts[:-1]:
                    cur_p = cur_p / seg
                    if cur_p.is_symlink():
                        raise RouteError(400, f"Refused symlinked image directory: {cur_p}", code="SYMLINK_REFUSED")
                p = cur_p / rel_parts[-1]
                try:
                    st = os.lstat(p)
                except FileNotFoundError as exc:
                    raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                except PermissionError as exc:
                    raise RouteError(403, f"Permission denied inspecting image: {norm_path}", code="FORBIDDEN") from exc
                except OSError as exc:
                    raise RouteError(500, f"Failed to inspect image {norm_path}: {exc}", code="DELETE_FAILED") from exc
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    raise RouteError(400, f"Refused non-regular or symlinked image path: {norm_path}", code="SYMLINK_REFUSED")
                try:
                    os.unlink(p)
                except FileNotFoundError as exc:
                    raise RouteError(404, f"Container image not found: {norm_path}", code="IMAGE_NOT_FOUND") from exc
                except PermissionError as exc:
                    raise RouteError(403, f"Permission denied deleting image: {norm_path}", code="FORBIDDEN") from exc
                except OSError as exc:
                    raise RouteError(500, f"Failed to delete image {norm_path}: {exc}", code="DELETE_FAILED") from exc

            invalidate_env_probe_cache(ctx)
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Deleted container image {norm_path}",
                meta={"path": norm_path, **({"node": target_node} if target_node else {})},
            )
            out_del: dict[str, Any] = {"ok": True, "path": norm_path, "deleted": True}
            if target_node:
                out_del["node"] = target_node
            return out_del

        router.get("/api/plugins/jobs/status", get_status)
        router.get("/api/plugins/jobs/nodes", get_nodes)
        router.get("/api/plugins/jobs/capabilities", get_capabilities)
        router.get("/api/plugins/jobs/containers", get_containers)
        router.post("/api/plugins/jobs/containers/import", import_container_image)
        router.delete("/api/plugins/jobs/containers/images", delete_container_image)
        router.get("/api/plugins/jobs/list", list_jobs)
        router.get("/api/plugins/jobs/history", list_history)
        router.get("/api/plugins/jobs/reservations", list_reservations)
        router.put("/api/plugins/jobs/reservations/:node", put_reservation)
        router.delete("/api/plugins/jobs/reservations/:node", delete_reservation)
        router.post("/api/plugins/jobs/stage", stage_files_or_archive)
        router.get("/api/plugins/jobs/stages", list_stages)
        router.get("/api/plugins/jobs/stages/:stageId", get_stage)
        router.delete("/api/plugins/jobs/stages/:stageId", delete_stage)
        router.get("/api/plugins/jobs/:jobId/logs", get_job_logs)
        router.post("/api/plugins/jobs/submit", submit_job)
        router.post("/api/plugins/jobs/wait", wait_jobs)
        router.post("/api/plugins/jobs/interactive", create_interactive)
        router.patch("/api/plugins/jobs/:jobId", update_job)
        router.post("/api/plugins/jobs/:jobId/cancel", cancel_job)
        router.delete("/api/plugins/jobs/:jobId", cancel_job)
        router.post("/api/plugins/jobs/:jobId/report", report_job_progress)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/drain", drain_gpu)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/resume", resume_gpu)
        router.post("/api/plugins/jobs/drain-guard/reconcile", reconcile_drain_guard)
