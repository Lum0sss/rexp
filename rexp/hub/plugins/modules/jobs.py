"""Module 3: Unified Slurm 26.11 Jobs, Logs, GPU/Precision Picker, and Single-GPU Drain/Resume API."""
from __future__ import annotations

import base64
import binascii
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
import shutil
import socket
import tempfile
import threading
from typing import Any, Mapping, Sequence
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
    is_safe_local_log_path,
    is_safe_remote_log_path,
    ok_envelope,
    parse_external_threshold_policy,
    parse_finite_float,
    parse_min_free_vram_gb,
    parse_strict_bool,
    parse_strict_int,
    read_local_log_tail,
    validate_gpu_index,
    validate_job_id,
    validate_slurm_ident,
)
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ownership import (
    caller_identity,
    is_auth_enforced_non_admin,
    list_caller_node_bindings,
)
from rexp.hub.plugins.modules.account_bindings import _HUB_PROTECTED_USERS
from rexp.hub.plugins.schedulers.drain_guard import (
    HARDWARE_FAULT_PREFIX,
    MANUAL_EXCLUDE_PREFIX,
    SingleGpuDrainGuard,
)
from rexp.hub.plugins.schedulers.slurm import (
    _UNAVAILABLE_NODE_STATES,
    _dir_is_same_or_inside,
    _expand_slurm_path_tokens,
    _normalize_dir_for_compare,
    build_interactive_session_info,
    collect_hub_protected_dirs,
    is_hub_sensitive_log_path,
    is_safe_default_workdir_log_root,
    resolve_default_slurm_log_dir,
    resolve_local_os_user,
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


def _merge_job_reports_and_meta(
    jobs: list[dict[str, Any]],
    reports: dict[str, dict[str, Any]],
    meta_map: dict[str, dict[str, Any]],
    *,
    include_interactive: bool = False,
) -> list[dict[str, Any]]:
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

        if include_interactive:
            is_interactive = (
                str(j.get("comment") or "").strip() == "rexp:interactive"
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
    # (NEVER emit an unconfigured hardcoded `http://127.0.0.1:8765`!)
    if not urls:
        stage_srv = get_stage_download_server(ctx)
        if stage_srv is not None and is_local_hub_only:
            _add(stage_srv.base_url)
        elif rt_port is not None and (is_local_hub_only or rt_host in ("", "127.0.0.1", "localhost", "::1")):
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


def _is_auto_generated_workdir_log(
    target_path: str,
    *,
    job_id: str,
    meta_workdir: str,
    hub_protected_dirs: Sequence[str],
) -> str | None:
    """Return normalized `meta_workdir` iff `target_path` is the exact auto-generated `rexp-slurm-<jobId>.(out|err)` inside a safe workdir."""
    if not meta_workdir:
        return None
    if not is_safe_default_workdir_log_root(meta_workdir, hub_protected_dirs=hub_protected_dirs):
        return None
    clean_wd = _normalize_dir_for_compare(meta_workdir)
    norm_t = _normalize_dir_for_compare(target_path)
    if not clean_wd or not norm_t:
        return None
    expected = (
        f"{clean_wd.rstrip('/')}/rexp-slurm-{job_id}.out",
        f"{clean_wd.rstrip('/')}/rexp-slurm-{job_id}.err",
    )
    if norm_t in expected:
        return clean_wd
    return None


def _list_caller_bindings(ctx: Any, username: str) -> list[dict[str, Any]]:
    return list_caller_node_bindings(ctx, username)


def _verify_slurm_job_ownership(
    ctx: Any,
    sched: Any,
    caller: Any,
    job_id: str,
    *,
    meta: Mapping[str, Any] | None = None,
    detail: Mapping[str, Any] | None = None,
    require_cancel_user: bool = False,
) -> tuple[str | None, Mapping[str, Any] | None]:
    """Fail-closed Slurm job ownership check shared by `cancel_job`, `report_job_progress`, and workdir `get_job_logs`."""
    eff_meta = meta if meta is not None else (ctx.store.get_job_meta(job_id) or {})
    if detail is not None:
        eff_detail: Mapping[str, Any] | None = detail
    elif sched is not None and hasattr(sched, "get_job_detail") and (not hasattr(sched, "is_available") or sched.is_available()):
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

    # Read nodelist with the exact same alias priority as SubmitJobSpec.from_dict
    raw_nodelist: Any = None
    for key in ("nodelist", "nodeList", "nodes"):
        if key in body and body[key] is not None:
            raw_nodelist = body[key]
            break
    if raw_nodelist is None or raw_nodelist == "":
        req_nodes: list[str] = []
    elif isinstance(raw_nodelist, str):
        req_nodes = [n.strip() for n in raw_nodelist.split(",") if n.strip()]
    elif isinstance(raw_nodelist, (list, tuple, set)):
        req_nodes = [str(n).strip() for n in raw_nodelist if str(n).strip()]
    else:
        raise RouteError(
            400,
            f"Expected string or list of strings for nodelist, got {type(raw_nodelist).__name__}",
            code="INVALID_JOB_SPEC",
        )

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


def _find_store_node_for_slurm(store: Any, slurm_node: str | None) -> dict[str, Any] | None:
    if not slurm_node:
        return None
    target = str(slurm_node)
    candidates: list[dict[str, Any]] = []
    direct = store.get_node(target)
    if direct:
        candidates.append(direct)
    for n in store.list_nodes():
        if str(n.get("slurmNode") or "") == target and n is not direct:
            candidates.append(n)
    for n in candidates:
        if bool(n.get("ssh")):
            return n
    return candidates[0] if candidates else None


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
            return guard
        guard = SingleGpuDrainGuard(
            sched,
            ssh_runner=ssh_runner,
            busy_mem_mib=eff_busy_mem,
            busy_sm_pct=eff_busy_sm,
            busy_mem_pct=eff_busy_mem_pct,
            external_threshold=eff_policy,
            external_threshold_overrides=eff_overrides,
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
    )
    return guard.reconcile_all(
        store,
        require_fresh=require_fresh,
        max_stale_ms=max_stale_ms,
        now_ms=now_ms,
        exempt_pids_by_node=exempt_pids_by_node,
    )


class JobsModulePlugin:
    id = "jobs"
    name = "Slurm Jobs & Single-GPU Scheduling"
    version = "0.2.0"
    description = "统一 Slurm 26.11 作业提交、作业日志查看、按机器/卡型/精度(fp16/bf16/fp8/nvlink)选卡与单卡手动排除/恢复。"

    def __init__(self) -> None:
        self._bound_host: Any = None

    def start(self, ctx: Any) -> None:
        host_ref, _ = _extract_host_and_registry(ctx)
        if host_ref is not None:
            self._bound_host = host_ref
        ensure_stage_download_server(ctx)

    def stop(self) -> None:
        close_stage_download_server_for_host(self._bound_host)
        close_stage_store_for_host(self._bound_host)

    def register_routes(self, router: Any, ctx: Any) -> None:
        host_ref, _ = _extract_host_and_registry(ctx)
        if host_ref is not None:
            self._bound_host = host_ref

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
            try:
                min_free_gb = parse_min_free_vram_gb(req.get("query"))
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_MIN_FREE_VRAM") from exc

            sched = ctx.get_scheduler()
            try:
                nodes = sched.list_nodes() if (sched and sched.is_available()) else []
            except Exception as exc:
                raise RouteError(503, f"Slurm list_nodes failed: {exc}", code="SCHEDULER_ERROR") from exc

            snapshot = ctx.store.build_snapshot()
            store_by_slurm: dict[str, dict[str, Any]] = {}
            store_by_id: dict[str, dict[str, Any]] = {}
            for sn in snapshot.get("nodes") or []:
                sid = str(sn.get("id") or "")
                if sid:
                    store_by_id[sid] = sn
                sname_key = str(sn.get("slurmNode") or "").strip()
                if sname_key:
                    store_by_slurm[sname_key] = sn

            min_free_mib = (min_free_gb * 1024.0) if (min_free_gb is not None and min_free_gb > 0.0) else 0.0
            partitions: set[str] = set()
            gpu_types: dict[str, int] = {}
            avail_gpu_types: dict[str, int] = {}
            all_features: set[str] = set()
            out_nodes: list[dict[str, Any]] = []
            excluded_by_free_vram: list[dict[str, Any]] = []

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
                                "reason": "no_live_telemetry",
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

                out_nodes.append(
                    {
                        "name": n_name,
                        "partitions": n.get("partitions") or [],
                        "state": n.get("state") or [],
                        "features": n.get("features") or [],
                        "gpuTypes": clean_types,
                        "availableGpuTypes": clean_avail,
                        "gpusTotal": clean_total,
                        "availableGpus": clean_avail_total,
                        "drainedGpus": raw_drained,
                        "telemetryAvailable": telemetry_avail,
                        "maxFreeVramMiB": max_free_mib,
                        "freeVramGpus": free_vram_gpus,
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
                "jobs": _merge_job_reports_and_meta(raw_jobs, reports, meta_map, include_interactive=True),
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

            meta_workdir = str((stored_meta or {}).get("workdir") or "").strip()
            allowed_roots = _allowed_log_roots(ctx, sched)
            protected_dirs, hub_state_dirs, protected_files, explicit_admin_roots = _collect_hub_log_guards(ctx, sched)
            store_node = _find_store_node_for_slurm(ctx.store, target_node)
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
                    )
                    if not safe_wd or not is_safe_remote_log_path(target_path, allowed_roots=[safe_wd]):
                        raise RouteError(
                            403,
                            f"Refused to read log path outside allowed roots: {target_path}",
                            code="FORBIDDEN_LOG_PATH",
                        )
                    effective_remote_roots = [safe_wd]
                cmd = build_safe_remote_log_tail_cmd(target_path, lines, allowed_roots=effective_remote_roots)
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
                if res.get("returncode") == 44:
                    raise RouteError(
                        403,
                        f"Refused to read unsafe remote log path on {target_node}: {target_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                # Shared filesystem fallback only if local path is safe, NOT under node-local /tmp, and present
                if (
                    not _is_under_tmp(target_path)
                    and is_safe_local_log_path(target_path, allowed_roots=effective_remote_roots)
                    and Path(target_path).is_file()
                ):
                    try:
                        content, count, truncated = read_local_log_tail(target_path, lines)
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
                    except OSError:
                        pass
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

            if not is_local and _is_under_tmp(target_path):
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

            if not is_safe_local_log_path(target_path, allowed_roots=allowed_roots):
                safe_wd = _is_auto_generated_workdir_log(
                    target_path,
                    job_id=job_id,
                    meta_workdir=meta_workdir,
                    hub_protected_dirs=protected_dirs,
                )
                if not safe_wd or not is_safe_local_log_path(target_path, allowed_roots=[safe_wd]):
                    raise RouteError(
                        403,
                        f"Refused to read log path outside allowed roots: {target_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )

            p_local = Path(target_path)
            if p_local.is_file():
                try:
                    content, count, truncated = read_local_log_tail(target_path, lines)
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
                    label = str(headers.get("x-rexp-stage-label") or "").strip()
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
                        nodelist=spec.nodelist,
                    )
                    spec.stage_id = effective_stage_id
                    spec.command = build_staged_job_command(
                        user_command=spec.command,
                        stage_id=effective_stage_id,
                        stage_target_dir=spec.stage_target_dir,
                    )
                    spec.extra_env["REXP_STAGE_URLS"] = " ".join(stage_urls)
                    spec.extra_env["REXP_STAGE_TOKEN"] = stage_token
                    spec.extra_env["REXP_STAGE_SHA256"] = effective_stage_id
                    jobs_cfg = _jobs_module_config(ctx)
                    host_obj, _ = _extract_host_and_registry(ctx)
                    insecure_tls = parse_strict_bool(
                        jobs_cfg.get("stageInsecureTls", jobs_cfg.get("stage_insecure_tls")),
                        "stageInsecureTls",
                        default=False,
                    ) or bool(getattr(host_obj, "runtime_insecure_tls", False))
                    if insecure_tls:
                        spec.extra_env["REXP_STAGE_INSECURE_TLS"] = "1"

                try:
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
            if job_id:
                ctx.store.save_job_meta(
                    job_id,
                    stdout=details.get("stdout"),
                    stderr=details.get("stderr"),
                    node=details.get("assignedNode") or result.get("node"),
                    job_kind=spec.job_kind,
                    user=result.get("user") or spec.user,
                    workdir=spec.workdir,
                )

            # Redact extraEnv values so secrets NEVER enter SQLite `events` or SSE streams!
            safe_spec = spec.to_dict()
            if safe_spec.get("extraEnv"):
                safe_spec["extraEnvKeys"] = sorted(safe_spec["extraEnv"].keys())
            safe_spec.pop("extraEnv", None)
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Submitted {spec.job_kind} job {job_id} ({spec.name})",
                meta={"spec": safe_spec},
            )
            _sync_slurm_overlay(ctx)
            return result

        def create_interactive(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            body = dict(req.get("body") or {})
            body["job_kind"] = "interactive"
            req_copy = {**req, "body": body}
            return submit_job(req_copy)

        def cancel_job(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            cancel_user, detail = _verify_slurm_job_ownership(
                ctx,
                sched,
                req.get("user"),
                job_id,
                require_cancel_user=True,
            )

            try:
                try:
                    result = sched.cancel_job(job_id, user=cancel_user, detail=detail)
                except TypeError:
                    try:
                        result = sched.cancel_job(job_id, user=cancel_user)
                    except TypeError:
                        result = sched.cancel_job(job_id)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="JOB_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="CANCEL_FAILED") from exc
            try:
                host_obj, _ = _extract_host_and_registry(ctx)
                with _STAGE_STORES_LOCK:
                    cached_st = _STAGE_STORES_BY_HOST.get(host_obj) if host_obj is not None else None
                if cached_st is not None:
                    cached_st[1].unpin_job(job_id)
            except Exception:
                pass
            ctx.store.record_event(level="info", source="module:jobs", message=f"Cancelled Slurm job {job_id}")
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
                _check_slurm_node_registered_for_gpu_op(slurm_node, slurm_nodes)
                raw_reason = str(body.get("reason") or "operator_excluded").strip()
                kind = str(body.get("kind") or "manual").strip().lower()
                low_reason = raw_reason.lower()
                if low_reason.startswith((MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)):
                    reason = raw_reason
                elif kind == "hardware_fault":
                    reason = f"{HARDWARE_FAULT_PREFIX}{raw_reason}"
                else:
                    reason = f"{MANUAL_EXCLUDE_PREFIX}{raw_reason}"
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

        router.get("/api/plugins/jobs/status", get_status)
        router.get("/api/plugins/jobs/nodes", get_nodes)
        router.get("/api/plugins/jobs/capabilities", get_capabilities)
        router.get("/api/plugins/jobs/list", list_jobs)
        router.get("/api/plugins/jobs/history", list_history)
        router.post("/api/plugins/jobs/stage", stage_files_or_archive)
        router.get("/api/plugins/jobs/stages", list_stages)
        router.get("/api/plugins/jobs/stages/:stageId", get_stage)
        router.delete("/api/plugins/jobs/stages/:stageId", delete_stage)
        router.get("/api/plugins/jobs/:jobId/logs", get_job_logs)
        router.post("/api/plugins/jobs/submit", submit_job)
        router.post("/api/plugins/jobs/interactive", create_interactive)
        router.post("/api/plugins/jobs/:jobId/cancel", cancel_job)
        router.delete("/api/plugins/jobs/:jobId", cancel_job)
        router.post("/api/plugins/jobs/:jobId/report", report_job_progress)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/drain", drain_gpu)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/resume", resume_gpu)
        router.post("/api/plugins/jobs/drain-guard/reconcile", reconcile_drain_guard)
