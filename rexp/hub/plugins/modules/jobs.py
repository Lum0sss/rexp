"""Module 3: Unified Slurm 26.11 Jobs, Logs, GPU/Precision Picker, and Single-GPU Drain/Resume API."""
from __future__ import annotations

import math
from pathlib import Path
import posixpath
import re
import socket
import threading
from typing import Any, Mapping
import weakref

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
    parse_min_free_vram_gb,
    parse_strict_bool,
    parse_strict_int,
    read_local_log_tail,
    validate_gpu_index,
    validate_job_id,
    validate_slurm_ident,
)
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.schedulers.drain_guard import (
    HARDWARE_FAULT_PREFIX,
    MANUAL_EXCLUDE_PREFIX,
    SingleGpuDrainGuard,
)
from rexp.hub.plugins.schedulers.slurm import (
    _UNAVAILABLE_NODE_STATES,
    _expand_slurm_path_tokens,
    build_interactive_session_info,
    resolve_default_slurm_log_dir,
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


def _require_admin(req: dict[str, Any]) -> None:
    user = _require_authenticated(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")


def _require_writer(req: dict[str, Any]) -> None:
    """Allow write actions for non-viewer authenticated callers (default `none` is admin)."""
    user = _require_authenticated(req)
    if getattr(user, "role", None) == "viewer":
        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")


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


def _allowed_log_roots(ctx: Any, sched: Any, *, extra_roots: Sequence[str] = ()) -> list[str]:
    log_dir = getattr(sched, "log_dir", None) or resolve_default_slurm_log_dir()
    extra: list[str] = list(getattr(sched, "extra_log_roots", None) or [])
    for item in extra_roots:
        clean = str(item or "").strip()
        if clean:
            extra.append(clean)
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


def _list_caller_bindings(ctx: Any, username: str) -> list[dict[str, Any]]:
    get_hub_store = getattr(ctx, "get_hub_store", None)
    if not callable(get_hub_store):
        return []
    hub_store = get_hub_store()
    if hub_store is None or not hasattr(hub_store, "list_user_node_bindings"):
        return []
    try:
        return list(hub_store.list_user_node_bindings(username=username) or [])
    except Exception:
        return []


def _resolve_submission_user(
    ctx: Any,
    sched: Any,
    caller: Any,
    body: dict[str, Any],
) -> None:
    """Resolve `body['user']` from caller identity and `user_node_bindings`."""
    if caller is None:
        return
    strategy = str(getattr(caller, "strategy", "none") or "none")
    auth_user = str(getattr(caller, "user_id", "") or "").strip()
    if strategy == "none" or not auth_user or auth_user == "local-admin":
        return

    submit_as_user = bool(getattr(sched, "submit_as_user", False))
    explicit_user = str(body.get("user") or "").strip()
    is_admin = getattr(caller, "role", None) == "admin"

    bindings = _list_caller_bindings(ctx, auth_user)
    by_node = {
        str(b.get("node_id") or "").strip(): str(b.get("server_username") or "").strip()
        for b in bindings
        if str(b.get("node_id") or "").strip() and str(b.get("server_username") or "").strip()
    }
    wildcard_user = by_node.get("*")

    raw_nodelist = body.get("nodelist")
    if isinstance(raw_nodelist, str):
        req_nodes = [n.strip() for n in raw_nodelist.split(",") if n.strip()]
    elif isinstance(raw_nodelist, (list, tuple)):
        req_nodes = [str(n).strip() for n in raw_nodelist if str(n).strip()]
    else:
        req_nodes = []

    resolved_os_user: str | None = None
    if req_nodes:
        matched: list[str] = []
        missing: list[str] = []
        for node in req_nodes:
            u = by_node.get(node) or wildcard_user
            if u:
                matched.append(u)
            else:
                missing.append(node)
        distinct = sorted(set(matched))
        if len(distinct) > 1:
            raise RouteError(
                400,
                f"Conflicting Linux account bindings for user '{auth_user}' across nodes {req_nodes}: {distinct}",
                code="AMBIGUOUS_NODE_BINDING",
            )
        if missing and submit_as_user and not (is_admin and explicit_user):
            raise RouteError(
                403,
                f"No Linux account binding configured for user '{auth_user}' on node(s): {', '.join(missing)}",
                code="NO_NODE_BINDING",
            )
        if distinct and not missing:
            resolved_os_user = distinct[0]
    else:
        distinct = sorted({u for u in by_node.values() if u})
        if len(distinct) == 1:
            resolved_os_user = distinct[0]
        elif len(distinct) > 1:
            if wildcard_user:
                resolved_os_user = wildcard_user
            elif submit_as_user and not (is_admin and explicit_user):
                raise RouteError(
                    400,
                    f"User '{auth_user}' has different Linux usernames across nodes; specify nodelist or unify bindings",
                    code="AMBIGUOUS_NODE_BINDING",
                )
        elif submit_as_user and not (is_admin and explicit_user):
            raise RouteError(
                403,
                f"No Linux account binding configured for user '{auth_user}'",
                code="NO_NODE_BINDING",
            )

    if submit_as_user and explicit_user and not is_admin:
        allowed_self = {auth_user}
        if resolved_os_user:
            allowed_self.add(resolved_os_user)
        if explicit_user not in allowed_self:
            raise RouteError(
                403,
                f"Non-admin caller '{auth_user}' cannot submit job as '{explicit_user}'",
                code="FORBIDDEN_USER_SPOOF",
            )

    target_user = explicit_user if (is_admin and explicit_user) else (resolved_os_user or explicit_user or auth_user)
    if submit_as_user and target_user.lower() == "root":
        raise RouteError(403, "Refused to submit Slurm job as root", code="FORBIDDEN_ROOT_USER")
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

    with _DRAIN_GUARD_CACHE_LOCK:
        cached = _DRAIN_GUARD_CACHE.get(store)
        if cached is not None and cached[0] is sched:
            guard = cached[1]
            if ssh_runner is not None:
                guard.ssh_runner = ssh_runner
            if eff_policy is not None or eff_overrides is not None:
                guard.set_external_threshold(eff_policy, eff_overrides)
            return guard
        guard = SingleGpuDrainGuard(
            sched,
            ssh_runner=ssh_runner,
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
) -> dict[str, Any]:
    """Run one SingleGpuDrainGuard sweep with persistent per-store debounce state."""
    guard = get_or_create_drain_guard(
        store,
        sched,
        ssh_runner=ssh_runner,
        external_threshold=external_threshold,
        external_threshold_overrides=external_threshold_overrides,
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

    def register_routes(self, router: Any, ctx: Any) -> None:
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
                return sched.read_job_logs(job_id, lines=lines, stream=stream)

            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")

            # Resolution order: 1) live squeue/scontrol -> 2) persisted job_meta -> 3) sacct -> 4) deterministic fallback
            live_detail = sched.get_job_detail(job_id) if hasattr(sched, "get_job_detail") else None
            stored_meta = ctx.store.get_job_meta(job_id)
            sacct_detail = None
            needs_sacct = (
                not live_detail
                and (
                    not stored_meta
                    or not stored_meta.get("node")
                    or not (stored_meta.get(stream) or stored_meta.get("stdout"))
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
            allowed_roots = _allowed_log_roots(ctx, sched, extra_roots=(meta_workdir,) if meta_workdir else ())
            store_node = _find_store_node_for_slurm(ctx.store, target_node)
            is_local = _is_local_node_name(target_node, store_node)

            # Remote-first ordering when target_node is explicitly non-local and SSH is configured
            if not is_local and store_node and store_node.get("ssh"):
                if not is_safe_remote_log_path(target_path, allowed_roots=allowed_roots):
                    raise RouteError(
                        403,
                        f"Refused to read log path outside allowed roots: {target_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                cmd = build_safe_remote_log_tail_cmd(target_path, lines, allowed_roots=allowed_roots)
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
                    and is_safe_local_log_path(target_path, allowed_roots=allowed_roots)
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

        def submit_job(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = dict(req.get("body") if isinstance(req.get("body"), dict) else {})
            # Contract 3: NEVER inject synthetic 'local-admin' when auth.strategy == 'none'!
            caller = req.get("user")
            _resolve_submission_user(ctx, sched, caller, body)
            try:
                spec = SubmitJobSpec.from_dict(body)
                allowed_roots = _allowed_log_roots(ctx, sched)
                if spec.output_path and not is_safe_local_log_path(spec.output_path, allowed_roots=allowed_roots):
                    raise RouteError(
                        400,
                        f"Refused outputPath outside allowed log roots: {spec.output_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                if spec.error_path and not is_safe_local_log_path(spec.error_path, allowed_roots=allowed_roots):
                    raise RouteError(
                        400,
                        f"Refused errorPath outside allowed log roots: {spec.error_path}",
                        code="FORBIDDEN_LOG_PATH",
                    )
                result = sched.submit_job(spec)
            except RouteError:
                raise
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

            meta = ctx.store.get_job_meta(job_id) or {}
            detail = sched.get_job_detail(job_id) if hasattr(sched, "get_job_detail") else None
            job_os_user = str((meta.get("user") or (detail or {}).get("user") or "")).strip() or None

            caller = req.get("user")
            if caller is not None and getattr(caller, "strategy", "none") != "none" and getattr(caller, "role", None) != "admin":
                auth_user = str(getattr(caller, "user_id", "") or "").strip()
                allowed_users = {auth_user}
                for b in _list_caller_bindings(ctx, auth_user):
                    su = str(b.get("server_username") or "").strip()
                    if su:
                        allowed_users.add(su)
                if job_os_user and job_os_user not in allowed_users:
                    raise RouteError(403, f"Job {job_id} belongs to another user", code="FORBIDDEN")

            try:
                try:
                    result = sched.cancel_job(job_id, user=job_os_user)
                except TypeError:
                    result = sched.cancel_job(job_id)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="JOB_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(503, str(exc), code="CANCEL_FAILED") from exc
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
            ext_policy = parse_external_threshold_policy(jobs_cfg)
            ext_overrides = extract_external_threshold_overrides(jobs_cfg)
            res = run_drain_guard_reconcile(
                ctx.store,
                sched,
                ssh_runner=ctx.ssh_runner,
                require_fresh=True,
                max_stale_ms=30_000,
                exempt_pids_by_node=exempt_pids,
                external_threshold=ext_policy,
                external_threshold_overrides=ext_overrides,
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
        router.get("/api/plugins/jobs/:jobId/logs", get_job_logs)
        router.post("/api/plugins/jobs/submit", submit_job)
        router.post("/api/plugins/jobs/interactive", create_interactive)
        router.post("/api/plugins/jobs/:jobId/cancel", cancel_job)
        router.delete("/api/plugins/jobs/:jobId", cancel_job)
        router.post("/api/plugins/jobs/:jobId/report", report_job_progress)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/drain", drain_gpu)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/resume", resume_gpu)
        router.post("/api/plugins/jobs/drain-guard/reconcile", reconcile_drain_guard)
