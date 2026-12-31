"""Module 7: Event-Driven Transparent GPU Borrowing & Preemption REST API (`/api/preemption/*`)."""
from __future__ import annotations

import re
from typing import Any, Mapping

from rexp.hub.kernel.contracts import ok_envelope, parse_strict_int
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ownership import (
    allowed_owner_usernames,
    caller_identity,
    list_caller_node_bindings,
    resolve_bound_server_usernames,
    resolve_node_aliases,
    resolve_preferred_bound_username,
)
from rexp.hub.store import (
    FORBIDDEN_SYSTEM_SERVER_USERNAMES,
    AccountBindingError,
    validate_non_system_uid,
    validate_posix_username,
)


def _require_authenticated(req: dict[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Authentication required", code="UNAUTHORIZED")
    return user


def _require_writer(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", "viewer") == "viewer":
        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")
    return user


def _require_admin(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", "viewer") != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")
    return user


def _require_preemption(ctx: Any) -> Any:
    hook = ctx.get_preemption() if hasattr(ctx, "get_preemption") else None
    if hook is None:
        raise RouteError(503, "No preemption plugin is active", code="PREEMPTION_UNAVAILABLE")
    return hook


def _map_preempt_error(exc: Exception, *, default_permission_code: str = "FORBIDDEN") -> RouteError:
    if isinstance(exc, RouteError):
        return exc
    if isinstance(exc, PermissionError):
        msg = str(exc)
        low = msg.lower()
        is_log_path_err = (
            default_permission_code == "FORBIDDEN_LOG_PATH"
            or "logpath" in low
            or "log file" in low
            or "outside allowed" in low
        )
        code = "FORBIDDEN_LOG_PATH" if is_log_path_err else "FORBIDDEN"
        return RouteError(403, msg, code=code)
    if isinstance(exc, KeyError):
        return RouteError(404, str(exc.args[0] if exc.args else exc), code="NOT_FOUND")
    if (
        exc.__class__.__name__ == "GpuDisabledError"
        or "gpu_disabled" in str(exc).lower()
        or (isinstance(exc, ValueError) and "external_process:" in str(exc).lower())
    ):
        msg = str(exc)
        disabled_reason = getattr(exc, "disabled_reason", None)
        if not disabled_reason or str(disabled_reason).strip() == "disabled":
            m = re.search(r"(external_process:[^\s)]+|excluded_by_config)", msg)
            if m:
                disabled_reason = m.group(1)
        details: dict[str, Any] = {}
        if disabled_reason:
            details["disabledReason"] = str(disabled_reason)
        gpu_idx = getattr(exc, "gpu_index", None)
        if gpu_idx is None:
            m_gpu = re.search(r"\bGPU\s+(\d+)\b", msg)
            if m_gpu:
                gpu_idx = int(m_gpu.group(1))
        if gpu_idx is not None:
            details["gpuIndex"] = int(gpu_idx)
        return RouteError(409, msg, code="GPU_DISABLED", details=details or None)
    if isinstance(exc, ValueError):
        return RouteError(400, str(exc), code="INVALID_PREEMPTION_ARGS")
    if exc.__class__.__name__ == "OwnerRestoreFailedError" or "owner_restore_failed" in str(exc).lower():
        return RouteError(503, str(exc), code="OWNER_RESTORE_FAILED")
    return RouteError(503, str(exc), code="PREEMPTION_UNAVAILABLE")


def _is_submit_as_user_active(ctx: Any) -> bool:
    """Return True when Slurm `submitAsUser` is active on this Hub."""
    get_sched = getattr(ctx, "get_scheduler", None)
    if callable(get_sched):
        try:
            sched = get_sched()
            if sched is not None and bool(getattr(sched, "submit_as_user", False)):
                return True
        except Exception:
            pass
    registry = getattr(ctx, "registry", None)
    if registry is not None and hasattr(registry, "get_plugin_config"):
        try:
            slurm_cfg = registry.get_plugin_config("schedulers", "slurm") or {}
            if bool(slurm_cfg.get("submitAsUser") or slurm_cfg.get("submit_as_user")):
                return True
        except Exception:
            pass
    return False


def _is_bindings_enforced(ctx: Any, caller_bindings: list[dict[str, Any]]) -> bool:
    """Return True when submitAsUser or any account bindings are active on this Hub."""
    if caller_bindings or _is_submit_as_user_active(ctx):
        return True
    get_hub_store = getattr(ctx, "get_hub_store", None)
    if callable(get_hub_store):
        try:
            hub_store = get_hub_store()
            if hub_store is not None and hasattr(hub_store, "list_user_node_bindings"):
                if hub_store.list_user_node_bindings():
                    return True
        except Exception:
            pass
    return False


def _match_node_binding_row(
    ctx: Any,
    bindings: list[dict[str, Any]],
    node_name: str | None,
) -> dict[str, Any] | None:
    """Return exact/alias-matched binding row for `node_name`, falling back to `*` wildcard."""
    if not bindings:
        return None
    node_aliases = resolve_node_aliases(ctx, node_name) if node_name else set()
    wildcard_row: dict[str, Any] | None = None
    for row in bindings:
        b_node = str(row.get("node_id") or "").strip()
        b_srv = str(row.get("server_username") or "").strip()
        if not b_srv:
            continue
        if node_aliases and b_node in node_aliases:
            return row
        if b_node == "*":
            wildcard_row = row
    if not node_aliases:
        return bindings[0]
    return wildcard_row


def _pick_effective_target_node(
    ctx: Any,
    hook: Any,
    requested_node: str | None,
    requested_gpu: int | None,
) -> str | None:
    """Determine the concrete target node BEFORE resolving per-node account bindings."""
    if requested_node:
        return requested_node
    pick_fn = getattr(hook, "_pick_target_node", None)
    if callable(pick_fn):
        try:
            picked = pick_fn(ctx, None, requested_gpu)
            if isinstance(picked, tuple) and picked and isinstance(picked[0], Mapping):
                nid = str(picked[0].get("id") or "").strip()
                if nid:
                    return nid
        except Exception:
            return None
    if hasattr(hook, "get_cluster_status"):
        try:
            status = hook.get_cluster_status(ctx)
        except Exception:
            status = None
        if isinstance(status, Mapping):
            nodes = status.get("nodes") or ()
            for nst in nodes:
                if not isinstance(nst, Mapping) or not nst.get("available"):
                    continue
                for g in nst.get("gpus") or ():
                    if not isinstance(g, Mapping) or not g.get("eligible"):
                        continue
                    if requested_gpu is not None and int(g.get("index", -1)) != requested_gpu:
                        continue
                    if str(g.get("state") or "") == "IDLE_FREE":
                        nid = str(nst.get("nodeId") or "").strip()
                        if nid:
                            return nid
            for nst in nodes:
                if isinstance(nst, Mapping) and nst.get("available"):
                    nid = str(nst.get("nodeId") or "").strip()
                    if nid:
                        return nid
    return None


def _validate_binding_account(binding_row: Mapping[str, Any], *, caller_id: str) -> str:
    """Validate bound server_username (non-system) and optional UID (>= 1000, non-nobody, <= UID_MAX)."""
    raw_srv = str(binding_row.get("server_username") or "").strip()
    try:
        clean_srv = validate_posix_username(raw_srv, label="serverUsername", forbid_system=True)
    except AccountBindingError as exc:
        raise RouteError(exc.status, str(exc), code=exc.code) from exc
    raw_uid = binding_row.get("uid")
    if raw_uid is not None:
        try:
            validate_non_system_uid(raw_uid, allow_string=False)
        except AccountBindingError as exc:
            raise RouteError(
                403,
                f"Binding for user '{caller_id}' references invalid or system UID {raw_uid}: {exc}",
                code="FORBIDDEN_HUB_UID_CONFLICT",
            ) from exc
    return clean_srv


class PreemptionModulePlugin:
    id = "preemption"
    name = "Event-Driven Transparent GPU Borrowing"
    version = "0.3.0"
    description = "事件触发式单卡透明借还 REST 接口（查询借卡状态、提交/取消可冻结借卡任务、读取借卡日志、管理员强制回收）。"

    def register_routes(self, router: Any, ctx: Any) -> None:
        def _verify_borrow_job_access(
            hook: Any,
            user: Any,
            borrow_id: str,
            node: str | None,
            *,
            action_desc: str,
        ) -> str | None:
            caller_id, _, is_admin = caller_identity(user)
            if is_admin:
                return node
            if not caller_id:
                raise RouteError(401, "Authentication required", code="UNAUTHORIZED")
            if not hasattr(hook, "get_cluster_status"):
                raise RouteError(
                    403,
                    f"Cannot verify ownership of borrow job {borrow_id}",
                    code="FORBIDDEN",
                )
            try:
                try:
                    status = hook.get_cluster_status(ctx, force_refresh=True)
                except TypeError:
                    status = hook.get_cluster_status(ctx)
            except Exception as exc:
                raise _map_preempt_error(exc) from exc

            req_node_aliases = resolve_node_aliases(ctx, node) if node else set()
            jobs_list = status.get("borrowJobs") if isinstance(status, Mapping) else []
            target_job: Mapping[str, Any] | None = None
            for bj in jobs_list or ():
                if not isinstance(bj, Mapping):
                    continue
                if str(bj.get("borrowId") or "") != borrow_id:
                    continue
                bj_node = str(bj.get("node") or "").strip()
                if req_node_aliases and bj_node not in req_node_aliases:
                    bj_aliases = resolve_node_aliases(ctx, bj_node)
                    if not (req_node_aliases & bj_aliases):
                        continue
                target_job = bj
                break

            if target_job is None:
                nodes_list = status.get("nodes") if isinstance(status, Mapping) else []
                any_unavailable = any(
                    isinstance(n, Mapping) and not n.get("available")
                    for n in (nodes_list or ())
                )
                if any_unavailable:
                    raise RouteError(
                        403,
                        f"Cannot verify ownership of borrow job {borrow_id}",
                        code="FORBIDDEN",
                    )
                raise RouteError(404, f"Borrow job not found: {borrow_id}", code="NOT_FOUND")

            job_owner = str(target_job.get("user") or "").strip()
            job_node = str(target_job.get("node") or "").strip() or node
            caller_bindings = list_caller_node_bindings(ctx, caller_id)
            if caller_bindings or _is_submit_as_user_active(ctx):
                # When account bindings are configured for the caller (or submitAsUser is enabled),
                # NEVER mix Hub login username with bound POSIX usernames!
                allowed_owners = set(resolve_bound_server_usernames(ctx, caller_id, node_name=job_node))
            else:
                allowed_owners = allowed_owner_usernames(
                    ctx,
                    caller_id,
                    node_name=job_node,
                    include_caller_id=True,
                )
            if not job_owner or job_owner not in allowed_owners:
                raise RouteError(
                    403,
                    f"Only an admin or the owner of borrow job {borrow_id} can {action_desc}",
                    code="FORBIDDEN",
                )
            return job_node

        def get_status(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            hook = ctx.get_preemption() if hasattr(ctx, "get_preemption") else None
            if hook is None:
                return ok_envelope(
                    data={
                        "enabled": False,
                        "nodes": [],
                        "borrowJobs": [],
                        "recentEvents": [],
                    }
                )
            try:
                data = hook.get_cluster_status(ctx)
            except Exception as exc:
                raise _map_preempt_error(exc) from exc
            return ok_envelope(data=data)

        def submit_borrow(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            hook = _require_preemption(ctx)
            body = req.get("body")
            if not isinstance(body, dict):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")
            submit_body = dict(body)
            caller_id, strategy, is_admin = caller_identity(user)
            target_node = str(submit_body.get("node") or "").strip() or None
            raw_gpu = submit_body.get("gpuIndex", submit_body.get("gpu_index"))
            req_gpu: int | None = None
            if raw_gpu is not None and raw_gpu != "":
                try:
                    req_gpu = parse_strict_int(raw_gpu, "gpuIndex")
                except ValueError as exc:
                    raise RouteError(400, str(exc), code="INVALID_PREEMPTION_ARGS") from exc

            username: str
            if strategy == "none":
                username = caller_id or str(getattr(user, "name", "") or "rexp")
            elif is_admin:
                if not caller_id:
                    raise RouteError(401, "Authentication required", code="UNAUTHORIZED")
                effective_node = target_node or _pick_effective_target_node(ctx, hook, None, req_gpu)
                bound_user = resolve_preferred_bound_username(ctx, caller_id, node_name=effective_node)
                username = bound_user or caller_id
                if effective_node and not target_node:
                    submit_body["node"] = effective_node
            else:
                if not caller_id:
                    raise RouteError(401, "Authentication required", code="UNAUTHORIZED")
                caller_bindings = list_caller_node_bindings(ctx, caller_id)
                bindings_enforced = _is_bindings_enforced(ctx, caller_bindings)
                if target_node is None and caller_bindings:
                    distinct_servers = sorted(
                        {
                            str(b.get("server_username") or "").strip()
                            for b in caller_bindings
                            if str(b.get("server_username") or "").strip()
                        }
                    )
                    if len(distinct_servers) > 1:
                        raise RouteError(
                            400,
                            f"User '{caller_id}' has multiple distinct Linux account bindings across nodes; specify 'node' explicitly",
                            code="NODE_REQUIRED",
                        )
                effective_node = _pick_effective_target_node(ctx, hook, target_node, req_gpu)
                matched_row = _match_node_binding_row(ctx, caller_bindings, effective_node)
                if matched_row is not None:
                    username = _validate_binding_account(matched_row, caller_id=caller_id)
                    if effective_node and not target_node:
                        submit_body["node"] = effective_node
                elif bindings_enforced:
                    node_msg = f" on node '{effective_node}'" if effective_node else ""
                    raise RouteError(
                        403,
                        f"No Linux account binding configured for user '{caller_id}'{node_msg}",
                        code="NO_NODE_BINDING",
                    )
                else:
                    if caller_id.lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
                        raise RouteError(
                            403,
                            f"Refused privileged system username {caller_id!r} for borrow submission",
                            code="PRIVILEGED_ACCOUNT_FORBIDDEN",
                        )
                    username = caller_id
                    if effective_node and not target_node:
                        submit_body["node"] = effective_node

            try:
                data = hook.submit_borrow(ctx, submit_body, user=username)
            except Exception as exc:
                raise _map_preempt_error(exc) from exc
            ctx.store.record_event(
                level="info",
                source="module:preemption",
                node_id=str(data.get("node") or "") or None,
                message=f"Submitted borrow job {data.get('borrowId')} ({data.get('name')}) on {data.get('node')}",
            )
            return ok_envelope(data=data, message=f"Submitted borrow job {data.get('borrowId')}")

        def cancel_borrow(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            hook = _require_preemption(ctx)
            borrow_id = str((req.get("params") or {}).get("borrowId") or "").strip()
            if not borrow_id:
                raise RouteError(400, "Missing borrowId", code="INVALID_PREEMPTION_ARGS")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            query = req.get("query") if isinstance(req.get("query"), dict) else {}
            node = str(body.get("node") or query.get("node") or "").strip() or None
            cancel_node = _verify_borrow_job_access(hook, user, borrow_id, node, action_desc="cancel it")

            try:
                data = hook.cancel_borrow(ctx, borrow_id, node=cancel_node)
            except Exception as exc:
                raise _map_preempt_error(exc) from exc
            ctx.store.record_event(
                level="info",
                source="module:preemption",
                node_id=str(data.get("node") or "") or None,
                message=f"Cancelled borrow job {borrow_id} (suspendBeforeKill={data.get('suspendBeforeKill')})",
            )
            return ok_envelope(data=data, message=f"Cancelled borrow job {borrow_id}")

        def get_borrow_logs(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_authenticated(req)
            hook = _require_preemption(ctx)
            borrow_id = str((req.get("params") or {}).get("borrowId") or "").strip()
            if not borrow_id:
                raise RouteError(400, "Missing borrowId", code="INVALID_PREEMPTION_ARGS")
            query = req.get("query") if isinstance(req.get("query"), dict) else {}
            node = str(query.get("node") or "").strip() or None
            raw_lines = query.get("lines")
            try:
                lines = parse_strict_int(raw_lines, "lines", default=200) if raw_lines else 200
                if lines < 1 or lines > 2000:
                    raise ValueError("lines must be between 1 and 2000")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PREEMPTION_ARGS") from exc
            log_node = _verify_borrow_job_access(hook, user, borrow_id, node, action_desc="read its logs")
            try:
                data = hook.get_borrow_logs(ctx, borrow_id, lines=lines, node=log_node)
            except Exception as exc:
                raise _map_preempt_error(exc, default_permission_code="FORBIDDEN_LOG_PATH") from exc
            return ok_envelope(data=data)

        def reclaim_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            hook = _require_preemption(ctx)
            body = req.get("body")
            if not isinstance(body, dict):
                raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")
            node = str(body.get("node") or "").strip()
            if not node:
                raise RouteError(400, "Field 'node' is required", code="INVALID_PREEMPTION_ARGS")
            raw_gpu = body.get("gpuIndex", body.get("gpu_index"))
            if raw_gpu is None:
                raise RouteError(400, "Field 'gpuIndex' is required", code="INVALID_PREEMPTION_ARGS")
            try:
                gpu_index = parse_strict_int(raw_gpu, "gpuIndex")
                if gpu_index < 0 or gpu_index > 128:
                    raise ValueError(f"gpuIndex must be between 0 and 128, got {gpu_index}")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PREEMPTION_ARGS") from exc
            reason = str(body.get("reason") or "admin_reclaim").strip()[:120] or "admin_reclaim"
            try:
                data = hook.reclaim_gpu(ctx, node, gpu_index, reason=reason)
            except Exception as exc:
                raise _map_preempt_error(exc) from exc
            if isinstance(data, dict) and data.get("error") == "owner_restore_failed":
                ctx.store.record_event(
                    level="error",
                    source="module:preemption",
                    node_id=node,
                    message=f"Admin reclaim failed on {node} GPU {gpu_index}: owner_restore_failed",
                )
                raise RouteError(
                    503,
                    f"Owner GPU restore failed on {node} GPU {gpu_index}; owner remains checkpointed",
                    code="OWNER_RESTORE_FAILED",
                )
            ctx.store.record_event(
                level="warn",
                source="module:preemption",
                node_id=node,
                message=f"Admin reclaimed {node} GPU {gpu_index} (reclaimed={data.get('reclaimed')}, durationMs={data.get('durationMs')})",
            )
            return ok_envelope(data=data, message=f"Reclaim completed on {node} GPU {gpu_index}")

        router.get("/api/preemption/status", get_status)
        router.post("/api/preemption/borrow", submit_borrow)
        router.post("/api/preemption/borrow/:borrowId/cancel", cancel_borrow)
        router.get("/api/preemption/borrow/:borrowId/logs", get_borrow_logs)
        router.post("/api/preemption/reclaim", reclaim_gpu)
