"""Module 7: Event-Driven Transparent GPU Borrowing & Preemption REST API (`/api/preemption/*`)."""
from __future__ import annotations

from typing import Any, Mapping

from rexp.hub.kernel.contracts import ok_envelope, parse_strict_int
from rexp.hub.kernel.host import RouteError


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
    if isinstance(exc, ValueError):
        return RouteError(400, str(exc), code="INVALID_PREEMPTION_ARGS")
    if exc.__class__.__name__ == "OwnerRestoreFailedError" or "owner_restore_failed" in str(exc).lower():
        return RouteError(503, str(exc), code="OWNER_RESTORE_FAILED")
    return RouteError(503, str(exc), code="PREEMPTION_UNAVAILABLE")


class PreemptionModulePlugin:
    id = "preemption"
    name = "Event-Driven Transparent GPU Borrowing"
    version = "0.3.0"
    description = "事件触发式单卡透明借还 REST 接口（查询借卡状态、提交/取消可冻结借卡任务、读取借卡日志、管理员强制回收）。"

    def register_routes(self, router: Any, ctx: Any) -> None:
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
            username = str(getattr(user, "user_id", "") or getattr(user, "name", "") or "rexp")
            try:
                data = hook.submit_borrow(ctx, body, user=username)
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

            if getattr(user, "role", None) != "admin":
                caller_id = str(getattr(user, "user_id", "") or "").strip()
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

                jobs_list = status.get("borrowJobs") if isinstance(status, Mapping) else []
                target_job: Mapping[str, Any] | None = None
                for bj in jobs_list or ():
                    if not isinstance(bj, Mapping):
                        continue
                    if str(bj.get("borrowId") or "") != borrow_id:
                        continue
                    if node and str(bj.get("node") or "") != node:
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
                job_node = str(target_job.get("node") or node or "").strip()
                allowed_owners: set[str] = {caller_id}
                match_nodes: set[str] = {job_node} if job_node else set()
                store = getattr(ctx, "store", None)
                if job_node and store is not None and hasattr(store, "get_node"):
                    try:
                        sn = store.get_node(job_node)
                    except Exception:
                        sn = None
                    if isinstance(sn, Mapping):
                        for k in ("id", "slurmNode"):
                            v = str(sn.get(k) or "").strip()
                            if v:
                                match_nodes.add(v)
                get_hub_store = getattr(ctx, "get_hub_store", None)
                hub_store = get_hub_store() if callable(get_hub_store) else None
                if hub_store is not None and hasattr(hub_store, "list_user_node_bindings"):
                    try:
                        bindings = hub_store.list_user_node_bindings(username=caller_id) or []
                    except Exception:
                        bindings = []
                    for b in bindings:
                        if not isinstance(b, Mapping):
                            continue
                        b_node = str(b.get("node_id") or "").strip()
                        b_srv = str(b.get("server_username") or "").strip()
                        if not b_srv:
                            continue
                        if not match_nodes or b_node == "*" or b_node in match_nodes:
                            allowed_owners.add(b_srv)
                if not job_owner or job_owner not in allowed_owners:
                    raise RouteError(
                        403,
                        f"Only an admin or the owner of borrow job {borrow_id} can cancel it",
                        code="FORBIDDEN",
                    )

            try:
                data = hook.cancel_borrow(ctx, borrow_id, node=node)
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
            _require_authenticated(req)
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
            try:
                data = hook.get_borrow_logs(ctx, borrow_id, lines=lines, node=node)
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
