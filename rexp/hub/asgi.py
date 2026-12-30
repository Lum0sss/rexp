"""FastAPI + Uvicorn + Official FastMCP Streamable HTTP ASGI adapter for REXP Hub.

Provides a production-ready ASGI application (`create_hub_asgi_app`) that:
- Mounts official `mcp.server.fastmcp.FastMCP` (`stateless_http=True`, `json_response=True`)
  at `/mcp` (and `/mcp/` without 307 redirects) backed by all 30 unified micro-kernel tools
  with per-request `AuthContext` RBAC enforcement, own-PENDING direct cancel, and mandatory `confirm=true` guardrails.
- Delegates `/api/*` (micro-kernel `/api/me`, `/api/plugins/*`, `/api/ai/*`, `/api/preemption/*`,
  `/api/healthz`, plus legacy `/api/v1/hub/*`) to `HubKernel` / `HubApi` off the event loop.
- Streams real-time Server-Sent Events on both `/events` and `/api/stream`, keeping live
  viewer count synchronized with `OnDemandController` (zero-viewer standby).
- Serves the built `web/dist` static SPA with path-traversal protection and immutable asset caching.

`rexp.hub.http_api.make_hub_server` (`HubHTTPServer`) remains 100% backward-compatible.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json
import logging
import os
from pathlib import Path, PureWindowsPath
import tempfile
import time
from typing import Any, AsyncIterator, Mapping, Optional
from urllib.parse import parse_qs, quote, unquote

import anyio
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import StrictBool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

try:
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError:  # pragma: no cover - defensive fallback for older mcp builds
    TransportSecuritySettings = None  # type: ignore[assignment]

from rexp.hub.http_api import (
    _FALLBACK_HTML,
    _MAX_SUBMIT_BODY_BYTES,
    _SAFE_HTTP_METHODS,
    _SECRET_TRACE_RE,
    _SINGLETON_SECURITY_HEADERS,
    _STAGE_BINARY_CONTENT_TYPES,
    _STAGE_DOWNLOAD_PATH_RE,
    _STAGE_HEAD_PATH_RE,
    _STAGE_STREAM_CHUNK_BYTES,
    _WIN_DRIVE_RE,
    HubApi,
    _collect_allowed_hosts,
    _content_type_for,
    _is_host_allowed,
    _normalize_bind_host,
    _origin_matches_host,
    _parse_host_header,
    _reject_json_constant,
    _warn_if_insecure_exposure,
    resolve_web_root,
)
from rexp.hub.kernel.app import HubKernel, create_hub_kernel
from rexp.hub.kernel.contracts import AuthContext, err_envelope
from rexp.hub.kernel.host import HttpResponse, PluginContext, RouteError, authenticate_hub_request
from rexp.hub.kernel.sse import format_sse_ping
from rexp.hub.plugins.auth.forward_auth import _is_peer_trusted, _parse_trusted_proxies
from rexp.hub.plugins.modules.ai_mcp import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_PARSE_ERROR,
    MCP_SERVER_NAME,
    MCP_TOOL_SPECS,
    _TOOLS_BY_NAME,
    _reject_non_finite_float,
    _tool_result,
    execute_mcp_tool,
    get_mcp_tool_annotations_dict,
    get_mcp_tool_description,
    get_mcp_tool_input_schema,
    normalize_mcp_tool_arguments,
    validate_mcp_tool_arguments,
)
from rexp.hub.plugins.modules.jobs import (
    STAGE_DOWNLOAD_TOKEN_RE,
    acquire_waiter_slot,
    async_poll_jobs_wait_once,
    check_stage_head,
    finalize_wait_result,
    get_stage_store,
    handle_stage_download,
    poll_jobs_wait_once,
    release_waiter_slot,
    validate_wait_request,
)
from rexp.hub.service import HubError, HubService
from rexp.hub.store import HubStore
from rexp.version import __version__

_LOG = logging.getLogger("rexp.hub.asgi")
_SINGLETON_LOWER = frozenset(h.lower() for h in _SINGLETON_SECURITY_HEADERS) | frozenset({"x-forwarded-proto"})
_CORS_PREFLIGHT_HEADERS = {
    "Access-Control-Allow-Methods": "GET,POST,PUT,PATCH,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type,Authorization,Mcp-Session-Id,MCP-Protocol-Version,Accept",
    "Access-Control-Expose-Headers": "Mcp-Session-Id",
}
_MAX_JSON_BODY_BYTES = 1024 * 1024


def _annotations_for(tool_name: str) -> ToolAnnotations:
    return ToolAnnotations(**get_mcp_tool_annotations_dict(tool_name))


def _description_for(tool_name: str) -> str:
    return get_mcp_tool_description(tool_name)


def _to_call_tool_result(raw_result: Mapping[str, Any]) -> CallToolResult:
    content = raw_result.get("content") or []
    text = ""
    if content and isinstance(content[0], Mapping):
        text = str(content[0].get("text") or "")
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        isError=bool(raw_result.get("isError")),
    )


async def _async_wait_jobs(
    hub_kernel: HubKernel,
    auth_user: Any,
    body: Mapping[str, Any],
    *,
    is_disconnected: Any = None,
) -> dict[str, Any]:
    """Native async wait for `/api/plugins/jobs/wait` & FastMCP `slurm_wait_jobs` without blocking worker threads."""
    if not hub_kernel.plugin_host.is_module_enabled("jobs"):
        raise RouteError(404, "Not found: POST /api/plugins/jobs/wait", code="NOT_FOUND")
    jobs_ctx = PluginContext(hub_kernel.plugin_host, "modules", "jobs")
    req_obj: dict[str, Any] = {
        "user": auth_user,
        "body": dict(body) if isinstance(body, Mapping) else {},
    }
    acquired_caller: list[str | None] = [None]

    def _validate_and_acquire() -> tuple[Any, dict[str, Any]]:
        sched = jobs_ctx.get_scheduler()
        if sched is None:
            raise RouteError(503, "No scheduler plugin is enabled", code="SCHEDULER_UNAVAILABLE")
        validated = validate_wait_request(jobs_ctx, sched, req_obj)
        caller_id = str(validated["caller_id"])
        acquire_waiter_slot(jobs_ctx, caller_id)
        acquired_caller[0] = caller_id
        return sched, validated

    try:
        sched, validated = await anyio.to_thread.run_sync(_validate_and_acquire)
        job_ids = validated["job_ids"]
        timeout_s = float(validated["timeout_s"])
        poll_s = float(validated["poll_s"])
        mode = str(validated["mode"])
        completed_map: dict[str, dict[str, Any]] = dict(validated.get("completed_map") or {})
        stop_event = validated["stop_event"]

        start_mono = time.monotonic()
        deadline = start_mono + timeout_s
        timed_out = False
        active_map: dict[str, dict[str, Any]] = dict(validated.get("active_map") or {})

        while True:
            done, active_map = await async_poll_jobs_wait_once(
                jobs_ctx,
                sched,
                job_ids=job_ids,
                mode=mode,
                completed_map=completed_map,
            )
            if done:
                timed_out = False
                break
            if stop_event.is_set():
                timed_out = True
                break
            if is_disconnected is not None and await is_disconnected():
                timed_out = True
                break
            rem_s = deadline - time.monotonic()
            if rem_s <= 0.0:
                timed_out = True
                break
            sleep_target = min(poll_s, rem_s)
            slept = 0.0
            while slept < sleep_target:
                step = min(0.5, sleep_target - slept)
                await asyncio.sleep(step)
                slept += step
                if stop_event.is_set():
                    timed_out = True
                    break
                if is_disconnected is not None and await is_disconnected():
                    timed_out = True
                    break
            if timed_out:
                break
    finally:
        if acquired_caller[0] is not None:
            release_waiter_slot(jobs_ctx, acquired_caller[0])

    return await anyio.to_thread.run_sync(
        lambda: finalize_wait_result(
            jobs_ctx,
            sched,
            job_ids=job_ids,
            mode=mode,
            started_monotonic=start_mono,
            timed_out=timed_out,
            active_map=active_map,
            completed_map=completed_map,
        )
    )


def build_kernel_fastmcp(
    hub_kernel: HubKernel,
    *,
    auth_context_var: ContextVar[AuthContext | None],
) -> FastMCP:
    """Create an official `FastMCP` instance wired directly to `hub_kernel` (stateless Streamable HTTP)."""
    fastmcp_kwargs: dict[str, Any] = {
        "stateless_http": True,
        "json_response": True,
        "streamable_http_path": "/mcp",
    }
    if TransportSecuritySettings is not None:
        fastmcp_kwargs["transport_security"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    fastmcp = FastMCP(MCP_SERVER_NAME, **fastmcp_kwargs)

    mcp_ctx = PluginContext(hub_kernel.plugin_host, "modules", "ai-mcp")

    async def _invoke(tool_name: str, args: Mapping[str, Any]) -> CallToolResult:
        user = auth_context_var.get()
        clean_args = {k: v for k, v in args.items() if v is not None}
        raw = await anyio.to_thread.run_sync(
            lambda: execute_mcp_tool(
                hub_kernel.router,
                tool_name,
                clean_args,
                user,
                validate_args=True,
                ctx=mcp_ctx,
            )
        )
        return _to_call_tool_result(raw)

    # ---------------- Read-only tools (viewer+) ----------------

    @fastmcp.tool(
        name="monitor_snapshot",
        description=_description_for("monitor_snapshot"),
        annotations=_annotations_for("monitor_snapshot"),
    )
    async def monitor_snapshot(min_free_vram_gb: Optional[float] = None) -> CallToolResult:
        return await _invoke("monitor_snapshot", {"min_free_vram_gb": min_free_vram_gb})

    @fastmcp.tool(
        name="node_health_check",
        description=_description_for("node_health_check"),
        annotations=_annotations_for("node_health_check"),
    )
    async def node_health_check(node_id: str) -> CallToolResult:
        return await _invoke("node_health_check", {"node_id": node_id})

    @fastmcp.tool(
        name="slurm_capabilities",
        description=_description_for("slurm_capabilities"),
        annotations=_annotations_for("slurm_capabilities"),
    )
    async def slurm_capabilities(
        min_free_vram_gb: Optional[float] = None,
        include_env: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_capabilities",
            {"min_free_vram_gb": min_free_vram_gb, "include_env": include_env},
        )

    @fastmcp.tool(
        name="slurm_jobs",
        description=_description_for("slurm_jobs"),
        annotations=_annotations_for("slurm_jobs"),
    )
    async def slurm_jobs() -> CallToolResult:
        return await _invoke("slurm_jobs", {})

    @fastmcp.tool(
        name="slurm_history",
        description=_description_for("slurm_history"),
        annotations=_annotations_for("slurm_history"),
    )
    async def slurm_history(limit: Optional[int] = 50) -> CallToolResult:
        return await _invoke("slurm_history", {"limit": limit})

    @fastmcp.tool(
        name="slurm_job_logs",
        description=_description_for("slurm_job_logs"),
        annotations=_annotations_for("slurm_job_logs"),
    )
    async def slurm_job_logs(job_id: str, lines: int = 200, stream: str = "stdout") -> CallToolResult:
        return await _invoke("slurm_job_logs", {"job_id": job_id, "lines": lines, "stream": stream})

    @fastmcp.tool(
        name="slurm_container_images",
        description=_description_for("slurm_container_images"),
        annotations=_annotations_for("slurm_container_images"),
    )
    async def slurm_container_images(refresh: StrictBool = False) -> CallToolResult:
        return await _invoke("slurm_container_images", {"refresh": refresh})

    @fastmcp.tool(
        name="slurm_wait_jobs",
        description=_description_for("slurm_wait_jobs"),
        annotations=_annotations_for("slurm_wait_jobs"),
    )
    async def slurm_wait_jobs(
        job_ids: list[str],
        timeout_seconds: Optional[float] = 60.0,
        poll_interval_seconds: Optional[float] = 2.0,
        mode: str = "any",
    ) -> CallToolResult:
        user = auth_context_var.get()
        raw_args: dict[str, Any] = {
            "job_ids": job_ids,
            "timeout_seconds": timeout_seconds,
            "poll_interval_seconds": poll_interval_seconds,
            "mode": mode,
        }
        clean_args = {k: v for k, v in raw_args.items() if v is not None}
        validation_err = validate_mcp_tool_arguments("slurm_wait_jobs", clean_args)
        if validation_err is not None:
            return _to_call_tool_result(
                _tool_result({"ok": False, "code": "INVALID_PARAMS", "error": validation_err}, is_error=True)
            )
        if user is None:
            return _to_call_tool_result(
                _tool_result({"ok": False, "code": "UNAUTHORIZED", "error": "Unauthorized"}, is_error=True)
            )
        wait_body: dict[str, Any] = {"jobIds": [str(jid) for jid in job_ids]}
        if timeout_seconds is not None:
            wait_body["timeoutSeconds"] = float(timeout_seconds)
        if poll_interval_seconds is not None:
            wait_body["pollIntervalSeconds"] = float(poll_interval_seconds)
        if mode is not None:
            wait_body["mode"] = str(mode).strip().lower()
        try:
            data = await _async_wait_jobs(hub_kernel, user, wait_body)
            return _to_call_tool_result(_tool_result(data, is_error=False))
        except RouteError as exc:
            if exc.status == 404 and exc.code == "NOT_FOUND":
                return _to_call_tool_result(
                    _tool_result(
                        {
                            "ok": False,
                            "code": "MODULE_UNAVAILABLE",
                            "error": "Internal module route unavailable: POST /api/plugins/jobs/wait",
                            "status": 503,
                        },
                        is_error=True,
                    )
                )
            return _to_call_tool_result(
                _tool_result(
                    {"ok": False, "code": exc.code, "error": exc.message, "status": exc.status},
                    is_error=True,
                )
            )
        except (ValueError, KeyError) as exc:
            return _to_call_tool_result(
                _tool_result({"ok": False, "code": "INVALID_ARGUMENT", "error": str(exc)}, is_error=True)
            )
        except Exception as exc:
            return _to_call_tool_result(
                _tool_result({"ok": False, "code": "TOOL_ERROR", "error": str(exc)}, is_error=True)
            )

    @fastmcp.tool(
        name="cloud_instances",
        description=_description_for("cloud_instances"),
        annotations=_annotations_for("cloud_instances"),
    )
    async def cloud_instances() -> CallToolResult:
        return await _invoke("cloud_instances", {})

    @fastmcp.tool(
        name="cloud_wallet",
        description=_description_for("cloud_wallet"),
        annotations=_annotations_for("cloud_wallet"),
    )
    async def cloud_wallet(provider: str) -> CallToolResult:
        return await _invoke("cloud_wallet", {"provider": provider})

    @fastmcp.tool(
        name="preemption_status",
        description=_description_for("preemption_status"),
        annotations=_annotations_for("preemption_status"),
    )
    async def preemption_status() -> CallToolResult:
        return await _invoke("preemption_status", {})

    @fastmcp.tool(
        name="zone_storage_info",
        description=_description_for("zone_storage_info"),
        annotations=_annotations_for("zone_storage_info"),
    )
    async def zone_storage_info(
        zone: Optional[str] = None,
        refresh: StrictBool = False,
        subpath: Optional[str] = "",
    ) -> CallToolResult:
        return await _invoke("zone_storage_info", {"zone": zone, "refresh": refresh, "subpath": subpath})

    @fastmcp.tool(
        name="scnet_hpc_queues",
        description=_description_for("scnet_hpc_queues"),
        annotations=_annotations_for("scnet_hpc_queues"),
    )
    async def scnet_hpc_queues(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke("scnet_hpc_queues", {"clusterId": clusterId, "jobManagerId": jobManagerId})

    @fastmcp.tool(
        name="scnet_hpc_jobs",
        description=_description_for("scnet_hpc_jobs"),
        annotations=_annotations_for("scnet_hpc_jobs"),
    )
    async def scnet_hpc_jobs(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
        limit: Optional[int] = 50,
    ) -> CallToolResult:
        return await _invoke("scnet_hpc_jobs", {"clusterId": clusterId, "jobManagerId": jobManagerId, "limit": limit})

    @fastmcp.tool(
        name="scnet_efile_ls",
        description=_description_for("scnet_efile_ls"),
        annotations=_annotations_for("scnet_efile_ls"),
    )
    async def scnet_efile_ls(
        clusterId: str,
        path: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke("scnet_efile_ls", {"clusterId": clusterId, "path": path})

    # ---------------- Write tools (non-viewer) ----------------

    @fastmcp.tool(
        name="slurm_submit_job",
        description=_description_for("slurm_submit_job"),
        annotations=_annotations_for("slurm_submit_job"),
    )
    async def slurm_submit_job(
        name: str,
        command: Optional[str] = None,
        job_kind: str = "command",
        partition: Optional[str] = None,
        nodelist: Optional[list[str]] = None,
        candidate_nodes: Optional[list[str]] = None,
        exclude_nodes: Optional[list[str]] = None,
        gpu_type: Optional[str] = None,
        gpu_count: int = 0,
        features: Optional[list[str]] = None,
        exclude_features: Optional[list[str]] = None,
        cpus: int = 2,
        mem_mb: int = 4096,
        time_limit: Optional[str] = None,
        enforce_nvlink: StrictBool = False,
        workdir: Optional[str] = None,
        signal_before_end: Optional[str] = None,
        extra_env: Optional[dict[str, str]] = None,
        stage_id: Optional[str] = None,
        stage_target_dir: Optional[str] = None,
        inline_files: Optional[list[dict[str, Any]]] = None,
        project: Optional[str] = None,
        container_image: Optional[str] = None,
        container_mounts: Optional[list[str]] = None,
        container_workdir: Optional[str] = None,
        container_writable: Optional[StrictBool] = None,
        container_remap_root: Optional[StrictBool] = None,
        container_name: Optional[str] = None,
        container_save: Optional[str] = None,
        container_mount_home: Optional[StrictBool] = None,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_submit_job",
            {
                "name": name,
                "command": command,
                "job_kind": job_kind,
                "partition": partition,
                "nodelist": nodelist,
                "candidate_nodes": candidate_nodes,
                "exclude_nodes": exclude_nodes,
                "gpu_type": gpu_type,
                "gpu_count": gpu_count,
                "features": features,
                "exclude_features": exclude_features,
                "cpus": cpus,
                "mem_mb": mem_mb,
                "time_limit": time_limit,
                "enforce_nvlink": enforce_nvlink,
                "workdir": workdir,
                "signal_before_end": signal_before_end,
                "extra_env": extra_env,
                "stage_id": stage_id,
                "stage_target_dir": stage_target_dir,
                "inline_files": inline_files,
                "project": project,
                "container_image": container_image,
                "container_mounts": container_mounts,
                "container_workdir": container_workdir,
                "container_writable": container_writable,
                "container_remap_root": container_remap_root,
                "container_name": container_name,
                "container_save": container_save,
                "container_mount_home": container_mount_home,
            },
        )

    @fastmcp.tool(
        name="slurm_import_container_image",
        description=_description_for("slurm_import_container_image"),
        annotations=_annotations_for("slurm_import_container_image"),
    )
    async def slurm_import_container_image(
        image: str,
        name: Optional[str] = None,
        target_dir: Optional[str] = None,
        node: Optional[str] = None,
        partition: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_import_container_image",
            {
                "image": image,
                "name": name,
                "target_dir": target_dir,
                "node": node,
                "partition": partition,
            },
        )

    @fastmcp.tool(
        name="slurm_stage_files",
        description=_description_for("slurm_stage_files"),
        annotations=_annotations_for("slurm_stage_files"),
    )
    async def slurm_stage_files(
        files: list[dict[str, Any]],
        label: Optional[str] = None,
        ttlSeconds: Optional[int] = None,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_stage_files",
            {
                "files": files,
                "label": label,
                "ttlSeconds": ttlSeconds,
            },
        )

    @fastmcp.tool(
        name="slurm_cancel_job",
        description=_description_for("slurm_cancel_job"),
        annotations=_annotations_for("slurm_cancel_job"),
    )
    async def slurm_cancel_job(job_id: str, confirm: StrictBool = False) -> CallToolResult:
        return await _invoke("slurm_cancel_job", {"job_id": job_id, "confirm": confirm})

    @fastmcp.tool(
        name="slurm_update_job",
        description=_description_for("slurm_update_job"),
        annotations=_annotations_for("slurm_update_job"),
    )
    async def slurm_update_job(
        job_id: str,
        nodelist: Optional[list[str]] = None,
        candidate_nodes: Optional[list[str]] = None,
        exclude_nodes: Optional[list[str]] = None,
        partition: Optional[str] = None,
        time_limit: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_update_job",
            {
                "job_id": job_id,
                "nodelist": nodelist,
                "candidate_nodes": candidate_nodes,
                "exclude_nodes": exclude_nodes,
                "partition": partition,
                "time_limit": time_limit,
            },
        )

    @fastmcp.tool(
        name="slurm_reserve_node",
        description=_description_for("slurm_reserve_node"),
        annotations=_annotations_for("slurm_reserve_node"),
    )
    async def slurm_reserve_node(
        node: str,
        project: Optional[str] = None,
        note: Optional[str] = None,
        release: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_reserve_node",
            {
                "node": node,
                "project": project,
                "note": note,
                "release": release,
            },
        )

    @fastmcp.tool(
        name="slurm_report_job",
        description=_description_for("slurm_report_job"),
        annotations=_annotations_for("slurm_report_job"),
    )
    async def slurm_report_job(
        job_id: str,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
        metrics: Optional[dict[str, Any]] = None,
    ) -> CallToolResult:
        return await _invoke(
            "slurm_report_job",
            {
                "job_id": job_id,
                "progress": progress,
                "stage": stage,
                "message": message,
                "metrics": metrics,
            },
        )

    @fastmcp.tool(
        name="preemption_submit_borrow",
        description=_description_for("preemption_submit_borrow"),
        annotations=_annotations_for("preemption_submit_borrow"),
    )
    async def preemption_submit_borrow(
        name: str,
        command: str,
        node: Optional[str] = None,
        gpu_index: Optional[int] = None,
        workdir: Optional[str] = None,
        auto_requeue: StrictBool = True,
        env: Optional[dict[str, str]] = None,
    ) -> CallToolResult:
        return await _invoke(
            "preemption_submit_borrow",
            {
                "name": name,
                "command": command,
                "node": node,
                "gpu_index": gpu_index,
                "workdir": workdir,
                "auto_requeue": auto_requeue,
                "env": env,
            },
        )

    @fastmcp.tool(
        name="preemption_cancel_borrow",
        description=_description_for("preemption_cancel_borrow"),
        annotations=_annotations_for("preemption_cancel_borrow"),
    )
    async def preemption_cancel_borrow(
        borrow_id: str,
        node: Optional[str] = None,
        confirm: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "preemption_cancel_borrow",
            {"borrow_id": borrow_id, "node": node, "confirm": confirm},
        )

    @fastmcp.tool(
        name="scnet_hpc_submit",
        description=_description_for("scnet_hpc_submit"),
        annotations=_annotations_for("scnet_hpc_submit"),
    )
    async def scnet_hpc_submit(
        clusterId: str,
        queue: str,
        cmd: str,
        workDir: str,
        jobName: Optional[str] = "rexp-hpc-job",
        jobManagerId: Optional[str] = None,
        nnodes: int = 1,
        ppn: Optional[int] = None,
        dcu: int = 1,
        wallTime: Optional[str] = "02:00:00",
        acceleratorType: Optional[str] = None,
        allowLowPpn: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "scnet_hpc_submit",
            {
                "clusterId": clusterId,
                "queue": queue,
                "cmd": cmd,
                "workDir": workDir,
                "jobName": jobName,
                "jobManagerId": jobManagerId,
                "nnodes": nnodes,
                "ppn": ppn,
                "dcu": dcu,
                "wallTime": wallTime,
                "acceleratorType": acceleratorType,
                "allowLowPpn": allowLowPpn,
            },
        )

    @fastmcp.tool(
        name="scnet_hpc_cancel",
        description=_description_for("scnet_hpc_cancel"),
        annotations=_annotations_for("scnet_hpc_cancel"),
    )
    async def scnet_hpc_cancel(
        clusterId: str,
        jobId: str,
        confirm: StrictBool = False,
        jobManagerId: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke(
            "scnet_hpc_cancel",
            {
                "clusterId": clusterId,
                "jobId": jobId,
                "confirm": confirm,
                "jobManagerId": jobManagerId,
            },
        )

    # ---------------- Admin tools (admin only) ----------------

    @fastmcp.tool(
        name="slurm_drain_gpu",
        description=_description_for("slurm_drain_gpu"),
        annotations=_annotations_for("slurm_drain_gpu"),
    )
    async def slurm_drain_gpu(
        node: str,
        gpu_index: int,
        reason: str = "operator_excluded",
        kind: str = "manual",
        index_space: str = "physical",
    ) -> CallToolResult:
        return await _invoke(
            "slurm_drain_gpu",
            {
                "node": node,
                "gpu_index": gpu_index,
                "reason": reason,
                "kind": kind,
                "index_space": index_space,
            },
        )

    @fastmcp.tool(
        name="slurm_resume_gpu",
        description=_description_for("slurm_resume_gpu"),
        annotations=_annotations_for("slurm_resume_gpu"),
    )
    async def slurm_resume_gpu(
        node: str,
        gpu_index: int,
        force: StrictBool = False,
        index_space: str = "physical",
    ) -> CallToolResult:
        return await _invoke(
            "slurm_resume_gpu",
            {
                "node": node,
                "gpu_index": gpu_index,
                "force": force,
                "index_space": index_space,
            },
        )

    @fastmcp.tool(
        name="zone_storage_update",
        description=_description_for("zone_storage_update"),
        annotations=_annotations_for("zone_storage_update"),
    )
    async def zone_storage_update(
        zone: str,
        mount_path: str,
        probe_node: Optional[str] = None,
        note: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke(
            "zone_storage_update",
            {
                "zone": zone,
                "mount_path": mount_path,
                "probe_node": probe_node,
                "note": note,
            },
        )

    @fastmcp.tool(
        name="zone_storage_reset",
        description=_description_for("zone_storage_reset"),
        annotations=_annotations_for("zone_storage_reset"),
    )
    async def zone_storage_reset(
        zone: str,
        confirm: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "zone_storage_reset",
            {
                "zone": zone,
                "confirm": confirm,
            },
        )

    @fastmcp.tool(
        name="cloud_slurm_attach",
        description=_description_for("cloud_slurm_attach"),
        annotations=_annotations_for("cloud_slurm_attach"),
    )
    async def cloud_slurm_attach(
        provider: str,
        instance_id: str,
        node_name: Optional[str] = None,
        partition: Optional[str] = None,
        gpu_type: Optional[str] = None,
        gpu_count: Optional[int] = None,
        jump_host: Optional[str] = None,
        ssh_key: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        user: Optional[str] = None,
    ) -> CallToolResult:
        return await _invoke(
            "cloud_slurm_attach",
            {
                "provider": provider,
                "instance_id": instance_id,
                "node_name": node_name,
                "partition": partition,
                "gpu_type": gpu_type,
                "gpu_count": gpu_count,
                "jump_host": jump_host,
                "ssh_key": ssh_key,
                "host": host,
                "port": port,
                "user": user,
            },
        )

    @fastmcp.tool(
        name="cloud_slurm_detach",
        description=_description_for("cloud_slurm_detach"),
        annotations=_annotations_for("cloud_slurm_detach"),
    )
    async def cloud_slurm_detach(
        provider: str,
        instance_id: str,
        confirm: StrictBool = False,
    ) -> CallToolResult:
        return await _invoke(
            "cloud_slurm_detach",
            {
                "provider": provider,
                "instance_id": instance_id,
                "confirm": confirm,
            },
        )

    for spec in MCP_TOOL_SPECS:
        t_name = spec["name"]
        tool_obj = fastmcp._tool_manager.get_tool(t_name)
        if tool_obj is not None:
            tool_obj.parameters = get_mcp_tool_input_schema(t_name)

    _orig_call_tool = fastmcp._tool_manager.call_tool

    async def _normalized_call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        convert_result: bool = False,
    ) -> Any:
        if name in _TOOLS_BY_NAME and isinstance(arguments, Mapping):
            norm_args, norm_err = normalize_mcp_tool_arguments(name, arguments)
            if norm_err is not None:
                from mcp.server.fastmcp.exceptions import ToolError as _FastMcpToolError

                raise _FastMcpToolError(f"INVALID_PARAMS: {norm_err}")
            schema_props = (_TOOLS_BY_NAME[name].get("inputSchema") or {}).get("properties") or {}
            if (_TOOLS_BY_NAME[name].get("inputSchema") or {}).get("additionalProperties") is False:
                unknown = sorted(k for k in norm_args if k not in schema_props)
                if unknown:
                    from mcp.server.fastmcp.exceptions import ToolError as _FastMcpToolError

                    raise _FastMcpToolError(
                        f"INVALID_PARAMS: Unknown parameter(s) for {name}: {', '.join(unknown)}"
                    )
            arguments = norm_args
        return await _orig_call_tool(name, arguments, context=context, convert_result=convert_result)

    fastmcp._tool_manager.call_tool = _normalized_call_tool  # type: ignore[method-assign]

    return fastmcp


class _AsgiHeaders(Mapping[str, str]):
    """Case-insensitive multi-value ASGI header mapping matching `http.client.HTTPMessage` semantics."""

    __slots__ = ("_raw", "_by_lower")

    def __init__(self, raw_headers: Any) -> None:
        raw: list[tuple[str, str]] = []
        by_lower: dict[str, list[str]] = {}
        for k_b, v_b in raw_headers or ():
            k = k_b.decode("latin-1").lower() if isinstance(k_b, (bytes, bytearray)) else str(k_b).lower()
            v = v_b.decode("latin-1") if isinstance(v_b, (bytes, bytearray)) else str(v_b)
            raw.append((k, v))
            by_lower.setdefault(k, []).append(v)
        self._raw = raw
        self._by_lower = by_lower

    def get(self, key: str, default: Any = None) -> Any:
        vals = self._by_lower.get(str(key).lower())
        return vals[0] if vals else default

    def get_all(self, key: str, failobj: Any = None) -> list[str] | Any:
        vals = self._by_lower.get(str(key).lower())
        return list(vals) if vals is not None else failobj

    def count(self, key: str) -> int:
        vals = self._by_lower.get(str(key).lower())
        return len(vals) if vals is not None else 0

    def __getitem__(self, key: str) -> str:
        vals = self._by_lower.get(str(key).lower())
        if not vals:
            raise KeyError(key)
        return vals[0]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key.lower() in self._by_lower

    def __iter__(self) -> Any:
        return iter(self._by_lower)

    def __len__(self) -> int:
        return len(self._by_lower)

    def items(self) -> list[tuple[str, str]]:  # type: ignore[override]
        return list(self._raw)


def _headers_from_scope(scope: Scope) -> _AsgiHeaders:
    return _AsgiHeaders(scope.get("headers") or ())


def _paths_from_scope(scope: Scope) -> tuple[str, str, str, str]:
    """Return `(raw_pathname, clean_path, norm_path, raw_norm_path)` with single percent-decoding.

    ASGI `scope["path"]` is already percent-decoded once. When `scope["raw_path"]` is present,
    decode it once for route checks and forward the raw percent-encoded path to `Router.dispatch()`
    so `Router.match()` decodes `:param` segments exactly once (1:1 parity with `http_api.py`).
    """
    raw_path_bytes = scope.get("raw_path")
    if isinstance(raw_path_bytes, (bytes, bytearray)) and raw_path_bytes:
        raw_pathname = raw_path_bytes.decode("latin-1").split("?", 1)[0].split("#", 1)[0] or "/"
        clean_path = unquote(raw_pathname)
        norm_path = clean_path.rstrip("/") or "/"
        raw_norm_path = raw_pathname.rstrip("/") or "/"
        return raw_pathname, clean_path, norm_path, raw_norm_path
    clean_path = str(scope.get("path") or "/")
    norm_path = clean_path.rstrip("/") or "/"
    raw_norm_path = quote(norm_path, safe="/:@!$&'()*+,;=-._~")
    return clean_path, clean_path, norm_path, raw_norm_path


def _remote_addr_from_scope(scope: Scope) -> str | None:
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client:
        return str(client[0])
    return None


def _json_resp(status: int, payload: Any, *, headers: Mapping[str, str] | None = None) -> Response:
    try:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        _LOG.exception("Failed to serialize JSON response (status=%s): %s", status, exc)
        status = 500
        body = b'{"ok":false,"error":"Hub internal serialization error"}'
    resp_headers = {
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    if headers:
        resp_headers.update({str(k): str(v) for k, v in headers.items()})
    return Response(content=body, status_code=status, media_type="application/json; charset=utf-8", headers=resp_headers)


def _http_response_to_fastapi(resp: HttpResponse, *, head_only: bool = False) -> Response:
    if isinstance(resp.body, (bytes, bytearray)):
        data = bytes(resp.body)
    elif isinstance(resp.body, str):
        data = resp.body.encode("utf-8")
    elif resp.body is None:
        data = b""
    else:
        try:
            data = json.dumps(resp.body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            _LOG.exception("Failed to serialize HttpResponse body: %s", exc)
            return _json_resp(500, {"ok": False, "error": "Hub internal serialization error"})

    no_entity = resp.status in (204, 304) or (100 <= resp.status < 200)
    custom = {str(k).lower(): (str(k), str(v)) for k, v in (resp.headers or {}).items()}
    out_headers: dict[str, str] = {}
    for low_k, (orig_k, orig_v) in custom.items():
        if low_k == "connection":
            continue
        if no_entity and low_k in ("content-type", "content-length"):
            continue
        out_headers[orig_k] = orig_v
    if "cache-control" not in custom and resp.cache_control:
        out_headers["Cache-Control"] = resp.cache_control
    if "x-content-type-options" not in custom:
        out_headers["X-Content-Type-Options"] = "nosniff"
    if not no_entity and "content-length" not in custom:
        out_headers["Content-Length"] = str(len(data))

    media_type: str | None = None
    if not no_entity and "content-type" not in custom:
        if resp.content_type and not (resp.status == 202 and len(data) == 0):
            media_type = resp.content_type

    return Response(
        content=b"" if (no_entity or head_only) else data,
        status_code=resp.status,
        media_type=media_type,
        headers=out_headers,
    )


def create_hub_asgi_app(
    hub_dir: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8800,
    admin_ttl_seconds: float | None = None,
    verify_tls: bool = True,
    config_path: str | Path | None = None,
    kernel_config: Mapping[str, Any] | None = None,
    plugins_config_path: str | Path | None = None,
    mock_mode: bool = False,
    monitoring_mode: str | None = None,
    standby_grace_s: float | None = None,
    sse_coalesce_ms: int = 1500,
    sse_heartbeat_ms: int = 20000,
    stall_threshold_ms: int | None = None,
    sqlite_path: str | Path | None = None,
    kernel: HubKernel | None = None,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    web_root: str | Path | None = None,
    enable_legacy_api: bool = True,
) -> FastAPI:
    """Create the unified FastAPI + Official FastMCP Streamable HTTP ASGI application."""
    bind_host = _normalize_bind_host(host)
    hub_store: HubStore | None = None
    hub_service: HubService | None = None
    hub_api: HubApi | None = None

    if hub_dir is not None:
        hub_store = HubStore(str(hub_dir))
        if enable_legacy_api:
            svc_kwargs: dict[str, Any] = {"verify_tls": verify_tls}
            if admin_ttl_seconds is not None:
                svc_kwargs["admin_ttl_seconds"] = admin_ttl_seconds
            hub_service = HubService(hub_store, **svc_kwargs)
            hub_api = HubApi(hub_service)

    owns_kernel = kernel is None
    if kernel is not None:
        hub_kernel = kernel
    else:
        default_db: str | Path = (
            sqlite_path
            if sqlite_path is not None
            else (Path(hub_dir) / "telemetry.db" if hub_dir is not None else ":memory:")
        )
        try:
            hub_kernel = create_hub_kernel(
                config_path=config_path,
                config_dict=kernel_config,
                plugins_config_path=plugins_config_path,
                mock_mode=mock_mode,
                monitoring_mode=monitoring_mode,
                standby_grace_s=standby_grace_s,
                sqlite_path=default_db,
                coalesce_ms=sse_coalesce_ms,
                heartbeat_ms=sse_heartbeat_ms,
                stall_threshold_ms=stall_threshold_ms,
                hub_store=hub_store,
            )
        except Exception:
            if hub_store is not None:
                hub_store.close()
            raise

    if isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535 and hub_kernel.runtime_port is None:
        hub_kernel.set_runtime_bind(scheme="http", host=bind_host, port=port)

    auth_context_var: ContextVar[AuthContext | None] = ContextVar("rexp_asgi_auth_ctx", default=None)
    fastmcp = build_kernel_fastmcp(hub_kernel, auth_context_var=auth_context_var)
    mcp_starlette_app = fastmcp.streamable_http_app()

    explicit_web_root = Path(web_root).resolve() if web_root is not None else None

    def _effective_scheme(scope: Scope, headers: Mapping[str, str], remote_addr: str | None) -> str:
        fa_cfg = hub_kernel.registry.get_plugin_config("auth", "forward-auth") or {}
        trusted_nets = _parse_trusted_proxies(fa_cfg.get("trustedProxies"))
        if _is_peer_trusted(remote_addr, trusted_nets):
            proto_vals = (
                headers.get_all("x-forwarded-proto")  # type: ignore[attr-defined]
                if hasattr(headers, "get_all")
                else [str(v) for k, v in headers.items() if str(k).lower() == "x-forwarded-proto"]
            )
            if proto_vals:
                if len(proto_vals) > 1:
                    raise RouteError(400, "Duplicate x-forwarded-proto header is forbidden", code="BAD_REQUEST")
                raw_hdr = str(proto_vals[0])
                if any(ch in raw_hdr for ch in ("\r", "\n", "\x00")):
                    raise RouteError(400, "Invalid x-forwarded-proto header", code="BAD_REQUEST")
                raw_proto = raw_hdr.split(",", 1)[0].strip().lower()
                if raw_proto in ("http", "https"):
                    return raw_proto
        raw_scheme = str(scope.get("scheme") or "http").lower()
        return "https" if raw_scheme == "https" else "http"

    def _check_security(
        scope: Scope,
        *,
        headers: _AsgiHeaders,
        check_csrf: bool = False,
        require_json_if_body: bool = False,
        allow_binary_content_types: bool = False,
    ) -> tuple[str, int | None]:
        for low_hdr in _SINGLETON_LOWER:
            if headers.count(low_hdr) > 1:
                raise RouteError(400, f"Duplicate {low_hdr} header is forbidden", code="BAD_REQUEST")

        raw_host = headers.get("host")
        # Starlette TestClient uses `testserver` as default Host header; allow only when client is testclient
        parsed_host = _parse_host_header(raw_host)
        if parsed_host is None:
            raise RouteError(403, "Invalid or missing Host header", code="FORBIDDEN")

        client_info = scope.get("client")
        is_testclient = isinstance(client_info, (tuple, list)) and len(client_info) >= 1 and client_info[0] == "testclient"
        extra_hosts = list(allowed_hosts or ())
        if is_testclient and parsed_host[0] == "testserver":
            extra_hosts.append("testserver")

        allowed = _collect_allowed_hosts(
            bind_host,
            hub_kernel.registry.get_allowed_hosts_raw(),
            extra_hosts,
        )
        if not _is_host_allowed(parsed_host, allowed):
            raise RouteError(403, "Host header is not allowed", code="FORBIDDEN")

        method = str(scope.get("method") or "GET").upper()
        if not check_csrf or method in _SAFE_HTTP_METHODS:
            return parsed_host

        sec_fetch_site = str(headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site not in ("", "same-origin", "none"):
            raise RouteError(403, "Cross-site requests are forbidden", code="FORBIDDEN")

        if "origin" in headers:
            raw_origin = headers.get("origin") or ""
            eff_scheme = _effective_scheme(scope, headers, _remote_addr_from_scope(scope))
            if not str(raw_origin).strip() or not _origin_matches_host(
                raw_origin,
                parsed_host,
                effective_scheme=eff_scheme,
            ):
                raise RouteError(403, "Cross-origin requests are forbidden", code="FORBIDDEN")

        if require_json_if_body:
            has_te = bool(headers.get("transfer-encoding"))
            raw_cl = (headers.get("content-length") or "").strip()
            has_body = has_te or (raw_cl.isdigit() and int(raw_cl) > 0)
            if has_body:
                ct_raw = (headers.get("content-type") or "").strip()
                media_type = ct_raw.split(";", 1)[0].strip().lower()
                if media_type != "application/json" and not (
                    allow_binary_content_types and media_type in _STAGE_BINARY_CONTENT_TYPES
                ):
                    raise RouteError(
                        415,
                        "Unsupported Media Type: expected application/json",
                        code="UNSUPPORTED_MEDIA_TYPE",
                    )

        return parsed_host

    class _HubSecurityMiddleware:
        """Pure ASGI middleware enforcing Host allowlist, singleton headers, CSRF, and OPTIONS preflight before routing."""

        def __init__(self, asgi_app: Any) -> None:
            self.app = asgi_app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return

            headers = _headers_from_scope(scope)
            method = str(scope.get("method") or "GET").upper()
            _, _, norm_path, _ = _paths_from_scope(scope)

            try:
                _check_security(
                    scope,
                    headers=headers,
                    check_csrf=(method != "OPTIONS"),
                    require_json_if_body=False,
                )
            except RouteError as exc:
                resp = _json_resp(
                    exc.status,
                    err_envelope(exc.code, exc.message, status=exc.status, details=exc.details),
                )
                await resp(scope, receive, send)
                return

            if method == "OPTIONS" and (norm_path.startswith("/api/") or norm_path == "/mcp"):
                resp = Response(content=b"", status_code=204, headers=dict(_CORS_PREFLIGHT_HEADERS))
                await resp(scope, receive, send)
                return

            await self.app(scope, receive, send)

    def _authenticate_request(headers: Mapping[str, str], remote_addr: str | None) -> AuthContext | None:
        return authenticate_hub_request(
            hub_kernel.plugin_host,
            headers,
            remote_addr=remote_addr,
            hub_store=hub_store,
        )

    class _McpAsgiBridge:
        """ASGI endpoint guarding and delegating `/mcp` & `/mcp/` to official `FastMCP.streamable_http_app()`."""

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            method = str(scope.get("method") or "GET").upper()
            headers = _headers_from_scope(scope)
            remote_addr = _remote_addr_from_scope(scope)

            try:
                _check_security(
                    scope,
                    headers=headers,
                    check_csrf=(method != "OPTIONS"),
                    require_json_if_body=(method == "POST"),
                )
            except RouteError as exc:
                resp = _json_resp(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))
                await resp(scope, receive, send)
                return

            if method == "OPTIONS":
                resp = Response(content=b"", status_code=204, headers=dict(_CORS_PREFLIGHT_HEADERS))
                await resp(scope, receive, send)
                return

            # Authenticate BEFORE disabled-module check (parity with http_api.py: 401 before 404)
            auth_ctx = await anyio.to_thread.run_sync(_authenticate_request, headers, remote_addr)
            if auth_ctx is None:
                resp = _json_resp(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))
                await resp(scope, receive, send)
                return

            if not hub_kernel.plugin_host.is_module_enabled("ai-mcp"):
                resp = _json_resp(404, err_envelope("NOT_FOUND", f"Not found: {method} /mcp", status=404))
                await resp(scope, receive, send)
                return

            eff_receive: Receive = receive
            updated_content_length: int | None = None
            batch_errors: list[dict[str, Any]] = []
            if method == "POST":
                raw_cl = (headers.get("content-length") or "").strip()
                if raw_cl.isdigit() and int(raw_cl) > _MAX_JSON_BODY_BYTES:
                    resp = _json_resp(413, err_envelope("PAYLOAD_TOO_LARGE", "Payload Too Large", status=413))
                    await resp(scope, receive, send)
                    return
                chunks: list[bytes] = []
                total = 0
                while True:
                    msg = await receive()
                    if msg.get("type") == "http.disconnect":
                        return
                    chunk = msg.get("body") or b""
                    if chunk:
                        total += len(chunk)
                        if total > _MAX_JSON_BODY_BYTES:
                            resp = _json_resp(413, err_envelope("PAYLOAD_TOO_LARGE", "Payload Too Large", status=413))
                            await resp(scope, receive, send)
                            return
                        chunks.append(chunk)
                    if not msg.get("more_body", False):
                        break
                buffered_body = b"".join(chunks)
                if buffered_body:
                    ct_raw = (headers.get("content-type") or "").strip()
                    media_type = ct_raw.split(";", 1)[0].strip().lower()
                    if media_type != "application/json":
                        resp = _json_resp(
                            415,
                            err_envelope(
                                "UNSUPPORTED_MEDIA_TYPE",
                                "Unsupported Media Type: expected application/json",
                                status=415,
                            ),
                        )
                        await resp(scope, receive, send)
                        return
                    try:
                        parsed_rpc = json.loads(
                            buffered_body.decode("utf-8"),
                            parse_constant=_reject_json_constant,
                            parse_float=_reject_non_finite_float,
                        )
                    except (UnicodeDecodeError, ValueError) as exc:
                        resp = _json_resp(
                            400,
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {
                                    "code": JSONRPC_PARSE_ERROR,
                                    "message": f"Parse error: {exc}",
                                },
                            },
                        )
                        await resp(scope, receive, send)
                        return
                    # Normalize camelCase <-> snake_case tool arguments before FastMCP Pydantic validation,
                    # returning JSON-RPC -32602 on conflicting duplicates or unknown parameters (1:1 with stdlib /mcp).
                    is_batch_rpc = isinstance(parsed_rpc, list)
                    rpc_items = parsed_rpc if is_batch_rpc else ([parsed_rpc] if isinstance(parsed_rpc, dict) else [])
                    mutated_rpc = False
                    batch_errors: list[dict[str, Any]] = []
                    remaining_batch_items: list[Any] = []
                    for rpc_item in rpc_items:
                        if not isinstance(rpc_item, dict) or rpc_item.get("method") != "tools/call":
                            if is_batch_rpc:
                                remaining_batch_items.append(rpc_item)
                            continue
                        rpc_params = rpc_item.get("params")
                        if not isinstance(rpc_params, dict):
                            if is_batch_rpc:
                                remaining_batch_items.append(rpc_item)
                            continue
                        rpc_tname = rpc_params.get("name")
                        rpc_args = rpc_params.get("arguments")
                        if not isinstance(rpc_tname, str) or rpc_tname not in _TOOLS_BY_NAME or not isinstance(rpc_args, dict):
                            if is_batch_rpc:
                                remaining_batch_items.append(rpc_item)
                            continue
                        norm_args, norm_err = normalize_mcp_tool_arguments(rpc_tname, rpc_args)
                        if norm_err is None:
                            schema = _TOOLS_BY_NAME[rpc_tname].get("inputSchema") or {}
                            if schema.get("additionalProperties") is False:
                                unknown = sorted(k for k in norm_args if k not in (schema.get("properties") or {}))
                                if unknown:
                                    norm_err = f"Unknown parameter(s) for {rpc_tname}: {', '.join(unknown)}"
                        if norm_err is not None:
                            err_payload = {
                                "jsonrpc": "2.0",
                                "id": rpc_item.get("id"),
                                "error": {
                                    "code": JSONRPC_INVALID_PARAMS,
                                    "message": norm_err,
                                },
                            }
                            if not is_batch_rpc:
                                resp = _json_resp(200, err_payload)
                                await resp(scope, receive, send)
                                return
                            if "id" in rpc_item:
                                batch_errors.append(err_payload)
                            mutated_rpc = True
                            continue
                        if norm_args != rpc_args:
                            rpc_params["arguments"] = norm_args
                            mutated_rpc = True
                        if is_batch_rpc:
                            remaining_batch_items.append(rpc_item)
                    if is_batch_rpc and batch_errors and not remaining_batch_items:
                        resp = _json_resp(200, batch_errors)
                        await resp(scope, receive, send)
                        return
                    if mutated_rpc:
                        outbound_rpc = remaining_batch_items if is_batch_rpc else parsed_rpc
                        buffered_body = json.dumps(outbound_rpc, ensure_ascii=False).encode("utf-8")
                        updated_content_length = len(buffered_body)
                sent_body = False

                async def _capped_receive() -> dict[str, Any]:
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": buffered_body, "more_body": False}
                    return await receive()

                eff_receive = _capped_receive

            token = auth_context_var.set(auth_ctx)
            try:
                forward_scope = dict(scope)
                forward_scope["path"] = "/mcp"
                forward_scope["raw_path"] = b"/mcp"
                if updated_content_length is not None:
                    rewritten_headers = [
                        (hk, hv)
                        for (hk, hv) in (scope.get("headers") or [])
                        if hk.lower() != b"content-length"
                    ]
                    rewritten_headers.append((b"content-length", str(updated_content_length).encode("ascii")))
                    forward_scope["headers"] = rewritten_headers
                if batch_errors:
                    captured_status = 200
                    captured_chunks: list[bytes] = []

                    async def _capture_send(message: dict[str, Any]) -> None:
                        nonlocal captured_status
                        mtype = message.get("type")
                        if mtype == "http.response.start":
                            captured_status = int(message.get("status", 200))
                        elif mtype == "http.response.body":
                            chunk = message.get("body") or b""
                            if chunk:
                                captured_chunks.append(chunk)

                    await mcp_starlette_app(forward_scope, eff_receive, _capture_send)
                    merged_batch: list[Any] = []
                    raw_downstream = b"".join(captured_chunks)
                    if captured_status == 200 and raw_downstream:
                        try:
                            ds_parsed = json.loads(raw_downstream.decode("utf-8"))
                            if isinstance(ds_parsed, list):
                                merged_batch.extend(ds_parsed)
                            elif isinstance(ds_parsed, dict):
                                merged_batch.append(ds_parsed)
                        except (UnicodeDecodeError, ValueError):
                            pass
                    merged_batch.extend(batch_errors)
                    resp = _json_resp(200, merged_batch)
                    await resp(scope, receive, send)
                    return
                await mcp_starlette_app(forward_scope, eff_receive, send)
            finally:
                auth_context_var.reset(token)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if hub_service is not None:
            hub_service.start_poller()
        try:
            async with fastmcp.session_manager.run():
                yield
        finally:
            if hub_service is not None:
                try:
                    hub_service.stop_poller()
                except Exception:
                    pass
            if owns_kernel:
                try:
                    hub_kernel.stop()
                except Exception:
                    pass
            if hub_store is not None:
                try:
                    hub_store.close()
                except Exception:
                    pass

    app = FastAPI(
        title="REXP Lab Hub",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.hub_kernel = hub_kernel
    app.state.fastmcp = fastmcp
    app.state.mcp_app = mcp_starlette_app
    app.state.hub_store = hub_store
    app.state.hub_service = hub_service
    app.add_middleware(_HubSecurityMiddleware)

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
        method = request.method.upper()
        _, _, norm_path, _ = _paths_from_scope(request.scope)
        extra_headers = dict(exc.headers or {})
        if norm_path in ("/mcp", "/mcp/"):
            resp = _json_resp(
                exc.status_code,
                err_envelope("HTTP_ERROR", str(exc.detail or "HTTP Error"), status=exc.status_code),
                headers=extra_headers,
            )
        elif exc.status_code == 404:
            resp = _json_resp(
                404,
                err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404),
                headers=extra_headers,
            )
        elif exc.status_code == 405:
            resp = _json_resp(
                405,
                err_envelope("METHOD_NOT_ALLOWED", f"Method not allowed: {method} {norm_path}", status=405),
                headers=extra_headers,
            )
        else:
            resp = _json_resp(
                exc.status_code,
                err_envelope("HTTP_ERROR", str(exc.detail or "HTTP Error"), status=exc.status_code),
                headers=extra_headers,
            )
        if method == "HEAD":
            return Response(
                content=b"",
                status_code=resp.status_code,
                media_type=resp.media_type,
                headers=dict(resp.headers),
            )
        return resp

    # 1. Mount official FastMCP Streamable HTTP app on both `/mcp` and `/mcp/` (zero 307 redirect!)
    #    and return 404 JSON for unknown `/mcp/<subpath>` so SPA catch-all never swallows them.
    mcp_bridge = _McpAsgiBridge()
    app.router.routes.append(
        Route("/mcp", endpoint=mcp_bridge, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    )
    app.router.routes.append(
        Route("/mcp/", endpoint=mcp_bridge, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    )

    async def _mcp_subpath_not_found(request: Request) -> Response:
        method = request.method.upper()
        _, _, norm_path, _ = _paths_from_scope(request.scope)
        resp = _json_resp(404, err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404))
        if method == "HEAD":
            return Response(content=b"", status_code=404, media_type=resp.media_type, headers=dict(resp.headers))
        return resp

    app.add_api_route(
        "/mcp/{rest:path}",
        _mcp_subpath_not_found,
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )

    # 2. Health endpoint
    @app.api_route("/api/healthz", methods=["GET", "HEAD"])
    async def api_healthz(request: Request) -> Response:
        headers = _headers_from_scope(request.scope)
        try:
            _check_security(request.scope, headers=headers)
        except RouteError as exc:
            return _json_resp(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))
        payload = hub_kernel.healthz()
        resp = _json_resp(200, payload)
        if request.method == "HEAD":
            return Response(content=b"", status_code=200, media_type=resp.media_type, headers=dict(resp.headers))
        return resp

    # 3. SSE real-time telemetry stream on BOTH `/api/stream` and `/events`
    @app.api_route("/api/stream", methods=["GET", "HEAD"])
    @app.api_route("/events", methods=["GET", "HEAD"])
    async def api_sse_stream(request: Request) -> Response:
        headers = _headers_from_scope(request.scope)
        remote_addr = _remote_addr_from_scope(request.scope)
        try:
            _check_security(request.scope, headers=headers)
        except RouteError as exc:
            return _json_resp(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))

        auth_ctx = await anyio.to_thread.run_sync(_authenticate_request, headers, remote_addr)
        if auth_ctx is None:
            return _json_resp(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))

        sse_headers = {
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        }
        if request.method == "HEAD":
            return Response(content=b"", status_code=200, media_type="text/event-stream; charset=utf-8", headers=sse_headers)

        heartbeat_s = hub_kernel.sse_hub.heartbeat_s

        async def _stream_frames() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            wakeup = asyncio.Event()

            def _on_notify() -> None:
                try:
                    loop.call_soon_threadsafe(wakeup.set)
                except RuntimeError:
                    pass

            client = None
            try:
                with anyio.CancelScope(shield=True):
                    client = await anyio.to_thread.run_sync(
                        lambda: hub_kernel.sse_hub.subscribe(on_notify=_on_notify)
                    )
                await asyncio.sleep(0)
                last_sent = time.monotonic()
                while True:
                    wakeup.clear()
                    alive, frame = client.pop_frame_nowait()
                    if frame is not None:
                        yield frame
                        last_sent = time.monotonic()
                        continue
                    if not alive:
                        break
                    wait_s = max(0.01, heartbeat_s - (time.monotonic() - last_sent))
                    try:
                        await asyncio.wait_for(wakeup.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        yield format_sse_ping()
                        last_sent = time.monotonic()
            finally:
                if client is not None:
                    try:
                        with anyio.CancelScope(shield=True):
                            await anyio.to_thread.run_sync(hub_kernel.sse_hub.unsubscribe, client)
                    except BaseException:
                        hub_kernel.sse_hub.unsubscribe(client)

        return StreamingResponse(
            _stream_frames(),
            media_type="text/event-stream; charset=utf-8",
            headers=sse_headers,
        )

    # 4. Unified `/api` & `/api/*` delegate (micro-kernel router + legacy `/api/v1/hub/*`)
    async def _dispatch_api(request: Request) -> Response:
        headers = _headers_from_scope(request.scope)
        remote_addr = _remote_addr_from_scope(request.scope)
        method = request.method.upper()
        _, _, norm_path, raw_norm_path = _paths_from_scope(request.scope)

        try:
            ct_media = (headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            is_stage_binary_upload = (
                method == "POST"
                and norm_path == "/api/plugins/jobs/stage"
                and ct_media in _STAGE_BINARY_CONTENT_TYPES
            )
            _check_security(
                request.scope,
                headers=headers,
                check_csrf=(method != "OPTIONS"),
                require_json_if_body=(method in ("POST", "PUT", "PATCH", "DELETE")),
                allow_binary_content_types=is_stage_binary_upload,
            )

            if method == "OPTIONS" and norm_path.startswith("/api/"):
                return Response(content=b"", status_code=204, headers=dict(_CORS_PREFLIGHT_HEADERS))

            raw_qs = (request.scope.get("query_string") or b"").decode("latin-1")
            values = parse_qs(raw_qs, keep_blank_values=True)
            if any(len(v) != 1 for v in values.values()):
                raise ValueError("Duplicate query parameters")
            query = {k: v[0] for k, v in values.items()}

            async def _read_json_obj() -> dict[str, Any]:
                if method not in ("POST", "PUT", "PATCH", "DELETE"):
                    return {}
                max_size = (
                    _MAX_SUBMIT_BODY_BYTES
                    if (norm_path.endswith("/submit") or norm_path == "/api/plugins/jobs/stage")
                    else _MAX_JSON_BODY_BYTES
                )
                raw_cl = (headers.get("content-length") or "").strip()
                if raw_cl.isdigit() and int(raw_cl) > max_size:
                    raise RouteError(413, "Payload Too Large", code="PAYLOAD_TOO_LARGE")
                chunks: list[bytes] = []
                total = 0
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_size:
                        raise RouteError(413, "Payload Too Large", code="PAYLOAD_TOO_LARGE")
                    chunks.append(chunk)
                raw_body = b"".join(chunks)
                if not raw_body:
                    return {}
                ct_raw = (headers.get("content-type") or "").strip()
                media_type = ct_raw.split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    raise RouteError(
                        415,
                        "Unsupported Media Type: expected application/json",
                        code="UNSUPPORTED_MEDIA_TYPE",
                    )
                parsed = json.loads(
                    raw_body.decode("utf-8"),
                    parse_constant=_reject_json_constant,
                    parse_float=_reject_non_finite_float,
                )
                if not isinstance(parsed, dict):
                    raise ValueError("Request body must be a JSON object")
                return parsed

            is_kernel_route = (
                norm_path in ("/api/me", "/api/plugins")
                or norm_path.startswith("/api/plugins/")
                or norm_path.startswith("/api/ai/")
                or norm_path.startswith("/api/preemption/")
            )
            if is_kernel_route:
                # Dual-auth raw stage archive download: `GET/HEAD /api/plugins/jobs/stages/:stageId/download`
                m_stage_dl = (
                    _STAGE_DOWNLOAD_PATH_RE.fullmatch(norm_path)
                    if method in ("GET", "HEAD")
                    else None
                )
                if m_stage_dl is not None:
                    dl_stage_id = m_stage_dl.group(1)
                    raw_stage_tok: str | None = None
                    auth_hdr_raw = str(headers.get("authorization") or "").strip()
                    if auth_hdr_raw.startswith("Bearer "):
                        cand_tok = auth_hdr_raw[7:].strip()
                        if STAGE_DOWNLOAD_TOKEN_RE.fullmatch(cand_tok):
                            raw_stage_tok = cand_tok

                    dl_auth_ctx: AuthContext | None = None
                    token_valid = False
                    if raw_stage_tok:
                        if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                            return _json_resp(
                                404,
                                err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404),
                            )
                        try:
                            token_valid = await anyio.to_thread.run_sync(
                                lambda: get_stage_store(hub_kernel).verify_download_token(
                                    raw_stage_tok, dl_stage_id
                                )
                            )
                        except Exception:
                            token_valid = False
                        if not token_valid:
                            return _json_resp(
                                401,
                                err_envelope("UNAUTHORIZED", "Invalid or expired stage download token", status=401),
                            )
                    else:
                        dl_auth_ctx = await anyio.to_thread.run_sync(_authenticate_request, headers, remote_addr)
                        if dl_auth_ctx is None:
                            return _json_resp(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))
                    if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                        return _json_resp(
                            404,
                            err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404),
                        )
                    blob_path, stage_meta = await anyio.to_thread.run_sync(
                        lambda: handle_stage_download(
                            hub_kernel,
                            dl_stage_id,
                            auth_user=dl_auth_ctx,
                            raw_token=raw_stage_tok if token_valid else None,
                        )
                    )
                    blob_size = int(blob_path.stat().st_size)
                    dl_headers = {
                        "Content-Length": str(blob_size),
                        "X-REXP-Stage-Sha256": str(stage_meta["stageId"]),
                        "Cache-Control": "private, no-store",
                        "X-Content-Type-Options": "nosniff",
                    }
                    if method == "HEAD":
                        return Response(
                            content=b"",
                            status_code=200,
                            media_type="application/gzip",
                            headers=dl_headers,
                        )

                    async def _stream_stage_blob() -> AsyncIterator[bytes]:
                        fh = await anyio.to_thread.run_sync(lambda: open(blob_path, "rb"))
                        try:
                            while True:
                                chunk = await anyio.to_thread.run_sync(fh.read, _STAGE_STREAM_CHUNK_BYTES)
                                if not chunk:
                                    break
                                yield chunk
                        finally:
                            await anyio.to_thread.run_sync(fh.close)

                    return StreamingResponse(
                        _stream_stage_blob(),
                        status_code=200,
                        media_type="application/gzip",
                        headers=dl_headers,
                    )

                # Zero-upload pre-check: `HEAD /api/plugins/jobs/stages/:stageId`
                m_stage_head = (
                    _STAGE_HEAD_PATH_RE.fullmatch(norm_path)
                    if method == "HEAD"
                    else None
                )
                if m_stage_head is not None:
                    auth_ctx = await anyio.to_thread.run_sync(_authenticate_request, headers, remote_addr)
                    if auth_ctx is None:
                        return _json_resp(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))
                    if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                        return _json_resp(
                            404,
                            err_envelope("NOT_FOUND", f"Not found: HEAD {norm_path}", status=404),
                        )
                    stage_meta = await anyio.to_thread.run_sync(
                        lambda: check_stage_head(hub_kernel, m_stage_head.group(1), auth_user=auth_ctx)
                    )
                    return Response(
                        content=b"",
                        status_code=200,
                        headers={
                            "Content-Length": "0",
                            "X-REXP-Stage-Sha256": str(stage_meta["stageId"]),
                            "Cache-Control": "no-store",
                            "X-Content-Type-Options": "nosniff",
                        },
                    )

                auth_ctx = await anyio.to_thread.run_sync(_authenticate_request, headers, remote_addr)
                if auth_ctx is None:
                    return _json_resp(401, err_envelope("UNAUTHORIZED", "Unauthorized", status=401))

                server_info = request.scope.get("server")
                server_port = (
                    server_info[1]
                    if isinstance(server_info, (tuple, list)) and len(server_info) >= 2
                    else port
                )
                eff_scheme = _effective_scheme(request.scope, headers, remote_addr)
                if (
                    isinstance(server_port, int)
                    and not isinstance(server_port, bool)
                    and 1 <= server_port <= 65535
                    and hub_kernel.runtime_port != server_port
                ):
                    hub_kernel.set_runtime_bind(
                        scheme=eff_scheme,
                        host=bind_host,
                        port=server_port,
                        insecure_tls=bool(hub_kernel.runtime_insecure_tls),
                    )
                req_meta: dict[str, Any] = {
                    "scheme": eff_scheme,
                    "port": server_port,
                    "remoteAddr": remote_addr,
                }

                # Streaming binary upload: `POST /api/plugins/jobs/stage`
                if is_stage_binary_upload:
                    if getattr(auth_ctx, "role", None) == "viewer":
                        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")
                    if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                        return _json_resp(
                            404,
                            err_envelope("NOT_FOUND", f"Not found: POST {norm_path}", status=404),
                        )
                    stage_store = await anyio.to_thread.run_sync(get_stage_store, hub_kernel)
                    max_stage = int(stage_store.max_stage_bytes)
                    raw_cl = (headers.get("content-length") or "").strip()
                    if raw_cl.isdigit() and int(raw_cl) > max_stage:
                        raise RouteError(
                            413,
                            f"Stage archive exceeds maximum size ({max_stage} bytes)",
                            code="STAGE_TOO_LARGE",
                        )

                    def _alloc_tmp() -> Path:
                        stage_store.tmp_dir.mkdir(parents=True, exist_ok=True)
                        fd, name = tempfile.mkstemp(
                            prefix=".asgi-stage.",
                            suffix=".tmp",
                            dir=str(stage_store.tmp_dir),
                        )
                        os.close(fd)
                        return Path(name)

                    tmp_path = await anyio.to_thread.run_sync(_alloc_tmp)
                    try:
                        fh = await anyio.to_thread.run_sync(lambda: open(tmp_path, "wb"))
                        total = 0
                        try:
                            async for chunk in request.stream():
                                if not chunk:
                                    continue
                                total += len(chunk)
                                if total > max_stage:
                                    raise RouteError(
                                        413,
                                        f"Stage archive exceeds maximum size ({max_stage} bytes)",
                                        code="STAGE_TOO_LARGE",
                                    )
                                await anyio.to_thread.run_sync(fh.write, chunk)
                        finally:
                            await anyio.to_thread.run_sync(fh.close)
                        req_meta["_raw_archive_path"] = str(tmp_path)
                        handled, payload = await anyio.to_thread.run_sync(
                            lambda: hub_kernel.router.dispatch(
                                "POST",
                                raw_norm_path,
                                query=query,
                                body={},
                                headers=headers,
                                user=auth_ctx,
                                meta=req_meta,
                            )
                        )
                    finally:
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    if not handled:
                        return _json_resp(
                            404,
                            err_envelope("NOT_FOUND", f"Not found: POST {norm_path}", status=404),
                        )
                    if isinstance(payload, HttpResponse):
                        return _http_response_to_fastapi(payload, head_only=False)
                    return _json_resp(200, payload if isinstance(payload, dict) else {"data": payload})

                body = await _read_json_obj()
                if method == "POST" and norm_path == "/api/plugins/jobs/wait":
                    if not hub_kernel.plugin_host.is_module_enabled("jobs"):
                        return _json_resp(
                            404,
                            err_envelope("NOT_FOUND", f"Not found: POST {norm_path}", status=404),
                        )
                    wait_payload = await _async_wait_jobs(
                        hub_kernel,
                        auth_ctx,
                        body,
                        is_disconnected=request.is_disconnected,
                    )
                    return _json_resp(200, wait_payload)
                dispatch_method = "GET" if method == "HEAD" else method
                handled, payload = await anyio.to_thread.run_sync(
                    lambda: hub_kernel.router.dispatch(
                        dispatch_method,
                        raw_norm_path,
                        query=query,
                        body=body,
                        headers=headers,
                        user=auth_ctx,
                        meta=req_meta,
                    )
                )
                if not handled:
                    return _json_resp(404, err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404))
                if isinstance(payload, HttpResponse):
                    return _http_response_to_fastapi(payload, head_only=(method == "HEAD"))
                resp = _json_resp(200, payload if isinstance(payload, dict) else {"data": payload})
                if method == "HEAD":
                    return Response(content=b"", status_code=200, media_type=resp.media_type, headers=dict(resp.headers))
                return resp

            if norm_path.startswith("/api/v1/hub/") and hub_api is not None:
                body = await _read_json_obj()
                auth_hdr = headers.get("authorization", "")
                token = auth_hdr[7:] if auth_hdr.startswith("Bearer ") else ""
                dispatch_method = "GET" if method == "HEAD" else method
                result = await anyio.to_thread.run_sync(
                    lambda: hub_api.dispatch(dispatch_method, norm_path, query, body, token=token)
                )
                resp = _json_resp(200, result)
                if method == "HEAD":
                    return Response(content=b"", status_code=200, media_type=resp.media_type, headers=dict(resp.headers))
                return resp

            return _json_resp(404, err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404))
        except RouteError as exc:
            return _json_resp(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))
        except HubError as exc:
            return _json_resp(exc.status, {"error": exc.message})
        except PermissionError as exc:
            return _json_resp(403, {"error": str(exc) or "Operation not permitted"})
        except FileNotFoundError as exc:
            return _json_resp(404, {"error": str(exc) or "Resource not found"})
        except ValueError as exc:
            return _json_resp(400, {"error": str(exc)})
        except Exception as exc:
            safe_msg = _SECRET_TRACE_RE.sub(r"\1<REDACTED>", f"{type(exc).__name__}: {exc}")
            _LOG.exception("Unhandled Hub ASGI error on %s %s: %s", method, norm_path, safe_msg)
            return _json_resp(500, {"error": "Hub internal error; inspect service logs"})

    app.add_api_route(
        "/api",
        _dispatch_api,
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    app.add_api_route(
        "/api/{rest:path}",
        _dispatch_api,
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )

    # 5. Static SPA (`web/dist`) fallback
    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"])
    async def serve_spa(request: Request, full_path: str = "") -> Response:
        headers = _headers_from_scope(request.scope)
        try:
            _check_security(request.scope, headers=headers)
        except RouteError as exc:
            return _json_resp(exc.status, err_envelope(exc.code, exc.message, status=exc.status, details=exc.details))

        raw_path, clean_path, norm_path, _ = _paths_from_scope(request.scope)
        if (
            norm_path == "/api"
            or norm_path.startswith("/api/")
            or norm_path == "/mcp"
            or norm_path.startswith("/mcp/")
        ):
            method = request.method.upper()
            resp = _json_resp(404, err_envelope("NOT_FOUND", f"Not found: {method} {norm_path}", status=404))
            if method == "HEAD":
                return Response(content=b"", status_code=404, media_type=resp.media_type, headers=dict(resp.headers))
            return resp
        if (
            "%00" in raw_path.lower()
            or "\x00" in clean_path
            or "\\" in clean_path
            or raw_path.startswith("//")
            or clean_path.startswith("//")
        ):
            return _json_resp(400, err_envelope("INVALID_PATH", "Invalid static asset path", status=400))

        rel = clean_path.lstrip("/") or "index.html"
        if _WIN_DRIVE_RE.match(rel) or PureWindowsPath(rel).drive:
            return _json_resp(400, err_envelope("INVALID_PATH", "Invalid static asset path", status=400))

        root_dir = explicit_web_root if (explicit_web_root and (explicit_web_root / "index.html").is_file()) else resolve_web_root()
        has_ext = "." in (Path(rel).name if rel else "")
        head_only = request.method.upper() == "HEAD"

        def _bytes_resp(data: bytes, content_type: str, cache_control: str) -> Response:
            return Response(
                content=b"" if head_only else data,
                status_code=200,
                media_type=content_type,
                headers={
                    "Cache-Control": cache_control,
                    "X-Content-Type-Options": "nosniff",
                    "Content-Length": str(len(data)),
                },
            )

        if root_dir is None:
            if not has_ext or clean_path in ("/", "/index.html"):
                return _bytes_resp(_FALLBACK_HTML, "text/html; charset=utf-8", "no-store")
            return _json_resp(404, err_envelope("NOT_FOUND", f"Asset not found: {clean_path}", status=404))

        try:
            candidate = (root_dir / rel).resolve()
        except OSError:
            return _json_resp(400, err_envelope("INVALID_PATH", "Invalid static asset path", status=400))

        if candidate.is_relative_to(root_dir) and candidate.is_file():
            assets_dir = (root_dir / "assets").resolve()
            is_hashed = candidate.is_relative_to(assets_dir)
            cache = "public, max-age=31536000, immutable" if is_hashed else "no-store"
            return _bytes_resp(candidate.read_bytes(), _content_type_for(candidate), cache)

        if not has_ext or clean_path in ("/", "/index.html"):
            index_file = root_dir / "index.html"
            return _bytes_resp(index_file.read_bytes(), "text/html; charset=utf-8", "no-store")

        return _json_resp(404, err_envelope("NOT_FOUND", f"Asset not found: {clean_path}", status=404))

    return app


def serve_hub_asgi(
    hub_dir: str,
    host: str = "127.0.0.1",
    port: int = 8800,
    *,
    cert: str | None = None,
    key: str | None = None,
    allow_http: bool = False,
    verify_tls: bool = True,
    config_path: str | None = None,
    plugins_config_path: str | None = None,
    mock_mode: bool = False,
    monitoring_mode: str | None = None,
    standby_grace_s: float | None = None,
    allowed_hosts: list[str] | tuple[str, ...] | None = None,
    log_level: str = "warning",
) -> None:
    """Serve the REXP Hub over FastAPI + Uvicorn + official FastMCP Streamable HTTP."""
    import uvicorn

    clean_host = _normalize_bind_host(host)
    if clean_host not in ("localhost", "127.0.0.1", "::1") and not cert and not allow_http:
        raise ValueError("Non-loopback binding requires TLS or --allow-http for an explicitly trusted private network")
    if bool(cert) != bool(key):
        raise ValueError("Provide both --tls-cert and --tls-key")

    app = create_hub_asgi_app(
        hub_dir,
        host=clean_host,
        port=port,
        verify_tls=verify_tls,
        config_path=config_path,
        plugins_config_path=plugins_config_path,
        mock_mode=mock_mode,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace_s,
        allowed_hosts=allowed_hosts,
    )
    app.state.hub_kernel.set_runtime_bind(
        scheme="https" if cert else "http",
        host=clean_host,
        port=port,
        insecure_tls=bool(cert and not verify_tls),
    )
    _warn_if_insecure_exposure(clean_host, port, app.state.hub_kernel)
    uvicorn.run(
        app,
        host=clean_host,
        port=port,
        ssl_certfile=cert,
        ssl_keyfile=key,
        log_level=log_level,
        access_log=False,
        proxy_headers=False,
    )
