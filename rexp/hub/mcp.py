"""Single-entry Central Hub MCP server (stdio) aligned with Streamable HTTP `/mcp`.

Exposes all 32 unified Open Micro-Kernel tools (1:1 parity with `ai_mcp.py` and `asgi.py`)
alongside legacy Node-Agent tools by default (`include_legacy=True`) for full backward compatibility.
Pass `include_legacy=False` to expose only the 32 unified micro-kernel tools.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Mapping, Optional, Union

try:
    from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr
except ImportError:  # pragma: no cover - defensive fallback
    StrictBool = bool  # type: ignore[misc, assignment]
    StrictInt = int  # type: ignore[misc, assignment]
    StrictFloat = float  # type: ignore[misc, assignment]
    StrictStr = str  # type: ignore[misc, assignment]

from rexp.hub.client import HubClient, HubClientError
from rexp.hub.plugins.modules import ai_mcp as _ai_mcp

_StrictNumber = Union[StrictInt, StrictFloat]


def _schema_prop_to_strict_type(prop_schema: Mapping[str, Any]) -> Any:
    expected = prop_schema.get("type")
    if expected == "string":
        return StrictStr
    if expected == "integer":
        return StrictInt
    if expected == "number":
        return _StrictNumber
    if expected == "boolean":
        return StrictBool
    if expected == "array":
        item_schema = prop_schema.get("items") if isinstance(prop_schema.get("items"), Mapping) else {}
        item_type = item_schema.get("type")
        if item_type == "string":
            return list[StrictStr]
        if item_type == "integer":
            return list[StrictInt]
        if item_type == "number":
            return list[_StrictNumber]
        if item_type == "boolean":
            return list[StrictBool]
        if item_type == "object":
            return list[dict[str, Any]]
        return list[Any]
    if expected == "object":
        ap = prop_schema.get("additionalProperties")
        if isinstance(ap, Mapping) and ap.get("type") == "string":
            return dict[str, StrictStr]
        return dict[str, Any]
    return Any


def _build_strict_signature_for_tool(tool_name: str, return_annotation: Any) -> tuple[inspect.Signature, dict[str, Any]]:
    spec = _ai_mcp._TOOLS_BY_NAME.get(tool_name) or {}
    schema = spec.get("inputSchema") if isinstance(spec.get("inputSchema"), Mapping) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
    required_set = set(schema.get("required") or ())

    params: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {"return": return_annotation}
    ordered_keys = [k for k in props if k in required_set] + [k for k in props if k not in required_set]
    for key in ordered_keys:
        prop_schema = props[key] if isinstance(props[key], Mapping) else {}
        py_type = _schema_prop_to_strict_type(prop_schema)
        if key in required_set:
            annotations[key] = py_type
            params.append(
                inspect.Parameter(
                    key,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=py_type,
                )
            )
        else:
            default_val = prop_schema.get("default", None)
            opt_type = Optional[py_type]
            annotations[key] = opt_type
            params.append(
                inspect.Parameter(
                    key,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=default_val,
                    annotation=opt_type,
                )
            )
    return inspect.Signature(params, return_annotation=return_annotation), annotations


def _tool_annotations_dict(tool_name: str) -> dict:
    helper = getattr(_ai_mcp, "get_mcp_tool_annotations_dict", None)
    if callable(helper):
        return dict(helper(tool_name))
    spec = next((s for s in _ai_mcp.MCP_TOOL_SPECS if s["name"] == tool_name), None) or {}
    return dict(spec.get("annotations") or {})


def _tool_description(tool_name: str) -> str:
    helper = getattr(_ai_mcp, "get_mcp_tool_description", None)
    if callable(helper):
        return str(helper(tool_name))
    spec = next((s for s in _ai_mcp.MCP_TOOL_SPECS if s["name"] == tool_name), None) or {}
    return str(spec.get("description") or "")


def _tool_input_schema(tool_name: str) -> dict:
    return _ai_mcp.get_mcp_tool_input_schema(tool_name)


def build_hub_mcp(
    *,
    base_url: str | None = None,
    verify_tls: bool | None = None,
    include_legacy: bool = True,
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    mcp = FastMCP("rexp-lab-hub")

    def _client() -> HubClient:
        return HubClient(
            base_url=base_url,
            token=token,
            verify_tls=verify_tls,
            extra_headers=extra_headers,
        )

    def _unified_tool(tool_name: str):
        base_decorator = mcp.tool(
            name=tool_name,
            description=_tool_description(tool_name),
            annotations=ToolAnnotations(**_tool_annotations_dict(tool_name)),
        )

        def _register(fn):
            sig = inspect.signature(fn)
            strict_sig, strict_anns = _build_strict_signature_for_tool(tool_name, dict)

            @functools.wraps(fn)
            def _validated(*args, **kwargs):
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                clean_args = {k: v for k, v in bound.arguments.items() if v is not None}
                _, validation_err = _ai_mcp.validate_mcp_tool_arguments(tool_name, clean_args)
                if validation_err is not None:
                    raise ValueError(f"INVALID_PARAMS: {validation_err}")
                return fn(*args, **kwargs)

            _validated.__signature__ = strict_sig  # type: ignore[attr-defined]
            _validated.__annotations__ = strict_anns
            registered = base_decorator(_validated)
            tool_obj = mcp._tool_manager.get_tool(tool_name)
            if tool_obj is not None:
                tool_obj.parameters = _tool_input_schema(tool_name)
            return registered

        return _register

    # ---------------- 32 Unified Open Micro-Kernel Tools (1:1 with Streamable HTTP `/mcp` & `asgi.py`) ----------------

    @_unified_tool("monitor_snapshot")
    def monitor_snapshot(min_free_vram_gb: Optional[float] = None) -> dict:
        return _client().monitor_snapshot(min_free_vram_gb=min_free_vram_gb)

    @_unified_tool("node_health_check")
    def node_health_check(node_id: str) -> dict:
        return _client().node_health_check(node_id)

    @_unified_tool("slurm_capabilities")
    def slurm_capabilities(
        min_free_vram_gb: Optional[float] = None,
        include_env: StrictBool = False,
    ) -> dict:
        return _client().slurm_capabilities(
            min_free_vram_gb=min_free_vram_gb,
            include_env=bool(include_env),
        )

    @_unified_tool("slurm_jobs")
    def slurm_jobs() -> dict:
        return _client().slurm_jobs()

    @_unified_tool("slurm_history")
    def slurm_history(limit: Optional[int] = 50) -> dict:
        return _client().slurm_history(limit=50 if limit is None else limit)

    @_unified_tool("slurm_job_logs")
    def slurm_job_logs(job_id: str, lines: int = 200, stream: str = "stdout") -> dict:
        return _client().slurm_job_logs(job_id, lines=lines, stream=stream)

    @_unified_tool("slurm_container_images")
    def slurm_container_images(refresh: StrictBool = False) -> dict:
        return _client().slurm_containers(refresh=refresh)

    @_unified_tool("slurm_wait_jobs")
    def slurm_wait_jobs(
        job_ids: list[str],
        timeout_seconds: Optional[float] = 60.0,
        poll_interval_seconds: Optional[float] = 2.0,
        mode: str = "any",
    ) -> dict:
        return _client().slurm_wait_jobs(
            job_ids,
            timeout_seconds=60.0 if timeout_seconds is None else timeout_seconds,
            poll_interval_seconds=2.0 if poll_interval_seconds is None else poll_interval_seconds,
            mode=mode,
        )

    @_unified_tool("slurm_submit_job")
    def slurm_submit_job(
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
        inline_files: Optional[list[dict]] = None,
        project: Optional[str] = None,
        container_image: Optional[str] = None,
        container_mounts: Optional[list[str]] = None,
        container_workdir: Optional[str] = None,
        container_writable: Optional[StrictBool] = None,
        container_remap_root: Optional[StrictBool] = None,
        container_name: Optional[str] = None,
        container_save: Optional[str] = None,
        container_mount_home: Optional[StrictBool] = None,
    ) -> dict:
        return _client().slurm_submit_job(
            name=name,
            command=command,
            job_kind=job_kind,
            partition=partition,
            nodelist=nodelist,
            candidate_nodes=candidate_nodes,
            exclude_nodes=exclude_nodes,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            features=features,
            exclude_features=exclude_features,
            cpus=cpus,
            mem_mb=mem_mb,
            time_limit=time_limit,
            enforce_nvlink=enforce_nvlink,
            workdir=workdir,
            signal_before_end=signal_before_end,
            extra_env=extra_env,
            stage_id=stage_id,
            stage_target_dir=stage_target_dir,
            inline_files=inline_files,
            project=project,
            container_image=container_image,
            container_mounts=container_mounts,
            container_workdir=container_workdir,
            container_writable=container_writable,
            container_remap_root=container_remap_root,
            container_name=container_name,
            container_save=container_save,
            container_mount_home=container_mount_home,
        )

    @_unified_tool("slurm_import_container_image")
    def slurm_import_container_image(
        image: str,
        name: Optional[str] = None,
        target_dir: Optional[str] = None,
        node: Optional[str] = None,
        partition: Optional[str] = None,
    ) -> dict:
        return _client().slurm_import_container_image(
            image=image,
            name=name,
            target_dir=target_dir,
            node=node,
            partition=partition,
        )

    @_unified_tool("slurm_stage_files")
    def slurm_stage_files(
        files: list[dict],
        label: Optional[str] = None,
        ttlSeconds: Optional[int] = None,
    ) -> dict:
        return _client().slurm_stage_files(files, label=label, ttl_seconds=ttlSeconds)

    @_unified_tool("slurm_cancel_job")
    def slurm_cancel_job(job_id: str, confirm: StrictBool = False) -> dict:
        if not isinstance(confirm, bool):
            raise ValueError(f"confirm must be a boolean when cancelling Slurm job {job_id}")
        try:
            return _client().slurm_cancel(job_id, only_if_own_pending=(confirm is not True))
        except HubClientError as exc:
            if exc.status == 409:
                msg = exc.message or f"Confirmation required to cancel Slurm job {job_id}"
                if "CONFIRMATION_REQUIRED" not in msg:
                    msg = f"CONFIRMATION_REQUIRED: {msg}"
                raise ValueError(msg) from exc
            raise

    @_unified_tool("slurm_update_job")
    def slurm_update_job(
        job_id: str,
        nodelist: Optional[list[str]] = None,
        candidate_nodes: Optional[list[str]] = None,
        exclude_nodes: Optional[list[str]] = None,
        partition: Optional[str] = None,
        time_limit: Optional[str] = None,
    ) -> dict:
        return _client().slurm_update_job(
            job_id,
            nodelist=nodelist,
            candidate_nodes=candidate_nodes,
            exclude_nodes=exclude_nodes,
            partition=partition,
            time_limit=time_limit,
        )

    @_unified_tool("slurm_reserve_node")
    def slurm_reserve_node(
        node: str,
        project: Optional[str] = None,
        note: Optional[str] = None,
        release: StrictBool = False,
    ) -> dict:
        reserve_err = _ai_mcp.validate_slurm_reserve_args(project, note, release)
        if reserve_err is not None:
            raise ValueError(f"INVALID_PARAMS: {reserve_err}")
        if release is True:
            return _client().slurm_release_reservation(node)
        return _client().slurm_reserve_node(node, str(project).strip(), note=note)

    @_unified_tool("slurm_drain_gpu")
    def slurm_drain_gpu(
        node: str,
        gpu_index: int,
        reason: str = "operator_excluded",
        kind: str = "manual",
        index_space: str = "physical",
    ) -> dict:
        return _client().slurm_drain_gpu(node, gpu_index, reason, kind=kind, index_space=index_space)

    @_unified_tool("slurm_resume_gpu")
    def slurm_resume_gpu(
        node: str,
        gpu_index: int,
        force: StrictBool = False,
        index_space: str = "physical",
    ) -> dict:
        return _client().slurm_resume_gpu(node, gpu_index, force=force, index_space=index_space)

    @_unified_tool("slurm_report_job")
    def slurm_report_job(
        job_id: str,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
        metrics: Optional[dict] = None,
    ) -> dict:
        return _client().slurm_report_job(job_id, progress=progress, stage=stage, message=message, metrics=metrics)

    @_unified_tool("cloud_instances")
    def cloud_instances() -> dict:
        return _client().cloud_instances()

    @_unified_tool("cloud_wallet")
    def cloud_wallet(provider: str) -> dict:
        return _client().cloud_wallet(provider)

    @_unified_tool("preemption_status")
    def preemption_status() -> dict:
        return _client().preemption_status()

    @_unified_tool("preemption_submit_borrow")
    def preemption_submit_borrow(
        name: str,
        command: str,
        node: Optional[str] = None,
        gpu_index: Optional[int] = None,
        workdir: Optional[str] = None,
        auto_requeue: StrictBool = True,
        env: Optional[dict[str, str]] = None,
    ) -> dict:
        return _client().preemption_submit_borrow(
            name=name,
            command=command,
            node=node,
            gpu_index=gpu_index,
            workdir=workdir,
            auto_requeue=auto_requeue,
            env=env,
        )

    @_unified_tool("preemption_cancel_borrow")
    def preemption_cancel_borrow(
        borrow_id: str,
        node: Optional[str] = None,
        confirm: StrictBool = False,
    ) -> dict:
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel borrow job {borrow_id}")
        bid = str(borrow_id).strip()
        if not bid or "/" in bid or ".." in bid:
            raise ValueError(f"Invalid borrow_id: {borrow_id!r}")
        return _client().preemption_cancel_borrow(bid, node=node)

    @_unified_tool("zone_storage_info")
    def zone_storage_info(zone: Optional[str] = None, refresh: StrictBool = False, subpath: Optional[str] = "") -> dict:
        return _client().zone_storage(zone=zone, refresh=refresh, subpath=subpath or None)

    @_unified_tool("zone_storage_update")
    def zone_storage_update(
        zone: str,
        mount_path: str,
        probe_node: Optional[str] = None,
        note: Optional[str] = None,
    ) -> dict:
        return _client().zone_storage_update(zone, mount_path, probe_node=probe_node, note=note)

    @_unified_tool("zone_storage_reset")
    def zone_storage_reset(zone: str, confirm: StrictBool = False) -> dict:
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit admin confirmation to reset zone storage {zone}")
        return _client().zone_storage_reset(zone)

    @_unified_tool("scnet_hpc_queues")
    def scnet_hpc_queues(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
    ) -> dict:
        cli = _client()
        clusters_res = cli.scnet_hpc_clusters(cluster_id=clusterId)
        if not clusters_res.get("configured"):
            merged_unconf = dict(clusters_res)
            merged_unconf.setdefault("queues", [])
            return merged_unconf
        if not (clusters_res.get("clusters") or []) and not jobManagerId:
            merged_empty = dict(clusters_res)
            merged_empty.setdefault("queues", [])
            return merged_empty
        queues_res = cli.scnet_hpc_queues(cluster_id=clusterId, job_manager_id=jobManagerId)
        merged = dict(queues_res)
        merged.setdefault("regions", clusters_res.get("regions") or [])
        merged.setdefault("clusters", clusters_res.get("clusters") or [])
        return merged

    @_unified_tool("scnet_hpc_jobs")
    def scnet_hpc_jobs(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
        limit: Optional[int] = 50,
    ) -> dict:
        return _client().scnet_hpc_jobs(cluster_id=clusterId, job_manager_id=jobManagerId, limit=limit)

    @_unified_tool("scnet_hpc_submit")
    def scnet_hpc_submit(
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
    ) -> dict:
        return _client().scnet_hpc_submit(
            cluster_id=clusterId,
            queue=queue,
            cmd=cmd,
            work_dir=workDir,
            job_name=jobName,
            job_manager_id=jobManagerId,
            nnodes=nnodes,
            ppn=ppn,
            dcu=dcu,
            wall_time=wallTime,
            accelerator_type=acceleratorType,
            allow_low_ppn=allowLowPpn,
        )

    @_unified_tool("scnet_hpc_cancel")
    def scnet_hpc_cancel(
        clusterId: str,
        jobId: str,
        confirm: StrictBool = False,
        jobManagerId: Optional[str] = None,
    ) -> dict:
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel SCNet HPC job {jobId}")
        jid = str(jobId).strip()
        if not jid or "/" in jid or ".." in jid:
            raise ValueError(f"Invalid jobId: {jobId!r}")
        return _client().scnet_hpc_cancel(clusterId, jid, confirm=True, job_manager_id=jobManagerId)

    @_unified_tool("scnet_efile_ls")
    def scnet_efile_ls(
        clusterId: str,
        path: Optional[str] = None,
    ) -> dict:
        return _client().scnet_efile_ls(clusterId, path=path)

    @_unified_tool("cloud_slurm_attach")
    def cloud_slurm_attach(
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
    ) -> dict:
        prov = str(provider).strip().lower()
        if prov not in ("autodl", "scnet", "mornai"):
            raise ValueError(f"Unsupported cloud provider: {provider!r}")
        inst = str(instance_id).strip()
        if not inst or "/" in inst or "\\" in inst or ".." in inst:
            raise ValueError(f"Invalid instance_id: {instance_id!r}")
        return _client().cloud_slurm_attach(
            prov,
            inst,
            node_name=node_name,
            partition=partition,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            jump_host=jump_host,
            ssh_key=ssh_key,
            host=host,
            port=port,
            user=user,
        )

    @_unified_tool("cloud_slurm_detach")
    def cloud_slurm_detach(
        provider: str,
        instance_id: str,
        confirm: StrictBool = False,
    ) -> dict:
        if confirm is not True:
            raise ValueError(
                f"Pass confirm=True after explicit admin confirmation to detach cloud instance {provider}/{instance_id}"
            )
        prov = str(provider).strip().lower()
        if prov not in ("autodl", "scnet", "mornai"):
            raise ValueError(f"Unsupported cloud provider: {provider!r}")
        inst = str(instance_id).strip()
        if not inst or "/" in inst or "\\" in inst or ".." in inst:
            raise ValueError(f"Invalid instance_id: {instance_id!r}")
        return _client().cloud_slurm_detach(prov, inst, confirm=True)

    if include_legacy:
        @mcp.tool()
        def hub_session() -> dict:
            """Legacy: Return the authenticated Hub user, role, and session expiration."""
            return _client().me()

        @mcp.tool()
        def cluster_overview(include_resources: bool = True) -> dict:
            """Legacy: List all registered lab compute nodes via Node-Agent API."""
            return _client().overview(include_resources=include_resources)

        @mcp.tool()
        def cluster_runs(status: str = "all", search: str = "", limit_per_node: int = 20, mine: bool = False) -> dict:
            """Legacy: Aggregate experiments across all online lab nodes."""
            return _client().cluster_runs(status=status, search=search, limit_per_node=limit_per_node, mine=mine)

        @mcp.tool()
        def node_resources(node_id: str) -> dict:
            """Legacy: Inspect live GPU/NPU utilization on a Node-Agent host."""
            return _client().node_resources(node_id)

        @mcp.tool()
        def node_assets(node_id: str) -> dict:
            """Legacy: List platform-managed models and datasets on a Node-Agent host."""
            return _client().node_assets(node_id)

        @mcp.tool()
        def node_runs(node_id: str, page: int = 1, page_size: int = 30, status: str = "all", search: str = "", mine: bool = False) -> dict:
            """Legacy: List paginated experiments on a Node-Agent host."""
            return _client().node_runs(node_id, page=page, page_size=page_size, status=status, search=search, mine=mine)

        @mcp.tool()
        def node_queue(node_id: str, page: int = 1, page_size: int = 30, mine: bool = False) -> dict:
            """Legacy: Inspect a node's dispatch queue."""
            return _client().node_queue(node_id, page=page, page_size=page_size, mine=mine)

        @mcp.tool()
        def run_detail(node_id: str, run_id: str) -> dict:
            """Legacy: Inspect detailed status for a Node-Agent run."""
            return _client().node_run(node_id, run_id)

        @mcp.tool()
        def run_logs(node_id: str, run_id: str, lines: int = 100) -> dict:
            """Legacy: Read tail logs of an experiment on a Node-Agent host."""
            return _client().node_logs(node_id, run_id, lines=lines)

        @mcp.tool()
        def run_results(node_id: str, run_id: str) -> dict:
            """Legacy: Read evaluation metrics and output listing for a Node-Agent run."""
            return _client().node_run_results(node_id, run_id)

        @mcp.tool()
        def run_read_file(node_id: str, run_id: str, path: str, max_bytes: int = 262144) -> dict:
            """Legacy: Read a file inside a Node-Agent run directory."""
            return _client().node_read_file(node_id, run_id, path, max_bytes=max_bytes)

        @mcp.tool()
        def run_evaluate(node_id: str, run_id: str, script: Optional[str] = None) -> dict:
            """Legacy: Run evaluation script(s) for one of your runs on the target node."""
            return _client().node_evaluate(node_id, run_id, script=script)

        @mcp.tool()
        def run_analyze(node_id: str, run_id: str, script: Optional[str] = None) -> dict:
            """Legacy: Run analysis script(s) for one of your runs on the target node."""
            return _client().node_analyze(node_id, run_id, script=script)

        @mcp.tool()
        def tune_searches(node_id: str = "all", mine: bool = False) -> dict:
            """Legacy: List Ray Tune parameter searches across all nodes (node_id='all') or on a specific node."""
            if not node_id or node_id == "all":
                return _client().cluster_tune(mine=mine)
            return _client().node_tune_list(node_id, mine=mine)

        @mcp.tool()
        def tune_summary(node_id: str, run_id: str) -> dict:
            """Legacy: Inspect Ray Tune search summary, objective metrics, trial status counts, and Pareto IDs."""
            return _client().node_tune_summary(node_id, run_id)

        @mcp.tool()
        def tune_trials(
            node_id: str,
            run_id: str,
            page: int = 1,
            page_size: int = 30,
            sort: str = "default",
            status: str = "all",
            query: str = "",
            active: bool = False,
        ) -> dict:
            """Legacy: Read paginated Ray Tune trials (set active=True for currently RUNNING/PAUSING trials)."""
            return _client().node_tune_trials(
                node_id, run_id, page=page, page_size=page_size, sort=sort, status=status, query=query, active=active
            )

        @mcp.tool()
        def tune_trial_detail(node_id: str, run_id: str, trial_id: str) -> dict:
            """Legacy: Inspect full parameters, metric history, and timing for a single Ray Tune trial."""
            return _client().node_tune_trial(node_id, run_id, trial_id)

        @mcp.tool()
        def tune_policy(node_id: str, run_id: str, yield_to_normal: bool) -> dict:
            """Legacy: Toggle yield_to_normal on a Ray Tune search (owner or admin)."""
            return _client().node_tune_policy(node_id, run_id, yield_to_normal)

        @mcp.tool()
        def preview_placement(
            config_file: Optional[str] = None,
            gpu_count: Optional[int] = None,
            gpu_model: Optional[str] = None,
            min_vram_gb: float = 0.0,
            environment: Optional[str] = None,
        ) -> dict:
            """Legacy: Dry-run cross-node smart placement to see which lab server matches the requested GPU model/VRAM/environment."""
            return _client().preview_placement(
                config_file=config_file,
                gpu_count=gpu_count,
                gpu_model=gpu_model,
                min_vram_gb=min_vram_gb,
                environment=environment,
            )

        @mcp.tool()
        def submit_experiment(node_id: str, project_dir: str, config_file: str, version: str = "v1") -> dict:
            """Legacy: Submit a local experiment project to a target node (or pass node_id='auto' for Hub smart node selection)."""
            return _client().submit(node_id, project_dir, config_file, version=version)

        @mcp.tool()
        def manage_run(node_id: str, run_id: str, action: str, confirm: StrictBool = False) -> dict:
            """Legacy: Manage a Node-Agent run."""
            if action in ("cancel", "clean") and confirm is not True:
                raise ValueError(f"Pass confirm=True after explicit user confirmation to {action} {node_id}/{run_id}")
            return _client().node_run_action(node_id, run_id, action, confirm=confirm)

        @mcp.tool()
        def admin_set_priority(node_id: str, run_id: str, priority: int) -> dict:
            """Legacy: Admin-only: set scheduling priority (-100 to 100; smaller runs sooner) on a node."""
            return _client().set_priority(node_id, run_id, priority)

        @mcp.tool()
        def admin_priority_plan(node_id: str, run_id: str) -> dict:
            """Legacy: Admin-only: preview a safe checkpoint-based preemption plan for a queued GPU experiment."""
            return _client().priority_plan(node_id, run_id)

        @mcp.tool()
        def admin_expedite(node_id: str, run_id: str, confirmation: dict) -> dict:
            """Legacy: Admin-only: execute a previously previewed priority preemption plan."""
            return _client().expedite(node_id, run_id, confirmation)

        @mcp.tool()
        def admin_scheduler(node_id: str, action: Optional[str] = None, confirm_node_id: Optional[str] = None) -> dict:
            """Legacy: Inspect or (admin-only) start/stop a node's embedded scheduler. Stopping requires confirm_node_id."""
            return _client().scheduler(node_id, action, confirm_node_id=confirm_node_id)

        @mcp.tool()
        def admin_join_token(
            node_id: Optional[str] = None,
            description: str = "",
            ttl_seconds: int = 900,
        ) -> dict:
            """Legacy: Admin-only: mint a one-time onboarding join token and copy-paste command for a new server."""
            return _client().create_join_token(node_id=node_id, description=description, ttl_seconds=ttl_seconds)

    _orig_call_tool = mcp._tool_manager.call_tool

    async def _normalized_call_tool(
        name: str,
        arguments: dict,
        context=None,
        convert_result: bool = False,
    ):
        if name in _ai_mcp._TOOLS_BY_NAME:
            if arguments is None:
                raw_arguments: Mapping[str, Any] = {}
            elif isinstance(arguments, Mapping):
                raw_arguments = arguments
            else:
                from mcp.server.fastmcp.exceptions import ToolError as _FastMcpToolError

                raise _FastMcpToolError("INVALID_PARAMS: 'arguments' must be an object")
            norm_args, val_err = _ai_mcp.validate_mcp_tool_arguments(name, raw_arguments)
            if val_err is not None or norm_args is None:
                from mcp.server.fastmcp.exceptions import ToolError as _FastMcpToolError

                raise _FastMcpToolError(f"INVALID_PARAMS: {val_err or 'Invalid arguments'}")
            arguments = {k: v for k, v in norm_args.items() if v is not None}
        return await _orig_call_tool(name, arguments, context=context, convert_result=convert_result)

    mcp._tool_manager.call_tool = _normalized_call_tool  # type: ignore[method-assign]

    return mcp


def run_hub_mcp(*, base_url: str | None = None, verify_tls: bool | None = None, include_legacy: bool = True) -> None:
    mcp = build_hub_mcp(base_url=base_url, verify_tls=verify_tls, include_legacy=include_legacy)
    mcp.run(transport="stdio")
