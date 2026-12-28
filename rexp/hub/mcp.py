"""Single-entry Central Hub MCP server (stdio) aligned with Streamable HTTP `/mcp`.

Exposes all 26 unified Open Micro-Kernel tools (1:1 parity with `ai_mcp.py` and `asgi.py`)
alongside legacy Node-Agent tools by default (`include_legacy=True`) for full backward compatibility.
Pass `include_legacy=False` to expose only the 26 unified micro-kernel tools.
"""
from __future__ import annotations

from typing import Optional

try:
    from pydantic import StrictBool
except ImportError:  # pragma: no cover - defensive fallback
    StrictBool = bool  # type: ignore[misc, assignment]

from rexp.hub.client import HubClient


def build_hub_mcp(
    *,
    base_url: str | None = None,
    verify_tls: bool | None = None,
    include_legacy: bool = True,
):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("rexp-lab-hub")

    def _client() -> HubClient:
        return HubClient(base_url=base_url, verify_tls=verify_tls)

    # ---------------- 26 Unified Open Micro-Kernel Tools (1:1 with Streamable HTTP `/mcp` & `asgi.py`) ----------------

    @mcp.tool()
    def monitor_snapshot(min_free_vram_gb: Optional[float] = None) -> dict:
        """Return the unified real-time GPU/CPU/Slurm fleet snapshot, with optional real-time free-VRAM filtering (`min_free_vram_gb` in GiB)."""
        return _client().monitor_snapshot(min_free_vram_gb=min_free_vram_gb)

    @mcp.tool()
    def node_health_check(node_id: str) -> dict:
        """Run a zero-load read-only GPU health inspection (NVML, PCIe link with P8 idle power-saving awareness, ECC, row remapper)."""
        return _client().node_health_check(node_id)

    @mcp.tool()
    def slurm_capabilities(min_free_vram_gb: Optional[float] = None) -> dict:
        """List available Slurm partitions, nodes, GPU models, real-time free VRAM, and hardware features (fp16/bf16/fp8/fp4/nvlink/vram) for job selection."""
        return _client().slurm_capabilities(min_free_vram_gb=min_free_vram_gb)

    @mcp.tool()
    def slurm_jobs() -> dict:
        """List active Slurm jobs mapped onto canonical JOB_STATES alongside raw Slurm states."""
        return _client().slurm_jobs()

    @mcp.tool()
    def slurm_history(limit: Optional[int] = 50) -> dict:
        """Query recent finished Slurm accounting history (sacct)."""
        return _client().slurm_history(limit=50 if limit is None else limit)

    @mcp.tool()
    def slurm_job_logs(job_id: str, lines: int = 200, stream: str = "stdout") -> dict:
        """Tail stdout or stderr logs for an active or finished Slurm job."""
        return _client().slurm_job_logs(job_id, lines=lines, stream=stream)

    @mcp.tool()
    def slurm_submit_job(
        name: str,
        command: str = "",
        job_kind: str = "command",
        partition: Optional[str] = None,
        nodelist: Optional[list[str]] = None,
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
    ) -> dict:
        """Submit a Slurm command/interactive/experiment job with machine selection, precision features (fp16/bf16/fp8), and node/feature exclusion."""
        spec = {
            "job_kind": job_kind,
            "name": name,
            "command": command,
            "partition": partition,
            "nodelist": nodelist or [],
            "exclude_nodes": exclude_nodes or [],
            "gpu_type": gpu_type,
            "gpu_count": gpu_count,
            "features": features or [],
            "exclude_features": exclude_features or [],
            "cpus": cpus,
            "mem_mb": mem_mb,
            "time_limit": time_limit,
            "enforce_nvlink": enforce_nvlink,
            "workdir": workdir,
            "signal_before_end": signal_before_end,
            "extra_env": extra_env or {},
        }
        if job_kind == "interactive":
            return _client().slurm_interactive(spec)
        return _client().slurm_submit(spec)

    @mcp.tool()
    def slurm_cancel_job(job_id: str, confirm: StrictBool = False) -> dict:
        """Cancel an active Slurm job by job_id (requires confirm=True)."""
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel Slurm job {job_id}")
        return _client().slurm_cancel(job_id)

    @mcp.tool()
    def slurm_drain_gpu(
        node: str,
        gpu_index: int,
        reason: str = "operator_excluded",
        kind: str = "manual",
        index_space: str = "physical",
    ) -> dict:
        """Manually exclude a single GPU from Slurm scheduling (protected from Drain Guard auto-resume)."""
        return _client().slurm_drain_gpu(node, gpu_index, reason, kind=kind, index_space=index_space)

    @mcp.tool()
    def slurm_resume_gpu(
        node: str,
        gpu_index: int,
        force: StrictBool = False,
        index_space: str = "physical",
    ) -> dict:
        """Return a drained single GPU to Slurm scheduling (hardware_fault requires force=True)."""
        return _client().slurm_resume_gpu(node, gpu_index, force=force, index_space=index_space)

    @mcp.tool()
    def slurm_report_job(
        job_id: str,
        progress: Optional[float] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
        metrics: Optional[dict] = None,
    ) -> dict:
        """Report lightweight progress, stage, or scalar metrics for a running Slurm job."""
        return _client().slurm_report_job(job_id, progress=progress, stage=stage, message=message, metrics=metrics)

    @mcp.tool()
    def cloud_instances() -> dict:
        """List read-only cloud compute instances across configured AutoDL, SCNet, and MornAI providers."""
        return _client().cloud_instances()

    @mcp.tool()
    def cloud_wallet(provider: str) -> dict:
        """Query read-only balance and billing currency for a configured cloud provider (autodl | scnet | mornai)."""
        return _client().cloud_wallet(provider)

    @mcp.tool()
    def preemption_status() -> dict:
        """Query cluster-wide event-driven transparent GPU borrowing status, per-GPU states, borrowable jobs, and recent reclaim history."""
        return _client().preemption_status()

    @mcp.tool()
    def preemption_submit_borrow(
        name: str,
        command: str,
        node: Optional[str] = None,
        gpu_index: Optional[int] = None,
        workdir: Optional[str] = None,
        auto_requeue: StrictBool = True,
        env: Optional[dict[str, str]] = None,
    ) -> dict:
        """Submit a single-GPU transparent borrowable job that runs on idle/lent GPUs and is automatically frozen into host RAM upon Owner CUDA activity."""
        return _client().preemption_submit_borrow(
            name=name,
            command=command,
            node=node,
            gpu_index=gpu_index,
            workdir=workdir,
            auto_requeue=auto_requeue,
            env=env,
        )

    @mcp.tool()
    def preemption_cancel_borrow(
        borrow_id: str,
        node: Optional[str] = None,
        confirm: StrictBool = False,
    ) -> dict:
        """Safely cancel a borrowable job by borrow_id (enforcing NVIDIA #53 suspend-before-kill; requires confirm=True)."""
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel borrow job {borrow_id}")
        bid = str(borrow_id).strip()
        if not bid or "/" in bid or ".." in bid:
            raise ValueError(f"Invalid borrow_id: {borrow_id!r}")
        return _client().preemption_cancel_borrow(bid, node=node)

    @mcp.tool()
    def zone_storage_info(zone: Optional[str] = None, refresh: StrictBool = False, subpath: Optional[str] = None) -> dict:
        """Inspect Zone shared storage mount paths (/mnt/zone-shared), live mount health, disk usage, multi-level read-only listing, and HF_HUB_OFFLINE hints."""
        return _client().zone_storage(zone=zone, refresh=refresh, subpath=subpath or None)

    @mcp.tool()
    def zone_storage_update(
        zone: str,
        mount_path: str,
        probe_node: Optional[str] = None,
        note: Optional[str] = None,
    ) -> dict:
        """Admin-only: update and persist a Zone's shared storage configuration (mount_path, optional probe_node, optional note)."""
        return _client().zone_storage_update(zone, mount_path, probe_node=probe_node, note=note)

    @mcp.tool()
    def zone_storage_reset(zone: str, confirm: StrictBool = False) -> dict:
        """Admin-only: remove a Zone's custom shared storage override and restore defaults (requires confirm=True)."""
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit admin confirmation to reset zone storage {zone}")
        return _client().zone_storage_reset(zone)

    @mcp.tool()
    def scnet_hpc_queues(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
    ) -> dict:
        """Query read-only SCNet HPC/Slurm clusters and queues (freeNodes, totalNodes, maxCpus, maxDcu, maxWallTime). Auto-discovers authorized regions and jobManagerId when omitted."""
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

    @mcp.tool()
    def scnet_hpc_jobs(
        clusterId: Optional[str] = None,
        jobManagerId: Optional[str] = None,
        limit: Optional[int] = 50,
    ) -> dict:
        """List read-only SCNet HPC/Slurm jobs with state, queue, nodes, ppn, dcu, and workDir."""
        return _client().scnet_hpc_jobs(cluster_id=clusterId, job_manager_id=jobManagerId, limit=limit)

    @mcp.tool()
    def scnet_hpc_submit(
        clusterId: str,
        queue: str,
        cmd: str,
        workDir: str,
        jobName: Optional[str] = None,
        jobManagerId: Optional[str] = None,
        nnodes: int = 1,
        ppn: Optional[int] = None,
        dcu: int = 1,
        wallTime: Optional[str] = None,
        acceleratorType: Optional[str] = None,
        allowLowPpn: StrictBool = False,
    ) -> dict:
        """Submit an SCNet HPC/Slurm BW1000/DCU job via OpenAPI v2 (enforces ppn >= 15 by default unless allowLowPpn=True)."""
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

    @mcp.tool()
    def scnet_hpc_cancel(
        clusterId: str,
        jobId: str,
        confirm: StrictBool = False,
        jobManagerId: Optional[str] = None,
    ) -> dict:
        """Cancel an active SCNet HPC/Slurm job by jobId on clusterId (requires confirm=True)."""
        if confirm is not True:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel SCNet HPC job {jobId}")
        jid = str(jobId).strip()
        if not jid or "/" in jid or ".." in jid:
            raise ValueError(f"Invalid jobId: {jobId!r}")
        return _client().scnet_hpc_cancel(clusterId, jid, confirm=True, job_manager_id=jobManagerId)

    @mcp.tool()
    def scnet_efile_ls(
        clusterId: str,
        path: Optional[str] = None,
    ) -> dict:
        """List read-only entries in a remote SCNet HPC efile shared storage directory."""
        return _client().scnet_efile_ls(clusterId, path=path)

    @mcp.tool()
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
        """Admin-only: attach a running cloud compute instance (AutoDL / SCNet / MornAI) to Slurm (default partition zone-cloud) and register dashboard telemetry."""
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

    @mcp.tool()
    def cloud_slurm_detach(
        provider: str,
        instance_id: str,
        confirm: StrictBool = False,
    ) -> dict:
        """Admin-only: detach an attached cloud compute instance from Slurm and clean up tunnel and config entries (requires confirm=True)."""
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

    return mcp


def run_hub_mcp(*, base_url: str | None = None, verify_tls: bool | None = None, include_legacy: bool = True) -> None:
    mcp = build_hub_mcp(base_url=base_url, verify_tls=verify_tls, include_legacy=include_legacy)
    mcp.run(transport="stdio")
