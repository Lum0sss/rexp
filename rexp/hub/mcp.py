"""Single-entry Central Hub MCP server (stdio).

Allows AI Agents to inspect and manage experiments across all registered lab
compute nodes through one Central Hub configuration — newly onboarded servers
become available immediately via `node_id` without editing MCP client configs.
"""
from __future__ import annotations

from typing import Optional

from rexp.hub.client import HubClient


def build_hub_mcp(*, base_url: str | None = None, verify_tls: bool | None = None):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("rexp-hub")

    def _client() -> HubClient:
        return HubClient(base_url=base_url, verify_tls=verify_tls)

    @mcp.tool()
    def hub_session() -> dict:
        """Return the authenticated Hub user, role, and session expiration."""
        return _client().me()

    @mcp.tool()
    def cluster_overview(include_resources: bool = True) -> dict:
        """List all registered lab compute nodes, GPU model totals, busy/free cards, external occupants, and NAS paths."""
        return _client().overview(include_resources=include_resources)

    @mcp.tool()
    def cluster_runs(status: str = "all", search: str = "", limit_per_node: int = 20, mine: bool = False) -> dict:
        """Aggregate experiments across all online lab nodes (set mine=True for only your own runs; each run includes is_owner/can_manage)."""
        return _client().cluster_runs(status=status, search=search, limit_per_node=limit_per_node, mine=mine)

    @mcp.tool()
    def node_resources(node_id: str) -> dict:
        """Inspect live GPU/NPU utilization, VRAM, and occupying process usernames on a specific node."""
        return _client().node_resources(node_id)

    @mcp.tool()
    def node_assets(node_id: str) -> dict:
        """List platform-managed models, datasets, and shared NAS storage roots on a specific node."""
        return _client().node_assets(node_id)

    @mcp.tool()
    def node_runs(node_id: str, page: int = 1, page_size: int = 30, status: str = "all", search: str = "", mine: bool = False) -> dict:
        """List paginated experiments on a specific compute node (read-all by default; set mine=True for only your own)."""
        return _client().node_runs(node_id, page=page, page_size=page_size, status=status, search=search, mine=mine)

    @mcp.tool()
    def node_queue(node_id: str, page: int = 1, page_size: int = 30, mine: bool = False) -> dict:
        """Inspect a node's full dispatch queue, GPU model requests, reservations, and wait reasons."""
        return _client().node_queue(node_id, page=page, page_size=page_size, mine=mine)

    @mcp.tool()
    def run_detail(node_id: str, run_id: str) -> dict:
        """Inspect detailed status, checkpoint metadata, and management actions for a run."""
        return _client().node_run(node_id, run_id)

    @mcp.tool()
    def run_logs(node_id: str, run_id: str, lines: int = 100) -> dict:
        """Read tail logs (experiment.log and runner.err) of an experiment on a specific node."""
        return _client().node_logs(node_id, run_id, lines=lines)

    @mcp.tool()
    def run_results(node_id: str, run_id: str) -> dict:
        """Read structured evaluation metrics, inline analysis summaries, and output file listing for a run."""
        return _client().node_run_results(node_id, run_id)

    @mcp.tool()
    def run_read_file(node_id: str, run_id: str, path: str, max_bytes: int = 262144) -> dict:
        """Read a specific text/JSON file inside a run directory (e.g. 'evaluation/metrics.json', 'analysis/summary.md')."""
        return _client().node_read_file(node_id, run_id, path, max_bytes=max_bytes)

    @mcp.tool()
    def run_evaluate(node_id: str, run_id: str, script: Optional[str] = None) -> dict:
        """Run evaluation script(s) for one of your runs on the target node."""
        return _client().node_evaluate(node_id, run_id, script=script)

    @mcp.tool()
    def run_analyze(node_id: str, run_id: str, script: Optional[str] = None) -> dict:
        """Run analysis script(s) for one of your runs on the target node."""
        return _client().node_analyze(node_id, run_id, script=script)

    @mcp.tool()
    def tune_searches(node_id: str = "all", mine: bool = False) -> dict:
        """List Ray Tune parameter searches across all nodes (node_id='all') or on a specific node."""
        if not node_id or node_id == "all":
            return _client().cluster_tune(mine=mine)
        return _client().node_tune_list(node_id, mine=mine)

    @mcp.tool()
    def tune_summary(node_id: str, run_id: str) -> dict:
        """Inspect Ray Tune search summary, objective metrics, trial status counts, and Pareto IDs."""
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
        """Read paginated Ray Tune trials (set active=True for currently RUNNING/PAUSING trials)."""
        return _client().node_tune_trials(
            node_id, run_id, page=page, page_size=page_size, sort=sort, status=status, query=query, active=active
        )

    @mcp.tool()
    def tune_trial_detail(node_id: str, run_id: str, trial_id: str) -> dict:
        """Inspect full parameters, metric history, and timing for a single Ray Tune trial."""
        return _client().node_tune_trial(node_id, run_id, trial_id)

    @mcp.tool()
    def tune_policy(node_id: str, run_id: str, yield_to_normal: bool) -> dict:
        """Toggle yield_to_normal on a Ray Tune search (owner or admin)."""
        return _client().node_tune_policy(node_id, run_id, yield_to_normal)

    @mcp.tool()
    def preview_placement(
        config_file: Optional[str] = None,
        gpu_count: Optional[int] = None,
        gpu_model: Optional[str] = None,
        min_vram_gb: float = 0.0,
        environment: Optional[str] = None,
    ) -> dict:
        """Dry-run cross-node smart placement to see which lab server matches the requested GPU model/VRAM/environment."""
        return _client().preview_placement(
            config_file=config_file,
            gpu_count=gpu_count,
            gpu_model=gpu_model,
            min_vram_gb=min_vram_gb,
            environment=environment,
        )

    @mcp.tool()
    def submit_experiment(node_id: str, project_dir: str, config_file: str, version: str = "v1") -> dict:
        """Submit a local experiment project to a target node (or pass node_id='auto' for Hub smart node selection)."""
        return _client().submit(node_id, project_dir, config_file, version=version)

    @mcp.tool()
    def manage_run(node_id: str, run_id: str, action: str, confirm: bool = False) -> dict:
        """Manage a run: pause, resume, cancel, clean, or retry. Destructive cancel/clean require confirm=True."""
        if action in ("cancel", "clean") and not confirm:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to {action} {node_id}/{run_id}")
        return _client().node_run_action(node_id, run_id, action, confirm=confirm)

    @mcp.tool()
    def admin_set_priority(node_id: str, run_id: str, priority: int) -> dict:
        """Admin-only: set scheduling priority (-100 to 100; smaller runs sooner) on a node."""
        return _client().set_priority(node_id, run_id, priority)

    @mcp.tool()
    def admin_priority_plan(node_id: str, run_id: str) -> dict:
        """Admin-only: preview a safe checkpoint-based preemption plan for a queued GPU experiment."""
        return _client().priority_plan(node_id, run_id)

    @mcp.tool()
    def admin_expedite(node_id: str, run_id: str, confirmation: dict) -> dict:
        """Admin-only: execute a previously previewed priority preemption plan."""
        return _client().expedite(node_id, run_id, confirmation)

    @mcp.tool()
    def admin_scheduler(node_id: str, action: Optional[str] = None, confirm_node_id: Optional[str] = None) -> dict:
        """Inspect or (admin-only) start/stop a node's embedded scheduler. Stopping requires confirm_node_id."""
        return _client().scheduler(node_id, action, confirm_node_id=confirm_node_id)

    @mcp.tool()
    def admin_join_token(
        node_id: Optional[str] = None,
        description: str = "",
        ttl_seconds: int = 900,
    ) -> dict:
        """Admin-only: mint a one-time onboarding join token and copy-paste command for a new server."""
        return _client().create_join_token(node_id=node_id, description=description, ttl_seconds=ttl_seconds)

    # ---------------- Unified Open Micro-Kernel Tools (Monitor / Health / Slurm / Cloud) ----------------

    @mcp.tool()
    def monitor_snapshot() -> dict:
        """Return the unified real-time GPU/CPU/Slurm fleet snapshot, including stalled zombie GPUs, drained GPUs, and excluded faulty GPUs."""
        return _client().monitor_snapshot()

    @mcp.tool()
    def node_health_check(node_id: str) -> dict:
        """Run a zero-load read-only GPU health inspection (NVML, PCIe link with P8 idle power-saving awareness, ECC, row remapper)."""
        return _client().node_health_check(node_id)

    @mcp.tool()
    def slurm_capabilities() -> dict:
        """List available Slurm partitions, nodes, GPU models, and hardware features (fp16/bf16/fp8/fp4/nvlink/vram) for job selection."""
        return _client().slurm_capabilities()

    @mcp.tool()
    def slurm_jobs() -> dict:
        """List active Slurm jobs mapped onto canonical JOB_STATES alongside raw Slurm states."""
        return _client().slurm_jobs()

    @mcp.tool()
    def slurm_history(limit: int = 50) -> dict:
        """Query recent finished Slurm accounting history (sacct)."""
        return _client().slurm_history(limit=limit)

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
        enforce_nvlink: bool = False,
        workdir: Optional[str] = None,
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
        }
        if job_kind == "interactive":
            return _client().slurm_interactive(spec)
        return _client().slurm_submit(spec)

    @mcp.tool()
    def slurm_cancel_job(job_id: str, confirm: bool = False) -> dict:
        """Cancel an active Slurm job by job_id (requires confirm=True)."""
        if not confirm:
            raise ValueError(f"Pass confirm=True after explicit user confirmation to cancel Slurm job {job_id}")
        return _client().slurm_cancel(job_id)

    @mcp.tool()
    def slurm_drain_gpu(node: str, gpu_index: int, reason: str = "operator_excluded", kind: str = "manual") -> dict:
        """Manually exclude a single GPU from Slurm scheduling (protected from Drain Guard auto-resume)."""
        return _client().slurm_drain_gpu(node, gpu_index, reason, kind=kind)

    @mcp.tool()
    def slurm_resume_gpu(node: str, gpu_index: int, force: bool = False) -> dict:
        """Return a drained single GPU to Slurm scheduling (hardware_fault requires force=True)."""
        return _client().slurm_resume_gpu(node, gpu_index, force=force)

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

    return mcp


def run_hub_mcp(*, base_url: str | None = None, verify_tls: bool | None = None) -> None:
    mcp = build_hub_mcp(base_url=base_url, verify_tls=verify_tls)
    mcp.run(transport="stdio")
