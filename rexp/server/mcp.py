"""Server-native MCP server for local access to the platform (stdio).

Remote control in the SSH integration uses Handfree SSH MCP to invoke ``rexp``.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from rexp.core.paths import Paths
from rexp.server import services


def build_mcp(paths: Paths):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("rexp")

    @mcp.tool()
    def platform_info() -> dict:
        return services.platform_facts(paths)

    @mcp.tool()
    def platform_config() -> dict:
        return services.platform_config(paths)

    @mcp.tool()
    def skills() -> dict:
        return services.list_skills(paths)

    @mcp.tool()
    def skill_catalog() -> dict:
        return services.skill_catalog()

    @mcp.tool()
    def read_skill(name: str) -> dict:
        return services.read_skill(name)

    @mcp.tool()
    def status() -> dict:
        return services.status_summary(paths)

    @mcp.tool()
    def logs(run_id: str, lines: int = 50) -> dict:
        return services.run_logs(paths, run_id, lines)

    @mcp.tool()
    def env_show(name: str, refresh: bool = False) -> dict:
        return services.env_show(paths, name, refresh=refresh)

    @mcp.tool()
    def env_update(name: str, description: str) -> dict:
        return services.env_update(paths, name, description)

    @mcp.tool()
    def env_remove(name: str) -> dict:
        return services.env_remove(paths, name)

    @mcp.tool()
    def env_install_dependencies(name: str, research: bool = False, confirm: bool = False) -> dict:
        from rexp.server.dependencies import install_environment_dependencies

        if not confirm:
            raise ValueError("Review the environment, stop the scheduler and pass confirm=true")
        return install_environment_dependencies(paths, name, research=research)

    @mcp.tool()
    def scheduler_autostart(enabled: Optional[bool] = None) -> dict:
        """Show/set boot startup. Disabling does not stop current experiments."""
        from rexp.server import autostart
        return autostart.status(paths) if enabled is None else autostart.configure(paths, enabled)

    @mcp.tool()
    def node_schedule(enabled: Optional[bool] = None, latest_run_time: Optional[str] = None,
                      timezone: Optional[str] = None, pause_before_minutes: Optional[int] = None) -> dict:
        """Show/set the daily cutoff; does not start/stop the scheduler."""
        return services.node_schedule(paths, enabled=enabled, latest_run_time=latest_run_time,
                                      timezone=timezone, pause_before_minutes=pause_before_minutes)

    @mcp.tool()
    def node_gpu_limit(max_per_run: Optional[int] = None, unlimited: bool = False) -> dict:
        return services.node_gpu_limit(paths, max_per_run, unlimited=unlimited)

    @mcp.tool()
    def node_devices(allowed: Optional[list[str]] = None, all_devices: bool = False,
                     no_devices: bool = False) -> dict:
        """Show/set permitted devices, pinned to stable UUIDs. None reads current policy."""
        return services.node_devices(paths, allowed, all_devices=all_devices, no_devices=no_devices)

    @mcp.tool()
    def node_info() -> dict:
        return services.node_info(paths)

    @mcp.tool()
    def envs() -> list[dict]:
        return services.env_list(paths)

    @mcp.tool()
    def doctor() -> dict:
        return services.doctor_info(paths)

    @mcp.tool()
    def list_runs(project: Optional[str] = None, status: Optional[str] = None, limit: Optional[int] = None) -> dict:
        return {"runs": services.list_runs(paths, project=project, status=status, limit=limit)}

    @mcp.tool()
    def get_run(run_id: str) -> dict:
        run = services.get_run(paths, run_id)
        if run is None:
            raise ValueError(f"run not found: {run_id}")
        return run

    @mcp.tool()
    def clean_run(run_id: str, confirm: bool = False) -> dict:
        """Preview checkpoint/artifact sizes; confirm to clear both while preserving run history."""
        return services.clean_run(paths, run_id, confirm=confirm)

    @mcp.tool()
    def queue() -> dict:
        return services.queue_snapshot(paths)

    @mcp.tool()
    def metrics(run_id: str) -> dict:
        return services.run_metrics(paths, run_id)

    @mcp.tool()
    def parameter_searches() -> dict:
        from rexp.server.tuning import search_list
        return search_list(paths)

    @mcp.tool()
    def parameter_search(run_id: str) -> dict:
        from rexp.server.tuning import search_details
        return search_details(paths, run_id)

    @mcp.tool()
    def parameter_search_policy(run_id: str, yield_to_normal: bool) -> dict:
        """Set next-dispatch trial priority (yield=true: 1, false: 0). Running trials continue."""
        from rexp.server.tuning import set_search_policy
        return set_search_policy(paths, run_id, yield_to_normal)

    @mcp.tool()
    def analysis(run_id: str) -> dict:
        return services.run_analysis_result(paths, run_id)

    @mcp.tool()
    def projects() -> dict:
        return {"projects": services.list_projects(paths)}

    @mcp.tool()
    def check_project_dependencies(project: str, version: str, environment: str) -> dict:
        from rexp.server.dependencies import check_project_dependencies as check

        return check(paths, project, version, environment)

    @mcp.tool()
    def install_project_dependencies(
        project: str, version: str, environment: str, expected_sha256: str, confirm: bool = False,
    ) -> dict:
        from rexp.server.dependencies import install_project_dependencies as install

        if not confirm:
            raise ValueError("review check_project_dependencies first and pass confirm=true")
        return install(paths, project, version, environment, expected_sha256)

    @mcp.tool()
    def create_project(project: str, version: str = "v1", template: str = "default") -> dict:
        return services.create_project(paths, project, version, template)

    @mcp.tool()
    def upload_project(project: str, version: str, local_dir: str) -> dict:
        """Import files already present on the MCP server host. For cross-host files use SFTP first."""
        root = Path(local_dir)
        files = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(root)).replace("\\", "/")
                files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
        return services.upload_project_files(paths, project, version, files)

    @mcp.tool()
    def submit(project: str, version: str, config_path: str) -> dict:
        """Submit a config_path on the MCP server host; does not start the scheduler."""
        return services.submit_run(paths, project, version, config_path)

    @mcp.tool()
    def pause(run_id: str) -> dict:
        """Request a cooperative single-run pause, without stopping the scheduler."""
        return services.pause_run(paths, run_id)

    @mcp.tool()
    def resume(run_id: str) -> dict:
        return services.resume_run(paths, run_id)

    @mcp.tool()
    def cancel(run_id: str) -> dict:
        return services.cancel_run(paths, run_id)

    @mcp.tool()
    def retry(run_id: str, config_path: Optional[str] = None) -> dict:
        return services.retry_run(paths, run_id, config_path)

    @mcp.tool()
    def eval(run_id: str, evaluator: Optional[str] = None) -> dict:
        return services.eval_run(paths, run_id, evaluator)

    @mcp.tool()
    def analyze(run_id: str, script: Optional[str] = None) -> dict:
        return services.analyze_run(paths, run_id, script)


    @mcp.tool()
    def models() -> dict:
        return {"models": services.list_models(paths)}

    @mcp.tool()
    def get_model(name: str) -> dict:
        return services.get_model(paths, name)

    @mcp.tool()
    def add_model(name: str, source: Optional[str] = None, repo_id: Optional[str] = None, path: Optional[str] = None, description: Optional[str] = None) -> dict:
        return services.add_model(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)

    @mcp.tool()
    def update_model(name: str, description: Optional[str] = None, source: Optional[str] = None, repo_id: Optional[str] = None) -> dict:
        return services.update_model(paths, name, description=description, source=source, repo_id=repo_id)

    @mcp.tool()
    def remove_model(name: str) -> dict:
        return services.remove_model(paths, name)

    @mcp.tool()
    def retry_model(name: str) -> dict:
        return services.retry_model(paths, name, background=False)

    @mcp.tool()
    def datasets() -> dict:
        return {"datasets": services.list_datasets(paths)}

    @mcp.tool()
    def get_dataset(name: str) -> dict:
        return services.get_dataset(paths, name)

    @mcp.tool()
    def add_dataset(name: str, source: Optional[str] = None, repo_id: Optional[str] = None, path: Optional[str] = None, description: Optional[str] = None) -> dict:
        return services.add_dataset(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)

    @mcp.tool()
    def update_dataset(name: str, description: Optional[str] = None, source: Optional[str] = None, repo_id: Optional[str] = None) -> dict:
        return services.update_dataset(paths, name, description=description, source=source, repo_id=repo_id)

    @mcp.tool()
    def remove_dataset(name: str) -> dict:
        return services.remove_dataset(paths, name)

    @mcp.tool()
    def retry_dataset(name: str) -> dict:
        return services.retry_dataset(paths, name, background=False)


    return mcp


def _run() -> None:
    from rexp.core.paths import resolve_platform_root

    root = resolve_platform_root(None)
    paths = Paths(root)
    # Warm up on the main thread before serving: environment probes and the
    # node snapshot must not run inside FastMCP worker threads
    # (they can deadlock under anyio). After this, tool calls are in-memory.
    services.platform_facts(paths)
    services.doctor_info(paths)
    build_mcp(paths).run(transport="stdio")
