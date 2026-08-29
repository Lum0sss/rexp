"""MCP server: expose the platform client as Model Context Protocol tools.

Agents can connect to this server (stdio) and drive the full experiment loop:
pull facts/skills -> design -> upload -> submit -> monitor -> eval/analyze.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from rexp.client.api import PlatformClient
from rexp.client.config import server_url


def _client() -> PlatformClient:
    return PlatformClient(server_url())


def _run() -> None:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("rexp-client")

    @mcp.tool()
    def platform_info() -> dict:
        """Return the server platform facts (hardware/environments/schedule)."""
        return _client().platform_info()

    @mcp.tool()
    def platform_config() -> dict:
        """Return the server platform configuration (root, server host/port, schedule, envs)."""
        return _client().platform_config()

    @mcp.tool()
    def skills() -> dict:
        """Return the server-side agent skills (experiment-authoring, platform-operations)."""
        return _client().skills()

    @mcp.tool()
    def node_info() -> dict:
        """Return the server node hardware details."""
        return _client().node_info()

    @mcp.tool()
    def envs() -> dict:
        """Return registered experiment environments on the server."""
        return _client().envs()

    @mcp.tool()
    def doctor() -> dict:
        """Return the server environment/dependency check."""
        return _client().doctor()

    @mcp.tool()
    def list_runs(project: Optional[str] = None, status: Optional[str] = None) -> dict:
        """List runs, optionally filtered by project and status."""
        return _client().list_runs(project=project, status=status)

    @mcp.tool()
    def get_run(run_id: str) -> dict:
        """Return one run record."""
        return _client().get_run(run_id)

    @mcp.tool()
    def queue() -> dict:
        """Return queued (pending/waiting) runs."""
        return _client().queue()

    @mcp.tool()
    def metrics(run_id: str) -> dict:
        """Return evaluation metrics.json for a run."""
        return _client().run_metrics(run_id)

    @mcp.tool()
    def analysis(run_id: str) -> dict:
        """Return analysis summary.json for a run."""
        return _client().run_analysis(run_id)

    @mcp.tool()
    def projects() -> dict:
        """List research projects/versions on the server."""
        return _client().projects()

    @mcp.tool()
    def create_project(project: str, version: str = "v1", template: str = "default") -> dict:
        """Scaffold a research project from the server template."""
        return _client().create_project(project, version, template)

    @mcp.tool()
    def upload_project(project: str, version: str, local_dir: str) -> dict:
        """Upload a local project directory (experiment/evaluation/analysis/configs/tests) to the server."""
        root = Path(local_dir)
        files = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(root)).replace("\\", "/")
                files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
        return _client().upload(project, version, files)

    @mcp.tool()
    def submit(project: str, version: str, config_path: str) -> dict:
        """Submit an experiment on the server using a server-side config path."""
        return _client().submit(project, version, config_path)

    @mcp.tool()
    def resume(run_id: str) -> dict:
        """Resume a PAUSED/RECOVERABLE run."""
        return _client().resume(run_id)

    @mcp.tool()
    def cancel(run_id: str) -> dict:
        """Cancel a run."""
        return _client().cancel(run_id)

    @mcp.tool()
    def retry(run_id: str, config_path: Optional[str] = None) -> dict:
        """Retry a run as a new run."""
        return _client().retry(run_id, config_path)

    @mcp.tool()
    def eval(run_id: str, evaluator: Optional[str] = None) -> dict:
        """Run evaluation for a run."""
        return _client().eval(run_id, evaluator)

    @mcp.tool()
    def analyze(run_id: str, script: Optional[str] = None) -> dict:
        """Run analysis for a run."""
        return _client().analyze(run_id, script)

    mcp.run(transport="stdio")


if __name__ == "__main__":
    _run()
