"""MCP server: expose the REXP client as Model Context Protocol tools."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from rexp_client.api import PlatformClient
from rexp_client.config import server_url


_CLIENT: PlatformClient | None = None


def _client() -> PlatformClient:
    # Reuse one keep-alive client for the whole MCP session: remote relays are
    # much happier with a single long-lived connection than one per tool call.
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = PlatformClient(server_url())
    return _CLIENT


def _run() -> None:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("rexp-client")

    @mcp.tool()
    def platform_info() -> dict:
        return _client().platform_info()

    @mcp.tool()
    def platform_config() -> dict:
        return _client().platform_config()

    @mcp.tool()
    def skills() -> dict:
        return _client().skills()

    @mcp.tool()
    def node_info() -> dict:
        return _client().node_info()

    @mcp.tool()
    def envs() -> dict:
        return _client().envs()

    @mcp.tool()
    def doctor() -> dict:
        return _client().doctor()

    @mcp.tool()
    def list_runs(project: Optional[str] = None, status: Optional[str] = None) -> dict:
        return _client().list_runs(project=project, status=status)

    @mcp.tool()
    def get_run(run_id: str) -> dict:
        return _client().get_run(run_id)

    @mcp.tool()
    def queue() -> dict:
        return _client().queue()

    @mcp.tool()
    def metrics(run_id: str) -> dict:
        return _client().run_metrics(run_id)

    @mcp.tool()
    def analysis(run_id: str) -> dict:
        return _client().run_analysis(run_id)

    @mcp.tool()
    def projects() -> dict:
        return _client().projects()

    @mcp.tool()
    def create_project(project: str, version: str = "v1", template: str = "default") -> dict:
        return _client().create_project(project, version, template)

    @mcp.tool()
    def upload_project(project: str, version: str, local_dir: str) -> dict:
        root = Path(local_dir)
        files = {}
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(root)).replace("\\", "/")
                files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
        return _client().upload(project, version, files)

    @mcp.tool()
    def submit(project: str, version: str, config_path: str) -> dict:
        return _client().submit(project, version, config_path)

    @mcp.tool()
    def resume(run_id: str) -> dict:
        return _client().resume(run_id)

    @mcp.tool()
    def cancel(run_id: str) -> dict:
        return _client().cancel(run_id)

    @mcp.tool()
    def retry(run_id: str, config_path: Optional[str] = None) -> dict:
        return _client().retry(run_id, config_path)

    @mcp.tool()
    def eval(run_id: str, evaluator: Optional[str] = None) -> dict:
        return _client().eval(run_id, evaluator)

    @mcp.tool()
    def analyze(run_id: str, script: Optional[str] = None) -> dict:
        return _client().analyze(run_id, script)


    @mcp.tool()
    def models() -> dict:
        return {"models": _client().models().get("models", [])}

    @mcp.tool()
    def get_model(name: str) -> dict:
        return _client().model(name)

    @mcp.tool()
    def add_model(name: str, source: Optional[str] = None, repo_id: Optional[str] = None, path: Optional[str] = None, description: Optional[str] = None) -> dict:
        return _client().add_model(name, source=source, repo_id=repo_id, path=path, description=description)

    @mcp.tool()
    def update_model(name: str, description: Optional[str] = None, source: Optional[str] = None, repo_id: Optional[str] = None) -> dict:
        return _client().update_model(name, description=description, source=source, repo_id=repo_id)

    @mcp.tool()
    def remove_model(name: str) -> dict:
        return _client().remove_model(name)

    @mcp.tool()
    def datasets() -> dict:
        return {"datasets": _client().datasets().get("datasets", [])}

    @mcp.tool()
    def get_dataset(name: str) -> dict:
        return _client().dataset(name)

    @mcp.tool()
    def add_dataset(name: str, source: Optional[str] = None, repo_id: Optional[str] = None, path: Optional[str] = None, description: Optional[str] = None) -> dict:
        return _client().add_dataset(name, source=source, repo_id=repo_id, path=path, description=description)

    @mcp.tool()
    def update_dataset(name: str, description: Optional[str] = None, source: Optional[str] = None, repo_id: Optional[str] = None) -> dict:
        return _client().update_dataset(name, description=description, source=source, repo_id=repo_id)

    @mcp.tool()
    def remove_dataset(name: str) -> dict:
        return _client().remove_dataset(name)


    mcp.run(transport="stdio")


if __name__ == "__main__":
    _run()
