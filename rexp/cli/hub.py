"""Central Hub management and foreground service CLI (`rexp hub`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import typer

hub_app = typer.Typer(help="Central Hub multi-node control plane (headless HTTP API + CLI).", no_args_is_help=True)


def _hub_dir(directory: str | None) -> str:
    return directory or os.environ.get("REXP_HUB_DIR") or str(Path.home() / ".rexp-hub")


def _out(value) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


@hub_app.command("init")
def init_hub(
    hub_dir: str = typer.Option(None, "--dir", help="Local Hub state directory (never on NAS)."),
    admin: str = typer.Option(..., "--admin", help="Initial administrator POSIX username."),
    password: str = typer.Option(..., "--password", prompt=True, hide_input=True),
):
    """Initialize Hub local SQLite store and create the initial admin user."""
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        user = store.upsert_user(admin, password, role="admin")
        _out({"hub_dir": str(store.hub_dir), "admin": user})
    finally:
        store.close()


@hub_app.command("serve")
def serve(
    hub_dir: str = typer.Option(None, "--dir"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8800, "--port"),
    tls_cert: str = typer.Option(None, "--tls-cert"),
    tls_key: str = typer.Option(None, "--tls-key"),
    allow_http: bool = typer.Option(False, "--allow-http"),
    insecure_node_tls: bool = typer.Option(False, "--insecure-node-tls"),
):
    """Run the Central Hub HTTP API server in the foreground."""
    from rexp.hub.http_api import serve_hub

    serve_hub(
        _hub_dir(hub_dir),
        host,
        port,
        cert=tls_cert,
        key=tls_key,
        allow_http=allow_http,
        verify_tls=not insecure_node_tls,
    )


@hub_app.command("node-add")
def node_add(
    url: str = typer.Option(..., "--url", help="Node Agent API base URL (e.g. http://10.0.0.12:8787)."),
    token: str = typer.Option(..., "--token", help="Node Agent bearer credential from node-registration.json."),
    node_id: str = typer.Option(None, "--node-id"),
    description: str = typer.Option("", "--description"),
    hub_dir: str = typer.Option(None, "--dir"),
    insecure_node_tls: bool = typer.Option(False, "--insecure-node-tls"),
):
    """Probe and register a compute node in the Central Hub."""
    from rexp.hub.service import HubService
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        svc = HubService(store, verify_tls=not insecure_node_tls)
        _out(svc.register_node(None, api_url=url, token=token, node_id=node_id, description=description))
    finally:
        store.close()


@hub_app.command("node-list")
def node_list(hub_dir: str = typer.Option(None, "--dir")):
    """List registered compute nodes (credentials redacted)."""
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out({"nodes": store.list_nodes(include_secret=False)})
    finally:
        store.close()


@hub_app.command("node-status")
def node_status(
    node_id: str,
    status: str = typer.Argument(..., help="active | maintenance | disabled"),
    hub_dir: str = typer.Option(None, "--dir"),
):
    """Update a node's lifecycle status."""
    from rexp.hub.service import HubService
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(HubService(store).set_node_status(None, node_id, status))
    finally:
        store.close()


@hub_app.command("user-add")
def user_add(
    username: str,
    password: str = typer.Option(..., "--password", prompt=True, hide_input=True),
    role: str = typer.Option("member", "--role", help="member | admin"),
    hub_dir: str = typer.Option(None, "--dir"),
):
    """Create or update a Hub user (must match their Linux username across nodes)."""
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(store.upsert_user(username, password, role=role))
    finally:
        store.close()


@hub_app.command("overview")
def overview(
    hub_dir: str = typer.Option(None, "--dir"),
    insecure_node_tls: bool = typer.Option(False, "--insecure-node-tls"),
):
    """Fetch live cluster-wide node, GPU model, and external occupant overview."""
    from rexp.hub.service import HubService
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(HubService(store, verify_tls=not insecure_node_tls).cluster_overview())
    finally:
        store.close()
