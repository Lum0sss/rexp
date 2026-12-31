"""Central Hub management and foreground service CLI (`rexp hub`)."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Optional
import typer

hub_app = typer.Typer(help="Unified Central Hub control plane (Web UI, REST/SSE API, MCP, and CLI).", no_args_is_help=True)
slurm_app = typer.Typer(help="Submit and stage files for Slurm jobs via Central Hub.", no_args_is_help=True)
hub_app.add_typer(slurm_app, name="slurm")


@contextlib.contextmanager
def _cli_error_guard():
    from rexp.hub.client import HubClientError

    try:
        yield
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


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
    config: str = typer.Option(None, "--config", help="YAML/JSON Hub & host inventory config file."),
    plugins_config: str = typer.Option(None, "--plugins-config", help="Declarative plugins.yaml manifest override."),
    mock: bool = typer.Option(False, "--mock", help="Run with 4-node heterogeneous Mock fleet & Mock Slurm scheduler."),
    monitoring_mode: str = typer.Option(
        None,
        "--monitoring-mode",
        help="Telemetry collection mode override: on-demand | always (defaults to config/plugins.yaml).",
    ),
    standby_grace: float = typer.Option(
        None,
        "--standby-grace",
        help="Seconds to wait with 0 active viewers before releasing SSH collectors.",
    ),
    allowed_hosts: str = typer.Option(
        None,
        "--allowed-hosts",
        help="Comma-separated additional allowed HTTP Host header values (for reverse proxies/domains).",
    ),
    tls_cert: str = typer.Option(None, "--tls-cert"),
    tls_key: str = typer.Option(None, "--tls-key"),
    allow_http: bool = typer.Option(False, "--allow-http"),
    insecure_node_tls: bool = typer.Option(False, "--insecure-node-tls"),
    server: str = typer.Option(
        None,
        "--server",
        help="HTTP server backend: stdlib | asgi (defaults to stdlib for backward compatibility).",
    ),
    asgi: bool = typer.Option(
        False,
        "--asgi",
        help="Launch FastAPI + Uvicorn + official FastMCP Streamable HTTP ASGI server (shorthand for --server asgi).",
    ),
):
    """Run the unified Open Micro-Kernel Hub HTTP/SSE/MCP server in the foreground."""
    if monitoring_mode is not None and monitoring_mode not in ("on-demand", "always"):
        raise typer.BadParameter("--monitoring-mode must be 'on-demand' or 'always'")
    if standby_grace is not None and standby_grace < 0:
        raise typer.BadParameter("--standby-grace must be >= 0")
    if server is not None and server not in ("stdlib", "asgi"):
        raise typer.BadParameter("--server must be 'stdlib' or 'asgi'")
    if asgi and server == "stdlib":
        raise typer.BadParameter("Cannot combine --asgi with --server stdlib")

    backend = "asgi" if (asgi or server == "asgi") else "stdlib"
    extra_hosts = [h.strip() for h in allowed_hosts.split(",") if h.strip()] if allowed_hosts else None

    if backend == "asgi":
        from rexp.hub.asgi import serve_hub_asgi

        serve_hub_asgi(
            _hub_dir(hub_dir),
            host,
            port,
            cert=tls_cert,
            key=tls_key,
            allow_http=allow_http,
            verify_tls=not insecure_node_tls,
            config_path=config,
            plugins_config_path=plugins_config,
            mock_mode=mock,
            monitoring_mode=monitoring_mode,
            standby_grace_s=standby_grace,
            allowed_hosts=extra_hosts,
        )
        return

    from rexp.hub.http_api import serve_hub

    serve_hub(
        _hub_dir(hub_dir),
        host,
        port,
        cert=tls_cert,
        key=tls_key,
        allow_http=allow_http,
        verify_tls=not insecure_node_tls,
        config_path=config,
        plugins_config_path=plugins_config,
        mock_mode=mock,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace,
        allowed_hosts=extra_hosts,
    )


@hub_app.command("node-add")
def node_add(
    url: str = typer.Option(..., "--url", help="Node Agent API base URL (e.g. http://<NODE_IP>:8787)."),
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


def _has_remote_hub_target(url: str | None) -> bool:
    if url or os.environ.get("REXP_HUB_URL"):
        return True
    from rexp.hub.client import load_hub_client_config

    return bool(load_hub_client_config().get("url"))


@hub_app.command("user-add")
def user_add(
    username: str,
    password: str = typer.Option(..., "--password", prompt=True, hide_input=True),
    role: str = typer.Option("member", "--role", help="member | admin"),
    server_user: str = typer.Option(None, "--server-user", help="Linked Linux username on compute servers (defaults to username)."),
    server_uid: int = typer.Option(None, "--server-uid", help="Optional Linux UID on compute servers."),
    url: str = typer.Option(None, "--url", help="Remote Hub URL (or omit with --dir for local Hub DB)."),
    hub_dir: str = typer.Option(None, "--dir"),
):
    """Create or update a Hub user and link them to their Linux compute server username."""
    if not hub_dir and _has_remote_hub_target(url):
        from rexp.hub.client import HubClient

        with _cli_error_guard():
            _out(HubClient(base_url=url).create_user(username, password, role=role, server_username=server_user, server_uid=server_uid))
        return
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(store.upsert_user(username, password, role=role, server_username=server_user, server_uid=server_uid))
    finally:
        store.close()


@hub_app.command("user-list")
def user_list(
    url: str = typer.Option(None, "--url"),
    hub_dir: str = typer.Option(None, "--dir"),
):
    """List Hub users and their linked Linux server usernames (admin-only remotely)."""
    if not hub_dir and _has_remote_hub_target(url):
        from rexp.hub.client import HubClient

        with _cli_error_guard():
            _out(HubClient(base_url=url).list_users())
        return
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out({"users": store.list_users()})
    finally:
        store.close()


@hub_app.command("overview")
def overview(
    hub_dir: str = typer.Option(None, "--dir"),
    url: str = typer.Option(None, "--url", help="Query a remote Hub over HTTP instead of local DB."),
    insecure_node_tls: bool = typer.Option(False, "--insecure-node-tls"),
):
    """Fetch live cluster-wide node, GPU model, and external occupant overview."""
    if not hub_dir and _has_remote_hub_target(url):
        from rexp.hub.client import HubClient

        with _cli_error_guard():
            _out(HubClient(base_url=url).overview())
        return
    from rexp.hub.service import HubService
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(HubService(store, verify_tls=not insecure_node_tls).cluster_overview())
    finally:
        store.close()


@hub_app.command("login")
def login(
    url: str = typer.Option(..., "--url", help="Central Hub URL (e.g. http://<HUB_IP>:8800)."),
    username: str = typer.Option(..., "--username"),
    password: str = typer.Option(..., "--password", prompt=True, hide_input=True),
    insecure_tls: bool = typer.Option(False, "--insecure-tls"),
):
    """Authenticate against a remote Central Hub and save the session locally."""
    from rexp.hub.client import HubClient, save_hub_client_config

    with _cli_error_guard():
        client = HubClient(base_url=url, token="", verify_tls=not insecure_tls)
        session = client.login(username, password)
        save_hub_client_config({
            "url": client.base_url,
            "token": session["token"],
            "username": session["username"],
            "role": session["role"],
            "verify_tls": not insecure_tls,
        })
        _out({k: v for k, v in session.items() if k != "token"})


@hub_app.command("logout")
def logout():
    """Revoke the current remote Central Hub session."""
    from rexp.hub.client import HubClient, load_hub_client_config, save_hub_client_config

    cfg = load_hub_client_config()
    if cfg.get("url") and cfg.get("token"):
        try:
            HubClient(
                base_url=str(cfg["url"]),
                token=str(cfg["token"]),
                verify_tls=bool(cfg.get("verify_tls", True)),
            ).logout()
        except Exception:
            pass
    cfg.pop("token", None)
    save_hub_client_config(cfg)
    _out({"ok": True})


@hub_app.command("me")
def me(url: str = typer.Option(None, "--url")):
    """Verify current remote Hub session identity and expiration."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).me())


@hub_app.command("runs")
def remote_runs(
    node_id: str,
    page: int = 1,
    page_size: int = typer.Option(30, "--page-size"),
    status: str = typer.Option("all", "--status"),
    search: str = typer.Option("", "--search"),
    mine: bool = typer.Option(False, "--mine", help="Only show runs owned by your linked server account."),
    url: str = typer.Option(None, "--url"),
):
    """List runs on a registered node via the remote Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_runs(node_id, page=page, page_size=page_size, status=status, search=search, mine=mine))


@hub_app.command("queue")
def remote_queue(
    node_id: str,
    page: int = 1,
    page_size: int = typer.Option(30, "--page-size"),
    mine: bool = typer.Option(False, "--mine", help="Only show your own queued runs."),
    url: str = typer.Option(None, "--url"),
):
    """Inspect a node's dispatch queue via the remote Central Hub (full queue by default)."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_queue(node_id, page=page, page_size=page_size, mine=mine))


@hub_app.command("resources")
def remote_resources(node_id: str, url: str = typer.Option(None, "--url")):
    """Inspect live GPU/NPU utilization and process owners on a node via the Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_resources(node_id))


@hub_app.command("assets")
def remote_assets(node_id: str, url: str = typer.Option(None, "--url")):
    """List platform-managed models, datasets, and NAS shared roots on a node via the Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_assets(node_id))


@hub_app.command("placement-preview")
def placement_preview(
    config: str = typer.Option(None, "--config", help="Optional experiment YAML config to evaluate."),
    gpu_count: int = typer.Option(None, "--gpu-count"),
    gpu_model: str = typer.Option(None, "--gpu-model"),
    min_vram_gb: float = typer.Option(0.0, "--min-vram-gb"),
    environment: str = typer.Option(None, "--environment"),
    url: str = typer.Option(None, "--url"),
):
    """Preview which lab compute node the Central Hub would select for an experiment."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).preview_placement(
            config_file=config,
            gpu_count=gpu_count,
            gpu_model=gpu_model,
            min_vram_gb=min_vram_gb,
            environment=environment,
        ))


@hub_app.command("submit")
def remote_submit(
    node_id: str = typer.Argument("auto", help="Target node ID, or 'auto' for Hub smart placement."),
    project_dir: str = typer.Option(..., "--project-dir"),
    config: str = typer.Option(..., "--config"),
    version: str = typer.Option("v1", "--version"),
    url: str = typer.Option(None, "--url"),
):
    """Submit an experiment to a specific node or 'auto' (Hub selects the best matching node)."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).submit(node_id, project_dir, config, version=version))


@hub_app.command("run")
def remote_run(
    node_id: str,
    run_id: str,
    action: str = typer.Option(None, "--action", help="Optional: pause | resume | cancel | clean | retry"),
    yes: bool = typer.Option(False, "--yes", help="Confirm cancel/clean without interactive prompt."),
    url: str = typer.Option(None, "--url"),
):
    """Inspect or manage a run on a node via the Central Hub."""
    from rexp.hub.client import HubClient

    if action in ("cancel", "clean") and not yes:
        typer.confirm(f"{action} {node_id}/{run_id}?", abort=True)
    with _cli_error_guard():
        client = HubClient(base_url=url)
        if not action:
            _out(client.node_run(node_id, run_id))
            return
        _out(client.node_run_action(node_id, run_id, action, confirm=action in ("cancel", "clean")))


@hub_app.command("logs")
def remote_logs(
    node_id: str,
    run_id: str,
    lines: int = 100,
    url: str = typer.Option(None, "--url"),
):
    """Read tail logs of a run on a node via the Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_logs(node_id, run_id, lines=lines))


@hub_app.command("results")
def remote_results(node_id: str, run_id: str, url: str = typer.Option(None, "--url")):
    """Read evaluation metrics, analysis summaries, and output file listing for a run via Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_run_results(node_id, run_id))


@hub_app.command("read-file")
def remote_read_file(
    node_id: str,
    run_id: str,
    path: str = typer.Argument(..., help="Relative path inside the run directory, e.g. analysis/summary.md"),
    max_bytes: int = typer.Option(262144, "--max-bytes"),
    url: str = typer.Option(None, "--url"),
):
    """Read a text/JSON output file inside a run directory via Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_read_file(node_id, run_id, path, max_bytes=max_bytes))


@hub_app.command("evaluate")
def remote_evaluate(
    node_id: str,
    run_id: str,
    script: str = typer.Option(None, "--script"),
    url: str = typer.Option(None, "--url"),
):
    """Trigger evaluation script(s) for a run on a node via Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_evaluate(node_id, run_id, script=script))


@hub_app.command("analyze")
def remote_analyze(
    node_id: str,
    run_id: str,
    script: str = typer.Option(None, "--script"),
    url: str = typer.Option(None, "--url"),
):
    """Trigger analysis script(s) for a run on a node via Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).node_analyze(node_id, run_id, script=script))


@hub_app.command("tune")
def remote_tune(
    node_id: str = typer.Argument("all", help="Node ID, or 'all' to list searches across the cluster."),
    run_id: str = typer.Argument(None, help="Optional Tune run_id to inspect summary."),
    mine: bool = typer.Option(False, "--mine"),
    yield_to_normal: bool = typer.Option(None, "--yield-to-normal/--no-yield-to-normal"),
    url: str = typer.Option(None, "--url"),
):
    """Inspect Ray Tune parameter searches or toggle yield-to-normal policy via Hub."""
    from rexp.hub.client import HubClient

    if yield_to_normal is not None and (not run_id or node_id == "all"):
        raise typer.BadParameter("Specify both <node_id> and <run_id> when changing Tune policy.")
    with _cli_error_guard():
        client = HubClient(base_url=url)
        if yield_to_normal is not None:
            _out(client.node_tune_policy(node_id, run_id, yield_to_normal))
            return
        if run_id:
            _out(client.node_tune_summary(node_id, run_id))
            return
        if node_id == "all":
            _out(client.cluster_tune(mine=mine))
            return
        _out(client.node_tune_list(node_id, mine=mine))


@hub_app.command("priority")
def remote_priority(
    node_id: str,
    run_id: str,
    priority: int = typer.Argument(..., help="Integer priority in [-100, 100]; smaller runs sooner."),
    url: str = typer.Option(None, "--url"),
):
    """Adjust a run's scheduling priority on a node (Hub admin session required)."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).set_priority(node_id, run_id, priority))


@hub_app.command("scheduler")
def remote_scheduler(
    node_id: str,
    action: str = typer.Argument(None, help="Optional: start | stop"),
    confirm_node_id: str = typer.Option(None, "--confirm-node-id", help="Required node_instance_id when stopping."),
    url: str = typer.Option(None, "--url"),
):
    """Inspect or start/stop a node's embedded scheduler via the Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).scheduler(node_id, action, confirm_node_id=confirm_node_id))


@hub_app.command("join-token")
def join_token(
    url: str = typer.Option(None, "--url", help="Remote Hub URL (or use local --dir when run on Hub host)."),
    hub_dir: str = typer.Option(None, "--dir"),
    node_id: str = typer.Option(None, "--node-id", help="Optional suggested node ID."),
    description: str = typer.Option("", "--description"),
    ttl: int = typer.Option(900, "--ttl", help="Token lifetime in seconds (default 900s = 15 min)."),
):
    """Generate a one-time onboarding token and copy-paste command for a new compute node."""
    if not hub_dir and _has_remote_hub_target(url):
        from rexp.hub.client import HubClient

        with _cli_error_guard():
            _out(HubClient(base_url=url).create_join_token(node_id=node_id, description=description, ttl_seconds=ttl))
        return
    from rexp.hub.service import HubService
    from rexp.hub.store import HubStore

    store = HubStore(_hub_dir(hub_dir))
    try:
        _out(HubService(store).create_join_token(None, hub_url=url, ttl_seconds=ttl, node_id_hint=node_id, description=description))
    finally:
        store.close()


@hub_app.command("my-runs")
def cluster_runs_cmd(
    status: str = typer.Option("all", "--status"),
    search: str = typer.Option("", "--search"),
    limit_per_node: int = typer.Option(20, "--limit-per-node"),
    mine: bool = typer.Option(True, "--mine/--all", help="Show only your runs (--mine) or all lab runs (--all)."),
    url: str = typer.Option(None, "--url"),
):
    """Aggregate experiments across every registered lab node."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        _out(HubClient(base_url=url).cluster_runs(status=status, search=search, limit_per_node=limit_per_node, mine=mine))


@hub_app.command("expedite")
def expedite_cmd(
    node_id: str,
    run_id: str,
    confirm: bool = typer.Option(False, "--confirm", help="Confirm and execute the previewed priority preemption plan."),
    url: str = typer.Option(None, "--url"),
):
    """Admin-only: preview (or confirm with --confirm) a safe checkpoint preemption plan for a queued GPU run."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        client = HubClient(base_url=url)
        plan = client.priority_plan(node_id, run_id)
        if not confirm:
            _out({"preview": plan, "confirmed": False, "hint": f"Re-run with --confirm to execute this plan for {node_id}/{run_id}"})
            return
        _out({"confirmed": True, "plan": client.expedite(node_id, run_id, plan)})


@hub_app.command("mcp")
def hub_mcp_cmd(
    url: str = typer.Option(None, "--url", help="Optional override for the Central Hub URL."),
    insecure_tls: bool = typer.Option(False, "--insecure-tls"),
    include_legacy: bool = typer.Option(
        False,
        "--include-legacy",
        help="Also expose deprecated legacy Node-Agent MCP tools alongside the 32 unified tools.",
    ),
):
    """Run the single-entry Central Hub stdio MCP server for AI Agents (32 unified tools by default)."""
    from rexp.hub.mcp import run_hub_mcp

    run_hub_mcp(
        base_url=url,
        verify_tls=False if insecure_tls else None,
        include_legacy=include_legacy,
    )


@slurm_app.command("stage")
def slurm_stage_cmd(
    path: str = typer.Argument(..., help="Local directory or file to pack and stage on Central Hub."),
    label: Optional[str] = typer.Option(None, "--label", help="Optional human-readable stage label."),
    ttl: Optional[int] = typer.Option(None, "--ttl", help="Stage retention TTL in seconds."),
    exclude: Optional[list[str]] = typer.Option(None, "--exclude", help="Additional glob pattern(s) to exclude (repeatable)."),
    no_gitignore: bool = typer.Option(False, "--no-gitignore", help="Disable root .gitignore filtering."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Pack a local directory or file deterministically and stage it on Central Hub (0-byte skip on dedup)."""
    from rexp.hub.client import HubClient, HubClientError
    from rexp.hub.job_staging import DEFAULT_STAGE_EXCLUDES, JobStageError

    eff_excludes = tuple(DEFAULT_STAGE_EXCLUDES) + tuple(exclude or ())
    try:
        res = HubClient(base_url=hub_url).slurm_stage_path(
            path,
            label=label,
            excludes=eff_excludes,
            respect_gitignore=not no_gitignore,
            ttl_seconds=ttl,
        )
    except (HubClientError, JobStageError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    typer.echo(f"stageId:      {res.get('stageId', '')}")
    typer.echo(f"sha256:       {res.get('sha256', '')}")
    typer.echo(f"fileCount:    {res.get('fileCount', 0)}")
    typer.echo(f"sizeBytes:    {res.get('sizeBytes', 0)}")
    typer.echo(f"deduplicated: {bool(res.get('deduplicated', False))}")
    if res.get("label"):
        typer.echo(f"label:        {res.get('label')}")


@slurm_app.command("stages")
def slurm_stages_cmd(
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """List active staged bundles stored on Central Hub."""
    from rexp.hub.client import HubClient, HubClientError

    try:
        res = HubClient(base_url=hub_url).slurm_list_stages()
    except (HubClientError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    stages = res.get("stages") or []
    if not stages:
        typer.echo("No active staged bundles.")
        return
    for st in stages:
        sid = str(st.get("stageId") or "")
        files_n = int(st.get("fileCount") or 0)
        size_b = int(st.get("sizeBytes") or 0)
        lbl = str(st.get("label") or "-")
        typer.echo(f"{sid[:12]}  files={files_n}  bytes={size_b}  label={lbl}  id={sid}")


def _parse_node_list_option(values: Optional[list[str]]) -> Optional[list[str]]:
    if not values:
        return None
    out: list[str] = []
    for raw in values:
        for part in str(raw).split(","):
            clean = part.strip()
            if clean:
                out.append(clean)
    return out or None


@slurm_app.command("submit")
def slurm_submit_cmd(
    name: str = typer.Option(..., "--name", help="Slurm job name."),
    command: Optional[str] = typer.Option(None, "--command", help="Command to execute inside the Slurm job."),
    partition: Optional[str] = typer.Option(None, "--partition", help="Target Slurm partition."),
    nodelist: Optional[list[str]] = typer.Option(None, "--nodelist", help="Target Slurm node names (comma-separated or repeatable)."),
    candidate_nodes: Optional[list[str]] = typer.Option(None, "--candidate-nodes", help="Candidate Slurm node pool (comma-separated or repeatable)."),
    project: Optional[str] = typer.Option(None, "--project", help="Optional project tag for multi-project tracking & reservation matching."),
    gpu_type: Optional[str] = typer.Option(None, "--gpu-type", help="Requested GPU model/type (e.g. a100, v100)."),
    gpu_count: int = typer.Option(0, "--gpu-count", help="Number of GPUs to request."),
    cpus: int = typer.Option(2, "--cpus", help="Number of CPUs per task."),
    mem_mb: int = typer.Option(4096, "--mem-mb", help="Memory allocation in MiB."),
    time_limit: Optional[str] = typer.Option(None, "--time-limit", help="Slurm wall-time limit (e.g. 04:00:00)."),
    workdir: Optional[str] = typer.Option(None, "--workdir", help="Working directory on compute node."),
    stage_id: Optional[str] = typer.Option(None, "--stage-id", help="Pre-staged content-addressed SHA-256 stageId."),
    stage_dir: Optional[str] = typer.Option(None, "--stage-dir", help="Local directory or file to stage before submitting."),
    stage_target_dir: Optional[str] = typer.Option(None, "--stage-target-dir", help="Optional extraction directory on compute node."),
    no_gitignore: bool = typer.Option(False, "--no-gitignore", help="Disable root .gitignore filtering when using --stage-dir."),
    container_image: Optional[str] = typer.Option(None, "--container-image", help="Enroot/Pyxis container image (OCI URI or absolute .sqsh path)."),
    container_mount: Optional[list[str]] = typer.Option(None, "--container-mount", help="Container bind mount ('host_src:ctr_dst[:ro|rw]', repeatable)."),
    container_workdir: Optional[str] = typer.Option(None, "--container-workdir", help="Working directory inside the container."),
    container_writable: bool = typer.Option(False, "--container-writable", help="Pass --container-writable to Pyxis srun."),
    container_remap_root: bool = typer.Option(False, "--container-remap-root", help="Pass --container-remap-root (userns root inside container)."),
    container_name: Optional[str] = typer.Option(None, "--container-name", help="Optional persistent Enroot container name."),
    container_save: Optional[str] = typer.Option(None, "--container-save", help="Optional output .sqsh path to save container image."),
    no_container_mount_home: bool = typer.Option(False, "--no-container-mount-home", help="Disable mounting host $HOME into container (--no-container-mount-home)."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Submit a Slurm job to Central Hub, optionally staging a local directory or referencing a stageId."""
    from rexp.hub.client import HubClient, HubClientError
    from rexp.hub.job_staging import JobStageError

    if stage_id and stage_dir:
        raise typer.BadParameter("Specify either --stage-id or --stage-dir, not both.")

    node_list = _parse_node_list_option(nodelist)
    candidate_node_list = _parse_node_list_option(candidate_nodes)
    try:
        client = HubClient(base_url=hub_url)
        resolved_stage_id = stage_id
        if stage_dir:
            staged = client.slurm_stage_path(
                stage_dir,
                label=name,
                respect_gitignore=not no_gitignore,
            )
            resolved_stage_id = str(staged.get("stageId") or "")
        res = client.slurm_submit_job(
            name=name,
            command=command,
            partition=partition,
            nodelist=node_list,
            candidate_nodes=candidate_node_list,
            project=project,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            cpus=cpus,
            mem_mb=mem_mb,
            time_limit=time_limit,
            workdir=workdir,
            stage_id=resolved_stage_id,
            stage_target_dir=stage_target_dir,
            container_image=container_image,
            container_mounts=list(container_mount) if container_mount else None,
            container_workdir=container_workdir,
            container_writable=True if container_writable else None,
            container_remap_root=True if container_remap_root else None,
            container_name=container_name,
            container_save=container_save,
            container_mount_home=False if no_container_mount_home else None,
        )
    except (HubClientError, JobStageError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    typer.echo(f"jobId:   {res.get('jobId', res.get('job_id', ''))}")
    if resolved_stage_id:
        typer.echo(f"stageId: {resolved_stage_id}")
    if res.get("status"):
        typer.echo(f"status:  {res.get('status')}")


@slurm_app.command("update")
def slurm_update_cmd(
    job_id: str = typer.Argument(..., help="Pending Slurm job ID to update."),
    nodelist: Optional[list[str]] = typer.Option(None, "--nodelist", help="Replacement target Slurm node(s) (comma-separated or repeatable)."),
    candidate_nodes: Optional[list[str]] = typer.Option(None, "--candidate-nodes", help="Replacement candidate node pool (comma-separated or repeatable)."),
    exclude_nodes: Optional[list[str]] = typer.Option(None, "--exclude-nodes", help="Excluded Slurm node(s) (comma-separated or repeatable)."),
    partition: Optional[str] = typer.Option(None, "--partition", help="Replacement target Slurm partition."),
    time_limit: Optional[str] = typer.Option(None, "--time-limit", help="Replacement wall-time limit (e.g. 04:00:00)."),
    comment: Optional[str] = typer.Option(None, "--comment", help="Optional user note/comment to attach or clear on the job (preserves internal REXP tags)."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Modify a PENDING Slurm job in place via Central Hub."""
    from rexp.hub.client import HubClient, HubClientError

    try:
        res = HubClient(base_url=hub_url).slurm_update_job(
            job_id,
            nodelist=_parse_node_list_option(nodelist),
            candidate_nodes=_parse_node_list_option(candidate_nodes),
            exclude_nodes=_parse_node_list_option(exclude_nodes),
            partition=partition,
            time_limit=time_limit,
            comment=comment,
        )
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    typer.echo(f"jobId:   {res.get('jobId', job_id)}")
    updated = res.get("updated")
    if isinstance(updated, dict) and updated:
        pairs = ", ".join(f"{k}={v}" for k, v in updated.items())
        typer.echo(f"updated: {pairs}")


@slurm_app.command("wait")
def slurm_wait_cmd(
    job_ids: list[str] = typer.Argument(..., help="One or more Slurm job IDs to wait for."),
    timeout: float = typer.Option(60.0, "--timeout", help="Maximum wait time in seconds (1-300)."),
    poll_interval: float = typer.Option(2.0, "--poll-interval", help="Server poll interval in seconds (0.5-10)."),
    mode: str = typer.Option("any", "--mode", help="Wait mode: 'any' (first finished) or 'all' (every job finished)."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Block until any or all specified Slurm jobs reach a terminal state."""
    from rexp.hub.client import HubClient, HubClientError

    clean_mode = mode.strip().lower()
    if clean_mode not in ("any", "all"):
        raise typer.BadParameter("--mode must be 'any' or 'all'.")
    flat_ids = _parse_node_list_option(job_ids) or []
    if not flat_ids:
        raise typer.BadParameter("Provide at least one Slurm job ID.")
    try:
        res = HubClient(base_url=hub_url).slurm_wait_jobs(
            flat_ids,
            timeout_seconds=timeout,
            poll_interval_seconds=poll_interval,
            mode=clean_mode,
        )
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    typer.echo(
        f"mode={res.get('mode', clean_mode)}  timedOut={bool(res.get('timedOut'))}  "
        f"elapsedSec={res.get('elapsedSec', 0)}  completed={len(res.get('completed') or [])}  "
        f"remaining={len(res.get('remaining') or [])}"
    )


@slurm_app.command("reserve")
def slurm_reserve_cmd(
    node: str = typer.Argument(..., help="Slurm compute node name to reserve or release."),
    project: Optional[str] = typer.Option(None, "--project", help="Project name claiming the node."),
    note: Optional[str] = typer.Option(None, "--note", help="Optional short reservation note."),
    release: bool = typer.Option(False, "--release", help="Release the soft reservation on this node."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Claim or release a soft project reservation on a Slurm compute node."""
    from rexp.hub.client import HubClient, HubClientError

    clean_project = str(project or "").strip()
    clean_note = str(note or "").strip()
    if release and (clean_project or clean_note):
        raise typer.BadParameter("Cannot combine --release with --project or --note.")
    if not release and not clean_project:
        raise typer.BadParameter(
            "Specify a non-empty --project to reserve a node, or pass --release to release an existing reservation."
        )
    try:
        client = HubClient(base_url=hub_url)
        if release:
            res = client.slurm_release_reservation(node)
        else:
            res = client.slurm_reserve_node(node, clean_project, note=note)
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    if release:
        typer.echo(f"node={res.get('node', node)}  released={bool(res.get('released'))}")
    else:
        rsv = res.get("reservation") if isinstance(res.get("reservation"), dict) else {}
        typer.echo(
            f"node={rsv.get('node', node)}  project={rsv.get('project', clean_project)}  "
            f"note={rsv.get('note') or '-'}"
        )


@slurm_app.command("containers")
def slurm_containers_cmd(
    refresh: bool = typer.Option(False, "--refresh", help="Run live SSH probe across nodes to refresh Enroot/Pyxis and .sqsh cache."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """List Enroot+Pyxis container-capable Slurm nodes, cached .sqsh images, and curated presets."""
    from rexp.hub.client import HubClient, HubClientError

    try:
        client = HubClient(base_url=hub_url)
        res = client.slurm_containers(refresh=refresh)
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    supported = res.get("supportedNodes") or []
    unsupported = res.get("unsupportedNodes") or []
    typer.echo(f"engine:           {res.get('engine', 'enroot+pyxis')}  available={bool(res.get('available'))}")
    typer.echo(f"supportedNodes:   {', '.join(supported) or '-'}")
    typer.echo(f"unsupportedNodes: {', '.join(unsupported) or '-'}")
    local_images = res.get("localImages") or []
    if local_images:
        typer.echo("localImages:")
        for img in local_images:
            typer.echo(f"  {img.get('name')}  bytes={img.get('sizeBytes', 0)}  path={img.get('path')}")
    else:
        typer.echo("localImages:      (none)")


@slurm_app.command("import-image")
def slurm_import_image_cmd(
    image: str = typer.Argument(..., help="OCI container image URI to import via enroot import (e.g. nvcr.io/nvidia/pytorch:25.01-py3)."),
    name: Optional[str] = typer.Option(None, "--name", help="Optional output .sqsh filename."),
    target_dir: Optional[str] = typer.Option(None, "--target-dir", help="Target directory inside configured imageDirs."),
    node: Optional[str] = typer.Option(None, "--node", help="Specific container-capable Slurm node."),
    partition: Optional[str] = typer.Option(None, "--partition", help="Optional Slurm partition."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Submit a lightweight CPU Slurm job to atomically import an OCI image into a local .sqsh file."""
    from rexp.hub.client import HubClient, HubClientError

    try:
        client = HubClient(base_url=hub_url)
        res = client.slurm_import_container_image(
            image=image,
            name=name,
            target_dir=target_dir,
            node=node,
            partition=partition,
        )
    except (HubClientError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        _out(res)
        return
    typer.echo(f"jobId:      {res.get('jobId', '')}")
    typer.echo(f"node:       {res.get('node', '')}")
    typer.echo(f"image:      {res.get('image', image)}")
    typer.echo(f"outputPath: {res.get('outputPath', '')}")


@slurm_app.command("capabilities")
def slurm_capabilities_cmd(
    min_free_vram_gb: Optional[float] = typer.Option(None, "--min-free-vram-gb", help="Filter nodes with at least one GPU having >= N GiB free VRAM."),
    include_env: bool = typer.Option(False, "--include-env", help="Include cached environment details per node."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Inspect Slurm partitions, nodes, GPU types, hardware features, and free VRAM availability."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        res = HubClient(base_url=hub_url).slurm_capabilities(
            min_free_vram_gb=min_free_vram_gb,
            include_env=include_env,
        )

    if json_output:
        _out(res)
        return
    nodes = res.get("nodes") or []
    parts = res.get("partitions") or []
    typer.echo(f"partitions: {len(parts)}  nodes: {len(nodes)}")
    for n in nodes:
        name = str(n.get("name") or n.get("id") or "")
        avail = n.get("availableGpus", 0)
        total = n.get("gpusTotal") if n.get("gpusTotal") is not None else n.get("totalGpus", 0)
        raw_state = n.get("state")
        if isinstance(raw_state, list):
            state = ",".join(str(x) for x in raw_state if str(x).strip()) or "-"
        else:
            state = str(raw_state or "-")
        gtypes = ",".join(str(k) for k in (n.get("gpuTypes") or {}).keys()) or "-"
        typer.echo(f"  {name}  state={state}  gpus={avail}/{total}  types={gtypes}")


@slurm_app.command("jobs")
def slurm_jobs_cmd(
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """List active (RUNNING/PENDING) Slurm jobs via Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        res = HubClient(base_url=hub_url).slurm_jobs()

    if json_output:
        _out(res)
        return
    jobs = res.get("jobs") or []
    if not jobs:
        typer.echo("No active Slurm jobs.")
        return
    for j in jobs:
        jid = str(j.get("jobId") or j.get("job_id") or j.get("id") or "")
        st = str(j.get("state") or "-")
        user = str(j.get("user") or j.get("userName") or "-")
        part = str(j.get("partition") or "-")
        nodes = str(j.get("nodes") or j.get("nodelist") or "-")
        name = str(j.get("name") or "-")
        typer.echo(f"{jid}  {st}  user={user}  part={part}  nodes={nodes}  name={name}")


@slurm_app.command("history")
def slurm_history_cmd(
    limit: int = typer.Option(50, "--limit", help="Maximum number of historical Slurm jobs to return."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Query recent completed/cancelled/failed Slurm job history (`sacct`) via Central Hub."""
    from rexp.hub.client import HubClient

    with _cli_error_guard():
        res = HubClient(base_url=hub_url).slurm_history(limit=limit)

    if json_output:
        _out(res)
        return
    jobs = res.get("jobs") or res.get("history") or []
    if not jobs:
        msg = res.get("warning") or res.get("message") or "No Slurm job history."
        typer.echo(str(msg))
        return
    for j in jobs:
        jid = str(j.get("jobId") or j.get("job_id") or j.get("id") or "")
        st = str(j.get("state") or "-")
        user = str(j.get("user") or j.get("userName") or "-")
        exit_code = str(j.get("exitCode") or j.get("exit_code") or "-")
        name = str(j.get("name") or "-")
        typer.echo(f"{jid}  {st}  user={user}  exit={exit_code}  name={name}")


@slurm_app.command("logs")
def slurm_logs_cmd(
    job_id: str = typer.Argument(..., help="Slurm job ID to fetch logs for."),
    lines: int = typer.Option(200, "--lines", help="Number of tail lines to read."),
    stream: str = typer.Option("stdout", "--stream", help="Log stream: stdout | stderr."),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Read tail stdout/stderr logs for a running or historical Slurm job via Central Hub."""
    from rexp.hub.client import HubClient

    clean_stream = stream.strip().lower()
    if clean_stream not in ("stdout", "stderr"):
        raise typer.BadParameter("--stream must be 'stdout' or 'stderr'.")
    with _cli_error_guard():
        res = HubClient(base_url=hub_url).slurm_job_logs(job_id, lines=lines, stream=clean_stream)

    if json_output:
        _out(res)
        return
    content = res.get("content")
    if content is None:
        content = res.get("logs", "")
    if content:
        typer.echo(str(content), nl=str(content).endswith("\n") is False)
    else:
        typer.echo(str(res.get("warning") or res.get("message") or "(empty log)"))


@slurm_app.command("cancel")
def slurm_cancel_cmd(
    job_id: str = typer.Argument(..., help="Slurm job ID to cancel."),
    yes: bool = typer.Option(
        False,
        "--yes",
        "--confirm",
        help="Confirm cancellation of running or non-PENDING jobs.",
    ),
    only_if_own_pending: bool = typer.Option(
        False,
        "--only-if-own-pending",
        help="Only cancel if the job belongs to you and is still PENDING.",
    ),
    hub_url: Optional[str] = typer.Option(None, "--hub-url", help="Central Hub URL override."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON response."),
):
    """Cancel a Slurm job via Central Hub (own PENDING jobs cancel directly; pass --yes for running jobs)."""
    from rexp.hub.client import HubClient

    if yes and only_if_own_pending:
        raise typer.BadParameter("Cannot combine --yes/--confirm with --only-if-own-pending.")
    eff_only_own_pending = True if only_if_own_pending else (not yes)
    with _cli_error_guard():
        res = HubClient(base_url=hub_url).slurm_cancel(job_id, only_if_own_pending=eff_only_own_pending)

    if json_output:
        _out(res)
        return
    typer.echo(f"jobId={res.get('jobId', job_id)}  cancelled={bool(res.get('ok', True))}")
