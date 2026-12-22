"""Explicit node API lifecycle and member commands over the local lab broker."""
from __future__ import annotations

import json
import os
from pathlib import Path
import typer
from rexp.core.paths import Paths, resolve_platform_root

api_app = typer.Typer(help='Node HTTP API configuration and foreground service.', no_args_is_help=True)
lab_app = typer.Typer(help='(Legacy alias) Submit and manage experiments through the local lab broker.', no_args_is_help=True)


def paths():
    return Paths(resolve_platform_root())


def output(value):
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


def configured_socket() -> str | None:
    """Return the active lab broker socket when configured and no explicit PLATFORM_ROOT overrides it."""
    explicit_sock = os.environ.get('REXP_LAB_SOCKET')
    if explicit_sock:
        return explicit_sock
    if os.environ.get('PLATFORM_ROOT'):
        return None
    from rexp.core.machine import load_machine_config
    return load_machine_config().get('lab_socket')


def socket_path() -> str:
    path = configured_socket()
    if not path:
        from rexp.core.machine import load_machine_config
        path = load_machine_config().get('lab_socket')
    if not path:
        raise typer.BadParameter('Run `rexp connect --socket <node socket>` first')
    return path


@api_app.command('init')
def initialize(socket_path_opt: str = typer.Option('/run/rexp-lab/control.sock', '--socket'),
               multi_user: bool = typer.Option(False, '--multi-user'),
               cloud_container: bool = typer.Option(False, '--cloud-container', help='Shared rented container mode (logical Hub user isolation without per-member Linux accounts).')):
    from rexp.server.lab import initialize
    output(initialize(paths(), socket_path_opt, multi_user=multi_user, cloud_container=cloud_container))


@api_app.command('rotate-token')
def rotate():
    from rexp.server.lab import rotate_token
    output(rotate_token(paths()))


@api_app.command('serve')
def serve(host: str = '127.0.0.1', port: int = 8787,
          tls_cert: str = typer.Option(None, '--tls-cert'), tls_key: str = typer.Option(None, '--tls-key'),
          allow_http: bool = typer.Option(False, '--allow-http'),
          start_scheduler: bool = typer.Option(False, '--start-scheduler')):
    from rexp.server.http_api import serve
    serve(paths(), host, port, cert=tls_cert, key=tls_key, allow_http=allow_http, start_scheduler=start_scheduler)


@api_app.command('storage-add')
def storage_add(name: str, path: str = typer.Option(..., '--path')):
    """Register a shared storage root (e.g. NAS mount) reported by this node."""
    from rexp.server.lab import set_shared_root
    output(set_shared_root(paths(), name, path))


@api_app.command('storage-remove')
def storage_remove(name: str):
    """Remove a registered shared storage root from this node."""
    from rexp.server.lab import remove_shared_root
    output(remove_shared_root(paths(), name))


@api_app.command('env-add')
def api_env_add(
    name: str,
    python: str = typer.Option(..., '--python'),
    description: str = typer.Option('', '--description'),
):
    """Register a lab-wide shared experiment environment on this node (readable by all members)."""
    from rexp.server.lab import register_shared_environment
    output(register_shared_environment(paths(), name, python, description=description))


@api_app.command('env-promote')
def api_env_promote(
    source_name: str,
    name: str = typer.Option(None, '--name', help='Target shared name (defaults to stripping u<UID>_).'),
    description: str = typer.Option(None, '--description'),
):
    """Promote a member environment (e.g. u1000_llada) to a shared node environment."""
    from rexp.server.lab import promote_environment
    output(promote_environment(paths(), source_name, shared_name=name, description=description))


@api_app.command('config')
def api_config():
    """Show the saved startup configuration remembered for this node daemon."""
    from rexp.server.node_lifecycle import load_or_discover_deploy_config
    output(load_or_discover_deploy_config())


@api_app.command('restart')
def api_restart():
    """Restart the node daemon reusing its remembered startup configuration."""
    from rexp.server.node_lifecycle import restart_node_daemon
    output(restart_node_daemon())


@api_app.command('upgrade')
def api_upgrade(
    root: str = typer.Option(None, '--root', help='Optional new data root directory to migrate to.'),
    node_id: str = typer.Option(None, '--node-id', help='Optional new node ID.'),
    cloud_container: bool | None = typer.Option(None, '--cloud-container/--multi-user', help='Switch container vs multi-user mode.'),
    autostart: bool | None = typer.Option(None, '--autostart/--no-autostart', help='Toggle scheduler autostart on boot.'),
):
    """Pull latest REXP code, reinstall runtime in-place, and restart reusing remembered node config."""
    from rexp.server.node_lifecycle import upgrade_node_daemon
    output(upgrade_node_daemon(root_dir=root, node_id=node_id, cloud_container=cloud_container, auto_start=autostart))


# ---------------- Member commands (registered at top-level `rexp` and hidden `rexp lab` alias) ----------------

def connect_cmd(socket: str = typer.Option(..., '--socket', help='Path to the node control.sock.')):
    """Connect your OS account to the local lab node broker socket."""
    from rexp.server.lab_client import request
    from rexp.core.machine import load_machine_config, save_machine_config
    identity = request(socket, 'identity')
    cfg = load_machine_config()
    cfg['lab_socket'] = str(Path(socket).absolute())
    save_machine_config(cfg)
    output(identity)


def info_cmd():
    """Read node resources, NAS storage roots, and environments available to your OS account."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'facts'))


def resources_cmd():
    """Inspect live GPU/NPU utilization, memory, and occupying process owners."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'resources'))


def assets_cmd():
    """List platform-managed models, datasets, and shared storage roots (e.g. NAS)."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'assets'))


def env_add_cmd(
    name: str,
    python: str = typer.Option(..., '--python', help='Absolute Python interpreter path.'),
    description: str = typer.Option('', '--description'),
):
    """Register a personal experiment environment (`u<UID>_<name>`) on this node."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'environment', name=name, python=python, description=description))


def logs_cmd(run_id: str, lines: int = typer.Option(100, '--lines', '-n')):
    """Read tail logs for one of your runs."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'logs', run_id=run_id, lines=lines))


def results_cmd(run_id: str):
    """Read structured evaluation metrics, analysis summaries, and output files for one of your runs."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'results', run_id=run_id))


def workspace_cmd(
    path: str = typer.Option(None, '--path', help='Set custom personal workspace path (e.g. /data/<user>/rexp).'),
    reset: bool = typer.Option(False, '--reset', help='Reset back to default ~/rexp.'),
):
    """Inspect or configure your personal experiment workspace directory on this node (default: ~/rexp)."""
    from rexp.server.lab_client import request
    if reset:
        output(request(socket_path(), 'workspace', path=''))
    elif path is not None:
        output(request(socket_path(), 'workspace', path=str(Path(path).expanduser())))
    else:
        output(request(socket_path(), 'workspace'))


def register_top_level_member_commands(root_app: typer.Typer) -> None:
    root_app.command('connect')(connect_cmd)
    root_app.command('info')(info_cmd)
    root_app.command('workspace')(workspace_cmd)
    root_app.command('resources')(resources_cmd)
    root_app.command('assets')(assets_cmd)
    root_app.command('env-add')(env_add_cmd)
    root_app.command('logs')(logs_cmd)
    root_app.command('results')(results_cmd)


# Keep hidden `rexp lab <cmd>` backwards-compatible so existing scripts never break.
lab_app.command('connect')(connect_cmd)
lab_app.command('info')(info_cmd)
lab_app.command('workspace')(workspace_cmd)
lab_app.command('resources')(resources_cmd)
lab_app.command('assets')(assets_cmd)
lab_app.command('env-add')(env_add_cmd)
lab_app.command('logs')(logs_cmd)
lab_app.command('results')(results_cmd)


@lab_app.command('submit')
def _legacy_submit(project_dir: str = typer.Option(..., '--project-dir'),
                   config: str = typer.Option(..., '--config'),
                   version: str = typer.Option('v1', '--version')):
    from rexp.server.lab_client import submit
    output(submit(socket_path(), project_dir, config, version=version))


@lab_app.command('runs')
def _legacy_runs(page: int = 1):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'runs', page=page))


@lab_app.command('queue')
def _legacy_queue(page: int = 1, page_size: int = typer.Option(30, '--page-size')):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'queue', page=page, page_size=page_size))


@lab_app.command('tune')
def _legacy_tune(run_id: str = typer.Argument(None)):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'tune', run_id=run_id))


@lab_app.command('run')
def _legacy_run(run_id: str, action: str = typer.Option(None, '--action'), yes: bool = typer.Option(False, '--yes')):
    from rexp.server.lab_client import request
    if action in ('cancel', 'clean') and not yes:
        typer.confirm(f'{action} {run_id}?', abort=True)
    output(request(socket_path(), 'run', run_id=run_id, action=action, body={'confirmRunId': run_id} if action in ('cancel', 'clean') else {}))


@lab_app.command('evaluate')
def _legacy_evaluate(run_id: str, script: str = typer.Option(None, '--script')):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'evaluate', run_id=run_id, script=script))


@lab_app.command('analyze')
def _legacy_analyze(run_id: str, script: str = typer.Option(None, '--script')):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'analyze', run_id=run_id, script=script))
