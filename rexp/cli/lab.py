"""Explicit node API lifecycle and ordinary SSH member commands."""
import json
from pathlib import Path
import typer
from rexp.core.paths import Paths, resolve_platform_root

api_app = typer.Typer(help='Node HTTP API configuration and foreground service.',no_args_is_help=True)
lab_app = typer.Typer(help='Submit and manage your own experiments through the local lab broker.',no_args_is_help=True)


def paths():
    return Paths(resolve_platform_root())


def output(value):
    typer.echo(json.dumps(value,ensure_ascii=False,indent=2))


@api_app.command('init')
def initialize(socket_path: str = typer.Option('/run/rexp-lab/control.sock','--socket'),
               multi_user: bool = typer.Option(False,'--multi-user')):
    from rexp.server.lab import initialize
    output(initialize(paths(),socket_path,multi_user=multi_user))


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


def socket_path():
    import os
    from rexp.core.machine import load_machine_config
    path = os.environ.get('REXP_LAB_SOCKET') or load_machine_config().get('lab_socket')
    if not path:
        raise typer.BadParameter('Run rexp lab connect --socket <node socket> first')
    return path


@lab_app.command('connect')
def connect(socket: str = typer.Option(...,'--socket')):
    from rexp.server.lab_client import request
    from rexp.core.machine import load_machine_config, save_machine_config
    identity = request(socket,'identity')
    cfg = load_machine_config(); cfg['lab_socket'] = str(Path(socket).absolute()); save_machine_config(cfg)
    output(identity)


@lab_app.command('submit')
def submit(project_dir: str = typer.Option(..., '--project-dir'),
           config: str = typer.Option(..., '--config'),
           version: str = typer.Option('v1', '--version')):
    from rexp.server.lab_client import submit
    output(submit(socket_path(), project_dir, config, version=version))


@lab_app.command('runs')
def runs(page: int = 1):
    from rexp.server.lab_client import request
    output(request(socket_path(), 'runs', page=page))


@lab_app.command('queue')
def queue(page: int = 1, page_size: int = typer.Option(30, '--page-size')):
    """Inspect your queued experiments, GPU model requests, and wait reasons."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'queue', page=page, page_size=page_size))


@lab_app.command('resources')
def resources():
    """Inspect live GPU/NPU utilization, memory, and occupying process owners."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'resources'))


@lab_app.command('assets')
def assets():
    """List platform-managed models, datasets, and shared storage roots (e.g. NAS)."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'assets'))


@lab_app.command('tune')
def tune(run_id: str = typer.Argument(None)):
    """List your Ray Tune searches or inspect one search summary."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'tune', run_id=run_id))


@lab_app.command('env-add')
def env_add(name: str,python: str = typer.Option(...,'--python'),description: str = ''):
    from rexp.server.lab_client import request
    output(request(socket_path(),'environment',name=name,python=python,description=description))


@lab_app.command('run')
def run(run_id: str,action: str = typer.Option(None,'--action'),yes: bool = typer.Option(False,'--yes')):
    from rexp.server.lab_client import request
    if action in ('cancel','clean') and not yes:
        typer.confirm(f'{action} {run_id}?',abort=True)
    output(request(socket_path(),'run',run_id=run_id,action=action,body={'confirmRunId':run_id} if action in ('cancel','clean') else {}))


@lab_app.command('info')
def info():
    """Read node resources and environments available to your OS account."""
    from rexp.server.lab_client import request
    output(request(socket_path(),'facts'))


@lab_app.command('logs')
def logs(run_id: str, lines: int = 100):
    """Read logs for one of your runs."""
    from rexp.server.lab_client import request
    output(request(socket_path(),'logs',run_id=run_id,lines=lines))


@lab_app.command('results')
def lab_results(run_id: str):
    """Read structured evaluation metrics, analysis summaries, and output files for one of your runs."""
    from rexp.server.lab_client import request
    output(request(socket_path(), 'results', run_id=run_id))


@lab_app.command('evaluate')
def evaluate(run_id: str, script: str = typer.Option(None,'--script')):
    from rexp.server.lab_client import request
    output(request(socket_path(),'evaluate',run_id=run_id,script=script))


@lab_app.command('analyze')
def analyze(run_id: str, script: str = typer.Option(None,'--script')):
    from rexp.server.lab_client import request
    output(request(socket_path(),'analyze',run_id=run_id,script=script))
