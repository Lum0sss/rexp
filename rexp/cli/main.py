"""REXP CLI: `rexp <command>`. Thin layer over Application Service logic."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from rexp.server import services
from rexp.server.services import (
    doctor_info, env_list, env_show, node_info as service_node_info, platform_facts, submit_run,
)
from rexp.core.config import (
    init_platform,
    load_nodes_config,
    load_platform_config,
    save_nodes_config,
)
from rexp.core.time_display import display_timestamp as _display_timestamp, display_record as _display_record
from rexp.core.paths import Paths, resolve_platform_root
from rexp.core.process import is_process_alive
from rexp.core.provenance import environment_snapshot, get_git_commit, write_run_provenance
from rexp.core.schemas import ExperimentConfig, NodeEnvironment
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import QUEUED_STATUSES, ExperimentStatus, PlatformStatus
from rexp.server import assets as asset_registry
from rexp.server import node as node_local
from rexp.version import __version__

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Research Experiment Platform (REXP)")
console = Console()
from rexp.cli.lab import api_app, configured_socket, lab_app, output as _lab_output, register_top_level_member_commands
from rexp.cli.hub import hub_app
from rexp.cli.preempt import preempt_app
app.add_typer(api_app, name="api")
app.add_typer(lab_app, name="lab", hidden=True)
app.add_typer(hub_app, name="hub")
app.add_typer(preempt_app, name="preempt")
register_top_level_member_commands(app)

node_app = typer.Typer(help="Node hardware, experiment environments, daily cutoff and accelerator limits.", no_args_is_help=True)
env_app = typer.Typer(help="Experiment environments on this node.", no_args_is_help=True)
node_app.add_typer(env_app, name="env")
app.add_typer(node_app, name="node")

project_app = typer.Typer(help="Research project management.", no_args_is_help=True)
app.add_typer(project_app, name="project")
deps_app = typer.Typer(help="Check or install project requirements in a registered experiment environment.", no_args_is_help=True)
project_app.add_typer(deps_app, name="deps")

model_app = typer.Typer(help="Model assets in models_store.", no_args_is_help=True)
app.add_typer(model_app, name="model")

dataset_app = typer.Typer(help="Dataset assets in datasets_store.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")

run_app = typer.Typer(help="Run management: show / logs / pause / resume / cancel / retry / eval / analyze / clean.", no_args_is_help=True)
app.add_typer(run_app, name="run")
tune_app = typer.Typer(help="Ray Tune parameter searches: list / show / trials / trial / charts / policy. Submit with rexp submit.", no_args_is_help=True)
app.add_typer(tune_app, name="tune")


@tune_app.command("list")
def tune_list(json_output: bool = typer.Option(False, "--json")):
    """List parameter searches without importing Ray."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "tune"))
        return
    from rexp.server.tuning import search_list
    paths = _paths()
    _require_initialized(paths)
    data = search_list(paths)
    if json_output:
        _json(data)
        return
    table = Table(title="Parameter searches", box=box.SQUARE)
    for name in ("run_id", "description", "status", "ended / planned", "running", "errors"):
        table.add_column(name, max_width=30, overflow="ellipsis", no_wrap=True)
    for row in data["searches"]:
        counts = row["counts"]
        table.add_row(row["run_id"], Text(row.get("description") or "—"), row["status"],
                      f"{counts.get('TERMINATED', 0) + counts.get('ERROR', 0)} / {row['total_trials'] if row['total_trials'] is not None else 'unlimited'}",
                      str(counts.get("RUNNING", 0)), str(counts.get("ERROR", 0)))
    console.print(table)


@tune_app.command("show")
def tune_show(run_id: str, json_output: bool = typer.Option(False, "--json"),
              summary_only: bool = typer.Option(False, "--summary", help="Read search metadata without trial payloads (JSON only).")):
    """Show trial parameters, objective metrics and the Pareto frontier."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "tune", run_id=run_id))
        return
    from rexp.server.tuning import search_details
    paths = _paths()
    _require_initialized(paths)
    try:
        if summary_only:
            if not json_output:
                raise ValueError("--summary requires --json")
            from rexp.server.tune_queries import summary
            data = summary(paths, run_id)
        else:
            data = search_details(paths, run_id)
    except (OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(data)
        return
    console.print(f"{run_id}: {data['description']} ({data['status']})", markup=False)
    console.print(f"Trial priority: {data['trial_priority']} | yield_to_normal={data['search']['yield_to_normal']} (next dispatch)")
    table = Table(title="Trials (objective order)", box=box.SQUARE)
    for name in ("trial", "trial_id", "status", "priority", "devices", *data["search"]["metrics"], "description"):
        table.add_column(name, max_width=35, overflow="ellipsis", no_wrap=True)
    for row in data["trials"]:
        table.add_row(row["display_name"], row["trial_id"], row["status"], str(row.get('priority', 0)), row.get("visible_devices") or "—",
                      *(str(row["metrics"].get(k, "—")) for k in data["search"]["metrics"]),
                      Text(row["description"]))
    console.print(table)
    console.print("Pareto trials: " + (", ".join(data["pareto_trial_ids"]) or "none yet"), markup=False)

def _tune_query(view, run_id, json_output=False, **kwargs):
    from rexp.server import tune_queries
    paths = _paths()
    _require_initialized(paths)
    try:
        _print_record(getattr(tune_queries, view)(paths, run_id, **kwargs), paths, json_output)
    except (OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)


@tune_app.command('trials')
def tune_trials(run_id: str,
                page: int = typer.Option(1, min=1),
                page_size: int = typer.Option(50, min=1, max=100),
                sort: str = typer.Option('default', help='default, time:newest, time:oldest or metric:KEY'),
                status: str = typer.Option('all', help='all, pareto or an exact trial status'),
                query: str = typer.Option('', '--query', help='Match all words in descriptions, IDs or parameters.'),
                active: bool = typer.Option(False, '--active', help='Page running attempts; normally these are excluded.'),
                json_output: bool = typer.Option(False, '--json')):
    """Read one page of trial list fields, without parameters or metric histories (JSON)."""
    _tune_query('trial_page', run_id, json_output, page=page, page_size=page_size, sort=sort, status=status, query=query, active=active)


@tune_app.command('trial')
def tune_trial(run_id: str, trial_id: str, json_output: bool = typer.Option(False, '--json')):
    """Read a single trial's full parameters and bounded metric history (JSON)."""
    _tune_query('trial_detail', run_id, json_output, trial_id=trial_id)


@tune_app.command('charts')
def tune_charts(run_id: str, metric: str = typer.Option(..., '--metric'),
                json_output: bool = typer.Option(False, '--json')):
    """Read exact aggregate charts and at most 320 sampled parameter combinations (JSON)."""
    _tune_query('analytics', run_id, json_output, metric=metric)


@tune_app.command('policy')
def tune_policy(run_id: str,
                yield_to_normal: bool = typer.Option(..., '--yield-to-normal/--no-yield-to-normal', help='Set trial priority to 1/0 at the next dispatch; running trials are unaffected.'),
                json_output: bool = typer.Option(False, '--json')):
    """Dynamically let a search yield to ordinary experiments, or restore normal priority."""
    from rexp.server.tuning import set_search_policy
    paths = _paths()
    _require_initialized(paths)
    try:
        data = set_search_policy(paths, run_id, yield_to_normal)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(data)
    else:
        console.print(f"{run_id}: yield_to_normal={yield_to_normal}, trial priority={data['trial_priority']} (next dispatch; running trials continue)", markup=False)


platform_app = typer.Typer(help="Platform facts (machine-readable, for agents).", no_args_is_help=True)
app.add_typer(platform_app, name="platform")
skills_app = typer.Typer(help="Discover and read skills shipped with this release.", no_args_is_help=True)
app.add_typer(skills_app, name="skills")


def _json(value):
    sys.stdout.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


@skills_app.command("list")
def skills_list(json_output: bool = typer.Option(False, "--json")):
    """List available skills; no platform initialization is required."""
    catalog = services.skill_catalog()
    if json_output:
        _json(catalog)
    else:
        table = Table(title=f"REXP {__version__} skills")
        table.add_column("Name")
        table.add_column("Description", overflow="fold")
        for skill in catalog["skills"]:
            table.add_row(Text(skill["name"]), Text(skill["description"]))
        console.print(table)


@skills_app.command("show")
def skills_show(name: str, json_output: bool = typer.Option(False, "--json")):
    """Read a skill by name from this installed release."""
    try:
        skill = services.read_skill(name)
    except ValueError as exc:
        sys.stderr.write(str(exc) + "\n")
        raise typer.Exit(1)
    if json_output:
        _json(skill)
    else:
        sys.stdout.write(skill["content"])



def _paths(root: Optional[str] = None) -> Paths:
    try:
        return Paths(resolve_platform_root(root))
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print(
            "First initialize a platform root: `rexp init --root <directory>`"
        )
        raise typer.Exit(1)


def _store(paths: Paths) -> StateStore:
    return StateStore(paths)


def _require_initialized(paths: Paths) -> None:
    if not paths.platform_config().exists():
        console.print("[red]Platform not initialized. Run `rexp init --root <directory>` first.[/red]")
        raise typer.Exit(1)


def _source_repo_dir() -> Optional[Path]:
    """Return the source checkout when running from the repo, else None (installed)."""
    candidate = Path(__file__).resolve().parents[2]
    return candidate if (candidate / "skills").is_dir() else None


def _pretty_status(status: str) -> str:
    colors = {
        "RUNNING": "green",
        "COMPLETED": "green",
        "PAUSED": "yellow",
        "PAUSING": "yellow",
        "FAILED": "red",
        "RECOVERABLE": "red",
        "WAITING_FOR_NODE": "cyan",
        "WAITING_FOR_RESOURCE": "cyan",
        "WAITING_FOR_SCHEDULE": "cyan",
        "PENDING": "blue",
        "CANCELLED": "dim",
    }
    color = colors.get(status, "white")
    return f"[{color}]{status}[/{color}]"


def _print_record(value, paths: Paths, json_output: bool = False) -> None:
    _json(value if json_output else _display_record(value, load_platform_config(paths).timezone))


def _progress_display(run: dict) -> str:
    progress = run.get("progress")
    total = run.get("total_samples")
    value = "—" if progress is None else str(progress)
    return f"{value}/{total if total is not None else '—'}"


def _allocated_gpu_ids(run: dict) -> list[int] | None:
    value = run.get("allocated_gpu_ids")
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    return value if isinstance(value, list) and all(isinstance(item, int) for item in value) else None


def _allocated_device_uuids(run: dict) -> list[str] | None:
    value = run.get("allocated_device_uuids")
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    return value if isinstance(value, list) and all(isinstance(item, str) for item in value) else None


def _gpu_ids_display(run: dict) -> str:
    ids = _allocated_gpu_ids(run)
    if ids:
        return json.dumps(ids, separators=(",", ":"))
    uuids = _allocated_device_uuids(run)
    return json.dumps(uuids, separators=(",", ":")) if uuids else "—"



def _accelerator_label(node: dict) -> str:
    return "NPU" if node.get("accelerator_backend") == "npu" else "GPU"


def _gpu_summary(node: dict) -> str:
    """Summarize physical GPUs once, using the device list when available."""
    devices = node.get("gpu_devices") or []
    if isinstance(devices, str):
        try:
            devices = json.loads(devices)
        except (TypeError, ValueError):
            devices = []
    if isinstance(devices, list) and devices:
        names = Counter(str(device.get("name") or "unknown") for device in devices if isinstance(device, dict))
        if names:
            if node.get("accelerator_backend") == "npu":
                cards = {d["card_id"] for d in devices if isinstance(d, dict) and d.get("card_id") is not None}
                models = ", ".join(names)
                if cards and all(isinstance(d, dict) and d.get("card_id") is not None for d in devices):
                    return f"{len(cards)} physical card(s), {len(devices)} logical devices ({models})"
            if len(names) == 1:
                name, count = next(iter(names.items()))
                return f"{count} × {name}"
            models = ", ".join(f"{name} ×{count}" for name, count in names.items())
            return f"{sum(names.values())} {_accelerator_label(node)}s ({models})"
    count = node.get("gpu_count") or 0
    if not count:
        return "probe failed; run rexp doctor" if node.get("accelerator_probe_error") else "none"
    name = node.get("gpu_name") or "unknown model"
    return f"{count} × {name}"


def _write_provenance(paths: Paths, rec: dict) -> None:
    write_run_provenance(paths, rec, None, environment_snapshot())


@platform_app.command("info")
def platform_info(
    json_output: bool = typer.Option(False, "--json", help="machine-readable JSON output"),
):
    """Show platform facts: node hardware, environments, schedule (stable schema for agents)."""
    paths = _paths()
    _require_initialized(paths)
    facts = platform_facts(paths)
    if json_output:
        sys.stdout.write(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
        return
    console.print(f"Platform: REXP {facts['platform_version']}  root: {facts['platform_root']}")
    console.print(f"Node: {facts['node_id']}  tz: {facts['timezone']}")
    console.print(f"Automatic evaluation: {'on' if facts['auto_evaluate'] else 'off'}")
    runtime = facts["platform_runtime"]
    console.print(f"Platform Python: {runtime['python_version']}  {runtime['python_executable']}")
    n = facts["node"]
    console.print(
        f"Hardware: {_accelerator_label(n)} {_gpu_summary(n)} | CPU {n['cpu_cores']} | RAM {n['ram_gb']}GB"
    )
    _print_daily_run_window(facts["schedule"])
    _print_environment_report(facts["environments"], facts["timezone"])
    _print_default_env_note(facts.get("default_experiment_environment"))
    console.print("Tip: agents should use `rexp platform info --json` before designing experiments.")


def _print_daily_run_window(schedule: dict, *, show_scheduler_hint: bool = False) -> None:
    enabled = schedule["enabled"]
    cutoff = schedule.get("latest_run_time")
    state = "enabled" if enabled and cutoff else (
        "inactive (enabled, but no daily cutoff set)" if enabled else "disabled (no daily time restriction)"
    )
    console.print(f"Daily run window: {state}")
    console.print(f"Daily cutoff: {cutoff or 'not set'}; timezone: {schedule['timezone']}", markup=False)
    console.print(f"Pause request: {schedule['pause_before_minutes']} minutes before cutoff")
    if show_scheduler_hint:
        console.print("Scheduler: use `rexp start`, `rexp stop` and `rexp status` to manage execution.")



def _environment_table(environments: list[dict]) -> Table:
    table = Table(title="Experiment environments (selected per run)")
    for col in ("Name", "Manager / source", "Python", "PyTorch", "Accelerators"):
        table.add_column(col)
    for env in environments:
        available = env.get("cuda_available")
        table.add_row(
            env["name"],
            (f"conda: {env['conda_env']}" if env.get("conda_env") else env.get("manager") or "external"),
            env.get("python_version") or "unknown",
            env.get("torch") or ("unknown" if available is None else "unavailable"),
            (f"CUDA {env.get('cuda') or '—'}: " + ("unknown" if available is None else "yes" if available else "no")
             + "\nNPU: " + ("unknown" if env.get("npu_available") is None else "yes" if env["npu_available"] else "no")
             + (f" (torch_npu {env['torch_npu']})" if env.get("torch_npu") else "")
             + '\nMUSA: ' + ('unknown' if env.get('musa_available') is None else 'yes' if env['musa_available'] else 'no')
             + (f" (torch_musa {env['torch_musa']})" if env.get('torch_musa') else '')),
        )
    return table


def _print_environment_report(environments: list[dict], timezone_name: str) -> None:
    console.print(_environment_table(environments))
    if not environments:
        console.print("[yellow]Experiment setup incomplete: no experiment environment registered. "
                      "Use `rexp node env add <name> --conda-env <env>`. "
                      "Prefer a Conda environment separate from the platform runtime.[/yellow]")
    for env in environments:
        console.print(f"  {env['name']} interpreter: {env.get('python') or 'unresolved'}")
        console.print(f"  {env['name']} description: {env.get('description') or '—'}", markup=False)
        versions = env.get("key_packages")
        summary = (", ".join(f"{k}={v}" for k, v in (versions or {}).items())
                   or ("none of the tracked packages installed" if versions is not None else "unknown"))
        console.print(f"  {env['name']} packages: {summary}", markup=False)
        console.print(f"  {env['name']} detected: {_display_timestamp(env.get('detected_at'), timezone_name) or '—'}", markup=False)
        if env.get("package_inventory_error"):
            console.print(f"  {env['name']} probe error: {env['package_inventory_error']}", markup=False)
        if env.get("npu_error"):
            console.print(f"  {env['name']} NPU probe error: {env['npu_error']}", markup=False)


def _print_default_env_note(default: Optional[dict]) -> None:
    if default and default.get("uses_platform_runtime"):
        console.print(
            "[yellow]No experiment environment named 'default' is registered. "
            "Runs without `environment:` use the platform Python; select a registered "
            "environment explicitly for experiments.[/yellow]"
        )


@app.command()
def init(
    root: Optional[str] = typer.Option(None, "--root", "-r", help="Platform root directory"),
    node_id: Optional[str] = typer.Option(None, "--node-id", help="Node id (default: hostname)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Use defaults, never prompt"),
    skip_default_env: bool = typer.Option(False, "--skip-default-env", help="Initialize storage only; skip runtime and experiment environment setup"),
    env_manager: str = typer.Option("auto", "--env-manager", help="Environment manager: auto (uv, then conda, then venv), uv, conda or venv"),
    install_manager: Optional[str] = typer.Option(None, "--install-manager", help="Explicitly allow installing uv or conda if missing"),
    save_default: bool = typer.Option(False, "--save-default", help="Save this root for ordinary terminal commands even when PLATFORM_ROOT is set"),
):
    """Initialize a new platform root."""
    if not root and not yes and sys.stdin.isatty():
        try:
            root = str(resolve_platform_root(None, interactive=True))
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1)
    try:
        resolved = resolve_platform_root(root)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    from rexp.core.paths import read_user_config_root

    current_root = read_user_config_root()
    if current_root and current_root != resolved:
        if os.environ.get("PLATFORM_ROOT") and not save_default:
            console.print(
                f"[yellow]Note: PLATFORM_ROOT is set for this command; "
                f"the saved platform root remains {current_root}.[/yellow]"
            )
        else:
            console.print(
                f"[yellow]Note: the saved platform root is {current_root}; "
                f"initializing here will switch it to {resolved}.[/yellow]"
            )
    source_checkout = _source_repo_dir()
    commit = get_git_commit(source_checkout) if source_checkout else None
    try:
        paths = Paths(resolved)
        if paths.platform_config().exists():
            existing = load_platform_config(paths)
            if node_id and existing.node_id != node_id:
                raise RuntimeError("Existing root has a different node id; its configuration was not changed.")
            console.print(f"Using existing platform at {paths.root}")
        else:
            paths = init_platform(resolved, node_id=node_id, git_commit=commit)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    cfg = load_platform_config(paths)
    store = _store(paths)
    det = node_local.detect_local_node(cfg.platform_version)
    det["node_id"] = cfg.node_id
    det["status"] = "ONLINE"
    store.upsert_node(**det)
    store.close()
    if save_default or not os.environ.get("PLATFORM_ROOT") or not current_root:
        from rexp.core.machine import load_machine_config, save_machine_config

        machine_cfg = load_machine_config()
        if machine_cfg.get("platform_root") != str(paths.root):
            machine_cfg.pop("runtime_python", None)
            machine_cfg.pop("command_entry", None)
        machine_cfg.update(
            {
                "platform_root": str(paths.root),
                "node_id": cfg.node_id,
            }
        )
        save_machine_config(machine_cfg)
    console.print(f"[green]Platform initialized at {paths.root}[/green]")
    console.print(f"Node id: {cfg.node_id}")
    if not skip_default_env:
        from rexp.server.setup import setup_default_environment
        from rexp.server import environments as env_setup
        try:
            node = load_nodes_config(paths)
            available = env_setup.available_managers()
            if install_manager and install_manager not in {"uv", "conda"}:
                raise ValueError("--install-manager must be uv or conda.")
            if install_manager and env_manager not in {"auto", install_manager}:
                raise ValueError("--env-manager and --install-manager must select the same manager.")
            choice = install_manager
            if (env_manager == "auto" and not node.environment_manager and not any(available.values())
                    and not install_manager and not yes and sys.stdin.isatty()):
                choice = typer.prompt("No Conda or uv found. Install a manager? [uv/conda/venv (decline installation)]", default="uv").strip().lower()
                if choice in {"n", "no", "不", "否", "不安装"}:
                    choice = "venv"
                if choice not in {"uv", "conda", "venv"}:
                    raise ValueError("Choose uv, conda or venv.")
            if not yes and not sys.stdin.isatty() and env_manager == "auto" and not node.environment_manager and not any(available.values()) and not choice:
                raise ValueError("No Conda or uv found. Ask the user, then use --install-manager uv|conda or --env-manager venv; --yes uses venv without installing a manager.")
            if choice in {"uv", "conda"} and not available.get(choice):
                console.print(f"Installing {choice} inside {paths.internal_dir()}...")
                available[choice] = env_setup.install_manager(paths, choice)
            manager = env_setup.select_manager(available, choice or env_manager, node.environment_manager)
            console.print(f"Environment manager: {manager.kind} ({manager.executable or sys.executable})")
            env_setup.prepare_runtime(paths, manager)
            node.environment_manager = manager
            save_nodes_config(paths, node)
            command = env_setup.register_command(manager.runtime_python)
            if save_default or not os.environ.get("PLATFORM_ROOT") or not current_root:
                machine_cfg = load_machine_config()
                machine_cfg.update(runtime_python=manager.runtime_python, command_entry=command['path'])
                save_machine_config(machine_cfg)
            console.print(f"User command: {command['path']}")
            if command.get("new_terminal_required"):
                console.print("Open a new login/interactive terminal to load your user PATH; the absolute command above works now.")
            console.print(f"Platform runtime: {manager.runtime_python}")
            console.print(f"Managed experiment directory: {paths.root / 'env'}")
            console.print("Preparing default experiment environment...")
            result = setup_default_environment(paths)
        except (RuntimeError, ValueError, OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
            console.print(f"Experiment environment setup incomplete: {exc}", markup=False)
            console.print("Storage is initialized. Fix the cause and rerun the same init command; existing data is preserved.")
            raise typer.Exit(1)
        console.print(f"Default experiment environment registered: {result.get('python') or 'existing default'}")
    if not load_nodes_config(paths).environments:
        console.print("[yellow]Experiment setup incomplete: no experiment environment registered.[/yellow]")
        console.print("Next: run `rexp init` to configure environments, or register an existing interpreter with "
                      "`rexp node env add <name> --python <path> --description <purpose>`. "
                      "Prefer a different environment from the platform runtime. No scheduler has been started.")


@app.command()
def doctor(json_output: bool = typer.Option(False, "--json")):
    """Show platform runtime, host hardware and experiment envs separately."""
    paths = None
    try:
        paths = Paths(resolve_platform_root(None))
    except RuntimeError:
        pass
    info = doctor_info(paths)
    if json_output:
        _json(info)
        return
    runtime = info["platform_runtime"]
    table = Table(title="Platform runtime (does not need PyTorch)")
    table.add_column("Item")
    table.add_column("Value", overflow="fold")
    for item, value in (
        ("Python", runtime["python_version"]),
        ("Executable", runtime["python_executable"]),
        ("Platform root", info["platform_root"] or "not set; run `rexp init --root <dir>`"),
        ("Node id", info.get("node_id") or "not initialized"),
        ("Conda CLI", info["conda_executable"] or "not found"),
        ("uv CLI", info.get("uv_executable") or "not found"),
        ("Environment manager", (info.get("environment_manager") or {}).get("kind", "not configured; run rexp init")),
        ("Managed environment directory", info.get("managed_env_directory") or "not configured"),
    ):
        table.add_row(item, value)
    console.print(table)
    hardware = info["node"]
    table = Table(title="Host hardware")
    table.add_column("Item")
    table.add_column("Value")
    for item, value in (
        ("CPU cores", hardware["cpu_cores"]),
        ("RAM (GB)", hardware["ram_gb"]),
        ("Accelerator backend", hardware.get("accelerator_backend") or "none detected"),
        (_accelerator_label(hardware), _gpu_summary(hardware)),
        (f"{_accelerator_label(hardware)} memory (MB)", hardware["gpu_vram_mb"]),
        (f"{_accelerator_label(hardware)} driver", hardware["gpu_driver"] or "unknown"),
    ):
        table.add_row(item, str(value))
    console.print(table)
    if hardware.get("accelerator_probe_error"):
        console.print(f"Accelerator probe failed: {hardware['accelerator_probe_error']}", markup=False)
    _print_environment_report(info["environments"], load_platform_config(paths).timezone)
    _print_default_env_note(info.get("default_experiment_environment"))


@app.command()
def start(
    foreground: bool = typer.Option(False, "--foreground", help="Run directly instead of delegating to an installed service"),
    resume_interrupted: bool = typer.Option(False, "--resume-interrupted", help="Resume only work interrupted by scheduler/node shutdown; keep manually paused runs paused"),
):
    """Run the scheduler in the foreground; resume queued work and valid paused runs."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    state = store.get_platform_status() or {}
    from rexp.core.process import is_process_alive

    if state.get("status") in ("RUNNING", "IDLE", "SCHEDULE_BLOCKED", "STOPPING") and (
        state.get("scheduler_pid") and not is_process_alive(state["scheduler_pid"])
    ):
        store.set_platform_status(
            PlatformStatus.OFF.value,
            stopped_at=now_iso(),
            last_error="previous scheduler process is no longer alive; state reset",
        )
        paths.stop_request().unlink(missing_ok=True)
        console.print("Previous scheduler is no longer running; recovering its state.")
        state = store.get_platform_status() or {}
    if state.get("status") in ("RUNNING", "IDLE", "SCHEDULE_BLOCKED", "STOPPING"):
        console.print(f"[red]Platform already running ({state.get('status')}). Use `rexp stop` first.[/red]")
        raise typer.Exit(1)
    from rexp.server.scheduler import Scheduler

    from rexp.server import autostart
    if not foreground and autostart.start_managed(paths):
        console.print("Scheduler started as a background systemd service.")
        store.close()
        return
    sched = Scheduler(paths, store, resume_interrupted=resume_interrupted)
    console.print("[green]Platform started. Ctrl+C to stop.[/green]")
    console.print("Startup recovery: only interrupted runs are resumed; manually paused runs stay paused." if resume_interrupted else
                  "Startup recovery: PAUSED/RECOVERABLE runs with valid checkpoints are requeued and assigned available accelerators.")
    import signal
    previous_handlers = {}
    def request_shutdown(_signum, _frame):
        sched._stop_flag.set()
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, request_shutdown)
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        store.close()
    console.print("Platform stopped.")


@app.command()
def autostart(
    enabled: Optional[bool] = typer.Option(None, "--enable/--disable", help="Enable/disable scheduler startup at boot; disabling does not stop running work"),
    json_output: bool = typer.Option(False, "--json"),
):
    """Show or configure scheduler boot startup (Linux systemd)."""
    paths = _paths()
    _require_initialized(paths)
    from rexp.server import autostart as startup
    try:
        data = startup.status(paths) if enabled is None else startup.configure(paths, enabled)
    except (RuntimeError, OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(data)
    else:
        console.print(f"Scheduler boot autostart: {'enabled' if data['enabled'] else 'disabled'}")
        console.print(f"Ready before SSH login: {data['boot_ready']}; managed service active: {data['active']}")
        if data.get('message'):
            console.print(data['message'], markup=False)
        console.print(f"Scheduler log: {data['log_path']}", markup=False)
        console.print("Disabling autostart does not stop current work; use rexp stop to stop the scheduler.")


@app.command()
def stop():
    """Stop the scheduler; request checkpoints, then terminate remaining runners at timeout."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    cfg = load_platform_config(paths)
    state = store.get_platform_status() or {}
    if state.get("status") in (None, PlatformStatus.OFF.value):
        console.print("Platform is already OFF.")
        return
    from rexp.core.process import is_process_alive

    stale = state.get("status") in (
        PlatformStatus.RUNNING.value,
        PlatformStatus.IDLE.value,
        PlatformStatus.SCHEDULE_BLOCKED.value,
        PlatformStatus.STOPPING.value,
    ) and state.get("scheduler_pid") and not is_process_alive(state.get("scheduler_pid"))
    if stale:
        store.set_platform_status(PlatformStatus.OFF.value, stopped_at=now_iso())
        paths.stop_request().unlink(missing_ok=True)
        console.print("Platform was already down (stale state cleaned).")
        return
    from rexp.server import autostart as startup
    if startup.stop_managed(paths):
        console.print("Scheduler service stopped; boot autostart preference is unchanged.")
        store.close()
        return
    console.print("Requesting graceful stop. Experiments must save a checkpoint and honor the pause request.\nRemaining runners may be terminated at timeout; work since the last checkpoint may be lost.")
    paths.stop_request().write_text(now_iso(), encoding="utf-8")
    recorded_pid = (store.get_platform_status() or {}).get("scheduler_pid")
    deadline = time.time() + cfg.stop_timeout_seconds
    while time.time() < deadline:
        cur = store.get_platform_status() or {}
        if cur.get("status") == PlatformStatus.OFF.value:
            console.print("[green]Platform stopped.[/green]")
            return
        # The scheduler process exited but the DB still shows a transitional
        # state (e.g. STOPPING): finalize it as OFF.
        if recorded_pid and not is_process_alive(recorded_pid):
            store.set_platform_status(PlatformStatus.OFF.value, stopped_at=now_iso())
            paths.stop_request().unlink(missing_ok=True)
            console.print("[green]Platform stopped.[/green]")
            return
        time.sleep(1.0)
    console.print("[yellow]Timed out waiting for platform to stop; check `rexp status`.[/yellow]")
    raise typer.Exit(1)


@app.command()
def status(json_output: bool = typer.Option(False, "--json")):
    """Show a concise platform, node, and run count summary."""
    paths = _paths()
    _require_initialized(paths)
    if json_output:
        _json(services.status_summary(paths))
        return
    info = services.status_summary(paths)
    scheduler = info["scheduler"]
    console.print(f"Platform: {_pretty_status(scheduler['status'])}  (node: {info['node_id']}, version {info['platform_version']})")
    if scheduler["stale"]:
        console.print(f"[yellow]Scheduler process is gone; recorded {scheduler['recorded_status']} state is stale.[/yellow]")
    console.print(f"Root: {info['platform_root']}")
    console.print(f"Scheduler boot autostart: {'on' if info['autostart']['enabled'] else 'off'}")
    console.print(f"Automatic evaluation: {'on' if info['auto_evaluate'] else 'off'}")
    node = info["node"]
    console.print(f"Node: {node.get('hostname')} | {_accelerator_label(node)}: {_gpu_summary(node)} | CPU {node.get('cpu_cores')} | RAM {node.get('ram_gb')}GB")
    counts = info["runs_by_status"]
    console.print("Runs by status: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"))
    if not scheduler["accepting_work"] and any(counts.get(s.value, 0) for s in QUEUED_STATUSES):
        console.print("[yellow]Scheduler is not running; queued runs need `rexp start` in a persistent session.[/yellow]")


@node_app.command("info")
def node_info(json_output: bool = typer.Option(False, "--json")):
    """Show local node hardware."""
    paths = _paths()
    _require_initialized(paths)
    det = service_node_info(paths)
    if json_output:
        _json(det)
        return
    table = Table(title=f"Host hardware — {det['node_id']}")
    table.add_column("Property")
    table.add_column("Value")
    for k, v in det.items():
        if k == "node_id":
            continue
        display_key = {"gpu_count": "npu_logical_device_count", "gpu_vram_mb": "npu_hbm_mb_per_device"}.get(k, k.replace("gpu_", "npu_", 1)) if det.get("accelerator_backend") == "npu" and k.startswith("gpu_") else k
        table.add_row(display_key, str(v))
    console.print(table)


@env_app.command("create")
def node_env_create(
    name: str,
    description: str = typer.Option(..., "--description", help="Purpose, suitable workloads and known restrictions"),
    python: Optional[str] = typer.Option(None, "--python", help="Python version (uv/conda) or installed executable (uv/venv)"),
):
    """Create and register an isolated experiment environment using the bound manager."""
    paths = _paths()
    _require_initialized(paths)
    from rexp.server.environments import create_environment
    try:
        result = create_environment(paths, name, description, python)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        console.print(f"Environment setup failed: {exc}", markup=False)
        raise typer.Exit(1)
    console.print(f"Environment '{name}' created and registered: {result['python']}", markup=False)


@env_app.command("add")
def node_env_add(
    name: str,
    conda_env: Optional[str] = typer.Option(None, "--conda-env", help="conda env name"),
    python: Optional[str] = typer.Option(None, "--python", help="explicit python executable"),
    description: Optional[str] = typer.Option(None, "--description", help="Purpose, suitable workloads and known restrictions"),
):
    """Register an experiment environment on this node."""
    if not conda_env and not python:
        console.print("[red]Provide --conda-env or --python.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
    if description is not None:
        description = description.strip()
        if not description:
            console.print("[red]Description must not be blank.[/red]")
            raise typer.Exit(1)
    previous = node_cfg.environments.get(name)
    if description is None and previous and previous.conda_env == conda_env and (
        python is None or previous.python == python
    ):
        description = previous.description
    env = NodeEnvironment(name=name, conda_env=conda_env, python=python, description=description)
    if conda_env and not python:
        from rexp.server.scheduler import resolve_conda_python
        env.python = resolve_conda_python(conda_env)
    changed = previous is None or previous.conda_env != env.conda_env or previous.python != env.python
    if changed:
        try:
            services.ensure_environment_unused(paths, name)
        except ValueError as exc:
            console.print(str(exc), markup=False)
            raise typer.Exit(1)
    console.print(f"Environment '{name}' registered (python: {env.python or 'unresolved'}).", markup=False)
    node_cfg.environments[name] = env
    save_nodes_config(paths, node_cfg)
    store = _store(paths)
    store.delete_env_cache(name)
    store.close()
    if not description:
        console.print("[yellow]No environment description. Add its purpose and restrictions with `rexp node env update NAME --description TEXT`.[/yellow]")


@env_app.command("list")
def node_env_list(
    json_output: bool = typer.Option(False, "--json", help="Machine-readable environment purposes and version summaries"),
):
    """List registered environments; probe them live when the cache is missing/stale."""
    paths = _paths()
    _require_initialized(paths)
    environments = env_list(paths)
    if json_output:
        sys.stdout.write(json.dumps(environments, ensure_ascii=False, indent=2) + "\n")
    else:
        _print_environment_report(environments, load_platform_config(paths).timezone)


@env_app.command("show")
def node_env_show(
    name: str,
    json_output: bool = typer.Option(False, "--json"),
    refresh: bool = typer.Option(False, "--refresh", help="Wait for a fresh probe of this environment"),
):
    """Show environment purpose and all installed package versions."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = env_show(paths, name, refresh=refresh)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        sys.stdout.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    else:
        _print_environment_report([info], load_platform_config(paths).timezone)
        table = Table(title="Installed packages")
        table.add_column("Package")
        table.add_column("Version")
        for package, version in sorted((info.get("packages") or {}).items(), key=lambda item: item[0].lower()):
            table.add_row(Text(package), Text(version))
        if info.get("packages"):
            console.print(table)


@env_app.command("update")
def node_env_update(
    name: str,
    description: str = typer.Option(..., "--description", help="Purpose, suitable workloads and known restrictions"),
):
    """Update the introduction without changing the interpreter or its packages."""
    paths = _paths()
    _require_initialized(paths)
    try:
        services.env_update(paths, name, description)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Environment '{name}' description updated.", markup=False)


@env_app.command("remove")
def node_env_remove(name: str):
    """Remove an environment registration."""
    paths = _paths()
    _require_initialized(paths)
    try:
        services.env_remove(paths, name)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Environment '{name}' registration removed; its files were kept.", markup=False)


@env_app.command("install-deps")
def node_env_install_deps(
    name: str,
    research: bool = typer.Option(False, "--research", help="Also install the optional research package preset; use project deps for project-specific versions."),
    yes: bool = typer.Option(False, "--yes", help="Confirm package changes to this experiment environment"),
):
    """Install the platform runtime dependencies into an experiment environment."""
    from rexp.server.dependencies import install_environment_dependencies

    paths = _paths()
    _require_initialized(paths)
    if not yes:
        console.print("Review the target environment, stop the scheduler, then pass --yes to modify packages.")
        raise typer.Exit(1)
    try:
        result = install_environment_dependencies(paths, name, research=research)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Dependencies installed into {result['python']}. Use `rexp node env show {name} --refresh` to verify.", markup=False)


@node_app.command("schedule-set")
def node_schedule_set(
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled", help="Enable/disable the daily cutoff; does not start/stop the scheduler"),
    latest_run_time: Optional[str] = typer.Option(None, "--latest-run-time", help="Daily cutoff HH:MM, e.g. 23:00"),
    timezone: Optional[str] = typer.Option(None, "--timezone", help="IANA timezone for the daily cutoff"),
    pause_before_minutes: Optional[int] = typer.Option(None, "--pause-before-minutes", min=0, help="Minutes before the cutoff to request a pause"),
):
    """Show/set the daily cutoff. Use rexp start for the scheduler. No arguments: read only."""
    paths = _paths()
    _require_initialized(paths)
    try:
        schedule = services.node_schedule(paths, enabled=enabled, latest_run_time=latest_run_time,
                                         timezone=timezone, pause_before_minutes=pause_before_minutes)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    _print_daily_run_window(schedule, show_scheduler_hint=True)


@node_app.command("devices")
def node_devices(
    allow: Optional[list[str]] = typer.Option(None, "--allow", help="Allow a current device index or stable UUID; repeat for multiple devices"),
    all_devices: bool = typer.Option(False, "--all", help="Allow every visible device, including newly added cards"),
    no_devices: bool = typer.Option(False, "--none", help="Disable new accelerator allocations; CPU runs remain available"),
    json_output: bool = typer.Option(False, "--json"),
):
    """Show or configure this platform's device pool, pinned to stable UUIDs."""
    paths = _paths()
    _require_initialized(paths)
    try:
        data = services.node_devices(paths, allow, all_devices=all_devices, no_devices=no_devices)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(data)
        return
    console.print(f"Device access: {data['mode']}")
    table = Table("Index", "Device", "Stable UUID", "Access")
    for device in data['devices']:
        table.add_row(str(device['index']), device['name'], device['stable_id'] or "unavailable",
                      "allowed" if device['allowed'] else "excluded")
    console.print(table)
    for value in data['missing_device_uuids']:
        console.print(f"Missing allowed device: {value}; no replacement will be used", markup=False)
    console.print(data['message'])


@node_app.command("gpu-limit")
def node_gpu_limit(
    max_per_run: Optional[int] = typer.Option(None, "--max-per-run", min=1),
    unlimited: bool = typer.Option(False, "--unlimited"),
):
    """Limit accelerators per ordinary run or per Ray Tune trial (legacy command name)."""
    paths = _paths()
    _require_initialized(paths)
    try:
        current = services.node_gpu_limit(paths, max_per_run, unlimited=unlimited)["max_gpus_per_run"]
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    label = _accelerator_label(service_node_info(paths))
    console.print(f"Maximum {label}s per ordinary run / Ray Tune trial: {current if current is not None else 'unlimited'}")


@project_app.command("create")
def project_create(
    project: str,
    version: str = typer.Option("v1", "--version"),
    template: str = typer.Option("default", "--template"),
):
    """Scaffold research/<project>/<version>/ from a template."""
    paths = _paths()
    _require_initialized(paths)
    try:
        created = services.create_project(paths, project, version, template)
    except (ValueError, FileNotFoundError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Project created: {created['path']}", markup=False)
    console.print("Edit configs/*.yaml, then `rexp submit ...`")


@project_app.command("list")
def project_list():
    """List projects and their versions in the platform root."""
    from rexp.server.services import list_projects

    paths = _paths()
    _require_initialized(paths)
    projects = list_projects(paths)
    table = Table(title="Projects")
    table.add_column("Project")
    table.add_column("Versions")
    for project in projects:
        table.add_row(project["project"], ", ".join(project["versions"]) or "(none)")
    console.print(table)
    if not projects:
        console.print("No projects. Create one with `rexp project create <name> --version v1`.")


@deps_app.command("check")
def project_deps_check(
    project: str, version: str,
    environment: str = typer.Option(..., "--environment", help="registered experiment environment"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Read requirements.txt and report missing or conflicting packages."""
    from rexp.server.dependencies import check_project_dependencies

    paths = _paths()
    _require_initialized(paths)
    try:
        report = check_project_dependencies(paths, project, version, environment)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _print_record(report, paths, json_output)


@deps_app.command("install")
def project_deps_install(
    project: str, version: str,
    environment: str = typer.Option(..., "--environment", help="registered experiment environment"),
    sha256: str = typer.Option(..., "--sha256", help="requirements hash returned by deps check"),
    yes: bool = typer.Option(False, "--yes", "-y", help="confirm changes to this environment"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Install checked requirements into an idle, registered experiment environment."""
    from rexp.server.dependencies import install_project_dependencies

    if not yes:
        console.print("[red]Review `rexp project deps check` first, then pass its --sha256 and --yes.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    try:
        report = install_project_dependencies(paths, project, version, environment, sha256)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _print_record(report, paths, json_output)

def _show_assets(items: list[dict]) -> None:
    if not items:
        console.print("(empty)")
        return
    table = Table("Name", "Status", "Source", "Repo id", "Size", "Description")
    for it in items:
        size = _human_size(it.get("size_bytes"))
        table.add_row(
            it.get("name", "?"),
            it.get("status", "?"),
            it.get("source", "?"),
            it.get("repo_id") or "-",
            size,
            it.get("description") or "",
        )
    console.print(table)

    if any(item.get("status") == "downloading" for item in items):
        console.print("Downloading: Size shows downloaded bytes, not the final asset size.")


def _asset_show_one(info: dict, paths: Paths, json_output: bool = False) -> None:
    _print_record(info, paths, json_output)


def _human_size(size: int | None) -> str:
    if size is None:
        return "-"
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
    raise AssertionError("unreachable")


@model_app.command("list")
def model_list(json_output: bool = typer.Option(False, "--json", help="Return machine-readable asset records with offset-aware timestamps.")):
    """List models in models_store."""
    paths = _paths()
    _require_initialized(paths)
    items = asset_registry.list_models(paths)
    _json(items) if json_output else _show_assets(items)


@model_app.command("show")
def model_show(name: str, json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use.")):
    """Show one model asset (manifest + path)."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.get_model(paths, name), paths, json_output)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


@model_app.command("add")
def model_add(
    name: str,
    source: Optional[str] = typer.Option(None, "--source", help="local | modelscope | huggingface (default: modelscope for --repo-id, local for --path)"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="repo id to download"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory to copy in"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Add a model: copy a local dir or download a repo into models_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_model(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info, paths, json_output)
    if info["status"] == "failed":
        raise typer.Exit(1)


@model_app.command("update")
def model_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Update model metadata (description / source / repo id)."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.update_model(paths, name, description=description, source=source, repo_id=repo_id), paths, json_output)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


@model_app.command("retry")
def model_retry(name: str, json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use.")):
    """Retry a failed model download under the same asset name."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.retry_model(paths, name, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info, paths, json_output)
    if info["status"] == "failed":
        raise typer.Exit(1)


@model_app.command("remove")
def model_remove(name: str, yes: bool = typer.Option(False, "--yes", "-y", help="skip confirmation")):
    """Delete a model asset (models_store/<name>)."""
    paths = _paths()
    _require_initialized(paths)
    if not yes and not typer.confirm(f"Remove model '{name}'? This deletes models_store/{name}."):
        raise typer.Exit(0)
    try:
        info = asset_registry.remove_model(paths, name)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Removed: {info['name']}[/green]")


@dataset_app.command("list")
def dataset_list(json_output: bool = typer.Option(False, "--json", help="Return machine-readable asset records with offset-aware timestamps.")):
    """List datasets in datasets_store."""
    paths = _paths()
    _require_initialized(paths)
    items = asset_registry.list_datasets(paths)
    _json(items) if json_output else _show_assets(items)


@dataset_app.command("show")
def dataset_show(name: str, json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use.")):
    """Show one dataset asset."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.get_dataset(paths, name), paths, json_output)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


@dataset_app.command("add")
def dataset_add(
    name: str,
    source: Optional[str] = typer.Option(None, "--source", help="local | modelscope | huggingface (default: modelscope for --repo-id, local for --path)"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="repo id to download"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory to copy in"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Add a dataset: copy a local dir or download a repo into datasets_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_dataset(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info, paths, json_output)
    if info["status"] == "failed":
        raise typer.Exit(1)


@dataset_app.command("update")
def dataset_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use."),
):
    """Update dataset metadata."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.update_dataset(paths, name, description=description, source=source, repo_id=repo_id), paths, json_output)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


@dataset_app.command("retry")
def dataset_retry(name: str, json_output: bool = typer.Option(False, "--json", help="Keep offset-aware timestamps for machine use.")):
    """Retry a failed dataset download under the same asset name."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.retry_dataset(paths, name, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info, paths, json_output)
    if info["status"] == "failed":
        raise typer.Exit(1)


@dataset_app.command("remove")
def dataset_remove(name: str, yes: bool = typer.Option(False, "--yes", "-y", help="skip confirmation")):
    """Delete a dataset asset (datasets_store/<name>)."""
    paths = _paths()
    _require_initialized(paths)
    if not yes and not typer.confirm(f"Remove dataset '{name}'? This deletes datasets_store/{name}."):
        raise typer.Exit(0)
    try:
        info = asset_registry.remove_dataset(paths, name)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Removed: {info['name']}[/green]")


@app.command()
def submit(
    project: Optional[str] = typer.Argument(None, help="Project name (or omit when using --project-dir)."),
    version: Optional[str] = typer.Argument(None, help="Version label (default v1)."),
    project_dir: Optional[str] = typer.Option(None, "--project-dir", help="Local project directory to submit over the lab node broker."),
    version_opt: Optional[str] = typer.Option(None, "--version", help="Project version when using --project-dir (default v1)."),
    config: str = typer.Option(..., "--config", "-c", help="path to experiment YAML"),
):
    """Submit an experiment (via `--project-dir` to the local lab broker, or `<project> <version>` to PLATFORM_ROOT)."""
    sock = configured_socket()
    if project_dir or sock:
        if not project_dir:
            raise typer.BadParameter("Pass `--project-dir <path>` when submitting to a lab node broker.")
        if not sock:
            from rexp.cli.lab import socket_path
            sock = socket_path()
        from rexp.server.lab_client import submit as broker_submit
        _lab_output(broker_submit(sock, project_dir, config, version=version_opt or version or "v1"))
        return
    if not project or not version:
        raise typer.BadParameter("Specify `<project> <version> --config <yaml>`, or `--project-dir <dir> --config <yaml>`.")
    paths = _paths()
    _require_initialized(paths)
    config_path = Path(config).expanduser().resolve()
    try:
        rec = submit_run(paths, project, version, str(config_path))
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        expected = paths.project_dir(project, version) / "configs"
        if expected.exists():
            console.print(f"Configs available under {expected}:")
            for name in sorted(p.name for p in expected.glob("*.yaml")):
                console.print(f"  {name}")
        else:
            console.print(
                f"Run `rexp project create {project} --version {version}` first."
            )
        raise typer.Exit(1)
    except Exception as exc:
        console.print(
            f"[red]Invalid config or submit failed: {type(exc).__name__}: {exc}[/red]"
        )
        raise typer.Exit(1)
    console.print(
        f"[green]Submitted {project}/{version}/{rec['run_id']}[/green] (status PENDING)"
    )
    scheduler = rec["scheduler"]
    console.print(f"Scheduler: {scheduler['status']} (process alive: {scheduler['alive']}).")
    if not scheduler["accepting_work"]:
        console.print("[yellow]Submission queued only. Run `rexp start` in a persistent session to execute it.[/yellow]")
    if not rec.get("environment"):
        node_cfg = load_nodes_config(paths)
        if "default" not in node_cfg.environments:
            console.print(
                "[yellow]This run will use the platform Python because `environment:` is omitted "
                "and no 'default' experiment environment is registered. "
                "For accelerator experiments, set `environment:` to a registered environment.[/yellow]"
            )


@app.command()
def queue(
    page: int = typer.Option(1, "--page"),
    page_size: int = typer.Option(30, "--page-size"),
    json_output: bool = typer.Option(False, "--json"),
):
    """List queued descriptions, resource requests and wait reasons."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "queue", page=page, page_size=page_size))
        return
    paths = _paths()
    _require_initialized(paths)
    snapshot = services.queue_snapshot(paths)
    rows, scheduler = snapshot["runs"], snapshot["scheduler"]
    if json_output:
        _json(snapshot)
        return
    table = Table(title="Queue", box=box.SQUARE, padding=0)
    table.add_column("run_id", no_wrap=True)
    table.add_column("desc", max_width=28, no_wrap=True, overflow="ellipsis")
    table.add_column("status", no_wrap=True)
    table.add_column("request", max_width=24, overflow="fold")
    table.add_column("wait_reason", overflow="fold")
    for run in rows:
        resources = json.loads(run.get("resources") or "{}")
        request = ", ".join(f"{k}={v}" for k, v in resources.items() if v is not None)
        table.add_row(run["run_id"], Text(" ".join((run.get("description") or "—").split())),
                      _pretty_status(run["status"]), Text(request or "—"), Text(run.get("wait_reason") or "—"))
    console.print(table)
    if snapshot.get('trials'):
        trials = Table(title='Queued Tune trials', box=box.SQUARE)
        for label in ('search/trial', 'priority', 'wait_reason'):
            trials.add_column(label)
        for trial in snapshot['trials']:
            trials.add_row(f"{trial['run_id']}/{trial['trial_id']}", str(trial['priority']), Text(trial.get('wait_reason') or 'awaiting dispatch'))
        console.print(trials)
    if (rows or snapshot.get('trials')) and not scheduler["accepting_work"]:
        console.print("[yellow]Scheduler is not accepting work; queued runs need `rexp start` in a persistent session.[/yellow]")


@app.command()
def runs(
    page: int = typer.Option(1, "--page", help="Page number when connected to a lab node broker."),
    project: Optional[str] = typer.Option(None, "--project"),
    search: Optional[str] = typer.Option(None, "--search", help="Search run IDs, descriptions, projects, topics and studies."),
    topic: Optional[str] = typer.Option(None, "--topic", help="Filter by research topic."),
    stage: Optional[str] = typer.Option(None, "--stage", help="Filter by smoke/small/full/analysis/search."),
    status_filter: Optional[str] = typer.Option(None, "--status"),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable run records."),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", min=1, help="Latest N records; terminal defaults to 30, JSON defaults to all"),
    all_runs: bool = typer.Option(False, "--all", help="Show all matching records"),
):
    """List runs newest first; terminal defaults to the latest 30."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "runs", page=page))
        return
    if all_runs and limit is not None:
        console.print("[red]--all and --limit cannot be used together.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    effective_limit = None if all_runs or (json_output and limit is None) else (limit or 30)
    rows = store.list_runs(project=project, status=status_filter,
                           limit=effective_limit + 1 if effective_limit is not None else None,
                           newest_first=True, search=search, research_topic=topic, stage=stage)
    truncated = effective_limit is not None and len(rows) > effective_limit
    if truncated:
        rows = rows[:effective_limit]
    platform_timezone = load_platform_config(paths).timezone
    if json_output:
        payload = {"schema_version": 1, "runs": [{
            "run_id": r["run_id"],
            "project": r["project"],
            "version": r["version"],
            "experiment_name": r.get("experiment_name"),
            "run_kind": r.get("run_kind", "experiment"),
            "progress_unit": "trials" if r.get("run_kind") == "tune" else "samples",
            "description": r.get("description"),
            "research_topic": r.get("research_topic"), "study": r.get("study"), "stage": r.get("stage"),
            "status": r["status"],
            "progress": r.get("progress"),
            "total_samples": r.get("total_samples"),
            "allocated_gpu_ids": _allocated_gpu_ids(r),
            "environment": r.get("environment"),
            "submitted_at": r.get("submitted_at"),
            "submitted_display": _display_timestamp(r.get("submitted_at"), platform_timezone),
        } for r in rows]}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        store.close()
        return
    table = Table(title=f"Runs ({len(rows)})", box=box.SQUARE, padding=0)
    table.add_column("run_id", no_wrap=True)
    table.add_column("desc", min_width=12, max_width=28, no_wrap=True, overflow="ellipsis")
    table.add_column(_accelerator_label(store.get_node(load_nodes_config(paths).node_id) or service_node_info(paths)), no_wrap=True, max_width=9, overflow="ellipsis")
    table.add_column("status", no_wrap=True, max_width=20, overflow="ellipsis")
    table.add_column("progress", no_wrap=True, max_width=20, overflow="ellipsis")
    table.add_column("submitted", no_wrap=True, width=19)
    for r in rows:
        table.add_row(
            r["run_id"],
            Text(" ".join((r.get("description") or "—").split())),
            Text(_gpu_ids_display(r)),
            _pretty_status(r["status"]),
            _progress_display(r),
            _display_timestamp(r.get("submitted_at"), platform_timezone) or "—",
        )
    console.print(table)
    if truncated:
        console.print(f"Showing the latest {effective_limit} matching records; use `rexp runs --all` or `--limit N`.")
    store.close()


@run_app.command("show")
def run_show(run_id: str, json_output: bool = typer.Option(False, "--json")):
    """Show one run record."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id))
        return
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = services.get_run(paths, run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    if json_output:
        _json(r)
        store.close()
        return
    platform_cfg = load_platform_config(paths)
    device_key = "allocated_npu_ids" if _accelerator_label(store.get_node(load_nodes_config(paths).node_id) or service_node_info(paths)) == "NPU" else "allocated_gpu_ids"
    for k in (
        "run_id", "project", "version", "experiment_name", "description", "run_kind", "status", "target_node",
        "environment", "allocated_gpu_ids", "seed", "progress", "total_samples", "progress_unit", "pid", "python_executable", "submitted_at",
        "started_at", "finished_at", "error_message", "wait_reason", "git_commit", "prev_run_id",
    ):
        if r.get(k) is not None:
            value = _display_timestamp(r[k], platform_cfg.timezone) if k in {"submitted_at", "started_at", "finished_at"} else r[k]
            console.print(f"{device_key if k == 'allocated_gpu_ids' else k}: {value}")
        elif k in {"description", "total_samples", "allocated_gpu_ids"}:
            console.print(f"{device_key if k == 'allocated_gpu_ids' else k}: —")
    if r.get("total_samples") is not None and r.get("progress") is not None:
        remaining_key = "remaining_trials" if r.get("run_kind") == "tune" else "remaining_samples"
        console.print(f"{remaining_key}: {max(0, r['total_samples'] - r['progress']):g}")
    configured = ExperimentConfig.from_yaml_text(r["config_snapshot"])
    if not configured.evaluation:
        evaluation_state = "not configured"
    elif (r.get("error_message") or "").startswith("evaluation failed:"):
        evaluation_state = "failed"
    elif r.get("evaluation_results") is not None:
        evaluation_state = "recorded"
    elif r["status"] != ExperimentStatus.COMPLETED.value:
        evaluation_state = "waiting for execution to complete"
    else:
        evaluation_state = "pending (automatic evaluation off)" if not platform_cfg.auto_evaluate else "pending"
    checkpoint = r["checkpoint"]
    checkpoint_display = _display_record(checkpoint['latest'], platform_cfg.timezone)
    console.print(f"checkpoint: {json.dumps(checkpoint_display, ensure_ascii=False) if checkpoint_display else 'none'}", markup=False)
    console.print(f"can_resume: {checkpoint['can_resume']}; reason: {checkpoint['resume_blocked_reason'] or 'ready'}")
    console.print(f"progress_since_checkpoint: {checkpoint['progress_since_checkpoint']}")
    console.print(f"evaluation: {evaluation_state}; configured: {configured.evaluation}")
    console.print(f"analysis scripts configured: {configured.analysis or 'none'}")
    run_dir = paths.run_dir_for(r)
    console.print(f"run_dir: {run_dir}")
    console.print(f"log: {run_dir / 'logs' / 'experiment.log'}")
    console.print(f"results: {run_dir / 'artifacts'} | {run_dir / 'evaluation'} | {run_dir / 'analysis'}")
    if r["storage_cleanup"]:
        last = r["storage_cleanup"][-1]
        when = _display_timestamp(last.get("at"), platform_cfg.timezone)
        console.print(f"storage cleanup: {last['state']} at {when}; details: {run_dir / 'metadata' / 'storage-cleanup.jsonl'}", markup=False)
    store.close()


@run_app.command("clean")
def run_clean(
    run_id: str,
    yes: bool = typer.Option(False, "--yes", help="Permanently clear checkpoints/ and artifacts/; default is preview only"),
    json_output: bool = typer.Option(False, "--json", help="Return storage estimates and cleanup results as JSON"),
):
    """Clear checkpoints/ and artifacts/ contents, keeping run records and analysis."""
    sock = configured_socket()
    if sock:
        if not yes:
            typer.confirm(f"clean {run_id}?", abort=True)
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id, action="clean", body={"confirmRunId": run_id}))
        return
    paths = _paths()
    _require_initialized(paths)
    try:
        result = services.clean_run(paths, run_id, confirm=yes)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Cleanup failed: {exc}\n")
        raise typer.Exit(1)
    if json_output:
        _json(result)
        return
    console.print(f"{run_id}: {'Cleanup completed' if yes else 'Storage preview (nothing deleted)'}", markup=False)
    table = Table(box=box.SQUARE, padding=(0, 1))
    for label in ("directory", "size", "disk estimate", "files"):
        table.add_column(label)
    for entry in result["entries"]:
        table.add_row(Text(entry["path"]), _human_size(entry["bytes"]), _human_size(entry["disk_bytes_estimate"]), str(entry["files"]))
    console.print(table)
    console.print(f"Total: {_human_size(result['bytes'])}; estimated disk usage: {_human_size(result['disk_bytes_estimate'])}")
    console.print("Kept: run record, project scripts/configs, metadata, logs, evaluation, analysis and the two directory shells.")
    if result["blocked_reason"]:
        console.print(result["blocked_reason"], markup=False)
    if yes:
        console.print(f"Cleanup history: {result['audit_log']}", markup=False)
    elif result["eligible"]:
        console.print(f"Run `rexp run clean {run_id} --yes` to clear both directories.", markup=False)
    console.print(result["warning"], markup=False)


@run_app.command("logs")
def run_logs(run_id: str, lines: int = typer.Option(50, "--lines", "-n", min=1, max=1000),
             json_output: bool = typer.Option(False, "--json")):
    """Show the last lines of an experiment log."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "logs", run_id=run_id, lines=lines))
        return
    paths = _paths()
    _require_initialized(paths)
    try:
        result = services.run_logs(paths, run_id, lines)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(result)
    elif result["exists"]:
        sys.stdout.write(result["text"])
    else:
        console.print(f"No experiment log yet for {run_id} (status: {result['status']}).")


@run_app.command("pause")
def pause(run_id: str, json_output: bool = typer.Option(False, "--json")):
    """Request a cooperative pause at an experiment checkpoint; do not kill the process."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id, action="pause", body={}))
        return
    paths = _paths()
    _require_initialized(paths)
    try:
        result = services.pause_run(paths, run_id)
    except (OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(result)
    else:
        console.print(f"{run_id}: pause requested; wait for PAUSED. The experiment must honor pause requests.")


@run_app.command("resume")
def resume(run_id: str, json_output: bool = typer.Option(False, "--json")):
    """Resume a PAUSED/RECOVERABLE run from its latest checkpoint."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id, action="resume", body={}))
        return
    paths = _paths()
    _require_initialized(paths)
    from rexp.server.services import resume_run

    try:
        result = resume_run(paths, run_id)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json({**result, "scheduler": services.scheduler_info(paths)})
    else:
        console.print(f"[green]{run_id} queued for resume.[/green]")
        if not services.scheduler_info(paths)["accepting_work"]:
            console.print("Scheduler is not accepting work; use `rexp start` to start scheduling.")


@run_app.command("cancel")
def cancel(
    run_id: str,
    yes: bool = typer.Option(False, "--yes", help="Confirm cancellation when connected to a lab node broker."),
    json_output: bool = typer.Option(False, "--json"),
):
    """Cancel scheduling and request a running experiment to exit cooperatively."""
    sock = configured_socket()
    if sock:
        if not yes:
            typer.confirm(f"cancel {run_id}?", abort=True)
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id, action="cancel", body={"confirmRunId": run_id}))
        return
    paths = _paths()
    _require_initialized(paths)
    try:
        result = services.cancel_run(paths, run_id)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if json_output:
        _json(result)
    elif result["cancellation"]["process_alive"]:
        console.print(f"{run_id}: cancellation requested; runner is still exiting. CANCELLED does not confirm process exit.")
    else:
        console.print(f"{run_id} cancelled; no live runner process group detected.")


@run_app.command("retry")
def retry(
    run_id: str,
    config: Optional[str] = typer.Option(None, "--config", "-c", help="replacement config YAML"),
):
    """Retry a run as a NEW run (run_XXX); the old run is preserved."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "run", run_id=run_id, action="retry", body={}))
        return
    paths = _paths()
    _require_initialized(paths)
    try:
        result = services.retry_run(paths, run_id, config)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Retry created {result['run_id']} (previous {run_id} kept).")
    if not services.scheduler_info(paths)["accepting_work"]:
        console.print("Scheduler is not running; use `rexp start` in a persistent session.")


@run_app.command("eval")
def eval(
    run_id: str,
    evaluator: Optional[str] = typer.Option(None, "--evaluator", "--script"),
):
    """Run evaluation scripts for a run (writes runs/.../evaluation/metrics.json)."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "evaluate", run_id=run_id, script=evaluator))
        return
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    try:
        results = services.eval_run(paths, run_id, evaluator)
    except Exception as exc:
        sys.stderr.write(f"Evaluation failed: {type(exc).__name__}: {exc}\n")
        raise typer.Exit(1)
    console.print(
        f"[green]Evaluation written: {paths.run_dir_for(r) / 'evaluation' / 'metrics.json'}[/green]"
    )
    _print_record(results, paths)
    store.close()


@run_app.command("analyze")
def analyze(
    run_id: str,
    script: Optional[str] = typer.Option(None, "--script"),
):
    """Run analysis scripts for a run (writes runs/.../analysis/)."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "analyze", run_id=run_id, script=script))
        return
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    try:
        summary = services.analyze_run(paths, run_id, script)
    except Exception as exc:
        console.print(f"Analysis failed: {type(exc).__name__}: {exc}", markup=False)
        raise typer.Exit(1)
    console.print(
        f"[green]Analysis written: {paths.run_dir_for(r) / 'analysis'}[/green]"
    )
    _print_record(summary, paths)
    store.close()


@run_app.command("results")
def run_results_cmd(run_id: str):
    """Read structured evaluation metrics, analysis summaries, and output file inventory for a run."""
    sock = configured_socket()
    if sock:
        from rexp.server.lab_client import request
        _lab_output(request(sock, "results", run_id=run_id))
        return
    paths = _paths()
    _require_initialized(paths)
    _json(services.run_results(paths, run_id))


@app.command("exec")
def exec_experiment(
    project: str = typer.Argument(..., help="Registered project name."),
    version: str = typer.Argument("v1", help="Project version label."),
    config: str = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    root: Optional[str] = typer.Option(None, "--root", help="Optional PLATFORM_ROOT override."),
):
    """Execute a registered experiment synchronously in the foreground (designed for Slurm allocations)."""
    import signal as _signal
    from rexp.core.accelerators import accelerator_runtime_environment
    from rexp.core.process import kill_process_tree
    from rexp.server.scheduler import resolve_env_python, runner_import_root

    paths = _paths(root)
    _require_initialized(paths)
    cfg_cand = Path(config).expanduser()
    if not cfg_cand.is_file() and not cfg_cand.is_absolute():
        proj_rel = paths.project_dir(project, version) / cfg_cand
        if proj_rel.is_file():
            cfg_cand = proj_rel
    config_path = cfg_cand.resolve()
    try:
        rec = submit_run(paths, project, version, str(config_path))
    except Exception as exc:
        console.print(f"[red]Failed to prepare experiment run: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)

    run_id = rec["run_id"]
    node_cfg = load_nodes_config(paths)
    env_name = rec.get("environment") or "default"
    python_exe = resolve_env_python(node_cfg, env_name)
    if not python_exe:
        store = _store(paths)
        try:
            store.update_run(
                run_id,
                status=ExperimentStatus.FAILED.value,
                error_message=f"experiment Python for environment {env_name!r} not found",
                finished_at=now_iso(),
            )
        finally:
            store.close()
        console.print(f"[red]Experiment Python for environment {env_name!r} not found.[/red]")
        raise typer.Exit(1)

    # Parse BOTH SLURM_JOB_GPUS (true physical indices under Slurm cgroups) and CUDA_VISIBLE_DEVICES
    raw_slurm_gpus = os.environ.get("SLURM_JOB_GPUS", "").strip()
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpu_ids: list[int] = []
    vis_gpu_ids: list[int] = []
    device_uuids: list[str] = []

    if raw_slurm_gpus and raw_slurm_gpus.lower() not in ("none", "nodevfiles"):
        for tok in raw_slurm_gpus.split(","):
            t = tok.strip()
            if t.isdigit():
                gpu_ids.append(int(t))

    if raw_vis and raw_vis.lower() not in ("none", "nodevfiles"):
        for tok in raw_vis.split(","):
            t = tok.strip()
            if not t:
                continue
            if t.isdigit():
                vis_gpu_ids.append(int(t))
            else:
                device_uuids.append(t)

    if not gpu_ids:
        gpu_ids = vis_gpu_ids

    # Atomically claim PENDING -> RUNNING so a concurrent `rexp start` scheduler cannot double-launch
    store = _store(paths)
    try:
        claimed = store.update_run_if_status(
            run_id,
            (ExperimentStatus.PENDING.value,),
            status=ExperimentStatus.RUNNING.value,
            pid=os.getpid(),
            started_at=now_iso(),
            heartbeat_at=now_iso(),
            python_executable=python_exe,
            allocated_gpu_ids=json.dumps(gpu_ids) if gpu_ids else None,
            allocated_device_uuids=json.dumps(device_uuids) if device_uuids else None,
        )
    finally:
        store.close()

    if not claimed:
        console.print(f"[red]Run {run_id} was already claimed by another scheduler.[/red]")
        raise typer.Exit(1)

    import_root = runner_import_root(paths, str(Path(__file__).resolve().parents[2]))
    env = accelerator_runtime_environment()
    env["PYTHONPATH"] = str(import_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["PLATFORM_ROOT"] = str(paths.root)
    env["REXP_PLATFORM_ROOT"] = str(paths.root)
    cmd = [python_exe, "-m", "rexp.server.runner", "--root", str(paths.root), "--run-id", run_id]

    run_dir = paths.run_dir_for(rec)
    pause_file = run_dir / "logs" / "pause.request"
    pause_written = {"done": False}

    def _write_pause_request() -> None:
        if pause_written["done"]:
            return
        pause_written["done"] = True
        try:
            pause_file.parent.mkdir(parents=True, exist_ok=True)
            pause_file.write_text(now_iso(), encoding="utf-8")
        except OSError:
            pass
        st_pause = _store(paths)
        try:
            st_pause.update_run_if_status(
                run_id,
                (ExperimentStatus.RUNNING.value,),
                status=ExperimentStatus.PAUSING.value,
            )
        finally:
            st_pause.close()

    proc: Optional[subprocess.Popen] = None
    interrupted = {"flag": False, "sig": 0, "count": 0}
    pause_sig = {"flag": False, "sig": 0}
    prev_handlers: dict[int, object] = {}

    def _handle_terminate(signum, _frame):
        interrupted["flag"] = True
        interrupted["sig"] = signum
        interrupted["count"] += 1

    def _handle_pause(signum, _frame):
        pause_sig["flag"] = True
        pause_sig["sig"] = signum

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(_signal, sig_name, None)
        if sig is not None:
            try:
                prev_handlers[sig] = _signal.signal(sig, _handle_terminate)
            except (OSError, ValueError):
                pass
    if hasattr(_signal, "SIGUSR1"):
        sig_usr1 = _signal.SIGUSR1
        try:
            prev_handlers[sig_usr1] = _signal.signal(sig_usr1, _handle_pause)
        except (OSError, ValueError):
            pass

    rc = 1
    try:
        if interrupted["flag"]:
            _write_pause_request()
            rc = 128 + int(interrupted["sig"] or 15)
        elif pause_sig["flag"]:
            _write_pause_request()
            rc = 0
        else:
            popen_kwargs: dict = {"cwd": str(import_root), "env": env}
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            store = _store(paths)
            try:
                store.update_run(run_id, pid=proc.pid, heartbeat_at=now_iso())
            finally:
                store.close()
            while True:
                if pause_sig["flag"]:
                    _write_pause_request()
                if interrupted["flag"]:
                    _write_pause_request()
                    break
                try:
                    rc = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if interrupted["flag"] and proc.poll() is None:
                # Give runner a brief cooperative checkpoint window via logs/pause.request first
                grace_deadline = time.monotonic() + 5.0
                while proc.poll() is None and time.monotonic() < grace_deadline and interrupted["count"] < 2:
                    try:
                        rc = proc.wait(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            if interrupted["flag"] and proc.poll() is None:
                # Graceful SIGTERM first so runner/experiment can flush checkpoints before forced kill
                try:
                    if os.name != "nt":
                        os.killpg(proc.pid, _signal.SIGTERM)
                    else:
                        proc.terminate()
                except OSError:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    rc = proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        kill_process_tree(proc.pid)
                    except Exception:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    try:
                        rc = proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        rc = 128 + int(interrupted["sig"] or 15)
    except Exception as exc:
        console.print(f"[red]Failed to launch experiment runner: {type(exc).__name__}: {exc}[/red]")
        rc = 1
    finally:
        for sig, prev in prev_handlers.items():
            try:
                _signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
        # Never leave the child runner orphaned if an unexpected exception aborts the wait loop
        if proc is not None and proc.poll() is None:
            try:
                kill_process_tree(proc.pid)
            except Exception:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                pass
        # Atomically finalize DB state if child exited abnormally or via signal while still RUNNING/PAUSING
        store = _store(paths)
        try:
            if interrupted["flag"]:
                final_status = ExperimentStatus.CANCELLED.value
                err_msg = f"Terminated by signal {interrupted['sig']}"
            elif pause_sig["flag"]:
                final_status = ExperimentStatus.PAUSED.value if rc == 0 else ExperimentStatus.FAILED.value
                err_msg = None if rc == 0 else f"Runner exited with code {rc} after signal {pause_sig['sig']}"
            else:
                final_status = ExperimentStatus.COMPLETED.value if rc == 0 else ExperimentStatus.FAILED.value
                err_msg = None if rc == 0 else f"Runner exited with code {rc}"
            store.update_run_if_status(
                run_id,
                (ExperimentStatus.RUNNING.value, ExperimentStatus.PAUSING.value),
                status=final_status,
                finished_at=now_iso(),
                exit_code=rc,
                error_message=err_msg,
            )
        finally:
            store.close()

    raise typer.Exit(rc)


@app.command("mcp")
def server_mcp():
    """Run the server-native MCP server (local platform access, stdio)."""
    from rexp.server.mcp import _run

    _run()


@app.command()
def version():
    """Show platform version."""
    console.print(f"REXP {__version__}")


def main() -> None:
    # Keep the originally installed global command usable after init bootstraps
    # a private platform runtime. The target process sees its own interpreter
    # and does not forward again. Explicit root selection is respected.
    from rexp.server.environments import configured_runtime
    target = configured_runtime(sys.argv[1:])
    if target:
        raise SystemExit(subprocess.call([target, "-m", "rexp", *sys.argv[1:]]))
    app(prog_name="rexp")


if __name__ == "__main__":
    main()
