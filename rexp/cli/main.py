"""REXP CLI: `lab <command>`. Thin layer over Application Service logic."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from rexp.server.analysis import run_analysis
from rexp.server.services import (
    doctor_info, env_list, env_show, node_info as service_node_info, platform_facts, submit_run,
)
from rexp.core.config import (
    init_platform,
    load_nodes_config,
    load_platform_config,
    save_nodes_config,
    save_platform_config,
)
from rexp.core.paths import Paths, resolve_platform_root, write_user_config_root
from rexp.core.process import is_process_alive
from rexp.core.resources import template_root
from rexp.core.provenance import environment_snapshot, get_git_commit, write_run_provenance
from rexp.core.schemas import ExperimentConfig, NodeEnvironment
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import QUEUED_STATUSES, ExperimentStatus, PlatformStatus
from rexp.core.storage import create_run_dirs
from rexp.server.evaluation import run_evaluations
from rexp.server import assets as asset_registry
from rexp.server import node as node_local
from rexp.version import __version__

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Research Experiment Platform (REXP)")
console = Console()

node_app = typer.Typer(help="节点配置：硬件、实验环境、每日运行时间限制、GPU 上限。", no_args_is_help=True)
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

run_app = typer.Typer(help="Run management: show / logs / resume / cancel / retry / eval / analyze.", no_args_is_help=True)
app.add_typer(run_app, name="run")

platform_app = typer.Typer(help="Platform facts (machine-readable, for agents).", no_args_is_help=True)
app.add_typer(platform_app, name="platform")


def _paths(root: Optional[str] = None) -> Paths:
    try:
        return Paths(resolve_platform_root(root))
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print(
            "First initialize a platform root: `lab init --root <directory>`"
        )
        raise typer.Exit(1)


def _store(paths: Paths) -> StateStore:
    return StateStore(paths)


def _require_initialized(paths: Paths) -> None:
    if not paths.platform_config().exists():
        console.print("[red]Platform not initialized. Run `lab init --root <directory>` first.[/red]")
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


def _display_timestamp(value: str | None, timezone_name: str) -> str:
    """Render stored offset-aware timestamps in the platform's display timezone."""
    if not value:
        return ""
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if timestamp.tzinfo is None:
        return timestamp.strftime("%Y-%m-%d %H:%M:%S")  # Old naive values cannot be converted.
    try:
        display_tz = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        display_tz = timezone(timedelta(hours=8)) if timezone_name == "Asia/Shanghai" else timezone.utc
    return timestamp.astimezone(display_tz).strftime("%Y-%m-%d %H:%M:%S")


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


def _gpu_ids_display(run: dict) -> str:
    ids = _allocated_gpu_ids(run)
    return json.dumps(ids, separators=(",", ":")) if ids else "—"


def _effective_scheduler_status(state: dict) -> tuple[str, bool]:
    """Read the real scheduler state without rewriting its persisted record."""
    recorded = state.get("status") or PlatformStatus.OFF.value
    active = {
        PlatformStatus.RUNNING.value, PlatformStatus.IDLE.value,
        PlatformStatus.SCHEDULE_BLOCKED.value, PlatformStatus.STOPPING.value,
    }
    stale = recorded in active and not is_process_alive(state.get("scheduler_pid"))
    return (PlatformStatus.OFF.value if stale else recorded), stale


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
            if len(names) == 1:
                name, count = next(iter(names.items()))
                return f"{count} × {name}"
            models = ", ".join(f"{name} ×{count}" for name, count in names.items())
            return f"{sum(names.values())} GPUs ({models})"
    count = node.get("gpu_count") or 0
    if not count:
        return "none"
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
        f"Hardware: GPU {_gpu_summary(n)} | CPU {n['cpu_cores']} | RAM {n['ram_gb']}GB"
    )
    _print_daily_run_window(facts["schedule"])
    _print_environment_report(facts["environments"])
    _print_default_env_note(facts.get("default_experiment_environment"))
    console.print("Tip: agents should use `lab platform info --json` before designing experiments.")


def _print_daily_run_window(schedule: dict, *, show_scheduler_hint: bool = False) -> None:
    enabled = schedule["enabled"]
    cutoff = schedule.get("latest_run_time")
    state = "开启" if enabled and cutoff else (
        "未生效（已开启，但尚未设置每日截止时间）" if enabled else "关闭（不限制每日运行时段）"
    )
    console.print(f"每日运行时间限制：{state}")
    console.print(f"每日截止时间：{cutoff or '未设置'}；时区：{schedule['timezone']}", markup=False)
    inactive = "" if enabled and cutoff else "（启用限制并设置截止时间后生效）"
    console.print(f"提前请求暂停：{schedule['pause_before_minutes']} 分钟{inactive}")
    if show_scheduler_hint:
        console.print("实验调度器：用 `lab start` 启动、`lab stop` 停止；用 `lab status` 查看运行状态。")


def _environment_table(environments: list[dict]) -> Table:
    table = Table(title="Experiment environments (selected per run)")
    for col in ("Name", "Conda env", "Python", "PyTorch", "PyTorch CUDA", "CUDA usable"):
        table.add_column(col)
    for env in environments:
        available = env.get("cuda_available")
        table.add_row(
            env["name"],
            env.get("conda_env") or "",
            env.get("python_version") or "unknown",
            env.get("torch") or ("unknown" if available is None else "unavailable"),
            env.get("cuda") or ("unknown" if available is None else "none"),
            "unknown" if available is None else ("yes" if available else "no"),
        )
    return table


def _print_environment_report(environments: list[dict]) -> None:
    console.print(_environment_table(environments))
    for env in environments:
        console.print(f"  {env['name']} interpreter: {env.get('python') or 'unresolved'}")
        console.print(f"  {env['name']} description: {env.get('description') or '—'}", markup=False)
        versions = env.get("key_packages")
        summary = (", ".join(f"{k}={v}" for k, v in (versions or {}).items())
                   or ("none of the tracked packages installed" if versions is not None else "unknown"))
        console.print(f"  {env['name']} packages: {summary}", markup=False)
        console.print(f"  {env['name']} detected: {env.get('detected_at') or '—'}", markup=False)
        if env.get("package_inventory_error"):
            console.print(f"  {env['name']} probe error: {env['package_inventory_error']}", markup=False)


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
        if os.environ.get("PLATFORM_ROOT"):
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
        paths = init_platform(
            resolved,
            node_id=node_id,
            git_commit=commit,
        )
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
    if not os.environ.get("PLATFORM_ROOT"):
        from rexp.core.machine import load_machine_config, save_machine_config

        machine_cfg = load_machine_config()
        machine_cfg.update(
            {
                "platform_root": str(paths.root),
                "node_id": cfg.node_id,
            }
        )
        save_machine_config(machine_cfg)
    console.print(f"[green]Platform initialized at {paths.root}[/green]")
    console.print(f"Node id: {cfg.node_id}")
    console.print("Next: register an experiment environment with `lab node env add <name> --conda-env <env>`, then create a project.")


@app.command()
def doctor():
    """Show platform runtime, host hardware and experiment envs separately."""
    paths = None
    try:
        paths = Paths(resolve_platform_root(None))
    except RuntimeError:
        pass
    info = doctor_info(paths)
    runtime = info["platform_runtime"]
    table = Table(title="Platform runtime (does not need PyTorch)")
    table.add_column("Item")
    table.add_column("Value", overflow="fold")
    for item, value in (
        ("Python", runtime["python_version"]),
        ("Executable", runtime["python_executable"]),
        ("Platform root", info["platform_root"] or "not set; run `lab init --root <dir>`"),
        ("Node id", info.get("node_id") or "not initialized"),
        ("Conda CLI", info["conda_executable"] or "not found"),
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
        ("GPU", _gpu_summary(hardware)),
        ("GPU VRAM (MB)", hardware["gpu_vram_mb"]),
        ("GPU driver", hardware["gpu_driver"] or "unknown"),
    ):
        table.add_row(item, str(value))
    console.print(table)
    _print_environment_report(info["environments"])
    _print_default_env_note(info.get("default_experiment_environment"))


@app.command()
def start():
    """启动实验调度器，自动接续队列及有有效断点的暂停任务；前台运行。"""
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
        console.print(f"[red]Platform already running ({state.get('status')}). Use `lab stop` first.[/red]")
        raise typer.Exit(1)
    from rexp.server.scheduler import Scheduler

    sched = Scheduler(paths, store)
    console.print("[green]Platform started. Ctrl+C to stop.[/green]")
    console.print("自动续跑：启动时有有效断点的暂停/可恢复任务将重新入队，并按当前空闲资源分配显卡。")
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        pass
    console.print("Platform stopped.")


@app.command()
def stop():
    """停止实验调度器：先请求暂停运行中的实验，再退出。"""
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
    console.print("Requesting graceful stop (pausing running experiments)...")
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
    console.print("[yellow]Timed out waiting for platform to stop; check `lab status`.[/yellow]")
    raise typer.Exit(1)


@app.command()
def status():
    """Show a concise platform, node, and run count summary."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    cfg = load_platform_config(paths)
    state = store.get_platform_status() or {}
    effective_status, stale = _effective_scheduler_status(state)
    node = service_node_info(paths)
    console.print(
        f"Platform: {_pretty_status(effective_status)}  (node: {cfg.node_id}, version {cfg.platform_version})"
    )
    if stale:
        console.print(f"[yellow]Scheduler process is gone; recorded {state.get('status')} state is stale.[/yellow]")
    console.print(f"Root: {paths.root}")
    console.print(f"Automatic evaluation: {'on' if cfg.auto_evaluate else 'off'}")
    if node:
        console.print(
            f"Node: {node.get('hostname')} | GPU: {_gpu_summary(node)} "
            f"| CPU {node.get('cpu_cores')} | RAM {node.get('ram_gb')}GB"
        )
    runs = store.list_runs()
    counts: dict[str, int] = {}
    for r in runs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    console.print(
        "Runs by status: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none")
    )
    if effective_status in (PlatformStatus.OFF.value, PlatformStatus.ERROR.value) and any(
        counts.get(s.value, 0) for s in QUEUED_STATUSES
    ):
        console.print("[yellow]Scheduler is not running; queued runs need `lab start` in a persistent session.[/yellow]")
    store.close()


@node_app.command("info")
def node_info():
    """Show local node hardware."""
    paths = _paths()
    _require_initialized(paths)
    det = service_node_info(paths)
    table = Table(title=f"Host hardware — {det['node_id']}")
    table.add_column("Property")
    table.add_column("Value")
    for k, v in det.items():
        if k == "node_id":
            continue
        table.add_row(k, str(v))
    console.print(table)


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

        resolved = resolve_conda_python(conda_env)
        if resolved:
            env.python = resolved
            console.print(f"[green]Environment '{name}' registered (python: {resolved}).[/green]")
        else:
            console.print(
                f"[yellow]Environment '{name}' registered, but conda env '{conda_env}' could not be "
                f"resolved in this shell. Run from a conda-activated terminal, or re-add with "
                f"--python <path>.[/yellow]"
            )
    else:
        console.print(f"[green]Environment '{name}' registered.[/green]")
    node_cfg.environments[name] = env
    save_nodes_config(paths, node_cfg)
    store = _store(paths)
    store.delete_env_cache(name)
    store.close()
    if not description:
        console.print("[yellow]No environment description. Add its purpose and restrictions with `lab node env update NAME --description TEXT`.[/yellow]")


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
        _print_environment_report(environments)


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
        _print_environment_report([info])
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
    node_cfg = load_nodes_config(paths)
    if name not in node_cfg.environments:
        console.print(f"Environment '{name}' is not registered.", markup=False)
        raise typer.Exit(1)
    if not description.strip():
        console.print("[red]Description must not be blank.[/red]")
        raise typer.Exit(1)
    node_cfg.environments[name].description = description.strip()
    save_nodes_config(paths, node_cfg)
    console.print(f"Environment '{name}' description updated.", markup=False)


@env_app.command("remove")
def node_env_remove(name: str):
    """Remove an environment registration."""
    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
    if name not in node_cfg.environments:
        console.print(f"[yellow]Environment '{name}' is not registered.[/yellow]")
        raise typer.Exit(1)
    del node_cfg.environments[name]
    save_nodes_config(paths, node_cfg)
    store = _store(paths)
    store.delete_env_cache(name)
    store.close()
    console.print(f"Environment '{name}' removed.")


@env_app.command("install-deps")
def node_env_install_deps(
    name: str,
    research: bool = typer.Option(False, "--research", help="also install research deps (transformers etc.)"),
):
    """Install the platform runtime dependencies into an experiment environment."""
    from rexp.server.scheduler import resolve_conda_python

    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
    env = node_cfg.environments.get(name) if name != "default" else node_cfg.environments.get("default")
    if env is None:
        console.print(
            f"[red]Environment '{name}' is not registered. Run `lab node env add <name> --conda-env ...` first.[/red]"
        )
        raise typer.Exit(1)
    py = None
    if env.python and Path(env.python).expanduser().exists():
        py = env.python
    elif env.conda_env:
        py = resolve_conda_python(env.conda_env)
    if not py:
        console.print(f"[red]Could not resolve python for environment '{name}'.[/red]")
        raise typer.Exit(1)
    pkgs = ["pyyaml", "pydantic", "typer", "rich"]
    if research:
        pkgs += [
            "numpy", "transformers", "accelerate", "datasets",
            "huggingface_hub", "safetensors", "einops", "tqdm",
        ]
    console.print(f"Installing into {py}: {' '.join(pkgs)}")
    r = subprocess.run([py, "-m", "pip", "install", *pkgs])
    if r.returncode != 0:
        console.print("[red]pip install failed.[/red]")
        raise typer.Exit(r.returncode)
    store = _store(paths)
    store.delete_env_cache(name)
    store.close()
    console.print("[green]Dependencies installed. Run `lab node env list` to verify the refreshed environment.[/green]")


@node_app.command("schedule-set")
def node_schedule_set(
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled", help="开启/关闭每日运行时间限制"),
    latest_run_time: Optional[str] = typer.Option(None, "--latest-run-time", help='每日运行截止时间 HH:MM，例如 23:00'),
    timezone: Optional[str] = typer.Option(None, "--timezone", help="每日截止时间使用的时区"),
    pause_before_minutes: Optional[int] = typer.Option(None, "--pause-before-minutes", help="截止前多少分钟请求暂停实验"),
):
    """查看/设置每日运行时间限制；实验调度器用 lab start 启动。无参数时只查看。"""
    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
    if enabled is not None:
        node_cfg.schedule.enabled = enabled
    if latest_run_time is not None:
        if not re.fullmatch(r"\d{1,2}:\d{2}", latest_run_time):
            console.print(f"[red]Invalid --latest-run-time '{latest_run_time}'; expected HH:MM (e.g. 23:00).[/red]")
            raise typer.Exit(1)
        hh, mm = latest_run_time.split(":")
        if not (0 <= int(hh) <= 23 and 0 <= int(mm) <= 59):
            console.print(f"[red]Invalid --latest-run-time '{latest_run_time}'; hours 00-23, minutes 00-59.[/red]")
            raise typer.Exit(1)
        node_cfg.schedule.latest_run_time = latest_run_time
    if timezone:
        node_cfg.schedule.timezone = timezone
    if pause_before_minutes is not None:
        node_cfg.schedule.pause_before_minutes = pause_before_minutes
    if any(value is not None for value in (enabled, latest_run_time, timezone, pause_before_minutes)):
        save_nodes_config(paths, node_cfg)
    _print_daily_run_window(node_cfg.schedule.model_dump(), show_scheduler_hint=True)


@node_app.command("gpu-limit")
def node_gpu_limit(
    max_per_run: Optional[int] = typer.Option(None, "--max-per-run", min=1),
    unlimited: bool = typer.Option(False, "--unlimited"),
):
    """Show or set the maximum number of GPUs one run may use on this node."""
    paths = _paths()
    _require_initialized(paths)
    if max_per_run is not None and unlimited:
        console.print("[red]Choose --max-per-run or --unlimited, not both.[/red]")
        raise typer.Exit(1)
    node_cfg = load_nodes_config(paths)
    if max_per_run is not None or unlimited:
        node_cfg.max_gpus_per_run = None if unlimited else max_per_run
        save_nodes_config(paths, node_cfg)
    current = node_cfg.max_gpus_per_run
    console.print(f"Maximum GPUs per run: {current if current is not None else 'unlimited'}")


@project_app.command("create")
def project_create(
    project: str,
    version: str = typer.Option("v1", "--version"),
    domain: list[str] = typer.Option([], "--domain"),
    template: str = typer.Option("default", "--template"),
):
    """Scaffold research/<project>/<version>/ from a template."""
    paths = _paths()
    _require_initialized(paths)
    dest = paths.project_dir(project, version)
    if dest.exists() and any(dest.iterdir()):
        console.print(f"[red]Project dir already exists and is not empty: {dest}[/red]")
        raise typer.Exit(1)
    templates = template_root(paths)
    tpl_dir = templates / template
    if not tpl_dir.exists():
        available = [p.name for p in templates.iterdir() if p.is_dir()]
        console.print(f"[red]Template '{template}' not found. Available: {available}[/red]")
        raise typer.Exit(1)
    dest.mkdir(parents=True, exist_ok=True)
    for src in tpl_dir.rglob("*"):
        if src.is_dir():
            continue
        if "__pycache__" in src.parts or src.suffix in (".pyc", ".pyo"):
            continue
        target = dest / src.relative_to(tpl_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8")
        text = text.replace("{{project}}", project).replace("{{version}}", version)
        target.write_text(text, encoding="utf-8")
    console.print(f"[green]Project created: {dest}[/green]")
    console.print("Edit configs/*.yaml, then `lab submit ...`")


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
        console.print("No projects. Create one with `lab project create <name> --version v1`.")


@deps_app.command("check")
def project_deps_check(
    project: str, version: str,
    environment: str = typer.Option(..., "--environment", help="registered experiment environment"),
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
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


@deps_app.command("install")
def project_deps_install(
    project: str, version: str,
    environment: str = typer.Option(..., "--environment", help="registered experiment environment"),
    sha256: str = typer.Option(..., "--sha256", help="requirements hash returned by deps check"),
    yes: bool = typer.Option(False, "--yes", "-y", help="confirm changes to this environment"),
):
    """Install checked requirements into an idle, registered experiment environment."""
    from rexp.server.dependencies import install_project_dependencies

    if not yes:
        console.print("[red]Review `lab project deps check` first, then pass its --sha256 and --yes.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    try:
        report = install_project_dependencies(paths, project, version, environment, sha256)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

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


def _asset_show_one(info: dict) -> None:
    sys.stdout.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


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
def model_list():
    """List models in models_store."""
    paths = _paths()
    _require_initialized(paths)
    _show_assets(asset_registry.list_models(paths))


@model_app.command("show")
def model_show(name: str):
    """Show one model asset (manifest + path)."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.get_model(paths, name))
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
):
    """Add a model: copy a local dir or download a repo into models_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_model(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info)
    if info["status"] == "failed":
        raise typer.Exit(1)


@model_app.command("update")
def model_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
):
    """Update model metadata (description / source / repo id)."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.update_model(paths, name, description=description, source=source, repo_id=repo_id))
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


@model_app.command("retry")
def model_retry(name: str):
    """Retry a failed model download under the same asset name."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.retry_model(paths, name, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info)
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
def dataset_list():
    """List datasets in datasets_store."""
    paths = _paths()
    _require_initialized(paths)
    _show_assets(asset_registry.list_datasets(paths))


@dataset_app.command("show")
def dataset_show(name: str):
    """Show one dataset asset."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.get_dataset(paths, name))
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
):
    """Add a dataset: copy a local dir or download a repo into datasets_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_dataset(paths, name, source=source, repo_id=repo_id, path=path, description=description, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info)
    if info["status"] == "failed":
        raise typer.Exit(1)


@dataset_app.command("update")
def dataset_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
):
    """Update dataset metadata."""
    paths = _paths()
    _require_initialized(paths)
    try:
        _asset_show_one(asset_registry.update_dataset(paths, name, description=description, source=source, repo_id=repo_id))
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


@dataset_app.command("retry")
def dataset_retry(name: str):
    """Retry a failed dataset download under the same asset name."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.retry_dataset(paths, name, background=False)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    _asset_show_one(info)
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
    project: str,
    version: str,
    config: str = typer.Option(..., "--config", "-c", help="path to experiment YAML"),
):
    """Submit an experiment (creates runs/<project>/<version>/run_XXX)."""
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
                f"Run `lab project create {project} --version {version}` first."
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
    if not rec.get("environment"):
        node_cfg = load_nodes_config(paths)
        if "default" not in node_cfg.environments:
            console.print(
                "[yellow]This run will use the platform Python because `environment:` is omitted "
                "and no 'default' experiment environment is registered. "
                "For GPU experiments, set `environment:` to a registered environment.[/yellow]"
            )


@app.command()
def queue():
    """List queued experiments."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    runs = store.list_runs(status=[s.value for s in QUEUED_STATUSES])
    table = Table(title="Queue")
    for col in ("run_id", "project/version", "experiment", "status", "wait_reason"):
        table.add_column(col)
    for r in runs:
        table.add_row(
            r["run_id"],
            f"{r['project']}/{r['version']}",
            r["experiment_name"] or "",
            _pretty_status(r["status"]),
            r.get("wait_reason") or "",
        )
    console.print(table)
    effective_status, _ = _effective_scheduler_status(store.get_platform_status() or {})
    if runs and effective_status in (PlatformStatus.OFF.value, PlatformStatus.ERROR.value):
        console.print("[yellow]Scheduler is not running; queued runs need `lab start` in a persistent session.[/yellow]")
    store.close()


@app.command()
def runs(
    project: Optional[str] = typer.Option(None, "--project"),
    status_filter: Optional[str] = typer.Option(None, "--status"),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable run records."),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", min=1, help="最近多少条；终端默认 30 条，JSON 默认全部"),
    all_runs: bool = typer.Option(False, "--all", help="显示全部匹配记录"),
):
    """查看实验记录；终端默认最近 30 条，按提交时间从早到晚显示。"""
    if all_runs and limit is not None:
        console.print("[red]--all 与 --limit 不能同时使用。[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    effective_limit = None if all_runs or (json_output and limit is None) else (limit or 30)
    rows = store.list_runs(project=project, status=status_filter,
                           limit=effective_limit + 1 if effective_limit is not None else None)
    truncated = effective_limit is not None and len(rows) > effective_limit
    if truncated:
        rows = rows[-effective_limit:]
    platform_timezone = load_platform_config(paths).timezone
    if json_output:
        payload = {"schema_version": 1, "runs": [{
            "run_id": r["run_id"],
            "project": r["project"],
            "version": r["version"],
            "experiment_name": r.get("experiment_name"),
            "description": r.get("description"),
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
    table.add_column("GPU", no_wrap=True, max_width=9, overflow="ellipsis")
    table.add_column("status", no_wrap=True, max_width=20, overflow="ellipsis")
    table.add_column("samples", no_wrap=True, max_width=20, overflow="ellipsis")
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
        console.print(f"仅显示最近 {effective_limit} 条匹配记录；用 `lab runs --all` 查看全部，或 `--limit N` 指定条数。")
    store.close()


@run_app.command("show")
def run_show(run_id: str):
    """Show one run record."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    platform_cfg = load_platform_config(paths)
    for k in (
        "run_id", "project", "version", "experiment_name", "description", "status", "target_node",
        "environment", "allocated_gpu_ids", "seed", "progress", "total_samples", "pid", "python_executable", "submitted_at",
        "started_at", "finished_at", "error_message", "wait_reason", "git_commit", "prev_run_id",
    ):
        if r.get(k) is not None:
            value = _display_timestamp(r[k], platform_cfg.timezone) if k in {"submitted_at", "started_at", "finished_at"} else r[k]
            console.print(f"{k}: {value}")
        elif k in {"description", "total_samples", "allocated_gpu_ids"}:
            console.print(f"{k}: —")
    if r.get("total_samples") is not None and r.get("progress") is not None:
        console.print(f"remaining_samples: {max(0, r['total_samples'] - r['progress']):g}")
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
    console.print(f"evaluation: {evaluation_state}; configured: {configured.evaluation}")
    console.print(f"analysis scripts configured: {configured.analysis or 'none'}")
    run_dir = paths.run_dir(r["project"], r["version"], run_id)
    console.print(f"run_dir: {run_dir}")
    console.print(f"log: {run_dir / 'logs' / 'experiment.log'}")
    console.print(f"results: {run_dir / 'artifacts'} | {run_dir / 'evaluation'} | {run_dir / 'analysis'}")
    store.close()


@run_app.command("logs")
def run_logs(run_id: str, lines: int = typer.Option(50, "--lines", "-n", min=1, max=1000)):
    """Show the last lines of an experiment log."""
    from collections import deque

    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    run = store.get_run(run_id)
    store.close()
    if not run:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    log = paths.run_dir(run["project"], run["version"], run_id) / "logs" / "experiment.log"
    if not log.is_file():
        console.print(f"[yellow]No experiment log yet for {run_id} (status: {run['status']}).[/yellow]")
        return
    with log.open(encoding="utf-8", errors="replace") as handle:
        tail = deque(handle, maxlen=lines)
    console.print("".join(tail), end="", markup=False, highlight=False)


@run_app.command("resume")
def resume(run_id: str):
    """Resume a PAUSED/RECOVERABLE run from its latest checkpoint."""
    paths = _paths()
    _require_initialized(paths)
    from rexp.server.services import resume_run

    try:
        resume_run(paths, run_id)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"[green]{run_id} queued for resume.[/green]")


@run_app.command("cancel")
def cancel(run_id: str):
    """Cancel a run (running ones are paused and marked CANCELLED)."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    if r["status"] in (
        ExperimentStatus.COMPLETED.value,
        ExperimentStatus.FAILED.value,
        ExperimentStatus.CANCELLED.value,
    ):
        console.print(f"[yellow]Run {run_id} is already {r['status']}; nothing to cancel.[/yellow]")
        raise typer.Exit(1)
    store.update_run(run_id, status=ExperimentStatus.CANCELLED.value, wait_reason="cancelled by user")
    pause_file = paths.run_dir(r["project"], r["version"], run_id) / "logs" / "pause.request"
    pause_file.write_text(now_iso(), encoding="utf-8")
    console.print(f"{run_id} cancelled.")
    store.close()


@run_app.command("retry")
def retry(
    run_id: str,
    config: Optional[str] = typer.Option(None, "--config", "-c", help="replacement config YAML"),
):
    """Retry a run as a NEW run (run_XXX); the old run is preserved."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    old = store.get_run(run_id)
    if not old:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    snapshot = old["config_snapshot"]
    if config:
        p = Path(config).expanduser().resolve()
        if not p.exists():
            console.print(f"[red]Config not found: {p}[/red]")
            raise typer.Exit(1)
        try:
            replacement = ExperimentConfig.from_yaml_text(p.read_text(encoding="utf-8"))
            replacement.require_submission_metadata()
            snapshot = replacement.to_yaml_text()
        except Exception as exc:
            console.print(f"[red]Invalid config: {p}[/red]")
            console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
            raise typer.Exit(1)
    new_cfg = ExperimentConfig.from_yaml_text(snapshot)
    new_id = store.next_run_id(old["project"], old["version"])
    rec = {
        **old,
        "run_id": new_id,
        "status": ExperimentStatus.PENDING.value,
        "prev_run_id": old["run_id"],
        "submitted_at": now_iso(),
        "started_at": None,
        "finished_at": None,
        "pid": None,
        "exit_code": None,
        "error_message": None,
        "wait_reason": None,
        "progress": None,
        "checkpoint_meta": None,
        "heartbeat_at": None,
        "python_executable": None,
        "evaluation_results": None,
        "allocated_gpu_ids": None,
        "resume_requested": 0,
        "config_snapshot": snapshot,
        "experiment_name": new_cfg.name,
        "description": new_cfg.description,
        "total_samples": new_cfg.total_samples,
        "environment": new_cfg.environment,
        "target_node": new_cfg.target.node,
        "seed": new_cfg.seed,
        "resources": json.dumps(new_cfg.resources.model_dump(mode="json")),
    }
    store.add_run(rec)
    create_run_dirs(paths, old["project"], old["version"], new_id)
    _write_provenance(paths, rec)
    console.print(f"[green]Retry created {new_id} (previous {run_id} kept as {old['status']}).[/green]")
    store.close()


@run_app.command("eval")
def eval(
    run_id: str,
    evaluator: Optional[str] = typer.Option(None, "--evaluator"),
):
    """Run evaluation scripts for a run (writes runs/.../evaluation/metrics.json)."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    cfg = ExperimentConfig.from_yaml_text(r["config_snapshot"])
    names = [evaluator] if evaluator else (cfg.evaluation or [])
    if not names:
        console.print("[yellow]No evaluators configured; pass --evaluator <name>.[/yellow]")
        raise typer.Exit(1)
    try:
        results = run_evaluations(paths, r, names)
    except Exception as exc:
        sys.stderr.write(f"Evaluation failed: {type(exc).__name__}: {exc}\n")
        raise typer.Exit(1)
    store.update_run(run_id, evaluation_results=json.dumps(results, ensure_ascii=False))
    console.print(
        f"[green]Evaluation written: {paths.run_dir(r['project'], r['version'], run_id) / 'evaluation' / 'metrics.json'}[/green]"
    )
    console.print(json.dumps(results, ensure_ascii=False, indent=2))
    store.close()


@run_app.command("analyze")
def analyze(
    run_id: str,
    script: Optional[str] = typer.Option(None, "--script"),
):
    """Run analysis scripts for a run (writes runs/.../analysis/)."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    cfg = ExperimentConfig.from_yaml_text(r["config_snapshot"])
    names = [script] if script else (cfg.analysis or [])
    if not names:
        available = sorted(p.stem for p in paths.analysis_dir(r["project"], r["version"]).glob("*.py")
                           if p.stem != "__init__")
        console.print(
            f"[yellow]Run {run_id} has no default analysis in its saved config. "
            f"Available scripts: {', '.join(available) or 'none'}. "
            f"Use `lab run analyze {run_id} --script <name>` if appropriate.[/yellow]"
        )
        raise typer.Exit(1)
    try:
        summary = run_analysis(paths, r, names)
    except Exception as exc:
        sys.stderr.write(f"Analysis failed: {type(exc).__name__}: {exc}\n")
        raise typer.Exit(1)
    console.print(
        f"[green]Analysis written: {paths.run_dir(r['project'], r['version'], run_id) / 'analysis'}[/green]"
    )
    console.print(json.dumps(summary, ensure_ascii=False, indent=2))
    store.close()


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
    app()


if __name__ == "__main__":
    main()
