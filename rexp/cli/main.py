"""REXP CLI: `lab <command>`. Thin layer over Application Service logic."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from rexp.server.analysis import run_analysis
from rexp.server.services import platform_facts, probe_env_cache, submit_run
from rexp.core.config import (
    init_platform,
    load_nodes_config,
    load_platform_config,
    save_nodes_config,
    save_platform_config,
)
from rexp.core.paths import Paths, resolve_platform_root, write_user_config_root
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

node_app = typer.Typer(help="Node configuration: info / environment / schedule.", no_args_is_help=True)
env_app = typer.Typer(help="Experiment environments on this node.", no_args_is_help=True)
node_app.add_typer(env_app, name="env")
app.add_typer(node_app, name="node")

project_app = typer.Typer(help="Research project management.", no_args_is_help=True)
app.add_typer(project_app, name="project")

model_app = typer.Typer(help="Model assets in models_store.", no_args_is_help=True)
app.add_typer(model_app, name="model")

dataset_app = typer.Typer(help="Dataset assets in datasets_store.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")

run_app = typer.Typer(help="Run management: show / resume / cancel / retry / eval / analyze.", no_args_is_help=True)
app.add_typer(run_app, name="run")

platform_app = typer.Typer(help="Platform facts (machine-readable, for agents).", no_args_is_help=True)
app.add_typer(platform_app, name="platform")

agent_kit_app = typer.Typer(help="Offline agent kit: export / (future) import.", no_args_is_help=True)
app.add_typer(agent_kit_app, name="agent-kit")

repo_app = typer.Typer(help="Platform code repo (skills/templates source).", no_args_is_help=True)
app.add_typer(repo_app, name="repo")

server_app = typer.Typer(help="Experiment server: run / set-host / set-port / config.", no_args_is_help=False, invoke_without_command=True)
app.add_typer(server_app, name="server")

client_app = typer.Typer(help="Client: configure and talk to a server.", no_args_is_help=True)
app.add_typer(client_app, name="client")

client_cfg_app = typer.Typer(help="Client config.", no_args_is_help=True)
client_app.add_typer(client_cfg_app, name="config")


def _paths(root: Optional[str] = None) -> Paths:
    try:
        return Paths(resolve_platform_root(root))
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print(
            "First initialize a platform root: `python lab.py init --root <directory>`"
        )
        raise typer.Exit(1)


def _store(paths: Paths) -> StateStore:
    return StateStore(paths)


def _require_initialized(paths: Paths) -> None:
    if not paths.platform_config().exists():
        console.print("[red]Platform not initialized. Run `lab init --root <directory>` first.[/red]")
        raise typer.Exit(1)


def _repo_dir() -> Path:
    return Path(__file__).resolve().parents[2]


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
        console.print(json.dumps(facts, ensure_ascii=False, indent=2))
        return
    console.print(f"Platform: REXP {facts['platform_version']}  root: {facts['platform_root']}")
    console.print(f"Node: {facts['node_id']}  tz: {facts['timezone']}")
    n = facts["node"]
    console.print(
        f"Hardware: GPU {n['gpu_name'] or 'none'} x{n['gpu_count'] or 0} "
        f"({n['gpu_vram_mb'] or 0}MB) | CPU {n['cpu_cores']} | RAM {n['ram_gb']}GB | "
        f"torch {n['torch'] or '-'} | cuda {n['cuda'] or '-'}"
    )
    s = facts["schedule"]
    console.print(
        f"Schedule: enabled={s['enabled']} latest_run_time={s['latest_run_time']} "
        f"pause_before={s['pause_before_minutes']}min"
    )
    table = Table(title="Environments")
    for col in ("name", "conda_env", "python", "torch", "cuda", "cuda_available"):
        table.add_column(col, overflow="fold" if col == "python" else "ellipsis")
    for e in facts["environments"]:
        table.add_row(
            e["name"],
            e["conda_env"] or "",
            e["python"] or "",
            str(e["torch"] or "?"),
            str(e["cuda"] or "?"),
            str(e["cuda_available"]),
        )
    console.print(table)
    console.print("Tip: agents should use `lab platform info --json` before designing experiments.")


KIT_README = r"""# REXP Agent Kit（离线版）

这是一个自包含的离线工具包，供**另一台电脑上的 Agent** 设计实验和编写测试脚本使用。
平台机与远端机之间不需要网络：把本文件夹整体拷过去即可。

## 目录

- `skills/`：Agent 必须完整阅读的两个 Skill
 - `experiment-authoring/SKILL.md`：设计实验的规范（**第 0 节"获取平台事实"最重要**）
 - `platform-operations/SKILL.md`：平台命令与操作规范
- `facts/platform_facts.json`：平台当前事实快照（硬件/环境/CUDA/调度窗口）。
 远端没有平台时，把它当作 `lab platform info --json` 的输出使用。
- `facts/schemas.md`：实验配置 schema 说明。
- `templates/`：项目模板（default / dlm_kv_staleness），按此结构生成项目。
- `docs/使用说明书.md`：完整平台说明书（人类阅读）。

## 远端 Agent 工作流

1. 完整阅读 `skills/experiment-authoring/SKILL.md`（尤其 §0）与
  `skills/platform-operations/SKILL.md`。
2. 读取 `facts/platform_facts.json`，按其中的 GPU/显存/环境/CUDA/调度窗口设计
  `environment` / `resources` / `estimated_minutes`。
3. 按 `templates/default/` 的结构生成研究项目：
  `research/<project>/<version>/`，内含 experiment/、evaluation/、analysis/、
  configs/（smoke.yaml 必须）、tests/、README.md。
4. 测试脚本放 `tests/test_experiment.py`（unittest 风格即可，运行时 `python -m unittest`）。
5. 把生成的项目目录**原样拷回**平台机的 `PLATFORM_ROOT/research/` 下。

## 平台机收到后

```bash
python lab.py submit <project> <version> --config <root>\research\<project>\<version>\configs\smoke.yaml
python lab.py start
```

## 事实过期

硬件/环境/调度变化后，在平台机重新导出：

```bash
python lab.py agent-kit export
```
"""


@agent_kit_app.command("export")
def agent_kit_export(
   out: Optional[str] = typer.Option(None, "--out", "-o", help="output directory (default: PLATFORM_ROOT/agent-kit)"),
):
   """Export a self-contained offline kit: skills + platform facts + templates + manual."""
   paths = _paths()
   _require_initialized(paths)
   facts = platform_facts(paths)

   out_dir = Path(out).expanduser().resolve() if out else paths.root / "agent-kit"
   repo = _repo_dir()
   targets = {
       "skills/experiment-authoring": repo / "skills" / "experiment-authoring" / "SKILL.md",
       "skills/platform-operations": repo / "skills" / "platform-operations" / "SKILL.md",
       "facts": repo / "docs" / "schemas.md",
       "docs": repo / "docs" / "使用说明书.md",
   }
   for sub, src in targets.items():
       dest = out_dir / sub
       dest.mkdir(parents=True, exist_ok=True)
       shutil.copy2(src, dest / src.name)
   shutil.copytree(repo / "rexp" / "cli" / "templates", out_dir / "templates", dirs_exist_ok=True)
   facts_file = out_dir / "facts" / "platform_facts.json"
   facts_file.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
   (out_dir / "README.md").write_text(KIT_README, encoding="utf-8")
   console.print(f"[green]Agent kit exported to {out_dir}[/green]")
   console.print(f"  skills: {out_dir / 'skills'}")
   console.print(f"  facts:  {facts_file}")
   console.print(f"  templates: {out_dir / 'templates'}")
   console.print("Copy the whole folder to the remote machine; regenerate with `lab agent-kit export` when facts change.")


@app.command()
def init(
    root: Optional[str] = typer.Option(None, "--root", "-r", help="Platform root directory"),
    node_id: Optional[str] = typer.Option(None, "--node-id", help="Node id (default: hostname)"),
    host: str = typer.Option("127.0.0.1", "--host", help="server bind host"),
    port: int = typer.Option(8765, "--port", help="server port (1-65535)"),
    repo: Optional[str] = typer.Option(None, "--repo", help="platform code repo directory (default: auto-detect when running from source)"),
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
        console.print(
            f"[yellow]Note: the saved platform root is {current_root}; "
            f"initializing here will switch it to {resolved}.[/yellow]"
        )
    src_repo = _source_repo_dir()
    repo_dir = Path(repo).expanduser().resolve() if repo else src_repo
    commit = get_git_commit(repo_dir) if repo_dir else None
    try:
        paths = init_platform(
            resolved,
            node_id=node_id,
            git_commit=commit,
            repo_dir=str(repo_dir) if repo_dir else None,
            host=host,
            port=port,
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
                "server": {"host": host, "port": port},
            }
        )
        save_machine_config(machine_cfg)
    console.print(f"[green]Platform initialized at {paths.root}[/green]")
    console.print(f"Node id: {cfg.node_id}")
    console.print("Next: `lab node env add default --conda-env llm-platform`, then `lab project create ...`")


@app.command()
def doctor():
    """Environment / GPU / dependencies check."""
    rows = []
    rows.append(("Python", sys.version.split()[0], sys.executable))
    git = shutil.which("git")
    rows.append(("Git", "available" if git else "missing", git or ""))
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    rows.append(("Conda", "available" if conda else "missing", conda or ""))
    try:
        import torch

        rows.append(("PyTorch", torch.__version__, f"CUDA: {torch.version.cuda or 'none'} | available: {torch.cuda.is_available()}"))
    except Exception as exc:
        rows.append(("PyTorch", "missing", str(exc)))
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        gpu = out.stdout.strip().replace("\n", " | ") or "none detected"
        rows.append(("GPU", gpu, "nvidia-smi"))
    except Exception:
        rows.append(("GPU", "nvidia-smi unavailable", ""))
    try:
        root = resolve_platform_root(None)
        rows.append(("Platform root", str(root), ""))
        paths = Paths(root)
        if paths.platform_config().exists():
            cfg = load_platform_config(paths)
            node_cfg = load_nodes_config(paths)
            rows.append(("Node id", cfg.node_id, ""))
            for name, env in node_cfg.environments.items():
                rows.append((f"Env [{name}]", env.conda_env or env.python or "(default)", env.description or ""))
    except RuntimeError:
        rows.append(("Platform root", "not set", "run `lab init --root <dir>`"))
    table = Table(title="REXP doctor")
    for col in ("Item", "Value", "Detail"):
        table.add_column(col)
    for item, value, detail in rows:
        table.add_row(item, value, detail)
    console.print(table)


@app.command()
def start():
    """Start the scheduler (foreground). Ctrl+C stops gracefully."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    state = store.get_platform_status() or {}
    if state.get("status") in ("RUNNING", "IDLE", "SCHEDULE_BLOCKED", "STOPPING"):
        console.print(f"[red]Platform already running ({state.get('status')}). Use `lab stop` first.[/red]")
        raise typer.Exit(1)
    from rexp.server.plugins import discover_plugins
    from rexp.server.scheduler import Scheduler

    sched = Scheduler(paths, store, plugins=discover_plugins(paths))
    console.print("[green]Platform started. Ctrl+C to stop.[/green]")
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        pass
    console.print("Platform stopped.")


@app.command()
def stop():
    """Request a graceful stop (pause running experiments, then OFF)."""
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
    """Show platform / node / queue / run summary."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    cfg = load_platform_config(paths)
    state = store.get_platform_status() or {}
    node = store.get_node(cfg.node_id) or {}
    console.print(
        f"Platform: {_pretty_status(state.get('status', 'OFF'))}  (node: {cfg.node_id}, version {cfg.platform_version})"
    )
    if node:
        console.print(
            f"Node: {node.get('hostname')} | GPU: {node.get('gpu_name') or 'none'} x{node.get('gpu_count') or 0} "
            f"({node.get('gpu_vram_mb') or 0}MB) | CPU {node.get('cpu_cores')} | RAM {node.get('ram_gb')}GB"
        )
    runs = store.list_runs()
    counts: dict[str, int] = {}
    for r in runs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    console.print(
        "Runs by status: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none")
    )
    for r in runs[-10:]:
        extra = f" progress={r.get('progress')}" if r.get("progress") is not None else ""
        reason = f" [dim]({r.get('wait_reason')})[/dim]" if r.get("wait_reason") else ""
        console.print(f"  {r['run_id']} {r['project']}/{r['version']} {_pretty_status(r['status'])}{extra}{reason}")
    store.close()


@node_app.command("info")
def node_info():
    """Show local node hardware."""
    paths = _paths()
    _require_initialized(paths)
    cfg = load_platform_config(paths)
    det = node_local.detect_local_node(cfg.platform_version)
    table = Table(title="Local node")
    table.add_column("Property")
    table.add_column("Value")
    for k, v in det.items():
        table.add_row(k, str(v))
    console.print(table)


@env_app.command("add")
def node_env_add(
    name: str,
    conda_env: Optional[str] = typer.Option(None, "--conda-env", help="conda env name"),
    python: Optional[str] = typer.Option(None, "--python", help="explicit python executable"),
    description: Optional[str] = typer.Option(None, "--description"),
):
    """Register an experiment environment on this node."""
    if not conda_env and not python:
        console.print("[red]Provide --conda-env or --python.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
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


@env_app.command("list")
def node_env_list():
    """List registered environments; probe them live when the cache is missing/stale."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    node_cfg = load_nodes_config(paths)
    for name in node_cfg.environments:
        probe_env_cache(store, node_cfg, name)
    table = Table(title="Node environments")
    for col in ("Name", "Conda env", "Python", "Torch", "CUDA", "Description"):
        table.add_column(col, overflow="fold" if col == "Python" else "ellipsis")
    for name, env in node_cfg.environments.items():
        cache = store.get_env_cache(name) or {}
        table.add_row(
            name,
            env.conda_env or "",
            cache.get("python") or env.python or "",
            str(cache.get("torch") or "?"),
            str(cache.get("cuda") or "?"),
            env.description or "",
        )
    console.print(table)
    store.close()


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
    console.print("[green]Dependencies installed. Start the platform (`lab start`) to refresh environment detection.[/green]")


@node_app.command("schedule-set")
def node_schedule_set(
    node_id: Optional[str] = typer.Option(None, "--node-id"),
    enabled: Optional[bool] = typer.Option(None, "--enabled/--disabled"),
    latest_run_time: Optional[str] = typer.Option(None, "--latest-run-time", help='HH:MM, e.g. "23:00"'),
    timezone: Optional[str] = typer.Option(None, "--timezone"),
    pause_before_minutes: Optional[int] = typer.Option(None, "--pause-before-minutes"),
):
    """Configure the node schedule window (e.g. dorm 23:00 shutdown)."""
    paths = _paths()
    _require_initialized(paths)
    node_cfg = load_nodes_config(paths)
    if node_id:
        node_cfg.node_id = node_id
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
    save_nodes_config(paths, node_cfg)
    s = node_cfg.schedule
    console.print(
        f"Schedule: enabled={s.enabled} latest_run_time={s.latest_run_time} tz={s.timezone} "
        f"pause_before={s.pause_before_minutes}min"
    )


@app.command("project-create")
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
    tpl_dir = _repo_dir() / "rexp" / "cli" / "templates" / template
    if not tpl_dir.exists():
        available = [p.name for p in (_repo_dir() / "rexp" / "cli" / "templates").iterdir() if p.is_dir()]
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

def _show_assets(items: list[dict]) -> None:
    if not items:
        console.print("(empty)")
        return
    table = Table("Name", "Source", "Repo id", "Size", "Description")
    for it in items:
        size = f"{it.get('size_bytes', 0) / 1e6:.1f} MB" if it.get("size_bytes") else "-"
        table.add_row(
            it.get("name", "?"),
            it.get("source", "?"),
            it.get("repo_id") or "-",
            size,
            it.get("description") or "",
        )
    console.print(table)


def _asset_show_one(info: dict) -> None:
    console.print(json.dumps(info, ensure_ascii=False, indent=2))


@app.command("model-list")
@model_app.command("list")
def model_list():
    """List models in models_store."""
    paths = _paths()
    _require_initialized(paths)
    _show_assets(asset_registry.list_models(paths))


@app.command("model-show")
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


@app.command("model-add")
@model_app.command("add")
def model_add(
    name: str,
    source: str = typer.Option("local", "--source", help="local | modelscope | huggingface"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="repo id to download"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory to copy in"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
):
    """Add a model: copy a local dir or download a repo into models_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_model(paths, name, source=source, repo_id=repo_id, path=path, description=description)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Model added: {info['path']}[/green]")


@app.command("model-update")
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


@app.command("model-remove")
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


@app.command("dataset-list")
@dataset_app.command("list")
def dataset_list():
    """List datasets in datasets_store."""
    paths = _paths()
    _require_initialized(paths)
    _show_assets(asset_registry.list_datasets(paths))


@app.command("dataset-show")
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


@app.command("dataset-add")
@dataset_app.command("add")
def dataset_add(
    name: str,
    source: str = typer.Option("local", "--source", help="local | modelscope | huggingface"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", help="repo id to download"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory to copy in"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
):
    """Add a dataset: copy a local dir or download a repo into datasets_store/<name>."""
    paths = _paths()
    _require_initialized(paths)
    try:
        info = asset_registry.add_dataset(paths, name, source=source, repo_id=repo_id, path=path, description=description)
    except Exception as exc:
        console.print(f"[red]{type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Dataset added: {info['path']}[/green]")


@app.command("dataset-update")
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


@app.command("dataset-remove")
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
    store.close()


@app.command()
def runs(
    project: Optional[str] = typer.Option(None, "--project"),
    status_filter: Optional[str] = typer.Option(None, "--status"),
):
    """List runs."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    rows = store.list_runs(project=project, status=status_filter)
    table = Table(title="Runs")
    for col in ("run_id", "project/version", "experiment", "status", "progress", "env", "submitted"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["run_id"],
            f"{r['project']}/{r['version']}",
            r["experiment_name"] or "",
            _pretty_status(r["status"]),
            str(r.get("progress") or ""),
            r.get("environment") or "default",
            (r.get("submitted_at") or "")[:19],
        )
    console.print(table)
    store.close()


@app.command("run-show")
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
    for k in (
        "run_id", "project", "version", "experiment_name", "status", "target_node",
        "environment", "seed", "progress", "pid", "python_executable", "submitted_at",
        "started_at", "finished_at", "error_message", "wait_reason", "git_commit", "prev_run_id",
    ):
        if r.get(k) is not None:
            console.print(f"{k}: {r[k]}")
    store.close()


@app.command()
@run_app.command("resume")
def resume(run_id: str):
    """Resume a PAUSED/RECOVERABLE run from its latest checkpoint."""
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    r = store.get_run(run_id)
    if not r:
        console.print(f"[red]Run {run_id} not found.[/red]")
        raise typer.Exit(1)
    if r["status"] not in (ExperimentStatus.PAUSED.value, ExperimentStatus.RECOVERABLE.value):
        console.print(
            f"[red]Only PAUSED/RECOVERABLE runs can be resumed (current: {r['status']}).[/red]"
        )
        raise typer.Exit(1)
    store.update_run(run_id, status=ExperimentStatus.PENDING.value, wait_reason=None, resume_requested=1)
    console.print(f"[green]{run_id} queued for resume.[/green]")
    store.close()


@app.command()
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


@app.command()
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
            snapshot = ExperimentConfig.from_yaml_text(p.read_text(encoding="utf-8")).to_yaml_text()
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
        "resume_requested": 0,
        "config_snapshot": snapshot,
        "experiment_name": new_cfg.name,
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


@app.command()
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
        console.print(f"[red]Evaluation failed: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    store.update_run(run_id, evaluation_results=json.dumps(results, ensure_ascii=False))
    console.print(
        f"[green]Evaluation written: {paths.run_dir(r['project'], r['version'], run_id) / 'evaluation' / 'metrics.json'}[/green]"
    )
    console.print(json.dumps(results, ensure_ascii=False, indent=2))
    store.close()


@app.command()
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
        console.print("[yellow]No analysis scripts configured; pass --script <name>.[/yellow]")
        raise typer.Exit(1)
    try:
        summary = run_analysis(paths, r, names)
    except Exception as exc:
        console.print(f"[red]Analysis failed: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)
    console.print(
        f"[green]Analysis written: {paths.run_dir(r['project'], r['version'], run_id) / 'analysis'}[/green]"
    )
    console.print(json.dumps(summary, ensure_ascii=False, indent=2))
    store.close()


def _machine_server(paths) -> dict:
    from rexp.core.machine import load_machine_config

    return load_machine_config().get("server") or {}


def _effective_server(paths) -> tuple[str, int]:
    platform_cfg = load_platform_config(paths)
    machine_server = _machine_server(paths)
    host = machine_server.get("host") or platform_cfg.server.host
    port = machine_server.get("port") or platform_cfg.server.port
    return host, port


def _save_machine_server(paths, **fields) -> dict:
    from rexp.core.machine import load_machine_config, save_machine_config

    machine_cfg = load_machine_config()
    server = dict(machine_cfg.get("server") or {})
    server.update({k: v for k, v in fields.items() if v is not None})
    machine_cfg["server"] = server
    save_machine_config(machine_cfg)
    return server


def _server_run(host: str, port: int) -> None:
    paths = _paths()
    _require_initialized(paths)
    store = _store(paths)
    from rexp.server.api import PlatformApiServer
    from rexp.server.plugins import discover_plugins
    from rexp.server.scheduler import Scheduler

    sched = Scheduler(paths, store, plugins=discover_plugins(paths))
    api = PlatformApiServer(paths, store, sched)
    api.start(host=host, port=port)
    console.print(
        f"[green]Server running: http://{host}:{port} (scheduler active). Ctrl+C to stop.[/green]"
    )
    console.print(
        "API: /api/v1/platform/info  /api/v1/runs  /api/v1/runs/<id>  "
        "POST /api/v1/runs  POST /api/v1/control/stop"
    )
    console.print(
        "对外访问：HTTP 基于 TCP，UU/路由器映射端口后，客户端使用映射出的地址:端口即可"
    )
    try:
        while True:
            # Exit when `lab stop` (or an external stop request) turned the
            # scheduler OFF; otherwise we would keep holding the port.
            state = store.get_platform_status() or {}
            if state.get("status") == "OFF":
                break
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        api.stop()
        store.close()
    console.print("Server stopped.")


@server_app.callback(invoke_without_command=True)
def server_callback(
    ctx: typer.Context,
    host: Optional[str] = typer.Option(None, "--host"),
    port: Optional[int] = typer.Option(None, "--port"),
):
    """Run the experiment server with the configured host/port (or overrides)."""
    if ctx.invoked_subcommand is not None:
        return
    paths = _paths()
    _require_initialized(paths)
    default_host, default_port = _effective_server(paths)
    _server_run(host or default_host, port or default_port)


@server_app.command("run")
def server_run(
    host: Optional[str] = typer.Option(None, "--host"),
    port: Optional[int] = typer.Option(None, "--port"),
):
    """Run the experiment server (scheduler + HTTP API)."""
    paths = _paths()
    _require_initialized(paths)
    default_host, default_port = _effective_server(paths)
    _server_run(host or default_host, port or default_port)


@server_app.command("set-port")
def server_set_port(port: int = typer.Argument(..., help="new server port (1-65535)")):
    """Change the server port in the platform config."""
    if not (1 <= port <= 65535):
        console.print("[red]Port must be between 1 and 65535.[/red]")
        raise typer.Exit(1)
    paths = _paths()
    _require_initialized(paths)
    _save_machine_server(paths, port=port)
    from rexp.core.machine import MACHINE_CONFIG

    console.print(
        f"Server port set to {port} ({MACHINE_CONFIG}). Restart `lab server` to apply."
    )


@server_app.command("set-host")
def server_set_host(host: str = typer.Argument(..., help="bind host, e.g. 0.0.0.0 or 127.0.0.1")):
    """Change the server bind host in the platform config."""
    paths = _paths()
    _require_initialized(paths)
    _save_machine_server(paths, host=host)
    from rexp.core.machine import MACHINE_CONFIG

    console.print(
        f"Server host set to {host} ({MACHINE_CONFIG}). Restart `lab server` to apply."
    )


@server_app.command("config")
def server_config():
    """Show the configured server host/port."""
    paths = _paths()
    _require_initialized(paths)
    host, port = _effective_server(paths)
    from rexp.core.machine import MACHINE_CONFIG

    console.print(f"Server: http://{host}:{port}  (machine config: {MACHINE_CONFIG})")


@repo_app.command("show")
def repo_show():
    """Show the configured platform code repo directory."""
    paths = _paths()
    _require_initialized(paths)
    cfg = load_platform_config(paths)
    console.print(cfg.platform_repo or "(empty; skills fall back to bundled package)")


@repo_app.command("set")
def repo_set(repo: str = typer.Argument(..., help="platform code repo directory")):
    """Set the platform code repo directory (source of skills/templates)."""
    paths = _paths()
    _require_initialized(paths)
    resolved = Path(repo).expanduser().resolve()
    cfg = load_platform_config(paths)
    cfg.platform_repo = str(resolved)
    save_platform_config(paths, cfg)
    if not (resolved / "skills").is_dir():
        console.print(f"[yellow]Warning: {resolved} has no skills/ directory; skills will fall back to bundled package.[/yellow]")
    console.print(f"Platform repo set to {resolved}. Restart `lab server` to apply.")


@client_cfg_app.command("show")
def client_config_show():
    """Show the client server URL."""
    from rexp.client.config import server_url

    console.print(f"Server URL: {server_url()}")


@client_cfg_app.command("set")
def client_config_set(
    url: Optional[str] = typer.Option(None, "--url", help="full server URL, e.g. http://host:port"),
    host: Optional[str] = typer.Option(None, "--host", help="server host"),
    port: Optional[int] = typer.Option(None, "--port", help="server port (1-65535)"),
):
    """Set the server the client connects to."""
    from rexp.client.config import set_server_host, set_server_port, set_server_url

    try:
        if url:
            new_url = set_server_url(url)
        elif host:
            new_url = set_server_host(host)
        elif port is not None:
            new_url = set_server_port(port)
        else:
            console.print("[red]Provide --url, --host or --port.[/red]")
            raise typer.Exit(1)
        console.print(f"Server URL set to {new_url}")
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)


@client_app.command("ping")
def client_ping(url: Optional[str] = typer.Option(None, "--url", help="temporarily test this URL")):
    """Check connectivity to the configured server."""
    from rexp.client.api import PlatformClient
    from rexp.client.config import server_url

    target = url or server_url()
    try:
        info = PlatformClient(target).health()
        console.print(f"[green]OK[/green] {target} status={info.get('status')}")
    except Exception as exc:
        name = type(exc).__name__
        msg = str(exc)
        hint = ""
        if name == "RemoteDisconnected":
            hint = " (地址可能不是 REXP 服务端，或 UU 映射未生效)"
        elif "Connection refused" in msg:
            hint = " (服务端未启动或端口不对)"
        elif "timed out" in msg:
            hint = " (地址不可达，检查网络/防火墙/UU 映射)"
        console.print(f"[red]Cannot reach {target}: {name}: {exc}{hint}[/red]")
        raise typer.Exit(1)


@client_app.command("info")
def client_info():
    """Fetch platform facts from the configured server."""
    import json as _json

    from rexp.client.api import PlatformClient
    from rexp.client.config import server_url

    url = server_url()
    try:
        facts = PlatformClient(url).platform_info()
        console.print(_json.dumps(facts, ensure_ascii=False, indent=2))
    except Exception as exc:
        console.print(f"[red]Cannot reach {url}: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


def _remote_client():
    from rexp.client.api import PlatformClient
    from rexp.client.config import server_url

    return PlatformClient(server_url())


def _print_result(data) -> None:
    console.print(json.dumps(data, ensure_ascii=False, indent=2))


@client_app.command("mcp")
def client_mcp():
    """Run the client as an MCP server (stdio) for agents."""
    from rexp.client.mcp import _run

    # MCP stdio requires stdout to carry only JSON-RPC; any banner must go to stderr.
    sys.stderr.write("Starting REXP client MCP server (stdio)...\n")
    _run()


@client_app.command("submit")
def client_submit(project: str, version: str, config: str = typer.Option(..., "--config", "-c")):
    """Submit an experiment to the remote server (config path is server-side)."""
    _print_result(_remote_client().submit(project, version, config))


@client_app.command("queue")
def client_queue():
    """List queued runs on the remote server."""
    _print_result(_remote_client().queue())


@client_app.command("runs")
def client_runs(project: Optional[str] = typer.Option(None, "--project"), status: Optional[str] = typer.Option(None, "--status")):
    """List runs on the remote server."""
    _print_result(_remote_client().list_runs(project=project, status=status))


@client_app.command("run")
def client_run(run_id: str):
    """Show one run from the remote server."""
    _print_result(_remote_client().get_run(run_id))


@client_app.command("resume")
def client_resume(run_id: str):
    _print_result(_remote_client().resume(run_id))


@client_app.command("cancel")
def client_cancel(run_id: str):
    _print_result(_remote_client().cancel(run_id))


@client_app.command("retry")
def client_retry(run_id: str, config: Optional[str] = typer.Option(None, "--config", "-c")):
    _print_result(_remote_client().retry(run_id, config))


@client_app.command("eval")
def client_eval(run_id: str, evaluator: Optional[str] = typer.Option(None, "--evaluator")):
    _print_result(_remote_client().eval(run_id, evaluator))


@client_app.command("analyze")
def client_analyze(run_id: str, script: Optional[str] = typer.Option(None, "--script")):
    _print_result(_remote_client().analyze(run_id, script))


@client_app.command("metrics")
def client_metrics(run_id: str):
    _print_result(_remote_client().run_metrics(run_id))


@client_app.command("analysis")
def client_analysis(run_id: str):
    _print_result(_remote_client().run_analysis(run_id))


@client_app.command("projects")
def client_projects():
    _print_result(_remote_client().projects())


@client_app.command("project-create")
def client_project_create(project: str, version: str = typer.Option("v1", "--version"), template: str = typer.Option("default", "--template")):
    _print_result(_remote_client().create_project(project, version, template))


@client_app.command("upload")
def client_upload(project: str, version: str, directory: str):
    """Upload a local project directory to the remote server."""
    import base64

    from rexp.client.api import PlatformClient

    root = Path(directory).resolve()
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root)).replace("\\", "/")
            files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
    _print_result(_remote_client().upload(project, version, files))


@client_app.command("skills")
def client_skills():
    _print_result(_remote_client().skills())

client_model_app = typer.Typer(help="Remote model assets.", no_args_is_help=True)
client_app.add_typer(client_model_app, name="model")

client_dataset_app = typer.Typer(help="Remote dataset assets.", no_args_is_help=True)
client_app.add_typer(client_dataset_app, name="dataset")


@client_model_app.command("list")
def client_model_list():
    _print_result(_remote_client().models())


@client_model_app.command("show")
def client_model_show(name: str):
    _print_result(_remote_client().model(name))


@client_model_app.command("add")
def client_model_add(
    name: str,
    source: str = typer.Option("local", "--source", help="local | modelscope | huggingface"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
):
    _print_result(_remote_client().add_model(name, source=source, repo_id=repo_id, path=path, description=description))


@client_model_app.command("update")
def client_model_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
):
    _print_result(_remote_client().update_model(name, description=description, source=source, repo_id=repo_id))


@client_model_app.command("remove")
def client_model_remove(name: str, yes: bool = typer.Option(False, "--yes", "-y", help="skip confirmation")):
    if not yes and not typer.confirm(f"Remove remote model '{name}'?"):
        raise typer.Exit(0)
    _print_result(_remote_client().remove_model(name))


@client_dataset_app.command("list")
def client_dataset_list():
    _print_result(_remote_client().datasets())


@client_dataset_app.command("show")
def client_dataset_show(name: str):
    _print_result(_remote_client().dataset(name))


@client_dataset_app.command("add")
def client_dataset_add(
    name: str,
    source: str = typer.Option("local", "--source", help="local | modelscope | huggingface"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    path: Optional[str] = typer.Option(None, "--path", help="server-local directory"),
    description: Optional[str] = typer.Option(None, "--description", "-d"),
):
    _print_result(_remote_client().add_dataset(name, source=source, repo_id=repo_id, path=path, description=description))


@client_dataset_app.command("update")
def client_dataset_update(
    name: str,
    description: Optional[str] = typer.Option(None, "--description", "-d"),
    source: Optional[str] = typer.Option(None, "--source"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
):
    _print_result(_remote_client().update_dataset(name, description=description, source=source, repo_id=repo_id))


@client_dataset_app.command("remove")
def client_dataset_remove(name: str, yes: bool = typer.Option(False, "--yes", "-y", help="skip confirmation")):
    if not yes and not typer.confirm(f"Remove remote dataset '{name}'?"):
        raise typer.Exit(0)
    _print_result(_remote_client().remove_dataset(name))


@client_app.command("node")
def client_node():
    _print_result(_remote_client().node_info())


@client_app.command("envs")
def client_envs():
    _print_result(_remote_client().envs())


@client_app.command("doctor")
def client_doctor():
    _print_result(_remote_client().doctor())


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

