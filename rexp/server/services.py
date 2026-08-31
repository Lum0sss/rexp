"""Application service layer: server-side operations shared by CLI and HTTP API.

CLI and the future HTTP API both call these functions, so the client-facing
surface stays consistent regardless of transport.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.paths import Paths
from rexp.core.provenance import (
    environment_snapshot,
    get_git_commit,
    write_run_provenance,
)
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import ExperimentStatus
from rexp.core.storage import create_run_dirs
from rexp.server import node as node_local
from rexp.server import assets
from rexp.server.assets import (
    add_dataset,
    add_model,
    get_dataset,
    get_model,
    list_datasets,
    list_models,
    remove_dataset,
    remove_model,
    update_dataset,
    update_model,
)
from rexp.server.scheduler import resolve_env_python
from rexp.version import __version__


def probe_env_cache(store: StateStore, node_cfg, name: str) -> None:
    """Refresh env detection when the cache is missing or stale (>5 min)."""
    from datetime import datetime, timezone as dt_timezone

    cache = store.get_env_cache(name)
    stale = True
    if cache and cache.get("detected_at"):
        try:
            age = (
                datetime.now(dt_timezone.utc)
                - datetime.fromisoformat(cache["detected_at"])
            ).total_seconds()
            stale = age >= 300
        except (ValueError, TypeError):
            stale = True
    if not stale:
        return
    py = resolve_env_python(node_cfg, name)
    if not py:
        return
    try:
        info = environment_snapshot(py)
        store.set_env_cache(
            name,
            python=py,
            python_version=info.get("python"),
            torch=info.get("torch"),
            cuda=info.get("cuda"),
            cuda_available=int(bool(info.get("cuda_available"))),
        )
    except Exception:
        pass


def platform_facts(paths: Paths) -> dict:
    """Return the stable platform-facts dict (hardware + environments + schedule)."""
    cfg = load_platform_config(paths)
    node_cfg = load_nodes_config(paths)
    store = StateStore(paths)
    try:
        for name in node_cfg.environments:
            probe_env_cache(store, node_cfg, name)
        det = node_local.detect_local_node(cfg.platform_version)
        envs = []
        for name, env in node_cfg.environments.items():
            cache = store.get_env_cache(name) or {}
            envs.append(
                {
                    "name": name,
                    "conda_env": env.conda_env,
                    "python": cache.get("python") or env.python,
                    "torch": cache.get("torch"),
                    "cuda": cache.get("cuda"),
                    "cuda_available": bool(cache.get("cuda_available")),
                    "description": env.description,
                }
            )
        return {
            "schema_version": "0.1",
            "platform_version": __version__,
            "platform_root": str(paths.root),
            "node_id": cfg.node_id,
            "timezone": cfg.timezone,
            "node": {
                "hostname": det.get("hostname"),
                "os": det.get("os"),
                "cpu_cores": det.get("cpu_cores"),
                "ram_gb": det.get("ram_gb"),
                "gpu_name": det.get("gpu_name"),
                "gpu_count": det.get("gpu_count"),
                "gpu_vram_mb": det.get("gpu_vram_mb"),
                "gpu_driver": det.get("gpu_driver"),
                "cuda": det.get("cuda"),
                "torch": det.get("torch"),
                "python": det.get("python"),
            },
            "schedule": {
                "enabled": node_cfg.schedule.enabled,
                "timezone": node_cfg.schedule.timezone,
                "latest_run_time": node_cfg.schedule.latest_run_time,
                "pause_before_minutes": node_cfg.schedule.pause_before_minutes,
            },
            "environments": envs,
            "models": assets.list_models(paths),
            "datasets": assets.list_datasets(paths),
        }
    finally:
        store.close()


def submit_run(paths: Paths, project: str, version: str, config_path: str) -> dict:
    """Validate and submit an experiment; returns the new run record."""
    project_dir = paths.project_dir(project, version)
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")
    config_file = Path(config_path).expanduser().resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"Config not found: {config_file}")
    cfg = ExperimentConfig.from_yaml_text(config_file.read_text(encoding="utf-8"))
    store = StateStore(paths)
    try:
        run_id = store.next_run_id(project, version)
        platform_cfg = load_platform_config(paths)
        repo = platform_cfg.platform_repo or str(Path(__file__).resolve().parents[2])
        commit = get_git_commit(repo)
        rec = {
            "run_id": run_id,
            "project": project,
            "version": version,
            "experiment_name": cfg.name,
            "status": ExperimentStatus.PENDING.value,
            "target_node": cfg.target.node,
            "environment": cfg.environment,
            "seed": cfg.seed,
            "config_snapshot": cfg.to_yaml_text(),
            "resources": json.dumps(cfg.resources.model_dump(mode="json")),
            "submitted_at": now_iso(),
            "git_commit": commit,
        }
        store.add_run(rec)
        create_run_dirs(paths, project, version, run_id)
        write_run_provenance(paths, rec, None, environment_snapshot())
        return rec
    finally:
        store.close()


def list_runs(
    paths: Paths,
    project: Optional[str] = None,
    status: Optional[str] = None,
) -> list[dict]:
    store = StateStore(paths)
    try:
        return store.list_runs(project=project, status=status)
    finally:
        store.close()


def get_run(paths: Paths, run_id: str) -> Optional[dict]:
    store = StateStore(paths)
    try:
        return store.get_run(run_id)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Remote/agent-facing operations (full CLI surface over the API)
# ---------------------------------------------------------------------------

def queue_runs(paths: Paths) -> list[dict]:
    from rexp.core.states import QUEUED_STATUSES

    return list_runs(paths, status=[s.value for s in QUEUED_STATUSES])


def resume_run(paths: Paths, run_id: str) -> dict:
    from rexp.core.states import ExperimentStatus

    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
        if run is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        if run["status"] not in (
            ExperimentStatus.PAUSED.value,
            ExperimentStatus.RECOVERABLE.value,
        ):
            raise ValueError(f"Only PAUSED/RECOVERABLE runs can be resumed (current: {run['status']})")
        store.update_run(run_id, status=ExperimentStatus.PENDING.value, wait_reason=None, resume_requested=1)
        return store.get_run(run_id)
    finally:
        store.close()


def cancel_run(paths: Paths, run_id: str) -> dict:
    from rexp.core.states import ExperimentStatus

    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
        if run is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        if run["status"] in (
            ExperimentStatus.COMPLETED.value,
            ExperimentStatus.FAILED.value,
            ExperimentStatus.CANCELLED.value,
        ):
            raise ValueError(f"Run {run_id} is already {run['status']}; nothing to cancel")
        store.update_run(run_id, status=ExperimentStatus.CANCELLED.value, wait_reason="cancelled by user")
        pause_file = paths.run_dir(run["project"], run["version"], run_id) / "logs" / "pause.request"
        pause_file.write_text(now_iso(), encoding="utf-8")
        return store.get_run(run_id)
    finally:
        store.close()


def retry_run(paths: Paths, run_id: str, config_path: Optional[str] = None) -> dict:
    from rexp.core.states import ExperimentStatus

    store = StateStore(paths)
    try:
        old = store.get_run(run_id)
        if old is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        snapshot = old["config_snapshot"]
        if config_path:
            config_file = Path(config_path).expanduser().resolve()
            if not config_file.exists():
                raise FileNotFoundError(f"Config not found: {config_file}")
            snapshot = ExperimentConfig.from_yaml_text(config_file.read_text(encoding="utf-8")).to_yaml_text()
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
        write_run_provenance(paths, rec, None, environment_snapshot())
        return store.get_run(new_id)
    finally:
        store.close()


def eval_run(paths: Paths, run_id: str, evaluator: Optional[str] = None) -> dict:
    from rexp.server.evaluation import run_evaluations

    run = get_run(paths, run_id)
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    cfg = ExperimentConfig.from_yaml_text(run["config_snapshot"])
    names = [evaluator] if evaluator else (cfg.evaluation or [])
    if not names:
        raise ValueError("No evaluators configured; pass an evaluator name")
    results = run_evaluations(paths, run, names)
    store = StateStore(paths)
    try:
        store.update_run(run_id, evaluation_results=json.dumps(results, ensure_ascii=False))
    finally:
        store.close()
    return results


def analyze_run(paths: Paths, run_id: str, script: Optional[str] = None) -> dict:
    from rexp.server.analysis import run_analysis

    run = get_run(paths, run_id)
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    cfg = ExperimentConfig.from_yaml_text(run["config_snapshot"])
    names = [script] if script else (cfg.analysis or [])
    if not names:
        raise ValueError("No analysis scripts configured; pass a script name")
    return run_analysis(paths, run, names)


def list_projects(paths: Paths) -> list[dict]:
    research = paths.research_dir()
    projects = []
    if research.exists():
        for pdir in sorted(d for d in research.iterdir() if d.is_dir()):
            versions = sorted(v.name for v in pdir.iterdir() if v.is_dir())
            projects.append({"project": pdir.name, "versions": versions})
    return projects


def create_project(paths: Paths, project: str, version: str, template: str = "default") -> dict:
    import shutil

    dest = paths.project_dir(project, version)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Project dir already exists and is not empty: {dest}")
    repo = _repo_dir(paths)
    tpl_dir = repo / "rexp" / "cli" / "templates" / template
    if not tpl_dir.exists():
        raise FileNotFoundError(f"Template '{template}' not found")
    dest.mkdir(parents=True, exist_ok=True)
    for src in tpl_dir.rglob("*"):
        if src.is_dir():
            continue
        target = dest / src.relative_to(tpl_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            src.read_text(encoding="utf-8").replace("{{project}}", project).replace("{{version}}", version),
            encoding="utf-8",
        )
    return {"project": project, "version": version, "path": str(dest)}


def upload_project_files(paths: Paths, project: str, version: str, files: dict[str, str]) -> dict:
    """files: {relative_path: base64-encoded content}."""
    import base64

    project_dir = paths.project_dir(project, version)
    project_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rel, b64 in files.items():
        target = (project_dir / rel).resolve()
        if not str(target).startswith(str(project_dir.resolve())):
            raise ValueError(f"refusing path outside project: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(b64))
        written.append(rel)
    return {"written": written, "count": len(written)}


def node_info(paths: Paths) -> dict:
    cfg = load_platform_config(paths)
    return node_local.detect_local_node(cfg.platform_version)


def env_list(paths: Paths) -> list[dict]:
    node_cfg = load_nodes_config(paths)
    store = StateStore(paths)
    try:
        envs = []
        for name, env in node_cfg.environments.items():
            probe_env_cache(store, node_cfg, name)
            cache = store.get_env_cache(name) or {}
            envs.append({
                "name": name,
                "conda_env": env.conda_env,
                "python": cache.get("python") or env.python,
                "torch": cache.get("torch"),
                "cuda": cache.get("cuda"),
                "cuda_available": bool(cache.get("cuda_available")),
                "description": env.description,
            })
        return envs
    finally:
        store.close()


def platform_config(paths: Paths) -> dict:
    facts = platform_facts(paths)
    cfg = load_platform_config(paths)
    node_cfg = load_nodes_config(paths)
    facts["server"] = {"host": cfg.server.host, "port": cfg.server.port}
    facts["schedule"] = {
        "enabled": node_cfg.schedule.enabled,
        "timezone": node_cfg.schedule.timezone,
        "latest_run_time": node_cfg.schedule.latest_run_time,
        "pause_before_minutes": node_cfg.schedule.pause_before_minutes,
    }
    facts["platform_repo"] = cfg.platform_repo
    return facts


def list_skills(paths: Paths) -> dict[str, str]:
    """Return SKILL.md contents: platform_repo/skills, then source checkout
    skills, then skills bundled with the installed package (first wins)."""
    out: dict[str, str] = {}
    here = Path(__file__).resolve()
    candidates = []
    cfg = load_platform_config(paths)
    if cfg.platform_repo:
        candidates.append(Path(cfg.platform_repo) / "skills")
    source_skills = here.parents[2] / "skills"
    if source_skills.is_dir() and source_skills not in candidates:
        candidates.append(source_skills)
    bundled = here.parent / "skills"
    if bundled.is_dir() and bundled not in candidates:
        candidates.append(bundled)
    for skills_root in candidates:
        if not skills_root.is_dir():
            continue
        for skill_dir in sorted(d for d in skills_root.iterdir() if d.is_dir()):
            md = skill_dir / "SKILL.md"
            if md.exists() and skill_dir.name not in out:
                out[skill_dir.name] = md.read_text(encoding="utf-8")
    return out


def doctor_info() -> dict:
    import shutil as _shutil

    info = {"python": sys.version.split()[0], "python_path": sys.executable}
    info["git"] = "available" if _shutil.which("git") else "missing"
    info["conda"] = "available" if (os.environ.get("CONDA_EXE") or _shutil.which("conda")) else "missing"
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch"] = None
        info["torch_error"] = str(exc)
    info["node"] = node_local.detect_local_node("")
    return info


def run_metrics(paths: Paths, run_id: str) -> dict:
    run = get_run(paths, run_id)
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    metrics_file = paths.run_dir(run["project"], run["version"], run_id) / "evaluation" / "metrics.json"
    if not metrics_file.exists():
        raise FileNotFoundError(f"metrics.json not found for {run_id}; run evaluation first")
    import json as _json
    return _json.loads(metrics_file.read_text(encoding="utf-8"))


def run_analysis_result(paths: Paths, run_id: str) -> dict:
    run = get_run(paths, run_id)
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    summary_file = paths.run_dir(run["project"], run["version"], run_id) / "analysis" / "summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"summary.json not found for {run_id}; run analysis first")
    import json as _json
    return _json.loads(summary_file.read_text(encoding="utf-8"))


def _repo_dir(paths: Paths) -> Path:
    cfg = load_platform_config(paths)
    return Path(cfg.platform_repo) if cfg.platform_repo else Path(__file__).resolve().parents[2]
