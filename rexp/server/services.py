"""Application service layer: server-side operations shared by CLI and HTTP API.

CLI and the future HTTP API both call these functions, so the client-facing
surface stays consistent regardless of transport.
"""

from __future__ import annotations

import json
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

