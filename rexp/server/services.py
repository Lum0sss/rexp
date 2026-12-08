"""Application service layer: server-side operations shared by CLI and native MCP.

CLI and native MCP call these functions.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

from packaging.utils import canonicalize_name

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.paths import Paths
from rexp.core.resources import template_root
from rexp.core.provenance import (
    environment_snapshot,
    get_git_commit,
    write_run_provenance,
)
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import ExperimentStatus
from rexp.core.storage import create_run_dirs, latest_checkpoint
from rexp.server import node as node_local
from rexp.server import assets
from rexp.server import envprobe
from rexp.server.assets import (
    add_dataset,
    add_model,
    get_dataset,
    get_model,
    list_datasets,
    list_models,
    remove_dataset,
    remove_model,
    retry_model,
    retry_dataset,
    update_dataset,
    update_model,
)
from rexp.version import __version__
from rexp.server.run_cleanup import clean_run, cleanup_history


def platform_facts(paths: Paths) -> dict:
    """Return separate platform-runtime, host-hardware and experiment-env facts."""
    cfg = load_platform_config(paths)
    node_cfg = load_nodes_config(paths)
    store = StateStore(paths)
    try:
        for name in node_cfg.environments:
            envprobe.probe_env(store, node_cfg, name, paths)
        det = node_local.detect_local_node(cfg.platform_version)
        envs = [_environment_info(name, env, store.get_env_cache(name))
                for name, env in node_cfg.environments.items()]
        return {
            "schema_version": "0.2",
            "platform_version": __version__,
            "platform_root": str(paths.root),
            "node_id": cfg.node_id,
            "timezone": cfg.timezone,
            "auto_evaluate": cfg.auto_evaluate,
            "node_policy": {"max_gpus_per_run": node_cfg.max_gpus_per_run},
            "environment_manager": node_cfg.environment_manager.model_dump(mode="json") if node_cfg.environment_manager else None,
            "managed_env_directory": str(paths.root / "env"),
            "platform_runtime": platform_runtime(),
            "node": node_local.public_hardware(det),
            "default_experiment_environment": {
                "name": "default",
                "registered": "default" in node_cfg.environments,
                "uses_platform_runtime": "default" not in node_cfg.environments,
            },
            "schedule": {
                "enabled": node_cfg.schedule.enabled,
                "timezone": node_cfg.schedule.timezone,
                "latest_run_time": node_cfg.schedule.latest_run_time,
                "pause_before_minutes": node_cfg.schedule.pause_before_minutes,
            },
            "environments": envs,
            "experiment_setup": experiment_setup(envs),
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
    cfg.require_submission_metadata()
    if cfg.tune and not (paths.experiment_dir(project, version) / "trainable.py").is_file():
        raise FileNotFoundError("Ray Tune searches require experiment/trainable.py with trainable(config)")
    store = StateStore(paths)
    try:
        run_id = store.next_run_id(project, version)
        commit = get_git_commit(Path(__file__).resolve().parents[2])
        rec = {
            "run_id": run_id,
            "project": project,
            "version": version,
            "experiment_name": cfg.name,
            "description": cfg.description,
            "research_topic": cfg.research_topic, "study": cfg.study, "stage": cfg.stage,
            "total_samples": cfg.tune.trial_count if cfg.tune else cfg.total_samples,
            "run_kind": "tune" if cfg.tune else "experiment",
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
        if cfg.tune:
            from rexp.server.tuning import initialize_search
            initialize_search(paths, rec, cfg)
        write_run_provenance(paths, rec, None, environment_snapshot())
        return {**rec, "scheduler": scheduler_info(paths)}
    finally:
        store.close()


def list_runs(
    paths: Paths,
    project: Optional[str] = None,
    status: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    store = StateStore(paths)
    try:
        return store.list_runs(project=project, status=status, limit=limit)
    finally:
        store.close()


def get_run(paths: Paths, run_id: str) -> Optional[dict]:
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
        if not run:
            return None
        from rexp.server import lab_files
        directory = paths.run_dir(run["project"], run["version"], run_id)
        from rexp.core.states import QUEUED_VALUES
        plan, _ = store.lab_dispatch_state() if run.get("yield_resume") or run["status"] in QUEUED_VALUES else (None, None)
        awaiting_priority = bool(plan and run.get("yield_target") == plan["target"])
        checkpoint = checkpoint_info(paths, run)
        if awaiting_priority and checkpoint["can_resume"]:
            checkpoint.update(can_resume=False, resume_blocked_reason="Waiting for the priority experiment to finish")
        return {"schema_version": 1, **run, "checkpoint": checkpoint,
                "priority_run": bool(plan and plan["target"] == run_id),
                "management": run_management(run, checkpoint), "scheduler": scheduler_info(paths),
                "progress_unit": "trials" if run.get("run_kind") == "tune" else "samples",
                "storage_cleanup": (lab_files.call(paths,run,"history") if lab_files.required(paths,run) else cleanup_history(directory)),
                "run_dir": str(directory), "log": str(directory / "logs" / "experiment.log"),
                "results": [str(directory / kind) for kind in ("artifacts", "evaluation", "analysis")]}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Remote/agent-facing operations (full CLI surface over the API)
# ---------------------------------------------------------------------------

def queue_runs(paths: Paths) -> list[dict]:
    from rexp.core.states import QUEUED_STATUSES

    return list_runs(paths, status=[s.value for s in QUEUED_STATUSES])


def run_management(run: dict, checkpoint: dict) -> dict:
    """Machine-readable capabilities; actions still revalidate immediately before use."""
    from rexp.core.process import is_process_group_alive

    terminal = run["status"] in {"COMPLETED", "FAILED", "CANCELLED"}
    alive = is_process_group_alive(run.get("pid"))
    return {"schema_version": 1, "actions": {
        "pause": {"enabled": run["status"] == "RUNNING", "reason": "Only RUNNING runs can be paused"},
        "resume": {"enabled": checkpoint["can_resume"], "reason": checkpoint["resume_blocked_reason"]},
        "cancel": {"enabled": not terminal, "reason": "Run already ended" if terminal else None},
        "clean": {"enabled": terminal and not alive,
                  "reason": "Wait for the runner to exit" if alive else None if terminal else "Only terminal runs can be cleaned"},
    }, "process_alive": alive}


def pause_run(paths: Paths, run_id: str, *, yield_target: str | None = None, expected_pid: int | None = None) -> dict:
    """Request a cooperative, single-run pause. Never kill the runner or stop the scheduler."""
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
        if run is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        if run["status"] not in {"RUNNING", "PAUSING"}:
            raise ValueError(f"Only RUNNING runs can be paused (current: {run['status']})")
        statuses = ("RUNNING",) if yield_target else ("RUNNING", "PAUSING")
        if expected_pid is not None and expected_pid != run.get("pid"):
            raise ValueError("The confirmed experiment has changed its runner")
        if yield_target and run["status"] != "RUNNING":
            raise ValueError("Run is no longer running")
        changes = {"status": "PAUSING", "resume_on_start": 0}
        if yield_target:
            changes.update(yield_resume=1, yield_target=yield_target)
        changed = store.update_run_if_status(run_id, statuses, **changes)
        if not changed and (yield_target or store.get_run(run_id)["status"] != "PAUSING"):
            raise ValueError("Run state changed while requesting pause; inspect the current run state")
        try:
            pause_file = paths.run_dir(run["project"], run["version"], run_id) / "logs" / "pause.request"
            from rexp.server import lab_files
            if lab_files.required(paths,run): lab_files.call(paths,run,"pause")
            else: pause_file.write_text(now_iso(), encoding="utf-8")
        except (OSError,ValueError):
            if changed:
                store.update_run_if_status(run_id, ("PAUSING",), status=run["status"], resume_on_start=run.get("resume_on_start", 0),
                                           yield_resume=run.get("yield_resume", 0), yield_target=run.get("yield_target"))
            raise
        return {**store.get_run(run_id), "pause": {"requested": True, "cooperative": True}}
    finally:
        store.close()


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
        from rexp.core.process import is_process_group_alive

        if is_process_group_alive(run.get("pid")):
            raise ValueError("Previous runner process group is still alive; wait for cleanup before resuming")
        from rexp.server import lab_files
        checkpoint = (lab_files.call(paths,run,"checkpoint") if lab_files.required(paths,run) else latest_checkpoint(paths.run_dir(run["project"], run["version"], run_id)))
        if checkpoint is None:
            raise ValueError("No valid checkpoint; inspect the experiment before retrying from the beginning")
        if run.get("yield_target"):
            plan, _ = store.lab_dispatch_state()
            if plan and plan["target"] == run["yield_target"]:
                raise ValueError("Run is waiting for the priority experiment to finish")
        if not store.enqueue_resume(run_id, checkpoint["progress"], keep_order=bool(run.get("yield_resume"))):
            raise ValueError("Run state changed while requesting resume; inspect the current run state")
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
        from rexp.server import lab_files
        if lab_files.required(paths,run): lab_files.call(paths,run,"pause")
        else: pause_file.write_text(now_iso(), encoding="utf-8")
        result = store.get_run(run_id)
        from rexp.core.process import is_process_group_alive
        alive = is_process_group_alive(run.get("pid"))
        if not alive:
            store.update_run(run_id, finished_at=now_iso())
            result = store.get_run(run_id)
        result["cancellation"] = {"requested": True, "process_alive": alive}
        return result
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
            replacement = ExperimentConfig.from_yaml_text(config_file.read_text(encoding="utf-8"))
            replacement.require_submission_metadata()
            snapshot = replacement.to_yaml_text()
        new_cfg = ExperimentConfig.from_yaml_text(snapshot)
        if new_cfg.tune and not (paths.source_dir(old) / "experiment" / "trainable.py").is_file():
            raise FileNotFoundError("Ray Tune searches require experiment/trainable.py with trainable(config)")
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
            "research_topic": new_cfg.research_topic, "study": new_cfg.study, "stage": new_cfg.stage,
            "total_samples": new_cfg.tune.trial_count if new_cfg.tune else new_cfg.total_samples,
            "run_kind": "tune" if new_cfg.tune else "experiment",
            "environment": new_cfg.environment,
            "target_node": new_cfg.target.node,
            "seed": new_cfg.seed,
            "resources": json.dumps(new_cfg.resources.model_dump(mode="json")),
        }
        from rexp.server.lab import prepare_retry_snapshot
        prepare_retry_snapshot(paths, old, new_id, rec)
        from rexp.server import lab_files
        if not lab_files.required(paths,rec):
            create_run_dirs(paths, old["project"], old["version"], new_id)
        if new_cfg.tune:
            from rexp.server.tuning import initialize_search
            initialize_search(paths, rec, new_cfg)
        write_run_provenance(paths, rec, None, environment_snapshot())
        store.add_run(rec)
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
        available = sorted(p.stem for p in paths.analysis_dir(run["project"], run["version"]).glob("*.py") if p.stem != "__init__")
        raise ValueError(f"Run has no default analysis in the saved config. Available scripts: {', '.join(available) or 'none'}. Pass --script <name> if appropriate.")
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
    dest = paths.project_dir(project, version)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Project dir already exists and is not empty: {dest}")
    tpl_dir = template_root(paths) / template
    if not tpl_dir.exists():
        raise FileNotFoundError(f"Template '{template}' not found")
    dest.mkdir(parents=True, exist_ok=True)
    for src in tpl_dir.rglob("*"):
        if src.is_dir() or "__pycache__" in src.parts or src.suffix in (".pyc", ".pyo"):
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

    project_dir = paths.project_dir(project, version).resolve()
    targets = []
    for rel, b64 in files.items():
        target = (project_dir / rel).resolve()
        if target == project_dir or not target.is_relative_to(project_dir):
            raise ValueError(f"refusing path outside project: {rel}")
        targets.append((rel, base64.b64decode(b64, validate=True), target))
    project_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rel, content, target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        written.append(rel)
    return {"written": written, "count": len(written)}


def node_info(paths: Paths) -> dict:
    cfg = load_platform_config(paths)
    det = node_local.detect_local_node(cfg.platform_version)
    from rexp.core.device_policy import policy_snapshot
    return {"node_id": cfg.node_id, **node_local.public_hardware(det),
            "device_policy": policy_snapshot(load_nodes_config(paths), det)}


def node_devices(paths: Paths, allowed: list[str] | None = None, *, all_devices: bool = False,
                 no_devices: bool = False) -> dict:
    """Read or set the node-wide pool. Resolve CLI indices once, persist UUIDs."""
    from rexp.core.config import save_nodes_config
    from rexp.core.device_policy import device_uuid, devices_from_node, policy_snapshot
    if sum((allowed is not None, all_devices, no_devices)) > 1:
        raise ValueError("Choose only one of --allow, --all or --none")
    config = load_nodes_config(paths)
    node = node_info(paths)
    if all_devices:
        config.allowed_device_uuids = None
    elif no_devices:
        config.allowed_device_uuids = []
    elif allowed is not None:
        devices = devices_from_node(node)
        selected = []
        for value in allowed:
            if value in (config.allowed_device_uuids or []):
                selected.append(value)
                continue
            found = [d for d in devices if str(d['index']) == value or device_uuid(d) == value]
            if len(found) != 1 or not device_uuid(found[0]):
                raise ValueError(f"Device {value!r} is missing or has no verified stable UUID; access was not changed")
            selected.append(device_uuid(found[0]))
        config.allowed_device_uuids = list(dict.fromkeys(selected))
    if allowed is not None or all_devices or no_devices:
        save_nodes_config(paths, config)
    return policy_snapshot(config, node)


_KEY_PACKAGES = (
    "torch", "torch-npu", "torch-musa", "transformers", "numpy", "accelerate", "datasets",
    "huggingface-hub", "safetensors", "peft", "bitsandbytes", "flash-attn", "vllm",
)


def _environment_info(name, env, cache, *, detail=False) -> dict:
    cache = cache or {}
    packages = json.loads(cache["packages"]) if cache.get("packages") is not None else None
    normalized = {canonicalize_name(k): v for k, v in (packages or {}).items()}
    info = {
        "name": name, "conda_env": env.conda_env, "manager": env.manager,
        "python": cache.get("python") or env.python,
        "python_version": cache.get("python_version"),
        "torch": cache.get("torch"), "cuda": cache.get("cuda"),
        "cuda_available": (None if cache.get("cuda_available") is None else bool(cache["cuda_available"])),
        "torch_npu": cache.get("torch_npu"),
        "npu_available": (None if cache.get("npu_available") is None else bool(cache["npu_available"])),
        "npu_device_count": cache.get("npu_device_count"),
        "npu_error": cache.get("npu_error"),
        'torch_musa': cache.get('torch_musa'),
        'musa_available': None if cache.get('musa_available') is None else bool(cache['musa_available']),
        'musa_device_count': cache.get('musa_device_count'),
        'musa_error': cache.get('musa_error'),
        "description": env.description,
        "key_packages": ({key: normalized[key] for key in _KEY_PACKAGES if key in normalized}
                         if packages is not None else None),
        "detected_at": cache.get("detected_at"),
        "package_inventory_error": cache.get("package_inventory_error"),
    }
    if detail:
        info["packages"] = packages
    return info


def env_show(paths: Paths, name: str, *, refresh: bool = False) -> dict:
    """Environment purpose and versions, optionally refreshed synchronously."""
    node_cfg = load_nodes_config(paths)
    if name not in node_cfg.environments:
        raise ValueError(f"Environment '{name}' is not registered")
    store = StateStore(paths)
    try:
        if refresh:
            envprobe.probe_env_cache_sync(store, node_cfg, name)
        else:
            envprobe.probe_env(store, node_cfg, name, paths)
        return _environment_info(name, node_cfg.environments[name], store.get_env_cache(name), detail=True)
    finally:
        store.close()


def env_list(paths: Paths) -> list[dict]:
    node_cfg = load_nodes_config(paths)
    store = StateStore(paths)
    try:
        envs = []
        for name, env in node_cfg.environments.items():
            envprobe.probe_env(store, node_cfg, name, paths)
            envs.append(_environment_info(name, env, store.get_env_cache(name)))
        return envs
    finally:
        store.close()


def platform_config(paths: Paths) -> dict:
    facts = platform_facts(paths)
    node_cfg = load_nodes_config(paths)
    facts["schedule"] = {
        "enabled": node_cfg.schedule.enabled,
        "timezone": node_cfg.schedule.timezone,
        "latest_run_time": node_cfg.schedule.latest_run_time,
        "pause_before_minutes": node_cfg.schedule.pause_before_minutes,
    }
    return facts


def list_skills(paths: Optional[Paths] = None) -> dict[str, str]:
    """Return SKILL.md contents from the source checkout or installed package."""
    out: dict[str, str] = {}
    here = Path(__file__).resolve()
    candidates = []
    source_skills = here.parents[2] / "skills"
    if (here.parents[2] / "pyproject.toml").is_file() and source_skills.is_dir() and source_skills not in candidates:
        candidates.append(source_skills)
    bundled = here.parents[1] / "skills"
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


def platform_runtime() -> dict:
    return {"python_version": sys.version.split()[0], "python_executable": sys.executable}


def experiment_setup(environments: list[dict]) -> dict:
    """Registration readiness, separate from project-specific dependency checks."""
    names = [env["name"] for env in environments]
    return {
        "status": "registered" if names else "needs_environment",
        "registered_count": len(names),
        "environment_required": not bool(names),
        "default_registered": "default" in names,
        "next_step": ("Check project dependencies in the selected experiment environment."
                      if names else "Register an experiment environment with rexp node env add <name> --conda-env <env>."),
    }


def doctor_info(paths: Optional[Paths] = None) -> dict:
    import shutil as _shutil

    from rexp.core.conda import find_conda_exe
    from rexp.server.environments import find_uv_exe
    conda = find_conda_exe()
    info = {
        "platform_runtime": platform_runtime(),
        "conda_executable": conda,
        "uv_executable": find_uv_exe(),
        "node": node_local.public_hardware(node_local.detect_local_node("")),
        "platform_root": str(paths.root) if paths else None,
        "environments": [],
        "experiment_setup": experiment_setup([]),
    }
    if paths and paths.platform_config().exists():
        cfg = load_platform_config(paths)
        node_cfg = load_nodes_config(paths)
        info["node_id"] = cfg.node_id
        info["environment_manager"] = node_cfg.environment_manager.model_dump(mode="json") if node_cfg.environment_manager else None
        info["managed_env_directory"] = str(paths.root / "env")
        info["default_experiment_environment"] = {
            "name": "default",
            "registered": "default" in node_cfg.environments,
            "uses_platform_runtime": "default" not in node_cfg.environments,
        }
        info["environments"] = env_list(paths)
        info["experiment_setup"] = experiment_setup(info["environments"])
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


def skill_catalog() -> dict:
    """Discover skills from the same release used by CLI and native MCP."""
    import hashlib
    import yaml

    items = []
    for name, content in list_skills().items():
        description = ""
        if content.startswith("---\n"):
            metadata = yaml.safe_load(content.split("---", 2)[1]) or {}
            description = metadata.get("description", "")
        items.append({"name": name, "description": description,
                      "sha256": hashlib.sha256(content.encode()).hexdigest()})
    return {"schema_version": 1, "platform_version": __version__, "skills": items}


def read_skill(name: str) -> dict:
    content = list_skills().get(name)
    if content is None:
        raise ValueError(f"Unknown skill '{name}'; use rexp skills list")
    item = next(item for item in skill_catalog()["skills"] if item["name"] == name)
    return {"schema_version": 1, "platform_version": __version__, **item, "content": content}


def scheduler_info(paths: Paths) -> dict:
    """Read effective process state without changing the scheduler record."""
    from rexp.core.process import is_process_alive

    store = StateStore(paths)
    try:
        state = store.get_platform_status() or {}
    finally:
        store.close()
    recorded = state.get("status") or "OFF"
    alive = bool(recorded != "OFF" and state.get("scheduler_pid") and is_process_alive(state["scheduler_pid"]))
    stale = recorded in {"RUNNING", "IDLE", "SCHEDULE_BLOCKED", "STOPPING"} and not alive
    return {"status": "OFF" if stale else recorded, "recorded_status": recorded,
            "pid": state.get("scheduler_pid") if alive else None, "alive": alive, "stale": stale,
            "accepting_work": alive and recorded in {"RUNNING", "IDLE", "SCHEDULE_BLOCKED"}}


def status_summary(paths: Paths, owner_uid=None, owner_name=None) -> dict:
    from rexp.server import autostart

    cfg = load_platform_config(paths)
    store = StateStore(paths)
    try:
        counts = store.run_counts(owner_uid, owner_name)
    finally:
        store.close()
    return {"schema_version": 1, "platform_version": __version__, "platform_root": str(paths.root),
            "node_id": cfg.node_id, "auto_evaluate": cfg.auto_evaluate,
            "scheduler": scheduler_info(paths), "node": node_info(paths), "autostart": autostart.status(paths),
            "runs_by_status": counts}


def checkpoint_info(paths: Paths, run: dict) -> dict:
    from rexp.core.storage import inspect_latest_checkpoint
    from rexp.core.process import is_process_group_alive

    from rexp.server import lab_files
    checkpoint = (lab_files.call(paths,run,"checkpoint") if lab_files.required(paths,run) else inspect_latest_checkpoint(paths.run_dir(run["project"], run["version"], run["run_id"])))
    reason = None
    if run["status"] not in {"PAUSED", "RECOVERABLE"}:
        reason = "Only PAUSED/RECOVERABLE runs can be resumed"
    elif is_process_group_alive(run.get("pid")):
        reason = "Previous runner process group is still alive"
    elif checkpoint is None:
        reason = "No valid checkpoint"
    delta = None
    if checkpoint and run.get("progress") is not None and checkpoint.get("progress") is not None:
        delta = max(0, run["progress"] - checkpoint["progress"])
    return {"latest": checkpoint, "can_resume": reason is None, "resume_blocked_reason": reason,
            "progress_since_checkpoint": delta}


def run_logs(paths: Paths, run_id: str, lines: int = 50) -> dict:
    from collections import deque

    if not 1 <= lines <= 1000:
        raise ValueError("lines must be between 1 and 1000")
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
    finally:
        store.close()
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    from rexp.server import lab_files
    if lab_files.required(paths, run):
        return lab_files.call(paths, run, "logs", lines=lines)
    run_dir = paths.run_dir(run["project"], run["version"], run_id)
    log = run_dir / "logs" / "experiment.log"
    err_log = run_dir / "logs" / "runner.err"
    text = ""
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as handle:
            text = "".join(deque(handle, maxlen=lines))
    err_text = ""
    if err_log.is_file():
        with err_log.open(encoding="utf-8", errors="replace") as handle:
            err_text = "".join(deque(handle, maxlen=lines))
    return {"schema_version": 1, "run_id": run_id, "status": run["status"], "path": str(log),
            "exists": log.is_file(), "text": text, "stderr_text": err_text}


def run_results(paths: Paths, run_id: str) -> dict:
    """Return structured evaluation metrics, lightweight analysis summaries, and output file listing."""
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
    finally:
        store.close()
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    from rexp.server import lab_files
    if lab_files.required(paths, run):
        return lab_files.call(paths, run, "results")
    return lab_files.collect_run_results(paths.run_dir(run["project"], run["version"], run_id), run)


def run_read_file(paths: Paths, run_id: str, rel_path: str, *, max_bytes: int = 262144) -> dict:
    """Safely read a text/JSON output file inside a run directory."""
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
    finally:
        store.close()
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    from rexp.server import lab_files
    if lab_files.required(paths, run):
        return lab_files.call(paths, run, "read_file", path=rel_path, max_bytes=max_bytes)
    return lab_files.read_run_text_file(
        paths.run_dir(run["project"], run["version"], run_id),
        run,
        rel_path,
        max_bytes=max_bytes,
    )


def ensure_environment_unused(paths: Paths, name: str) -> None:
    """Do not rebind/remove names referenced by unfinished runs."""
    from rexp.core.process import is_process_group_alive

    terminal = {"COMPLETED", "FAILED", "CANCELLED"}
    users = [r["run_id"] for r in list_runs(paths)
             if (r.get("environment") or "default") == name and (r["status"] not in terminal or is_process_group_alive(r.get("pid")))]
    if users:
        raise ValueError(f"Environment '{name}' is referenced by unfinished runs: {', '.join(users)}")


def env_update(paths: Paths, name: str, description: str) -> dict:
    from rexp.core.config import save_nodes_config

    node = load_nodes_config(paths)
    if name not in node.environments:
        raise ValueError(f"Environment '{name}' is not registered")
    if not description.strip():
        raise ValueError("Description must not be blank")
    node.environments[name].description = description.strip()
    save_nodes_config(paths, node)
    return {"name": name, "description": description.strip()}


def env_remove(paths: Paths, name: str) -> dict:
    from rexp.core.config import save_nodes_config

    node = load_nodes_config(paths)
    if name not in node.environments:
        raise ValueError(f"Environment '{name}' is not registered")
    ensure_environment_unused(paths, name)
    del node.environments[name]
    save_nodes_config(paths, node)
    store = StateStore(paths)
    try:
        store.delete_env_cache(name)
    finally:
        store.close()
    return {"name": name, "removed": True, "environment_deleted": False}


def node_schedule(paths: Paths, *, enabled=None, latest_run_time=None, timezone=None, pause_before_minutes=None) -> dict:
    import re
    from zoneinfo import ZoneInfo
    from rexp.core.config import save_nodes_config

    node = load_nodes_config(paths)
    if latest_run_time is not None:
        if not re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", latest_run_time):
            raise ValueError("Invalid daily cutoff; expected HH:MM (00:00 to 23:59)")
    if timezone is not None:
        try:
            ZoneInfo(timezone)
        except (KeyError, ValueError) as exc:
            raise ValueError("Invalid IANA timezone") from exc
    if pause_before_minutes is not None and pause_before_minutes < 0:
        raise ValueError("pause_before_minutes must be nonnegative")
    updates = {k: v for k, v in dict(enabled=enabled, latest_run_time=latest_run_time,
               timezone=timezone, pause_before_minutes=pause_before_minutes).items() if v is not None}
    if updates:
        node.schedule = type(node.schedule).model_validate({**node.schedule.model_dump(), **updates})
        save_nodes_config(paths, node)
    return node.schedule.model_dump()


def node_gpu_limit(paths: Paths, max_per_run=None, *, unlimited=False) -> dict:
    from rexp.core.config import save_nodes_config

    if max_per_run is not None and (max_per_run < 1 or unlimited):
        raise ValueError("Use a positive max_per_run or unlimited=true, not both")
    node = load_nodes_config(paths)
    if max_per_run is not None or unlimited:
        node.max_gpus_per_run = None if unlimited else max_per_run
        save_nodes_config(paths, node)
    return {"max_gpus_per_run": node.max_gpus_per_run}


def queue_snapshot(paths: Paths) -> dict:
    store = StateStore(paths)
    try:
        trials = []
        for lease in store.trial_leases():
            parent = store.get_run(lease['run_id'])
            if lease['status'] == 'REQUESTED' and parent and parent['status'] == 'RUNNING':
                trials.append({**lease, 'priority': int(bool(parent.get('tune_yield')))})
        trials.sort(key=lambda t: (t['priority'], t['queue_order']))
        return {"schema_version": 1, "scheduler": scheduler_info(paths), "runs": queue_runs(paths), "trials": trials}
    finally:
        store.close()
