"""Single-node scheduler: queue dispatch, resource/env checks, schedule window,
graceful pause, crash recovery and run monitoring."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone as dt_timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.accelerators import environment_error, node_backend, runner_device_environment, search_controller_environment
from rexp.core.device_policy import allocation_uuids, device_uuid
from rexp.core.paths import Paths
from rexp.core.process import is_process_alive, is_process_group_alive, kill_process_tree
from rexp.core.provenance import environment_snapshot, installed_packages, write_run_provenance
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import (
    ACTIVE_RUN_STATUSES,
    QUEUED_STATUSES,
    ExperimentStatus,
    PlatformStatus,
)
from rexp.core.storage import create_run_dirs, latest_checkpoint
from rexp.server.evaluation import run_evaluations
from rexp.server import node as node_local
from rexp.version import __version__


_conda_cache: dict[str, str] = {}


def runner_import_root(paths: Paths, repo: str) -> Path:
    """Expose only REXP, not the platform interpreter's site-packages, to runners."""
    repo_path = Path(repo)
    if (repo_path / "pyproject.toml").is_file() and (repo_path / "rexp").is_dir():
        return repo_path

    package_dir = Path(__file__).resolve().parents[1]
    import_root = paths.cache_dir() / "runner_import" / __version__
    import_root.mkdir(parents=True, exist_ok=True)
    package_link = import_root / "rexp"
    if package_link.is_symlink():
        if package_link.resolve() != package_dir:
            package_link.unlink()
    if not package_link.exists():
        try:
            package_link.symlink_to(package_dir, target_is_directory=True)
        except OSError:
            shutil.copytree(package_dir, package_link)
    return import_root


def _find_conda_exe():
    from rexp.core.conda import find_conda_exe
    return find_conda_exe()


def resolve_conda_python(env_name: str) -> Optional[str]:
    """Resolve a conda env name to its python executable (cached on success)."""
    if env_name in _conda_cache:
        return _conda_cache[env_name]
    conda_exe = _find_conda_exe()
    if not conda_exe:
        return None
    try:
        out = subprocess.run([conda_exe, "info", "--json"], capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return None
        info = json.loads(out.stdout)
        directories = ([info["root_prefix"]] if info.get("root_prefix") else []) if env_name == "base" else info.get("envs", [])
        for env_dir in directories:
            p = Path(env_dir)
            if env_name == "base" or p.name == env_name or str(p) == str(Path(env_name)):
                py = p / ("python.exe" if os.name == "nt" else "bin/python")
                if py.exists():
                    _conda_cache[env_name] = str(py)
                    return str(py)
    except Exception:
        return None
    return None


class Scheduler:
    def __init__(self, paths: Paths, store: StateStore, *, resume_interrupted: bool = False):
        self.paths = paths
        self.resume_interrupted = resume_interrupted
        self.store = store
        self._stop_flag = threading.Event()
        self._no_grace = False
        self._thread: Optional[threading.Thread] = None
        self._procs: dict[str, subprocess.Popen] = {}

    # ---------------- lifecycle --------------------------------------
    def start(self) -> None:
        """Start the scheduler loop in a background thread (for embedding/tests)."""
        state = self.store.get_platform_status() or {}
        stale = state.get("status") in (
            PlatformStatus.RUNNING.value,
            PlatformStatus.IDLE.value,
            PlatformStatus.SCHEDULE_BLOCKED.value,
            PlatformStatus.STOPPING.value,
        ) and state.get("scheduler_pid") and not is_process_alive(state.get("scheduler_pid"))
        if stale:
            # The scheduler process died without cleaning up; reset the stale state.
            self.store.set_platform_status(
                PlatformStatus.OFF.value,
                stopped_at=now_iso(),
                last_error="previous scheduler process is no longer alive; state reset",
            )
            try:
                self.paths.stop_request().unlink(missing_ok=True)
            except OSError:
                pass
            state = self.store.get_platform_status() or {}
        if state.get("status") not in (None, PlatformStatus.OFF.value, PlatformStatus.ERROR.value):
            raise RuntimeError(
                f"Platform already running ({state.get('status')}). Run `rexp stop` first."
            )
        self._stop_flag.clear()
        self._no_grace = False
        if not self.store.claim_scheduler(os.getpid()):
            raise RuntimeError("another live scheduler already owns this platform")
        self._thread = threading.Thread(target=self._loop, name="rexp-scheduler", daemon=True)
        self._thread.start()

    def run_forever(self) -> None:
        """Foreground loop used by `rexp start`."""
        self._stop_flag.clear()
        self._no_grace = False
        if not self.store.claim_scheduler(os.getpid()):
            raise RuntimeError("another live scheduler already owns this platform")
        try:
            self._loop()
        except KeyboardInterrupt:
            self._stop_flag.set()
            self._graceful_pause_all()
            raise

    def stop(self, timeout: Optional[float] = None) -> None:
        """Graceful stop: pause running experiments, then OFF."""
        self._stop_flag.set()
        state = self.store.get_platform_status() or {}
        if state.get("status") != PlatformStatus.OFF.value:
            self.store.set_platform_status(PlatformStatus.STOPPING.value)
        if self._thread:
            self._thread.join(timeout=timeout or 180.0)

    def halt(self) -> None:
        """Ungraceful stop (tests/emergency): stop the loop, leave run states as-is."""
        self._no_grace = True
        self._stop_flag.set()
        if self._thread:
            self._thread.join(timeout=30.0)

    # ---------------- main loop --------------------------------------
    def _loop(self) -> None:
        last_node_refresh = 0.0
        last_env_refresh = 0.0
        startup_resumes: Optional[set[str]] = None
        try:
            while True:
                if self._stop_requested():
                    if not self._no_grace:
                        self._graceful_pause_all()
                    break
                cfg = load_platform_config(self.paths)
                node_cfg = load_nodes_config(self.paths)
                now = time.time()
                if now - last_node_refresh >= 60:
                    self._refresh_node(node_cfg, cfg)
                    last_node_refresh = now
                if now - last_env_refresh >= 60:
                    self._refresh_envs(node_cfg)
                    last_env_refresh = now
                self._reap_exited_runners()
                self._recover_crashes(cfg)
                if startup_resumes is None:
                    startup_resumes = {r["run_id"] for r in self.store.list_runs(status=[
                        ExperimentStatus.PAUSED.value, ExperimentStatus.RECOVERABLE.value,
                        ExperimentStatus.PAUSING.value,
                    ])}
                self._resume_startup_runs(startup_resumes)
                self._release_finished_allocations()
                self._auto_pause(node_cfg)
                self._dispatch(node_cfg, cfg, refresh_hardware=True)
                self._monitor_running(cfg)
                self._maybe_evaluate_all(cfg)
                self._update_platform_status(node_cfg)
                time.sleep(cfg.poll_interval_seconds)
        except Exception as exc:  # noqa: BLE001
            self.store.set_platform_status(PlatformStatus.ERROR.value, last_error=str(exc))
            raise
        finally:
            try:
                self.paths.stop_request().unlink(missing_ok=True)
            except OSError:
                pass
            for proc in list(self._procs.values()):
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            self._procs.clear()
            self._release_finished_allocations()
            self._maybe_evaluate_all(load_platform_config(self.paths))
            if (self.store.get_platform_status() or {}).get("scheduler_pid") == os.getpid():
                self.store.set_platform_status(PlatformStatus.OFF.value, stopped_at=now_iso())

    def _stop_requested(self) -> bool:
        return self._stop_flag.is_set() or self.paths.stop_request().exists()

    def _reap_exited_runners(self) -> None:
        # Reap finished children even after they wrote a terminal run status.
        # On Linux, an unreaped zombie still passes kill(pid, 0).
        for run_id, proc in list(self._procs.items()):
            if proc.poll() is not None:
                self._procs.pop(run_id, None)

    # ---------------- node / env refresh ------------------------------
    def _refresh_node(self, node_cfg, cfg) -> None:
        det = node_local.detect_local_node(cfg.platform_version)
        det["node_id"] = node_cfg.node_id
        det["status"] = "ONLINE"
        self.store.upsert_node(**det)

    def _refresh_envs(self, node_cfg) -> None:
        # Never block the scheduler loop on env probes (subprocess can take
        # minutes); serve/refresh through the shared non-blocking probe.
        from rexp.server import envprobe

        for name in set(node_cfg.environments) | {"default"}:
            envprobe.probe_env(self.store, node_cfg, name, self.paths)

    def _resolve_python(self, node_cfg, env_name: str) -> Optional[str]:
        return resolve_env_python(node_cfg, env_name)

    # ---------------- recovery / pause -------------------------------
    def _resume_startup_runs(self, candidates: set[str]) -> None:
        """Resume the startup backlog only; later time-window pauses stay paused."""
        for run_id in list(candidates):
            run = self.store.get_run(run_id)
            if not run or run["status"] not in (ExperimentStatus.PAUSED.value,
                    ExperimentStatus.RECOVERABLE.value, ExperimentStatus.PAUSING.value):
                candidates.discard(run_id)
                continue
            if self.resume_interrupted and not run.get('resume_on_start'):
                candidates.discard(run_id)
                continue
            # PAUSED can be written just before cleanup finishes. Wait until the
            # entire previous process group exits, including surviving children.
            if is_process_group_alive(run.get("pid")):
                continue
            if run["status"] == ExperimentStatus.PAUSING.value:
                continue
            run_dir = self.paths.run_dir(run["project"], run["version"], run_id)
            try:
                checkpoint = latest_checkpoint(run_dir)
            except (OSError, ValueError, TypeError, KeyError):
                checkpoint = None
            if checkpoint is None:
                self.store.update_run(run_id, wait_reason="automatic resume skipped: no valid checkpoint; inspect the run before retrying")
            else:
                self.store.enqueue_resume(run_id, checkpoint["progress"])
            candidates.discard(run_id)

    def _recover_crashes(self, cfg) -> None:
        for run in self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES]):
            if not is_process_alive(run.get("pid")):
                if run.get("checkpoint_meta"):
                    self.store.update_run(
                        run["run_id"],
                        status=ExperimentStatus.RECOVERABLE.value,
                        resume_on_start=1 if run["status"] == "RUNNING" else int(bool(run.get("resume_on_start"))),
                        wait_reason="node restarted or process died unexpectedly; checkpoint available",
                        finished_at=now_iso(),
                    )
                else:
                    self.store.update_run(
                        run["run_id"],
                        status=ExperimentStatus.FAILED.value,
                        error_message="runner process died before any checkpoint was saved",
                        finished_at=now_iso(),
                    )

    def _auto_pause(self, node_cfg) -> None:
        sched = node_cfg.schedule
        if not sched.enabled or not sched.latest_run_time:
            return
        cutoff = self._cutoff_datetime(sched)
        if cutoff is None:
            return
        if datetime.now(cutoff.tzinfo) >= cutoff:
            for run in self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES]):
                self._request_pause(run)

    def _request_pause(self, run, *, resume_after_start=False) -> None:
        if run["status"] not in (ExperimentStatus.RUNNING.value, ExperimentStatus.PAUSING.value):
            return
        self.store.update_run_if_status(run["run_id"], ("RUNNING",),
                                        status=ExperimentStatus.PAUSING.value,
                                        resume_on_start=int(resume_after_start))
        pause_file = (
            self.paths.run_dir(run["project"], run["version"], run["run_id"])
            / "logs"
            / "pause.request"
        )
        pause_file.write_text(now_iso(), encoding="utf-8")

    def _graceful_pause_all(self) -> None:
        active = self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES])
        for run in active:
            self._request_pause(run, resume_after_start=True)
        cfg = load_platform_config(self.paths)
        deadline = time.time() + cfg.stop_timeout_seconds
        while time.time() < deadline:
            remaining = self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES])
            if not remaining:
                return
            time.sleep(1.0)

    # ---------------- dispatch ----------------------------------------
    def _dispatch(self, node_cfg, cfg, *, refresh_hardware=False) -> None:
        if (self.store.get_platform_status() or {}).get("scheduler_pid") != os.getpid():
            return
        candidates = self.store.list_runs(status=[s.value for s in QUEUED_STATUSES])
        node_info = self.store.get_node(node_cfg.node_id) or node_local.detect_local_node(
            cfg.platform_version
        )
        for lease in self.store.trial_leases():
            if lease['status'] != 'REQUESTED':
                continue
            parent = self.store.get_run(lease['run_id'])
            if not parent or parent['status'] != ExperimentStatus.RUNNING.value:
                continue
            config = ExperimentConfig.from_yaml_text(parent['config_snapshot'])
            config.resources.gpu_count = config.tune.gpus_per_trial
            config.resources.cpu_cores = config.tune.cpus_per_trial
            config.resources.ram_gb = config.tune.ram_gb_per_trial
            config.tune = None
            candidates.append({**parent, 'run_kind': 'trial', 'lease_id': lease['lease_id'],
                               'trial_id': lease['trial_id'], 'queue_order': lease['queue_order'],
                               'config_snapshot': config.to_yaml_text(), 'status': 'PENDING',
                               'priority': int(bool(parent.get('tune_yield')))})
        if refresh_hardware and node_backend(node_info) in ('cuda', 'musa') and any(
                json.loads(r.get('resources') or '{}').get('gpu_count', 0) for r in candidates):
            probe = node_local._detect_musa_gpus if node_backend(node_info) == 'musa' else node_local._detect_nvidia_gpus
            name, count, memory, driver, devices = probe()
            node_info = {**node_info, 'gpu_name': name, 'gpu_count': count,
                         'gpu_vram_mb': memory, 'gpu_driver': driver, 'gpu_devices': json.dumps(devices)}
            self.store.upsert_node(node_id=node_cfg.node_id, gpu_name=name, gpu_count=count,
                                   gpu_vram_mb=memory, gpu_driver=driver, gpu_devices=json.dumps(devices))
        candidates.sort(key=lambda r: (r.get('priority', 0), r.get('queue_order') or 0))
        holders = self._resource_holders()
        for run in candidates:
            decision, gpu_ids = self._check_can_start(run, node_cfg, node_info, cfg, holders)
            if decision is None:
                if run.get('lease_id'):
                    granted = self.store.reserve_trial(run['lease_id'], os.getpid(), gpu_ids,
                                                       node_info.get('cpu_cores') or 0, node_info.get('ram_gb') or 0,
                                                       device_uuids=allocation_uuids(node_info, gpu_ids))
                    if not granted:
                        self.store.update_trial_lease(run['lease_id'], wait_reason='search concurrency/resource pool limit')
                        continue
                else:
                    self._start_run(run, node_cfg, node_info, cfg, gpu_ids)
                return
            new_status, reason = decision
            if run.get('lease_id'):
                self.store.update_trial_lease(run['lease_id'], wait_reason=reason)
            elif run["status"] != new_status or run.get("wait_reason") != reason:
                self.store.update_run(run["run_id"], status=new_status, wait_reason=reason)

    def _resource_holders(self) -> list[dict]:
        return self.store.resource_holders()

    def _release_finished_allocations(self) -> None:
        for lease in self.store.trial_leases():
            alive = is_process_alive(lease['pid']) or is_process_group_alive(lease['pid'])
            if not is_process_alive(lease['controller_pid']) and alive:
                if os.name != 'nt' and is_process_group_alive(lease['pid']):
                    # The actor may have exited while user children still own
                    # its group. kill_process_tree cannot resolve a dead PID.
                    try:
                        os.killpg(lease['pid'], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    kill_process_tree(lease['pid'])
                alive = is_process_alive(lease['pid']) or is_process_group_alive(lease['pid'])
            if not alive:
                self.store.update_trial_lease(lease['lease_id'], status='RELEASED')
        for run in self.store.list_runs():
            if run["status"] == "CANCELLED" and not is_process_group_alive(run.get("pid")) and not run.get("finished_at"):
                self.store.update_run(run["run_id"], finished_at=now_iso())
            if run.get("allocated_gpu_ids") is not None and run.get("pid"):
                if not is_process_group_alive(run["pid"]):
                    self.store.update_run(run["run_id"], pid=None)

    def _check_can_start(self, run, node_cfg, node_info, cfg, holders):
        def wait(status, reason):
            return (status, reason), []

        target = run.get("target_node") or "auto"
        if target != "auto" and target != node_cfg.node_id:
            return wait(
                ExperimentStatus.WAITING_FOR_NODE.value,
                f"target node '{target}' is not this node ('{node_cfg.node_id}')",
            )
        env_name = run.get("environment") or "default"
        if env_name != "default" and env_name not in node_cfg.environments:
            return wait(
                ExperimentStatus.WAITING_FOR_RESOURCE.value,
                f"environment '{env_name}' is not configured on node {node_cfg.node_id}",
            )
        py = self._resolve_python(node_cfg, env_name)
        if not py:
            return wait(
                ExperimentStatus.WAITING_FOR_RESOURCE.value,
                f"environment '{env_name}' could not be resolved (conda env missing on disk?)",
            )
        exp_cfg = ExperimentConfig.from_yaml_text(run["config_snapshot"])
        res = exp_cfg.resources
        # A search controller validates its pool but reserves no device itself.
        if exp_cfg.tune:
            holders = []
        limited_count = exp_cfg.tune.gpus_per_trial if exp_cfg.tune else res.gpu_count
        if node_cfg.max_gpus_per_run is not None and limited_count > node_cfg.max_gpus_per_run:
            return wait(
                ExperimentStatus.WAITING_FOR_RESOURCE.value,
                f"{'trial' if exp_cfg.tune else 'run'} requests {limited_count} GPUs; node allows at most "
                f"{node_cfg.max_gpus_per_run} GPU(s) per {'trial' if exp_cfg.tune else 'run'}",
            )
        gpu_ids = []
        requested_gpus = exp_cfg.tune.gpus_per_trial if exp_cfg.tune else res.gpu_count
        if requested_gpus > 0:
            backend = node_backend(node_info)
            label = "NPU" if backend == "npu" else "GPU"
            if res.accelerator_backend not in ("auto", backend):
                return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                            f"run requires {res.accelerator_backend}; node backend is {backend}")
            gpu_count = node_info.get("gpu_count") or 0
            if gpu_count < requested_gpus:
                return wait(
                    ExperimentStatus.WAITING_FOR_RESOURCE.value,
                    f"not enough {label}s: need {requested_gpus}, node has {gpu_count}",
                )
            devices = json.loads(node_info.get("gpu_devices") or "[]")
            if not devices and backend in ("npu", "musa"):
                return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                            f"{label} runtime logical IDs are unknown; refresh node hardware")
            if not devices:
                devices = [{"index": i, "memory_mb": node_info.get("gpu_vram_mb") or 0}
                           for i in range(gpu_count)]
            if node_cfg.allowed_device_uuids is not None:
                devices = [d for d in devices if device_uuid(d) in node_cfg.allowed_device_uuids]
                if len(devices) < requested_gpus:
                    return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                                f"device access policy: need {requested_gpus} {label}(s), {len(devices)} allowed and present; missing devices are not replaced")
            capable = [device for device in devices
                       if not res.min_vram_gb or
                       device["memory_mb"] >= res.min_vram_gb * 1024]
            if res.gpu_ids is not None:
                capable = [device for device in capable if device['index'] in res.gpu_ids]
            if len(capable) < requested_gpus:
                return wait(
                    ExperimentStatus.WAITING_FOR_RESOURCE.value,
                    f"VRAM too small: need {requested_gpus} {label}(s) with at least "
                    f"{res.min_vram_gb}GB each; found {len(capable)}",
                )
            cache = self.store.get_env_cache(env_name)
            error = environment_error(cache, backend)
            if error:
                return wait(
                    ExperimentStatus.WAITING_FOR_RESOURCE.value,
                    f"environment '{env_name}': {error}",
                )
            if backend == "npu" and (cache.get("npu_device_count") or 0) < requested_gpus:
                return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                            f"environment '{env_name}' sees fewer NPUs than requested ({requested_gpus})")
            if backend == 'musa' and (cache.get('musa_device_count') or 0) < requested_gpus:
                return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                            f"environment '{env_name}' sees fewer MUSA GPUs than requested ({requested_gpus})")
            occupied = {}
            for holder in holders:
                ids = holder.get("allocated_gpu_ids")
                if ids is None and json.loads(holder.get("resources") or "{}").get("gpu_count", 0) > 0:
                    ids = json.dumps([device["index"] for device in devices])
                pinned = holder.get("allocated_device_uuids")
                if pinned is not None:
                    ids = json.dumps([d['index'] for d in json.loads(node_info.get('gpu_devices') or '[]')
                                      if device_uuid(d) in json.loads(pinned)])
                elif backend in ("cuda", "musa") and node_cfg.allowed_device_uuids is not None and json.loads(holder.get('resources') or '{}').get('gpu_count', 0):
                    # Legacy allocations have only an index, so their identity after
                    # a topology change cannot be recovered safely.
                    return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                                "waiting for legacy device allocations to finish (stable UUID unavailable)")
                for gpu_id in json.loads(ids or "[]"):
                    occupied[gpu_id] = holder["run_id"]
            gpu_ids = [device["index"] for device in capable
                       if device["index"] not in occupied][:requested_gpus]
            if len(gpu_ids) < requested_gpus:
                owners = ", ".join(f"{label} {gpu}: {owner}" for gpu, owner in sorted(occupied.items()))
                return wait(ExperimentStatus.WAITING_FOR_RESOURCE.value,
                            f"need {requested_gpus} free {label}(s); reserved by {owners}")
        reserved_cpu = sum(json.loads(h.get("resources") or "{}").get("cpu_cores", 0)
                           for h in holders)
        reserved_ram = sum(json.loads(h.get("resources") or "{}").get("ram_gb", 0)
                           for h in holders)
        if res.cpu_cores and (node_info.get("cpu_cores") or 0) - reserved_cpu < res.cpu_cores:
            return wait(
                ExperimentStatus.WAITING_FOR_RESOURCE.value,
                f"not enough free CPU cores: need {res.cpu_cores}, reserved {reserved_cpu}",
            )
        if res.ram_gb and (node_info.get("ram_gb") or 0) - reserved_ram < res.ram_gb:
            return wait(
                ExperimentStatus.WAITING_FOR_RESOURCE.value,
                f"not enough free RAM: need {res.ram_gb}GB, reserved {reserved_ram}GB",
            )
        sched = node_cfg.schedule
        if sched.enabled and sched.latest_run_time:
            decision = self._schedule_check(sched, exp_cfg, cfg)
            if decision:
                return decision, []
        return None, [] if exp_cfg.tune else gpu_ids

    def _schedule_check(self, sched, exp_cfg, cfg):
        tz = _get_tz(sched.timezone)
        now_local = datetime.now(tz)
        try:
            hh, mm = sched.latest_run_time.split(":")
            latest = now_local.replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
        except Exception:
            return None
        if now_local >= latest:
            return (
                ExperimentStatus.WAITING_FOR_SCHEDULE.value,
                f"latest run time {latest:%H:%M} already passed",
            )
        est = exp_cfg.estimate_minutes(cfg.default_estimate_minutes)
        finish = now_local + timedelta(minutes=est)
        if finish > latest:
            return (
                ExperimentStatus.WAITING_FOR_SCHEDULE.value,
                f"would finish {finish:%H:%M}, after latest run time {latest:%H:%M}",
            )
        return None

    def _start_run(self, run, node_cfg, node_info, cfg, gpu_ids: list[int]) -> None:
        exp_config = ExperimentConfig.from_yaml_text(run["config_snapshot"])
        resources = exp_config.resources
        if not self.store.reserve_run(
            run["run_id"], os.getpid(), gpu_ids,
            0 if exp_config.tune else resources.cpu_cores, 0 if exp_config.tune else resources.ram_gb,
            node_info.get("cpu_cores") or 0, node_info.get("ram_gb") or 0,
            device_uuids=allocation_uuids(node_info, gpu_ids),
        ):
            return
        env_name = run.get("environment") or "default"
        try:
            python_exe = self._resolve_python(node_cfg, env_name)
            if not python_exe:
                raise FileNotFoundError(f"experiment Python for {env_name} disappeared")
            import_root = runner_import_root(self.paths, str(Path(__file__).resolve().parents[2]))
            run_dir = create_run_dirs(self.paths, run["project"], run["version"], run["run_id"])
            pause_file = run_dir / "logs" / "pause.request"
            pause_file.unlink(missing_ok=True)
            cmd = [python_exe, "-m", "rexp.server.runner", "--root", str(self.paths.root),
                   "--run-id", run["run_id"]]
            if run.get("resume_requested"):
                cmd.append("--resume")
            from rexp.core.accelerators import accelerator_runtime_environment
            env = accelerator_runtime_environment()
            env["PYTHONPATH"] = str(import_root) + os.pathsep + env.get("PYTHONPATH", "")
            env["REXP_PLATFORM_ROOT"] = str(self.paths.root)
            env = (search_controller_environment(node_info, env) if exp_config.tune
                   else runner_device_environment(node_info, gpu_ids, env))
            with (run_dir / "logs" / "runner.out").open("ab") as out_f, \
                    (run_dir / "logs" / "runner.err").open("ab") as err_f:
                proc = subprocess.Popen(
                    cmd, cwd=import_root, env=env, stdout=out_f, stderr=err_f,
                    start_new_session=(os.name != "nt"),
                )
        except Exception as exc:
            if (self.store.get_run(run["run_id"]) or {}).get("status") != ExperimentStatus.CANCELLED.value:
                self.store.update_run(
                    run["run_id"], status=ExperimentStatus.FAILED.value,
                    allocated_gpu_ids=None, error_message=f"runner launch failed: {exc}",
                    finished_at=now_iso(),
                )
            return
        self._procs[run["run_id"]] = proc
        if not self.store.finish_run_launch(run["run_id"], proc.pid, python_exe):
            kill_process_tree(proc.pid)
            return
        node_info = self.store.get_node(node_cfg.node_id)
        updated = self.store.get_run(run["run_id"])
        cache = self.store.get_env_cache(env_name)
        if cache:
            env_info = dict(cache)
            env_info.setdefault("python_path", cache.get("python"))
        else:
            env_info = environment_snapshot(python_exe)
        env_info.update(installed_packages(python_exe))
        write_run_provenance(self.paths, updated, node_info, env_info)

    # ---------------- monitoring --------------------------------------
    def _monitor_running(self, cfg) -> None:
        for run in self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES]):
            if is_process_alive(run.get("pid")):
                continue
            proc = self._procs.pop(run["run_id"], None)
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            cur = self.store.get_run(run["run_id"])
            if cur["status"] == ExperimentStatus.PAUSING.value:
                self.store.update_run(
                    run["run_id"],
                    status=ExperimentStatus.PAUSED.value,
                    finished_at=now_iso(),
                )
            elif cur["status"] == ExperimentStatus.RUNNING.value:
                if cur.get("checkpoint_meta"):
                    self.store.update_run(
                        run["run_id"],
                        status=ExperimentStatus.RECOVERABLE.value,
                        resume_on_start=1 if run["status"] == "RUNNING" else int(bool(run.get("resume_on_start"))),
                        wait_reason="runner died unexpectedly; checkpoint available",
                        finished_at=now_iso(),
                    )
                else:
                    self.store.update_run(
                        run["run_id"],
                        status=ExperimentStatus.FAILED.value,
                        error_message=f"runner process exited unexpectedly (pid {run.get('pid')})",
                        finished_at=now_iso(),
                    )

    def _maybe_evaluate_all(self, cfg) -> None:
        if not cfg.auto_evaluate:
            return
        for run in self.store.list_runs(status=ExperimentStatus.COMPLETED.value):
            if run.get("evaluation_results") is not None:
                continue
            try:
                exp_cfg = ExperimentConfig.from_yaml_text(run["config_snapshot"])
            except Exception:
                continue
            names = exp_cfg.evaluation or []
            if not names:
                continue
            try:
                results = run_evaluations(self.paths, run, names)
                self.store.update_run(
                    run["run_id"], evaluation_results=json.dumps(results, ensure_ascii=False)
                )
            except Exception as exc:  # noqa: BLE001
                self.store.update_run(
                    run["run_id"],
                    error_message=f"evaluation failed: {exc}",
                    evaluation_results="{}",
                )

    def _update_platform_status(self, node_cfg) -> None:
        state = self.store.get_platform_status() or {}
        if state.get("status") == PlatformStatus.STOPPING.value:
            return
        active = self.store.list_runs(status=[s.value for s in ACTIVE_RUN_STATUSES])
        if active:
            self.store.set_platform_status(PlatformStatus.RUNNING.value)
            return
        sched = node_cfg.schedule
        if sched.enabled and sched.latest_run_time:
            cutoff = self._cutoff_datetime(sched)
            if cutoff and datetime.now(cutoff.tzinfo) >= cutoff:
                self.store.set_platform_status(PlatformStatus.SCHEDULE_BLOCKED.value)
                return
        self.store.set_platform_status(PlatformStatus.IDLE.value)

    @staticmethod
    def _cutoff_datetime(sched):
        tz = _get_tz(sched.timezone)
        try:
            hh, mm = sched.latest_run_time.split(":")
            latest = datetime.now(tz).replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
        except Exception:
            return None
        return latest - timedelta(minutes=sched.pause_before_minutes)

def _get_tz(name: str):
    """ZoneInfo with Windows fallback (tzdata may be missing)."""
    try:
        return ZoneInfo(name)
    except Exception:
        if name == "Asia/Shanghai":
            return dt_timezone(timedelta(hours=8))
        return dt_timezone.utc

def resolve_env_python(node_cfg, env_name: str) -> Optional[str]:
    """Resolve an environment name to a concrete python executable."""
    if env_name == "default":
        env = node_cfg.environments.get("default")
        if env is None:
            return sys.executable
    else:
        env = node_cfg.environments.get(env_name)
        if env is None:
            return None
    if env.python:
        p = Path(env.python).expanduser()
        if p.exists():
            return str(p)
    if env.conda_env:
        py = resolve_conda_python(env.conda_env)
        if py:
            return py
    return None
