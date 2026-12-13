"""Optional Ray Tune execution and small, atomic snapshots for CLI/MCP/Web.

The platform runtime reads snapshots without importing Ray. Only the selected
experiment interpreter starts a private, local Ray runtime; platform leases allocate each trial.
"""
from __future__ import annotations

import importlib.util
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore, now_iso
from rexp.core.storage import read_json, write_json, save_checkpoint


def trial_presentation(row, search, index):
    """Presentation only: keep Ray IDs/config and algorithm state unchanged."""
    parameters = {key: value for key, value in row.get("parameters", {}).items() if key != "_rexp"}
    labels = search.get("parameter_labels", {})
    def display(value):
        if isinstance(value, float):
            return format(value, ".6g")
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if not isinstance(value, str) else value
    keys = [key for key in search.get("space", {}) if key in parameters]
    keys.extend(sorted(set(parameters) - set(keys)))
    summary = " · ".join(f"{labels.get(key, key)}={display(parameters[key])}" for key in keys)
    template = search.get("trial_description")
    description = None
    if template:
        from string import Formatter
        try:
            # Validate old snapshots too; never allow attribute/index traversal.
            parts = list(Formatter().parse(template))
            if all(field is None or (field in parameters and not spec and not conversion)
                   for _, field, spec, conversion in parts):
                description = template.format_map({key: display(value) for key, value in parameters.items()})
        except (ValueError, KeyError):
            pass
    return {"number": index, "display_name": f"尝试 {index:04d}",
            "description": description or summary or "未记录参数", "parameter_summary": summary}


def trial_tracking(row, planned_samples):
    """Expose sample counts only; Ray iterations are not sample progress."""
    def valid(value, positive=False):
        return (isinstance(value, numbers.Real) and not isinstance(value, bool)
                and math.isfinite(value) and (value > 0 if positive else value >= 0))
    metrics = row.get("metrics") or {}
    completed = next((metrics[key] for key in ("samples_completed", "samples")
                      if valid(metrics.get(key))), None)
    reported_total = metrics.get("total_samples")
    total = reported_total if valid(reported_total, positive=True) else planned_samples
    return {"submitted_at": row.get("submitted_at") or row.get("started_at"),
            "progress": completed, "total_samples": total if valid(total, positive=True) else None,
            "progress_unit": "samples"}


def initialize_search(paths, run, config, *, _delegated=False):
    if not _delegated:
        from rexp.server import lab_files
        if lab_files.required(paths,run):
            return lab_files.call(paths,run,'initialize_search')
    directory = paths.run_dir_for(run) / "metadata"
    data = {
        "schema_version": 1, "run_id": run["run_id"], "description": config.description,
        "search": config.tune.model_dump(mode="json"), "trials": [], "pareto_trial_ids": [],
        "counts": {}, "total_trials": config.tune.trial_count, "updated_at": now_iso(),
    }
    write_json(directory / "tune.json", data)
    write_json(directory / "tune-summary.json", {key: value for key, value in data.items() if key != "trials"})


def _trial_status(status, lease, stopped, inactive_status):
    from rexp.core.process import is_process_alive
    if lease and status not in {'TERMINATED', 'ERROR', 'PAUSED'}:
        status = 'PENDING' if lease['status'] == 'REQUESTED' else 'RUNNING'
    if stopped and status not in {'TERMINATED', 'ERROR', 'CANCELLED'} and not (lease and is_process_alive(lease['pid'])):
        status = inactive_status
    return status


def search_details(paths, run_id, *, include_trials=True, _records=None):
    if _records is not None:
        run,leases=_records
    else:
        store = StateStore(paths)
        try:
            run = store.get_run(run_id)
            leases = store.trial_leases(run_id)
        finally:
            store.close()
        from rexp.server import lab_files
        if run and lab_files.required(paths,run):
            return lab_files.call(paths,run,'tune_details',leases=leases,include_trials=include_trials)
    if not run:
        raise FileNotFoundError(f"Run {run_id} not found")
    if run.get("run_kind") != "tune":
        raise ValueError(f"Run {run_id} is not a parameter search")
    file = paths.run_dir_for(run) / "metadata/tune.json"
    if not include_trials and file.with_name("tune-summary.json").is_file():
        file = file.with_name("tune-summary.json")
    data = read_json(file)
    enabled = bool(run['tune_yield']) if run.get('tune_yield') is not None else data['search'].get('yield_to_normal', False)
    data['search']['yield_to_normal'] = enabled
    data['trial_priority'] = int(run.get('priority') or 0) + int(enabled)
    from rexp.core.process import is_process_group_alive, is_process_alive
    parent_exited = not is_process_group_alive(run.get("pid")) and not any(is_process_alive(l["pid"]) or is_process_group_alive(l["pid"]) for l in leases)
    parent_terminal = run["status"] in {"COMPLETED", "FAILED", "CANCELLED"}
    inactive_status = "CANCELLED" if run["status"] == "CANCELLED" else "ERROR" if run["status"] in {"COMPLETED", "FAILED"} else "PAUSED"
    stopped = parent_exited and (parent_terminal or run["status"] in {"PAUSED", "RECOVERABLE"})
    active_devices = set()
    by_trial = {lease["trial_id"]: lease for lease in leases}
    states = data.pop("_trial_states", None)
    if include_trials:
        planned_samples = ExperimentConfig.from_yaml_text(run['config_snapshot']).total_samples
        for index, row in enumerate(data['trials'], 1):
            row.update(trial_presentation(row, data['search'], index))
            row.update(trial_tracking(row, planned_samples))
            lease = by_trial.get(row['trial_id'])
            row['priority'] = data['trial_priority']
            row['status'] = _trial_status(row['status'], lease, stopped, inactive_status)
            if lease:
                row['wait_reason'] = lease['wait_reason']
            if stopped and row['status'] == inactive_status:
                row["finished_at"] = run.get("finished_at") or row.get("finished_at")
                row["wait_reason"] = run.get("wait_reason")
            if lease and lease['status'] == 'GRANTED' and not stopped:
                row['allocated_gpu_ids'] = json.loads(lease['allocated_gpu_ids'] or '[]')
        data['trials'] = sorted_trials(data['trials'], data['search']['metrics'], data['pareto_trial_ids'])
        data['counts'] = {status: sum(r['status'] == status for r in data['trials'])
                          for status in ('PENDING', 'RUNNING', 'PAUSED', 'TERMINATED', 'ERROR', 'CANCELLED')}
    else:
        # Reconcile by trial identity: a REQUESTED lease may already be counted as
        # PENDING in the snapshot. Subtracting all requests from RUNNING counted
        # waiting trials twice and could hide unrelated running trials.
        if states is None and (leases or stopped):
            legacy = data if 'trials' in data else read_json(file.with_name('tune.json'))
            states = {row['trial_id']: row['status'] for row in legacy['trials']
                      if row['status'] not in {'TERMINATED', 'ERROR', 'CANCELLED'}}
        for trial_id, previous in (states or {}).items():
            current = _trial_status(previous, by_trial.get(trial_id), stopped, inactive_status)
            if current != previous:
                data['counts'][previous] = max(0, data['counts'].get(previous, 0) - 1)
                data['counts'][current] = data['counts'].get(current, 0) + 1
    for lease in leases:
        if lease['status'] in {'GRANTED', 'RELEASING'} and not stopped:
            active_devices.update(json.loads(lease['allocated_gpu_ids'] or '[]'))
    return {**data, "status": run["status"], "project": run["project"], "version": run["version"],
            "owner_uid": run.get("owner_uid"), "owner_name": run.get("owner_name"),
            "allocated_gpu_ids": sorted(active_devices),
            "waiting_trials": 0 if stopped else sum(l["status"] == "REQUESTED" for l in by_trial.values()),
            "environment": run.get("environment"), "submitted_at": run.get("submitted_at"),
            "error_message": run.get("error_message"), "wait_reason": run.get("wait_reason")}


def search_list(paths, *, owner_uid=None, owner_name=None):
    store = StateStore(paths)
    try:
        runs = store.list_runs(newest_first=True, kind="tune", owner_uid=owner_uid, owner_name=owner_name)
    finally:
        store.close()
    results = []
    for run in runs:
        try:
            detail = search_details(paths, run["run_id"], include_trials=False)
            detail.pop("trials", None)
            if owner_uid is not None:
                from rexp.server.lab import member_run
                detail = member_run(detail)
            results.append({**detail, "owner_uid": run["owner_uid"], "owner_name": run["owner_name"]})
        except (OSError, ValueError) as exc:
            results.append({"run_id": run["run_id"], "description": run.get("description"),
                            "status": run["status"], "error_message": f"Search snapshot unavailable: {exc}",
                            "owner_uid": run["owner_uid"], "owner_name": run["owner_name"],
                            "counts": {}, "total_trials": run.get("total_samples"), "search": None})
    return {"schema_version": 1, "accelerator_backends": ["cpu", "cuda", "npu", "musa"], "searches": results}


def set_search_policy(paths, run_id, enabled):
    if not isinstance(enabled, bool):
        raise ValueError('yield_to_normal must be a boolean')
    store = StateStore(paths)
    try:
        return store.set_tune_yield(run_id, enabled)
    finally:
        store.close()


def sorted_trials(trials, objectives, pareto=()):
    def key(row):
        values = []
        for metric, mode in objectives.items():
            value = row['metrics'].get(metric)
            valid = isinstance(value, numbers.Real) and math.isfinite(value)
            values.extend((not valid, (value if mode == 'min' else -value) if valid else 0))
        return (row['trial_id'] not in pareto if len(objectives) > 1 else False, *values, row['trial_id'])
    return sorted(trials, key=key)


def pareto_ids(trials, objectives):
    eligible = [r for r in trials if r["status"] == "TERMINATED" and
                all(isinstance(r["metrics"].get(k), numbers.Real) and math.isfinite(r["metrics"][k]) for k in objectives)]
    def dominates(a, b):
        aa = [a["metrics"][key] * (1 if mode == "min" else -1) for key, mode in objectives.items()]
        bb = [b["metrics"][key] * (1 if mode == "min" else -1) for key, mode in objectives.items()]
        return all(x <= y for x, y in zip(aa, bb)) and any(x < y for x, y in zip(aa, bb))
    front = []
    for row in eligible:
        if not any(dominates(other, row) for other in front):
            front = [other for other in front if not dominates(row, other)] + [row]
    return [row["trial_id"] for row in front]


class SearchSnapshot:
    """Keeps at most 128 objective samples per trial, no large log scanning."""
    def __init__(self, root, run_dir, run_id):
        self.root, self.run_dir, self.run_id = str(root), str(run_dir), run_id
        self.data = read_json(Path(run_dir) / "metadata/tune.json")

    def record(self, trial, result=None, status=None):
        row = next((r for r in self.data["trials"] if r["trial_id"] == trial.trial_id), None)
        if row is None:
            submitted = now_iso()
            row = {"trial_id": trial.trial_id, "parameters": trial.config,
                   "history": [], "submitted_at": submitted, "started_at": submitted, "metrics": {}}
            self.data["trials"].append(row)
        runtime = Path(self.run_dir) / "artifacts/tune" / trial.trial_id / "runtime.json"
        if runtime.is_file():
            row.update(read_json(runtime))
        raw = result if result is not None else (trial.last_result or {})
        numeric = {key: float(value) for key, value in raw.items()
                   if isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)}
        state = status or trial.status
        row.update(status=state, metrics=numeric, updated_at=now_iso(),
                   error=(getattr(trial, "error_msg", None) or "Trial failed; see Ray trial logs") if state == "ERROR" else None)
        if state in {"TERMINATED", "ERROR"} and not row.get("finished_at"):
            row["finished_at"] = now_iso()
        if isinstance(raw.get("time_total_s"), numbers.Real) and math.isfinite(raw["time_total_s"]):
            row["duration_seconds"] = raw["time_total_s"]
        if result is not None:
            sample = {"at": now_iso(), "iteration": numeric.get("training_iteration", len(row["history"]) + 1),
                      "metrics": {key: numeric[key] for key in self.data["search"]["metrics"] if key in numeric}}
            # Bound total history too, even for very large trial budgets.
            limit = min(128, max(2, 20000 // max(1, self.data['total_trials'] or len(self.data['trials']))))
            row["history"] = (row["history"] + [sample])[-limit:]

    def flush(self):
        rows = self.data["trials"]
        self.data["counts"] = {status: sum(r["status"] == status for r in rows)
                               for status in ("PENDING", "RUNNING", "PAUSED", "TERMINATED", "ERROR")}
        self.data["pareto_trial_ids"] = pareto_ids(rows, self.data["search"]["metrics"])
        self.data["updated_at"] = now_iso()
        write_json(Path(self.run_dir) / "metadata/tune.json", self.data)
        write_json(Path(self.run_dir) / "metadata/tune-summary.json",
                   {**{key: value for key, value in self.data.items() if key != "trials"},
                    "_trial_states": {row['trial_id']: row['status'] for row in rows
                                      if row['status'] not in {'TERMINATED', 'ERROR', 'CANCELLED'}}})
        from rexp.core.paths import Paths
        store = StateStore(Paths(self.root))
        try:
            store.update_run(self.run_id, progress=sum(self.data["counts"][s] for s in ("TERMINATED", "ERROR")), heartbeat_at=now_iso())
        finally:
            store.close()

    def checkpoint(self):
        # An engine checkpoint must exist before advertising resumability.
        if not list((Path(self.run_dir) / "checkpoints/ray/search").glob("experiment_state-*.json")):
            return
        progress = sum(self.data["counts"].get(s, 0) for s in ("TERMINATED", "ERROR"))
        meta = save_checkpoint(Path(self.run_dir), progress, {"engine": "ray", "experiment": "ray/search"}, tag="search")
        from rexp.core.paths import Paths
        store = StateStore(Paths(self.root))
        try:
            store.update_run(self.run_id, checkpoint_meta=json.dumps(meta))
        finally:
            store.close()


def _trial_entry(parameters, *, entry_file, run_dir, experiment, root, run_id, controller_pid):
    from ray import tune
    from rexp.server.trial_queue import trial_allocation
    trial_id = tune.get_context().get_trial_id()
    with trial_allocation(root, run_id, trial_id, controller_pid, experiment) as devices:
        artifacts = Path(run_dir) / 'artifacts/tune' / trial_id
        artifacts.mkdir(parents=True, exist_ok=True)
        backend = os.environ.get('REXP_ACCELERATOR_BACKEND', 'cuda')
        visible = os.environ.get({'npu':'ASCEND_RT_VISIBLE_DEVICES', 'musa':'MUSA_VISIBLE_DEVICES'}.get(backend, 'CUDA_VISIBLE_DEVICES'), '')
        write_json(artifacts / 'runtime.json', {'accelerator_backend': backend if devices else 'cpu', 'visible_devices': visible, 'allocated_gpu_ids': devices, 'pid': os.getpid(), 'execution_started_at': now_iso()})
        spec = importlib.util.spec_from_file_location('rexp_tune_trainable', entry_file)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(Path(entry_file).parent))
        sys.path.insert(0, str(Path(entry_file).parent.parent))
        spec.loader.exec_module(module)
        config = {**parameters, '_rexp': {'artifact_dir': str(artifacts), 'trial_id': trial_id, 'experiment': experiment, 'accelerator_backend': backend if devices else 'cpu', 'allocated_device_ids': devices}}
        result = module.trainable(config)
        if result is not None:
            tune.report(result)


class TuneExperiment:
    def __init__(self, config, ctx):
        self.config, self.ctx = config, ctx

    def setup(self, ctx):
        if not ((ctx.paths.source_dir(ctx.store.get_run(ctx.run_id)) / "experiment") / "trainable.py").is_file():
            raise FileNotFoundError("Ray Tune searches require experiment/trainable.py with trainable(config)")

    def run(self, ctx):
        self._fit(ctx, restore=False)

    def resume(self, ctx, checkpoint):
        self.setup(ctx)
        self._fit(ctx, restore=True)

    def _fit(self, ctx, restore):
        try:
            import ray
            from ray import tune
            from ray.tune import Callback
        except ImportError as exc:
            raise RuntimeError("Install rexprun[tune] in the selected experiment environment; platform Python does not need Ray") from exc
        cfg = self.config.tune
        if ray.is_initialized():
            raise RuntimeError("A search must own a private Ray runtime, not attach to an existing cluster")
        checkpoint_root = ctx.run_dir / "checkpoints"
        storage = checkpoint_root / "ray"
        snapshot = SearchSnapshot(ctx.paths.root, ctx.run_dir, ctx.run_id)
        snapshot_args = (str(ctx.paths.root), str(ctx.run_dir), ctx.run_id)
        pause_file = str(ctx.run_dir / "logs/pause.request")

        class Monitor(Callback):
            def __init__(self):
                self.interrupted = False
                self.last_flush = 0.
                self.last_checkpoint = 0.
                self.snapshot = None
            def current(self):
                if self.snapshot is None:
                    self.snapshot = SearchSnapshot(*snapshot_args)
                return self.snapshot
            def on_trial_start(self, iteration, trials, trial, **info):
                self.current().record(trial); self.current().flush()
            def on_trial_result(self, iteration, trials, trial, result, **info):
                self.current().record(trial, result)
                if time.monotonic() - self.last_flush > 1:
                    self.current().flush(); self.last_flush = time.monotonic()
            def on_trial_complete(self, iteration, trials, trial, **info):
                self.current().record(trial, status="TERMINATED"); self.current().flush(); self.current().checkpoint()
            def on_trial_error(self, iteration, trials, trial, **info):
                self.current().record(trial, status="ERROR"); self.current().flush(); self.current().checkpoint()
            def get_state(self):
                return {}  # Reload the atomic snapshot; a restored search can be paused again.
            def set_state(self, state):
                self.__init__()
            def on_step_end(self, iteration, trials, **info):
                # Ray may create trials before resources become available.
                known = {row["trial_id"] for row in self.current().data["trials"]}
                added = False
                for trial in trials:
                    if trial.trial_id not in known:
                        self.current().record(trial)
                        added = True
                if added:
                    self.current().flush()
                if time.monotonic() - self.last_checkpoint > 30:
                    self.current().checkpoint(); self.last_checkpoint = time.monotonic()
                if Path(pause_file).exists() and not self.interrupted:
                    self.interrupted = True
                    signal.raise_signal(signal.SIGINT)

        # Ray persists RunConfig/callbacks. Keep the callback closure free of
        # SQLite connections and threads by serializing only snapshot paths.
        monitor = Monitor()
        runtime = checkpoint_root / "runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        short_dir = None
        if os.name != "nt":
            short_dir = Path(tempfile.mkdtemp(prefix="rx-", dir="/tmp"))
            (short_dir / "r").symlink_to(runtime, target_is_directory=True)
            runtime_path = str(short_dir / "r")
        else:
            runtime_path = str(runtime)
        os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
        os.environ["TUNE_DISABLE_SIGINT_HANDLER"] = "0"
        try:
            # Logical Ray slots only. Real CPU/RAM/GPU admission is through the
            # platform queue before user code runs; actor reuse stays disabled.
            ray.init(address="local", num_cpus=cfg.max_concurrent_trials * cfg.cpus_per_trial, num_gpus=0, resources={"NPU": 0},
                     include_dashboard=False, _node_ip_address="127.0.0.1", _temp_dir=runtime_path,
                     object_store_memory=80 * 1024 * 1024, log_to_driver=False)
            trainable = tune.with_resources(tune.with_parameters(
                _trial_entry, entry_file=str((ctx.paths.source_dir(ctx.store.get_run(ctx.run_id)) / "experiment") / "trainable.py"),
                run_dir=str(ctx.run_dir), experiment=self.config.model_dump(mode="json"),
                root=str(ctx.paths.root), run_id=ctx.run_id, controller_pid=os.getpid()),
                {"cpu": cfg.cpus_per_trial, "gpu": 0})
            if restore:
                if not tune.Tuner.can_restore(str(storage / "search")):
                    raise RuntimeError("Ray search checkpoint is missing or cleaned; cannot resume this search")
                tuner = tune.Tuner.restore(str(storage / "search"), trainable=trainable,
                                           resume_unfinished=True, resume_errored=True)
            else:
                space = {}
                for key, param in cfg.space.items():
                    space[key] = ({"choice": lambda: tune.choice(param.values), "grid": lambda: tune.grid_search(param.values),
                                   "uniform": lambda: tune.uniform(param.low, param.high),
                                   "loguniform": lambda: tune.loguniform(param.low, param.high),
                                   "randint": lambda: tune.randint(int(param.low), int(param.high))}[param.type])()
                keys, modes = list(cfg.metrics), list(cfg.metrics.values())
                searcher = None
                if cfg.search_algorithm == "optuna":
                    from ray.tune.search.optuna import OptunaSearch
                    import optuna
                    searcher = OptunaSearch(metric=keys[0] if len(keys) == 1 else keys,
                                           mode=modes[0] if len(keys) == 1 else modes,
                                           sampler=optuna.samplers.TPESampler(seed=self.config.seed))
                else:
                    from ray.tune.search.basic_variant import BasicVariantGenerator
                    searcher = BasicVariantGenerator(random_state=self.config.seed, max_concurrent=cfg.max_concurrent_trials)
                scheduler = None
                if cfg.scheduler == "asha":
                    from ray.tune.schedulers import ASHAScheduler
                    scheduler = ASHAScheduler(max_t=cfg.asha_max_t,
                                              grace_period=cfg.asha_grace_period, reduction_factor=cfg.asha_reduction_factor)
                tuner = tune.Tuner(trainable, param_space=space,
                    tune_config=tune.TuneConfig(metric=keys[0] if len(keys) == 1 else None,
                        mode=modes[0] if len(keys) == 1 else None, search_alg=searcher, scheduler=scheduler,
                        num_samples=cfg.num_samples, max_concurrent_trials=cfg.max_concurrent_trials if cfg.search_algorithm == "optuna" else None, reuse_actors=False,
                        time_budget_s=cfg.time_budget_seconds),
                    run_config=tune.RunConfig(name="search", storage_path=str(storage), callbacks=[monitor], verbose=0,
                        failure_config=tune.FailureConfig(max_failures=cfg.max_failures),
                        checkpoint_config=tune.CheckpointConfig(num_to_keep=2)))
            tuner.fit()
            snapshot = SearchSnapshot(ctx.paths.root, ctx.run_dir, ctx.run_id)
            if ctx.should_pause():
                for row in snapshot.data["trials"]:
                    if row["status"] not in {"TERMINATED", "ERROR"}:
                        row["status"] = "PAUSED"
            snapshot.flush()
            progress = sum(snapshot.data["counts"].get(s, 0) for s in ("TERMINATED", "ERROR"))
            # The payload references the Ray experiment state, never pretends to
            # serialize model tensors. Trial restoration follows Ray checkpoints.
            ctx.checkpoint(progress, {"engine": "ray", "experiment": "ray/search"}, tag="search")
            if snapshot.data["counts"].get("ERROR"):
                raise RuntimeError(f"Search ended with {snapshot.data['counts']['ERROR']} failed trial(s); see rexp tune show")
        finally:
            ray.shutdown()
            if short_dir:
                shutil.rmtree(short_dir)
            # Runtime sockets/session symlinks are disposable, not search state.
            # Keep persistent Ray experiment/trial checkpoints in storage above.
            shutil.rmtree(runtime, ignore_errors=True)

    def cleanup(self, ctx):
        pass
