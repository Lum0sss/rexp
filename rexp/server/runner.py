"""Generic experiment runner.

Executes research/<project>/<version>/experiment/experiment.py inside the environment
chosen by the scheduler, with checkpoint / graceful pause / resume support.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from datetime import datetime
import sys
import threading
import traceback
from typing import Optional

from rexp.core.paths import Paths
from rexp.core.time_display import display_timezone
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore, now_iso
from rexp.core.states import ExperimentStatus
from rexp.core.storage import latest_checkpoint, save_artifact, save_checkpoint


class PauseRequested(Exception):
    """Raised when a graceful pause is requested and the checkpoint was saved."""


class ExperimentContext:
    """The only API an experiment sees: logger, heartbeat, checkpoint, artifact."""

    def __init__(self, paths: Paths, store: StateStore, run: dict):
        self.paths = paths
        self.store = store
        self.run_id = run["run_id"]
        self.project = run["project"]
        self.version = run["version"]
        self.config = ExperimentConfig.from_yaml_text(run["config_snapshot"])
        self.run_dir = paths.run_dir(self.project, self.version, self.run_id)
        self.logger = self._make_logger()
        self._hb_stop = threading.Event()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

    def _make_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"rexp.run.{self.run_id}")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            from rexp.core.config import load_platform_config
            tz = display_timezone(load_platform_config(self.paths).timezone)
            class LocalFormatter(logging.Formatter):
                def formatTime(self, record, datefmt=None):
                    return datetime.fromtimestamp(record.created, tz).strftime("%Y-%m-%d %H:%M:%S")
            fmt = LocalFormatter("%(asctime)s %(levelname)s %(message)s")
            fh = logging.FileHandler(self.run_dir / "logs" / "experiment.log", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            logger.addHandler(sh)
        return logger

    def heartbeat(self) -> None:
        self.store.update_run(self.run_id, heartbeat_at=now_iso())

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(1.0):
            self.heartbeat()

    def should_pause(self) -> bool:
        return (self.run_dir / "logs" / "pause.request").exists()

    def report_progress(self, progress: float) -> None:
        """Update visible progress without creating a recovery checkpoint."""
        self.store.update_run(self.run_id, progress=progress, heartbeat_at=now_iso())

    def checkpoint(self, progress: float, payload=None, tag: Optional[str] = None) -> dict:
        meta = save_checkpoint(self.run_dir, progress, payload, tag=tag)
        self.store.update_run(
            self.run_id,
            progress=progress,
            checkpoint_meta=json.dumps(meta),
            heartbeat_at=now_iso(),
        )
        if self.should_pause():
            raise PauseRequested()
        return meta

    def artifact(self, name: str, data) -> None:
        save_artifact(self.run_dir, name, data)

    def latest_checkpoint(self) -> Optional[dict]:
        return latest_checkpoint(self.run_dir)

    def close(self) -> None:
        self._hb_stop.set()


def _load_experiment(paths: Paths, run: dict):
    exp_file = (paths.source_dir(run) / "experiment" / "experiment.py").resolve()
    if not exp_file.exists():
        raise FileNotFoundError(f"experiment.py not found at {exp_file}")
    # One runner process executes one experiment. Keep sibling modules available
    # for imports inside setup/run/resume as well as at entry load time. Do not
    # chdir: project inputs use __file__, outputs use ctx.run_dir.
    experiment_dir = str(exp_file.parent)
    if experiment_dir in sys.path:
        sys.path.remove(experiment_dir)
    sys.path.insert(0, experiment_dir)
    spec = importlib.util.spec_from_file_location(f"rexp_experiment_{run['run_id']}", exp_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Experiment"):
        raise RuntimeError("experiment.py must define an Experiment class")
    return module


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="rexp-runner")
    parser.add_argument("--root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    paths = Paths(args.root)
    store = StateStore(paths)
    run = store.get_run(args.run_id)
    if not run:
        print(f"run {args.run_id} not found", file=sys.stderr)
        return 3
    import os
    if os.environ.get('REXP_LAB_WORKER_SOCKET'):
        directory=paths.run_dir(run['project'],run['version'],run['run_id'])
        for descriptor,name in ((1,'runner.out'),(2,'runner.err')):
            fd=os.open(directory/'logs'/name,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            os.dup2(fd,descriptor);os.close(fd)
    ctx = ExperimentContext(paths, store, run)
    experiment = None
    try:
        if ctx.config.tune:
            from rexp.server.tuning import TuneExperiment
            experiment = TuneExperiment(ctx.config, ctx)
        else:
            module = _load_experiment(paths, run)
            experiment = module.Experiment(ctx.config, ctx)
        ckpt = ctx.latest_checkpoint()
        if args.resume:
            if not ckpt:
                raise RuntimeError("resume requested but no valid checkpoint found")
            ctx.logger.info(
                f"Resuming run {args.run_id} from checkpoint progress={ckpt['progress']}"
            )
            experiment.resume(ctx, {"progress": ckpt["progress"], "payload": ckpt["payload"]})
        else:
            ctx.logger.info(f"Starting run {args.run_id} (experiment={ctx.config.name})")
            experiment.setup(ctx)
            experiment.run(ctx)
        if (store.get_run(args.run_id) or {}).get("status") == ExperimentStatus.CANCELLED.value:
            store.update_run(args.run_id, finished_at=now_iso(), exit_code=0)
            ctx.logger.info("Run cancelled before finalization")
            return 0
        if hasattr(experiment, "finalize"):
            experiment.finalize(ctx)
        ctx.heartbeat()
        store.update_run(
            args.run_id,
            status=ExperimentStatus.COMPLETED.value,
            finished_at=now_iso(),
            exit_code=0,
            error_message=None,
        )
        ctx.logger.info("Run completed")
        return 0
    except PauseRequested:
        status = (store.get_run(args.run_id) or {}).get("status", "")
        final = (
            ExperimentStatus.CANCELLED.value
            if status == ExperimentStatus.CANCELLED.value
            else ExperimentStatus.PAUSED.value
        )
        store.update_run(args.run_id, status=final, finished_at=now_iso(), exit_code=0)
        ctx.logger.info("Run paused gracefully")
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        if (store.get_run(args.run_id) or {}).get("status") == ExperimentStatus.CANCELLED.value:
            store.update_run(args.run_id, finished_at=now_iso(), exit_code=0)
            ctx.logger.info("Run cancelled during shutdown: %s", exc)
            return 0
        store.update_run(
            args.run_id,
            status=ExperimentStatus.FAILED.value,
            finished_at=now_iso(),
            error_message=f"{type(exc).__name__}: {exc}",
            exit_code=1,
        )
        ctx.logger.exception("Run failed: %s: %s", type(exc).__name__, exc)
        return 1
    finally:
        if experiment is not None and hasattr(experiment, "cleanup"):
            try:
                experiment.cleanup(ctx)
            except Exception:
                traceback.print_exc(file=sys.stderr)
        ctx.close()
        store.close()


if __name__ == "__main__":
    sys.exit(main())
