"""Evaluation interface: read run artifacts -> metrics (never modify raw artifacts)."""

from __future__ import annotations

import importlib.util

from rexp.core.paths import Paths
from rexp.core.storage import write_json


def run_evaluations(paths: Paths, run: dict, names: list[str]) -> dict:
    """Run evaluation/<name>.py scripts from the research project; write metrics.json."""
    eval_dir = paths.evaluation_dir(run["project"], run["version"])
    run_dir = paths.run_dir(run["project"], run["version"], run["run_id"])
    merged: dict = {}
    for name in names:
        script = eval_dir / f"{name}.py"
        if not script.exists():
            raise FileNotFoundError(f"evaluation script not found: {script}")
        spec = importlib.util.spec_from_file_location(f"rexp_eval_{run['run_id']}_{name}", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.evaluate(run_dir)
        if not isinstance(result, dict):
            raise TypeError(f"evaluation '{name}' must return a dict, got {type(result).__name__}")
        merged[name] = result
    write_json(run_dir / "evaluation" / "metrics.json", merged)
    return merged

