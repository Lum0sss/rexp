"""Analysis interface: read artifacts + metrics, write summary/plots."""

from __future__ import annotations

import importlib.util

from rexp.core.paths import Paths


def run_analysis(paths: Paths, run: dict, names: list[str]) -> dict:
    analysis_dir = paths.analysis_dir(run["project"], run["version"])
    run_dir = paths.run_dir(run["project"], run["version"], run["run_id"])
    summary: dict = {}
    for name in names:
        script = analysis_dir / f"{name}.py"
        if not script.exists():
            raise FileNotFoundError(f"analysis script not found: {script}")
        spec = importlib.util.spec_from_file_location(f"rexp_analysis_{run['run_id']}_{name}", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.analyze(run_dir)
        summary[name] = result
    return summary

