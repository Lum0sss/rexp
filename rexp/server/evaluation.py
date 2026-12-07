"""Evaluation interface: read run artifacts -> metrics (never modify raw artifacts)."""

from __future__ import annotations

from rexp.core.paths import Paths
from rexp.core.storage import write_json
from rexp.server.script_execution import run_project_script
from rexp.core.run_lock import run_operation_lock


def run_evaluations(paths: Paths, run: dict, names: list[str]) -> dict:
    """Run evaluation/<name>.py scripts from the research project; write metrics.json."""
    with run_operation_lock(paths, run["run_id"]):
        return _run_evaluations(paths, run, names)


def _run_evaluations(paths: Paths, run: dict, names: list[str], *, _delegated=False) -> dict:
    if not _delegated:
        from rexp.server import lab_files
        if lab_files.required(paths,run): return lab_files.call(paths,run,'evaluate',names=names)
    run_dir = paths.run_dir(run["project"], run["version"], run["run_id"])
    merged: dict = {}
    for name in names:
        result = run_project_script(paths, run, "evaluation", name, _delegated=_delegated)
        if not isinstance(result, dict):
            raise TypeError(f"evaluation '{name}' must return a dict, got {type(result).__name__}")
        merged[name] = result
    write_json(run_dir / "evaluation" / "metrics.json", merged)
    return merged
