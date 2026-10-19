"""Analysis interface: read artifacts + metrics, write summary/plots."""

from __future__ import annotations

from rexp.core.paths import Paths
from rexp.server.script_execution import run_project_script
from rexp.core.run_lock import run_operation_lock


def run_analysis(paths: Paths, run: dict, names: list[str]) -> dict:
    with run_operation_lock(paths, run["run_id"]):
        return _run_analysis(paths, run, names)


def _run_analysis(paths: Paths, run: dict, names: list[str]) -> dict:
    summary: dict = {}
    for name in names:
        summary[name] = run_project_script(paths, run, "analysis", name)
    return summary
