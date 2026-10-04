"""Analysis interface: read artifacts + metrics, write summary/plots."""

from __future__ import annotations

from rexp.core.paths import Paths
from rexp.server.script_execution import run_project_script


def run_analysis(paths: Paths, run: dict, names: list[str]) -> dict:
    summary: dict = {}
    for name in names:
        summary[name] = run_project_script(paths, run, "analysis", name)
    return summary
