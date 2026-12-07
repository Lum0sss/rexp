"""Launch project scripts with the interpreter recorded for their run."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from rexp.core.paths import Paths


_SCRIPT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def run_project_script(paths: Paths, run: dict, category: str, name: str, *, _delegated=False) -> object:
    if not _delegated:
        from rexp.server import lab_files
        if lab_files.required(paths,run):
            return lab_files.call(paths,run,'script',category=category,name=name)
    if category not in ("evaluation", "analysis") or not _SCRIPT_NAME.fullmatch(name):
        raise ValueError(f"invalid {category} script name: {name!r}")
    python = run.get("python_executable")
    if not python:
        raise RuntimeError(
            f"run {run['run_id']} has no recorded experiment Python; "
            "run the experiment before evaluating or analyzing it"
        )
    executable = Path(python).expanduser()
    if not executable.is_file():
        raise FileNotFoundError(f"recorded experiment Python is missing: {executable}")

    project_dir = paths.source_dir(run)
    script = project_dir / category / f"{name}.py"
    if not script.is_file():
        raise FileNotFoundError(f"{category} script not found: {script}")
    run_dir = paths.run_dir(run["project"], run["version"], run["run_id"])
    output = run_dir / "metadata" / f".{category}-{uuid4().hex}.json"
    log = run_dir / "logs" / f"{category}-{name}.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)

    from rexp.server.scheduler import runner_import_root

    import_root = runner_import_root(paths, str(Path(__file__).resolve().parents[2]))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(import_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["REXP_PLATFORM_ROOT"] = str(paths.root)
    from rexp.server.lab import execution_options
    execution = {} if _delegated else execution_options(paths, run, env)
    try:
        with log.open("wb") as stream:
            completed = subprocess.run(
                [str(executable), "-m", "rexp.server.script_worker",
                 "evaluate" if category == "evaluation" else "analyze",
                 str(script), str(run_dir), str(output)],
                cwd=project_dir, env=env, stdout=stream, stderr=subprocess.STDOUT,
                check=False, **execution,
            )
        if completed.returncode:
            details = log.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(
                f"{category} '{name}' failed in {executable} (exit {completed.returncode}); "
                f"log: {log}\n{details}"
            )
        if not output.is_file():
            raise RuntimeError(f"{category} '{name}' produced no result in {executable}; log: {log}")
        return json.loads(output.read_text(encoding="utf-8"))
    finally:
        output.unlink(missing_ok=True)
