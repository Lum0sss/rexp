"""Locate Conda even when rexp runs in an unactivated named environment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def find_conda_exe() -> str | None:
    candidates = [os.environ.get("CONDA_EXE"), shutil.which("conda")]
    prefix = Path(sys.prefix)
    roots = [prefix]
    if prefix.parent.name.lower() == "envs":
        roots.append(prefix.parent.parent)
    for root in roots:
        candidates.extend(str(root / relative) for relative in (
            "Scripts/conda.exe", "bin/conda", "condabin/conda.bat", "_conda.exe"))
    return next((item for item in candidates if item and Path(item).is_file()), None)


def conda_info() -> dict:
    executable = find_conda_exe()
    if not executable:
        raise RuntimeError("Conda not found. Set CONDA_EXE to its executable.")
    result = subprocess.run([executable, "info", "--json"], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"Cannot inspect Conda: {result.stderr[-1000:]}")
    return json.loads(result.stdout)


def environment_python(directory: Path) -> Path:
    return directory / ("python.exe" if os.name == "nt" else "bin/python")
