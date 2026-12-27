"""Build and discovery helpers for `librexp_gpu_gate.so`."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence


DEFAULT_GATE_LIB_PATH = "/usr/local/lib/rexp/librexp_gpu_gate.so"


def gate_source_path() -> Path:
    """Return the path to the bundled `librexp_gpu_gate.c` source file."""
    return Path(__file__).resolve().parent / "c" / "librexp_gpu_gate.c"


def find_gate_library(configured_path: str | Path | None = None) -> Path | None:
    """Locate a prebuilt `librexp_gpu_gate.so` on disk, returning `None` if absent."""
    candidates: list[Path] = []
    env_lib = os.environ.get("REXP_GATE_LIB", "").strip()
    if env_lib:
        candidates.append(Path(env_lib).expanduser())
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    candidates.append(Path(DEFAULT_GATE_LIB_PATH))
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "c" / "librexp_gpu_gate.so")
    candidates.append(pkg_dir / "librexp_gpu_gate.so")

    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def compile_gate_library(
    output_path: str | Path,
    *,
    compiler: str = "gcc",
    extra_flags: Sequence[str] = (),
) -> Path:
    """Compile `librexp_gpu_gate.c` into a shared library with strict warnings."""
    src = gate_source_path()
    if not src.is_file():
        raise FileNotFoundError(f"Gate C source not found: {src}")

    resolved_cc = shutil.which(compiler) or compiler
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    argv = [
        resolved_cc,
        "-shared",
        "-fPIC",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        *[str(f) for f in extra_flags],
        str(src),
        "-o",
        str(out),
        "-ldl",
        "-lpthread",
    ]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"compiler exited with {proc.returncode}").strip()
        raise RuntimeError(f"Failed to compile librexp_gpu_gate.so: {msg}")
    return out
