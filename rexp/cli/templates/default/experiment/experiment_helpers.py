"""Sibling import and optional scientific subprocess examples.

Do not load models at module scope. Inputs are located relative to __file__;
all outputs (including child logs) must be placed under ctx.run_dir.
"""

from pathlib import Path
import subprocess


def sample_record(sample, experiment):
    return {"sample": sample, "experiment": experiment}


def run_logged_subprocess(command, log_path, *, cwd=None):
    """Retain the full child log and include its final error line on failure.

    Example: run_logged_subprocess(
        [sys.executable, str(Path(__file__).with_name("science.py"))],
        ctx.run_dir / "logs" / "science.log", cwd=ctx.run_dir,
    )
    """
    log_path = Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 8192))
            lines = log.read().decode("utf-8", errors="replace").splitlines()
        summary = next((line.strip() for line in reversed(lines) if line.strip()), "No child output")
        raise RuntimeError(
            f"Scientific subprocess exited {result.returncode}: {summary[:500]}; log: {log_path}"
        )
