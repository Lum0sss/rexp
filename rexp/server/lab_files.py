"""Run filesystem access to member-owned outputs with that member's OS identity.

The privileged service sends only a fixed operation and a trusted DB record to a
fresh trusted interpreter. Member interpreters never run with service privileges.
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys

_TEXT_SUFFIXES = {
    ".json", ".jsonl", ".yaml", ".yml", ".md", ".txt", ".csv", ".tsv", ".log", ".py", ".cfg", ".ini", ".toml",
}


def required(paths, run):
    from rexp.server.lab import settings
    data = settings(paths)
    return bool(data and data["multi_user"] and run.get("owner_uid") is not None)


def _tail_text(path: Path, lines: int) -> str:
    if not path.is_file() or path.is_symlink():
        return ""
    with path.open(encoding="utf-8", errors="replace") as stream:
        return "".join(deque(stream, maxlen=max(1, int(lines))))


def extract_failure_summary(directory: Path, max_chars: int = 800) -> str:
    """Extract a concise tail diagnostic from runner.err or experiment.log."""
    for name in ("runner.err", "experiment.log"):
        tail = _tail_text(directory / "logs" / name, 25).strip()
        if tail:
            if len(tail) > max_chars:
                tail = "..." + tail[-max_chars:]
            return f"[{name}] {tail}"
    return ""


def _safe_run_path(directory: Path, rel_path: str) -> Path:
    if not rel_path or "\0" in rel_path or "\\" in rel_path:
        raise ValueError("Invalid relative path")
    rel = Path(rel_path)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("Path must be relative inside the run directory")
    root = directory.resolve()
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise PermissionError("Refusing symlink inside run directory")
    resolved = cur.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise PermissionError("Path escapes run directory")
    return resolved


def collect_run_results(directory: Path, run: dict) -> dict:
    """Collect structured evaluation metrics, lightweight analysis summaries, and output file inventory."""
    files: list[dict] = []
    analysis_summaries: dict[str, object] = {}
    inline_budget = 256 * 1024
    inline_used = 0
    root = directory.resolve()

    for category in ("evaluation", "analysis", "artifacts"):
        cat_dir = directory / category
        if not cat_dir.is_dir() or cat_dir.is_symlink():
            continue
        for item in sorted(cat_dir.rglob("*")):
            if item.is_symlink() or not item.is_file():
                continue
            try:
                resolved = item.resolve()
                if not resolved.is_relative_to(root):
                    continue
                rel = resolved.relative_to(root).as_posix()
                size = resolved.stat().st_size
            except OSError:
                continue
            files.append({"path": rel, "category": category, "size": size})
            if (
                category == "analysis"
                and resolved.suffix.lower() in _TEXT_SUFFIXES
                and size <= 65536
                and inline_used + size <= inline_budget
            ):
                try:
                    raw = resolved.read_text(encoding="utf-8", errors="replace")
                    inline_used += size
                    if resolved.suffix.lower() == ".json":
                        try:
                            analysis_summaries[rel] = json.loads(raw)
                        except ValueError:
                            analysis_summaries[rel] = raw
                    else:
                        analysis_summaries[rel] = raw
                except OSError:
                    pass

    eval_data = None
    metrics_file = directory / "evaluation" / "metrics.json"
    if metrics_file.is_file() and not metrics_file.is_symlink():
        try:
            eval_data = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            eval_data = None
    if eval_data is None and run.get("evaluation_results"):
        try:
            eval_data = json.loads(run["evaluation_results"])
        except (TypeError, ValueError):
            eval_data = run.get("evaluation_results")

    return {
        "schema_version": 1,
        "run_id": run["run_id"],
        "status": run["status"],
        "error_message": run.get("error_message"),
        "evaluation_results": eval_data,
        "analysis_summaries": analysis_summaries,
        "files": files,
    }


def read_run_text_file(directory: Path, run: dict, rel_path: str, *, max_bytes: int = 262144) -> dict:
    target = _safe_run_path(directory, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found inside run: {rel_path}")
    limit = max(1024, min(524288, int(max_bytes)))
    size = target.stat().st_size
    with target.open("rb") as stream:
        blob = stream.read(limit + 1)
    truncated = len(blob) > limit
    if truncated:
        blob = blob[:limit]
    if b"\x00" in blob:
        raise ValueError(f"Binary file cannot be previewed as text: {rel_path}")
    return {
        "schema_version": 1,
        "run_id": run["run_id"],
        "path": rel_path,
        "size": size,
        "truncated": truncated,
        "text": blob.decode("utf-8", errors="replace"),
    }


def call(paths, run, operation, **payload):
    import pwd
    user = pwd.getpwuid(run["owner_uid"])
    if os.getuid() != 0 or user.pw_uid == 0:
        raise PermissionError("Member filesystem operations require the Linux node service")
    # Use the service interpreter and trusted package, never a member interpreter.
    package_root = str(Path(__file__).resolve().parents[2])
    script = f"import sys; sys.path.insert(0,{package_root!r}); from rexp.server.lab_files import main; main()"
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        input=json.dumps({"root": str(paths.root), "run": run, "operation": operation, **payload}),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=package_root,
        env={"PATH": "/usr/bin:/bin", "HOME": user.pw_dir, "USER": user.pw_name, "LOGNAME": user.pw_name},
        user=user.pw_uid,
        group=user.pw_gid,
        extra_groups=os.getgrouplist(user.pw_name, user.pw_gid),
        umask=0o077,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        if len(detail) > 400:
            detail = "..." + detail[-400:]
        suffix = f": {detail}" if detail else ""
        raise ValueError(
            f"Member file operation {operation!r} failed (exit {result.returncode}); "
            f"check node package access and run directory permissions{suffix}"
        )
    value = json.loads(result.stdout)
    if not value["ok"]:
        raise ValueError(value["error"])
    return value.get("data")


def main():
    from rexp.core.paths import Paths
    from rexp.core.storage import create_run_dirs, inspect_latest_checkpoint

    value = json.load(sys.stdin)
    paths = Paths(value["root"])
    run = value["run"]
    op = value["operation"]
    directory = paths.run_dir_for(run)
    try:
        if op == "checkpoint":
            result = inspect_latest_checkpoint(directory)
        elif op == "history":
            from rexp.server.run_cleanup import cleanup_history
            result = cleanup_history(directory)
        elif op == "pause":
            from rexp.core.state_store import now_iso
            (directory / "logs" / "pause.request").write_text(now_iso())
            result = None
        elif op == "prepare":
            create_run_dirs(paths, run["project"], run["version"], run["run_id"], owner_name=run.get("owner_name"), run_dir=directory)
            (directory / "logs" / "pause.request").unlink(missing_ok=True)
            result = None
        elif op == "provenance":
            from rexp.core.provenance import write_run_provenance
            write_run_provenance(paths, run, value.get("node"), value.get("env_info"), _delegated=True)
            result = None
        elif op == "clean":
            from rexp.server.run_cleanup import _clean_directory
            result = _clean_directory(paths, run, confirm=value["confirm"])
        elif op == "logs":
            log = directory / "logs" / "experiment.log"
            err_log = directory / "logs" / "runner.err"
            lines = value["lines"]
            text = _tail_text(log, lines)
            err_text = _tail_text(err_log, lines)
            result = {
                "schema_version": 1,
                "run_id": run["run_id"],
                "status": run["status"],
                "path": str(log),
                "exists": log.is_file(),
                "text": text,
                "stderr_text": err_text,
            }
        elif op == "failure_tail":
            result = extract_failure_summary(directory, max_chars=value.get("max_chars", 800))
        elif op == "results":
            result = collect_run_results(directory, run)
        elif op == "read_file":
            result = read_run_text_file(directory, run, value["path"], max_bytes=value.get("max_bytes", 262144))
        elif op == "initialize_search":
            from rexp.core.schemas import ExperimentConfig
            from rexp.server.tuning import initialize_search
            initialize_search(paths, run, ExperimentConfig.from_yaml_text(run["config_snapshot"]), _delegated=True)
            result = None
        elif op == "evaluate":
            from rexp.server.evaluation import _run_evaluations
            result = _run_evaluations(paths, run, value["names"], _delegated=True)
        elif op == "script":
            from rexp.server.script_execution import run_project_script
            result = run_project_script(paths, run, value["category"], value["name"], _delegated=True)
        elif op == "tune_details":
            from rexp.server.tuning import search_details
            result = search_details(paths, run["run_id"], include_trials=value["include_trials"], _records=(run, value["leases"]))
        else:
            raise ValueError("Unknown member file operation")
        print(json.dumps({"ok": True, "data": result}, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
