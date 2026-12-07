"""Clear checkpoint and artifact contents while preserving experiment history."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import uuid
from collections import deque

from rexp.core.process import is_process_group_alive
from rexp.core.run_lock import run_operation_lock
from rexp.core.state_store import StateStore, now_iso

CLEAN_DIRECTORIES = ("checkpoints", "artifacts")


def _plain_path(root: Path, target: Path) -> None:
    """Never traverse links, Windows junctions or a nested mounted directory."""
    relative = target.relative_to(root)
    for item in (root, *(root / Path(*relative.parts[:n]) for n in range(1, len(relative.parts) + 1))):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise ValueError(f"Refusing linked path: {item}")
        if item != root and item.exists() and os.path.ismount(item):
            raise ValueError(f"Refusing mounted path: {item}")


def _measure(root: Path, target: Path) -> dict:
    total = allocated = files = 0
    stack = [target]
    while stack:
        item = stack.pop()
        _plain_path(root, item)
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(info.st_mode):
            stack.extend(item.iterdir())
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
            allocated += getattr(info, "st_blocks", (info.st_size + 511) // 512) * 512
            files += 1
        else:
            raise ValueError(f"Refusing non-regular artifact: {item}")
    return {"path": target.relative_to(root).as_posix(), "exists": target.exists(),
            "bytes": total, "disk_bytes_estimate": allocated, "files": files}


def cleanup_history(directory: Path) -> list[dict]:
    log = directory / "metadata" / "storage-cleanup.jsonl"
    if not log.is_file():
        return []
    records = deque(maxlen=20)
    with log.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if isinstance(record, dict):
                    records.append(record)
            except ValueError:
                continue
    return list(records)


def clean_run(paths, run_id: str, *, confirm: bool = False) -> dict:
    store = StateStore(paths)
    try:
        run = store.get_run(run_id)
    finally:
        store.close()
    if run is None:
        raise FileNotFoundError(f"Run {run_id} not found")
    # Validate stored project/version before constructing any deletion path.
    paths.project_dir(run["project"], run["version"])
    with run_operation_lock(paths, run_id):
        from rexp.server import lab_files
        if lab_files.required(paths,run):
            return lab_files.call(paths,run,'clean',confirm=confirm)
        return _clean_directory(paths,run,confirm=confirm)


def _clean_directory(paths,run,*,confirm=False):
    run_id=run['run_id']
    directory = paths.run_dir(run["project"], run["version"], run_id)
    _plain_path(paths.root, directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Run directory not found: {directory}")
    for name in CLEAN_DIRECTORIES:
        target = directory / name
        _plain_path(directory, target)
        if target.exists() and not target.is_dir():
            raise ValueError(f"Expected a directory: {target}")
    entries = [_measure(directory, directory / name) for name in CLEAN_DIRECTORIES]
    terminal = run["status"] in {"COMPLETED", "FAILED", "CANCELLED"}
    blocked = None if terminal else f"Run is {run['status']}; only COMPLETED/FAILED/CANCELLED runs can be cleaned"
    if terminal and is_process_group_alive(run.get("pid")):
        blocked = "Runner process group is still alive; wait for it to exit before cleaning"
    result = {"schema_version": 1, "run_id": run_id, "run_dir": str(directory),
              "dry_run": not confirm, "eligible": blocked is None, "blocked_reason": blocked,
              "entries": entries, "bytes": sum(e["bytes"] for e in entries),
              "disk_bytes_estimate": sum(e["disk_bytes_estimate"] for e in entries),
              "preserved": ["run record", "research scripts/configs", "metadata", "logs", "evaluation", "analysis", "checkpoints/artifacts directory shells"],
              "warning": "All checkpoint and artifact contents are permanently deleted, including artifact summaries. This run cannot resume from its old checkpoints; analysis/evaluation requiring deleted data cannot be rerun. Actual freed space may differ from the estimate."}
    if not confirm:
        return result
    if blocked:
        raise ValueError(blocked)
    metadata = directory / "metadata"
    _plain_path(directory, metadata)
    metadata.mkdir(exist_ok=True)
    audit = metadata / "storage-cleanup.jsonl"
    _plain_path(directory, audit)
    operation = str(uuid.uuid4())

    def record(state, **extra):
        event = {"operation_id": operation, "at": now_iso(), "state": state,
                 "run_id": run_id, "entries": entries, **extra}
        with audit.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    record("started")
    cleared = []
    try:
        for entry in entries:
            target = directory / entry["path"]
            # Revalidate immediately before deletion; never follow links.
            _measure(directory, target)
            if target.exists() and not target.is_dir():
                raise ValueError(f"Expected a directory: {target}")
            if target.exists():
                for child in target.iterdir():
                    _plain_path(directory, child)
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            cleared.append(entry["path"])
    except (OSError, ValueError) as exc:
        record("failed", cleared_directories=cleared, error=str(exc))
        raise
    record("completed", cleared_directories=cleared)
    return {**result, "cleared_directories": cleared, "audit_log": str(audit)}
