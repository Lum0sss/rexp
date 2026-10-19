"""Exclude concurrent cleanup, evaluation and analysis of the same run."""
from contextlib import contextmanager
import os
import re


@contextmanager
def run_operation_lock(paths, run_id):
    if not re.fullmatch(r"run_[0-9]+", run_id):
        raise ValueError("Invalid run id")
    directory = paths.internal_dir() / "run-locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{run_id}.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.seek(0, 2) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Run storage is busy with cleanup, evaluation or analysis; retry later") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("Run storage is busy with cleanup, evaluation or analysis; retry later") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
