"""Process helpers (stdlib + ctypes only; no psutil dependency)."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional


def is_process_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    pid = int(pid)
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if sys.platform.startswith("linux"):
        try:
            # A zombie still has a PID and passes kill(pid, 0), but cannot run.
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            state = stat.rsplit(") ", 1)[-1].split()[0]
            if state in {"Z", "X"}:
                return False
        except FileNotFoundError:
            return False
        except (OSError, IndexError):
            pass
    return True


def is_process_group_alive(pgid: Optional[int]) -> bool:
    """Keep a runner's reservation while the process itself or a child in its group lives."""
    if not pgid:
        return False
    if is_process_alive(pgid):
        return True
    if sys.platform.startswith("linux"):
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text(encoding="utf-8").rsplit(") ", 1)[-1].split()
                if fields[0] not in {"Z", "X"} and int(fields[2]) == int(pgid):
                    return True
            except (OSError, IndexError, ValueError):
                continue
    return False


def kill_process_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30)
    else:
        try:
            # Only signal the whole group when the target leads it. Otherwise
            # a child sharing our process group could kill the caller too.
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
