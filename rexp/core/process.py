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
    if pid <= 0:
        return False
    if os.name == "nt":
        # NEVER call os.kill(pid, 0) on Windows: signal 0 is CTRL_C_EVENT and
        # GenerateConsoleCtrlEvent broadcasts SIGINT to the shared console group!
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.WaitForSingleObject.restype = ctypes.c_uint32
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        # PROCESS_QUERY_LIMITED_INFORMATION (0x1000) | SYNCHRONIZE (0x00100000)
        handle = k32.OpenProcess(0x00101000, 0, pid)
        if handle:
            try:
                return int(k32.WaitForSingleObject(handle, 0)) == 0x00000102
            finally:
                k32.CloseHandle(handle)
        if ctypes.get_last_error() == 5:  # ERROR_ACCESS_DENIED
            q_handle = k32.OpenProcess(0x1000, 0, pid)
            if not q_handle:
                return ctypes.get_last_error() == 5
            try:
                exit_code = ctypes.c_uint32(0)
                if not k32.GetExitCodeProcess(q_handle, ctypes.byref(exit_code)):
                    # Conservatively treat API failure on an opened handle as alive (never falsely dead)
                    return True
                return int(exit_code.value) == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(q_handle)
        return False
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
