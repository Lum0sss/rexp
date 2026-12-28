"""Host memory headroom, WSL2 fuse, and platform eligibility guards."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

_MEMINFO_LINE_RE = re.compile(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*(kB|KB|mB|MB|B)?\s*$")
CAP_SYS_PTRACE_BIT = 19
_DEFAULT_PROC_SELF_STATUS = "/proc/self/status"
_CAP_EFF_RE = re.compile(r"^CapEff:\s*([0-9a-fA-F]+)\s*$")


def has_cap_sys_ptrace(proc_status_path: str | Path = _DEFAULT_PROC_SELF_STATUS) -> bool:
    """Return whether the current process has effective `CAP_SYS_PTRACE` (bit 19).

    On non-Linux platforms, returns `True` unless an explicit custom `proc_status_path`
    file exists (allowing deterministic unit tests against real temp status files on
    Windows/macOS as well as Linux). Fail-safe returns `True` if missing or unparseable.
    """
    p = Path(proc_status_path)
    if sys.platform != "linux" and (
        proc_status_path == _DEFAULT_PROC_SELF_STATUS or p == Path(_DEFAULT_PROC_SELF_STATUS)
    ):
        return True
    if not p.is_file():
        return True
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    for line in text.splitlines():
        m = _CAP_EFF_RE.match(line.strip())
        if m:
            try:
                cap_eff = int(m.group(1), 16)
            except ValueError:
                return True
            return bool(cap_eff & (1 << CAP_SYS_PTRACE_BIT))
    return True


def read_pid_uid_gid(pid: int, *, proc_root: str | Path = "/proc") -> tuple[int, int] | None:
    """Read `(effective_uid, effective_gid)` from `<proc_root>/<pid>/status`."""
    if isinstance(pid, bool):
        return None
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return None
    if pid_int <= 0:
        return None
    status_path = Path(proc_root) / str(pid_int) / "status"
    if not status_path.is_file():
        return None
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    euid: int | None = None
    egid: int | None = None
    for line in text.splitlines():
        if line.startswith("Uid:"):
            parts = line.split(":", 1)[1].split()
            if len(parts) < 2:
                return None
            try:
                val = int(parts[1])
            except ValueError:
                return None
            if val < 0:
                return None
            euid = val
        elif line.startswith("Gid:"):
            parts = line.split(":", 1)[1].split()
            if len(parts) < 2:
                return None
            try:
                val = int(parts[1])
            except ValueError:
                return None
            if val < 0:
                return None
            egid = val
    if euid is None or egid is None:
        return None
    return (euid, egid)


def parse_proc_meminfo(text: str) -> dict[str, int]:
    """Parse Linux `/proc/meminfo` text into MiB integers."""
    raw_kib: dict[str, int] = {}
    for line in (text or "").splitlines():
        m = _MEMINFO_LINE_RE.match(line.strip())
        if not m:
            continue
        key, num_str, unit = m.group(1), m.group(2), (m.group(3) or "kB")
        val = int(num_str)
        low_u = unit.lower()
        if low_u == "kb":
            raw_kib[key] = val
        elif low_u == "mb":
            raw_kib[key] = val * 1024
        else:
            raw_kib[key] = val // 1024

    out: dict[str, int] = {}
    if "MemTotal" in raw_kib:
        out["mem_total_mib"] = raw_kib["MemTotal"] // 1024
    if "MemFree" in raw_kib:
        out["mem_free_mib"] = raw_kib["MemFree"] // 1024
    if "MemAvailable" in raw_kib:
        out["mem_available_mib"] = raw_kib["MemAvailable"] // 1024
    elif "MemFree" in raw_kib:
        # Fallback for very old kernels lacking MemAvailable
        avail_kib = raw_kib["MemFree"] + raw_kib.get("Buffers", 0) + raw_kib.get("Cached", 0)
        out["mem_available_mib"] = avail_kib // 1024
    return out


def read_mem_available_mib(meminfo_path: str | Path = "/proc/meminfo") -> int | None:
    """Read host `MemAvailable` in MiB from `/proc/meminfo` (returns `None` if unavailable)."""
    p = Path(meminfo_path)
    if not p.is_file():
        return None
    try:
        parsed = parse_proc_meminfo(p.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    return parsed.get("mem_available_mib")


def read_proc_cgroup_mem_available_mib(
    pid: int,
    *,
    proc_root: str | Path = "/proc",
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> int | None:
    """Read effective cgroup v2 remaining memory (MiB) for `pid` by walking up to cgroup root.

    Returns `None` when cgroup v2 is unavailable or no finite `memory.max` cap applies.
    """
    if pid <= 0:
        return None
    cg_file = Path(proc_root) / str(int(pid)) / "cgroup"
    if not cg_file.is_file():
        return None
    try:
        lines = cg_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    rel_path: str | None = None
    for line in lines:
        if line.startswith("0::"):
            rel_path = line[3:].strip()
            break
    if rel_path is None:
        return None

    root = Path(cgroup_root)
    if not root.is_dir():
        return None

    parts = [seg for seg in rel_path.strip("/").split("/") if seg and seg != ".."]
    min_avail_bytes: int | None = None
    for depth in range(len(parts), -1, -1):
        cg_dir = root.joinpath(*parts[:depth]) if depth > 0 else root
        max_p = cg_dir / "memory.max"
        cur_p = cg_dir / "memory.current"
        if not (max_p.is_file() and cur_p.is_file()):
            continue
        try:
            raw_max = max_p.read_text(encoding="utf-8", errors="replace").strip()
            if not raw_max or raw_max == "max":
                continue
            lim_bytes = int(raw_max)
            cur_bytes = int(cur_p.read_text(encoding="utf-8", errors="replace").strip())
        except (OSError, ValueError):
            continue
        avail = max(0, lim_bytes - cur_bytes)
        if min_avail_bytes is None or avail < min_avail_bytes:
            min_avail_bytes = avail

    if min_avail_bytes is None:
        return None
    return min_avail_bytes // (1024 * 1024)


def is_wsl2(
    *,
    dxg_path: str | Path = "/dev/dxg",
    proc_version_path: str | Path = "/proc/version",
) -> bool:
    """Detect WSL2 environments where `cuda-checkpoint` is unsupported (hard fuse)."""
    try:
        if Path(dxg_path).exists():
            return True
    except OSError:
        pass
    try:
        pv = Path(proc_version_path)
        if pv.is_file():
            text = pv.read_text(encoding="utf-8", errors="replace").lower()
            if "microsoft" in text or "wsl" in text:
                return True
    except OSError:
        pass
    return False


def check_cuda_checkpoint_binary(bin_path: str | Path) -> tuple[bool, str]:
    """Verify `cuda-checkpoint` binary exists and is executable."""
    raw = str(bin_path or "").strip()
    if not raw:
        return False, "cuda_checkpoint_bin_empty"
    p = Path(raw)
    if p.is_file() and os.access(str(p), os.X_OK):
        return True, str(p)
    found = shutil.which(raw)
    if found and os.access(found, os.X_OK):
        return True, found
    return False, f"cuda_checkpoint_not_executable:{raw}"


def check_memory_headroom(
    required_vram_mib: int,
    *,
    mem_available_mib: int | None = None,
    mem_multiplier: float = 1.5,
    mem_reserve_mib: int = 8192,
    meminfo_path: str | Path = "/proc/meminfo",
) -> dict[str, Any]:
    """Verify host `MemAvailable >= int(mem_multiplier * vram_mib) + mem_reserve_mib`."""
    vram = max(0, int(required_vram_mib))
    mult = max(1.0, float(mem_multiplier))
    reserve = max(0, int(mem_reserve_mib))
    required_mib = int(mult * vram) + reserve

    avail = mem_available_mib if mem_available_mib is not None else read_mem_available_mib(meminfo_path)
    if avail is None:
        return {
            "ok": False,
            "memAvailableMiB": None,
            "requiredMiB": required_mib,
            "requiredVramMiB": vram,
            "memReserveMiB": reserve,
            "memMultiplier": mult,
            "reason": "meminfo_unavailable",
        }
    ok = int(avail) >= required_mib
    return {
        "ok": ok,
        "memAvailableMiB": int(avail),
        "requiredMiB": required_mib,
        "requiredVramMiB": vram,
        "memReserveMiB": reserve,
        "memMultiplier": mult,
        "reason": None if ok else f"insufficient_host_mem({avail}MiB<{required_mib}MiB)",
    }


def check_platform_eligibility(
    *,
    cuda_checkpoint_bin: str | Path,
    gate_lib_path: str | Path,
    dxg_path: str | Path = "/dev/dxg",
    proc_version_path: str | Path = "/proc/version",
) -> dict[str, Any]:
    """Evaluate hard platform fuses (OS, WSL2, cuda-checkpoint binary, gate library)."""
    if sys.platform != "linux":
        return {
            "eligible": False,
            "reason": f"unsupported_platform:{sys.platform}",
            "wsl2": False,
            "cudaCheckpointAvailable": False,
            "gateLibAvailable": False,
        }
    if is_wsl2(dxg_path=dxg_path, proc_version_path=proc_version_path):
        return {
            "eligible": False,
            "reason": "wsl2_unsupported",
            "wsl2": True,
            "cudaCheckpointAvailable": False,
            "gateLibAvailable": False,
        }
    ckpt_ok, ckpt_detail = check_cuda_checkpoint_binary(cuda_checkpoint_bin)
    gate_ok = bool(gate_lib_path and Path(gate_lib_path).is_file())
    reasons: list[str] = []
    if not ckpt_ok:
        reasons.append(ckpt_detail)
    if not gate_ok:
        reasons.append(f"gate_lib_missing:{gate_lib_path}")
    return {
        "eligible": ckpt_ok and gate_ok,
        "reason": "; ".join(reasons) if reasons else None,
        "wsl2": False,
        "cudaCheckpointAvailable": ckpt_ok,
        "gateLibAvailable": gate_ok,
    }
