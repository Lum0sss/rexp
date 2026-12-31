"""Node-level event-driven GPU borrowing & preemption daemon (`rexp-preemptd`).

Implements:
- Dual Unix domain sockets:
    * `gate.sock` (0666): kernel `SO_PEERCRED`-verified `ACQUIRE <sym>` & `UNSUPPORTED <flag>`
    * `control.sock` (0660): JSON-line control plane for Hub/CLI/Slurm hooks
- SQLite WAL state persistence + startup crash recovery
- Per-GPU `GpuPreemptStateMachine` + `IdleCycleTracker` (lending-side only; NEVER proactive return)
- Exact `SIGCONT -> cuda-checkpoint restore -> unlock -> borr_shm=0` borrower resume order
- NVIDIA `#53` suspend-before-kill invariant & `#66` `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`
- `systemd-run --scope` isolation when available as root, with honest `env-pgid` fallback
"""
from __future__ import annotations

import concurrent.futures
import errno
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import uuid

from rexp.hub.kernel.contracts import (
    _FORBIDDEN_ENV_KEYS,
    _FORBIDDEN_ENV_PREFIXES,
    _SAFE_ENV_KEY_RE,
    is_safe_local_log_path,
    parse_strict_bool,
    parse_strict_int,
    read_local_log_tail,
    validate_job_name,
    validate_log_path,
    validate_workdir,
)
from rexp.hub.store import (
    FORBIDDEN_SYSTEM_SERVER_USERNAMES,
    FORBIDDEN_UIDS,
    MAX_NON_SYSTEM_UID,
    MIN_NON_SYSTEM_UID,
)
from rexp.preempt.gate_build import find_gate_library
from rexp.preempt.guard import (
    check_cuda_checkpoint_binary,
    check_memory_headroom,
    check_platform_eligibility,
    has_cap_sys_ptrace,
    read_mem_available_mib,
    read_pid_uid_gid,
    read_proc_cgroup_mem_available_mib,
)
from rexp.preempt.models import (
    BorrowJobRecord,
    BorrowJobState,
    GpuPreemptState,
    OwnerRecord,
    PreemptConfig,
    PreemptEvent,
    TERMINAL_BORROW_STATES,
)
from rexp.preempt.monitor import IdleCycleTracker, IdleDecision
from rexp.preempt.shm import (
    REXP_STATE_ACTIVE,
    REXP_STATE_FROZEN_BORROWER,
    REXP_STATE_LENT_OWNER,
    create_shm_file,
    read_shm,
    remove_shm,
    write_shm_state,
)
from rexp.preempt.state_machine import GpuPreemptStateMachine

_LOG = logging.getLogger("rexp.preempt.daemon")

_ALLOWED_UNSUP_FLAGS = frozenset({"uvm", "ipc", "p2p", "nccl", "vmm"})
_SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
_MAX_EVENTS_KEPT = 200
_MAX_TERMINAL_BORROW_JOBS = 100
_GATE_MAX_CONCURRENT = 64
_GATE_REJECT_LOG_INTERVAL_S = 5.0
_SAFE_SHM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SLURM_ROOT_CGROUP_PREFIX_RE = re.compile(r"^/(?:system\.slice/slurmstepd[^/]*(?:/|$)|slurm/)")
_SLURM_CGROUP_JOB_RE = re.compile(
    r"^/(?:system\.slice/slurmstepd[^/]*|slurm)(?:/[^/\s]+)*/job_([A-Za-z0-9_.-]+)(?:/|$)"
)
_SLURMSTEPD_CMDLINE_JOB_RE = re.compile(r"^slurmstepd:\s*\[([A-Za-z0-9_+-]+)(?:\.[^\]]+)?\]")
_SCONTROL_PIDINFO_JOB_RE = re.compile(r"\b(?:Slurm\s+)?JobId=([A-Za-z0-9_+-]+)")
_SCONTROL_PIDINFO_CACHE_LOCK = threading.Lock()
_SCONTROL_PIDINFO_CACHE: dict[tuple[int, int], tuple[str | None, float]] = {}
_SCONTROL_PIDINFO_CACHE_MAX = 512
_SCONTROL_PIDINFO_NEG_TTL_S = 8.0
_SHELL_COMMS = frozenset({"sh", "bash", "dash", "zsh", "systemd-run", "setpriv"})


class GpuDisabledError(ValueError):
    """Raised when a pinned borrow submission targets a GPU currently in DISABLED state."""

    def __init__(self, message: str, *, gpu_index: int | None = None, disabled_reason: str | None = None) -> None:
        super().__init__(message)
        self.gpu_index = gpu_index
        self.disabled_reason = disabled_reason or "disabled"
_TRANSIENT_ACCEPT_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "ECONNABORTED", None),
        getattr(errno, "EMFILE", None),
        getattr(errno, "ENFILE", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EINTR", None),
    )
    if e is not None
)


def _is_allowed_borrow_uid(uid: int) -> bool:
    """Return True iff `uid` is a valid non-system Linux UID (1000..4294967294, excluding 65534/4294967295)."""
    return (
        isinstance(uid, int)
        and not isinstance(uid, bool)
        and MIN_NON_SYSTEM_UID <= uid <= MAX_NON_SYSTEM_UID
        and uid not in FORBIDDEN_UIDS
    )


def _extract_slurm_cgroup_paths(text: str) -> list[str]:
    """Extract cgroup paths strictly anchored to root-owned Slurm hierarchies (`/system.slice/slurmstepd*` or `/slurm/`)."""
    paths: list[str] = []
    for raw_line in text.splitlines():
        parts = raw_line.split(":", 2)
        if len(parts) != 3:
            continue
        cg_path = parts[2].strip()
        if not cg_path or not cg_path.startswith("/"):
            continue
        if ".." in cg_path.split("/"):
            continue
        if _SLURM_ROOT_CGROUP_PREFIX_RE.match(cg_path):
            paths.append(cg_path)
    return paths


def _is_slurm_cgroup_text(text: str) -> bool:
    """Return True iff `/proc/<pid>/cgroup` indicates membership in a root-owned Slurm job cgroup."""
    return bool(_extract_slurm_cgroup_paths(text))


def _now_ms() -> int:
    return int(time.time() * 1000)


def _read_proc_stat_parsed(pid: int | None) -> tuple[str, list[str]] | None:
    """Parse `/proc/<pid>/stat` into `(comm, fields_after_rparen)` on Linux."""
    if sys.platform != "linux" or pid is None or pid <= 0:
        return None
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lparen = text.find("(")
    rparen = text.rfind(")")
    if lparen == -1 or rparen == -1 or rparen <= lparen:
        return None
    comm = text[lparen + 1 : rparen]
    fields = text[rparen + 2 :].split()
    if not fields:
        return None
    return comm, fields


def _read_proc_starttime(pid: int | None) -> int | None:
    """Read `/proc/<pid>/stat` field 22 (`starttime` ticks) reliably on Linux."""
    parsed = _read_proc_stat_parsed(pid)
    if parsed is None:
        return None
    _comm, fields = parsed
    if fields[0] == "Z" or len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _read_proc_comm(pid: int | None) -> str:
    parsed = _read_proc_stat_parsed(pid)
    if parsed is None:
        return ""
    return parsed[0]


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    if sys.platform == "win32":
        from rexp.core.process import is_process_alive

        return is_process_alive(int(pid))
    if sys.platform == "linux":
        parsed = _read_proc_stat_parsed(pid)
        if parsed is None:
            return False
        if parsed[1][0] == "Z":
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _pid_matches_starttime(pid: int | None, expected_starttime: int | None) -> bool:
    """Verify `pid` is alive AND (on Linux when expected_starttime is recorded) has not been reused."""
    if not _pid_alive(pid):
        return False
    if expected_starttime is None or sys.platform != "linux":
        return True
    cur = _read_proc_starttime(pid)
    return cur is not None and cur == int(expected_starttime)


def _read_proc_ppid(pid: int) -> int | None:
    if sys.platform != "linux" or pid <= 1:
        return None
    parsed = _read_proc_stat_parsed(pid)
    if parsed is not None and len(parsed[1]) >= 2:
        try:
            return int(parsed[1][1])
        except ValueError:
            pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PPid:"):
                return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None
    return None


def _read_proc_uid(pid: int) -> int | None:
    if sys.platform != "linux" or pid <= 0:
        return None
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Uid:"):
                parts = line.split(":", 1)[1].split()
                if parts:
                    return int(parts[0])
    except (OSError, ValueError):
        return None
    return None


def _read_proc_status_uid_ppid(
    pid: int,
    *,
    proc_root: Path = Path("/proc"),
) -> tuple[int | None, int | None, int | None]:
    """Read `(real_uid, effective_uid, ppid)` from `/proc/<pid>/status`."""
    if pid <= 0:
        return None, None, None
    if proc_root == Path("/proc") and sys.platform != "linux":
        return None, None, None
    ruid: int | None = None
    euid: int | None = None
    ppid: int | None = None
    try:
        text = (proc_root / str(int(pid)) / "status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None, None
    for line in text.splitlines():
        if line.startswith("Uid:"):
            parts = line.split(":", 1)[1].split()
            if len(parts) >= 2:
                try:
                    ruid = int(parts[0])
                    euid = int(parts[1])
                except ValueError:
                    pass
        elif line.startswith("PPid:"):
            try:
                ppid = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        if ruid is not None and euid is not None and ppid is not None:
            break
    return ruid, euid, ppid


def _parse_slurmstepd_job_id_from_pid(pid: int, *, proc_root: Path = Path("/proc")) -> str | None:
    """Return Slurm Job ID iff `pid` is a root (`ruid == 0 and euid == 0`) `slurmstepd` process with `[<job_id>...]` cmdline."""
    if pid <= 0:
        return None
    if proc_root == Path("/proc") and sys.platform != "linux":
        return None
    ruid, euid, _ppid = _read_proc_status_uid_ppid(pid, proc_root=proc_root)
    if ruid != 0 or euid != 0:
        return None
    pdir = proc_root / str(int(pid))
    comm = ""
    try:
        comm = (pdir / "comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    try:
        raw_cmdline = (pdir / "cmdline").read_bytes()
    except OSError:
        return None
    if not raw_cmdline:
        return None
    argv0 = raw_cmdline.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    full_cmd = raw_cmdline.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    if comm != "slurmstepd" and not argv0.startswith("slurmstepd:") and not full_cmd.startswith("slurmstepd:"):
        return None
    for cand in (argv0, full_cmd):
        m = _SLURMSTEPD_CMDLINE_JOB_RE.match(cand)
        if m:
            return m.group(1).strip() or None
    return None


def _resolve_slurm_job_id_via_ancestors(
    pid: int,
    *,
    proc_root: Path = Path("/proc"),
    max_depth: int = 64,
) -> str | None:
    """Walk `/proc/<pid>/status` `PPid` upward to a root `slurmstepd` ancestor and parse `[<job_id>...]`."""
    cur = int(pid)
    seen: set[int] = set()
    for _ in range(max_depth):
        if cur <= 1 or cur in seen:
            break
        seen.add(cur)
        jid = _parse_slurmstepd_job_id_from_pid(cur, proc_root=proc_root)
        if jid:
            return jid
        _ruid, _euid, ppid = _read_proc_status_uid_ppid(cur, proc_root=proc_root)
        if ppid is None or ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return None


def _resolve_slurm_job_id_via_step_cgroup(
    cgroup_text: str,
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> str | None:
    """Resolve Slurm Job ID for a reparented task via root-owned `<step_dir>/slurm/cgroup.procs` root `slurmstepd`."""
    cg_rel = ""
    for line in cgroup_text.splitlines():
        if line.startswith("0::"):
            cg_rel = line[3:].strip()
            break
    if not cg_rel or not cg_rel.startswith("/system.slice/slurmstepd"):
        return None
    if ".." in cg_rel.split("/"):
        return None
    parts = [seg for seg in cg_rel.split("/") if seg and seg not in (".", "..")]
    if len(parts) < 2 or parts[0] != "system.slice" or not parts[1].startswith("slurmstepd"):
        return None
    scope_idx = 1
    for depth in range(len(parts), scope_idx + 1, -1):
        procs_file = cgroup_root.joinpath(*parts[:depth], "slurm", "cgroup.procs")
        try:
            raw = procs_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for tok in raw.splitlines():
            tok = tok.strip()
            if not tok.isdigit():
                continue
            jid = _parse_slurmstepd_job_id_from_pid(int(tok), proc_root=proc_root)
            if jid:
                return jid
    return None


def _read_proc_starttime_at(pid: int | None, *, proc_root: Path = Path("/proc")) -> int | None:
    if pid is None or pid <= 0:
        return None
    if proc_root == Path("/proc"):
        return _read_proc_starttime(pid)
    try:
        text = (proc_root / str(int(pid)) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = text.rfind(")")
    if rparen == -1:
        return None
    fields = text[rparen + 2 :].split()
    if not fields or fields[0] == "Z" or len(fields) <= 19:
        return None
    try:
        return int(fields[19])
    except ValueError:
        return None


def _query_scontrol_pidinfo_job_id(pid: int, *, proc_root: Path = Path("/proc")) -> str | None:
    """Authoritative fallback via `scontrol pidinfo <pid>`, with positive + short-TTL negative cache by `(pid, starttime)`."""
    if pid <= 0:
        return None
    st_ticks = _read_proc_starttime_at(pid, proc_root=proc_root)
    cache_key = (int(pid), st_ticks) if st_ticks is not None else None
    now_mono = time.monotonic()
    if cache_key is not None:
        with _SCONTROL_PIDINFO_CACHE_LOCK:
            cached = _SCONTROL_PIDINFO_CACHE.get(cache_key)
            if cached is not None:
                cached_jid, expires_mono = cached
                if cached_jid is not None:
                    return cached_jid
                if now_mono < expires_mono:
                    return None
                _SCONTROL_PIDINFO_CACHE.pop(cache_key, None)
            stale_same_pid = [k for k in _SCONTROL_PIDINFO_CACHE if k[0] == int(pid) and k[1] != st_ticks]
            for k in stale_same_pid:
                _SCONTROL_PIDINFO_CACHE.pop(k, None)

    job_id: str | None = None
    try:
        proc = subprocess.run(
            ["scontrol", "pidinfo", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            out = f"{proc.stdout or ''}\n{proc.stderr or ''}"
            m = _SCONTROL_PIDINFO_JOB_RE.search(out)
            if m:
                job_id = m.group(1).strip() or None
    except (OSError, subprocess.SubprocessError):
        job_id = None

    if cache_key is not None:
        now_store = time.monotonic()
        entry_val: tuple[str | None, float] = (
            (job_id, float("inf")) if job_id is not None else (None, now_store + _SCONTROL_PIDINFO_NEG_TTL_S)
        )
        with _SCONTROL_PIDINFO_CACHE_LOCK:
            if len(_SCONTROL_PIDINFO_CACHE) >= _SCONTROL_PIDINFO_CACHE_MAX:
                evict_keys = [
                    k
                    for k, (v_jid, v_exp) in list(_SCONTROL_PIDINFO_CACHE.items())
                    if (v_jid is None and v_exp <= now_store)
                    or _read_proc_starttime_at(k[0], proc_root=proc_root) != k[1]
                ]
                for k in evict_keys:
                    _SCONTROL_PIDINFO_CACHE.pop(k, None)
                if len(_SCONTROL_PIDINFO_CACHE) >= _SCONTROL_PIDINFO_CACHE_MAX:
                    _SCONTROL_PIDINFO_CACHE.clear()
            _SCONTROL_PIDINFO_CACHE[cache_key] = entry_val
    return job_id


def _read_proc_slurm_cgroup_job_id(
    pid: int,
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> str | None:
    """Resolve authoritative Slurm Job ID from kernel-enforced root-owned Slurm cgroup membership.

    Supports both legacy `/job_<id>` cgroup paths and Slurm 26.11 opaque cgroup/v2 paths
    (e.g. `0::/system.slice/slurmstepd.scope/sCSXMB43059Z00/step_batch/user/task_0`)
    without ever trusting spoofable `/proc/<pid>/environ` or `/user.slice/...` paths.
    """
    if pid <= 0:
        return None
    if proc_root == Path("/proc") and sys.platform != "linux":
        return None
    try:
        text = (proc_root / str(int(pid)) / "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    slurm_paths = _extract_slurm_cgroup_paths(text)
    if not slurm_paths:
        return None
    for cg_path in slurm_paths:
        m = _SLURM_CGROUP_JOB_RE.match(cg_path)
        if m:
            return m.group(1).strip() or None
    if not any(p.startswith("/system.slice/slurmstepd") for p in slurm_paths):
        return None
    jid = _resolve_slurm_job_id_via_ancestors(pid, proc_root=proc_root)
    if jid:
        return jid
    jid = _resolve_slurm_job_id_via_step_cgroup(text, proc_root=proc_root, cgroup_root=cgroup_root)
    if jid:
        return jid
    return _query_scontrol_pidinfo_job_id(pid, proc_root=proc_root)


def _is_slurm_job_pid(pid: int, *, proc_root: Path = Path("/proc")) -> bool:
    """Return True if `pid` belongs to a root-owned Slurm step/job cgroup (`/proc/<pid>/cgroup`)."""
    if pid <= 0:
        return False
    if proc_root == Path("/proc") and sys.platform != "linux":
        return False
    try:
        text = (proc_root / str(int(pid)) / "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return _is_slurm_cgroup_text(text)


def _parse_external_reason_pid(reason: str | None) -> int | None:
    """Extract integer PID from `external_process:pid=<N>` disabled reasons."""
    text = str(reason or "").strip()
    if not text.startswith("external_process:"):
        return None
    m = re.search(r"pid=(\d+)", text)
    if not m:
        return None
    try:
        val = int(m.group(1))
        return val if val > 0 else None
    except ValueError:
        return None


def _host_has_slurm_cgroup(job_id: str | None = None) -> bool:
    """Return True if the host has an active Slurm cgroup hierarchy (cgroup v2 or v1)."""
    if sys.platform != "linux":
        return False
    for path in (
        "/sys/fs/cgroup/system.slice/slurmstepd.scope",
        "/sys/fs/cgroup/slurm",
        "/sys/fs/cgroup/freezer/slurm",
        "/sys/fs/cgroup/memory/slurm",
        "/sys/fs/cgroup/devices/slurm",
    ):
        if os.path.isdir(path):
            return True
    try:
        sys_slice = Path("/sys/fs/cgroup/system.slice")
        if sys_slice.is_dir():
            for entry in sys_slice.iterdir():
                if entry.name.startswith("slurmstepd") and entry.is_dir():
                    return True
    except OSError:
        pass
    if job_id:
        safe_jid = str(job_id).strip()
        if safe_jid:
            try:
                for base in (Path("/sys/fs/cgroup/system.slice/slurmstepd.scope"), Path("/sys/fs/cgroup/slurm")):
                    if base.is_dir() and any(base.glob(f"**/job_{safe_jid}")):
                        return True
            except OSError:
                pass
    return False


def _select_verified_slurm_job_id(
    cg_jid: str | None,
    env_jid: str | None,
    *,
    host_has_slurm_cgroup: bool,
) -> str | None:
    """Pure decision logic: prefer Slurm cgroup job ID; forbid environ fallback when Slurm cgroups exist."""
    if cg_jid is not None:
        return cg_jid
    if host_has_slurm_cgroup:
        return None
    return env_jid


def _verify_proc_slurm_job_id(pid: int, *, expected_job_id: str | None = None) -> str | None:
    """Verify a process's Slurm job ID via cgroup; refuse `/proc/<pid>/environ` fallback when Slurm cgroups exist."""
    cg_jid = _read_proc_slurm_cgroup_job_id(pid)
    if cg_jid is not None:
        return cg_jid
    has_slurm = _host_has_slurm_cgroup(expected_job_id)
    if has_slurm:
        return None
    env_jid = _read_proc_slurm_job_id(pid)
    return _select_verified_slurm_job_id(None, env_jid, host_has_slurm_cgroup=False)


def _proc_has_gate_loaded(pid: int | None) -> bool:
    """Return True if `librexp_gpu_gate` is mapped in `/proc/<pid>/maps` on Linux."""
    if sys.platform != "linux":
        return True
    if pid is None or pid <= 0:
        return False
    try:
        text = Path(f"/proc/{int(pid)}/maps").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "librexp_gpu_gate" in text


def _read_host_boot_id() -> str:
    """Read Linux `/proc/sys/kernel/random/boot_id` to detect host reboots across restarts."""
    if sys.platform != "linux":
        return ""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_entry_uid(entry: Path) -> int | None:
    try:
        for line in (entry / "status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Uid:"):
                parts = line.split(":", 1)[1].split()
                if parts:
                    return int(parts[0])
    except (OSError, ValueError):
        return None
    return None


def _collect_borrow_env_pids(
    borrow_id: str,
    *,
    expected_uid: int | None = None,
    proc_root: Path = Path("/proc"),
) -> list[int]:
    """Return live non-zombie PIDs carrying `REXP_BORROW_ID=<borrow_id>` in `/proc/<pid>/environ`.

    Excludes any process whose `/proc/<pid>/cgroup` belongs to a Slurm job cgroup (`job_<id>` /
    `slurmstepd`) AND, when `expected_uid` is provided, excludes any process whose real UID != `expected_uid`.
    """
    clean_id = str(borrow_id or "").strip()
    if not clean_id:
        return []
    if proc_root == Path("/proc") and sys.platform != "linux":
        return []
    marker = f"REXP_BORROW_ID={clean_id}".encode("utf-8", errors="ignore")
    found: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return []
    self_pid = os.getpid()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        p = int(entry.name)
        if p <= 0 or p == self_pid:
            continue
        try:
            stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen < 0:
                continue
            fields = stat_txt[rparen + 2 :].split()
            if not fields or fields[0] == "Z":
                continue
            try:
                cg_txt = (entry / "cgroup").read_text(encoding="utf-8", errors="replace")
                if _is_slurm_cgroup_text(cg_txt):
                    continue
            except OSError:
                pass
            if expected_uid is not None:
                proc_uid = _read_entry_uid(entry)
                if proc_uid is None or proc_uid != int(expected_uid):
                    continue
            env_raw = (entry / "environ").read_bytes()
            if marker in env_raw.split(b"\x00"):
                found.append(p)
        except (OSError, ValueError):
            continue
    return sorted(found)


def _pgid_has_borrow_member(pgid: int, borrow_id: str) -> bool:
    """Return True iff at least one live non-Slurm process in `pgid` carries `REXP_BORROW_ID=<borrow_id>`."""
    if sys.platform != "linux" or pgid <= 1 or not borrow_id:
        return False
    marker = f"REXP_BORROW_ID={borrow_id}".encode("utf-8", errors="ignore")
    proc_root = Path("/proc")
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return False
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen < 0:
                continue
            fields = stat_txt[rparen + 2 :].split()
            if len(fields) < 3 or int(fields[2]) != pgid:
                continue
            try:
                cg_txt = (entry / "cgroup").read_text(encoding="utf-8", errors="replace")
                if _is_slurm_cgroup_text(cg_txt):
                    continue
            except OSError:
                pass
            env_raw = (entry / "environ").read_bytes()
            if marker in env_raw.split(b"\x00"):
                return True
        except (OSError, ValueError):
            continue
    return False


def _format_borrow_env_file(env: Mapping[str, str]) -> str:
    """Serialize sanitized borrower env into a POSIX `sh`-sourceable `0600` file (zero secrets in argv)."""
    lines: list[str] = []
    for key, val in env.items():
        if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
            continue
        lines.append(f"{key}={shlex.quote(str(val))}")
    return "\n".join(lines) + ("\n" if lines else "")


def _format_borrow_launch_script(env: Mapping[str, str], command: str) -> str:
    """Build a `0600` POSIX `/bin/sh` launch script containing both env and command.

    Keeping both secrets AND the user command inside the `0600` file means `systemd-run --scope`
    never sees any `$VAR` or secret in `argv`, avoiding both `/proc/<pid>/cmdline` leaks and
    systemd's `--expand-environment` incompatibility across Ubuntu 22.04 (systemd 249) / 24.04+.
    """
    env_block = _format_borrow_env_file(env)
    return (
        "#!/bin/sh\n"
        "set -a\n"
        f"{env_block}"
        "set +a\n"
        f"exec /bin/sh -c {shlex.quote(str(command))}\n"
    )


def _build_systemd_borrow_argv(
    *,
    scope_base: str,
    gpu_index: int,
    command: str,
    env_file: str,
    setpriv_bin: str | None = None,
    uid: int | None = None,
    gid: int | None = None,
) -> list[str]:
    """Build a secret-free, version-portable `systemd-run --scope` argv invoking the `0600` launch script."""
    _ = command  # Embedded in `env_file` launch script so systemd-run never expands or exposes it!
    argv = [
        "systemd-run",
        "--scope",
        f"--unit={scope_base}",
        "-p",
        "DevicePolicy=closed",
        "-p",
        f"DeviceAllow=/dev/nvidia{gpu_index} rwm",
        "-p",
        "DeviceAllow=/dev/nvidiactl rwm",
        "-p",
        "DeviceAllow=/dev/nvidia-uvm rwm",
        "-p",
        "DeviceAllow=/dev/nvidia-uvm-tools rwm",
        "--",
    ]
    if setpriv_bin is not None and uid is not None and gid is not None:
        argv.extend(
            [
                setpriv_bin,
                f"--reuid={int(uid)}",
                f"--regid={int(gid)}",
                "--clear-groups",
                "--no-new-privs",
                "--",
            ]
        )
    argv.extend(["/bin/sh", env_file])
    return argv


def _collect_process_tree_pids(root_pid: int | None, pgid: int | None = None) -> list[int]:
    """Return all live descendant PIDs of `root_pid` and all live members of `pgid` (Linux `/proc`)."""
    if root_pid is None and (pgid is None or pgid <= 0):
        return []
    if sys.platform != "linux":
        return [int(root_pid)] if root_pid and _pid_alive(root_pid) else []

    children_by_ppid: dict[int, list[int]] = {}
    pids_by_pgrp: dict[int, list[int]] = {}
    alive_pids: set[int] = set()

    try:
        proc_entries = os.listdir("/proc")
    except OSError:
        return [int(root_pid)] if root_pid and _pid_alive(root_pid) else []

    for entry in proc_entries:
        if not entry.isdigit():
            continue
        p = int(entry)
        parsed = _read_proc_stat_parsed(p)
        if parsed is None:
            continue
        _comm, fields = parsed
        if len(fields) < 3 or fields[0] == "Z":
            continue
        try:
            ppid = int(fields[1])
            pgrp = int(fields[2])
        except ValueError:
            continue
        alive_pids.add(p)
        children_by_ppid.setdefault(ppid, []).append(p)
        pids_by_pgrp.setdefault(pgrp, []).append(p)

    found: set[int] = set()
    queue: list[int] = []
    if root_pid and root_pid in alive_pids:
        found.add(int(root_pid))
        queue.append(int(root_pid))
    if pgid and pgid > 0:
        for mp in pids_by_pgrp.get(int(pgid), ()):
            if mp not in found:
                found.add(mp)
                queue.append(mp)

    while queue:
        cur = queue.pop()
        for child in children_by_ppid.get(cur, ()):
            if child not in found:
                found.add(child)
                queue.append(child)

    return sorted(found)


def _is_pid_or_descendant(candidate_pid: int, ancestor_pid: int, max_depth: int = 8) -> bool:
    if candidate_pid <= 0 or ancestor_pid <= 0:
        return False
    cur = candidate_pid
    for _ in range(max_depth + 1):
        if cur == ancestor_pid:
            return True
        ppid = _read_proc_ppid(cur)
        if ppid is None or ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return False


def _read_proc_slurm_job_id(pid: int) -> str | None:
    if sys.platform != "linux" or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    for item in raw.split(b"\x00"):
        if item.startswith(b"SLURM_JOB_ID="):
            return item.split(b"=", 1)[1].decode("utf-8", errors="replace").strip()
    return None


def _collect_scope_cgroup_pids(
    pid: int | None,
    scope_unit: str | None,
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> list[int]:
    """Collect all PIDs inside a borrower's dedicated systemd scope cgroup v2 (Linux)."""
    clean_scope = str(scope_unit or "").strip()
    if not clean_scope or pid is None or pid <= 0:
        return []
    if proc_root == Path("/proc") and sys.platform != "linux":
        return []
    try:
        cg_text = (proc_root / str(int(pid)) / "cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    cg_rel = ""
    for line in cg_text.splitlines():
        if line.startswith("0::"):
            cg_rel = line[3:].strip()
            break
    if not cg_rel or clean_scope not in cg_rel.split("/"):
        return []
    procs_file = cgroup_root / cg_rel.lstrip("/") / "cgroup.procs"
    try:
        raw = procs_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[int] = []
    for tok in raw.splitlines():
        tok = tok.strip()
        if tok.isdigit():
            p = int(tok)
            if p > 0:
                out.append(p)
    return sorted(set(out))


def _safe_signal_target(
    pid: int | None,
    pgid: int | None,
    sig: int,
    *,
    expected_starttime: int | None = None,
    extra_pids: Sequence[int] | None = None,
) -> None:
    if expected_starttime is not None and not _pid_matches_starttime(pid, expected_starttime):
        return
    self_pid = os.getpid()
    targets: set[int] = set()
    if pid and pid > 0 and pid != self_pid:
        targets.add(int(pid))
    for ep in extra_pids or ():
        if ep and int(ep) > 0 and int(ep) != self_pid:
            targets.add(int(ep))
    if sys.platform == "win32":
        # Never pass CTRL_C_EVENT (0) or CTRL_BREAK_EVENT (1) to os.kill on Windows:
        # GenerateConsoleCtrlEvent can broadcast interrupt to the shared console group!
        if sig in (0, 1):
            return
        for p in sorted(targets):
            try:
                os.kill(p, sig)
            except OSError:
                pass
        return
    own_pgid: int | None = None
    if hasattr(os, "getpgrp"):
        try:
            own_pgid = os.getpgrp()
        except OSError:
            own_pgid = None
    if pgid and pgid > 1 and pgid != own_pgid and hasattr(os, "killpg"):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            pass
    # Always signal every individual tree/cgroup PID as well so children that called
    # setsid()/setpgid() (separate PGID from job.pgid) are also frozen & resumed.
    for p in sorted(targets):
        try:
            os.kill(p, sig)
        except OSError:
            pass


def sanitize_borrow_env(raw_env: Mapping[str, Any] | None) -> dict[str, str]:
    """Validate user-supplied borrower environment variables, rejecting privileged keys."""
    if not raw_env:
        return {}
    if not isinstance(raw_env, Mapping):
        raise ValueError("env must be a mapping of variable names to strings")
    clean: dict[str, str] = {}
    for k, v in raw_env.items():
        key = str(k).strip()
        if not _SAFE_ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {k!r}")
        upper = key.upper()
        if (
            upper in _FORBIDDEN_ENV_KEYS
            or upper.startswith(_FORBIDDEN_ENV_PREFIXES)
            or upper.startswith("REXP_GATE_")
            or upper == "CUDA_VISIBLE_DEVICES"
        ):
            raise ValueError(f"Forbidden environment variable name: {key!r}")
        val = str(v)
        if "\x00" in val or "\n" in val or "\r" in val:
            raise ValueError(f"Control characters are forbidden in env value for {key!r}")
        clean[key] = val
    return clean


def _is_cuda_not_initialized_error(exc: BaseException) -> bool:
    """Return True when real NVIDIA `cuda-checkpoint --get-state` reports CUDA_ERROR_NOT_INITIALIZED."""
    msg = str(exc).lower()
    return "initialization error" in msg or "not initialized" in msg


class CheckpointExecutor:
    """Thin real-process wrapper around `cuda-checkpoint` (pluggable path for OS CI tests)."""

    def __init__(
        self,
        bin_path: str,
        *,
        lock_timeout_ms: int = 5000,
        drop_to_pid_owner: bool | None = None,
        proc_root: str | Path = "/proc",
    ) -> None:
        self.bin_path = str(bin_path)
        self.lock_timeout_ms = max(500, int(lock_timeout_ms))
        self.proc_root = Path(proc_root)
        if drop_to_pid_owner is None:
            has_ptrace = (
                has_cap_sys_ptrace()
                if str(proc_root) == "/proc"
                else has_cap_sys_ptrace(self.proc_root / "self" / "status")
            )
            self.drop_to_pid_owner = bool(
                hasattr(os, "geteuid") and os.geteuid() == 0 and not has_ptrace
            )
        else:
            self.drop_to_pid_owner = bool(drop_to_pid_owner)

    def is_available(self) -> bool:
        ok, _ = check_cuda_checkpoint_binary(self.bin_path)
        return ok

    def _resolve_run_identity(self, target_pid: int | None) -> dict[str, Any]:
        """Drop container root to target PID's `(euid, egid)` when lacking `CAP_SYS_PTRACE`."""
        if not self.drop_to_pid_owner or target_pid is None:
            return {}
        if not (hasattr(os, "geteuid") and os.geteuid() == 0):
            return {}
        ug = read_pid_uid_gid(target_pid, proc_root=self.proc_root)
        if ug is None or ug[0] <= 0:
            return {}
        return {"user": ug[0], "group": ug[1], "extra_groups": []}

    def _run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 30.0,
        target_pid: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        argv = [self.bin_path, *[str(a) for a in args]]
        run_kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout_s,
            "check": False,
        }
        run_kwargs.update(self._resolve_run_identity(target_pid))
        proc = subprocess.run(argv, **run_kwargs)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            raise RuntimeError(f"cuda-checkpoint {' '.join(args)} failed (rc={proc.returncode}): {err}")
        return proc

    def get_state(self, pid: int) -> str:
        proc = self._run(["--get-state", "--pid", str(pid)], timeout_s=10.0, target_pid=pid)
        return (proc.stdout or "").strip().lower()

    def lock(self, pid: int) -> None:
        self._run(
            ["--action", "lock", "--pid", str(pid), "--timeout", str(self.lock_timeout_ms)],
            timeout_s=max(10.0, self.lock_timeout_ms / 1000.0 + 5.0),
            target_pid=pid,
        )

    def checkpoint(self, pid: int) -> None:
        self._run(["--action", "checkpoint", "--pid", str(pid)], timeout_s=60.0, target_pid=pid)

    def restore(self, pid: int) -> None:
        self._run(["--action", "restore", "--pid", str(pid)], timeout_s=60.0, target_pid=pid)

    def unlock(self, pid: int) -> None:
        self._run(["--action", "unlock", "--pid", str(pid)], timeout_s=15.0, target_pid=pid)

    def suspend(self, pid: int) -> None:
        self.lock(pid)
        try:
            self.checkpoint(pid)
        except Exception:
            try:
                self.unlock(pid)
            except Exception:
                pass
            raise

    def resume(self, pid: int) -> None:
        self.restore(pid)
        self.unlock(pid)


_NVIDIA_SMI_LINUX_FALLBACK_PATHS: tuple[str, ...] = (
    "/usr/bin/nvidia-smi",
    "/opt/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/usr/local/bin/nvidia-smi",
)
_NVIDIA_SMI_WIN_FALLBACK_PATHS: tuple[str, ...] = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)


class GpuProbeBackend:
    """Queries live GPU utilization, VRAM, and compute processes via `nvidia-smi` (or custom probe)."""

    def __init__(
        self,
        probe_bin: str = "nvidia-smi",
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.probe_bin = str(probe_bin or "nvidia-smi")
        self._stop_event = stop_event
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None

    def _resolve_probe_binary(self) -> str | None:
        exe = self.probe_bin
        if Path(exe).is_file():
            return exe
        found = shutil.which(exe)
        if found:
            return found
        base = Path(exe).name.lower()
        if base in ("nvidia-smi", "nvidia-smi.exe"):
            fallbacks = (
                _NVIDIA_SMI_WIN_FALLBACK_PATHS if sys.platform == "win32" else _NVIDIA_SMI_LINUX_FALLBACK_PATHS
            )
            for cand in fallbacks:
                if Path(cand).is_file():
                    return cand
            if sys.platform == "win32":
                found_exe = shutil.which("nvidia-smi.exe")
                if found_exe:
                    return found_exe
        return None

    def _terminate_probe_proc(self, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        if sys.platform == "win32":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    shell=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass

    def cancel(self) -> None:
        """Immediately terminate any in-flight probe subprocess tree (called by `PreemptDaemon.stop()`)."""
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            self._terminate_probe_proc(proc)

    def _run_probe_cmd(self, argv: list[str], *, timeout_s: float = 5.0) -> tuple[int, str]:
        if self._stop_event is not None and self._stop_event.is_set():
            return -1, ""
        proc: subprocess.Popen[str] | None = None
        try:
            popen_kw: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "shell": False,
            }
            if sys.platform == "win32":
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            else:
                popen_kw["start_new_session"] = True
            proc = subprocess.Popen(argv, **popen_kw)
            with self._proc_lock:
                if self._stop_event is not None and self._stop_event.is_set():
                    self._terminate_probe_proc(proc)
                    return -1, ""
                self._active_proc = proc
            stdout, _stderr = proc.communicate(timeout=timeout_s)
            return int(proc.returncode if proc.returncode is not None else -1), stdout or ""
        except (OSError, subprocess.SubprocessError):
            if proc is not None and proc.poll() is None:
                self._terminate_probe_proc(proc)
                try:
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.SubprocessError):
                    pass
            return -1, ""
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def probe(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Return `(gpus, compute_procs, probe_ok)` using standard nvidia-smi CSV queries."""
        if self._stop_event is not None and self._stop_event.is_set():
            return [], [], False
        exe = self._resolve_probe_binary()
        if not exe:
            return [], [], False

        gpus: list[dict[str, Any]] = []
        uuid_to_idx: dict[str, int] = {}
        rc_gpu, out_gpu = self._run_probe_cmd(
            [
                exe,
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,uuid",
                "--format=csv,noheader,nounits",
            ],
            timeout_s=5.0,
        )
        if rc_gpu != 0:
            return [], [], False
        for line in out_gpu.splitlines():
            parts = [c.strip() for c in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
                util = float(parts[1]) if parts[1] not in ("", "N/A", "[N/A]") else 0.0
                mem_used = int(float(parts[2])) if parts[2] not in ("", "N/A", "[N/A]") else 0
                mem_total = int(float(parts[3])) if parts[3] not in ("", "N/A", "[N/A]") else 0
                gpu_uuid = parts[4] if len(parts) >= 5 else f"gpu-{idx}"
            except ValueError:
                continue
            uuid_to_idx[gpu_uuid] = idx
            gpus.append(
                {
                    "index": idx,
                    "util": util,
                    "memUsedMiB": mem_used,
                    "memTotalMiB": mem_total,
                    "uuid": gpu_uuid,
                }
            )

        if self._stop_event is not None and self._stop_event.is_set():
            return [], [], False

        procs: list[dict[str, Any]] = []
        rc_apps, out_apps = self._run_probe_cmd(
            [
                exe,
                "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                "--format=csv,noheader,nounits",
            ],
            timeout_s=5.0,
        )
        if rc_apps != 0:
            return [], [], False
        for line in out_apps.splitlines():
            parts = [c.strip() for c in line.split(",")]
            if len(parts) < 3:
                continue
            gpu_uuid = parts[0]
            gpu_idx = uuid_to_idx.get(gpu_uuid)
            if gpu_idx is None:
                try:
                    gpu_idx = int(gpu_uuid)
                except ValueError:
                    continue
            try:
                pid = int(parts[1])
                used_mem = int(float(parts[2])) if parts[2] not in ("", "N/A", "[N/A]") else 0
            except ValueError:
                continue
            proc_name = parts[3] if len(parts) >= 4 else ""
            procs.append(
                {
                    "gpuIndex": gpu_idx,
                    "pid": pid,
                    "usedMemoryMiB": used_mem,
                    "name": proc_name,
                }
            )

        return gpus, procs, True


class PreemptStateDB:
    """SQLite WAL persistence for owners, borrowable jobs, and audit events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS owners (
                    gpu_index INTEGER PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    uid INTEGER NOT NULL,
                    pid INTEGER,
                    pgid INTEGER,
                    pid_starttime_ticks INTEGER,
                    gpu_count INTEGER NOT NULL DEFAULT 1,
                    lending_eligible INTEGER NOT NULL DEFAULT 1,
                    shm_path TEXT NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 1,
                    lent INTEGER NOT NULL DEFAULT 0,
                    checkpointed INTEGER NOT NULL DEFAULT 0,
                    vram_mib INTEGER NOT NULL DEFAULT 0,
                    unsupported_flags TEXT NOT NULL DEFAULT '[]',
                    registered_at_ms INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS borrow_jobs (
                    borrow_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    node TEXT NOT NULL,
                    gpu_index INTEGER,
                    state TEXT NOT NULL,
                    command TEXT NOT NULL,
                    workdir TEXT NOT NULL DEFAULT '',
                    log_path TEXT NOT NULL DEFAULT '',
                    user TEXT NOT NULL DEFAULT '',
                    auto_requeue INTEGER NOT NULL DEFAULT 1,
                    env_json TEXT NOT NULL DEFAULT '{}',
                    pid INTEGER,
                    pgid INTEGER,
                    pid_starttime_ticks INTEGER,
                    cuda_pids_json TEXT NOT NULL DEFAULT '[]',
                    cuda_pid_starttimes_json TEXT NOT NULL DEFAULT '{}',
                    shm_path TEXT NOT NULL DEFAULT '',
                    scope_unit TEXT NOT NULL DEFAULT '',
                    boot_id TEXT NOT NULL DEFAULT '',
                    freeze_count INTEGER NOT NULL DEFAULT 0,
                    ever_restored INTEGER NOT NULL DEFAULT 0,
                    last_reclaim_ms INTEGER,
                    last_error TEXT,
                    created_at_ms INTEGER NOT NULL DEFAULT 0,
                    started_at_ms INTEGER,
                    updated_at_ms INTEGER NOT NULL DEFAULT 0,
                    finished_at_ms INTEGER
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    node TEXT NOT NULL,
                    gpu_index INTEGER,
                    event TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    duration_ms INTEGER,
                    borrow_id TEXT,
                    owner_job_id TEXT,
                    detail TEXT NOT NULL DEFAULT ''
                );
                """
            )
            self._conn.commit()
            # Schema migrations for existing DBs
            owner_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(owners)").fetchall()}
            if "checkpointed" not in owner_cols:
                self._conn.execute("ALTER TABLE owners ADD COLUMN checkpointed INTEGER NOT NULL DEFAULT 0")
            if "pid_starttime_ticks" not in owner_cols:
                self._conn.execute("ALTER TABLE owners ADD COLUMN pid_starttime_ticks INTEGER")
            if "lending_eligible" not in owner_cols:
                self._conn.execute("ALTER TABLE owners ADD COLUMN lending_eligible INTEGER NOT NULL DEFAULT 1")
            bj_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(borrow_jobs)").fetchall()}
            if "pid_starttime_ticks" not in bj_cols:
                self._conn.execute("ALTER TABLE borrow_jobs ADD COLUMN pid_starttime_ticks INTEGER")
            if "cuda_pids_json" not in bj_cols:
                self._conn.execute("ALTER TABLE borrow_jobs ADD COLUMN cuda_pids_json TEXT NOT NULL DEFAULT '[]'")
            if "cuda_pid_starttimes_json" not in bj_cols:
                self._conn.execute("ALTER TABLE borrow_jobs ADD COLUMN cuda_pid_starttimes_json TEXT NOT NULL DEFAULT '{}'")
            if "scope_unit" not in bj_cols:
                self._conn.execute("ALTER TABLE borrow_jobs ADD COLUMN scope_unit TEXT NOT NULL DEFAULT ''")
            if "boot_id" not in bj_cols:
                self._conn.execute("ALTER TABLE borrow_jobs ADD COLUMN boot_id TEXT NOT NULL DEFAULT ''")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def upsert_owner(self, owner: OwnerRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO owners (
                    gpu_index, job_id, uid, pid, pgid, pid_starttime_ticks, gpu_count, lending_eligible,
                    shm_path, generation, lent, checkpointed, vram_mib, unsupported_flags, registered_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(gpu_index) DO UPDATE SET
                    job_id=excluded.job_id,
                    uid=excluded.uid,
                    pid=excluded.pid,
                    pgid=excluded.pgid,
                    pid_starttime_ticks=excluded.pid_starttime_ticks,
                    gpu_count=excluded.gpu_count,
                    lending_eligible=excluded.lending_eligible,
                    shm_path=excluded.shm_path,
                    generation=excluded.generation,
                    lent=excluded.lent,
                    checkpointed=excluded.checkpointed,
                    vram_mib=excluded.vram_mib,
                    unsupported_flags=excluded.unsupported_flags,
                    registered_at_ms=excluded.registered_at_ms
                """,
                (
                    owner.gpu_index,
                    owner.job_id,
                    owner.uid,
                    owner.pid,
                    owner.pgid,
                    owner.pid_starttime_ticks,
                    owner.gpu_count,
                    1 if owner.lending_eligible else 0,
                    owner.shm_path,
                    owner.generation,
                    1 if owner.lent else 0,
                    1 if owner.checkpointed else 0,
                    owner.vram_mib,
                    json.dumps(sorted(owner.unsupported_flags)),
                    owner.registered_at_ms,
                ),
            )
            self._conn.commit()

    def delete_owner(self, gpu_index: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM owners WHERE gpu_index = ?", (gpu_index,))
            self._conn.commit()

    def load_owners(self) -> list[OwnerRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM owners ORDER BY gpu_index").fetchall()
        out: list[OwnerRecord] = []
        for r in rows:
            try:
                flags = set(json.loads(r["unsupported_flags"] or "[]"))
            except Exception:
                flags = set()
            out.append(
                OwnerRecord(
                    gpu_index=int(r["gpu_index"]),
                    job_id=str(r["job_id"]),
                    uid=int(r["uid"]),
                    pid=int(r["pid"]) if r["pid"] is not None else None,
                    pgid=int(r["pgid"]) if r["pgid"] is not None else None,
                    pid_starttime_ticks=int(r["pid_starttime_ticks"]) if r["pid_starttime_ticks"] is not None else None,
                    gpu_count=int(r["gpu_count"]),
                    lending_eligible=bool(r["lending_eligible"]) if r["lending_eligible"] is not None else True,
                    shm_path=str(r["shm_path"]),
                    generation=int(r["generation"]),
                    lent=bool(r["lent"]),
                    checkpointed=bool(r["checkpointed"]),
                    vram_mib=int(r["vram_mib"]),
                    unsupported_flags=flags,
                    registered_at_ms=int(r["registered_at_ms"]),
                )
            )
        return out

    def upsert_borrow_job(self, job: BorrowJobRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO borrow_jobs (
                    borrow_id, name, node, gpu_index, state, command, workdir, log_path,
                    user, auto_requeue, env_json, pid, pgid, pid_starttime_ticks,
                    cuda_pids_json, cuda_pid_starttimes_json, shm_path, scope_unit, boot_id, freeze_count,
                    ever_restored, last_reclaim_ms, last_error, created_at_ms, started_at_ms,
                    updated_at_ms, finished_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(borrow_id) DO UPDATE SET
                    name=excluded.name,
                    node=excluded.node,
                    gpu_index=excluded.gpu_index,
                    state=excluded.state,
                    command=excluded.command,
                    workdir=excluded.workdir,
                    log_path=excluded.log_path,
                    user=excluded.user,
                    auto_requeue=excluded.auto_requeue,
                    env_json=excluded.env_json,
                    pid=excluded.pid,
                    pgid=excluded.pgid,
                    pid_starttime_ticks=excluded.pid_starttime_ticks,
                    cuda_pids_json=excluded.cuda_pids_json,
                    cuda_pid_starttimes_json=excluded.cuda_pid_starttimes_json,
                    shm_path=excluded.shm_path,
                    scope_unit=excluded.scope_unit,
                    boot_id=excluded.boot_id,
                    freeze_count=excluded.freeze_count,
                    ever_restored=excluded.ever_restored,
                    last_reclaim_ms=excluded.last_reclaim_ms,
                    last_error=excluded.last_error,
                    created_at_ms=excluded.created_at_ms,
                    started_at_ms=excluded.started_at_ms,
                    updated_at_ms=excluded.updated_at_ms,
                    finished_at_ms=excluded.finished_at_ms
                """,
                (
                    job.borrow_id,
                    job.name,
                    job.node,
                    job.gpu_index,
                    job.state.value,
                    job.command,
                    job.workdir,
                    job.log_path,
                    job.user,
                    1 if job.auto_requeue else 0,
                    json.dumps(job.env or {}),
                    job.pid,
                    job.pgid,
                    job.pid_starttime_ticks,
                    json.dumps([int(p) for p in (job.cuda_pids or [])]),
                    json.dumps({str(int(k)): int(v) for k, v in (job.cuda_pid_starttimes or {}).items()}),
                    job.shm_path,
                    job.scope_unit,
                    job.boot_id,
                    job.freeze_count,
                    1 if job.ever_restored else 0,
                    job.last_reclaim_ms,
                    job.last_error,
                    job.created_at_ms,
                    job.started_at_ms,
                    job.updated_at_ms,
                    job.finished_at_ms,
                ),
            )
            self._conn.commit()

    def prune_terminal_borrow_jobs(self, max_keep: int = _MAX_TERMINAL_BORROW_JOBS) -> list[str]:
        """Delete oldest terminal borrow_jobs rows beyond `max_keep` and return deleted IDs."""
        limit = max(1, int(max_keep))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT borrow_id FROM borrow_jobs
                WHERE state IN ('COMPLETED', 'FAILED', 'CANCELLED')
                ORDER BY COALESCE(finished_at_ms, updated_at_ms, created_at_ms) DESC
                LIMIT -1 OFFSET ?
                """,
                (limit,),
            ).fetchall()
            to_del = [str(r["borrow_id"]) for r in rows]
            if to_del:
                placeholders = ",".join("?" for _ in to_del)
                self._conn.execute(f"DELETE FROM borrow_jobs WHERE borrow_id IN ({placeholders})", to_del)
                self._conn.commit()
            return to_del

    def load_borrow_jobs(self) -> list[BorrowJobRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM borrow_jobs ORDER BY created_at_ms ASC").fetchall()
        out: list[BorrowJobRecord] = []
        for r in rows:
            try:
                env_dict = json.loads(r["env_json"] or "{}")
                if not isinstance(env_dict, dict):
                    env_dict = {}
            except Exception:
                env_dict = {}
            try:
                raw_cuda_pids = json.loads(r["cuda_pids_json"] or "[]")
                cuda_pids = [int(p) for p in raw_cuda_pids if isinstance(p, int) and not isinstance(p, bool)]
            except Exception:
                cuda_pids = []
            try:
                raw_sts = json.loads(r["cuda_pid_starttimes_json"] or "{}")
                cuda_sts = {int(k): int(v) for k, v in raw_sts.items()} if isinstance(raw_sts, dict) else {}
            except Exception:
                cuda_sts = {}
            out.append(
                BorrowJobRecord(
                    borrow_id=str(r["borrow_id"]),
                    name=str(r["name"]),
                    node=str(r["node"]),
                    gpu_index=int(r["gpu_index"]) if r["gpu_index"] is not None else None,
                    state=BorrowJobState(str(r["state"])),
                    command=str(r["command"]),
                    workdir=str(r["workdir"] or ""),
                    log_path=str(r["log_path"] or ""),
                    user=str(r["user"] or ""),
                    auto_requeue=bool(r["auto_requeue"]),
                    env={str(k): str(v) for k, v in env_dict.items()},
                    pid=int(r["pid"]) if r["pid"] is not None else None,
                    pgid=int(r["pgid"]) if r["pgid"] is not None else None,
                    pid_starttime_ticks=int(r["pid_starttime_ticks"]) if r["pid_starttime_ticks"] is not None else None,
                    cuda_pids=cuda_pids,
                    cuda_pid_starttimes=cuda_sts,
                    shm_path=str(r["shm_path"] or ""),
                    scope_unit=str(r["scope_unit"] or "") if "scope_unit" in r.keys() else "",
                    boot_id=str(r["boot_id"] or "") if "boot_id" in r.keys() else "",
                    freeze_count=int(r["freeze_count"] or 0),
                    ever_restored=bool(r["ever_restored"]),
                    last_reclaim_ms=int(r["last_reclaim_ms"]) if r["last_reclaim_ms"] is not None else None,
                    last_error=str(r["last_error"]) if r["last_error"] is not None else None,
                    created_at_ms=int(r["created_at_ms"] or 0),
                    started_at_ms=int(r["started_at_ms"]) if r["started_at_ms"] is not None else None,
                    updated_at_ms=int(r["updated_at_ms"] or 0),
                    finished_at_ms=int(r["finished_at_ms"]) if r["finished_at_ms"] is not None else None,
                )
            )
        return out

    def record_event(self, ev: PreemptEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO events (ts, node, gpu_index, event, trigger, duration_ms, borrow_id, owner_job_id, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.ts,
                    ev.node,
                    ev.gpu_index,
                    ev.event,
                    ev.trigger,
                    ev.duration_ms,
                    ev.borrow_id,
                    ev.owner_job_id,
                    ev.detail,
                ),
            )
            self._conn.execute(
                "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT ?)",
                (_MAX_EVENTS_KEPT,),
            )
            self._conn.commit()

    def list_events(self, limit: int = 50) -> list[PreemptEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
        return [
            PreemptEvent(
                ts=int(r["ts"]),
                node=str(r["node"]),
                gpu_index=int(r["gpu_index"]) if r["gpu_index"] is not None else None,
                event=str(r["event"]),
                trigger=str(r["trigger"]),
                duration_ms=int(r["duration_ms"]) if r["duration_ms"] is not None else None,
                borrow_id=str(r["borrow_id"]) if r["borrow_id"] is not None else None,
                owner_job_id=str(r["owner_job_id"]) if r["owner_job_id"] is not None else None,
                detail=str(r["detail"] or ""),
            )
            for r in rows
        ]


def control_request(socket_path: str | Path, payload: Mapping[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Send one JSON-line request to `rexp-preemptd`'s `control.sock` and decode the JSON reply."""
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    sock_str = str(socket_path)
    if not hasattr(socket, "AF_UNIX"):
        if not os.path.exists(sock_str):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), sock_str)
        raise RuntimeError("Unix domain sockets are unavailable on this platform")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(float(timeout_s))
        sock.connect(sock_str)
        raw = (json.dumps(dict(payload), ensure_ascii=False) + "\n").encode("utf-8")
        sock.sendall(raw)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
        line = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError(f"Empty reply from control socket {sock_str}")
        data = json.loads(line)
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected non-object control reply: {data!r}")
        return data


class PreemptDaemon:
    """Per-node event-driven GPU borrowing daemon (`rexp-preemptd`)."""

    def __init__(self, config: PreemptConfig, *, external_confirm_ticks: int | None = None) -> None:
        self.config = config
        self.node_id = config.node_id or socket.gethostname().split(".", 1)[0]
        self.slurm_node = config.slurm_node or self.node_id
        self._stop_event = threading.Event()
        self.checkpoint = CheckpointExecutor(config.cuda_checkpoint_bin, lock_timeout_ms=config.lock_timeout_ms)
        self.gpu_probe = GpuProbeBackend(config.gpu_probe_bin, stop_event=self._stop_event)
        self.db = PreemptStateDB(config.state_db_path)

        self._lock = threading.RLock()
        self._gpu_locks: dict[int, threading.RLock] = {}
        self._machines: dict[int, GpuPreemptStateMachine] = {}
        self._trackers: dict[int, IdleCycleTracker] = {}
        self._last_decisions: dict[int, IdleDecision] = {}
        self._last_reclaim_info: dict[int, tuple[int, str]] = {}
        self._owners: dict[int, OwnerRecord] = {}
        self._borrow_jobs: dict[str, BorrowJobRecord] = {}
        self._active_borrow_by_gpu: dict[int, str] = {}
        self._procs: dict[str, subprocess.Popen[Any]] = {}
        self._log_handles: dict[str, Any] = {}
        self._live_gpus: dict[int, dict[str, Any]] = {}
        self._live_procs: dict[int, list[dict[str, Any]]] = {}
        self._has_probed: bool = False
        self._ext_proc_streak: dict[int, int] = {}
        raw_confirm = (
            external_confirm_ticks
            if external_confirm_ticks is not None
            else getattr(config, "external_confirm_ticks", 2)
        )
        self._external_confirm_ticks: int = max(1, int(raw_confirm))
        self._gate_sem = threading.BoundedSemaphore(_GATE_MAX_CONCURRENT)
        self._last_gate_reject_by_uid: dict[int, float] = {}

        self._gate_sock: socket.socket | None = None
        self._ctrl_sock: socket.socket | None = None
        self._threads: list[threading.Thread] = []
        self._running = False

        self._isolation_mode = self._detect_isolation_mode()
        self._platform_check = check_platform_eligibility(
            cuda_checkpoint_bin=self.config.cuda_checkpoint_bin,
            gate_lib_path=self.config.gate_lib_path,
        )

        # Ensure directories exist
        Path(self.config.runtime_dir).mkdir(parents=True, exist_ok=True)
        self.config.shm_dir.mkdir(parents=True, exist_ok=True)
        Path(self.config.borrow_log_dir).mkdir(parents=True, exist_ok=True)

        # Seed configured GPUs before crash recovery
        for g_idx in self.config.enabled_gpus or []:
            self._ensure_gpu_slot_locked(g_idx)

        self._recover_on_startup()

    def _detect_isolation_mode(self) -> str:
        if (
            self.config.use_systemd_scope
            and sys.platform == "linux"
            and hasattr(os, "geteuid")
            and os.geteuid() == 0
            and shutil.which("systemd-run") is not None
        ):
            return "systemd-cgroup"
        return "env-pgid"

    def _get_gpu_lock(self, gpu_index: int) -> threading.RLock:
        with self._lock:
            lk = self._gpu_locks.get(gpu_index)
            if lk is None:
                lk = threading.RLock()
                self._gpu_locks[gpu_index] = lk
            return lk

    def _ensure_gpu_slot_locked(self, gpu_index: int) -> GpuPreemptStateMachine:
        sm = self._machines.get(gpu_index)
        if sm is None:
            allowed = self.config.is_gpu_allowed(gpu_index)
            init_state = GpuPreemptState.IDLE_FREE if allowed else GpuPreemptState.DISABLED
            sm = GpuPreemptStateMachine(
                gpu_index=gpu_index,
                state=init_state,
                disabled_reason=None if allowed else "excluded_by_config",
            )
            self._machines[gpu_index] = sm
        if gpu_index not in self._trackers:
            self._trackers[gpu_index] = IdleCycleTracker(
                min_idle_s=self.config.min_idle_s,
                idle_util_threshold=self.config.idle_util_threshold,
                swap_amortization_factor=self.config.swap_amortization_factor,
                reclaim_cooldown_s=self.config.reclaim_cooldown_s,
            )
        return sm

    def _record_event(
        self,
        *,
        gpu_index: int | None,
        event: str,
        trigger: str,
        duration_ms: int | None = None,
        borrow_id: str | None = None,
        owner_job_id: str | None = None,
        detail: str = "",
    ) -> PreemptEvent:
        ev = PreemptEvent(
            ts=_now_ms(),
            node=self.node_id,
            gpu_index=gpu_index,
            event=event,
            trigger=trigger,
            duration_ms=duration_ms,
            borrow_id=borrow_id,
            owner_job_id=owner_job_id,
            detail=detail,
        )
        self.db.record_event(ev)
        return ev

    # ------------------------------------------------------------------
    # Startup crash recovery (SQLite WAL + /proc reconciliation)
    # ------------------------------------------------------------------

    def _prune_terminal_jobs_locked(self) -> None:
        deleted = self.db.prune_terminal_borrow_jobs(_MAX_TERMINAL_BORROW_JOBS)
        for bid in deleted:
            self._borrow_jobs.pop(bid, None)

    def _recover_on_startup(self) -> None:
        owners = self.db.load_owners()
        jobs = self.db.load_borrow_jobs()

        for job in jobs:
            self._borrow_jobs[job.borrow_id] = job
            if job.gpu_index is not None:
                self._ensure_gpu_slot_locked(job.gpu_index)

        for owner in owners:
            self._ensure_gpu_slot_locked(owner.gpu_index)
            alive = owner.pid is None or _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks)
            if not alive:
                # Owner step exited while daemon was down; keep Slurm job reservation until epilog RELEASE.
                if owner.shm_path and os.path.isfile(owner.shm_path):
                    try:
                        write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False, owner_pid=0)
                    except OSError:
                        pass
                owner.pid = None
                owner.pgid = None
                owner.pid_starttime_ticks = None
                owner.lent = False
                owner.checkpointed = False
                owner.vram_mib = 0
                self.db.upsert_owner(owner)
            self._owners[owner.gpu_index] = owner
            sm = self._machines[owner.gpu_index]
            if sm.state != GpuPreemptState.DISABLED:
                sm.state = GpuPreemptState.BORROWED_FROM_OWNER if owner.lent else GpuPreemptState.OWNER_ACTIVE

        # Reconcile live vs orphan borrower jobs (verifying starttime ticks against PID reuse)
        now = _now_ms()
        for job in list(self._borrow_jobs.values()):
            if job.state in (BorrowJobState.RUNNING, BorrowJobState.FROZEN):
                if not _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
                    self._terminate_borrower_tree(job)
                    remove_shm(job.shm_path)
                    self._cleanup_borrow_script_locked(job)
                    job.shm_path = ""
                    job.scope_unit = ""
                    job.state = BorrowJobState.FAILED
                    job.pid = None
                    job.pgid = None
                    job.pid_starttime_ticks = None
                    job.cuda_pids = []
                    job.cuda_pid_starttimes = {}
                    job.last_error = "daemon_restart_orphan_gone"
                    job.finished_at_ms = now
                    job.updated_at_ms = now
                    self.db.upsert_borrow_job(job)
                elif job.state == BorrowJobState.RUNNING and job.gpu_index is not None:
                    self._active_borrow_by_gpu[job.gpu_index] = job.borrow_id
                    sm = self._ensure_gpu_slot_locked(job.gpu_index)
                    if sm.state != GpuPreemptState.DISABLED:
                        if job.gpu_index in self._owners:
                            sm.state = GpuPreemptState.BORROWED_FROM_OWNER
                        else:
                            sm.state = GpuPreemptState.BORROWED_FROM_FREE

        # Crash-recovery invariant: never leave an Owner wedged with shm == LENT_OWNER,
        # and NEVER flip owner_shm -> ACTIVE if a checkpointed State B owner fails to restore!
        for gpu_idx, owner in list(self._owners.items()):
            shm_lent = False
            shm_ckpt = False
            if owner.shm_path and os.path.isfile(owner.shm_path):
                try:
                    shm_data = read_shm(owner.shm_path)
                    shm_lent = shm_data["state"] == REXP_STATE_LENT_OWNER
                    shm_ckpt = bool(shm_data.get("checkpointed", 0))
                except Exception:
                    shm_lent = False
            if shm_ckpt and not owner.checkpointed:
                owner.checkpointed = True
            if not (owner.lent or shm_lent):
                continue

            borr_id = self._active_borrow_by_gpu.get(gpu_idx)
            borr = self._borrow_jobs.get(borr_id) if borr_id else None
            if borr is not None and _pid_matches_starttime(borr.pid, borr.pid_starttime_ticks):
                borr_vram = self._borrower_vram_mib(gpu_idx, borr)
                headroom = check_memory_headroom(
                    borr_vram,
                    mem_multiplier=self.config.mem_multiplier,
                    mem_reserve_mib=self.config.mem_reserve_mib,
                    meminfo_path=self.config.meminfo_path,
                )
                frozen_ok = False
                if headroom["ok"] and self.checkpoint.is_available():
                    try:
                        self._freeze_borrower_locked(borr, gpu_idx, trigger="crash_recovery")
                        frozen_ok = True
                    except Exception as exc:
                        _LOG.warning("Crash recovery freeze borrower %s failed: %s", borr.borrow_id, exc)
                        borr.last_error = f"crash_recovery:{exc}"
                if not frozen_ok:
                    if not headroom["ok"]:
                        _LOG.warning(
                            "Crash recovery skipping borrower %s checkpoint due to host memory headroom: %s",
                            borr.borrow_id,
                            headroom.get("reason"),
                        )
                    self._terminate_borrower_locked(borr, suspend_before_kill=headroom["ok"], gpu_index=gpu_idx)
                    borr.state = BorrowJobState.QUEUED if borr.auto_requeue else BorrowJobState.FAILED
                    borr.pid = None
                    borr.pgid = None
                    borr.pid_starttime_ticks = None
                    borr.cuda_pids = []
                    borr.cuda_pid_starttimes = {}
                    if not borr.last_error:
                        borr.last_error = f"crash_recovery:{headroom.get('reason') or 'evicted'}"
                    borr.updated_at_ms = _now_ms()
                    if borr.state == BorrowJobState.FAILED:
                        borr.finished_at_ms = borr.updated_at_ms
                    self.db.upsert_borrow_job(borr)
                self._active_borrow_by_gpu.pop(gpu_idx, None)

            # Check actual driver state if owner.pid is alive and checkpointed wasn't persisted
            if owner.pid and _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks):
                if not owner.checkpointed and self.checkpoint.is_available():
                    try:
                        st = self.checkpoint.get_state(owner.pid)
                        if st in ("checkpointed", "locked"):
                            owner.checkpointed = True
                    except Exception:
                        pass

            restored = self._restore_lent_owner_under_glock(
                gpu_idx,
                owner,
                reason="crash_recovery",
                trigger="startup",
            )
            self._record_event(
                gpu_index=gpu_idx,
                event="CRASH_RECOVERY",
                trigger="startup",
                owner_job_id=owner.job_id,
                detail=(
                    "Recovered lent owner after daemon restart and cleared shm state"
                    if restored
                    else "Daemon restart recovery failed to restore checkpointed owner; kept shm=LENT_OWNER(checkpointed=1)"
                ),
            )
        self._prune_terminal_jobs_locked()

    # ------------------------------------------------------------------
    # Lifecycle & socket servers
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("PreemptDaemon requires Unix domain sockets (Linux/POSIX)")

        self._stop_event.clear()
        self._running = True

        gate_path = self.config.gate_socket_path
        ctrl_path = self.config.control_socket_path
        for p in (gate_path, ctrl_path):
            p.parent.mkdir(parents=True, exist_ok=True)
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        pid_path = ctrl_path.parent / "rexp-preemptd.pid"
        try:
            tmp_pid = ctrl_path.parent / f".rexp-preemptd.pid.{os.getpid()}.tmp"
            tmp_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
            os.replace(str(tmp_pid), str(pid_path))
        except OSError:
            pass

        self._gate_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._gate_sock.bind(str(gate_path))
        os.chmod(str(gate_path), 0o666)
        self._gate_sock.listen(64)
        self._gate_sock.settimeout(0.5)

        self._ctrl_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._ctrl_sock.bind(str(ctrl_path))
        os.chmod(str(ctrl_path), 0o660)
        self._ctrl_sock.listen(32)
        self._ctrl_sock.settimeout(0.5)

        self._threads = [
            threading.Thread(target=self._serve_gate_loop, name="rexp-preempt-gate", daemon=True),
            threading.Thread(target=self._serve_control_loop, name="rexp-preempt-ctrl", daemon=True),
            threading.Thread(target=self._poll_loop, name="rexp-preempt-poll", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if hasattr(self.gpu_probe, "cancel"):
            try:
                self.gpu_probe.cancel()
            except Exception:
                pass
        # Unlink control.sock immediately at the start of stop() so new clients never hit a
        # stale ECONNREFUSED window while shutdown reclaim is running.
        try:
            self.config.control_socket_path.unlink()
        except OSError:
            pass
        for sock in (self._gate_sock, self._ctrl_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._gate_sock = None
        self._ctrl_sock = None
        # Join poll thread cleanly with bounded timeout (15s) BEFORE taking the shutdown reclaim
        # snapshot so shutdown never hangs indefinitely on a stalled poll tick.
        poll_threads: list[threading.Thread] = []
        other_threads: list[threading.Thread] = []
        for t in self._threads:
            if t.name == "rexp-preempt-poll":
                poll_threads.append(t)
            else:
                other_threads.append(t)
        for t in other_threads:
            if t.is_alive():
                t.join(timeout=5.0)
        for t in poll_threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=15.0)
                if t.is_alive():
                    _LOG.warning("Poll thread %s did not exit within 15.0s during stop(); proceeding with shutdown reclaim", t.name)
        self._threads = []
        # Symmetrically reclaim all BORROWED_FROM_OWNER / checkpointed owner GPUs in parallel
        # so borrowers are terminated (respecting #53 suspend-before-kill) and live Slurm owners
        # are restored (shm reset to REXP_STATE_ACTIVE, checkpointed=0) within TimeoutStopSec.
        with self._lock:
            owner_reclaim_gpus = sorted(
                {
                    g_idx
                    for g_idx, sm in self._machines.items()
                    if sm.state == GpuPreemptState.BORROWED_FROM_OWNER
                }
                | {
                    g_idx
                    for g_idx, owner in self._owners.items()
                    if owner.lent or owner.checkpointed
                }
            )

        def _reclaim_one_owner_gpu(g_idx: int) -> None:
            try:
                self.reclaim_gpu(
                    g_idx,
                    reason="daemon_shutdown",
                    trigger="daemon_shutdown",
                    terminate_borrower=True,
                    _gpu_resolved=True,
                )
            except Exception:
                _LOG.exception("Failed to reclaim lent/checkpointed owner on GPU %d during stop()", g_idx)

        if len(owner_reclaim_gpus) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(owner_reclaim_gpus)) as pool:
                futs = [pool.submit(_reclaim_one_owner_gpu, g_idx) for g_idx in owner_reclaim_gpus]
                for fut in futs:
                    fut.result()
        else:
            for g_idx in owner_reclaim_gpus:
                _reclaim_one_owner_gpu(g_idx)

        # Cleanly terminate active BORROWED_FROM_FREE borrowers (respecting #53 suspend-before-kill)
        # so stopping rexp-preemptd NEVER leaves orphaned borrowers colliding with future Slurm jobs.
        with self._lock:
            free_borrowed = [
                (g_idx, self._active_borrow_by_gpu.get(g_idx))
                for g_idx, sm in self._machines.items()
                if sm.state == GpuPreemptState.BORROWED_FROM_FREE and g_idx in self._active_borrow_by_gpu
            ]

        def _cleanup_one_free_gpu(g_idx: int, bid: str | None) -> None:
            if not bid:
                return
            try:
                with self._get_gpu_lock(g_idx):
                    with self._lock:
                        sm = self._machines.get(g_idx)
                        job = self._borrow_jobs.get(bid)
                        still_free = (
                            sm is not None
                            and sm.state == GpuPreemptState.BORROWED_FROM_FREE
                            and self._active_borrow_by_gpu.get(g_idx) == bid
                            and job is not None
                        )
                    if not still_free or job is None:
                        return
                    self._terminate_borrower_locked(job, suspend_before_kill=True, gpu_index=g_idx)
                    now = _now_ms()
                    with self._lock:
                        self._active_borrow_by_gpu.pop(g_idx, None)
                        job.state = BorrowJobState.QUEUED if job.auto_requeue else BorrowJobState.CANCELLED
                        job.pid = None
                        job.pgid = None
                        job.pid_starttime_ticks = None
                        job.cuda_pids = []
                        job.cuda_pid_starttimes = {}
                        job.scope_unit = ""
                        job.last_error = "daemon_shutdown"
                        job.updated_at_ms = now
                        if job.state in TERMINAL_BORROW_STATES:
                            job.finished_at_ms = now
                        self.db.upsert_borrow_job(job)
                        if sm.can_transition(GpuPreemptState.IDLE_FREE):
                            sm.transition(GpuPreemptState.IDLE_FREE, reason="daemon_shutdown")
                        else:
                            sm.state = GpuPreemptState.IDLE_FREE
            except Exception:
                _LOG.exception("Failed to clean up BORROWED_FROM_FREE borrower %s on GPU %d during stop()", bid, g_idx)

        if len(free_borrowed) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(free_borrowed)) as pool:
                futs = [pool.submit(_cleanup_one_free_gpu, g_idx, bid) for g_idx, bid in free_borrowed]
                for fut in futs:
                    fut.result()
        else:
            for g_idx, bid in free_borrowed:
                _cleanup_one_free_gpu(g_idx, bid)

        for fh in list(self._log_handles.values()):
            try:
                fh.close()
            except OSError:
                pass
        self._log_handles.clear()
        for p in (self.config.gate_socket_path, self.config.control_socket_path):
            try:
                p.unlink()
            except OSError:
                pass
        self.db.close()
        pid_path = self.config.control_socket_path.parent / "rexp-preemptd.pid"
        try:
            pid_path.unlink()
        except OSError:
            pass

    def serve_forever(self) -> None:
        self.start()
        prev_handlers: dict[int, Any] = {}

        def _handle_stop(signum: int, _frame: Any) -> None:
            _LOG.info("Received signal %s; stopping rexp-preemptd cleanly", signum)
            self._stop_event.set()

        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGTERM", "SIGINT"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    try:
                        prev_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, _handle_stop)
                    except (OSError, ValueError):
                        pass
        try:
            while not self._stop_event.is_set():
                self._stop_event.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (OSError, ValueError):
                    pass
            self.stop()

    def _serve_gate_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._gate_sock
            if sock is None:
                break
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError as exc:
                if self._stop_event.is_set():
                    break
                if exc.errno in _TRANSIENT_ACCEPT_ERRNOS:
                    _LOG.warning("Transient accept() error on gate.sock (errno=%s): %s; retrying", exc.errno, exc)
                    self._stop_event.wait(0.05)
                    continue
                _LOG.error("Fatal accept() error on gate.sock (errno=%s): %s", exc.errno, exc)
                break
            if not self._gate_sem.acquire(blocking=False):
                try:
                    conn.sendall(b"ERR busy\n")
                except OSError:
                    pass
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            try:
                threading.Thread(
                    target=self._handle_gate_connection,
                    args=(conn,),
                    name="rexp-gate-conn",
                    daemon=True,
                ).start()
            except Exception:
                self._gate_sem.release()
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_gate_connection(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            peer_pid, peer_uid, peer_gid = self._get_peer_cred(conn)
            raw = b""
            while b"\n" not in raw and len(raw) < 1024:
                chunk = conn.recv(512)
                if not chunk:
                    break
                raw += chunk
            line = raw.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            if not line:
                conn.sendall(b"ERR empty\n")
                return
            parts = line.split(None, 1)
            cmd = parts[0].upper()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "ACQUIRE":
                reply = self._handle_gate_acquire(peer_pid, peer_uid, peer_gid, sym=arg)
                conn.sendall((reply + "\n").encode("utf-8"))
            elif cmd == "UNSUPPORTED":
                reply = self._handle_gate_unsupported(peer_pid, peer_uid, peer_gid, flag=arg)
                conn.sendall((reply + "\n").encode("utf-8"))
            else:
                conn.sendall(b"ERR unknown_cmd\n")
        except Exception as exc:
            _LOG.warning("gate.sock handler error: %s", exc)
            try:
                conn.sendall(f"ERR {exc}\n".encode("utf-8"))
            except OSError:
                pass
        finally:
            self._gate_sem.release()
            try:
                conn.close()
            except OSError:
                pass

    @staticmethod
    def _get_peer_cred(conn: socket.socket) -> tuple[int, int, int]:
        if sys.platform == "linux":
            raw = conn.getsockopt(socket.SOL_SOCKET, _SO_PEERCRED, struct.calcsize("3i"))
            pid, uid, gid = struct.unpack("3i", raw)
            return int(pid), int(uid), int(gid)
        return os.getpid(), os.getuid() if hasattr(os, "getuid") else 0, 0

    def _resolve_owner_by_peer(self, peer_pid: int, peer_uid: int) -> OwnerRecord | None:
        """Strictly map kernel-verified `SO_PEERCRED` `(pid, uid)` to its registered OwnerRecord.

        Enforces `peer_uid == owner.uid` on ALL paths, verifies Slurm cgroup `job_<id>` when
        running under Slurm cgroups (blocking forged `SLURM_JOB_ID` env vars), and supports
        sibling/sub-step processes inside the SAME Slurm job.
        """
        with self._lock:
            owners = list(self._owners.values())

        # Pass 1: exact registered PID or descendant with matching UID & valid starttime
        for owner in owners:
            if (
                owner.uid == peer_uid
                and owner.pid is not None
                and _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks)
                and _is_pid_or_descendant(peer_pid, owner.pid)
            ):
                return owner

        # Pass 2: Slurm cgroup `job_<id>` verification (NEVER fall back to environ when host has Slurm cgroups!)
        verified_job_id = _verify_proc_slurm_job_id(peer_pid)
        if not verified_job_id:
            return None

        for owner in owners:
            if owner.uid != peer_uid or owner.job_id != verified_job_id:
                continue
            with self._lock:
                cur = self._owners.get(owner.gpu_index)
                if cur is None or cur.job_id != owner.job_id or cur.uid != peer_uid:
                    continue
                if cur.pid is None or not _pid_matches_starttime(cur.pid, cur.pid_starttime_ticks):
                    cur.pid = peer_pid
                    cur.pid_starttime_ticks = _read_proc_starttime(peer_pid)
                    try:
                        cur.pgid = os.getpgid(peer_pid)
                    except OSError:
                        cur.pgid = peer_pid
                    self.db.upsert_owner(cur)
                # Also matches sibling srun steps inside the SAME verified Slurm job!
                return cur
        return None

    def _handle_gate_acquire(self, peer_pid: int, peer_uid: int, _peer_gid: int, *, sym: str) -> str:
        owner = self._resolve_owner_by_peer(peer_pid, peer_uid)
        if owner is None:
            now_mono = time.monotonic()
            should_log = False
            with self._lock:
                last_t = self._last_gate_reject_by_uid.get(peer_uid, 0.0)
                if now_mono - last_t >= _GATE_REJECT_LOG_INTERVAL_S:
                    self._last_gate_reject_by_uid[peer_uid] = now_mono
                    should_log = True
            if should_log:
                self._record_event(
                    gpu_index=None,
                    event="GATE_REJECTED",
                    trigger="cuda_gate",
                    detail=f"Rejected ACQUIRE({sym}) from unregistered pid={peer_pid} uid={peer_uid}",
                )
            return "ERR unknown_pid"

        res = self.reclaim_gpu(
            owner.gpu_index,
            reason=f"cuda_gate:{sym or 'cuda'}",
            trigger="cuda_gate",
            _gpu_resolved=True,
        )
        if res.get("reclaimed") or (
            res.get("state") == GpuPreemptState.OWNER_ACTIVE.value and not res.get("error")
        ):
            return "OK"
        return "FAILOPEN"

    def _handle_gate_unsupported(self, peer_pid: int, peer_uid: int, _peer_gid: int, *, flag: str) -> str:
        clean_flag = str(flag or "").strip().lower()
        if clean_flag not in _ALLOWED_UNSUP_FLAGS:
            return "ERR invalid_flag"
        owner = self._resolve_owner_by_peer(peer_pid, peer_uid)
        if owner is None:
            return "ERR unknown_pid"
        with self._lock:
            cur = self._owners.get(owner.gpu_index)
            if cur is None:
                return "ERR unknown_pid"
            cur.unsupported_flags.add(clean_flag)
            self.db.upsert_owner(cur)
        self._record_event(
            gpu_index=owner.gpu_index,
            event="UNSUPPORTED_API",
            trigger="cuda_gate",
            owner_job_id=owner.job_id,
            detail=f"Owner pid={peer_pid} invoked unsupported API '{clean_flag}'; State B lending disabled",
        )
        return "OK"

    def _serve_control_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._ctrl_sock
            if sock is None:
                break
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError as exc:
                if self._stop_event.is_set():
                    break
                if exc.errno in _TRANSIENT_ACCEPT_ERRNOS:
                    _LOG.warning("Transient accept() error on control.sock (errno=%s): %s; retrying", exc.errno, exc)
                    self._stop_event.wait(0.05)
                    continue
                _LOG.error("Fatal accept() error on control.sock (errno=%s): %s", exc.errno, exc)
                break
            threading.Thread(
                target=self._handle_control_connection,
                args=(conn,),
                name="rexp-ctrl-conn",
                daemon=True,
            ).start()

    def _handle_control_connection(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(15.0)
            chunks: list[bytes] = []
            total = 0
            while total < 1024 * 1024:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if b"\n" in chunk:
                    break
            raw_line = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            req = json.loads(raw_line) if raw_line else {}
            if not isinstance(req, dict):
                resp: dict[str, Any] = {"ok": False, "error": "Request must be a JSON object"}
            else:
                resp = self.handle_control_payload(req)
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
            except OSError:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def handle_control_payload(self, req: Mapping[str, Any]) -> dict[str, Any]:
        action = str(req.get("action") or "").strip().upper()
        try:
            if action == "PING":
                return {"ok": True, "nodeId": self.node_id, "ts": _now_ms()}
            if action == "STATUS":
                return {"ok": True, "data": self.get_status()}
            if action == "REGISTER_OWNER":
                raw_gpu = req.get("gpu_index", req.get("gpuIndex"))
                if raw_gpu is None:
                    raise ValueError("gpu_index is required")
                gpu_idx = parse_strict_int(raw_gpu, "gpu_index")
                raw_uid = req.get("uid")
                uid_val = (
                    parse_strict_int(raw_uid, "uid")
                    if raw_uid is not None
                    else (os.getuid() if hasattr(os, "getuid") else 0)
                )
                raw_pid = req.get("pid")
                pid_val = parse_strict_int(raw_pid, "pid") if raw_pid is not None else None
                gpu_cnt = parse_strict_int(req.get("gpu_count", req.get("gpuCount", 1)), "gpu_count", default=1)
                nnodes_val = parse_strict_int(req.get("nnodes", 1), "nnodes", default=1)
                res = self.register_owner(
                    job_id=str(req.get("job_id") or req.get("jobId") or "").strip(),
                    gpu_index=gpu_idx,
                    uid=uid_val,
                    pid=pid_val,
                    gpu_count=gpu_cnt,
                    nnodes=nnodes_val,
                    reserved_only=bool(req.get("reserved_only", req.get("reservedOnly", False))),
                    shm_path=req.get("shm_path") or req.get("shmPath"),
                )
                return {"ok": True, "data": res}
            if action == "RECLAIM":
                raw_gpu = req.get("gpu_index", req.get("gpuIndex"))
                if raw_gpu is None:
                    raise ValueError("gpu_index is required")
                gpu_idx = parse_strict_int(raw_gpu, "gpu_index")
                trigger_val = str(req.get("trigger") or "control_api")
                raw_term = (
                    req["terminate_borrower"]
                    if "terminate_borrower" in req
                    else req.get("terminateBorrower")
                )
                term_val = parse_strict_bool(raw_term, "terminate_borrower") if raw_term is not None else None
                res = self.reclaim_gpu(
                    gpu_idx,
                    reason=str(req.get("reason") or "control_reclaim"),
                    trigger=trigger_val,
                    terminate_borrower=term_val,
                )
                return {"ok": True, "data": res}
            if action == "PROLOG_CLAIM":
                job_id = str(req.get("job_id") or req.get("jobId") or "").strip()
                raw_gpus = req.get("gpu_indices", req.get("gpuIndices"))
                if raw_gpus is None:
                    single_gpu = req.get("gpu_index", req.get("gpuIndex"))
                    if single_gpu is None:
                        raise ValueError("gpu_indices or gpu_index is required")
                    raw_gpus = [single_gpu]
                if not isinstance(raw_gpus, (list, tuple)) or not raw_gpus:
                    raise ValueError("gpu_indices must be a non-empty list")
                gpu_indices = [parse_strict_int(g, "gpu_indices") for g in raw_gpus]
                raw_uid = req.get("uid")
                uid_val = (
                    parse_strict_int(raw_uid, "uid")
                    if raw_uid is not None
                    else (os.getuid() if hasattr(os, "getuid") else 0)
                )
                raw_gpu_cnt = req.get("gpu_count", req.get("gpuCount"))
                gpu_cnt = (
                    parse_strict_int(raw_gpu_cnt, "gpu_count")
                    if raw_gpu_cnt is not None
                    else len(gpu_indices)
                )
                nnodes_val = parse_strict_int(req.get("nnodes", 1), "nnodes", default=1)
                res = self.prolog_claim(
                    job_id=job_id,
                    gpu_indices=gpu_indices,
                    uid=uid_val,
                    gpu_count=gpu_cnt,
                    nnodes=nnodes_val,
                    reserved_only=bool(req.get("reserved_only", req.get("reservedOnly", False))),
                    reason=str(req.get("reason") or f"slurm_prolog:job_{job_id}"),
                    trigger=str(req.get("trigger") or "slurm_prolog"),
                )
                return {"ok": True, "data": res}
            if action == "RELEASE_BY_JOB_ID":
                job_id = str(req.get("job_id") or req.get("jobId") or "").strip()
                if not job_id:
                    raise ValueError("job_id is required")
                trigger_val = str(req.get("trigger") or "slurm_epilog")
                res = self.release_owner_by_job_id(job_id, trigger=trigger_val)
                return {"ok": True, "data": res}
            if action == "RELEASE":
                raw_gpu = req.get("gpu_index", req.get("gpuIndex"))
                if raw_gpu is None:
                    raise ValueError("gpu_index is required")
                gpu_idx = parse_strict_int(raw_gpu, "gpu_index")
                trigger_val = str(req.get("trigger") or "control_api")
                res = self.release_owner(
                    gpu_idx,
                    job_id=req.get("job_id") or req.get("jobId"),
                    trigger=trigger_val,
                )
                return {"ok": True, "data": res}
            if action == "SUBMIT_BORROW":
                res = self.submit_borrow(req)
                return {"ok": True, "data": res}
            if action == "CANCEL_BORROW":
                bid = str(req.get("borrow_id") or req.get("borrowId") or "").strip()
                res = self.cancel_borrow(bid)
                return {"ok": True, "data": res}
            if action == "BORROW_LOGS":
                bid = str(req.get("borrow_id") or req.get("borrowId") or "").strip()
                lines = parse_strict_int(req.get("lines"), "lines", default=200)
                res = self.get_borrow_logs(bid, lines=lines)
                return {"ok": True, "data": res}
            if action == "TICK":
                self.poll_once()
                return {"ok": True, "data": self.get_status()}
            return {"ok": False, "error": f"Unknown control action: {action!r}"}
        except KeyError as exc:
            return {"ok": False, "error": str(exc), "code": "NOT_FOUND"}
        except PermissionError as exc:
            return {"ok": False, "error": str(exc), "code": "FORBIDDEN"}
        except GpuDisabledError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "code": "GPU_DISABLED",
                "disabledReason": exc.disabled_reason,
                "gpuIndex": exc.gpu_index,
            }
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "code": "INVALID_ARGS"}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "code": "INTERNAL_ERROR"}

    # ------------------------------------------------------------------
    # Owner registration, release, safe restore & reclaim
    # ------------------------------------------------------------------

    def _validate_owner_shm_path(self, shm_path: str) -> str:
        """Strictly validate a caller-supplied shm_path stays inside `self.config.shm_dir` with no symlinks."""
        raw = str(shm_path or "").strip()
        if not raw or "\x00" in raw or "\n" in raw or "\r" in raw:
            raise PermissionError("Invalid shm_path")
        cand = Path(raw)
        if not _SAFE_SHM_NAME_RE.fullmatch(cand.name):
            raise PermissionError(f"Unsafe shm filename: {cand.name!r}")
        if cand.is_symlink():
            raise PermissionError(f"Symlink shm_path is forbidden: {raw}")
        shm_root = self.config.shm_dir.resolve()
        try:
            parent_resolved = cand.parent.resolve()
        except OSError as exc:
            raise PermissionError(f"Cannot resolve shm_path parent: {raw}") from exc
        if parent_resolved != shm_root:
            raise PermissionError(f"shm_path must reside directly inside {shm_root}: {raw}")
        return str(parent_resolved / cand.name)

    def _restore_lent_owner_under_glock(
        self,
        gpu_index: int,
        owner: OwnerRecord,
        *,
        reason: str,
        trigger: str,
    ) -> bool:
        """Restore a lent Owner under `glock` (NEVER holding `self._lock` during `checkpoint.*`).

        CRITICAL INVARIANT: If `owner.checkpointed` is True and `cuda-checkpoint` restore fails
        (driver state is NOT `"running"`), NEVER flip `owner.shm` to `ACTIVE` (which would cause
        NVIDIA `#59` SIGSEGV) and NEVER leave the GPU wedged permanently in `RECLAIMING`.
        """
        if not owner.checkpointed:
            if owner.shm_path and os.path.isfile(owner.shm_path):
                try:
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                except OSError:
                    pass
            with self._lock:
                owner.lent = False
                owner.checkpointed = False
                self.db.upsert_owner(owner)
                self._last_decisions.pop(gpu_index, None)
                sm = self._ensure_gpu_slot_locked(gpu_index)
                if sm.state != GpuPreemptState.DISABLED:
                    if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"reclaimed:{reason}")
                    else:
                        sm.state = GpuPreemptState.OWNER_ACTIVE
            self._trackers[gpu_index].record_reclaim(time.monotonic())
            return True

        # Checkpointed State B owner: verify PID liveness & starttime before restoring
        if not owner.pid or not _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks):
            # Owner step exited while lent — reset shm to ACTIVE and keep GPU reserved in OWNER_ACTIVE until RELEASE.
            if owner.shm_path and os.path.isfile(owner.shm_path):
                try:
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False, owner_pid=0)
                except OSError:
                    pass
            with self._lock:
                owner.pid = None
                owner.pgid = None
                owner.pid_starttime_ticks = None
                owner.lent = False
                owner.checkpointed = False
                owner.vram_mib = 0
                self._trackers[gpu_index].reset(owner_pid=None)
                self._last_decisions.pop(gpu_index, None)
                sm = self._ensure_gpu_slot_locked(gpu_index)
                if sm.state != GpuPreemptState.DISABLED:
                    if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"owner_step_exited:{reason}")
                    else:
                        sm.state = GpuPreemptState.OWNER_ACTIVE
                self.db.upsert_owner(owner)
            self._trackers[gpu_index].record_reclaim(time.monotonic())
            return True

        restored_ok = False
        restore_err = ""
        try:
            if not self.checkpoint.is_available():
                raise RuntimeError("cuda-checkpoint binary unavailable")
            self.checkpoint.resume(owner.pid)
            restored_ok = True
        except Exception as exc:
            restore_err = str(exc)
            _LOG.error("Failed to restore checkpointed owner pid=%s on GPU %d: %s", owner.pid, gpu_index, exc)
            try:
                if self.checkpoint.is_available():
                    ck_st = self.checkpoint.get_state(owner.pid)
                    if ck_st == "running":
                        restored_ok = True
                    elif ck_st == "locked":
                        self.checkpoint.unlock(owner.pid)
                        if self.checkpoint.get_state(owner.pid) == "running":
                            restored_ok = True
            except Exception as exc2:
                restore_err = f"{restore_err}; state_probe={exc2}"

        if restored_ok:
            if owner.shm_path and os.path.isfile(owner.shm_path):
                try:
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                except OSError:
                    pass
            with self._lock:
                owner.lent = False
                owner.checkpointed = False
                self.db.upsert_owner(owner)
                self._last_decisions.pop(gpu_index, None)
                sm = self._ensure_gpu_slot_locked(gpu_index)
                if sm.state != GpuPreemptState.DISABLED:
                    if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"reclaimed:{reason}")
                    else:
                        sm.state = GpuPreemptState.OWNER_ACTIVE
            self._trackers[gpu_index].record_reclaim(time.monotonic())
            return True

        # Restore TRULY failed while driver remains checkpointed:
        # keep shm = LENT_OWNER + checkpointed = 1, and reset RECLAIMING -> BORROWED_FROM_OWNER
        # so subsequent ACQUIRE retries can re-attempt restore cleanly without wedging.
        if owner.shm_path and os.path.isfile(owner.shm_path):
            try:
                write_shm_state(owner.shm_path, REXP_STATE_LENT_OWNER, checkpointed=True)
            except OSError:
                pass
        with self._lock:
            owner.lent = True
            owner.checkpointed = True
            self.db.upsert_owner(owner)
            sm = self._ensure_gpu_slot_locked(gpu_index)
            if sm.state == GpuPreemptState.RECLAIMING:
                if sm.can_transition(GpuPreemptState.BORROWED_FROM_OWNER):
                    sm.transition(GpuPreemptState.BORROWED_FROM_OWNER, reason="owner_restore_failed")
                else:
                    sm.state = GpuPreemptState.BORROWED_FROM_OWNER
        self._record_event(
            gpu_index=gpu_index,
            event="OWNER_RESTORE_FAILED",
            trigger=trigger,
            owner_job_id=owner.job_id,
            detail=f"Owner pid={owner.pid} restore failed; kept shm=LENT_OWNER(checkpointed=1): {restore_err}",
        )
        return False

    def _resolve_target_gpu(self, gpu_index: int, *, trigger: str, is_physical: bool = False) -> int:
        """Translate a Slurm GPU index into its physical GPU slot without double-translating."""
        raw = int(gpu_index)
        if is_physical or not self.config.slurm_to_physical_gpu:
            return raw
        if str(trigger or "").startswith("slurm"):
            return self.config.resolve_physical_gpu(raw)
        if raw in self.config.slurm_to_physical_gpu:
            mapped = self.config.resolve_physical_gpu(raw)
            if mapped != raw:
                with self._lock:
                    is_known_physical = (
                        raw in self._machines
                        or raw in self._owners
                        or raw in self._live_gpus
                        or raw in self.config.slurm_to_physical_gpu.values()
                        or (self.config.enabled_gpus is not None and raw in self.config.enabled_gpus)
                    )
                if not is_known_physical:
                    return mapped
        return raw

    def _has_live_external_gpu_procs(
        self,
        gpu_index: int,
        *,
        extra_managed_pids: Sequence[int] | set[int] = (),
    ) -> bool:
        """Inspect both `disabled_reason` PID and all live GPU processes outside `self._lock`."""
        with self._lock:
            sm = self._machines.get(gpu_index)
            disabled_reason = sm.disabled_reason if sm is not None else None
            owner = self._owners.get(gpu_index)
            owner_pid = owner.pid if owner is not None else None
            owner_pgid = owner.pgid if owner is not None else None
            active_bid = self._active_borrow_by_gpu.get(gpu_index)
            active_borr = self._borrow_jobs.get(active_bid) if active_bid else None
            frozen_on_gpu = [
                j
                for j in self._borrow_jobs.values()
                if j.state == BorrowJobState.FROZEN and j.gpu_index == gpu_index
            ]
            live_proc_pids = [
                int(p.get("pid") or 0)
                for p in self._live_procs.get(gpu_index, [])
                if int(p.get("pid") or 0) > 0
            ]

        managed_pids: set[int] = set()
        for ep in extra_managed_pids:
            if ep is not None and not isinstance(ep, bool) and int(ep) > 0:
                ep_int = int(ep)
                managed_pids.add(ep_int)
                managed_pids.update(_collect_process_tree_pids(ep_int, None))
        if owner_pid:
            managed_pids.add(int(owner_pid))
            managed_pids.update(_collect_process_tree_pids(owner_pid, owner_pgid))
        if active_borr is not None and active_borr.pid:
            managed_pids.update(self._borrower_tree_pids(active_borr))
            managed_pids.add(int(active_borr.pid))
        for fjob in frozen_on_gpu:
            if fjob.pid:
                managed_pids.add(int(fjob.pid))
            for cpid in fjob.cuda_pids:
                managed_pids.add(int(cpid))

        candidate_pids: list[int] = []
        reason_pid = _parse_external_reason_pid(disabled_reason)
        if reason_pid is not None and reason_pid > 0:
            candidate_pids.append(reason_pid)
        for lpid in live_proc_pids:
            if lpid not in candidate_pids:
                candidate_pids.append(lpid)

        for cand_pid in candidate_pids:
            if cand_pid in managed_pids:
                continue
            if any(_is_pid_or_descendant(cand_pid, mp) for mp in managed_pids):
                continue
            if not _pid_alive(cand_pid):
                continue
            if _is_slurm_job_pid(cand_pid):
                continue
            return True
        return False

    def _maybe_recover_external_disabled_for_owner(
        self,
        phys_gpu: int,
        *,
        job_id: str,
        extra_managed_pids: Sequence[int] | set[int] = (),
    ) -> str:
        """Auto-recover transient `external_process:` DISABLED on allowed GPUs iff zero live external PIDs remain."""
        with self._lock:
            sm = self._ensure_gpu_slot_locked(phys_gpu)
            need_check = (
                sm.state == GpuPreemptState.DISABLED
                and self.config.is_gpu_allowed(phys_gpu)
                and (sm.disabled_reason or "").startswith("external_process:")
            )
            cur_state = sm.state.value
        if not need_check:
            return cur_state
        has_live_ext = self._has_live_external_gpu_procs(
            phys_gpu,
            extra_managed_pids=extra_managed_pids,
        )
        with self._lock:
            sm = self._ensure_gpu_slot_locked(phys_gpu)
            if (
                not has_live_ext
                and sm.state == GpuPreemptState.DISABLED
                and self.config.is_gpu_allowed(phys_gpu)
                and (sm.disabled_reason or "").startswith("external_process:")
            ):
                sm.transition(
                    GpuPreemptState.IDLE_FREE,
                    reason="external_process_cleared_on_owner_register",
                )
                sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"register_owner:{job_id}")
            return sm.state.value

    def register_owner(
        self,
        *,
        job_id: str,
        gpu_index: int,
        uid: int,
        pid: int | None = None,
        gpu_count: int = 1,
        nnodes: int = 1,
        reserved_only: bool = False,
        shm_path: str | None = None,
    ) -> dict[str, Any]:
        if not job_id:
            raise ValueError("job_id is required")
        if gpu_index < 0 or gpu_index > 128:
            raise ValueError(f"Invalid gpu_index: {gpu_index}")

        raw_gpu_index = int(gpu_index)
        phys_gpu = self.config.resolve_physical_gpu(raw_gpu_index)
        eff_gpu_count = max(1, int(gpu_count))
        eff_nnodes = max(1, int(nnodes))
        is_lending_eligible = (
            (eff_gpu_count == 1)
            and (eff_nnodes == 1)
            and (not bool(reserved_only))
            and self.config.is_gpu_allowed(phys_gpu)
        )

        glock = self._get_gpu_lock(phys_gpu)
        with glock:
            with self._lock:
                sm = self._ensure_gpu_slot_locked(phys_gpu)
                prev = self._owners.get(phys_gpu)

            # Idempotent on same (job_id, gpu_index): preserve existing shm, pid, flags, lent & checkpointed!
            if prev is not None and prev.job_id == job_id:
                extra_pids: list[int] = []
                if pid is not None and int(pid) > 0:
                    extra_pids.append(int(pid))
                with self._lock:
                    if pid is not None and prev.pid is None:
                        prev.pid = int(pid)
                        prev.pid_starttime_ticks = _read_proc_starttime(prev.pid)
                        if hasattr(os, "getpgid"):
                            try:
                                prev.pgid = os.getpgid(prev.pid)
                            except OSError:
                                prev.pgid = prev.pid
                    if prev.pid is not None and int(prev.pid) > 0 and int(prev.pid) not in extra_pids:
                        extra_pids.append(int(prev.pid))
                    if not is_lending_eligible:
                        prev.lending_eligible = False
                        prev.gpu_count = max(prev.gpu_count, eff_gpu_count)
                    self.db.upsert_owner(prev)
                    cur_shm = prev.shm_path
                    cur_elig = prev.lending_eligible
                cur_state = self._maybe_recover_external_disabled_for_owner(
                    phys_gpu,
                    job_id=job_id,
                    extra_managed_pids=extra_pids,
                )
                gate_lib = find_gate_library(self.config.gate_lib_path)
                return {
                    "gpuIndex": phys_gpu,
                    "jobId": job_id,
                    "shmPath": cur_shm,
                    "gateSock": str(self.config.gate_socket_path),
                    "gateLib": str(gate_lib) if gate_lib else self.config.gate_lib_path,
                    "state": cur_state,
                    "lendingEligible": cur_elig,
                }

            # Ensure GPU is not occupied by a borrower or un-restored checkpointed owner before giving it to the new Owner!
            with self._lock:
                needs_reclaim = (
                    sm.is_borrowed
                    or (phys_gpu in self._active_borrow_by_gpu)
                    or (prev is not None and (prev.lent or prev.checkpointed))
                )
            if needs_reclaim:
                res = self.reclaim_gpu(
                    phys_gpu,
                    reason=f"register_owner:{job_id}",
                    trigger="slurm_prolog",
                    _gpu_resolved=True,
                )
                with self._lock:
                    still_borrowed = sm.is_borrowed or (phys_gpu in self._active_borrow_by_gpu)
                    prev_now = self._owners.get(phys_gpu)
                    still_ckpt_owner = (
                        prev_now is not None
                        and prev_now.job_id != job_id
                        and (prev_now.lent or prev_now.checkpointed)
                    )
                if res.get("error") == "owner_restore_failed" or still_borrowed or still_ckpt_owner:
                    raise RuntimeError(str(res.get("error") or "owner_restore_failed"))

            safe_jid = "".join(c if c.isalnum() or c in "_-." else "_" for c in job_id)[:64]
            gen = (prev.generation + 1) if prev else 1
            eff_shm = ""
            if is_lending_eligible:
                if shm_path:
                    eff_shm = self._validate_owner_shm_path(shm_path)
                else:
                    eff_shm = str(self.config.shm_dir / f"job_{safe_jid}_gpu{raw_gpu_index}.shm")
                create_shm_file(
                    eff_shm,
                    state=REXP_STATE_ACTIVE,
                    checkpointed=False,
                    owner_pid=pid or 0,
                    generation=gen,
                    mode=0o644,
                )

            pgid: int | None = None
            pid_st: int | None = None
            if pid is not None and pid > 0:
                pid_st = _read_proc_starttime(pid)
                if hasattr(os, "getpgid"):
                    try:
                        pgid = os.getpgid(pid)
                    except OSError:
                        pgid = pid

            owner = OwnerRecord(
                gpu_index=phys_gpu,
                job_id=job_id,
                uid=int(uid),
                pid=pid,
                pgid=pgid,
                pid_starttime_ticks=pid_st,
                gpu_count=eff_gpu_count,
                lending_eligible=is_lending_eligible,
                shm_path=eff_shm,
                generation=gen,
                lent=False,
                checkpointed=False,
                vram_mib=0,
                unsupported_flags=set(),
                registered_at_ms=_now_ms(),
            )
            with self._lock:
                self._owners[phys_gpu] = owner
                self._trackers[phys_gpu].reset(owner_pid=pid)
                self._last_decisions.pop(phys_gpu, None)
                self._ext_proc_streak.pop(phys_gpu, None)
                if sm.state != GpuPreemptState.DISABLED:
                    if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"register_owner:{job_id}")
                    else:
                        sm.state = GpuPreemptState.OWNER_ACTIVE
            cur_state = self._maybe_recover_external_disabled_for_owner(
                phys_gpu,
                job_id=job_id,
                extra_managed_pids=([int(pid)] if pid is not None and int(pid) > 0 else ()),
            )
            self.db.upsert_owner(owner)

            gate_lib = find_gate_library(self.config.gate_lib_path)
            return {
                "gpuIndex": phys_gpu,
                "jobId": job_id,
                "shmPath": eff_shm,
                "gateSock": str(self.config.gate_socket_path),
                "gateLib": str(gate_lib) if gate_lib else self.config.gate_lib_path,
                "state": cur_state,
                "lendingEligible": is_lending_eligible,
            }

    def prolog_claim(
        self,
        *,
        job_id: str,
        gpu_indices: Sequence[int],
        uid: int,
        gpu_count: int | None = None,
        nnodes: int = 1,
        reserved_only: bool = False,
        reason: str = "",
        trigger: str = "slurm_prolog",
    ) -> dict[str, Any]:
        """Atomically reclaim + register every allocated GPU for a Slurm Prolog without an IDLE_FREE race window."""
        if not job_id:
            raise ValueError("job_id is required")
        raw_list: list[int] = []
        seen_raw: set[int] = set()
        for raw_g in gpu_indices:
            g = int(raw_g)
            if g < 0 or g > 128:
                raise ValueError(f"Invalid gpu_index: {g}")
            if g not in seen_raw:
                seen_raw.add(g)
                raw_list.append(g)
        if not raw_list:
            raise ValueError("gpu_indices must not be empty")

        eff_gpu_count = max(len(raw_list), int(gpu_count) if gpu_count is not None else len(raw_list))
        eff_nnodes = max(1, int(nnodes))
        eff_reason = reason or f"slurm_prolog:job_{job_id}"

        # Lock physical GPUs in sorted order to avoid any AB-BA deadlock across concurrent claims
        pairs = sorted(
            ((self.config.resolve_physical_gpu(raw_g), raw_g) for raw_g in raw_list),
            key=lambda p: p[0],
        )
        claimed_phys: list[int] = []
        results: list[dict[str, Any]] = []
        try:
            for phys_gpu, raw_g in pairs:
                with self._get_gpu_lock(phys_gpu):
                    reclaim_res = self.reclaim_gpu(
                        phys_gpu,
                        reason=eff_reason,
                        trigger=trigger,
                        _gpu_resolved=True,
                    )
                    if reclaim_res.get("error"):
                        raise RuntimeError(str(reclaim_res["error"]))
                    reg_res = self.register_owner(
                        job_id=job_id,
                        gpu_index=raw_g,
                        uid=uid,
                        gpu_count=eff_gpu_count,
                        nnodes=eff_nnodes,
                        reserved_only=reserved_only,
                    )
                    claimed_phys.append(phys_gpu)
                    results.append(reg_res)
        except Exception as exc:
            for rb_phys in reversed(claimed_phys):
                try:
                    self.release_owner(rb_phys, job_id=job_id, trigger=trigger, _gpu_resolved=True)
                except Exception:
                    _LOG.exception("Rollback release failed for GPU %d during prolog_claim(%s)", rb_phys, job_id)
            err_str = str(exc)
            return {
                "jobId": job_id,
                "claimed": False,
                "gpus": [],
                "error": "owner_restore_failed" if "owner_restore_failed" in err_str else err_str,
            }

        return {
            "jobId": job_id,
            "claimed": True,
            "gpus": results,
        }

    def release_owner_by_job_id(
        self,
        job_id: str,
        *,
        trigger: str = "slurm_epilog",
    ) -> dict[str, Any]:
        """Release every GPU currently owned by `job_id` (fallback when SLURM_JOB_GPUS is missing/UUID)."""
        clean_jid = str(job_id or "").strip()
        if not clean_jid:
            raise ValueError("job_id is required")
        with self._lock:
            owned_phys = sorted(
                g_idx for g_idx, owner in self._owners.items() if owner.job_id == clean_jid
            )
        released_gpus: list[int] = []
        results: list[dict[str, Any]] = []
        first_error: str | None = None
        for phys_gpu in owned_phys:
            res = self.release_owner(
                phys_gpu,
                job_id=clean_jid,
                trigger=trigger,
                _gpu_resolved=True,
            )
            results.append(res)
            if res.get("released"):
                released_gpus.append(phys_gpu)
            elif res.get("error") and first_error is None:
                first_error = str(res["error"])

        out: dict[str, Any] = {
            "jobId": clean_jid,
            "releasedGpus": released_gpus,
            "released": first_error is None,
            "results": results,
        }
        if first_error is not None:
            out["error"] = first_error
        return out

    def release_owner(
        self,
        gpu_index: int,
        *,
        job_id: str | None = None,
        trigger: str = "slurm_epilog",
        _gpu_resolved: bool = False,
    ) -> dict[str, Any]:
        gpu_index = self._resolve_target_gpu(gpu_index, trigger=trigger, is_physical=_gpu_resolved)
        glock = self._get_gpu_lock(gpu_index)
        with glock:
            with self._lock:
                sm = self._ensure_gpu_slot_locked(gpu_index)
                owner = self._owners.get(gpu_index)
                if owner is not None and job_id and owner.job_id != str(job_id):
                    return {
                        "gpuIndex": gpu_index,
                        "released": False,
                        "reason": "job_id_mismatch",
                        "state": sm.state.value,
                    }

            # State B (#59 SIGSEGV) guard: if the owner is checkpointed and still alive,
            # NEVER blindly flip shm to ACTIVE (checkpointed=False); restore owner first
            # (reclaiming any active borrower on this GPU) and fail closed if restore fails.
            if owner is not None and owner.checkpointed:
                owner_alive = bool(
                    owner.pid and _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks)
                )
                if owner_alive:
                    reclaim_res = self.reclaim_gpu(
                        gpu_index,
                        reason=f"release_owner:{job_id or owner.job_id}",
                        trigger=trigger,
                        _gpu_resolved=True,
                    )
                    with self._lock:
                        sm = self._ensure_gpu_slot_locked(gpu_index)
                        owner = self._owners.get(gpu_index)
                        owner_still_alive = bool(
                            owner is not None
                            and owner.pid
                            and _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks)
                        )
                        still_ckpt = bool(
                            owner_still_alive
                            and owner is not None
                            and owner.checkpointed
                        )
                        cur_state_val = sm.state.value
                    # Only fail closed when the checkpointed owner is STILL ALIVE; if a cancelled
                    # owner died mid-reclaim, allow Epilog release to clean up instead of wedging!
                    if owner_still_alive and (reclaim_res.get("error") == "owner_restore_failed" or still_ckpt):
                        return {
                            "gpuIndex": gpu_index,
                            "released": False,
                            "reason": "owner_restore_failed",
                            "error": "owner_restore_failed",
                            "state": cur_state_val,
                        }

            owner_was_checkpointed = False
            with self._lock:
                sm = self._ensure_gpu_slot_locked(gpu_index)
                owner = self._owners.get(gpu_index)
                if owner is not None and job_id and owner.job_id != str(job_id):
                    return {
                        "gpuIndex": gpu_index,
                        "released": False,
                        "reason": "job_id_mismatch",
                        "state": sm.state.value,
                    }
                if owner is not None:
                    owner_was_checkpointed = bool(owner.checkpointed)
                    self._owners.pop(gpu_index, None)
                    self._trackers[gpu_index].reset(owner_pid=None)
                    self._last_decisions.pop(gpu_index, None)
                    if sm.state == GpuPreemptState.BORROWED_FROM_OWNER:
                        if gpu_index in self._active_borrow_by_gpu:
                            sm.state = GpuPreemptState.BORROWED_FROM_FREE
                        else:
                            sm.state = GpuPreemptState.IDLE_FREE
                    elif sm.state == GpuPreemptState.OWNER_ACTIVE:
                        sm.transition(GpuPreemptState.IDLE_FREE, reason=f"release_owner:{job_id or owner.job_id}")
                    elif sm.state == GpuPreemptState.RECLAIMING and gpu_index not in self._active_borrow_by_gpu:
                        sm.state = GpuPreemptState.IDLE_FREE

            if owner is not None:
                # Only flip shm -> ACTIVE when owner is NOT checkpointed (either never checkpointed
                # or already restored above). If owner exited while checkpointed, just unlink shm.
                if not owner_was_checkpointed and owner.shm_path and os.path.isfile(owner.shm_path):
                    try:
                        write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                    except OSError:
                        pass
                remove_shm(owner.shm_path)
                self.db.delete_owner(gpu_index)
                self._record_event(
                    gpu_index=gpu_index,
                    event="RELEASE_OWNER",
                    trigger=trigger,
                    owner_job_id=owner.job_id,
                    detail="Owner released GPU",
                )

            # Immediately try dispatching a frozen or queued borrower onto the freed GPU
            self._maybe_dispatch_for_free_gpu_locked(gpu_index)
            with self._lock:
                cur_state = self._ensure_gpu_slot_locked(gpu_index).state.value
            return {"gpuIndex": gpu_index, "released": True, "state": cur_state}

    def reclaim_gpu(
        self,
        gpu_index: int,
        *,
        reason: str = "manual_reclaim",
        trigger: str = "manual",
        terminate_borrower: bool | None = None,
        _gpu_resolved: bool = False,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        gpu_index = self._resolve_target_gpu(gpu_index, trigger=trigger, is_physical=_gpu_resolved)
        glock = self._get_gpu_lock(gpu_index)
        with glock:
            with self._lock:
                sm = self._ensure_gpu_slot_locked(gpu_index)
                owner = self._owners.get(gpu_index)
                borr_id = self._active_borrow_by_gpu.get(gpu_index)
                borr = self._borrow_jobs.get(borr_id) if borr_id else None
                cur_state = sm.state

            if cur_state == GpuPreemptState.OWNER_ACTIVE and owner is not None and not owner.lent and not owner.checkpointed:
                if owner.shm_path and os.path.isfile(owner.shm_path):
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                return {
                    "node": self.node_id,
                    "gpuIndex": gpu_index,
                    "reclaimed": True,
                    "durationMs": 0,
                    "state": cur_state.value,
                }

            if (
                cur_state in (GpuPreemptState.IDLE_FREE, GpuPreemptState.DISABLED)
                and borr is None
                and not (owner is not None and (owner.lent or owner.checkpointed))
            ):
                return {
                    "node": self.node_id,
                    "gpuIndex": gpu_index,
                    "reclaimed": False,
                    "durationMs": 0,
                    "state": cur_state.value,
                }

            with self._lock:
                if sm.can_transition(GpuPreemptState.RECLAIMING):
                    sm.transition(GpuPreemptState.RECLAIMING, reason=reason)

            admin_reclaim_free = trigger == "admin_api" and owner is None
            should_terminate = bool(
                terminate_borrower is True
                or trigger == "daemon_shutdown"
                or (borr is not None and not borr.auto_requeue)
                or admin_reclaim_free
            )
            # Step 1: Freeze (or terminate on daemon_shutdown / autoRequeue=false / admin reclaim on free GPU) active borrower strictly under glock (NO self._lock held!)
            if borr is not None and borr.state == BorrowJobState.RUNNING:
                if should_terminate:
                    self._terminate_borrower_locked(borr, suspend_before_kill=True, gpu_index=gpu_index)
                    now = _now_ms()
                    requeue_after_terminate = bool(borr.auto_requeue and not admin_reclaim_free)
                    with self._lock:
                        borr.state = BorrowJobState.QUEUED if requeue_after_terminate else BorrowJobState.CANCELLED
                        borr.pid = None
                        borr.pgid = None
                        borr.pid_starttime_ticks = None
                        borr.cuda_pids = []
                        borr.cuda_pid_starttimes = {}
                        borr.scope_unit = ""
                        borr.last_error = reason
                        borr.updated_at_ms = now
                        if borr.state in TERMINAL_BORROW_STATES:
                            borr.finished_at_ms = now
                        self.db.upsert_borrow_job(borr)
                        if borr.state in TERMINAL_BORROW_STATES:
                            self._prune_terminal_jobs_locked()
                    self._record_event(
                        gpu_index=gpu_index,
                        event="EVICT_BORROWER",
                        trigger=trigger,
                        borrow_id=borr.borrow_id,
                        owner_job_id=owner.job_id if owner else None,
                        detail=f"Terminated borrower during {trigger} (requeued={borr.state == BorrowJobState.QUEUED})",
                    )
                elif _pid_matches_starttime(borr.pid, borr.pid_starttime_ticks):
                    borr_vram = self._borrower_vram_mib(gpu_index, borr)
                    headroom = check_memory_headroom(
                        borr_vram,
                        mem_multiplier=self.config.mem_multiplier,
                        mem_reserve_mib=self.config.mem_reserve_mib,
                        meminfo_path=self.config.meminfo_path,
                    )
                    frozen_ok = False
                    if headroom["ok"] and self.checkpoint.is_available():
                        try:
                            self._freeze_borrower_locked(borr, gpu_index, trigger=trigger)
                            frozen_ok = True
                        except Exception as exc:
                            _LOG.warning("Freeze borrower %s failed, falling back to safe eviction: %s", borr.borrow_id, exc)
                            borr.last_error = f"freeze_failed:{exc}"
                    elif not headroom["ok"]:
                        _LOG.warning(
                            "Skipping borrower %s checkpoint on reclaim due to host memory headroom: %s",
                            borr.borrow_id,
                            headroom.get("reason"),
                        )
                        borr.last_error = f"freeze_skipped:{headroom.get('reason')}"
                    if not frozen_ok:
                        self._terminate_borrower_locked(borr, suspend_before_kill=False, gpu_index=gpu_index)
                        with self._lock:
                            borr.state = BorrowJobState.QUEUED if borr.auto_requeue else BorrowJobState.FAILED
                            borr.pid = None
                            borr.pgid = None
                            borr.pid_starttime_ticks = None
                            borr.cuda_pids = []
                            borr.cuda_pid_starttimes = {}
                            borr.updated_at_ms = _now_ms()
                            if borr.state == BorrowJobState.FAILED:
                                borr.finished_at_ms = borr.updated_at_ms
                            self.db.upsert_borrow_job(borr)
                            if borr.state in TERMINAL_BORROW_STATES:
                                self._prune_terminal_jobs_locked()
                        self._record_event(
                            gpu_index=gpu_index,
                            event="EVICT_BORROWER",
                            trigger=trigger,
                            borrow_id=borr.borrow_id,
                            owner_job_id=owner.job_id if owner else None,
                            detail=f"Evicted borrower after freeze fallback (requeued={borr.state == BorrowJobState.QUEUED})",
                        )
                else:
                    self._reap_single_borrower_locked(borr)
                with self._lock:
                    self._active_borrow_by_gpu.pop(gpu_index, None)

            # Step 2: Restore lent Owner (NEVER flip owner.shm -> ACTIVE if State B restore fails!)
            restore_ok = True
            if owner is not None and (owner.lent or owner.checkpointed):
                restore_ok = self._restore_lent_owner_under_glock(
                    gpu_index,
                    owner,
                    reason=reason,
                    trigger=trigger,
                )
            elif owner is not None:
                if owner.shm_path and os.path.isfile(owner.shm_path):
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                with self._lock:
                    if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason=f"reclaimed:{reason}")
            else:
                with self._lock:
                    if sm.can_transition(GpuPreemptState.IDLE_FREE):
                        sm.transition(GpuPreemptState.IDLE_FREE, reason=f"reclaimed:{reason}")

            dur_ms = int(round((time.monotonic() - t0) * 1000.0))
            with self._lock:
                if borr is not None:
                    borr.last_reclaim_ms = dur_ms
                    borr.updated_at_ms = _now_ms()
                    self.db.upsert_borrow_job(borr)
                self._last_reclaim_info[gpu_index] = (dur_ms, trigger)
                final_state = sm.state.value

            if restore_ok:
                self._record_event(
                    gpu_index=gpu_index,
                    event="RECLAIM",
                    trigger=trigger,
                    duration_ms=dur_ms,
                    borrow_id=borr.borrow_id if borr else None,
                    owner_job_id=owner.job_id if owner else None,
                    detail=reason,
                )
            out: dict[str, Any] = {
                "node": self.node_id,
                "gpuIndex": gpu_index,
                "reclaimed": restore_ok,
                "durationMs": dur_ms,
                "state": final_state,
            }
            if not restore_ok:
                out["error"] = "owner_restore_failed"
            return out

    # ------------------------------------------------------------------
    # Borrower submission, dispatch, freeze, resume & safe cancel (#53)
    # ------------------------------------------------------------------

    def _resolve_borrow_posix_account(self, job_user: str, *, effective_uid: int | None = None) -> Any:
        """Resolve a valid non-system POSIX account (1000 <= uid <= 4294967294, excluding 65534) fail-closed."""
        cand = str(job_user or "").strip()
        if not self.config.allow_root_borrow and cand and cand.lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
            raise PermissionError(
                f"Refused to execute borrow job as privileged/system user {cand!r}"
            )
        euid = effective_uid if effective_uid is not None else (os.geteuid() if hasattr(os, "geteuid") else None)
        if euid != 0 or self.config.allow_root_borrow:
            return None
        import pwd

        pw = None
        if cand:
            try:
                entry = pwd.getpwnam(cand)
            except KeyError:
                entry = None
            if entry is not None:
                entry_uid = int(entry.pw_uid)
                if not _is_allowed_borrow_uid(entry_uid) or str(entry.pw_name or "").lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
                    raise PermissionError(
                        f"Refused to execute borrow job as system/invalid UID {entry_uid} ({entry.pw_name}); "
                        f"uid must be in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}] (excluding 65534)"
                    )
                pw = entry
        if pw is None:
            fallback = str(self.config.default_borrow_user or "").strip()
            if fallback:
                if fallback.lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
                    raise PermissionError(
                        f"Refused to execute borrow job as privileged/system default_borrow_user {fallback!r}"
                    )
                try:
                    entry = pwd.getpwnam(fallback)
                except KeyError:
                    entry = None
                if entry is not None:
                    entry_uid = int(entry.pw_uid)
                    if not _is_allowed_borrow_uid(entry_uid) or str(entry.pw_name or "").lower() in FORBIDDEN_SYSTEM_SERVER_USERNAMES:
                        raise PermissionError(
                            f"Refused to execute borrow job as system/invalid UID {entry_uid} ({entry.pw_name}); "
                            f"uid must be in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}] (excluding 65534)"
                        )
                    pw = entry
        if pw is None or not _is_allowed_borrow_uid(int(pw.pw_uid)):
            raise PermissionError(
                f"Refused to execute borrow job without a valid non-system POSIX user "
                f"(uid in [{MIN_NON_SYSTEM_UID}, {MAX_NON_SYSTEM_UID}], excluding 65534)"
            )
        return pw

    def _refresh_probe_now(self) -> bool:
        """Run an immediate synchronous GPU probe to refresh `_live_gpus` and `_live_procs`."""
        gpus, procs, probe_ok = self.gpu_probe.probe()
        if not probe_ok:
            return False
        procs_by_gpu: dict[int, list[dict[str, Any]]] = {}
        for p in procs:
            procs_by_gpu.setdefault(int(p["gpuIndex"]), []).append(p)
        with self._lock:
            for g in gpus:
                idx = int(g["index"])
                self._live_gpus[idx] = g
                self._ensure_gpu_slot_locked(idx)
            self._live_procs = procs_by_gpu
            self._has_probed = True
        return True

    def _probe_once_if_needed(self) -> bool:
        """Run a lightweight synchronous probe before first auto-dispatch without mutating owner trackers."""
        if self._has_probed:
            return True
        return self._refresh_probe_now()

    def submit_borrow(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        # Hard platform fuse (WSL2, non-Linux, missing cuda-checkpoint or gate library)
        self._platform_check = check_platform_eligibility(
            cuda_checkpoint_bin=self.config.cuda_checkpoint_bin,
            gate_lib_path=self.config.gate_lib_path,
        )
        if not self._platform_check["eligible"]:
            raise RuntimeError(
                f"Preemption unavailable on {self.node_id}: {self._platform_check.get('reason') or 'platform_ineligible'}"
            )

        name = validate_job_name(str(raw.get("name") or ""))
        command = str(raw.get("command") or "").strip()
        if not command or "\x00" in command:
            raise ValueError("command is required and must not contain NUL bytes")

        raw_gpu = raw.get("gpu_index", raw.get("gpuIndex"))
        gpu_index: int | None = None
        if raw_gpu is not None and raw_gpu != "":
            req_gpu_idx = parse_strict_int(raw_gpu, "gpuIndex")
            if req_gpu_idx < 0 or req_gpu_idx > 128:
                raise ValueError(f"Invalid gpuIndex: {req_gpu_idx}")
            resolved_gpu = self.config.resolve_borrow_gpu(req_gpu_idx)
            if resolved_gpu is None:
                raise ValueError(f"GPU {req_gpu_idx} is disabled/excluded from borrowing on {self.node_id}")
            gpu_index = resolved_gpu

        workdir = validate_workdir(raw.get("workdir")) or str(Path(self.config.borrow_log_dir))
        borrow_id = str(raw.get("borrow_id") or raw.get("borrowId") or f"brw-{uuid.uuid4().hex[:10]}")
        safe_bid = "".join(c if c.isalnum() or c in "_-" else "_" for c in borrow_id)[:40]

        raw_log = raw.get("log_path", raw.get("logPath"))
        if raw_log:
            log_path = validate_log_path(str(raw_log), label="logPath") or ""
            if not is_safe_local_log_path(log_path, allowed_roots=[self.config.borrow_log_dir]):
                raise PermissionError(f"logPath must reside under {self.config.borrow_log_dir}: {log_path}")
        else:
            log_path = str(Path(self.config.borrow_log_dir) / f"{safe_bid}.log")

        raw_ar = raw["auto_requeue"] if "auto_requeue" in raw else raw.get("autoRequeue", True)
        auto_requeue = parse_strict_bool(raw_ar, "autoRequeue", default=True)
        raw_allow_disabled = (
            raw["allow_queue_if_disabled"]
            if "allow_queue_if_disabled" in raw
            else raw.get("allowQueueIfDisabled", False)
        )
        allow_queue_if_disabled = parse_strict_bool(raw_allow_disabled, "allowQueueIfDisabled", default=False)
        user = str(raw.get("user") or os.environ.get("USER") or "rexp").strip()[:64]
        clean_env = sanitize_borrow_env(raw.get("env"))

        # Fail closed upfront if root daemon cannot drop privilege to a valid non-root POSIX user
        self._resolve_borrow_posix_account(user)

        # Reject pinned submission to a currently DISABLED GPU (e.g. external_process) unless explicitly allowed
        if gpu_index is not None and not allow_queue_if_disabled:
            self._probe_once_if_needed()
            with self._lock:
                sm_check = self._ensure_gpu_slot_locked(gpu_index)
                if sm_check.state == GpuPreemptState.DISABLED:
                    disabled_reason = sm_check.disabled_reason or "disabled"
                    raise GpuDisabledError(
                        f"GPU_DISABLED: GPU {gpu_index} on {self.node_id} is currently disabled ({disabled_reason})",
                        gpu_index=gpu_index,
                        disabled_reason=disabled_reason,
                    )

        now = _now_ms()
        job = BorrowJobRecord(
            borrow_id=safe_bid,
            name=name,
            node=self.node_id,
            gpu_index=gpu_index,
            state=BorrowJobState.QUEUED,
            command=command,
            workdir=workdir,
            log_path=log_path,
            user=user,
            auto_requeue=auto_requeue,
            env=clean_env,
            created_at_ms=now,
            updated_at_ms=now,
        )
        with self._lock:
            existing = self._borrow_jobs.get(job.borrow_id)
            if existing is not None and existing.state not in TERMINAL_BORROW_STATES:
                raise ValueError(f"Duplicate active borrow_id: {job.borrow_id}")
            self._borrow_jobs[job.borrow_id] = job
            if gpu_index is not None:
                self._ensure_gpu_slot_locked(gpu_index)
        self.db.upsert_borrow_job(job)
        self._record_event(
            gpu_index=gpu_index,
            event="SUBMIT_BORROW",
            trigger="control_api",
            borrow_id=job.borrow_id,
            detail=f"Submitted borrow job '{name}'",
        )

        # Enforce first-poll guard before attempting auto-dispatch onto IDLE_FREE GPUs
        if self._probe_once_if_needed():
            self._dispatch_available_free_gpus()

        with self._lock:
            cur = self._borrow_jobs[job.borrow_id]
            job_dict = cur.to_api_dict()
        return {
            "borrowId": cur.borrow_id,
            "name": cur.name,
            "node": self.node_id,
            "gpuIndex": cur.gpu_index,
            "state": cur.state.value,
            "logPath": cur.log_path,
            "job": job_dict,
        }

    def cancel_borrow(self, borrow_id: str) -> dict[str, Any]:
        if not borrow_id:
            raise ValueError("borrow_id is required")

        for _attempt in range(4):
            target_gpu: int | None = None
            cancelled_unassigned = False
            with self._lock:
                job = self._borrow_jobs.get(borrow_id)
                if job is None:
                    raise KeyError(f"Borrow job not found: {borrow_id}")
                if job.state in TERMINAL_BORROW_STATES:
                    return {
                        "borrowId": job.borrow_id,
                        "node": self.node_id,
                        "state": job.state.value,
                        "suspendBeforeKill": False,
                    }
                claimed_gpu: int | None = None
                for g_k, bid_v in self._active_borrow_by_gpu.items():
                    if bid_v == borrow_id:
                        claimed_gpu = g_k
                        break
                if job.state == BorrowJobState.QUEUED and job.gpu_index is None and claimed_gpu is None:
                    now = _now_ms()
                    job.state = BorrowJobState.CANCELLED
                    job.pid = None
                    job.pgid = None
                    job.pid_starttime_ticks = None
                    job.cuda_pids = []
                    job.cuda_pid_starttimes = {}
                    job.finished_at_ms = now
                    job.updated_at_ms = now
                    self.db.upsert_borrow_job(job)
                    self._prune_terminal_jobs_locked()
                    cancelled_unassigned = True
                else:
                    target_gpu = claimed_gpu if claimed_gpu is not None else job.gpu_index

            if cancelled_unassigned:
                self._record_event(
                    gpu_index=None,
                    event="CANCEL_BORROW",
                    trigger="control_api",
                    borrow_id=borrow_id,
                    detail="Cancelled unassigned queued borrow job",
                )
                return {
                    "borrowId": borrow_id,
                    "node": self.node_id,
                    "state": BorrowJobState.CANCELLED.value,
                    "suspendBeforeKill": False,
                }

            if target_gpu is None:
                continue

            glock = self._get_gpu_lock(target_gpu)
            with glock:
                with self._lock:
                    job = self._borrow_jobs.get(borrow_id)
                    if job is None:
                        raise KeyError(f"Borrow job not found: {borrow_id}")
                    if job.state in TERMINAL_BORROW_STATES:
                        return {
                            "borrowId": job.borrow_id,
                            "node": self.node_id,
                            "state": job.state.value,
                            "suspendBeforeKill": False,
                        }
                    claimed_on_this = self._active_borrow_by_gpu.get(target_gpu) == borrow_id
                    if not claimed_on_this and job.gpu_index != target_gpu:
                        # GPU assignment changed while waiting for glock — retry on new GPU
                        continue
                    job_state = job.state

                # Perform ALL blocking operations strictly under glock ONLY (self._lock NOT held!)
                suspend_before_kill = False
                if job_state == BorrowJobState.FROZEN:
                    # Already checkpointed at 0 MiB VRAM & SIGSTOPped — safe to SIGKILL (#53 satisfied)
                    suspend_before_kill = True
                    self._terminate_borrower_locked(job, suspend_before_kill=False, gpu_index=target_gpu)
                elif job_state == BorrowJobState.RUNNING:
                    # Enforce NVIDIA #53 suspend-before-kill invariant (with memory headroom guard)!
                    suspend_before_kill = self._terminate_borrower_locked(
                        job, suspend_before_kill=True, gpu_index=target_gpu
                    )

                owner_to_restore: OwnerRecord | None = None
                with self._lock:
                    now = _now_ms()
                    job.state = BorrowJobState.CANCELLED
                    job.pid = None
                    job.pgid = None
                    job.pid_starttime_ticks = None
                    job.cuda_pids = []
                    job.cuda_pid_starttimes = {}
                    job.finished_at_ms = now
                    job.updated_at_ms = now
                    self.db.upsert_borrow_job(job)
                    self._prune_terminal_jobs_locked()

                    if self._active_borrow_by_gpu.get(target_gpu) == borrow_id:
                        self._active_borrow_by_gpu.pop(target_gpu, None)
                        sm = self._ensure_gpu_slot_locked(target_gpu)
                        owner = self._owners.get(target_gpu)
                        if sm.state == GpuPreemptState.BORROWED_FROM_FREE:
                            sm.transition(GpuPreemptState.IDLE_FREE, reason=f"cancel_borrow:{borrow_id}")
                        elif sm.state == GpuPreemptState.BORROWED_FROM_OWNER and owner is not None:
                            sm.transition(GpuPreemptState.RECLAIMING, reason=f"cancel_borrow:{borrow_id}")
                            owner_to_restore = owner

                if owner_to_restore is not None:
                    self._restore_lent_owner_under_glock(
                        target_gpu,
                        owner_to_restore,
                        reason=f"cancel_borrow:{borrow_id}",
                        trigger="control_api",
                    )

                self._record_event(
                    gpu_index=target_gpu,
                    event="CANCEL_BORROW",
                    trigger="control_api",
                    borrow_id=borrow_id,
                    detail=f"Cancelled borrow job (suspendBeforeKill={suspend_before_kill})",
                )
                self._maybe_dispatch_for_free_gpu_locked(target_gpu)
                return {
                    "borrowId": borrow_id,
                    "node": self.node_id,
                    "state": BorrowJobState.CANCELLED.value,
                    "suspendBeforeKill": suspend_before_kill,
                }
        raise RuntimeError(f"Could not stabilize GPU lock while cancelling borrow job {borrow_id}")

    def get_borrow_logs(self, borrow_id: str, *, lines: int = 200) -> dict[str, Any]:
        with self._lock:
            job = self._borrow_jobs.get(borrow_id)
            if job is None:
                raise KeyError(f"Borrow job not found: {borrow_id}")
            log_path = job.log_path

        if not log_path:
            return {
                "borrowId": borrow_id,
                "node": self.node_id,
                "path": "",
                "lines": 0,
                "content": "",
                "truncated": False,
            }
        if not is_safe_local_log_path(log_path, allowed_roots=[self.config.borrow_log_dir]):
            raise PermissionError(f"Refused to read borrower log outside allowed root: {log_path}")
        p = Path(log_path)
        if not p.is_file():
            return {
                "borrowId": borrow_id,
                "node": self.node_id,
                "path": log_path,
                "lines": 0,
                "content": "",
                "truncated": False,
            }
        content, count, truncated = read_local_log_tail(log_path, max(1, min(2000, int(lines))))
        return {
            "borrowId": borrow_id,
            "node": self.node_id,
            "path": log_path,
            "lines": count,
            "content": content,
            "truncated": truncated,
        }

    def _gpu_visible_spec(self, gpu_index: int) -> str:
        """Return GPU UUID from live probe when available (fallback to physical index)."""
        with self._lock:
            live_g = dict(self._live_gpus.get(gpu_index) or {})
        gpu_uuid = str(live_g.get("uuid") or "").strip()
        if gpu_uuid.startswith(("GPU-", "MIG-")):
            return gpu_uuid
        return str(gpu_index)

    def _borrower_tree_pids(self, job: BorrowJobRecord) -> list[int]:
        """Return live process tree PIDs for a borrower (including systemd scope cgroup members) after verifying root starttime."""
        if not _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            return []
        pids = set(_collect_process_tree_pids(job.pid, job.pgid))
        if job.scope_unit:
            pids.update(_collect_scope_cgroup_pids(job.pid, job.scope_unit))
        return sorted(pids)

    def _signal_borrower_tree_locked(
        self,
        job: BorrowJobRecord,
        sig: int,
        *,
        extra_pids: Sequence[int] | None = None,
    ) -> list[int]:
        """Deliver SIGSTOP/SIGCONT to job.pgid AND all process-tree / systemd-scope / CUDA PIDs."""
        if not job.pid or not _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            return []
        tree_pids = set(self._borrower_tree_pids(job))
        for cp in job.cuda_pids:
            if _pid_matches_starttime(cp, job.cuda_pid_starttimes.get(cp)):
                tree_pids.add(int(cp))
        for ep in extra_pids or ():
            if ep and int(ep) > 0:
                tree_pids.add(int(ep))
        tree_pids.discard(os.getpid())
        _safe_signal_target(
            job.pid,
            job.pgid,
            sig,
            expected_starttime=job.pid_starttime_ticks,
            extra_pids=sorted(tree_pids),
        )
        if sig == getattr(signal, "SIGSTOP", None):
            after_pids = set(self._borrower_tree_pids(job)) - tree_pids
            after_pids.discard(os.getpid())
            for p in sorted(after_pids):
                try:
                    os.kill(p, sig)
                except OSError:
                    pass
            tree_pids.update(after_pids)
        return sorted(tree_pids)

    def _borrow_script_path(self, borrow_id: str) -> Path:
        return Path(self.config.runtime_dir) / "env" / f"borrow_{borrow_id}.sh"

    def _cleanup_borrow_script_locked(self, job: BorrowJobRecord) -> None:
        """Unlink the 0600 borrower launch/env script so env vars never linger on disk."""
        try:
            self._borrow_script_path(job.borrow_id).unlink(missing_ok=True)
        except OSError as exc:
            _LOG.debug("Failed to unlink borrow script for %s: %s", job.borrow_id, exc)

    def _find_borrower_cuda_pids(self, job: BorrowJobRecord, gpu_index: int | None = None) -> list[int]:
        """Find actual CUDA child process PIDs in the borrower tree (never mistakenly only `/bin/sh`)."""
        tree_pids = self._borrower_tree_pids(job)
        if not tree_pids:
            return []
        eff_gpu = gpu_index if gpu_index is not None else job.gpu_index
        with self._lock:
            live_list = list(self._live_procs.get(eff_gpu, [])) if eff_gpu is not None else []
        live_gpu_pids = {int(p.get("pid") or 0) for p in live_list if int(p.get("pid") or 0) > 0}
        probe_hits = [p for p in tree_pids if p in live_gpu_pids]
        if probe_hits:
            return probe_hits

        # Fallback when probe has no PIDs (e.g. CI harness / pre-CUDA init):
        # prefer live non-shell descendant PIDs over outer `/bin/sh` wrapper.
        if job.pid and job.pid in tree_pids and _read_proc_comm(job.pid) in _SHELL_COMMS:
            non_shell = [p for p in tree_pids if p != job.pid and _read_proc_comm(p) not in _SHELL_COMMS]
            if non_shell:
                return non_shell
            children = [p for p in tree_pids if p != job.pid]
            if children:
                return children
        return [int(job.pid)] if job.pid and int(job.pid) in tree_pids else tree_pids

    def _freeze_borrower_locked(self, job: BorrowJobRecord, gpu_index: int, *, trigger: str) -> None:
        if job.shm_path and os.path.isfile(job.shm_path):
            write_shm_state(job.shm_path, REXP_STATE_FROZEN_BORROWER)

        self._refresh_probe_now()
        target_pids = self._find_borrower_cuda_pids(job, gpu_index)
        suspended: list[int] = []
        starttimes: dict[int, int] = {}
        try:
            for pid in target_pids:
                st = _read_proc_starttime(pid)
                if not _pid_matches_starttime(pid, st):
                    continue
                self.checkpoint.suspend(pid)
                suspended.append(pid)
                if st is not None:
                    starttimes[pid] = st
            if self.checkpoint.is_available() and not suspended:
                raise RuntimeError("no_borrower_cuda_pid_suspended")
        except Exception:
            for sp in reversed(suspended):
                try:
                    self.checkpoint.resume(sp)
                except Exception:
                    pass
            raise

        if job.pid and _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            if hasattr(signal, "SIGSTOP"):
                self._signal_borrower_tree_locked(job, signal.SIGSTOP, extra_pids=suspended)

        with self._lock:
            job.cuda_pids = list(suspended)
            job.cuda_pid_starttimes = dict(starttimes)
            job.state = BorrowJobState.FROZEN
            job.freeze_count += 1
            job.updated_at_ms = _now_ms()
            self.db.upsert_borrow_job(job)

        self._record_event(
            gpu_index=gpu_index,
            event="FREEZE_BORROWER",
            trigger=trigger,
            borrow_id=job.borrow_id,
            detail=f"Frozen borrower pid={job.pid} cuda_pids={suspended} (freeze_count={job.freeze_count})",
        )

    def _resume_borrower_locked(self, job: BorrowJobRecord, gpu_index: int) -> None:
        """Exact PoC-3 ordering: keep borr_shm=2 -> SIGCONT -> restore(all cuda_pids) -> unlock -> borr_shm=0!

        If ANY `resume(pid)` fails, immediately terminates the borrower process group, unlinks
        `borr_shm`, and marks `FAILED` so ZERO processes remain stuck spinning on `borr_shm=2`.
        """
        if not _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            self._terminate_borrower_locked(job, suspend_before_kill=False, gpu_index=gpu_index)
            raise RuntimeError(f"Frozen borrower {job.borrow_id} pid={job.pid} is no longer alive or PID reused")

        if job.shm_path and os.path.isfile(job.shm_path):
            write_shm_state(job.shm_path, REXP_STATE_FROZEN_BORROWER)
        if hasattr(signal, "SIGCONT"):
            self._signal_borrower_tree_locked(job, signal.SIGCONT)

        target_pids = list(job.cuda_pids) if job.cuda_pids else ([job.pid] if job.pid else [])
        try:
            if self.checkpoint.is_available():
                for pid in target_pids:
                    exp_st = job.cuda_pid_starttimes.get(pid)
                    if not _pid_matches_starttime(pid, exp_st):
                        raise RuntimeError(f"Frozen borrower CUDA pid={pid} exited or PID reused before resume")
                    self.checkpoint.resume(pid)
        except Exception as exc:
            _LOG.error("Borrower %s resume failed (%s); terminating process group to avoid shm=2 spin", job.borrow_id, exc)
            self._terminate_borrower_locked(job, suspend_before_kill=False, gpu_index=gpu_index)
            with self._lock:
                now = _now_ms()
                job.state = BorrowJobState.FAILED
                job.pid = None
                job.pgid = None
                job.pid_starttime_ticks = None
                job.cuda_pids = []
                job.cuda_pid_starttimes = {}
                job.last_error = f"resume_failed:{exc}"
                job.finished_at_ms = now
                job.updated_at_ms = now
                self.db.upsert_borrow_job(job)
                self._prune_terminal_jobs_locked()
            self._record_event(
                gpu_index=gpu_index,
                event="RESUME_FAILED",
                trigger="gpu_available",
                borrow_id=job.borrow_id,
                detail=f"Killed borrower after resume failure: {exc}",
            )
            raise

        if job.shm_path and os.path.isfile(job.shm_path):
            write_shm_state(job.shm_path, REXP_STATE_ACTIVE)
        with self._lock:
            job.ever_restored = True
            job.state = BorrowJobState.RUNNING
            job.gpu_index = gpu_index
            job.updated_at_ms = _now_ms()
            self._active_borrow_by_gpu[gpu_index] = job.borrow_id
            self.db.upsert_borrow_job(job)
        self._record_event(
            gpu_index=gpu_index,
            event="RESUME_BORROWER",
            trigger="gpu_available",
            borrow_id=job.borrow_id,
            detail=f"Resumed frozen borrower pid={job.pid} cuda_pids={target_pids} on GPU {gpu_index}",
        )

    def _launch_borrower_locked(self, job: BorrowJobRecord, gpu_index: int) -> None:
        # Mandatory root privilege drop (fail-closed if running as root without valid non-root POSIX account)
        pw = self._resolve_borrow_posix_account(job.user)

        shm_path = str(self.config.shm_dir / f"borrow_{job.borrow_id}.shm")
        create_shm_file(shm_path, state=REXP_STATE_ACTIVE, checkpointed=False, owner_pid=0, generation=1, mode=0o644)

        # Minimal sanitized environment — NEVER copy root daemon `dict(os.environ)`!
        env: dict[str, str] = {}
        for key in ("PATH", "LANG", "LC_ALL", "TMPDIR"):
            val = os.environ.get(key)
            if val:
                env[key] = val
        if "PATH" not in env:
            env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if pw is not None:
            env["HOME"] = str(pw.pw_dir or "/tmp")
            env["USER"] = str(pw.pw_name)
            env["LOGNAME"] = str(pw.pw_name)
        else:
            for key in ("HOME", "USER", "LOGNAME"):
                val = os.environ.get(key)
                if val:
                    env[key] = val

        # Apply validated user-supplied env overrides
        env.update(job.env or {})

        # Device ordering & GPU visibility (UUID preferred when available, fallback physical index)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = self._gpu_visible_spec(gpu_index)
        env["REXP_GATE_SHM"] = shm_path
        env["REXP_GATE_SOCK"] = str(self.config.gate_socket_path)
        env["REXP_BORROW_ID"] = job.borrow_id

        # NVIDIA #66 mitigation: unconditionally append expandable_segments:False last so it overrides any earlier value
        for alloc_key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
            prev_alloc = env.get(alloc_key, "").strip()
            env[alloc_key] = f"{prev_alloc},expandable_segments:False" if prev_alloc else "expandable_segments:False"

        # Append librexp_gpu_gate.so to END of LD_PRELOAD (preserving RTLD_NEXT for earlier shims)
        gate_lib = find_gate_library(self.config.gate_lib_path)
        if gate_lib is not None:
            prev_preload = env.get("LD_PRELOAD", "").strip()
            env["LD_PRELOAD"] = f"{prev_preload}:{gate_lib}" if prev_preload else str(gate_lib)

        # Safe root-contained O_NOFOLLOW log file open; NEVER fchown a pre-existing foreign user's file!
        if not is_safe_local_log_path(job.log_path, allowed_roots=[self.config.borrow_log_dir]):
            remove_shm(shm_path)
            raise PermissionError(f"Refused to open borrower log outside allowed root: {job.log_path}")
        Path(job.log_path).parent.mkdir(parents=True, exist_ok=True)
        base_flags = (
            os.O_WRONLY
            | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        created_new = False
        try:
            try:
                log_fd = os.open(job.log_path, base_flags | os.O_CREAT | os.O_EXCL, 0o644)
                created_new = True
            except FileExistsError:
                log_fd = os.open(job.log_path, base_flags, 0o644)
        except Exception:
            remove_shm(shm_path)
            raise
        try:
            st = os.fstat(log_fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Refused to open non-regular borrower log file: {job.log_path}")
            if pw is not None:
                if created_new:
                    if hasattr(os, "fchown"):
                        os.fchown(log_fd, int(pw.pw_uid), int(pw.pw_gid))
                elif st.st_uid != int(pw.pw_uid):
                    raise PermissionError(
                        f"Refused to write to log file owned by another user (uid={st.st_uid} != {pw.pw_uid}): {job.log_path}"
                    )
            log_fh = os.fdopen(log_fd, "ab")
        except Exception:
            os.close(log_fd)
            remove_shm(shm_path)
            raise

        popen_kwargs: dict[str, Any] = {
            "cwd": job.workdir if job.workdir and Path(job.workdir).is_dir() else None,
            "env": env,
            "stdout": log_fh,
            "stderr": subprocess.STDOUT,
            "start_new_session": True,
        }

        scope_unit = ""
        use_systemd = self._isolation_mode == "systemd-cgroup"
        setpriv_bin = shutil.which("setpriv") if use_systemd else None
        if use_systemd and pw is not None and setpriv_bin is None:
            _LOG.warning(
                "setpriv unavailable while running as root; falling back from systemd-run to Popen privilege drop for %s",
                job.borrow_id,
            )
            use_systemd = False

        env_file_path: str | None = None
        if use_systemd:
            scope_base = f"rexp-borrow-{job.borrow_id}"
            scope_unit = f"{scope_base}.scope"
            env_dir = Path(self.config.runtime_dir) / "env"
            env_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(env_dir, 0o711)
            except OSError:
                pass
            env_file = self._borrow_script_path(job.borrow_id)
            env_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            try:
                env_file.unlink(missing_ok=True)
                efd = os.open(str(env_file), env_flags, 0o600)
                try:
                    payload = _format_borrow_launch_script(env, job.command).encode("utf-8")
                    view = memoryview(payload)
                    written = 0
                    while written < len(payload):
                        n = os.write(efd, view[written:])
                        if n <= 0:
                            raise OSError("short write on borrower launch script")
                        written += n
                    if pw is not None and hasattr(os, "fchown"):
                        os.fchown(efd, int(pw.pw_uid), int(pw.pw_gid))
                finally:
                    os.close(efd)
                env_file_path = str(env_file)
            except Exception:
                log_fh.close()
                remove_shm(shm_path)
                env_file.unlink(missing_ok=True)
                raise
            argv = _build_systemd_borrow_argv(
                scope_base=scope_base,
                gpu_index=gpu_index,
                command=job.command,
                env_file=env_file_path,
                setpriv_bin=setpriv_bin if pw is not None else None,
                uid=int(pw.pw_uid) if pw is not None else None,
                gid=int(pw.pw_gid) if pw is not None else None,
            )
            # Pass strictly minimal clean root environment to `systemd-run` itself (ZERO user secrets in argv/env).
            popen_kwargs["env"] = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
        else:
            argv = ["/bin/sh", "-c", job.command]
            if pw is not None:
                popen_kwargs["user"] = int(pw.pw_uid)
                popen_kwargs["group"] = int(pw.pw_gid)
                popen_kwargs["extra_groups"] = []

        try:
            proc = subprocess.Popen(argv, **popen_kwargs)
        except Exception:
            log_fh.close()
            remove_shm(shm_path)
            if env_file_path:
                Path(env_file_path).unlink(missing_ok=True)
            raise

        pgid = proc.pid
        if hasattr(os, "getpgid"):
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = proc.pid
        pid_st = _read_proc_starttime(proc.pid)

        now = _now_ms()
        with self._lock:
            job.gpu_index = gpu_index
            job.state = BorrowJobState.RUNNING
            job.pid = proc.pid
            job.pgid = pgid
            job.pid_starttime_ticks = pid_st
            job.cuda_pids = []
            job.cuda_pid_starttimes = {}
            job.shm_path = shm_path
            job.scope_unit = scope_unit
            job.boot_id = _read_host_boot_id()
            job.started_at_ms = job.started_at_ms or now
            job.updated_at_ms = now
            self._procs[job.borrow_id] = proc
            self._log_handles[job.borrow_id] = log_fh
            self._active_borrow_by_gpu[gpu_index] = job.borrow_id
            self.db.upsert_borrow_job(job)
        actual_iso = "systemd-cgroup" if scope_unit else "env-pgid"
        self._record_event(
            gpu_index=gpu_index,
            event="START_BORROW",
            trigger="dispatch",
            borrow_id=job.borrow_id,
            detail=f"Launched borrower pid={proc.pid} isolation={actual_iso}",
        )

    def _terminate_borrower_tree(self, job: BorrowJobRecord) -> None:
        """Terminate the borrower process tree safely without hitting reused/post-reboot PGIDs.

        - When `scope_unit` is present (cgroup-contained), stop/kill strictly via `systemctl`
          against the exact transient scope (NEVER blind `killpg` across reboots).
        - In `env-pgid` mode, verify host `boot_id` matches AND either root `pid` still matches
          its recorded `starttime` OR a live member of `pgid` carries `REXP_BORROW_ID=<id>`.
        """
        scope_unit = str(getattr(job, "scope_unit", "") or "").strip()
        if scope_unit and sys.platform == "linux" and shutil.which("systemctl") is not None:
            for argv in (
                ["systemctl", "kill", "--signal=SIGKILL", scope_unit],
                ["systemctl", "stop", "--no-block", scope_unit],
            ):
                try:
                    subprocess.run(argv, capture_output=True, text=True, timeout=5.0, check=False)
                except Exception as exc:
                    _LOG.debug("systemctl %s failed for %s: %s", argv[1], scope_unit, exc)
            return

        current_boot = _read_host_boot_id()
        if job.boot_id and current_boot and job.boot_id != current_boot:
            return

        kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
        own_pgid: int | None = None
        if hasattr(os, "getpgrp"):
            try:
                own_pgid = os.getpgrp()
            except OSError:
                own_pgid = None

        root_verified = bool(job.pid and _pid_matches_starttime(job.pid, job.pid_starttime_ticks))
        pgid = job.pgid
        pgid_verified = bool(
            sys.platform != "win32"
            and pgid is not None
            and pgid > 1
            and pgid != own_pgid
            and (root_verified or _pgid_has_borrow_member(pgid, job.borrow_id))
        )

        # Snapshot ALL managed borrower PIDs BEFORE issuing any kill so children that called
        # setsid()/setpgid() (separate PGID from job.pgid) are also cleanly terminated,
        # while filtering out foreign UIDs and Slurm job cgroups (P1-18).
        expected_uid: int | None = None
        if root_verified and job.pid:
            expected_uid = _read_proc_uid(int(job.pid))
        if expected_uid is None and job.user and sys.platform == "linux":
            try:
                import pwd

                expected_uid = int(pwd.getpwnam(job.user).pw_uid)
            except (KeyError, ImportError):
                expected_uid = None
        if expected_uid is None and hasattr(os, "geteuid") and os.geteuid() != 0:
            expected_uid = int(os.geteuid())
        managed_pids: set[int] = set(_collect_borrow_env_pids(job.borrow_id, expected_uid=expected_uid))
        if root_verified or pgid_verified:
            managed_pids.update(
                _collect_process_tree_pids(
                    job.pid if root_verified else None,
                    pgid if pgid_verified else None,
                )
            )
            if root_verified and job.pid:
                managed_pids.add(int(job.pid))
        for cp in job.cuda_pids:
            if _pid_matches_starttime(cp, job.cuda_pid_starttimes.get(cp)):
                managed_pids.add(int(cp))
        managed_pids.discard(os.getpid())

        if pgid_verified and pgid is not None and hasattr(os, "killpg"):
            try:
                os.killpg(pgid, kill_sig)
            except ProcessLookupError:
                pass
            except OSError as exc:
                _LOG.debug("os.killpg(%s, %s) failed: %s", pgid, kill_sig, exc)

        for p in sorted(managed_pids):
            try:
                os.kill(p, kill_sig)
            except OSError:
                pass

    def _terminate_borrower_locked(
        self,
        job: BorrowJobRecord,
        *,
        suspend_before_kill: bool,
        gpu_index: int | None = None,
    ) -> bool:
        did_suspend = False
        if job.pid and _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            if suspend_before_kill:
                if job.shm_path and os.path.isfile(job.shm_path):
                    try:
                        write_shm_state(job.shm_path, REXP_STATE_FROZEN_BORROWER)
                    except OSError:
                        pass
                eff_gpu = gpu_index if gpu_index is not None else job.gpu_index
                self._refresh_probe_now()
                borr_vram = self._borrower_vram_mib(eff_gpu, job) if eff_gpu is not None else 0
                headroom = check_memory_headroom(
                    borr_vram,
                    mem_multiplier=self.config.mem_multiplier,
                    mem_reserve_mib=self.config.mem_reserve_mib,
                    meminfo_path=self.config.meminfo_path,
                )
                if not headroom["ok"]:
                    _LOG.warning(
                        "Skipping suspend-before-kill (#53) for %s due to insufficient host memory headroom: %s",
                        job.borrow_id,
                        headroom.get("reason"),
                    )
                elif self.checkpoint.is_available():
                    target_pids = self._find_borrower_cuda_pids(job, eff_gpu)
                    all_ok = bool(target_pids)
                    for pid in target_pids:
                        try:
                            self.checkpoint.suspend(pid)
                        except Exception as exc:
                            all_ok = False
                            _LOG.warning("Suspend-before-kill (#53) on pid=%s failed: %s", pid, exc)
                    did_suspend = all_ok

        # ALWAYS kill systemd scope + process group even if root shell already exited!
        self._terminate_borrower_tree(job)

        with self._lock:
            proc = self._procs.pop(job.borrow_id, None)
            fh = self._log_handles.pop(job.borrow_id, None)
        if proc is not None:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        remove_shm(job.shm_path)
        self._cleanup_borrow_script_locked(job)
        job.shm_path = ""
        job.scope_unit = ""
        return did_suspend

    def _claim_next_borrower_for_gpu(self, gpu_index: int) -> tuple[BorrowJobRecord | None, bool]:
        """Atomically claim the highest-priority eligible FROZEN or QUEUED borrower under `self._lock`.

        Prevents two GPUs from double-dispatching the same unpinned job and avoids dict-iteration races.
        """
        with self._lock:
            if gpu_index in self._active_borrow_by_gpu:
                return None, False
            claimed_ids = set(self._active_borrow_by_gpu.values())
            for job in list(self._borrow_jobs.values()):
                if (
                    job.borrow_id not in claimed_ids
                    and job.state == BorrowJobState.FROZEN
                    and job.auto_requeue
                    and job.gpu_index == gpu_index
                    and _pid_matches_starttime(job.pid, job.pid_starttime_ticks)
                ):
                    self._active_borrow_by_gpu[gpu_index] = job.borrow_id
                    return job, True
            for job in list(self._borrow_jobs.values()):
                if (
                    job.borrow_id not in claimed_ids
                    and job.state == BorrowJobState.QUEUED
                    and (job.gpu_index is None or job.gpu_index == gpu_index)
                ):
                    self._active_borrow_by_gpu[gpu_index] = job.borrow_id
                    job.gpu_index = gpu_index
                    return job, False
            return None, False

    def _has_waiting_borrower_locked(self, gpu_index: int) -> bool:
        with self._lock:
            claimed_ids = set(self._active_borrow_by_gpu.values())
            for job in list(self._borrow_jobs.values()):
                if job.borrow_id in claimed_ids:
                    continue
                if (
                    job.state == BorrowJobState.FROZEN
                    and job.auto_requeue
                    and job.gpu_index == gpu_index
                    and _pid_matches_starttime(job.pid, job.pid_starttime_ticks)
                ):
                    return True
                if job.state == BorrowJobState.QUEUED and (job.gpu_index is None or job.gpu_index == gpu_index):
                    return True
            return False

    def _maybe_dispatch_for_free_gpu_locked(self, gpu_index: int) -> bool:
        if self._stop_event.is_set():
            return False
        if not self._platform_check["eligible"] or not self._has_probed:
            return False
        with self._lock:
            sm = self._ensure_gpu_slot_locked(gpu_index)
            if sm.state != GpuPreemptState.IDLE_FREE:
                return False
            if gpu_index in self._owners or gpu_index in self._active_borrow_by_gpu:
                return False
        if not self._has_waiting_borrower_locked(gpu_index):
            return False
        # Refresh live nvidia-smi processes before checking GPU occupancy so a just-frozen or
        # just-cancelled borrower PID never blocks immediate epilog resume / next dispatch!
        self._refresh_probe_now()
        if self._stop_event.is_set():
            return False
        with self._lock:
            sm = self._ensure_gpu_slot_locked(gpu_index)
            if sm.state != GpuPreemptState.IDLE_FREE:
                return False
            if gpu_index in self._owners or gpu_index in self._active_borrow_by_gpu:
                return False
            ext_procs = [p for p in self._live_procs.get(gpu_index, []) if int(p.get("pid") or 0) > 0]
            if ext_procs:
                return False

        job, was_frozen = self._claim_next_borrower_for_gpu(gpu_index)
        if job is None:
            return False

        with self._lock:
            sm = self._ensure_gpu_slot_locked(gpu_index)
            if self._stop_event.is_set() or sm.state != GpuPreemptState.IDLE_FREE or gpu_index in self._owners:
                if self._active_borrow_by_gpu.get(gpu_index) == job.borrow_id:
                    self._active_borrow_by_gpu.pop(gpu_index, None)
                if not was_frozen:
                    job.gpu_index = None
                return False
            sm.transition(GpuPreemptState.BORROWED_FROM_FREE, reason=f"dispatch:{job.borrow_id}")

        try:
            if was_frozen:
                self._resume_borrower_locked(job, gpu_index)
            else:
                self._launch_borrower_locked(job, gpu_index)
            return True
        except Exception as exc:
            _LOG.warning("Dispatch borrower %s on free GPU %d failed: %s", job.borrow_id, gpu_index, exc)
            with self._lock:
                if self._active_borrow_by_gpu.get(gpu_index) == job.borrow_id:
                    self._active_borrow_by_gpu.pop(gpu_index, None)
                sm = self._ensure_gpu_slot_locked(gpu_index)
                if sm.state == GpuPreemptState.BORROWED_FROM_FREE:
                    sm.transition(GpuPreemptState.IDLE_FREE, reason="dispatch_failed")
                job.state = BorrowJobState.FAILED
                job.pid = None
                job.pgid = None
                job.pid_starttime_ticks = None
                job.cuda_pids = []
                job.cuda_pid_starttimes = {}
                job.last_error = str(exc)
                job.finished_at_ms = _now_ms()
                job.updated_at_ms = job.finished_at_ms
                self.db.upsert_borrow_job(job)
                self._prune_terminal_jobs_locked()
            return False

    def _dispatch_available_free_gpus(self) -> None:
        with self._lock:
            gpu_indices = sorted(self._machines.keys())
        for g_idx in gpu_indices:
            with self._get_gpu_lock(g_idx):
                self._maybe_dispatch_for_free_gpu_locked(g_idx)

    # ------------------------------------------------------------------
    # Periodic poll, reaper & State B lending
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.config.poll_interval_s):
            try:
                self.poll_once()
            except Exception as exc:
                _LOG.warning("Preempt poll tick failed: %s", exc)

    def _reap_single_borrower_locked(self, job: BorrowJobRecord) -> bool:
        with self._lock:
            proc = self._procs.get(job.borrow_id)
        rc: int | None = None
        if proc is not None:
            rc = proc.poll()
            if rc is None:
                return False
            with self._lock:
                self._procs.pop(job.borrow_id, None)
        elif job.pid and _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            return False
        else:
            rc = 0 if job.state == BorrowJobState.COMPLETED else -1

        # Terminate any lingering background/setsid children in the borrower's scope/pgrp!
        self._terminate_borrower_tree(job)
        with self._lock:
            fh = self._log_handles.pop(job.borrow_id, None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        remove_shm(job.shm_path)
        self._cleanup_borrow_script_locked(job)
        now = _now_ms()
        with self._lock:
            job.shm_path = ""
            job.scope_unit = ""
            job.state = BorrowJobState.COMPLETED if rc == 0 else BorrowJobState.FAILED
            if rc != 0 and not job.last_error:
                job.last_error = f"exited_with_code_{rc}"
            job.pid = None
            job.pgid = None
            job.pid_starttime_ticks = None
            job.cuda_pids = []
            job.cuda_pid_starttimes = {}
            job.finished_at_ms = now
            job.updated_at_ms = now
            self.db.upsert_borrow_job(job)
            self._prune_terminal_jobs_locked()
        self._record_event(
            gpu_index=job.gpu_index,
            event="BORROW_FINISHED",
            trigger="reaper",
            borrow_id=job.borrow_id,
            detail=f"Borrower exited rc={rc} state={job.state.value}",
        )
        return True

    def _borrower_vram_mib(self, gpu_index: int, job: BorrowJobRecord | int | None) -> int:
        if job is None:
            return 0
        if isinstance(job, int):
            tree_set = {job}
        else:
            tree_set = set(self._borrower_tree_pids(job))
            if job.pid:
                tree_set.add(int(job.pid))
        with self._lock:
            live_list = list(self._live_procs.get(gpu_index, []))
            gpu_used = int((self._live_gpus.get(gpu_index) or {}).get("memUsedMiB") or 0)
        total = 0
        matched = False
        for proc in live_list:
            if int(proc.get("pid") or 0) in tree_set:
                total += int(proc.get("usedMemoryMiB") or 0)
                matched = True
        if matched:
            return total
        return gpu_used

    def _try_lend_owner_gpu_locked(self, gpu_index: int, owner: OwnerRecord) -> bool:
        if self._stop_event.is_set():
            return False
        if not self._platform_check["eligible"]:
            return False
        # Always refresh live nvidia-smi processes before lending so previously frozen borrowers
        # from an earlier reclaim cycle do not leave stale PIDs in `_live_procs`!
        self._refresh_probe_now()
        if self._stop_event.is_set():
            return False
        with self._lock:
            sm = self._ensure_gpu_slot_locked(gpu_index)
            if sm.state != GpuPreemptState.OWNER_ACTIVE or owner.lent:
                return False
            live_gpu_procs = list(self._live_procs.get(gpu_index, []))

        eligible, _reason = owner.is_lending_eligible()
        if not eligible:
            return False
        if not owner.pid or not _pid_matches_starttime(owner.pid, owner.pid_starttime_ticks):
            return False
        if not self.checkpoint.is_available():
            return False
        if not self._has_waiting_borrower_locked(gpu_index):
            return False

        # Hard fuse: verify librexp_gpu_gate is actually loaded in owner's /proc/<pid>/maps!
        if sys.platform == "linux" and not self.config.skip_gate_maps_check:
            if not _proc_has_gate_loaded(owner.pid):
                _LOG.warning(
                    "Refusing State B lend on GPU %d: librexp_gpu_gate not loaded in owner pid=%s",
                    gpu_index,
                    owner.pid,
                )
                return False

        # Hard fuse: refuse lending if ANY other live compute PID occupies the owner's GPU!
        for p in live_gpu_procs:
            cand_pid = int(p.get("pid") or 0)
            if cand_pid > 0 and cand_pid != owner.pid and _pid_alive(cand_pid):
                _LOG.warning(
                    "Refusing State B lend on GPU %d: other compute pid=%d present alongside owner pid=%s",
                    gpu_index,
                    cand_pid,
                    owner.pid,
                )
                return False

        # Host MemAvailable headroom fuse
        headroom = check_memory_headroom(
            owner.vram_mib,
            mem_multiplier=self.config.mem_multiplier,
            mem_reserve_mib=self.config.mem_reserve_mib,
            meminfo_path=self.config.meminfo_path,
        )
        if not headroom["ok"]:
            return False

        # Owner cgroup v2 memory headroom fuse (when owner runs inside a finite memory.max cgroup)
        cg_avail = read_proc_cgroup_mem_available_mib(owner.pid)
        if cg_avail is not None:
            cg_needed = int(self.config.mem_multiplier * max(0, int(owner.vram_mib))) + 1024
            if cg_avail < cg_needed:
                _LOG.warning(
                    "Refusing State B lend on GPU %d: owner pid=%s cgroup memory headroom %dMiB < %dMiB",
                    gpu_index,
                    owner.pid,
                    cg_avail,
                    cg_needed,
                )
                return False

        # Step 1: Bump lend generation & flip owner shm to LENT_OWNER (1) with checkpointed=0 BEFORE inspecting/checkpointing
        next_gen = (int(owner.generation) + 1) & 0xFFFFFFFF
        if next_gen == 0:
            next_gen = 1
        with self._lock:
            owner.generation = next_gen
            self.db.upsert_owner(owner)
        write_shm_state(owner.shm_path, REXP_STATE_LENT_OWNER, checkpointed=False, generation=next_gen)
        needs_ckpt = True
        owner_in_live_procs = any(int(p.get("pid") or 0) == int(owner.pid) for p in live_gpu_procs)
        if owner.vram_mib == 0 and not owner_in_live_procs:
            # Pure-CPU State A owner (0 MiB, not in nvidia-smi compute apps):
            # verify via --get-state. Real NVIDIA 580+ `cuda-checkpoint --get-state` exits rc=1 with
            # `Error getting process state ...: "initialization error"` (CUDA_ERROR_NOT_INITIALIZED)
            # when the process has not created a CUDA context yet; any other error MUST fail safe!
            try:
                ck_state = self.checkpoint.get_state(owner.pid)
                if ck_state in ("", "none", "no_cuda", "not_initialized"):
                    needs_ckpt = False
            except Exception as exc:
                if _is_cuda_not_initialized_error(exc):
                    needs_ckpt = False
                else:
                    _LOG.warning(
                        "Aborting State B lend on GPU %d: cuda-checkpoint --get-state failed for pid=%s: %s",
                        gpu_index,
                        owner.pid,
                        exc,
                    )
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                    self._trackers[gpu_index].record_reclaim(time.monotonic())
                    return False

        if needs_ckpt:
            # Mark checkpointed=1 in shm BEFORE calling cuda-checkpoint so even a crash mid-checkpoint
            # guarantees Owner gate can NEVER fail-open into libcuda.so.1 (#59 SIGSEGV)!
            write_shm_state(owner.shm_path, REXP_STATE_LENT_OWNER, checkpointed=True, generation=next_gen)
            try:
                self.checkpoint.suspend(owner.pid)
            except Exception as exc:
                _LOG.warning("Failed to checkpoint owner pid=%s on GPU %d: %s", owner.pid, gpu_index, exc)
                safe_to_clear = False
                state_info = "unknown"
                try:
                    ck_after = self.checkpoint.get_state(owner.pid)
                    state_info = ck_after or "empty"
                    if ck_after == "running":
                        safe_to_clear = True
                    elif ck_after == "locked":
                        self.checkpoint.unlock(owner.pid)
                        ck_verify = self.checkpoint.get_state(owner.pid)
                        state_info = f"locked->{ck_verify or 'empty'}"
                        if ck_verify == "running":
                            safe_to_clear = True
                except Exception as probe_exc:
                    state_info = f"probe_err:{probe_exc}"

                if safe_to_clear:
                    with self._lock:
                        owner.lent = False
                        owner.checkpointed = False
                        self.db.upsert_owner(owner)
                    write_shm_state(owner.shm_path, REXP_STATE_ACTIVE, checkpointed=False)
                    self._trackers[gpu_index].record_reclaim(time.monotonic())
                    return False

                # Driver may still be checkpointed/locked or state is uncertain:
                # KEEP shm=LENT_OWNER(checkpointed=1) and GPU state=BORROWED_FROM_OWNER (no borrower)
                # so the next ACQUIRE safely restores Owner instead of #59 SIGSEGV!
                try:
                    write_shm_state(owner.shm_path, REXP_STATE_LENT_OWNER, checkpointed=True, generation=next_gen)
                except OSError:
                    pass
                with self._lock:
                    owner.lent = True
                    owner.checkpointed = True
                    self.db.upsert_owner(owner)
                    sm = self._ensure_gpu_slot_locked(gpu_index)
                    if sm.state != GpuPreemptState.DISABLED:
                        if sm.can_transition(GpuPreemptState.BORROWED_FROM_OWNER):
                            sm.transition(GpuPreemptState.BORROWED_FROM_OWNER, reason="owner_suspend_uncertain")
                        else:
                            sm.state = GpuPreemptState.BORROWED_FROM_OWNER
                self._record_event(
                    gpu_index=gpu_index,
                    event="OWNER_SUSPEND_UNCERTAIN",
                    trigger="idle_cycle_tracker",
                    owner_job_id=owner.job_id,
                    detail=(
                        f"Owner pid={owner.pid} suspend failed with uncertain driver state ({state_info}); "
                        f"kept shm=LENT_OWNER(checkpointed=1): {exc}"
                    ),
                )
                self._trackers[gpu_index].record_reclaim(time.monotonic())
                return False

        with self._lock:
            owner.lent = True
            owner.checkpointed = needs_ckpt
            self.db.upsert_owner(owner)
            sm = self._ensure_gpu_slot_locked(gpu_index)
            sm.transition(GpuPreemptState.BORROWED_FROM_OWNER, reason=f"owner_idle_lent:{owner.job_id}")

        if self._stop_event.is_set():
            self.reclaim_gpu(gpu_index, reason="daemon_shutdown", trigger="daemon_shutdown", _gpu_resolved=True)
            return False

        job, was_frozen = self._claim_next_borrower_for_gpu(gpu_index)
        if job is None:
            # Nobody waiting anymore — restore owner immediately
            self.reclaim_gpu(gpu_index, reason="no_borrower_waiting", trigger="internal", _gpu_resolved=True)
            return False

        try:
            if was_frozen:
                self._resume_borrower_locked(job, gpu_index)
            else:
                self._launch_borrower_locked(job, gpu_index)
        except Exception as exc:
            _LOG.warning("Borrower launch on lent GPU %d failed: %s", gpu_index, exc)
            with self._lock:
                if self._active_borrow_by_gpu.get(gpu_index) == job.borrow_id:
                    self._active_borrow_by_gpu.pop(gpu_index, None)
                job.state = BorrowJobState.FAILED
                job.pid = None
                job.pgid = None
                job.pid_starttime_ticks = None
                job.cuda_pids = []
                job.cuda_pid_starttimes = {}
                job.last_error = str(exc)
                job.finished_at_ms = _now_ms()
                job.updated_at_ms = job.finished_at_ms
                self.db.upsert_borrow_job(job)
                self._prune_terminal_jobs_locked()
            self.reclaim_gpu(gpu_index, reason="borrower_launch_failed", trigger="internal", _gpu_resolved=True)
            return False

        self._record_event(
            gpu_index=gpu_index,
            event="LEND_OWNER_GPU",
            trigger="idle_cycle_tracker",
            borrow_id=job.borrow_id,
            owner_job_id=owner.job_id,
            detail=f"Lent Owner GPU {gpu_index} (vram={owner.vram_mib}MiB) to borrower {job.borrow_id}",
        )
        return True

    def poll_once(self) -> None:
        """Execute one deterministic poll/reap/idle-check/dispatch pass."""
        if self._stop_event.is_set():
            return
        gpus, procs, probe_ok = self.gpu_probe.probe()
        procs_by_gpu: dict[int, list[dict[str, Any]]] = {}
        if probe_ok:
            for p in procs:
                procs_by_gpu.setdefault(int(p["gpuIndex"]), []).append(p)

        with self._lock:
            if probe_ok:
                for g in gpus:
                    idx = int(g["index"])
                    self._live_gpus[idx] = g
                    self._ensure_gpu_slot_locked(idx)
                self._live_procs = procs_by_gpu
                self._has_probed = True
            gpu_indices = sorted(self._machines.keys())
            frozen_snapshot = [
                j for j in self._borrow_jobs.values() if j.state == BorrowJobState.FROZEN
            ]

        # Reap dead FROZEN borrowers (even if probe failed)
        for fjob in frozen_snapshot:
            if self._stop_event.is_set():
                return
            try:
                if not _pid_matches_starttime(fjob.pid, fjob.pid_starttime_ticks):
                    target_g = fjob.gpu_index
                    if target_g is not None:
                        with self._get_gpu_lock(target_g):
                            self._reap_dead_frozen_borrower(fjob)
                    else:
                        self._reap_dead_frozen_borrower(fjob)
            except Exception:
                _LOG.exception("Preempt poll_once failed reaping frozen borrower %s", fjob.borrow_id)

        now_mono = time.monotonic()

        for g_idx in gpu_indices:
            if self._stop_event.is_set():
                break
            try:
                with self._get_gpu_lock(g_idx):
                    if self._stop_event.is_set():
                        break
                    with self._lock:
                        sm = self._ensure_gpu_slot_locked(g_idx)
                        active_bid = self._active_borrow_by_gpu.get(g_idx)
                        active_job = self._borrow_jobs.get(active_bid) if active_bid else None

                    # 1. Reap active borrower if it exited
                    if active_job is not None and self._reap_single_borrower_locked(active_job):
                        with self._lock:
                            self._active_borrow_by_gpu.pop(g_idx, None)
                            cur_st = sm.state
                            if cur_st == GpuPreemptState.BORROWED_FROM_FREE:
                                sm.transition(GpuPreemptState.IDLE_FREE, reason="borrow_completed")
                        if cur_st == GpuPreemptState.BORROWED_FROM_OWNER:
                            next_job, was_frozen = self._claim_next_borrower_for_gpu(g_idx)
                            if next_job is not None:
                                try:
                                    if was_frozen:
                                        self._resume_borrower_locked(next_job, g_idx)
                                    else:
                                        self._launch_borrower_locked(next_job, g_idx)
                                except Exception:
                                    with self._lock:
                                        if self._active_borrow_by_gpu.get(g_idx) == next_job.borrow_id:
                                            self._active_borrow_by_gpu.pop(g_idx, None)
                                    self.reclaim_gpu(
                                        g_idx,
                                        reason="next_borrow_failed",
                                        trigger="reaper",
                                        _gpu_resolved=True,
                                    )
                            else:
                                self.reclaim_gpu(
                                    g_idx,
                                    reason="borrow_completed",
                                    trigger="reaper",
                                    _gpu_resolved=True,
                                )

                    # 1b. Reconcile dead owner.pid across ALL owner states (OWNER_ACTIVE,
                    #     BORROWED_FROM_OWNER, RECLAIMING) even when nvidia-smi probe fails!
                    with self._lock:
                        owner_reap = self._owners.get(g_idx)
                        sm_state_reap = sm.state
                        has_active_borr_reap = g_idx in self._active_borrow_by_gpu
                    if (
                        owner_reap is not None
                        and sm_state_reap
                        in (
                            GpuPreemptState.OWNER_ACTIVE,
                            GpuPreemptState.BORROWED_FROM_OWNER,
                            GpuPreemptState.RECLAIMING,
                        )
                        and owner_reap.pid is not None
                        and not _pid_matches_starttime(owner_reap.pid, owner_reap.pid_starttime_ticks)
                    ):
                        # Multi-step Slurm job safety: clear exited owner PID & checkpointed bit
                        # so neither BORROWED_FROM_OWNER nor RECLAIMING can ever wedge on a dead PID.
                        if has_active_borr_reap and sm_state_reap in (
                            GpuPreemptState.BORROWED_FROM_OWNER,
                            GpuPreemptState.RECLAIMING,
                        ):
                            if owner_reap.shm_path and os.path.isfile(owner_reap.shm_path):
                                try:
                                    write_shm_state(
                                        owner_reap.shm_path,
                                        REXP_STATE_LENT_OWNER,
                                        checkpointed=False,
                                        owner_pid=0,
                                    )
                                except OSError:
                                    pass
                            with self._lock:
                                owner_reap.pid = None
                                owner_reap.pgid = None
                                owner_reap.pid_starttime_ticks = None
                                owner_reap.checkpointed = False
                                owner_reap.vram_mib = 0
                                self._trackers[g_idx].reset(owner_pid=None)
                                self._last_decisions.pop(g_idx, None)
                                if g_idx in self._active_borrow_by_gpu:
                                    owner_reap.lent = True
                                    if sm.state in (
                                        GpuPreemptState.BORROWED_FROM_OWNER,
                                        GpuPreemptState.RECLAIMING,
                                    ):
                                        sm.state = GpuPreemptState.BORROWED_FROM_OWNER
                                else:
                                    owner_reap.lent = False
                                    if owner_reap.shm_path and os.path.isfile(owner_reap.shm_path):
                                        try:
                                            write_shm_state(
                                                owner_reap.shm_path,
                                                REXP_STATE_ACTIVE,
                                                checkpointed=False,
                                                owner_pid=0,
                                            )
                                        except OSError:
                                            pass
                                    if sm.state in (
                                        GpuPreemptState.BORROWED_FROM_OWNER,
                                        GpuPreemptState.RECLAIMING,
                                    ):
                                        if sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                                            sm.transition(GpuPreemptState.OWNER_ACTIVE, reason="owner_pid_exited")
                                        else:
                                            sm.state = GpuPreemptState.OWNER_ACTIVE
                                self.db.upsert_owner(owner_reap)
                        else:
                            if owner_reap.shm_path and os.path.isfile(owner_reap.shm_path):
                                try:
                                    write_shm_state(
                                        owner_reap.shm_path,
                                        REXP_STATE_ACTIVE,
                                        checkpointed=False,
                                        owner_pid=0,
                                    )
                                except OSError:
                                    pass
                            with self._lock:
                                owner_reap.pid = None
                                owner_reap.pgid = None
                                owner_reap.pid_starttime_ticks = None
                                owner_reap.lent = False
                                owner_reap.checkpointed = False
                                owner_reap.vram_mib = 0
                                self._trackers[g_idx].reset(owner_pid=None)
                                self._last_decisions.pop(g_idx, None)
                                if sm.state in (GpuPreemptState.BORROWED_FROM_OWNER, GpuPreemptState.RECLAIMING):
                                    if g_idx in self._active_borrow_by_gpu:
                                        sm.state = GpuPreemptState.BORROWED_FROM_OWNER
                                        owner_reap.lent = True
                                        if owner_reap.shm_path and os.path.isfile(owner_reap.shm_path):
                                            try:
                                                write_shm_state(
                                                    owner_reap.shm_path,
                                                    REXP_STATE_LENT_OWNER,
                                                    checkpointed=False,
                                                    owner_pid=0,
                                                )
                                            except OSError:
                                                pass
                                    elif sm.can_transition(GpuPreemptState.OWNER_ACTIVE):
                                        sm.transition(GpuPreemptState.OWNER_ACTIVE, reason="owner_pid_exited")
                                    else:
                                        sm.state = GpuPreemptState.OWNER_ACTIVE
                                self.db.upsert_owner(owner_reap)

                    # If probe failed, NEVER overwrite live_procs, NEVER un-disable external_process GPUs,
                    # and NEVER initiate new lending or dispatch!
                    if not probe_ok:
                        continue

                    # 2. Protect unenrolled external GPU processes across ALL GPUs
                    with self._lock:
                        owner = self._owners.get(g_idx)
                        active_bid_now = self._active_borrow_by_gpu.get(g_idx)
                        active_borr_now = self._borrow_jobs.get(active_bid_now) if active_bid_now else None
                        frozen_on_gpu = [
                            j
                            for j in self._borrow_jobs.values()
                            if j.state == BorrowJobState.FROZEN and j.gpu_index == g_idx
                        ]

                    managed_pids: set[int] = set()
                    if owner is not None and owner.pid:
                        managed_pids.add(int(owner.pid))
                        managed_pids.update(_collect_process_tree_pids(owner.pid, owner.pgid))
                    borr_tree_pids: set[int] = set()
                    if active_borr_now is not None and active_borr_now.pid:
                        borr_tree_pids.update(self._borrower_tree_pids(active_borr_now))
                        borr_tree_pids.add(int(active_borr_now.pid))
                        managed_pids.update(borr_tree_pids)
                    for fjob in frozen_on_gpu:
                        if fjob.pid:
                            managed_pids.add(int(fjob.pid))
                        for cpid in fjob.cuda_pids:
                            managed_pids.add(int(cpid))

                    if active_borr_now is not None and active_borr_now.state == BorrowJobState.RUNNING and active_borr_now.pid:
                        live_borr_cuda: list[int] = []
                        for p in procs_by_gpu.get(g_idx, []):
                            cand_pid = int(p.get("pid") or 0)
                            if cand_pid <= 0:
                                continue
                            if cand_pid in borr_tree_pids or any(
                                _is_pid_or_descendant(cand_pid, bp) for bp in borr_tree_pids
                            ):
                                live_borr_cuda.append(cand_pid)
                        live_borr_cuda = sorted(set(live_borr_cuda))
                        live_borr_sts: dict[int, int] = {}
                        for cp in live_borr_cuda:
                            st_ticks = _read_proc_starttime(cp)
                            if st_ticks is not None:
                                live_borr_sts[cp] = st_ticks
                        with self._lock:
                            if (
                                active_borr_now.state == BorrowJobState.RUNNING
                                and self._active_borrow_by_gpu.get(g_idx) == active_borr_now.borrow_id
                                and (
                                    active_borr_now.cuda_pids != live_borr_cuda
                                    or active_borr_now.cuda_pid_starttimes != live_borr_sts
                                )
                            ):
                                active_borr_now.cuda_pids = live_borr_cuda
                                active_borr_now.cuda_pid_starttimes = live_borr_sts
                                active_borr_now.updated_at_ms = _now_ms()
                                self.db.upsert_borrow_job(active_borr_now)

                    ext_pids: list[int] = []
                    for p in procs_by_gpu.get(g_idx, []):
                        cand_pid = int(p.get("pid") or 0)
                        if cand_pid <= 0:
                            continue
                        if cand_pid in managed_pids:
                            continue
                        if any(_is_pid_or_descendant(cand_pid, mp) for mp in managed_pids):
                            continue
                        if _is_slurm_job_pid(cand_pid):
                            continue
                        ext_pids.append(cand_pid)

                    # Decouple `external_process_exited` recovery from `owner is None` so a Slurm owner
                    # that arrived while GPU was temporarily DISABLED never deadlocks in DISABLED!
                    if not ext_pids:
                        with self._lock:
                            self._ext_proc_streak.pop(g_idx, None)
                            if (
                                sm.state == GpuPreemptState.DISABLED
                                and (sm.disabled_reason or "").startswith("external_process:")
                                and self.config.is_gpu_allowed(g_idx)
                            ):
                                sm.transition(GpuPreemptState.IDLE_FREE, reason="external_process_exited")
                                if owner is not None:
                                    sm.transition(
                                        GpuPreemptState.OWNER_ACTIVE,
                                        reason="external_process_exited_owner_active",
                                    )
                    else:
                        with self._lock:
                            should_confirm_ext = (
                                owner is None
                                and sm.state in (GpuPreemptState.IDLE_FREE, GpuPreemptState.BORROWED_FROM_FREE)
                            )
                            was_borrowed_from_free = sm.state == GpuPreemptState.BORROWED_FROM_FREE
                            reached_confirm = False
                            if should_confirm_ext:
                                streak = self._ext_proc_streak.get(g_idx, 0) + 1
                                self._ext_proc_streak[g_idx] = streak
                                if streak >= self._external_confirm_ticks:
                                    self._ext_proc_streak.pop(g_idx, None)
                                    reached_confirm = True
                        if should_confirm_ext:
                            if reached_confirm:
                                if was_borrowed_from_free and active_borr_now is not None:
                                    self.reclaim_gpu(
                                        g_idx,
                                        reason=f"external_process:pid={ext_pids[0]}",
                                        trigger="external_process",
                                        terminate_borrower=True,
                                        _gpu_resolved=True,
                                    )
                                with self._lock:
                                    if sm.can_transition(GpuPreemptState.DISABLED):
                                        sm.transition(
                                            GpuPreemptState.DISABLED,
                                            reason=f"external_process:pid={ext_pids[0]}",
                                            disabled_reason=f"external_process:pid={ext_pids[0]}",
                                        )
                                    else:
                                        sm.state = GpuPreemptState.DISABLED
                                        sm.disabled_reason = f"external_process:pid={ext_pids[0]}"
                                self._record_event(
                                    gpu_index=g_idx,
                                    event="EXTERNAL_PROCESS_PROTECTED",
                                    trigger="gpu_probe",
                                    detail=f"Detected unenrolled external PID {ext_pids[0]} on GPU {g_idx}; evicted borrower and disabled borrowing",
                                )
                            # Either disabled now or still within confirmation streak: never dispatch a borrower!
                            continue

                    # 3. Check owner telemetry & State B lending
                    with self._lock:
                        live_g = dict(self._live_gpus.get(g_idx) or {})
                        sm_state_now = sm.state
                    if owner is not None and sm_state_now == GpuPreemptState.OWNER_ACTIVE:
                        # Bind owner.pid from live compute procs verifying UID + Slurm cgroup/job_id!
                        if owner.pid is None:
                            for p in procs_by_gpu.get(g_idx, []):
                                cand_pid = int(p.get("pid") or 0)
                                if cand_pid <= 0:
                                    continue
                                cand_uid = _read_proc_uid(cand_pid)
                                if sys.platform == "linux" and (cand_uid is None or cand_uid != owner.uid):
                                    continue
                                matched_jid = _verify_proc_slurm_job_id(cand_pid, expected_job_id=owner.job_id)
                                if matched_jid == owner.job_id:
                                    with self._lock:
                                        owner.pid = cand_pid
                                        owner.pid_starttime_ticks = _read_proc_starttime(cand_pid)
                                        if hasattr(os, "getpgid"):
                                            try:
                                                owner.pgid = os.getpgid(cand_pid)
                                            except OSError:
                                                owner.pgid = cand_pid
                                        self.db.upsert_owner(owner)
                                    break
                        vram = int(live_g.get("memUsedMiB") or 0)
                        util = float(live_g.get("util") or 0.0)
                        with self._lock:
                            owner.vram_mib = vram
                            decision = self._trackers[g_idx].update(now_mono, util, vram, owner_pid=owner.pid)
                            self._last_decisions[g_idx] = decision
                        if not self._stop_event.is_set() and decision.should_lend and not ext_pids:
                            self._try_lend_owner_gpu_locked(g_idx, owner)

                    # 4. Dispatch waiting borrowers on IDLE_FREE GPUs (State A)
                    with self._lock:
                        sm_state_dispatch = sm.state
                    if not self._stop_event.is_set() and sm_state_dispatch == GpuPreemptState.IDLE_FREE and not ext_pids:
                        self._maybe_dispatch_for_free_gpu_locked(g_idx)
            except Exception:
                _LOG.exception("Preempt poll_once failed for GPU %d; continuing with remaining GPUs", g_idx)

    def _reap_dead_frozen_borrower(self, job: BorrowJobRecord) -> None:
        if job.state != BorrowJobState.FROZEN:
            return
        if _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
            return
        self._terminate_borrower_tree(job)
        with self._lock:
            self._procs.pop(job.borrow_id, None)
            fh = self._log_handles.pop(job.borrow_id, None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        remove_shm(job.shm_path)
        self._cleanup_borrow_script_locked(job)
        now = _now_ms()
        with self._lock:
            if job.state != BorrowJobState.FROZEN:
                return
            job.shm_path = ""
            job.scope_unit = ""
            job.state = BorrowJobState.FAILED
            job.pid = None
            job.pgid = None
            job.pid_starttime_ticks = None
            job.cuda_pids = []
            job.cuda_pid_starttimes = {}
            job.last_error = job.last_error or "frozen_borrower_exited"
            job.finished_at_ms = now
            job.updated_at_ms = now
            self.db.upsert_borrow_job(job)
            self._prune_terminal_jobs_locked()
        self._record_event(
            gpu_index=job.gpu_index,
            event="BORROW_FINISHED",
            trigger="reaper",
            borrow_id=job.borrow_id,
            detail="Reaped dead frozen borrower",
        )

    # ------------------------------------------------------------------
    # Status snapshot (matches Hub `/api/preemption/status` contract)
    # ------------------------------------------------------------------

    def get_active_borrower_pids(self) -> list[int]:
        with self._lock:
            active_jobs = [
                j for j in self._borrow_jobs.values()
                if j.state in (BorrowJobState.RUNNING, BorrowJobState.FROZEN) and j.pid
            ]
        pids: set[int] = set()
        for job in active_jobs:
            tree = self._borrower_tree_pids(job)
            if tree:
                pids.update(tree)
            elif job.pid and _pid_matches_starttime(job.pid, job.pid_starttime_ticks):
                pids.add(int(job.pid))
            for cp in job.cuda_pids:
                if _pid_matches_starttime(cp, job.cuda_pid_starttimes.get(cp)):
                    pids.add(int(cp))
        return sorted(pids)

    def get_status(self) -> dict[str, Any]:
        mem_avail = read_mem_available_mib(self.config.meminfo_path)
        self._platform_check = check_platform_eligibility(
            cuda_checkpoint_bin=self.config.cuda_checkpoint_bin,
            gate_lib_path=self.config.gate_lib_path,
        )

        # Compute full live borrower process trees outside self._lock
        with self._lock:
            active_jobs_snap = [
                j for j in self._borrow_jobs.values()
                if j.state in (BorrowJobState.RUNNING, BorrowJobState.FROZEN) and j.pid
            ]
        tree_by_bid: dict[str, list[int]] = {}
        all_active_pids: set[int] = set()
        for j in active_jobs_snap:
            tree = self._borrower_tree_pids(j)
            if not tree and j.pid and _pid_matches_starttime(j.pid, j.pid_starttime_ticks):
                tree = [int(j.pid)]
            for cp in j.cuda_pids:
                if cp not in tree and _pid_matches_starttime(cp, j.cuda_pid_starttimes.get(cp)):
                    tree.append(int(cp))
            tree = sorted(set(tree))
            tree_by_bid[j.borrow_id] = tree
            all_active_pids.update(tree)

        with self._lock:
            gpu_items: list[dict[str, Any]] = []
            for idx in sorted(self._machines.keys()):
                sm = self._machines[idx]
                owner = self._owners.get(idx)
                borr_id = self._active_borrow_by_gpu.get(idx)
                borr = self._borrow_jobs.get(borr_id) if borr_id else None
                dec = self._last_decisions.get(idx)
                reclaim_info = self._last_reclaim_info.get(idx)

                eligible = sm.state != GpuPreemptState.DISABLED and bool(self._platform_check["eligible"])
                disabled_reason = sm.disabled_reason or self._platform_check.get("reason")
                if owner is not None and eligible:
                    owner_ok, owner_reason = owner.is_lending_eligible()
                    if not owner_ok:
                        eligible = False
                        disabled_reason = owner_reason

                borr_tree = tree_by_bid.get(borr.borrow_id, []) if borr else []
                gpu_items.append(
                    {
                        "index": idx,
                        "state": sm.state.value,
                        "eligible": eligible,
                        "disabledReason": disabled_reason,
                        "ownerJobId": owner.job_id if owner else None,
                        "ownerPid": owner.pid if owner else None,
                        "ownerVramMiB": owner.vram_mib if owner else 0,
                        "ownerIdleStreakSec": dec.idle_streak_s if (owner is not None and dec is not None) else 0.0,
                        "effectiveMinIdleSec": dec.effective_threshold_s if (owner is not None and dec is not None) else self.config.min_idle_s,
                        "predictedIdleSec": dec.predicted_idle_s if (owner is not None and dec is not None) else None,
                        "borrowerJobId": borr.borrow_id if borr else None,
                        "borrowerName": borr.name if borr else None,
                        "borrowerPid": borr.pid if borr else None,
                        "borrowerPids": borr_tree,
                        "borrowerState": borr.state.value if borr else None,
                        "lastReclaimMs": reclaim_info[0] if reclaim_info else None,
                        "lastReclaimTrigger": reclaim_info[1] if reclaim_info else None,
                    }
                )

            jobs_out = [j.to_api_dict() for j in self._borrow_jobs.values()]

        events_out = [e.to_api_dict() for e in self.db.list_events(limit=50)]
        return {
            "nodeId": self.node_id,
            "slurmNode": self.slurm_node,
            "available": True,
            "isolationMode": self._isolation_mode,
            "memAvailableMiB": mem_avail,
            "memReserveMiB": self.config.mem_reserve_mib,
            "memMultiplier": self.config.mem_multiplier,
            "cudaCheckpointAvailable": bool(self._platform_check["cudaCheckpointAvailable"]),
            "gateLibAvailable": bool(self._platform_check["gateLibAvailable"]),
            "error": self._platform_check.get("reason"),
            "activeBorrowerPids": sorted(all_active_pids),
            "gpus": gpu_items,
            "borrowJobs": jobs_out,
            "recentEvents": events_out,
        }
