"""Canonical domain contracts, envelopes, job FSM, and security validators.

Design draws on:
- `web/src/types.ts` (the unified web UI) for frontend-compatible snapshots; the transitional
  Node `monitor/` server was removed in Stage 2b and its snapshot shape lives on here
- `handfree-ssh-mcp` (`src/contracts/envelope.ts` & `src/contracts/job.ts`) for unified
  response envelopes and a single generic job finite state machine
"""
from __future__ import annotations

from dataclasses import dataclass, field
import errno
import math
import os
from pathlib import Path
import posixpath
import re
import shlex
import stat
import time
from typing import Any, Literal, Mapping, Sequence

# ---------------------------------------------------------------------------
# Unified response envelopes
# ---------------------------------------------------------------------------


def ok_envelope(
    data: Any = None,
    *,
    message: str = "ok",
    job_id: str | None = None,
    state: str | None = None,
    next_action: str | None = None,
    details: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a standardized success response envelope."""
    payload: dict[str, Any] = {"ok": True, "message": str(message)}
    if job_id is not None:
        payload["jobId"] = str(job_id)
    if state is not None:
        if state not in JOB_STATES:
            raise ValueError(f"Unknown job state: {state!r}")
        payload["state"] = state
    if next_action is not None:
        payload["next"] = str(next_action)
    if data is not None:
        payload["data"] = data
    if details is not None:
        payload["details"] = dict(details)
    elif job_id is not None:
        payload["details"] = {}
    for k, v in extra.items():
        payload[k] = v
    return payload


def err_envelope(
    code: str,
    message: str,
    *,
    retriable: bool = False,
    details: dict[str, Any] | None = None,
    status: int = 400,
) -> dict[str, Any]:
    """Build a standardized error response envelope."""
    err_obj: dict[str, Any] = {
        "code": str(code),
        "message": str(message),
        "retriable": bool(retriable),
        "status": int(status),
    }
    if details:
        err_obj["details"] = dict(details)
    return {
        "ok": False,
        "error": str(message),
        "errorDetail": err_obj,
    }


# ---------------------------------------------------------------------------
# Generic Job Finite State Machine (aligned with handfree-ssh-mcp)
# ---------------------------------------------------------------------------

JOB_STATES: tuple[str, ...] = (
    "queued",
    "preparing",
    "running",
    "verifying",
    "completed",
    "cancelling",
    "cancelled",
    "failed",
    "recovering",
    "orphaned",
)

TERMINAL_JOB_STATES: frozenset[str] = frozenset({"completed", "cancelled", "failed"})

_API_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "queued": ("preparing", "cancelling", "failed"),
    "preparing": ("running", "cancelling", "failed"),
    "running": ("verifying", "cancelling", "failed"),
    "verifying": ("completed", "cancelling", "failed"),
    "cancelling": ("cancelled", "failed"),
    "recovering": ("running", "verifying", "completed", "cancelled", "failed", "orphaned"),
    "orphaned": ("recovering", "failed"),
    "completed": (),
    "cancelled": (),
    "failed": (),
}

_SYSTEM_ONLY_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "preparing": ("recovering",),
    "running": ("recovering",),
    "verifying": ("recovering",),
    "cancelling": ("recovering",),
}


def is_terminal_state(state: str) -> bool:
    return state in TERMINAL_JOB_STATES


def allowed_transitions(state: str, actor: Literal["api", "system"] = "api") -> tuple[str, ...]:
    base = _API_TRANSITIONS.get(state, ())
    if actor == "system":
        return base + _SYSTEM_ONLY_TRANSITIONS.get(state, ())
    return base


def is_valid_transition(src: str, dst: str, actor: Literal["api", "system"] = "api") -> bool:
    return dst in allowed_transitions(src, actor=actor)


def assert_valid_transition(src: str, dst: str, actor: Literal["api", "system"] = "api") -> None:
    if not is_valid_transition(src, dst, actor=actor):
        raise ValueError(f"INVALID_STATE_TRANSITION: {src} -> {dst} is not a legal {actor} transition")


_SLURM_STATE_MAP: dict[str, str] = {
    "PENDING": "queued",
    "REQUEUED": "queued",
    "SUSPENDED": "queued",
    "RESV_DEL_HOLD": "queued",
    "REQUEUE_FED": "queued",
    "REQUEUE_HOLD": "queued",
    "CONFIGURING": "preparing",
    "STAGE_OUT": "preparing",
    "RESIZING": "preparing",
    "POWER_UP_NODE": "preparing",
    "RUNNING": "running",
    "COMPLETING": "verifying",
    "SIGNALING": "verifying",
    "COMPLETED": "completed",
    "CANCELLED": "cancelled",
    "REVOKED": "cancelled",
    "STOPPED": "cancelled",
    "FAILED": "failed",
    "TIMEOUT": "failed",
    "NODE_FAIL": "failed",
    "OUT_OF_MEMORY": "failed",
    "BOOT_FAIL": "failed",
    "DEADLINE": "failed",
    "PREEMPTED": "failed",
    "SPECIAL_EXIT": "failed",
}


_CANONICAL_STATE_PRIORITY: dict[str, int] = {
    "failed": 60,
    "cancelled": 55,
    "completed": 50,
    "verifying": 40,
    "running": 30,
    "preparing": 20,
    "queued": 10,
}


def map_slurm_state(slurm_states: str | Sequence[str] | None) -> str:
    """Map Slurm 26.11 `job_state` array (or string) onto canonical `JOB_STATES`."""
    if not slurm_states:
        return "orphaned"
    items = [slurm_states] if isinstance(slurm_states, str) else list(slurm_states)
    best: str | None = None
    best_prio = -1
    for raw in items:
        raw_text = str(raw).strip()
        if not raw_text:
            continue
        token = raw_text.upper().split()[0].rstrip("+*~#$@^!")
        mapped = _SLURM_STATE_MAP.get(token)
        if mapped is not None:
            prio = _CANONICAL_STATE_PRIORITY.get(mapped, 0)
            if prio > best_prio:
                best = mapped
                best_prio = prio
    return best if best is not None else "orphaned"


STRICT_PENDING_SLURM_STATES: frozenset[str] = frozenset(
    {
        "PENDING",
        "REQUEUED",
        "RESV_DEL_HOLD",
        "REQUEUE_FED",
        "REQUEUE_HOLD",
    }
)


def is_strictly_pending_slurm_job(job: Mapping[str, Any]) -> bool:
    """Return True iff `job` is strictly pending in Slurm based on canonical job_state.

    Rejects `SUSPENDED`, `CONFIGURING`, `RUNNING`, `STAGE_OUT`, `SIGNALING`, `RESIZING`,
    `COMPLETING`, `FAILED`, `COMPLETED`, `CANCELLED`, and mixed non-pending states.
    Does NOT reject positive `startTime` because Slurm's default `sched/backfill` plugin
    writes the estimated future start timestamp into `start_time` for pending jobs.
    """
    if not isinstance(job, Mapping):
        return False

    raw_states = job.get("slurmStates")
    parsed_states: list[str] = []
    if isinstance(raw_states, str):
        raw_text = raw_states.strip()
        if raw_text:
            parsed_states.append(raw_text.upper().split()[0].rstrip("+*~#$@^!"))
    elif isinstance(raw_states, (list, tuple, set, frozenset)):
        for raw in raw_states:
            raw_text = str(raw or "").strip()
            if not raw_text:
                continue
            parsed_states.append(raw_text.upper().split()[0].rstrip("+*~#$@^!"))

    if parsed_states:
        return all(st in STRICT_PENDING_SLURM_STATES for st in parsed_states)
    return str(job.get("state") or "").strip().lower() == "queued"


# ---------------------------------------------------------------------------
# Strict security validators for Slurm & scheduler arguments (anti-injection)
# ---------------------------------------------------------------------------

_SLURM_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SLURM_GPU_TYPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
_SLURM_FEATURE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
_SLURM_JOB_ID_RE = re.compile(r"^[0-9]{1,12}(?:_[0-9]{1,8})?$")
_SLURM_TIME_RE = re.compile(
    r"^(?:\d{1,3}-\d{1,2}(?::[0-5]\d){0,2}|\d{1,4}:[0-5]\d(?::[0-5]\d)?|\d{1,6})$"
)
_SLURM_REASON_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@ -]{0,119}$")
_SLURM_SIGNAL_RE = re.compile(r"^(?:[BR]:)?(?:SIG)?[A-Z0-9]{1,12}@\d{1,6}$")
_SAFE_WORKDIR_RE = re.compile(r"^/[A-Za-z0-9_./+-]{1,256}$")
_SAFE_LOG_PATH_RE = re.compile(r"^/[A-Za-z0-9_./%+-]{1,256}$")
_SAFE_CONFIG_PATH_RE = re.compile(r"^[A-Za-z0-9_./+-]{1,256}$")
_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset({
    "LD_PRELOAD",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
    "LD_DEBUG",
    "LD_ORIGIN_PATH",
    "LD_CONFIG",
    "LD_PROFILE",
    "DBUS_SYSTEM_BUS_ADDRESS",
    "GCONV_PATH",
    "LOCPATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "BASH_ENV",
    "ENV",
    "PROMPT_COMMAND",
    "PATH",
    "IFS",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "GIT_SSH_COMMAND",
    "ZDOTDIR",
    "CDPATH",
    "SHELLOPTS",
    "BASHOPTS",
    "PS4",
    "CUDA_VISIBLE_DEVICES",
})
_FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "SLURM_",
    "SBATCH_",
    "SRUN_",
    "ENROOT_",
    "PYXIS_",
    "REXP_STAGE_",
    "REXP_PREEMPT_",
    "REXP_GATE_",
    "NVIDIA_",
)
_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$")
_SECRET_KEY_TOKENS: frozenset[str] = frozenset({
    "password",
    "passwd",
    "secret",
    "token",
    "private_key",
    "apikey",
    "xapikey",
    "api_key",
    "access_key",
    "secret_key",
    "sk",
    "ak",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "bearer",
})
_SECRET_KEY_SUFFIXES: tuple[str, ...] = ("apikey", "secret", "token", "password", "passwd")
_KEY_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|\d+")

VALID_JOB_KINDS = ("command", "interactive", "experiment")


def format_rexp_comment(job_kind: str, project: str | None = None, *, container: bool = False) -> str:
    """Encode canonical Slurm `--comment` metadata (`rexp:<kind>[:proj=<project>][:container=1]`)."""
    clean_kind = str(job_kind or "command").strip()
    if clean_kind not in VALID_JOB_KINDS:
        raise ValueError(f"job_kind must be one of {VALID_JOB_KINDS}, got {job_kind!r}")
    parts = [f"rexp:{clean_kind}"]
    if project is not None and str(project).strip() != "":
        clean_proj = validate_slurm_ident(project, label="project")
        parts.append(f"proj={clean_proj}")
    if container:
        parts.append("container=1")
    return ":".join(parts)


def is_container_rexp_comment(comment: str | None) -> bool:
    """Return True if a canonical REXP Slurm `--comment` carries the `:container=1` marker."""
    text = str(comment or "").strip()
    if not text.startswith("rexp:"):
        return False
    head = text.split(":note=", 1)[0]
    parts = head[len("rexp:"):].split(":")
    return any(part.strip() == "container=1" for part in parts[1:])


def parse_rexp_comment(comment: str | None) -> tuple[str | None, str | None]:
    """Parse canonical REXP Slurm `--comment` into `(job_kind, project)`."""
    text = str(comment or "").strip()
    if not text.startswith("rexp:"):
        return None, None
    head = text.split(":note=", 1)[0]
    rest = head[len("rexp:"):]
    parts = rest.split(":")
    raw_kind = parts[0].strip() if parts else ""
    job_kind = raw_kind if raw_kind in VALID_JOB_KINDS else None
    project: str | None = None
    for part in parts[1:]:
        token = part.strip()
        if token.startswith("proj="):
            cand = token[len("proj="):].strip()
            if cand and _SLURM_IDENT_RE.fullmatch(cand):
                project = cand
    return job_kind, project


def validate_job_comment(value: Any, *, max_len: int = 512) -> str:
    """Validate a Slurm job Comment string (no control chars, newlines, or NUL bytes)."""
    if not isinstance(value, str):
        raise ValueError("comment must be a string")
    clean = value.strip()
    if len(clean) > max_len:
        raise ValueError(f"comment exceeds maximum length ({max_len} chars)")
    for ch in clean:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError("comment must not contain control characters or newlines")
    return clean


def merge_rexp_user_comment(existing_comment: str | None, user_comment: str) -> str:
    """Merge a user-provided comment into Slurm `Comment` without clobbering canonical `rexp:` tags.

    - If `existing_comment` starts with `rexp:`, preserves its canonical metadata prefix
      (`rexp:<kind>[:proj=...][:container=1]`) and appends `:note=<user_comment>` (or strips
      any previous `:note=...` when `user_comment` is empty).
    - Otherwise returns `user_comment` directly (rejecting spoofed `rexp:` prefixes).
    """
    clean_user = validate_job_comment(user_comment)
    existing = str(existing_comment or "").strip()
    if existing.startswith("rexp:"):
        base = existing.split(":note=", 1)[0].rstrip(":")
        if not clean_user:
            return base
        return f"{base}:note={clean_user}"
    if clean_user.lower().startswith("rexp:"):
        raise ValueError("User comment cannot start with reserved prefix 'rexp:'")
    return clean_user


def validate_slurm_ident(value: str, label: str = "identifier") -> str:
    clean = str(value or "").strip()
    if not clean or clean.startswith("-") or not _SLURM_IDENT_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm {label}: {value!r}")
    return clean


def validate_job_name(value: str) -> str:
    clean = str(value or "").strip()
    if not clean or clean.startswith("-") or not _JOB_NAME_RE.fullmatch(clean):
        raise ValueError(f"Invalid job name: {value!r}")
    return clean


def validate_node_list(nodes: Sequence[str] | None, label: str = "nodelist") -> list[str]:
    if not nodes:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in nodes:
        item = validate_slurm_ident(raw, label=label)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def validate_feature_list(features: Sequence[str] | None, label: str = "feature") -> list[str]:
    if not features:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in features:
        clean = str(raw or "").strip()
        if not clean or clean.startswith("-") or not _SLURM_FEATURE_RE.fullmatch(clean):
            raise ValueError(f"Invalid Slurm {label}: {raw!r}")
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def validate_gpu_type(gpu_type: str | None) -> str | None:
    if gpu_type is None or str(gpu_type).strip() == "":
        return None
    clean = str(gpu_type).strip()
    if clean.startswith("-") or not _SLURM_GPU_TYPE_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm gpu_type: {gpu_type!r}")
    return clean


def validate_job_id(job_id: str | int) -> str:
    clean = str(job_id if job_id is not None else "").strip()
    if not _SLURM_JOB_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm job_id: {job_id!r}")
    return clean


def validate_time_limit(time_limit: str | None) -> str | None:
    if time_limit is None or str(time_limit).strip() == "":
        return None
    clean = str(time_limit).strip()
    if not _SLURM_TIME_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm time_limit: {time_limit!r}")
    return clean


def validate_reason(reason: str) -> str:
    clean = str(reason or "").strip()
    if not clean or "=" in clean or "\n" in clean or "\r" in clean or not _SLURM_REASON_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm reason: {reason!r}")
    return clean


def validate_signal(signal_spec: str | None) -> str | None:
    if signal_spec is None or str(signal_spec).strip() == "":
        return None
    clean = str(signal_spec).strip().upper()
    if not _SLURM_SIGNAL_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm signal_before_end: {signal_spec!r}")
    return clean


def validate_workdir(workdir: str | None) -> str | None:
    if workdir is None or str(workdir).strip() == "":
        return None
    clean = str(workdir).strip()
    if ".." in clean.split("/") or not _SAFE_WORKDIR_RE.fullmatch(clean):
        raise ValueError(f"Invalid workdir (must be clean absolute POSIX path): {workdir!r}")
    return clean


def validate_log_path(log_path: str | None, label: str = "output_path") -> str | None:
    if log_path is None or str(log_path).strip() == "":
        return None
    clean = str(log_path).strip()
    if not _SAFE_LOG_PATH_RE.fullmatch(clean):
        raise ValueError(f"Invalid {label} (must be clean absolute POSIX path): {log_path!r}")
    collapsed = re.sub(r"/+", "/", clean)
    parts = collapsed.split("/")
    if ".." in parts or "." in parts:
        raise ValueError(f"Invalid {label} (must be clean absolute POSIX path): {log_path!r}")
    norm = posixpath.normpath(collapsed)
    if not norm.startswith("/") or norm == "/":
        raise ValueError(f"Invalid {label} (must be clean absolute POSIX path): {log_path!r}")
    low = norm.lower()
    if ".ssh" in {p.lower() for p in norm.split("/")}:
        raise ValueError(f"Forbidden {label}: {log_path!r}")
    if any(low.startswith(pref) or low == pref.rstrip("/") for pref in FORBIDDEN_LOG_PREFIXES):
        raise ValueError(f"Forbidden {label}: {log_path!r}")
    return norm


FORBIDDEN_LOG_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/boot/",
    "/dev/",
    "/root/.ssh/",
    "/var/lib/",
)
MAX_LOG_READ_BYTES = 512 * 1024
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+\S+")


def redact_bearer_tokens(text: str) -> str:
    """Redact any `Bearer <token>` credentials from log/event strings."""
    return _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", str(text))


def _clean_absolute_log_root(raw: str | None) -> str | None:
    s = str(raw or "").strip()
    if not s or any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
        return None
    norm_posix = re.sub(r"/+", "/", s.replace("\\", "/"))
    parts = norm_posix.split("/")
    if ".." in parts or "." in parts:
        return None
    is_posix_abs = norm_posix.startswith("/")
    is_win_abs = os.name == "nt" and len(norm_posix) >= 3 and norm_posix[1] == ":" and norm_posix[2] == "/"
    if not (is_posix_abs or is_win_abs):
        return None
    if is_posix_abs:
        collapsed = posixpath.normpath(norm_posix)
        if not collapsed.startswith("/") or collapsed == "/":
            return None
        return collapsed
    tail = posixpath.normpath(norm_posix[2:])
    if not tail.startswith("/") or tail == "/":
        return None
    return s


def build_allowed_log_roots(
    *,
    log_dir: str | None = None,
    extra_log_roots: Sequence[str] | None = None,
) -> list[str]:
    """Build the canonical list of allowed Slurm log roots."""
    roots: list[str] = []
    clean_log_dir = _clean_absolute_log_root(log_dir)
    if clean_log_dir:
        roots.append(clean_log_dir)
    roots.extend(["/scratch", "/tmp"])
    plat_root = os.environ.get("REXP_PLATFORM_ROOT", "").strip()
    if plat_root:
        clean_plat = _clean_absolute_log_root(str(Path(plat_root).expanduser() / "runs"))
        if clean_plat:
            roots.append(clean_plat)
    if extra_log_roots:
        for r in extra_log_roots:
            clean_extra = _clean_absolute_log_root(r)
            if clean_extra:
                roots.append(clean_extra)
    deduped: list[str] = []
    seen: set[str] = set()
    for r in roots:
        if r not in seen:
            seen.add(r)
            deduped.append(r)
    return deduped


def _check_log_path_syntax(path_str: str, *, allow_windows: bool = True) -> str | None:
    if not path_str:
        return None
    raw = str(path_str)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    clean = raw.strip()
    if not clean:
        return None
    if "\\" in clean:
        if not (allow_windows and os.name == "nt"):
            return None
    norm_posix = re.sub(r"/+", "/", clean.replace("\\", "/"))
    is_posix_abs = norm_posix.startswith("/")
    is_win_abs = allow_windows and os.name == "nt" and len(norm_posix) >= 3 and norm_posix[1] == ":" and norm_posix[2] == "/"
    if not (is_posix_abs or is_win_abs):
        return None
    parts = norm_posix.split("/")
    if ".." in parts or "." in parts:
        return None
    if ".ssh" in {p.lower() for p in parts}:
        return None
    if is_posix_abs:
        collapsed = posixpath.normpath(norm_posix)
        if not collapsed.startswith("/") or collapsed == "/":
            return None
        check_posix = collapsed.lower()
    else:
        tail = posixpath.normpath(norm_posix[2:])
        if not tail.startswith("/") or tail == "/":
            return None
        collapsed = clean
        check_posix = tail.lower()
    if any(check_posix.startswith(p) or check_posix == p.rstrip("/") for p in FORBIDDEN_LOG_PREFIXES):
        return None
    return collapsed


def _is_forbidden_resolved_path(resolved: Path) -> bool:
    posix = resolved.as_posix().lower()
    if len(posix) >= 3 and posix[1] == ":" and posix[2] == "/":
        check_posix = posix[2:]
    else:
        check_posix = posix
    if any(check_posix.startswith(p) or check_posix == p.rstrip("/") for p in FORBIDDEN_LOG_PREFIXES):
        return True
    if ".ssh" in {part.lower() for part in resolved.parts}:
        return True
    return False


def is_safe_local_log_path(
    path_str: str,
    *,
    allowed_roots: Sequence[str],
) -> bool:
    """Symlink-safe local log path validator.

    Rejects symlink leaf files (while allowing symlinked parent/root dirs like
    `/scratch -> <storage_root>`), checks forbidden prefixes and `.ssh` against
    the RESOLVED path, and requires `resolved != root_resolved` and
    `resolved.is_relative_to(Path(r).resolve())`.
    Never accepts an unresolved raw string prefix.
    """
    clean = _check_log_path_syntax(path_str, allow_windows=True)
    if clean is None:
        return False
    p = Path(clean)
    try:
        if p.is_symlink():
            return False
        resolved = p.resolve()
    except OSError:
        return False
    if _is_forbidden_resolved_path(resolved):
        return False
    for root in allowed_roots:
        clean_root = _clean_absolute_log_root(root)
        if not clean_root:
            continue
        try:
            root_resolved = Path(clean_root).resolve()
        except OSError:
            continue
        if root_resolved.parent == root_resolved:
            continue
        if resolved != root_resolved and resolved.is_relative_to(root_resolved):
            return True
    return False


def is_safe_remote_log_path(
    path_str: str,
    *,
    allowed_roots: Sequence[str],
) -> bool:
    """Validate a candidate remote POSIX log path before issuing SSH tail."""
    clean = _check_log_path_syntax(path_str, allow_windows=False)
    if clean is None or not clean.startswith("/"):
        return False
    norm_posix = posixpath.normpath(re.sub(r"/+", "/", clean))
    if not norm_posix.startswith("/") or norm_posix == "/":
        return False
    low_posix = norm_posix.lower()
    if any(low_posix.startswith(p) or low_posix == p.rstrip("/") for p in FORBIDDEN_LOG_PREFIXES):
        return False
    if ".ssh" in {p.lower() for p in norm_posix.split("/")}:
        return False
    for root in allowed_roots:
        r_str = str(root or "").strip().replace("\\", "/")
        if not r_str.startswith("/"):
            continue
        r_collapsed = re.sub(r"/+", "/", r_str)
        r_parts = r_collapsed.split("/")
        if ".." in r_parts or "." in r_parts:
            continue
        r_norm = posixpath.normpath(r_collapsed)
        if not r_norm.startswith("/") or r_norm == "/":
            continue
        if norm_posix.startswith(r_norm + "/"):
            return True
    return False


_REMOTE_LOG_OWNER_USER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]{0,63}$")
_REMOTE_LOG_FORBIDDEN_OWNERS = frozenset({"root", "slurm", "munge", "daemon", "bin", "sys", "nobody", "sshd"})
_NETWORK_LOG_FS_TYPES = frozenset({"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs"})
_STRICT_UID_LOG_ROOT_EXACT = frozenset({"/tmp", "/var/tmp", "/scratch", "/root/autodl-tmp/rexp-users"})
_STRICT_UID_LOG_ROOT_PREFIXES = ("/tmp/", "/var/tmp/", "/scratch/", "/root/autodl-tmp/rexp-users/")


def _resolve_mount_fs_type(st_dev: int, *, mountinfo_path: str = "/proc/self/mountinfo") -> str:
    """Resolve filesystem type for `st_dev` by matching `major:minor` in `/proc/self/mountinfo`."""
    if not (hasattr(os, "major") and hasattr(os, "minor")):
        return ""
    dev_key = f"{os.major(st_dev)}:{os.minor(st_dev)}"
    try:
        with open(mountinfo_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                left, sep, right = line.partition(" - ")
                if not sep:
                    continue
                left_fields = left.split()
                right_fields = right.split()
                if len(left_fields) >= 3 and left_fields[2] == dev_key and right_fields:
                    return right_fields[0].strip().lower()
    except OSError:
        return ""
    return ""


def _is_strict_uid_log_root(root_path: str) -> bool:
    """Return True if `root_path` is a temp or cloud-user root that always requires exact st_uid match."""
    norm = posixpath.normpath(str(root_path or "").replace("\\", "/"))
    if norm in _STRICT_UID_LOG_ROOT_EXACT:
        return True
    return any(norm.startswith(pfx) for pfx in _STRICT_UID_LOG_ROOT_PREFIXES)


def normalize_squashed_log_roots(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize explicit opt-in `squashedLogRoots` (`[{"path": ..., "anonUid": ...}]`)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        raw_path = str(item.get("path") or "").strip().replace("\\", "/")
        if not raw_path.startswith("/") or "\x00" in raw_path:
            continue
        raw_parts = [p for p in raw_path.split("/") if p]
        if not raw_parts or any(p in (".", "..") for p in raw_parts):
            continue
        norm_path = "/" + "/".join(raw_parts)
        if norm_path == "/" or _is_strict_uid_log_root(norm_path):
            continue
        raw_uid = item.get("anonUid") if "anonUid" in item else item.get("anon_uid")
        if raw_uid is None or isinstance(raw_uid, bool):
            continue
        try:
            anon_uid = int(raw_uid)
        except (TypeError, ValueError):
            continue
        if anon_uid <= 0:
            continue
        key = (norm_path, anon_uid)
        if key not in seen:
            seen.add(key)
            out.append({"path": norm_path, "anonUid": anon_uid})
    return out


def _matches_squashed_log_root(
    root_norm: str,
    real_root: str | None,
    file_uid: int,
    squashed_roots: Sequence[Mapping[str, Any]],
) -> bool:
    def _clean(rp: str) -> str:
        parts = [p for p in str(rp or "").replace("\\", "/").split("/") if p]
        return "/" + "/".join(parts)

    def _inside(candidate: str, base: str) -> bool:
        return candidate == base or candidate.startswith(base + "/")

    rn = _clean(root_norm)
    rr = _clean(real_root) if real_root else None
    for entry in normalize_squashed_log_roots(squashed_roots):
        ep = str(entry["path"])
        euid = int(entry["anonUid"])
        if int(file_uid) != euid:
            continue
        if _inside(rn, ep) and (rr is None or _inside(rr, ep)):
            return True
    return False


def _is_network_fs_squashed_owner_allowed(
    *,
    file_st: os.stat_result,
    dir_st: os.stat_result,
    root_norm: str,
    real_root: str | None = None,
    mountinfo_path: str = "/proc/self/mountinfo",
    traversed_dir_stats: Sequence[os.stat_result] | None = None,
    reader_euid: int | None = None,
    expected_uid: int | None = None,
    dropped_to_expected: bool = False,
    squashed_log_roots: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Allow non-matching non-root st_uid ONLY on verified network FS (e.g. NFSv4 all_squash) in safe dirs.

    Security invariants against cross-user / service-account read oracles:
    - Never allows root-owned files (`st_uid == 0`), strict temp/cloud-user roots,
      world-writable (`0o002`) or sticky (`S_ISVTX`) parent directories, or non-network filesystems.
    - Either the reader genuinely dropped privileges to `expected_uid` (`dropped_to_expected=True`
      and `euid == expected_uid`, so kernel DAC enforces `expected_uid`), OR (non-dropped non-root
      service account reading world-readable NFS `all_squash` logs) ALL of:
      1. `euid != 0` (root NEVER uses the non-dropped bypass),
      2. `st.st_uid != euid` (reader NEVER bypasses ownership to disclose its own service-account files),
      3. leaf file is world-readable `(st_mode & 0o004) != 0`, and
      4. EVERY traversed directory from `real_root` through `cur_fd` (and `dir_st`) is world-traversable
         `(d_mode & 0o001) != 0`, non-world-writable `(d_mode & 0o002) == 0`, and non-sticky.
    """
    if int(file_st.st_uid) == 0:
        return False
    if _is_strict_uid_log_root(root_norm):
        return False
    if real_root and _is_strict_uid_log_root(real_root):
        return False
    if (dir_st.st_mode & 0o002) != 0 or (dir_st.st_mode & stat.S_ISVTX) != 0:
        return False
    fs_type = _resolve_mount_fs_type(file_st.st_dev, mountinfo_path=mountinfo_path)
    if fs_type not in _NETWORK_LOG_FS_TYPES:
        return False

    eff_euid = reader_euid
    if eff_euid is None and hasattr(os, "geteuid"):
        eff_euid = int(os.geteuid())
    if eff_euid is None:
        return False

    if (
        dropped_to_expected
        and expected_uid is not None
        and int(eff_euid) != 0
        and int(eff_euid) == int(expected_uid)
    ):
        return True

    if int(eff_euid) == 0:
        return False
    if int(file_st.st_uid) == int(eff_euid):
        return False
    if (file_st.st_mode & 0o004) == 0:
        return False
    if squashed_log_roots is not None:
        if not _matches_squashed_log_root(root_norm, real_root, int(file_st.st_uid), squashed_log_roots):
            return False

    dirs_to_check = list(traversed_dir_stats) if traversed_dir_stats else [dir_st]
    if dir_st not in dirs_to_check:
        dirs_to_check.append(dir_st)
    for d_st in dirs_to_check:
        if (
            (d_st.st_mode & 0o001) == 0
            or (d_st.st_mode & 0o002) != 0
            or (d_st.st_mode & stat.S_ISVTX) != 0
        ):
            return False
    return True


_SAFE_REMOTE_LOG_TAIL_PY = """
import errno, os, stat, sys
try:
    import pwd
except ImportError:
    pwd = None

target = sys.argv[1]
n_lines = max(1, min(2000, int(sys.argv[2])))
max_bytes = max(1, int(sys.argv[3]))
raw_uid = sys.argv[4].strip()
raw_users = [u.strip() for u in sys.argv[5].split(",") if u.strip()]
require_drop = sys.argv[6] == "1"
squashed_entries = None
if len(sys.argv) > 7 and sys.argv[7].startswith("--squashed="):
    squashed_entries = []
    raw_sq = sys.argv[7][len("--squashed="):]
    for tok in raw_sq.split(";"):
        tok = tok.strip()
        if not tok or "=" not in tok:
            continue
        sp, su = tok.rsplit("=", 1)
        sp_parts = [p for p in sp.replace("\\\\", "/").split("/") if p]
        if not sp_parts or any(p in (".", "..") for p in sp_parts):
            continue
        try:
            su_int = int(su)
        except ValueError:
            continue
        if su_int > 0:
            squashed_entries.append(("/" + "/".join(sp_parts), su_int))
    roots = sys.argv[8:]
else:
    roots = sys.argv[7:]

NETWORK_FS_TYPES = frozenset({"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs"})
STRICT_UID_ROOT_EXACT = ("/tmp", "/var/tmp", "/scratch", "/root/autodl-tmp/rexp-users")
STRICT_UID_ROOT_PREFIXES = ("/tmp/", "/var/tmp/", "/scratch/", "/root/autodl-tmp/rexp-users/")

def die(msg, code):
    sys.stderr.write(msg + "\\n")
    sys.exit(code)

def get_mount_fs_type(st_dev):
    if not (hasattr(os, "major") and hasattr(os, "minor")):
        return ""
    dev_key = f"{os.major(st_dev)}:{os.minor(st_dev)}"
    try:
        with open("/proc/self/mountinfo", "r", encoding="utf-8", errors="replace") as mf:
            for line in mf:
                left, sep, right = line.partition(" - ")
                if not sep:
                    continue
                lf = left.split()
                rf = right.split()
                if len(lf) >= 3 and lf[2] == dev_key and rf:
                    return rf[0].strip().lower()
    except OSError:
        return ""
    return ""

def is_strict_uid_root(rp):
    rp_n = "/" + "/".join(p for p in str(rp or "").replace("\\\\", "/").split("/") if p)
    if rp_n in STRICT_UID_ROOT_EXACT:
        return True
    return any(rp_n.startswith(p) for p in STRICT_UID_ROOT_PREFIXES)

expected_uid = None
expected_gid = None
if raw_uid:
    try:
        u_val = int(raw_uid)
        if u_val >= 1000:
            expected_uid = u_val
            if pwd is not None:
                try:
                    pw = pwd.getpwuid(expected_uid)
                    if pw.pw_uid >= 1000:
                        expected_gid = pw.pw_gid
                except KeyError:
                    expected_gid = expected_uid
            else:
                expected_gid = expected_uid
    except ValueError:
        pass

if expected_uid is None and pwd is not None:
    for uname in raw_users:
        try:
            pw = pwd.getpwnam(uname)
            if pw.pw_uid >= 1000:
                expected_uid, expected_gid = pw.pw_uid, pw.pw_gid
                break
        except KeyError:
            continue

if expected_uid is None and (require_drop or raw_uid or raw_users):
    die("REXP_LOG_FORBIDDEN_OWNER", 44)

dropped_to_expected = False
cur_euid = os.geteuid() if hasattr(os, "geteuid") else None
if cur_euid == 0:
    if expected_uid is None:
        if require_drop or raw_uid or raw_users:
            die("REXP_LOG_FORBIDDEN_OWNER", 44)
    else:
        try:
            if hasattr(os, "setgroups"):
                os.setgroups([])
            os.setgid(expected_gid if expected_gid is not None else expected_uid)
            os.setuid(expected_uid)
            dropped_to_expected = (os.geteuid() == expected_uid)
        except OSError:
            die("REXP_LOG_DROP_PRIV_FAILED", 44)
elif cur_euid is not None and expected_uid is not None and int(cur_euid) == int(expected_uid):
    dropped_to_expected = True

if not target.startswith("/") or "\\x00" in target:
    die("REXP_LOG_OUTSIDE_ROOTS", 44)
t_parts = [p for p in target.split("/") if p]
if not t_parts or any(p in (".", "..") for p in t_parts):
    die("REXP_LOG_OUTSIDE_ROOTS", 44)
t_norm = "/" + "/".join(t_parts)

FORBIDDEN_PREFIXES = ("/etc/", "/proc/", "/sys/", "/boot/", "/dev/", "/var/lib/")
def is_forbidden_real(rp):
    rp_s = rp.rstrip("/") + "/"
    rp_l = rp_s.lower()
    if any(rp_l.startswith(pfx) for pfx in FORBIDDEN_PREFIXES):
        return True
    return "/.ssh/" in rp_l

def matches_squashed_root(rn, rr, fuid):
    if squashed_entries is None:
        return True
    for sp, su in squashed_entries:
        if int(fuid) != int(su):
            continue
        if (rn == sp or rn.startswith(sp + "/")) and (rr == sp or rr.startswith(sp + "/")):
            return True
    return False

matched = None
for r in roots:
    r_parts = [p for p in r.split("/") if p]
    if not r_parts or any(p in (".", "..") for p in r_parts):
        continue
    r_norm = "/" + "/".join(r_parts)
    if t_norm.startswith(r_norm + "/"):
        rel = t_parts[len(r_parts):]
        if rel and (matched is None or len(r_norm) > len(matched[0])):
            matched = (r_norm, rel)
if matched is None:
    die("REXP_LOG_OUTSIDE_ROOTS", 44)

root_norm, rel_parts = matched
if any(p.lower() == ".ssh" for p in rel_parts):
    die("REXP_LOG_FORBIDDEN_TARGET", 44)
if root_norm == "/root/autodl-tmp/rexp-users" or root_norm.startswith("/root/autodl-tmp/rexp-users/"):
    try:
        if os.path.islink(root_norm):
            die("REXP_LOG_FORBIDDEN_SYMLINK REXP_LOG_OUTSIDE_ROOTS", 44)
    except OSError:
        pass
try:
    real_root = os.path.realpath(root_norm)
except OSError:
    die("REXP_LOG_RESOLVE_FAILED", 44)
if not real_root or real_root == "/" or is_forbidden_real(real_root):
    die("REXP_LOG_FORBIDDEN_TARGET", 44)

if not (hasattr(os, "O_NOFOLLOW") and os.open in getattr(os, "supports_dir_fd", set())):
    die("REXP_LOG_SAFE_READER_UNAVAILABLE", 44)

dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
cur_fd = -1
file_fd = -1
traversed_dir_stats = []
try:
    try:
        cur_fd = os.open(real_root, dir_flags)
    except FileNotFoundError:
        die("REXP_LOG_NOT_FOUND", 42)
    except PermissionError:
        die("REXP_LOG_UNREADABLE", 43)
    except OSError:
        die("REXP_LOG_RESOLVE_FAILED", 44)
    traversed_dir_stats.append(os.fstat(cur_fd))

    for comp in rel_parts[:-1]:
        try:
            nxt = os.open(comp, dir_flags | os.O_NOFOLLOW, dir_fd=cur_fd)
        except FileNotFoundError:
            die("REXP_LOG_NOT_FOUND", 42)
        except PermissionError:
            die("REXP_LOG_UNREADABLE", 43)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                die("REXP_LOG_FORBIDDEN_SYMLINK REXP_LOG_OUTSIDE_ROOTS", 44)
            die("REXP_LOG_RESOLVE_FAILED", 44)
        os.close(cur_fd)
        cur_fd = nxt
        traversed_dir_stats.append(os.fstat(cur_fd))

    leaf = rel_parts[-1]
    leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        file_fd = os.open(leaf, leaf_flags, dir_fd=cur_fd)
    except FileNotFoundError:
        die("REXP_LOG_NOT_FOUND", 42)
    except PermissionError:
        die("REXP_LOG_UNREADABLE", 43)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            die("REXP_LOG_FORBIDDEN_SYMLINK", 44)
        die("REXP_LOG_FORBIDDEN_TARGET", 44)

    st = os.fstat(file_fd)
    if not stat.S_ISREG(st.st_mode):
        die("REXP_LOG_FORBIDDEN_TARGET", 44)
    if expected_uid is not None and int(st.st_uid) != int(expected_uid):
        dir_st = traversed_dir_stats[-1] if traversed_dir_stats else os.fstat(cur_fd)
        euid_now = os.geteuid() if hasattr(os, "geteuid") else None
        base_net_ok = (
            int(st.st_uid) != 0
            and (not is_strict_uid_root(root_norm))
            and (not is_strict_uid_root(real_root))
            and (dir_st.st_mode & 0o002) == 0
            and (dir_st.st_mode & stat.S_ISVTX) == 0
            and get_mount_fs_type(st.st_dev) in NETWORK_FS_TYPES
        )
        if not base_net_ok or euid_now is None:
            allow_net_squash = False
        elif dropped_to_expected and int(euid_now) != 0 and int(euid_now) == int(expected_uid):
            allow_net_squash = True
        else:
            allow_net_squash = (
                int(euid_now) != 0
                and int(st.st_uid) != int(euid_now)
                and (st.st_mode & 0o004) != 0
                and matches_squashed_root(root_norm, real_root, int(st.st_uid))
                and bool(traversed_dir_stats)
                and all(
                    (ds.st_mode & 0o001) != 0
                    and (ds.st_mode & 0o002) == 0
                    and (ds.st_mode & stat.S_ISVTX) == 0
                    for ds in traversed_dir_stats
                )
            )
        if not allow_net_squash:
            die("REXP_LOG_FORBIDDEN_OWNER", 44)

    size = int(st.st_size)
    if size > max_bytes:
        os.lseek(file_fd, size - max_bytes, os.SEEK_SET)
    chunks = []
    rem = max_bytes
    while rem > 0:
        buf = os.read(file_fd, min(65536, rem))
        if not buf:
            break
        chunks.append(buf)
        rem -= len(buf)
finally:
    if file_fd >= 0:
        os.close(file_fd)
    if cur_fd >= 0:
        os.close(cur_fd)

data = b"".join(chunks)
raw_lines = data.splitlines(keepends=True)
sys.stdout.buffer.write(b"".join(raw_lines[-n_lines:]))
""".strip()

_SAFE_REMOTE_LOG_TAIL_PY_Z64 = __import__("base64").b64encode(
    __import__("zlib").compress(_SAFE_REMOTE_LOG_TAIL_PY.encode("utf-8"), 9)
).decode("ascii")


def build_safe_remote_log_tail_cmd(
    target_path: str,
    lines: int,
    *,
    allowed_roots: Sequence[str],
    max_bytes: int = MAX_LOG_READ_BYTES,
    owner_users: Sequence[str] | None = None,
    owner_uid: int | None = None,
    require_owner_drop: bool = False,
    squashed_log_roots: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build a zero-TOCTOU, fd-based, privilege-dropping remote POSIX command to tail a Slurm log file.

    Security guarantees:
    - When invoked as root (`euid == 0`, e.g. cloud container SSH), drops privileges via
      `setgroups([]) + setgid + setuid` to the non-root job owner (`uid >= 1000`) BEFORE
      opening any path; fails closed (exit 44 `REXP_LOG_FORBIDDEN_OWNER`) if drop is required
      and no valid non-root owner resolves.
    - Traverses every component below the allowed root using `dir_fd` + `O_NOFOLLOW` and opens
      the leaf with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`, checks `os.fstat(fd)` (`S_ISREG`),
      and reads bounded bytes strictly from THAT SAME file descriptor (never re-opens by path).
    - Exits 44 on symlink/escape/forbidden target/owner-drop failure, 43 on EACCES, 42 on ENOENT.
    """
    posix_roots: list[str] = []
    seen_roots: set[str] = set()
    for root in allowed_roots:
        r_str = str(root or "").strip().replace("\\", "/")
        if not r_str.startswith("/"):
            continue
        r_collapsed = re.sub(r"/+", "/", r_str)
        r_parts = r_collapsed.split("/")
        if ".." in r_parts or "." in r_parts:
            continue
        r_norm = posixpath.normpath(r_collapsed)
        if not r_norm.startswith("/") or r_norm == "/" or r_norm in seen_roots:
            continue
        seen_roots.add(r_norm)
        posix_roots.append(r_norm)

    if not posix_roots:
        return 'echo "REXP_LOG_OUTSIDE_ROOTS" >&2; exit 44'

    clean_uid_str = ""
    if owner_uid is not None and not isinstance(owner_uid, bool):
        try:
            u_int = int(owner_uid)
            if u_int >= 1000:
                clean_uid_str = str(u_int)
        except (TypeError, ValueError):
            clean_uid_str = ""

    clean_users: list[str] = []
    seen_users: set[str] = set()
    for raw_u in owner_users or ():
        u_s = str(raw_u or "").strip()
        if (
            u_s
            and u_s not in seen_users
            and u_s.lower() not in _REMOTE_LOG_FORBIDDEN_OWNERS
            and _REMOTE_LOG_OWNER_USER_RE.fullmatch(u_s)
        ):
            seen_users.add(u_s)
            clean_users.append(u_s)

    n = max(1, min(2000, int(lines)))
    mb = max(1, int(max_bytes))
    norm_squashed = normalize_squashed_log_roots(squashed_log_roots or ())
    squashed_spec = ";".join(f"{e['path']}={int(e['anonUid'])}" for e in norm_squashed)
    args = [
        shlex.quote(target_path),
        shlex.quote(str(n)),
        shlex.quote(str(mb)),
        shlex.quote(clean_uid_str),
        shlex.quote(",".join(clean_users)),
        shlex.quote("1" if require_owner_drop else "0"),
        shlex.quote(f"--squashed={squashed_spec}"),
        *(shlex.quote(r) for r in posix_roots),
    ]
    q_path = shlex.quote(target_path)
    q_drop_uid = shlex.quote(clean_uid_str)
    # Only use trusted absolute Python paths (verified root-owned when running as root;
    # NEVER untrusted PATH `command -v` lookup) and always pass -I -S (isolated, no site.py/.pth).
    # Includes standard container conda paths (`/root/miniconda3/bin/python3`, `/opt/conda/bin/python3`)
    # used on AutoDL/cloud containers that omit `/usr/bin/python3`.
    # When running as root (uid=0) with a known numeric owner_uid>=1000 and /usr/bin/setpriv,
    # drop privileges BEFORE even starting Python!
    return (
        f"p={q_path}; "
        f"B={_SAFE_REMOTE_LOG_TAIL_PY_Z64}; "
        f"DU={q_drop_uid}; "
        'IS_ROOT=$(id -u 2>/dev/null); '
        'PY=; '
        'for cpath in /usr/bin/python3 /usr/local/bin/python3 /bin/python3 '
        '/opt/conda/bin/python3 /usr/local/conda/bin/python3 /root/miniconda3/bin/python3 /opt/miniconda3/bin/python3; do '
        'if [ -x "$cpath" ]; then '
        'if [ "$IS_ROOT" = "0" ]; then PO=$(stat -Lc %u "$cpath" 2>/dev/null); if [ "$PO" != "0" ]; then continue; fi; fi; '
        'if "$cpath" -I -S -c \'import sys;sys.exit(0 if sys.version_info[0]>=3 else 1)\' >/dev/null 2>&1; then '
        'PY=$cpath; break; fi; '
        'fi; '
        'done; '
        'if [ -z "$PY" ]; then echo REXP_LOG_SAFE_READER_UNAVAILABLE >&2; exit 44; fi; '
        'RUN_PRE=; '
        'if [ "$IS_ROOT" = "0" ] && [ -n "$DU" ] && [ -x /usr/bin/setpriv ]; then '
        'DG=$(getent passwd "$DU" 2>/dev/null | head -n1 | cut -d: -f4); '
        'case "$DG" in "") DG=$DU ;; *[!0-9]*) echo REXP_LOG_FORBIDDEN_OWNER >&2; exit 44 ;; esac; '
        'if [ "$DG" -eq 0 ] 2>/dev/null; then echo REXP_LOG_FORBIDDEN_OWNER >&2; exit 44; fi; '
        'RUN_PRE="/usr/bin/setpriv --reuid=$DU --regid=$DG --clear-groups --"; '
        'fi; '
        f'exec $RUN_PRE "$PY" -I -S -c \'import base64,sys,zlib;exec(zlib.decompress(base64.b64decode(sys.argv.pop(1))))\' "$B" "$p" {" ".join(args[1:])}'
    )


def read_local_log_tail(
    path_str: str,
    lines: int,
    *,
    max_bytes: int = MAX_LOG_READ_BYTES,
    expected_uids: Sequence[int] | set[int] | frozenset[int] | None = None,
    allowed_root: str | None = None,
    mountinfo_path: str = "/proc/self/mountinfo",
    squashed_log_roots: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, int, bool]:
    """Read tail lines of a local regular non-symlink log file using O_NOFOLLOW + fstat(fd) + bounded seek.

    When `allowed_root` is provided on POSIX, walks component-by-component from `realpath(allowed_root)`
    via `dir_fd + O_NOFOLLOW` and records every traversed directory's `os.fstat(dir_fd)` so NFS
    `all_squash` verification enforces world-traversability and non-writability along the entire path.
    When `expected_uids` is provided, `allowed_root` is REQUIRED (fail-closed) and on POSIX
    verifies `os.fstat(fd).st_uid` belongs to `expected_uids` on the exact open file descriptor.
    """
    if expected_uids is not None and (allowed_root is None or not str(allowed_root).strip()):
        raise PermissionError("allowed_root is required when expected_uids is enforced")
    p = Path(path_str)
    if p.is_symlink():
        raise PermissionError(f"Refused to follow symlink log path: {path_str}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    supports_posix_dir_fd = (
        hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in getattr(os, "supports_dir_fd", set())
    )
    dir_fd = -1
    fd = -1
    real_root: str | None = None
    traversed_dir_stats: list[os.stat_result] = []
    try:
        if allowed_root is not None:
            raw_root_s = str(allowed_root or "").strip()
            raw_path_s = str(path_str or "").strip()
            if not raw_root_s or not raw_path_s or "\x00" in raw_root_s or "\x00" in raw_path_s:
                raise PermissionError(f"Log path outside allowed root: {path_str}")
            root_parts = [c for c in raw_root_s.replace("\\", "/").split("/") if c]
            target_parts = [c for c in raw_path_s.replace("\\", "/").split("/") if c]
            if any(c in (".", "..") for c in root_parts) or any(c in (".", "..") for c in target_parts):
                raise PermissionError(f"Refused relative traversal in log path: {path_str}")
            if supports_posix_dir_fd:
                root_norm = posixpath.normpath(raw_root_s.replace("\\", "/"))
                target_norm = posixpath.normpath(raw_path_s.replace("\\", "/"))
                if not root_norm.startswith("/") or root_norm == "/" or not target_norm.startswith(root_norm + "/"):
                    raise PermissionError(f"Log path outside allowed root ({allowed_root}): {path_str}")
                rel_parts = [c for c in target_norm[len(root_norm) :].split("/") if c]
                if not rel_parts or any(c in (".", "..") or c.lower() == ".ssh" for c in rel_parts):
                    raise PermissionError(f"Log path outside allowed root ({allowed_root}): {path_str}")
                real_root = os.path.realpath(root_norm)
                dir_flags = os.O_RDONLY | os.O_DIRECTORY
                dir_fd = os.open(real_root, dir_flags)
                traversed_dir_stats.append(os.fstat(dir_fd))
                for comp in rel_parts[:-1]:
                    try:
                        nxt_fd = os.open(comp, dir_flags | os.O_NOFOLLOW, dir_fd=dir_fd)
                    except OSError as exc:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                            raise PermissionError(
                                f"Refused to follow symlink component in log path: {path_str}"
                            ) from exc
                        raise
                    os.close(dir_fd)
                    dir_fd = nxt_fd
                    traversed_dir_stats.append(os.fstat(dir_fd))
                try:
                    fd = os.open(rel_parts[-1], flags, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise PermissionError(f"Refused to follow symlink log path: {path_str}") from exc
                    raise
            else:
                root_res = Path(raw_root_s).resolve()
                target_res = Path(raw_path_s).resolve()
                try:
                    target_res.relative_to(root_res)
                except ValueError as exc:
                    raise PermissionError(f"Log path outside allowed root ({allowed_root}): {path_str}") from exc
                if target_res == root_res:
                    raise PermissionError(f"Log path equals allowed root ({allowed_root}): {path_str}")
                cur_chk = Path(raw_root_s)
                for comp in target_res.relative_to(root_res).parts:
                    cur_chk = cur_chk / comp
                    if cur_chk.is_symlink():
                        raise PermissionError(f"Refused to follow symlink component in log path: {path_str}")
                try:
                    fd = os.open(path_str, flags)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise PermissionError(f"Refused to follow symlink log path: {path_str}") from exc
                    raise
        elif expected_uids is not None and hasattr(os, "geteuid") and supports_posix_dir_fd:
            dir_fd = os.open(str(p.parent), os.O_RDONLY | os.O_DIRECTORY)
            traversed_dir_stats.append(os.fstat(dir_fd))
            try:
                fd = os.open(p.name, flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise PermissionError(f"Refused to follow symlink log path: {path_str}") from exc
                raise
        else:
            try:
                fd = os.open(path_str, flags)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise PermissionError(f"Refused to follow symlink log path: {path_str}") from exc
                raise
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Refused to read non-regular log file: {path_str}")
        if expected_uids is not None and hasattr(os, "geteuid"):
            allowed_uid_set = {
                int(u) for u in expected_uids if isinstance(u, int) and not isinstance(u, bool) and int(u) >= 0
            }
            if int(st.st_uid) not in allowed_uid_set:
                allow_net_squash = False
                if allowed_uid_set and dir_fd >= 0:
                    dir_st = traversed_dir_stats[-1] if traversed_dir_stats else os.fstat(dir_fd)
                    eff_root = allowed_root if allowed_root is not None else str(p.parent)
                    if real_root is None:
                        try:
                            real_root = os.path.realpath(eff_root)
                        except OSError:
                            real_root = None
                    cur_euid = int(os.geteuid())
                    dropped_match = cur_euid != 0 and cur_euid in allowed_uid_set
                    allow_net_squash = _is_network_fs_squashed_owner_allowed(
                        file_st=st,
                        dir_st=dir_st,
                        root_norm=eff_root,
                        real_root=real_root,
                        mountinfo_path=mountinfo_path,
                        traversed_dir_stats=traversed_dir_stats or [dir_st],
                        reader_euid=cur_euid,
                        expected_uid=cur_euid if dropped_match else None,
                        dropped_to_expected=dropped_match,
                        squashed_log_roots=list(squashed_log_roots or ()),
                    )
                if not allow_net_squash:
                    raise PermissionError(
                        f"Refused to read log file not owned by job user (st_uid={st.st_uid}): {path_str}"
                    )
        size = int(st.st_size)
        truncated_bytes = size > max_bytes
        with os.fdopen(fd, "rb") as f:
            fd = -1
            if truncated_bytes:
                f.seek(size - max_bytes)
            raw = f.read(max_bytes)
    finally:
        if fd >= 0:
            os.close(fd)
        if dir_fd >= 0:
            os.close(dir_fd)
    text = raw.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    if truncated_bytes and len(all_lines) > 1:
        # First line may be partial after seeking mid-file; keep single-line logs intact
        all_lines = all_lines[1:]
    eff_lines = max(1, int(lines))
    clipped = all_lines[-eff_lines:]
    truncated = truncated_bytes or (len(all_lines) > len(clipped))
    return "\n".join(clipped), len(clipped), truncated


def parse_strict_int(value: Any, label: str, *, default: int | None = None) -> int:
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"{label} is required and must be an integer")
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
    raise ValueError(f"{label} must be an integer, got {value!r}")


def parse_strict_bool(value: Any, label: str = "flag", *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    raise ValueError(f"{label} must be a boolean, got {value!r}")


def validate_gpu_index(gpu_index: int) -> int:
    if isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or gpu_index < 0 or gpu_index > 128:
        raise ValueError(f"Invalid gpu_index: {gpu_index!r}")
    return gpu_index


def _to_str_list(val: Any) -> list[str]:
    if val is None or val == "":
        return []
    if isinstance(val, str):
        return [s.strip() for s in val.split(",") if s.strip()]
    if isinstance(val, (list, tuple, set)):
        return [str(s).strip() for s in val if str(s).strip()]
    raise ValueError(f"Expected string or list of strings, got {type(val).__name__}")


@dataclass
class SubmitJobSpec:
    """Validated job submission specification for SchedulerPlugin implementations."""

    job_kind: Literal["command", "interactive", "experiment"] = "command"
    name: str = "rexp-job"
    command: str = ""
    partition: str | None = None
    nodelist: list[str] = field(default_factory=list)
    candidate_nodes: list[str] = field(default_factory=list)
    exclude_nodes: list[str] = field(default_factory=list)
    gpu_type: str | None = None
    gpu_count: int = 0
    features: list[str] = field(default_factory=list)
    exclude_features: list[str] = field(default_factory=list)
    cpus: int = 2
    mem_mb: int = 4096
    time_limit: str | None = None
    enforce_nvlink: bool = False
    workdir: str | None = None
    output_path: str | None = None
    error_path: str | None = None
    signal_before_end: str | None = None
    user: str | None = None
    project: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    _internal_env: dict[str, str] = field(default_factory=dict, repr=False)
    stage_id: str | None = None
    stage_target_dir: str | None = None
    inline_files: list[dict[str, Any]] | None = None

    def effective_env(self) -> dict[str, str]:
        """Return merged user `extra_env` and Hub-internal `_internal_env` (internal takes precedence)."""
        return {**self.extra_env, **self._internal_env}

    def validate(self) -> "SubmitJobSpec":
        if self.job_kind not in VALID_JOB_KINDS:
            raise ValueError(f"job_kind must be one of {VALID_JOB_KINDS}, got {self.job_kind!r}")
        self.name = validate_job_name(self.name)
        if self.partition is not None and str(self.partition).strip() != "":
            self.partition = validate_slurm_ident(self.partition, label="partition")
        else:
            self.partition = None
        self.nodelist = validate_node_list(self.nodelist, label="nodelist")
        self.candidate_nodes = validate_node_list(self.candidate_nodes, label="candidate_nodes")
        self.exclude_nodes = validate_node_list(self.exclude_nodes, label="exclude_nodes")
        if self.nodelist and self.candidate_nodes:
            raise ValueError("Cannot specify both nodelist and candidate_nodes in the same job submission")
        overlap_nodes = set(self.nodelist) & set(self.exclude_nodes)
        if overlap_nodes:
            raise ValueError(f"Nodes cannot be both selected and excluded: {sorted(overlap_nodes)}")
        overlap_candidates = set(self.candidate_nodes) & set(self.exclude_nodes)
        if overlap_candidates:
            raise ValueError(f"Nodes cannot be both in candidate_nodes and excluded: {sorted(overlap_candidates)}")

        self.gpu_type = validate_gpu_type(self.gpu_type)
        if isinstance(self.gpu_count, bool) or not isinstance(self.gpu_count, int) or self.gpu_count < 0 or self.gpu_count > 64:
            raise ValueError(f"gpu_count must be an integer between 0 and 64, got {self.gpu_count!r}")
        if self.gpu_type and self.gpu_count == 0:
            self.gpu_count = 1

        self.features = validate_feature_list(self.features, label="feature")
        self.exclude_features = validate_feature_list(self.exclude_features, label="exclude_feature")
        overlap_feats = set(self.features) & set(self.exclude_features)
        if overlap_feats:
            raise ValueError(f"Features cannot be both required and excluded: {sorted(overlap_feats)}")

        if isinstance(self.cpus, bool) or not isinstance(self.cpus, int) or self.cpus < 1 or self.cpus > 1024:
            raise ValueError(f"cpus must be an integer between 1 and 1024, got {self.cpus!r}")
        if isinstance(self.mem_mb, bool) or not isinstance(self.mem_mb, int) or self.mem_mb < 64 or self.mem_mb > 8 * 1024 * 1024:
            raise ValueError(f"mem_mb must be an integer between 64 and 8388608, got {self.mem_mb!r}")

        self.time_limit = validate_time_limit(self.time_limit)
        self.enforce_nvlink = bool(self.enforce_nvlink)
        if self.enforce_nvlink and "nvlink" in self.exclude_features:
            raise ValueError("Cannot both enforce_nvlink=True and exclude feature 'nvlink'")
        self.workdir = validate_workdir(self.workdir)
        self.output_path = validate_log_path(self.output_path, label="output_path")
        self.error_path = validate_log_path(self.error_path, label="error_path")
        self.signal_before_end = validate_signal(self.signal_before_end)

        if self.user is not None and str(self.user).strip() != "":
            self.user = validate_slurm_ident(self.user, label="user")
        else:
            self.user = None

        if self.project is not None and str(self.project).strip() != "":
            self.project = validate_slurm_ident(self.project, label="project")
        else:
            self.project = None

        cmd = str(self.command or "").strip()
        if "\x00" in cmd:
            raise ValueError("command must not contain NUL bytes")
        if self.job_kind in ("command", "experiment") and not cmd:
            raise ValueError(f"command is required for job_kind={self.job_kind!r}")
        self.command = cmd

        if not isinstance(self.extra_env, Mapping):
            raise ValueError("extra_env must be an object mapping variable names to strings")
        clean_env: dict[str, str] = {}
        for k, v in (self.extra_env or {}).items():
            key = str(k).strip()
            if not _SAFE_ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            upper_key = key.upper()
            if upper_key in _FORBIDDEN_ENV_KEYS or upper_key.startswith(_FORBIDDEN_ENV_PREFIXES):
                raise ValueError(f"Forbidden environment variable name: {key!r}")
            val_str = str(v)
            if "\x00" in val_str or "\n" in val_str or "\r" in val_str:
                raise ValueError(f"Invalid environment value for {key!r} (control characters are forbidden)")
            clean_env[key] = val_str
        self.extra_env = clean_env

        if not isinstance(self._internal_env, Mapping):
            raise ValueError("_internal_env must be an object mapping variable names to strings")
        clean_internal_env: dict[str, str] = {}
        for k, v in (self._internal_env or {}).items():
            key = str(k).strip()
            if not _SAFE_ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid internal environment variable name: {k!r}")
            val_str = str(v)
            if "\x00" in val_str or "\n" in val_str or "\r" in val_str:
                raise ValueError(f"Invalid internal environment value for {key!r}")
            clean_internal_env[key] = val_str
        self._internal_env = clean_internal_env

        from rexp.hub.job_staging import (
            JobStageError,
            validate_stage_id,
            validate_stage_target_dir,
        )

        if self.stage_id is not None and str(self.stage_id).strip() != "":
            try:
                self.stage_id = validate_stage_id(self.stage_id)
            except JobStageError as exc:
                raise ValueError(str(exc)) from exc
        else:
            self.stage_id = None

        if self.stage_target_dir is not None and str(self.stage_target_dir).strip() != "":
            try:
                self.stage_target_dir = validate_stage_target_dir(self.stage_target_dir)
            except JobStageError as exc:
                raise ValueError(str(exc)) from exc
        else:
            self.stage_target_dir = None

        if self.inline_files is not None:
            if not isinstance(self.inline_files, list) or len(self.inline_files) == 0:
                raise ValueError("inlineFiles must be a non-empty list of file objects")
            normalized_inline: list[dict[str, Any]] = []
            for idx, entry in enumerate(self.inline_files):
                if not isinstance(entry, Mapping):
                    raise ValueError(f"inlineFiles[{idx}] must be a JSON object")
                normalized_inline.append(dict(entry))
            self.inline_files = normalized_inline

        if self.stage_id is not None and self.inline_files is not None:
            raise ValueError("Cannot specify both stageId and inlineFiles in the same job submission")
        if self.job_kind == "interactive" and (
            self.stage_id is not None or self.inline_files is not None or self.stage_target_dir is not None
        ):
            raise ValueError("File staging (stageId/inlineFiles) is not supported for interactive jobs")
        return self

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SubmitJobSpec":
        """Construct and validate a SubmitJobSpec accepting snake_case or camelCase keys."""
        if not isinstance(raw, Mapping):
            raise ValueError("Job specification payload must be a JSON object")

        def pick(*keys: str, default: Any = None) -> Any:
            for key in keys:
                if key in raw and raw[key] is not None:
                    return raw[key]
            return default

        job_kind = str(pick("job_kind", "jobKind", default="command")).strip()
        command = str(pick("command", "cmd", default="")).strip()
        if job_kind == "experiment" and not command:
            project = str(pick("project", default="") or "").strip()
            version = str(pick("version", default="v1") or "v1").strip()
            config_file = str(pick("config", "configPath", "config_path", default="") or "").strip()
            if project and config_file:
                clean_proj = validate_slurm_ident(project, label="project")
                clean_ver = validate_slurm_ident(version, label="version")
                if (
                    config_file.startswith("-")
                    or ".." in config_file.split("/")
                    or not _SAFE_CONFIG_PATH_RE.fullmatch(config_file)
                ):
                    raise ValueError(f"Invalid experiment config path: {config_file!r}")
                command = f"rexp exec {shlex.quote(clean_proj)} {shlex.quote(clean_ver)} --config={shlex.quote(config_file)}"

        raw_extra_env = pick("extra_env", "extraEnv", default={})
        if raw_extra_env is None:
            raw_extra_env = {}
        if not isinstance(raw_extra_env, Mapping):
            raise ValueError("extra_env must be a JSON object")

        spec = cls(
            job_kind=job_kind,  # type: ignore[arg-type]
            name=str(pick("name", "job_name", "jobName", default="rexp-job")).strip(),
            command=command,
            partition=pick("partition"),
            nodelist=_to_str_list(pick("nodelist", "nodeList", "nodes")),
            candidate_nodes=_to_str_list(pick("candidate_nodes", "candidateNodes")),
            exclude_nodes=_to_str_list(pick("exclude_nodes", "excludeNodes")),
            gpu_type=pick("gpu_type", "gpuType"),
            gpu_count=parse_strict_int(pick("gpu_count", "gpuCount"), "gpu_count", default=0),
            features=_to_str_list(pick("features", "constraints")),
            exclude_features=_to_str_list(pick("exclude_features", "excludeFeatures")),
            cpus=parse_strict_int(pick("cpus", "cpusPerTask"), "cpus", default=2),
            mem_mb=parse_strict_int(pick("mem_mb", "memMb"), "mem_mb", default=4096),
            time_limit=pick("time_limit", "timeLimit"),
            enforce_nvlink=parse_strict_bool(pick("enforce_nvlink", "enforceNvlink"), "enforce_nvlink", default=False),
            workdir=pick("workdir", "workDir"),
            output_path=pick("output_path", "outputPath"),
            error_path=pick("error_path", "errorPath"),
            signal_before_end=pick("signal_before_end", "signalBeforeEnd"),
            user=pick("user"),
            project=pick("project"),
            extra_env=dict(raw_extra_env),
            stage_id=pick("stage_id", "stageId"),
            stage_target_dir=pick("stage_target_dir", "stageTargetDir"),
            inline_files=pick("inline_files", "inlineFiles"),
        )
        return spec.validate()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "jobKind": self.job_kind,
            "name": self.name,
            "command": self.command,
            "partition": self.partition,
            "nodelist": list(self.nodelist),
            "candidateNodes": list(self.candidate_nodes),
            "excludeNodes": list(self.exclude_nodes),
            "gpuType": self.gpu_type,
            "gpuCount": self.gpu_count,
            "features": list(self.features),
            "excludeFeatures": list(self.exclude_features),
            "cpus": self.cpus,
            "memMb": self.mem_mb,
            "timeLimit": self.time_limit,
            "enforceNvlink": self.enforce_nvlink,
            "workdir": self.workdir,
            "outputPath": self.output_path,
            "errorPath": self.error_path,
            "signalBeforeEnd": self.signal_before_end,
            "user": self.user,
            "project": self.project,
            "extraEnv": dict(self.extra_env),
            "stageId": self.stage_id,
            "stageTargetDir": self.stage_target_dir,
        }
        if self.inline_files is not None:
            out["inlineFileCount"] = len(self.inline_files)
        return out


# ---------------------------------------------------------------------------
# AuthContext & Capabilities / Node normalization (web/src/types.ts compatible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthContext:
    """Authenticated caller identity passed through HTTP/SSE and module plugins."""

    user_id: str
    name: str
    email: str = ""
    groups: tuple[str, ...] = ()
    role: Literal["admin", "writer", "viewer"] = "admin"
    strategy: str = "none"
    authenticated: bool = True

    def to_client_dict(self) -> dict[str, Any]:
        return {
            "id": self.user_id,
            "name": self.name,
            "email": self.email,
            "groups": list(self.groups),
            "role": self.role,
            "strategy": self.strategy,
        }


DEFAULT_CAPABILITIES: dict[str, bool] = {
    "listInstances": False,
    "telemetryGpu": False,
    "telemetryCpu": False,
    "healthCheck": False,
    "market": False,
    "billing": False,
    "create": False,
    "power": False,
    "release": False,
    "nonGpu": False,
}


def normalize_capabilities(partial: Mapping[str, Any] | None = None) -> dict[str, bool]:
    merged = dict(DEFAULT_CAPABILITIES)
    if partial:
        for k in DEFAULT_CAPABILITIES:
            if k in partial:
                merged[k] = bool(partial[k])
    return merged


def num_or_null(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text or text in ("[N/A]", "N/A", "Not Supported", "-"):
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _normalize_excluded_gpus(raw_list: Any) -> list[int]:
    if not raw_list:
        return []
    out: list[int] = []
    seen: set[int] = set()
    for item in raw_list:
        if isinstance(item, bool):
            continue
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if idx >= 0 and idx not in seen:
            seen.add(idx)
            out.append(idx)
    out.sort()
    return out


def _normalize_physical_to_slurm_map(raw_map: Any, excluded_gpus: Sequence[int]) -> dict[str, int]:
    if not isinstance(raw_map, Mapping):
        return {}
    excluded_set = set(excluded_gpus)
    out: dict[str, int] = {}
    for k, v in raw_map.items():
        try:
            phys = int(k)
            slurm_idx = int(v)
        except (TypeError, ValueError):
            continue
        if phys < 0 or slurm_idx < 0 or phys in excluded_set:
            continue
        out[str(phys)] = slurm_idx
    return out


def compute_physical_to_slurm_index(
    physical_indices: Sequence[int],
    excluded_gpus: Sequence[int] = (),
    explicit_map: Mapping[Any, Any] | None = None,
    *,
    slurm_total_gpus: int | None = None,
) -> dict[int, int]:
    """Compute physical GPU index -> Slurm GRES index mapping.

    Uses explicit mapping when provided. When `slurm_total_gpus` equals or exceeds
    the total number of physical GPUs (e.g. a faulty GPU is still present in
    `gres.conf` as `v100_faulty`), defaults to identity `{phys: phys}` for usable
    GPUs instead of shifting indices. Otherwise compresses non-excluded physical
    indices in ascending order to `0..N-1` (e.g. physical `[0, 1]` with
    `excluded=[0]` and `gres.conf` omitting GPU 0 maps physical `1 -> slurm 0`).
    """
    excluded_set = {int(i) for i in excluded_gpus if not isinstance(i, bool) and int(i) >= 0}
    if explicit_map:
        resolved: dict[int, int] = {}
        for k, v in explicit_map.items():
            if isinstance(k, bool) or isinstance(v, bool):
                continue
            try:
                p, s = int(k), int(v)
            except (TypeError, ValueError):
                continue
            if p >= 0 and s >= 0 and p not in excluded_set:
                resolved[p] = s
        if resolved:
            return resolved

    all_phys = sorted({int(i) for i in physical_indices if not isinstance(i, bool) and int(i) >= 0})
    usable = [phys for phys in all_phys if phys not in excluded_set]
    if not excluded_set:
        return {phys: phys for phys in usable}
    if slurm_total_gpus is not None and not isinstance(slurm_total_gpus, bool):
        total_phys_count = len(set(all_phys) | excluded_set)
        if int(slurm_total_gpus) >= total_phys_count and total_phys_count > 0:
            return {phys: phys for phys in usable}
    return {phys: slurm_idx for slurm_idx, phys in enumerate(usable)}


_NORMALIZED_SECRET_KEYS: frozenset[str] = frozenset({
    "password", "passwd", "secret", "token", "privatekey", "apikey", "xapikey",
    "accesskey", "secretkey", "sk", "ak", "authorization", "cookie",
    "credential", "credentials", "bearer", "sshpassword", "webtoken", "devtoken",
})


def _is_secret_key_name(key: str) -> bool:
    low = str(key).strip().lower()
    if low in _SECRET_KEY_TOKENS:
        return True
    compact = re.sub(r"[^a-z0-9]", "", low)
    if compact in _NORMALIZED_SECRET_KEYS or compact.endswith(_SECRET_KEY_SUFFIXES):
        return True
    words = [tok.lower() for tok in _KEY_WORD_RE.findall(str(key))]
    if any(w in _SECRET_KEY_TOKENS for w in words):
        return True
    bigrams = {f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)}
    return bool(bigrams & _SECRET_KEY_TOKENS)


def _sanitize_recursive(value: Any, *, _depth: int = 0) -> Any:
    if _depth > 16:
        return None
    if isinstance(value, Mapping):
        return {
            str(k): _sanitize_recursive(v, _depth=_depth + 1)
            for k, v in value.items()
            if not _is_secret_key_name(str(k))
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_recursive(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return redact_bearer_tokens(value)
    return value


def sanitize_event_payload(value: Any) -> Any:
    """Recursively strip secret keys and redact Bearer tokens from event metadata."""
    return _sanitize_recursive(value)


def normalize_node(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a NodeDescriptor registered by any ProviderPlugin."""
    node_id = str(raw.get("id") or "").strip()
    provider = str(raw.get("provider") or "").strip()
    if not node_id or not provider:
        raise ValueError("Node descriptor requires id and provider")

    accelerator = str(raw.get("accelerator") or "nvidia")
    excluded_gpus = _normalize_excluded_gpus(raw.get("excludedGpus") or raw.get("excluded_gpus"))
    raw_reasons = raw.get("excludedGpuReasons") or raw.get("excluded_gpu_reasons") or {}
    excluded_reasons = {str(k): str(v) for k, v in raw_reasons.items()} if isinstance(raw_reasons, Mapping) else {}
    for idx in excluded_gpus:
        excluded_reasons.setdefault(str(idx), "hardware_fault")
    phys_to_slurm = _normalize_physical_to_slurm_map(
        raw.get("physicalToSlurmIndex") or raw.get("physical_to_slurm_index"),
        excluded_gpus,
    )

    features_raw = raw.get("features") or []
    features = [str(f).strip() for f in features_raw if str(f).strip()]
    tags_raw = raw.get("tags") or []
    tags = [str(t).strip() for t in tags_raw if str(t).strip()]

    zone = str(raw.get("zone") or "").strip()
    if not zone:
        for f in features:
            if f.startswith("zone-"):
                zone = f
                break
        if not zone:
            zone = "cloud" if provider in ("autodl", "scnet", "mornai") else "zone-a"

    pricing = raw.get("pricing")
    if not isinstance(pricing, Mapping):
        pricing = {"amount": 0, "unit": "free", "currency": "CNY"}
    else:
        pricing = {
            "amount": float(pricing.get("amount", 0) or 0),
            "unit": str(pricing.get("unit") or "free"),
            "currency": str(pricing.get("currency") or "CNY"),
        }

    return {
        "id": node_id,
        "provider": provider,
        "name": str(raw.get("name") or node_id),
        "group": str(raw.get("group") or provider),
        "region": str(raw.get("region") or ""),
        "zone": zone,
        "status": str(raw.get("status") or "running"),
        "os": "windows" if str(raw.get("os") or "linux").lower() == "windows" else "linux",
        "accelerator": accelerator,
        "noGpu": bool(raw.get("noGpu") or raw.get("no_gpu") or accelerator == "none"),
        "protected": bool(raw.get("protected", False)),
        "ssh": dict(raw["ssh"]) if isinstance(raw.get("ssh"), Mapping) else None,
        "gpuFilter": str(raw["gpuFilter"]) if raw.get("gpuFilter") else None,
        "pricing": pricing,
        "tags": tags,
        "features": features,
        "slurmNode": str(raw.get("slurmNode") or raw.get("slurm_node") or "") or None,
        "excludedGpus": excluded_gpus,
        "excludedGpuReasons": excluded_reasons,
        "physicalToSlurmIndex": phys_to_slurm,
        "capabilities": normalize_capabilities(raw.get("capabilities")),
        "preemption": dict(raw["preemption"]) if isinstance(raw.get("preemption"), Mapping) else None,
        "meta": dict(raw.get("meta") or {}) if isinstance(raw.get("meta"), Mapping) else {},
    }


def sanitize_node_for_client(node: Mapping[str, Any]) -> dict[str, Any]:
    """Strip secrets/credentials before sending node metadata over HTTP/SSE."""
    raw_ssh = node.get("ssh")
    ssh_out: dict[str, Any] | None = None
    if isinstance(raw_ssh, Mapping):
        hint = raw_ssh.get("commandHint")
        if not hint:
            if raw_ssh.get("local"):
                hint = "local"
            elif raw_ssh.get("alias"):
                hint = f"ssh {raw_ssh['alias']}"
            elif raw_ssh.get("host"):
                user = raw_ssh.get("user") or "root"
                port = int(raw_ssh.get("port") or 22)
                port_part = f" -p {port}" if port != 22 else ""
                hint = f"ssh {user}@{raw_ssh['host']}{port_part}"
        ssh_out = {
            "local": True if raw_ssh.get("local") else None,
            "alias": raw_ssh.get("alias"),
            "host": raw_ssh.get("host"),
            "port": raw_ssh.get("port"),
            "user": raw_ssh.get("user"),
            "jumpHost": raw_ssh.get("jumpHost"),
            "commandHint": hint,
        }
        ssh_out = {k: v for k, v in ssh_out.items() if v is not None}

    result = dict(node)
    result["ssh"] = ssh_out
    raw_meta = node.get("meta")
    if isinstance(raw_meta, Mapping):
        result["meta"] = _sanitize_recursive(raw_meta)
    return result


# ---------------------------------------------------------------------------
# External-process free-VRAM availability threshold & live free-VRAM filtering
# ---------------------------------------------------------------------------

DEFAULT_EXTERNAL_FREE_MEM_MIB = 16384.0
DEFAULT_EXTERNAL_FREE_MEM_PCT = 75.0
DEFAULT_EXTERNAL_MAX_SM_PCT = 5.0
DEFAULT_EXTERNAL_MAX_MEM_PCT = 5.0
DEFAULT_EXTERNAL_MAX_UTIL = DEFAULT_EXTERNAL_MAX_SM_PCT


@dataclass(frozen=True)
class ExternalThresholdPolicy:
    """Free-VRAM + process-level compute threshold for tolerating light external GPU processes.

    Device-level NVML `GPU-Util` and `POWER` are NEVER used for occupancy or
    light-occupied classification. Compute activity is evaluated strictly from
    per-process `nvidia-smi pmon` SM (`max_sm_pct`) and memory-controller
    (`max_mem_pct`) percentages alongside VRAM availability.

    When both `free_mem_mib > 0` and `free_mem_pct > 0`:
    - GPUs with `memTotalMiB > free_mem_mib` require `freeMiB >= free_mem_mib`.
    - GPUs with `memTotalMiB <= free_mem_mib` (e.g. 12 GiB / 16 GiB cards)
      automatically degrade to requiring `freePct >= free_mem_pct`.
    Setting both `free_mem_mib` and `free_mem_pct` to `0` or `None` disables
    tolerance (strict mode).
    """

    free_mem_mib: float | None = DEFAULT_EXTERNAL_FREE_MEM_MIB
    free_mem_pct: float | None = DEFAULT_EXTERNAL_FREE_MEM_PCT
    max_sm_pct: float = DEFAULT_EXTERNAL_MAX_SM_PCT
    max_mem_pct: float = DEFAULT_EXTERNAL_MAX_MEM_PCT

    def __init__(
        self,
        free_mem_mib: float | None = DEFAULT_EXTERNAL_FREE_MEM_MIB,
        free_mem_pct: float | None = DEFAULT_EXTERNAL_FREE_MEM_PCT,
        max_sm_pct: float | None = None,
        max_mem_pct: float = DEFAULT_EXTERNAL_MAX_MEM_PCT,
        *,
        max_util: float | None = None,
    ) -> None:
        eff_sm = (
            max_sm_pct
            if max_sm_pct is not None
            else (max_util if max_util is not None else DEFAULT_EXTERNAL_MAX_SM_PCT)
        )
        object.__setattr__(self, "free_mem_mib", free_mem_mib)
        object.__setattr__(self, "free_mem_pct", free_mem_pct)
        object.__setattr__(self, "max_sm_pct", eff_sm)
        object.__setattr__(self, "max_mem_pct", max_mem_pct)

    @property
    def max_util(self) -> float:
        return self.max_sm_pct

    def to_dict(self) -> dict[str, float | None]:
        return {
            "freeMemMiB": self.free_mem_mib,
            "freeMemPct": self.free_mem_pct,
            "maxSmPct": self.max_sm_pct,
            "maxMemPct": self.max_mem_pct,
            "maxUtil": self.max_sm_pct,
        }


def parse_finite_float(raw: Any) -> float | None:
    """Return a finite float if `raw` is a non-bool numeric value, else None."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val


def aggregate_process_compute_activity(
    processes: Sequence[Mapping[str, Any]],
    *,
    pmon_available: bool | None = None,
) -> tuple[float | None, float | None]:
    """Aggregate per-process `pmon` `(max_sm_pct, max_mem_pct)` across non-exempt GPU processes.

    Returns:
    - `(None, None)` when `processes` is empty and `pmon_available is False` (unverified compute).
    - `(0.0, 0.0)` when `processes` is empty and `pmon_available` is True/unspecified.
    - `(None, None)` when processes exist without numeric `pmon` SM/MEM readings.
    - `(float("nan"), ...)` for any axis carrying an explicitly malformed non-numeric/bool reading,
      causing `evaluate_external_gpu_threshold` to fail closed.
    """
    if not processes:
        if pmon_available is False:
            return (None, None)
        return (0.0, 0.0)
    max_sm: float | None = None
    max_mem: float | None = None
    sm_invalid = False
    mem_invalid = False
    for proc in processes:
        if not isinstance(proc, Mapping):
            continue
        raw_sm = proc.get("smPct") if "smPct" in proc else proc.get("sm_pct")
        if raw_sm is not None:
            sm_val = parse_finite_float(raw_sm)
            if sm_val is None:
                sm_invalid = True
            else:
                sm_clamped = max(0.0, sm_val)
                max_sm = sm_clamped if max_sm is None else max(max_sm, sm_clamped)
        raw_mem = proc.get("memPct") if "memPct" in proc else proc.get("mem_pct")
        if raw_mem is not None:
            mem_val = parse_finite_float(raw_mem)
            if mem_val is None:
                mem_invalid = True
            else:
                mem_clamped = max(0.0, mem_val)
                max_mem = mem_clamped if max_mem is None else max(max_mem, mem_clamped)
    out_sm: float | None = float("nan") if sm_invalid else max_sm
    out_mem: float | None = float("nan") if mem_invalid else max_mem
    return (out_sm, out_mem)


def extract_external_threshold_overrides(
    cfg: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Extract per-node external threshold overrides supporting camelCase and snake_case keys."""
    if not isinstance(cfg, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key in ("external_threshold_overrides", "externalThresholdOverrides"):
        raw = cfg.get(key)
        if isinstance(raw, Mapping):
            for node_k, node_v in raw.items():
                if isinstance(node_v, Mapping):
                    prev = out.get(str(node_k))
                    out[str(node_k)] = {**(prev or {}), **dict(node_v)}
    return out


def _extract_threshold_float(
    sources: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    default: float | None,
    *,
    allow_none: bool = True,
) -> float | None:
    for src in sources:
        for key in keys:
            if key in src:
                raw = src[key]
                if raw is None:
                    return None if allow_none else default
                val = parse_finite_float(raw)
                if val is None:
                    # Fail-closed on explicitly malformed bool/non-numeric/non-finite config values
                    return 0.0
                return max(0.0, val)
    return default


def parse_external_threshold_policy(
    cfg: Mapping[str, Any] | None,
    node_name: str | None = None,
) -> ExternalThresholdPolicy:
    """Parse `ExternalThresholdPolicy` from config mapping with optional per-node overrides."""
    base_cfg: Mapping[str, Any] = cfg if isinstance(cfg, Mapping) else {}
    sources: list[Mapping[str, Any]] = []
    if node_name:
        overrides = extract_external_threshold_overrides(base_cfg)
        node_override = overrides.get(str(node_name))
        if isinstance(node_override, Mapping):
            sources.append(node_override)
    sources.append(base_cfg)

    free_mem_mib = _extract_threshold_float(
        sources,
        ("externalFreeMemMiB", "external_free_mem_mib", "freeMemMiB", "free_mem_mib"),
        DEFAULT_EXTERNAL_FREE_MEM_MIB,
        allow_none=True,
    )
    free_mem_pct = _extract_threshold_float(
        sources,
        ("externalFreeMemPct", "external_free_mem_pct", "freeMemPct", "free_mem_pct"),
        DEFAULT_EXTERNAL_FREE_MEM_PCT,
        allow_none=True,
    )
    max_sm_pct = _extract_threshold_float(
        sources,
        (
            "externalMaxSmPct",
            "external_max_sm_pct",
            "maxSmPct",
            "max_sm_pct",
            "externalMaxUtil",
            "external_max_util",
            "maxUtil",
            "max_util",
        ),
        DEFAULT_EXTERNAL_MAX_SM_PCT,
        allow_none=False,
    )
    max_mem_pct = _extract_threshold_float(
        sources,
        ("externalMaxMemPct", "external_max_mem_pct", "maxMemPct", "max_mem_pct"),
        DEFAULT_EXTERNAL_MAX_MEM_PCT,
        allow_none=False,
    )
    return ExternalThresholdPolicy(
        free_mem_mib=free_mem_mib,
        free_mem_pct=free_mem_pct,
        max_sm_pct=DEFAULT_EXTERNAL_MAX_SM_PCT if max_sm_pct is None else float(max_sm_pct),
        max_mem_pct=DEFAULT_EXTERNAL_MAX_MEM_PCT if max_mem_pct is None else float(max_mem_pct),
    )


def evaluate_external_gpu_threshold(
    mem_used_mib: float | int | None,
    mem_total_mib: float | int | None,
    util: float | int | None = None,
    has_procs: bool = False,
    policy: ExternalThresholdPolicy | None = None,
    *,
    busy_mem_mib: float = 500.0,
    busy_util: float | None = None,
    sm_active: float | int | None = None,
    dram_active: float | int | None = None,
    busy_sm_pct: float = 5.0,
    busy_mem_pct: float = 5.0,
    pmon_available: bool = False,
) -> dict[str, Any]:
    """Classify a non-Slurm GPU into `idle`, `light_occupied`, or `external`.

    Device-level NVML `GPU-Util` (`util` / `busy_util`) and `POWER` are NEVER used
    in occupancy or light-occupied decisions. Only real process-level compute
    signals (`has_procs`, `mem_used_mib`, and `pmon` `sm_active` / `dram_active`)
    participate in classification.

    Three-state signal contract:
    1. Truly idle (`has_procs=False`, valid `mem_used_mib <= busy_mem_mib`, no active/invalid
       `sm_active`/`dram_active`) -> always `idle`, even if device-level `util == 100`.
    2. Occupied with `pmon_available=False` and no explicit valid `sm_active`/`dram_active`
       reading -> strictly Fail-Closed `external` (never exempts as `light_occupied`).
    3. Occupied with `pmon_available=True` (or explicit valid `sm_active`/`dram_active`):
       when `pmon` is healthy and emits `-` (`None`) for an idle process in the 1s window,
       effective compute activity is `0.0`; resolves to `light_occupied` iff free VRAM and
       `max_sm_pct`/`max_mem_pct` thresholds all pass.

    Fail-safe guarantees:
    - Unknown/non-positive `memTotalMiB <= 0` NEVER exempts an occupied GPU (`external`).
    - Missing, bool, non-numeric, or non-finite `mem_used_mib` fails closed (`external`).
    - Malformed (bool/non-numeric/non-finite) `sm_active` or `dram_active` fails closed (`external`).
    - Process-level `sm_active > policy.max_sm_pct` or `dram_active > policy.max_mem_pct`
      always resolves to `external`.
    """
    _ = (util, busy_util)
    eff_policy = policy if policy is not None else ExternalThresholdPolicy()

    used = parse_finite_float(mem_used_mib)
    total = parse_finite_float(mem_total_mib)
    sm = parse_finite_float(sm_active)
    dram = parse_finite_float(dram_active)

    free_mib: float | None = None
    free_pct: float | None = None
    raw_free_pct: float | None = None
    if total is not None and total > 0.0 and used is not None:
        free_mib = max(0.0, total - max(0.0, used))
        raw_free_pct = (free_mib / total) * 100.0
        free_pct = round(raw_free_pct, 2)

    sm_invalid = (sm_active is not None) and (sm is None)
    dram_invalid = (dram_active is not None) and (dram is None)
    occupied = (
        bool(has_procs)
        or (used is None)
        or (used > float(busy_mem_mib))
        or sm_invalid
        or (sm is not None and sm > float(busy_sm_pct))
        or dram_invalid
        or (dram is not None and dram > float(busy_mem_pct))
    )
    if not occupied:
        return {
            "status": "idle",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": sm,
            "dramActive": dram,
        }

    # Fail-closed: unknown/missing/invalid VRAM or malformed process-level SM/DRAM reading cannot be exempted
    if free_mib is None or raw_free_pct is None or sm_invalid or dram_invalid:
        return {
            "status": "external",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": sm,
            "dramActive": dram,
        }

    # Fail-closed: occupied GPU with unavailable pmon and no explicit valid process-level reading
    has_valid_compute_signal = bool(pmon_available) or (sm is not None) or (dram is not None)
    if not has_valid_compute_signal:
        return {
            "status": "external",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": sm,
            "dramActive": dram,
        }

    # Healthy pmon channel emitting `-` (`None`) for an idle process represents 0.0% compute in that window
    eff_sm: float | None = (0.0 if sm is None else sm) if pmon_available else sm
    eff_dram: float | None = (0.0 if dram is None else dram) if pmon_available else dram

    max_sm_val = parse_finite_float(eff_policy.max_sm_pct)
    max_mem_val = parse_finite_float(eff_policy.max_mem_pct)
    if max_sm_val is None or max_mem_val is None:
        return {
            "status": "external",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": eff_sm,
            "dramActive": eff_dram,
        }
    if (eff_sm is not None and eff_sm > max_sm_val) or (eff_dram is not None and eff_dram > max_mem_val):
        return {
            "status": "external",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": eff_sm,
            "dramActive": eff_dram,
        }

    req_mib_val = parse_finite_float(eff_policy.free_mem_mib)
    req_pct_val = parse_finite_float(eff_policy.free_mem_pct)
    if (eff_policy.free_mem_mib is not None and req_mib_val is None) or (
        eff_policy.free_mem_pct is not None and req_pct_val is None
    ):
        return {
            "status": "external",
            "freeMiB": free_mib,
            "freePct": free_pct,
            "smActive": eff_sm,
            "dramActive": eff_dram,
        }

    req_mib = req_mib_val if (req_mib_val is not None and req_mib_val > 0.0) else 0.0
    req_pct = req_pct_val if (req_pct_val is not None and req_pct_val > 0.0) else 0.0

    if req_mib > 0.0 and req_pct > 0.0:
        if total > req_mib:
            passed = free_mib >= req_mib
        else:
            passed = raw_free_pct >= req_pct
    elif req_mib > 0.0:
        passed = free_mib >= req_mib
    elif req_pct > 0.0:
        passed = raw_free_pct >= req_pct
    else:
        passed = False

    return {
        "status": "light_occupied" if passed else "external",
        "freeMiB": free_mib,
        "freePct": free_pct,
        "smActive": eff_sm,
        "dramActive": eff_dram,
    }


def parse_min_free_vram_gb(query: Mapping[str, Any] | None) -> float | None:
    """Parse and validate `min_free_vram_gb` (or `minFreeVramGb`) in [0, 1024] GiB."""
    if not isinstance(query, Mapping):
        return None
    raw = query.get("min_free_vram_gb")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = query.get("minFreeVramGb")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError("min_free_vram_gb must be a finite number between 0 and 1024")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_free_vram_gb must be a finite number between 0 and 1024") from exc
    if not math.isfinite(val) or val < 0.0 or val > 1024.0:
        raise ValueError("min_free_vram_gb must be a finite number between 0 and 1024")
    return val


DEFAULT_STANDBY_CACHE_MAX_AGE_S = 1800.0


def evaluate_node_free_vram(
    node: Mapping[str, Any] | None,
    *,
    min_free_mib: float = 0.0,
    exclude_slurm_allocated: bool = False,
    allocated_slurm_indices: set[int] | None = None,
    drained_slurm_indices: set[int] | None = None,
    exclude_heavy_external: bool = False,
    allow_standby_cache: bool = False,
    max_standby_age_s: float = DEFAULT_STANDBY_CACHE_MAX_AGE_S,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Evaluate real-time GPU free VRAM availability for a snapshot node.

    Offline, disconnected, error, or zero-telemetry nodes conservatively return
    `telemetryAvailable=False`. When `allow_standby_cache=True`, healthy on-demand
    standby nodes (`status == "running"` and `channels.gpu.state == "idle"`) with
    fresh cached GPU telemetry are evaluated instead of being rejected.
    """
    if not isinstance(node, Mapping):
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "no_live_telemetry",
        }
    if str(node.get("status") or "").strip().lower() != "running":
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "no_live_telemetry",
        }
    if node.get("noGpu"):
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "no_live_telemetry",
        }
    gpu_state = ""
    gpu_error = ""
    channels = node.get("channels")
    if isinstance(channels, Mapping):
        gpu_ch = channels.get("gpu")
        if isinstance(gpu_ch, Mapping):
            gpu_state = str(gpu_ch.get("state") or "").strip().lower()
            gpu_error = str(gpu_ch.get("error") or "").strip()

    is_standby_idle = allow_standby_cache and gpu_state == "idle" and not gpu_error
    if gpu_state and gpu_state != "connected" and not is_standby_idle:
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "no_live_telemetry",
        }

    if is_standby_idle:
        if "gpuUpdatedAt" in node:
            raw_ts = node.get("gpuUpdatedAt")
        else:
            raw_ts = node.get("updatedAt")
            if raw_ts is None:
                raw_ts = node.get("ts")
        ts_val = parse_finite_float(raw_ts)
        if ts_val is None or ts_val <= 0.0:
            return {
                "telemetryAvailable": False,
                "usableGpus": 0,
                "matchingGpus": 0,
                "maxFreeVramMiB": None,
                "reason": "monitoring_standby",
            }
        ts_ms = ts_val if ts_val >= 1e11 else ts_val * 1000.0
        ref_now_ms = float(now_ms) if now_ms is not None else time.time() * 1000.0
        age_s = (ref_now_ms - ts_ms) / 1000.0
        if max_standby_age_s >= 0.0 and age_s > max_standby_age_s:
            return {
                "telemetryAvailable": False,
                "usableGpus": 0,
                "matchingGpus": 0,
                "maxFreeVramMiB": None,
                "reason": "monitoring_standby",
            }

    raw_gpus = node.get("gpus")
    if not isinstance(raw_gpus, Sequence) or not raw_gpus:
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "monitoring_standby" if is_standby_idle else "no_live_telemetry",
        }
    has_live_vram = False
    for g in raw_gpus:
        if not isinstance(g, Mapping):
            continue
        t_val = parse_finite_float(g.get("memTotalMiB"))
        if t_val is not None and t_val > 0.0:
            has_live_vram = True
            break
    if not has_live_vram:
        return {
            "telemetryAvailable": False,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": None,
            "reason": "monitoring_standby" if is_standby_idle else "no_live_telemetry",
        }

    alloc_set = allocated_slurm_indices or set()
    drain_set = drained_slurm_indices or set()
    usable_free_mibs: list[int] = []
    for g in raw_gpus:
        if not isinstance(g, Mapping):
            continue
        if g.get("excluded") or g.get("drained"):
            continue
        total_val = parse_finite_float(g.get("memTotalMiB"))
        if total_val is None or total_val <= 0.0:
            continue
        owner = g.get("owner") if isinstance(g.get("owner"), Mapping) else {}
        owner_src = str(owner.get("source") or "").strip().lower()
        if exclude_slurm_allocated and owner_src == "slurm":
            continue
        if exclude_heavy_external and owner_src == "external":
            continue
        if "slurmIndex" in g:
            s_idx = g.get("slurmIndex")
            if exclude_slurm_allocated and s_idx is None:
                continue
        else:
            s_idx = g.get("index")
        if s_idx is not None and not isinstance(s_idx, bool):
            try:
                s_idx_int = int(s_idx)
            except (TypeError, ValueError):
                s_idx_int = None
            if s_idx_int is not None:
                if exclude_slurm_allocated and s_idx_int in alloc_set:
                    continue
                if s_idx_int in drain_set:
                    continue

        free_val = parse_finite_float(g.get("memFreeMiB"))
        if free_val is not None:
            free_mib = max(0, int(round(free_val)))
        else:
            used_val = parse_finite_float(g.get("memUsedMiB"))
            if used_val is None:
                continue
            free_mib = max(0, int(round(total_val - max(0.0, used_val))))
        usable_free_mibs.append(free_mib)

    if not usable_free_mibs:
        return {
            "telemetryAvailable": True,
            "usableGpus": 0,
            "matchingGpus": 0,
            "maxFreeVramMiB": 0,
        }

    threshold = max(0.0, float(min_free_mib))
    matching = sum(1 for m in usable_free_mibs if float(m) >= threshold)
    return {
        "telemetryAvailable": True,
        "usableGpus": len(usable_free_mibs),
        "matchingGpus": matching,
        "maxFreeVramMiB": max(usable_free_mibs),
    }
