"""Slurm 26.11.1 (`data_parser/v0.0.46`) SchedulerPlugin + in-memory MockSlurmSchedulerPlugin.

Strictly aligned with real Slurm 26.11.1 JSON outputs (`scontrol show node --json`,
`squeue --json`, `sacct --json`) and native single-GPU Drain/Resume:
`scontrol update TresName=gres/gpu NodeName=<node> Index=<idx> Action=Drain|Resume`
"""
from __future__ import annotations

from dataclasses import dataclass, field
import getpass
import json
import math
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Collection, Mapping, Sequence

try:
    import pwd
except ImportError:  # Windows
    pwd = None  # type: ignore[assignment]

from rexp.hub.kernel.contracts import (
    SubmitJobSpec,
    _is_secret_key_name,
    build_allowed_log_roots,
    format_rexp_comment,
    is_safe_local_log_path,
    is_strictly_pending_slurm_job,
    map_slurm_state,
    normalize_squashed_log_roots,
    ok_envelope,
    parse_rexp_comment,
    parse_strict_bool,
    read_local_log_tail,
    validate_gpu_index,
    validate_job_comment,
    validate_job_id,
    validate_log_path,
    validate_node_list,
    validate_reason,
    validate_slurm_ident,
    validate_time_limit,
)


from rexp.hub.plugins.collectors._nvidia_cmd import LINUX_NVIDIA_SMI_PATHS


class JobNotPendingError(RuntimeError):
    """Raised when an atomic pending-only cancel cannot proceed because the job is not strictly PENDING."""

# Slurm sentinel for unset unsigned 32-bit/64-bit numbers (e.g. sacct time.start = 4294967294)
SLURM_NO_VAL = 4294967294

_HUB_SECRET_ENV_PREFIXES: tuple[str, ...] = ("AUTODL_", "SCNET_", "MORNAI_")
_HUB_SECRET_ENV_EXACT: frozenset[str] = frozenset({"REXP_HUB_TOKEN"})
_SLURM_PATH_TOKEN_RE = re.compile(r"%(%|j|J|N|x|u)")
_UNSAFE_WORKDIR_EXACT: frozenset[str] = frozenset({
    "/",
    "/home",
    "/users",
    "/root",
    "/etc",
    "/proc",
    "/sys",
    "/boot",
    "/dev",
    "/var",
    "/opt",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/run",
})
_UNSAFE_WORKDIR_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/boot/",
    "/dev/",
    "/var/lib/",
    "/root/",
    "/usr/",
    "/bin/",
    "/sbin/",
    "/lib/",
    "/lib64/",
    "/run/",
)
_SHARED_TEMP_ROOTS: frozenset[str] = frozenset({"/tmp", "/var/tmp", "/private/tmp"})


def _normalize_dir_for_compare(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
        return None
    if "\\" in s and os.name != "nt":
        return None
    norm = re.sub(r"/+", "/", s.replace("\\", "/"))
    parts = norm.split("/")
    if ".." in parts or "." in parts:
        return None
    is_posix_abs = norm.startswith("/")
    is_win_abs = len(norm) >= 3 and norm[1] == ":" and norm[2] == "/"
    if is_posix_abs:
        collapsed = posixpath.normpath(norm)
        return collapsed if collapsed.startswith("/") else None
    if is_win_abs and os.name == "nt":
        tail = posixpath.normpath(norm[2:])
        if not tail.startswith("/"):
            return None
        return f"{norm[:2].lower()}{tail}"
    return None


def _dir_overlaps(a: str, b: str) -> bool:
    ca = a.lower() if os.name == "nt" else a
    cb = b.lower() if os.name == "nt" else b
    if ca == "/" or cb == "/":
        return True
    return ca == cb or ca.startswith(cb + "/") or cb.startswith(ca + "/")


def _dir_is_same_or_inside(path_norm: str, root_norm: str) -> bool:
    cp = path_norm.lower() if os.name == "nt" else path_norm
    cr = root_norm.lower() if os.name == "nt" else root_norm
    if cr == "/":
        return True
    return cp == cr or cp.startswith(cr + "/")


def collect_hub_protected_dirs(
    *,
    log_dir: str | None = None,
    hub_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> list[str]:
    """Collect Hub home, config, and state directories that untrusted job workdirs must never overlap."""
    candidates: list[str | Path] = []
    try:
        home_p = Path.home()
        candidates.append(home_p)
        candidates.append(home_p / ".rexp-hub")
    except Exception:
        pass
    if pwd is not None:
        cur_user = resolve_local_os_user()
        if cur_user:
            try:
                pw_entry = pwd.getpwnam(cur_user)
                pw_dir = str(getattr(pw_entry, "pw_dir", "") or "").strip()
                if pw_dir:
                    candidates.append(pw_dir)
                    candidates.append(f"{pw_dir.rstrip('/')}/.rexp-hub")
            except KeyError:
                pass
    env_hub = os.environ.get("REXP_HUB_DIR", "").strip()
    if env_hub:
        candidates.append(env_hub)
    if hub_dir:
        candidates.append(hub_dir)
    if config_path:
        cfg_file = _normalize_dir_for_compare(Path(str(config_path)).expanduser())
        if cfg_file:
            candidates.append(cfg_file)
    if log_dir:
        norm_ld = _normalize_dir_for_compare(log_dir)
        if norm_ld:
            parent_ld = _normalize_dir_for_compare(Path(norm_ld).parent)
            if parent_ld and parent_ld.lower() not in _SHARED_TEMP_ROOTS:
                # Protect log_dir's parent when log_dir lives inside Hub home or .rexp-hub
                # (excluding OS temp dirs such as Windows AppData\Local\Temp)
                temp_norm = _normalize_dir_for_compare(tempfile.gettempdir())
                in_os_temp = bool(temp_norm and _dir_is_same_or_inside(norm_ld, temp_norm))
                home_norm = _normalize_dir_for_compare(Path.home())
                hub_norm = _normalize_dir_for_compare(hub_dir) if hub_dir else None
                if not in_os_temp and (
                    (home_norm and _dir_is_same_or_inside(norm_ld, home_norm))
                    or (hub_norm and _dir_is_same_or_inside(norm_ld, hub_norm))
                    or ".rexp-hub" in norm_ld.lower().split("/")
                ):
                    candidates.append(parent_ld)

    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        norm = _normalize_dir_for_compare(item)
        if not norm or norm == "/":
            continue
        key = norm.lower() if os.name == "nt" else norm
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


_CLOUD_USER_NVME_BASE = "/root/autodl-tmp/rexp-users"


def _normalize_sudo_user_candidates(sudo_user: str | Collection[str] | None) -> list[str]:
    if sudo_user is None:
        return []
    if isinstance(sudo_user, str):
        clean = sudo_user.strip()
        return [clean] if clean else []
    out: list[str] = []
    for raw_item in sudo_user:
        if isinstance(raw_item, str):
            clean = raw_item.strip()
            if clean and clean not in out:
                out.append(clean)
    return out


def is_safe_cloud_user_nvme_dir(
    path_or_norm: str | None,
    sudo_user: str | Collection[str] | None,
) -> bool:
    """Return True iff `path_or_norm` is strictly inside `/root/autodl-tmp/rexp-users/<user>` for a valid user."""
    if not path_or_norm or not sudo_user:
        return False
    candidates = _normalize_sudo_user_candidates(sudo_user)
    if not candidates:
        return False
    norm = _normalize_dir_for_compare(path_or_norm)
    if not norm or not norm.startswith("/"):
        return False
    if ".ssh" in {p.lower() for p in norm.split("/")}:
        return False
    for raw_u in candidates:
        try:
            clean_user = _validate_sudo_target_user(raw_u)
        except ValueError:
            continue
        user_root = f"{_CLOUD_USER_NVME_BASE}/{clean_user}"
        if norm == user_root or norm.startswith(user_root + "/"):
            return True
    return False


def is_safe_default_workdir_log_root(
    workdir: str | None,
    *,
    hub_protected_dirs: Sequence[str | Path] = (),
    sudo_user: str | Collection[str] | None = None,
    allowed_roots: Sequence[str] = (),
    check_local_fs: bool = True,
) -> bool:
    """Return True iff `workdir` is safe to host auto-generated `rexp-slurm-<jobId>.(out|err)` logs."""
    raw = str(workdir or "").strip()
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return False
    if "\\" in raw and os.name != "nt":
        return False
    norm = _normalize_dir_for_compare(raw)
    if not norm or norm == "/":
        return False
    parts = norm.split("/")
    if ".ssh" in {p.lower() for p in parts}:
        return False

    sudo_users = _normalize_sudo_user_candidates(sudo_user)
    allow_cloud_nvme = is_safe_cloud_user_nvme_dir(norm, sudo_users)
    low = norm.lower()
    check_posix = low[2:] if (len(low) >= 3 and low[1] == ":" and low[2] == "/") else low
    if check_posix in _UNSAFE_WORKDIR_EXACT:
        return False
    if any(check_posix.startswith(pfx) for pfx in _UNSAFE_WORKDIR_PREFIXES):
        if not allow_cloud_nvme:
            return False

    # Reject local symlinks and resolve existing paths to check target safety
    resolved_norm: str | None = None
    if check_local_fs:
        p = Path(raw)
        try:
            if p.is_symlink():
                return False
            if p.exists():
                res_p = p.resolve()
                resolved_norm = _normalize_dir_for_compare(res_p)
                if not resolved_norm or resolved_norm == "/":
                    return False
                res_low = resolved_norm.lower()
                res_posix = res_low[2:] if (len(res_low) >= 3 and res_low[1] == ":" and res_low[2] == "/") else res_low
                if ".ssh" in {pt.lower() for pt in resolved_norm.split("/")}:
                    return False
                res_allow_cloud_nvme = is_safe_cloud_user_nvme_dir(resolved_norm, sudo_users)
                if res_posix in _UNSAFE_WORKDIR_EXACT or (
                    any(res_posix.startswith(pfx) for pfx in _UNSAFE_WORKDIR_PREFIXES)
                    and not res_allow_cloud_nvme
                ):
                    return False
        except PermissionError:
            if not allow_cloud_nvme:
                return False
            # Non-root Hub service user cannot stat under local `/root` (mode 0700); treat as
            # non-traversable remote cloud container path and continue lexical + protected checks.
            resolved_norm = None
        except OSError:
            return False

    # Determine whether workdir is already inside an admin-configured allowed root
    in_admin_root = False
    for r in allowed_roots:
        r_norm = _normalize_dir_for_compare(r)
        if not r_norm or r_norm.lower() in _SHARED_TEMP_ROOTS:
            continue
        if _dir_is_same_or_inside(norm, r_norm):
            in_admin_root = True
            break

    # Reject any overlap (equal, descendant, OR ancestor such as `/home`) with Hub protected dirs
    all_protected: list[str] = []
    for pd in hub_protected_dirs:
        p_norm = _normalize_dir_for_compare(pd)
        if p_norm and p_norm != "/":
            all_protected.append(p_norm)
            try:
                pp = Path(str(pd))
                if pp.exists():
                    pr = _normalize_dir_for_compare(pp.resolve())
                    if pr and pr != "/" and pr not in all_protected:
                        all_protected.append(pr)
            except OSError:
                pass

    if sudo_users and pwd is not None:
        for su in sudo_users:
            try:
                su_entry = pwd.getpwnam(su)
                if int(su_entry.pw_uid) < 1000:
                    return False
            except KeyError:
                pass
        if not in_admin_root:
            cur_os = resolve_local_os_user()
            if cur_os:
                try:
                    hub_pw_entry = pwd.getpwnam(cur_os)
                    raw_hub_dir = str(getattr(hub_pw_entry, "pw_dir", "") or "").strip()
                    hub_pw_dir = _normalize_dir_for_compare(raw_hub_dir) if raw_hub_dir else None
                    if hub_pw_dir and hub_pw_dir not in all_protected:
                        all_protected.append(hub_pw_dir)
                except KeyError:
                    pass

    # On Windows, OS temp dir lives inside Path.home() (AppData/Local/Temp); avoid false overlap
    # with bare Path.home() for OS temp workdirs while keeping .rexp-hub / hub_dir / config_path strict.
    home_norm_skip: str | None = None
    if os.name == "nt":
        home_n = _normalize_dir_for_compare(Path.home())
        temp_n = _normalize_dir_for_compare(tempfile.gettempdir())
        if home_n and temp_n and _dir_is_same_or_inside(temp_n, home_n) and _dir_is_same_or_inside(norm, temp_n):
            home_norm_skip = home_n.lower()

    for prot in all_protected:
        if home_norm_skip and prot.lower() == home_norm_skip:
            continue
        if allow_cloud_nvme and prot == "/root":
            continue
        if _dir_overlaps(norm, prot):
            return False
        if resolved_norm and _dir_overlaps(resolved_norm, prot):
            return False

    return True


def _default_hub_sensitive_guards() -> tuple[list[str], list[str]]:
    """Collect default Hub state directories and config/DB files for scheduler-level defense-in-depth."""
    state_dirs: list[str] = []
    protected_files: list[str] = []
    candidates: list[str | Path] = []
    try:
        candidates.append(Path.home() / ".rexp-hub")
    except Exception:
        pass
    env_hub = os.environ.get("REXP_HUB_DIR", "").strip()
    if env_hub:
        candidates.append(env_hub)
    for item in candidates:
        norm = _normalize_dir_for_compare(item)
        if norm and norm != "/" and norm not in state_dirs:
            state_dirs.append(norm)
            for fname in ("plugins.yaml", "hub.db", "config.json", "stages.db", ".stage_hmac_key"):
                fnorm = _normalize_dir_for_compare(f"{norm.rstrip('/')}/{fname}")
                if fnorm and fnorm not in protected_files:
                    protected_files.append(fnorm)
    env_cfg = os.environ.get("REXP_PLUGINS_CONFIG", "").strip()
    if env_cfg:
        cnorm = _normalize_dir_for_compare(Path(env_cfg).expanduser())
        if cnorm and cnorm not in protected_files:
            protected_files.append(cnorm)
    return state_dirs, protected_files


def is_hub_sensitive_log_path(
    target_path: str,
    *,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
    explicit_log_dirs: Sequence[str] = (),
) -> bool:
    """Return True if `target_path` targets Hub config/DB/state paths (EVEN when Hub dir lives under `/tmp`).

    Rules:
    - Exact `protected_files` (`plugins.yaml`, `hub.db`, `config.json`, `stages.db`, `.stage_hmac_key`)
      are NEVER exempted by any log root (including `/tmp` or `log_dir`).
    - Paths inside `hub_state_dirs` (`hub_dir`, `~/.rexp-hub`, `REXP_HUB_DIR`, `job-stages`) are ONLY
      allowed when inside a dedicated `explicit_log_dirs` subdirectory that is STRICTLY more specific
      than the Hub state dir (never a shared temp root like `/tmp`, never `job-stages`).
    """
    norm_t = _normalize_dir_for_compare(target_path)
    if not norm_t:
        return True
    candidates = [norm_t]
    try:
        tp = Path(target_path)
        if tp.exists():
            res_t = _normalize_dir_for_compare(tp.resolve())
            if res_t and res_t not in candidates:
                candidates.append(res_t)
    except OSError:
        pass

    # 1. Protected Hub config/DB/key files are NEVER readable or writable as job logs
    for pf in protected_files:
        pf_norm = _normalize_dir_for_compare(pf)
        if not pf_norm:
            continue
        pf_variants = [pf_norm]
        try:
            pp = Path(str(pf))
            if pp.exists():
                pr = _normalize_dir_for_compare(pp.resolve())
                if pr and pr not in pf_variants:
                    pf_variants.append(pr)
        except OSError:
            pass
        for cand in candidates:
            for pv in pf_variants:
                if (cand.lower() == pv.lower()) if os.name == "nt" else (cand == pv):
                    return True

    # 2. Pre-normalize dedicated explicit log dirs (excluding broad shared temp roots like /tmp)
    dedicated_log_dirs: list[str] = []
    for adm in explicit_log_dirs:
        adm_norm = _normalize_dir_for_compare(adm)
        if not adm_norm or adm_norm == "/" or adm_norm.lower() in _SHARED_TEMP_ROOTS:
            continue
        if "job-stages" in adm_norm.lower().split("/"):
            continue
        if adm_norm not in dedicated_log_dirs:
            dedicated_log_dirs.append(adm_norm)
        try:
            ap = Path(str(adm))
            if ap.exists():
                ar = _normalize_dir_for_compare(ap.resolve())
                if ar and ar != "/" and ar.lower() not in _SHARED_TEMP_ROOTS and ar not in dedicated_log_dirs:
                    dedicated_log_dirs.append(ar)
        except OSError:
            pass

    # 3. Any path inside a Hub state dir is blocked UNLESS inside a more-specific dedicated log_dir
    for sd in hub_state_dirs:
        sd_norm = _normalize_dir_for_compare(sd)
        if not sd_norm or sd_norm == "/" or sd_norm.lower() in _SHARED_TEMP_ROOTS:
            continue
        sd_variants = [sd_norm]
        try:
            sp = Path(str(sd))
            if sp.exists():
                sr = _normalize_dir_for_compare(sp.resolve())
                if sr and sr != "/" and sr.lower() not in _SHARED_TEMP_ROOTS and sr not in sd_variants:
                    sd_variants.append(sr)
        except OSError:
            pass
        inside_sd = False
        for cand in candidates:
            for sv in sd_variants:
                if _dir_is_same_or_inside(cand, sv):
                    inside_sd = True
                    break
            if inside_sd:
                break
        if not inside_sd:
            continue

        # Permit ONLY if `cand` is inside a dedicated log dir strictly nested under `sv`
        # AND `sv` itself is NOT a `job-stages` directory
        exempt = False
        if "job-stages" not in sd_norm.lower().split("/"):
            for adm in dedicated_log_dirs:
                for sv in sd_variants:
                    same_dir = (adm.lower() == sv.lower()) if os.name == "nt" else (adm == sv)
                    if not same_dir and _dir_is_same_or_inside(adm, sv):
                        for cand in candidates:
                            cand_same = (cand.lower() == adm.lower()) if os.name == "nt" else (cand == adm)
                            if not cand_same and _dir_is_same_or_inside(cand, adm):
                                exempt = True
                                break
                    if exempt:
                        break
                if exempt:
                    break
        if not exempt:
            return True

    return False


def _expand_slurm_path_tokens(
    path: str | None,
    *,
    job_id: str,
    node: str = "",
    name: str = "",
    user: str = "",
) -> str | None:
    """Expand Slurm filename pattern tokens (`%j`, `%J`, `%N`, `%x`, `%u`, `%%`)."""
    if not path:
        return None
    clean = str(path).replace("\\/", "/").strip()
    if not clean:
        return None
    jid = str(job_id or "").strip()
    n_val = str(node or "").strip()
    x_val = str(name or "").strip()
    u_val = str(user or "").strip()

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(1)
        if tok == "%":
            return "%"
        if tok in ("j", "J"):
            return jid if jid else match.group(0)
        if tok == "N":
            return n_val if n_val else match.group(0)
        if tok == "x":
            return x_val if x_val else match.group(0)
        if tok == "u":
            return u_val if u_val else match.group(0)
        return match.group(0)

    return _SLURM_PATH_TOKEN_RE.sub(_repl, clean)

_ANCHORED_GRES_GPU_RE = re.compile(
    r"^(?:gres[/:])?gpu(?::([A-Za-z0-9_.-]+))?:(\d+)(?:\(([^)]*)\))?$",
    re.IGNORECASE,
)
_SBATCH_PARSABLE_JOBID_RE = re.compile(r"^([0-9]{1,12}(?:_[0-9]{1,8})?)(?:;.*)?$")

_MAX_EXPANDED_HOSTS = 1024

_UNAVAILABLE_NODE_STATES = frozenset({
    "DOWN",
    "DRAIN",
    "DRAINING",
    "DRAINED",
    "FAIL",
    "FAILING",
    "NOT_RESPONDING",
    "POWERED_DOWN",
    "POWERING_DOWN",
    "POWER_DOWN",
    "FUTURE",
    "UNKNOWN",
    "OFFLINE",
    "REBOOT_REQUESTED",
    "REBOOT_ISSUED",
    "MAINTENANCE",
    "INVAL",
    "ERROR",
})


def resolve_local_os_user() -> str | None:
    """Return the actual OS username of the current process (never synthetic 'local-admin')."""
    if pwd is not None and hasattr(os, "getuid"):
        try:
            name = pwd.getpwuid(os.getuid()).pw_name
            if name:
                return name
        except Exception:
            pass
    try:
        name = getpass.getuser()
        if name:
            return name
    except Exception:
        pass
    return None


def _clean_dir_path(raw: str) -> str:
    stripped = str(raw).strip()
    if stripped == "/":
        return "/"
    return stripped.rstrip("/")


def resolve_default_slurm_log_dir(configured: str | None = None) -> str:
    """Resolve & validate the default Slurm job stdout/stderr log directory."""
    if configured and str(configured).strip():
        cand = _clean_dir_path(str(configured))
        if os.name != "nt":
            validate_log_path(cand, label="logDir")
        return cand
    env_dir = os.environ.get("REXP_SLURM_LOG_DIR", "").strip()
    if env_dir:
        cand = _clean_dir_path(env_dir)
        if os.name != "nt":
            validate_log_path(cand, label="REXP_SLURM_LOG_DIR")
        return cand
    # Default to /tmp (POSIX-guaranteed 1777 on every Slurm compute node). Do NOT assume remote
    # compute nodes have /scratch just because the Hub host does; operators with a cluster-wide
    # shared /scratch can opt in via `REXP_SLURM_LOG_DIR=/scratch` or scheduler plugin config.
    if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK):
        return "/tmp"
    if os.path.isdir("/scratch") and os.access("/scratch", os.W_OK):
        return "/scratch"
    plat_root = os.environ.get("REXP_PLATFORM_ROOT", "").strip()
    if plat_root:
        candidate = Path(plat_root).expanduser() / "runs" / "slurm"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return _clean_dir_path(candidate.as_posix())
        except OSError:
            pass
    return _clean_dir_path(Path(tempfile.gettempdir()).as_posix())


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    bracket_depth = 0
    paren_depth = 0
    for ch in expr:
        if ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == "," and bracket_depth == 0 and paren_depth == 0:
            token = "".join(buf).strip()
            if token:
                parts.append(token)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _expand_single_host_pattern(pattern: str, limit: int = _MAX_EXPANDED_HOSTS) -> list[str]:
    lb = pattern.find("[")
    if lb == -1:
        return [pattern]
    rb = pattern.find("]", lb + 1)
    if rb == -1:
        return [pattern]
    prefix = pattern[:lb]
    bracket = pattern[lb + 1 : rb]
    suffix = pattern[rb + 1 :]

    variants: list[str] = []
    for item in bracket.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                width = len(lo_s) if (len(lo_s) > 1 and lo_s.startswith("0")) else 0
                if lo <= hi:
                    for n in range(lo, min(hi + 1, lo + limit)):
                        variants.append(str(n).zfill(width) if width else str(n))
                    continue
        variants.append(tok)

    out: list[str] = []
    for v in variants:
        for tail in _expand_single_host_pattern(suffix, limit=max(1, limit - len(out))):
            out.append(f"{prefix}{v}{tail}")
            if len(out) >= limit:
                return out
    return out


def expand_slurm_hostlist(expr: str | None) -> list[str]:
    """Expand Slurm compressed hostlist expressions (e.g. `node-[01-02,04],node-a,node-b`)."""
    raw = str(expr or "").strip()
    if not raw or raw.lower() == "none assigned":
        return []
    out: list[str] = []
    seen: set[str] = set()
    for token in _split_top_level_commas(raw):
        for host in _expand_single_host_pattern(token):
            if host and host not in seen:
                seen.add(host)
                out.append(host)
                if len(out) >= _MAX_EXPANDED_HOSTS:
                    return out
    return out


def _normalize_comment(raw_comment: Any) -> str:
    if raw_comment is None:
        return ""
    if isinstance(raw_comment, Mapping):
        for k in ("job", "administrator", "system"):
            val = raw_comment.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""
    return str(raw_comment).strip()


def _parse_feature_constraints(expr: str | None) -> tuple[list[str], list[str]]:
    """Split a Slurm feature constraint string into `(requiredFeatures, excludedFeatures)`."""
    text = str(expr or "").strip()
    if not text:
        return [], []
    req: list[str] = []
    excl: list[str] = []
    seen_req: set[str] = set()
    seen_excl: set[str] = set()
    for raw_tok in re.split(r"[&|,()\[\]]+", text):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok.startswith("!"):
            feat = tok.lstrip("!").strip()
            if feat and feat not in seen_excl:
                seen_excl.add(feat)
                excl.append(feat)
        else:
            if tok not in seen_req:
                seen_req.add(tok)
                req.append(tok)
    return req, excl


def _parse_job_report_payload(comment: Any, extra: Any) -> dict[str, Any] | None:
    """Extract optional JSON self-reported progress/stage/metrics from Slurm `extra` or `comment`."""
    candidates: list[Any] = [extra]
    if isinstance(comment, Mapping):
        candidates.extend([comment.get("job"), comment.get("administrator"), comment.get("system")])
    else:
        candidates.append(comment)

    for cand in candidates:
        if isinstance(cand, Mapping):
            parsed = dict(cand)
        elif isinstance(cand, str):
            text = cand.strip()
            if not text.startswith("{"):
                continue
            try:
                loaded = json.loads(text)
            except ValueError:
                continue
            if not isinstance(loaded, dict):
                continue
            parsed = loaded
        else:
            continue

        report: dict[str, Any] = {}
        if "progress" in parsed:
            report["progress"] = parsed["progress"]
        if "stage" in parsed:
            report["stage"] = str(parsed["stage"])
        if "message" in parsed:
            report["message"] = str(parsed["message"])
        if isinstance(parsed.get("metrics"), Mapping):
            report["metrics"] = dict(parsed["metrics"])
        if report:
            return report
    return None


def unwrap_slurm_number(val: Any, *, zero_is_none: bool = False) -> int | float | None:
    """Safely unwrap Slurm 26.11 `{set, infinite, number}` objects and `NO_VAL` sentinels."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Mapping):
        if val.get("infinite") is True or val.get("set") is False:
            return None
        num = val.get("number")
    else:
        num = val

    if not isinstance(num, (int, float)) or isinstance(num, bool):
        return None
    if isinstance(num, float) and not math.isfinite(num):
        return None
    if num >= SLURM_NO_VAL:
        return None
    if zero_is_none and num == 0:
        return None
    return num


def parse_idx_spec(raw: str | None) -> list[int]:
    """Parse Slurm GPU index ranges like `'0'`, `'0,2-3'`, `'IDX:0,2'`, `'N/A'` -> sorted ints."""
    if raw is None:
        return []
    text = str(raw).strip()
    if text.upper().startswith("IDX:"):
        text = text[4:].strip()
    if not text or text.upper() in ("N/A", "NONE", "-"):
        return []
    out: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
                if 0 <= lo <= hi <= 128:
                    out.update(range(lo, hi + 1))
            except ValueError:
                continue
        else:
            try:
                idx = int(token)
                if 0 <= idx <= 128:
                    out.add(idx)
            except ValueError:
                continue
    return sorted(out)


def parse_gres_spec(gres_str: str | None) -> dict[str, Any]:
    """Parse Slurm `gres` or `gres_used` strings strictly matching `gpu` (rejecting `vgpu`/`mig_gpu`)."""
    total = 0
    by_type: dict[str, int] = {}
    indices: set[int] = set()
    if not gres_str:
        return {"total": 0, "byType": {}, "indices": []}

    clean_str = str(gres_str).replace("\\/", "/")
    for item in _split_top_level_commas(clean_str):
        match = _ANCHORED_GRES_GPU_RE.fullmatch(item.strip())
        if not match:
            continue
        gpu_type = match.group(1) or "generic"
        count = int(match.group(2))
        paren = match.group(3) or ""
        total += count
        by_type[gpu_type] = by_type.get(gpu_type, 0) + count
        if "IDX:" in paren.upper():
            for token in paren.split(";"):
                if "IDX:" in token.upper():
                    indices.update(parse_idx_spec(token))
    return {"total": total, "byType": by_type, "indices": sorted(indices)}


def _parse_gres_indices_by_type(gres_str: str | None) -> dict[str, set[int]]:
    """Extract per-GPU-type index sets from a Slurm `gres_used` string."""
    by_type: dict[str, set[int]] = {}
    if not gres_str:
        return by_type
    clean_str = str(gres_str).replace("\\/", "/")
    for item in _split_top_level_commas(clean_str):
        match = _ANCHORED_GRES_GPU_RE.fullmatch(item.strip())
        if not match:
            continue
        gpu_type = match.group(1) or "generic"
        paren = match.group(3) or ""
        slot = by_type.setdefault(gpu_type, set())
        if "IDX:" in paren.upper():
            for token in paren.split(";"):
                if "IDX:" in token.upper():
                    slot.update(parse_idx_spec(token))
    return by_type


def _gpu_type_for_index(gpu_types: Mapping[str, int], gpu_index: int) -> str:
    """Resolve the GPU model for a Slurm GRES index on (possibly heterogeneous) nodes."""
    if gpu_index < 0:
        return "generic"
    offset = 0
    for gpu_type, count in gpu_types.items():
        cnt = max(0, int(count))
        if offset <= gpu_index < offset + cnt:
            return gpu_type
        offset += cnt
    return "generic"


def _compute_available_gpu_types(
    gpu_types: Mapping[str, int],
    *,
    gres_used_str: str | None = None,
    allocated_indices: Sequence[int] = (),
    drained_gpus: Sequence[Mapping[str, Any]] = (),
    available_gpus: int | None = None,
) -> dict[str, int]:
    """Compute per-GPU-type available counts (`total - union(allocated, drained)`)."""
    if not gpu_types:
        return {}

    used_spec = parse_gres_spec(gres_used_str) if gres_used_str else {"total": 0, "byType": {}, "indices": []}
    raw_used_indices_by_type = _parse_gres_indices_by_type(gres_used_str) if gres_used_str else {}

    mapped_used_indices: dict[str, set[int]] = {k: set() for k in gpu_types}
    for raw_type, idxs in raw_used_indices_by_type.items():
        if raw_type in mapped_used_indices:
            mapped_used_indices[raw_type].update(int(i) for i in idxs)
        else:
            for idx in idxs:
                gtype = _gpu_type_for_index(gpu_types, int(idx))
                if gtype in mapped_used_indices:
                    mapped_used_indices[gtype].add(int(idx))

    already_mapped = set().union(*mapped_used_indices.values()) if mapped_used_indices else set()
    for idx in allocated_indices:
        idx_int = int(idx)
        if idx_int not in already_mapped:
            gtype = _gpu_type_for_index(gpu_types, idx_int)
            if gtype in mapped_used_indices:
                mapped_used_indices[gtype].add(idx_int)
                already_mapped.add(idx_int)

    drained_by_type: dict[str, set[int]] = {k: set() for k in gpu_types}
    for dg in drained_gpus:
        if not isinstance(dg, Mapping):
            continue
        raw_idx = dg.get("index")
        if raw_idx is None or isinstance(raw_idx, bool):
            continue
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        raw_type = str(dg.get("gpuType") or "").strip()
        if raw_type in gpu_types:
            gtype = raw_type
        else:
            matched = next((t for t, idxs in mapped_used_indices.items() if idx in idxs and t in gpu_types), None)
            gtype = matched or _gpu_type_for_index(gpu_types, idx)
        if gtype in drained_by_type:
            drained_by_type[gtype].add(idx)

    available: dict[str, int] = {}
    for gtype, total_raw in gpu_types.items():
        total_cnt = max(0, int(total_raw))
        alloc_idxs = mapped_used_indices.get(gtype, set())
        drain_idxs = drained_by_type.get(gtype, set())
        used_cnt = int(used_spec["byType"].get(gtype, 0))
        raw_indexed_cnt = len(raw_used_indices_by_type.get(gtype, set()))
        unindexed_for_type = max(0, used_cnt - raw_indexed_cnt)
        unavail = min(total_cnt, len(alloc_idxs | drain_idxs) + unindexed_for_type)
        available[gtype] = max(0, total_cnt - unavail)

    unindexed_unknown = 0
    for raw_type, raw_cnt in (used_spec.get("byType") or {}).items():
        if raw_type not in gpu_types:
            unindexed_unknown += max(0, int(raw_cnt) - len(raw_used_indices_by_type.get(raw_type, set())))

    excess = unindexed_unknown
    if available_gpus is not None:
        cap = max(0, int(available_gpus))
        excess = max(excess, sum(available.values()) - cap)

    while excess > 0:
        candidates = [t for t, v in available.items() if v > 0]
        if not candidates:
            break
        pick = max(candidates, key=lambda t: available[t])
        available[pick] -= 1
        excess -= 1

    return available


def _parse_tres_gpu_count(tres_str: str | None) -> tuple[int, str | None]:
    if not tres_str:
        return 0, None
    total = 0
    typed_counts: dict[str, int] = {}
    for part in str(tres_str).split(","):
        item = part.strip()
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k_clean = k.strip().replace("\\/", "/")
        try:
            cnt = int(v)
        except ValueError:
            continue
        if cnt <= 0 or cnt >= SLURM_NO_VAL:
            continue
        if k_clean == "gres/gpu":
            total = max(total, cnt)
        elif k_clean.startswith("gres/gpu:"):
            tname = k_clean.split("gres/gpu:", 1)[1]
            typed_counts[tname] = typed_counts.get(tname, 0) + cnt
    if total == 0 and typed_counts:
        total = sum(typed_counts.values())
    gpu_type = next(iter(typed_counts.keys())) if len(typed_counts) == 1 else (
        next(iter(typed_counts.keys())) if typed_counts else None
    )
    return total, gpu_type


def parse_scontrol_nodes_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `scontrol show node --json` (Slurm 26.11.1 `data_parser/v0.0.46`)."""
    raw_errors = payload.get("errors") or []
    raw_nodes = payload.get("nodes") or []
    if raw_errors and not raw_nodes:
        msgs = [
            str(e.get("error") or e.get("description") or e) if isinstance(e, Mapping) else str(e)
            for e in raw_errors
        ]
        raise RuntimeError(f"scontrol JSON errors: {'; '.join(msgs)}")

    nodes_out: list[dict[str, Any]] = []
    for raw in raw_nodes:
        if not isinstance(raw, Mapping):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue

        gres_total = parse_gres_spec(raw.get("gres"))
        gres_used = parse_gres_spec(raw.get("gres_used"))

        drained_gpus: list[dict[str, Any]] = []
        drained_indices: set[int] = set()
        for dt in raw.get("drained_tres") or []:
            if not isinstance(dt, Mapping):
                continue
            tres_name = str(dt.get("tres_name") or "").replace("\\/", "/")
            if not tres_name.startswith("gres/gpu"):
                continue
            gpu_type = tres_name.split("gres/gpu:", 1)[1] if "gres/gpu:" in tres_name else ""
            raw_idx = dt.get("index")
            idx_str = "" if raw_idx is None else str(raw_idx)
            idx_list = parse_idx_spec(idx_str)
            reason = str(dt.get("reason") or "")
            uuid = str(dt.get("uuid") or "")
            for idx in idx_list:
                drained_indices.add(idx)
                drained_gpus.append(
                    {
                        "index": idx,
                        "tresName": tres_name,
                        "gpuType": gpu_type,
                        "reason": reason,
                        "uuid": uuid,
                    }
                )

        states = [str(s).upper() for s in (raw.get("state") or []) if str(s).strip()]
        node_unavailable = any(s.rstrip("*+~#$@^!") in _UNAVAILABLE_NODE_STATES for s in states)

        alloc_indices = set(gres_used["indices"])
        unindexed_alloc = max(0, int(gres_used["total"]) - len(alloc_indices))
        unavailable_count = min(
            gres_total["total"],
            len(alloc_indices | drained_indices) + unindexed_alloc,
        )
        if node_unavailable:
            available_gpus = 0
            available_gpu_types = {k: 0 for k in gres_total["byType"]}
        else:
            available_gpus = max(0, gres_total["total"] - unavailable_count)
            available_gpu_types = _compute_available_gpu_types(
                gres_total["byType"],
                gres_used_str=raw.get("gres_used"),
                allocated_indices=sorted(alloc_indices),
                drained_gpus=drained_gpus,
                available_gpus=available_gpus,
            )

        features = [str(f) for f in (raw.get("features") or []) if str(f).strip()]
        active_features = [str(f) for f in (raw.get("active_features") or []) if str(f).strip()]
        partitions = [str(p) for p in (raw.get("partitions") or []) if str(p).strip()]

        nodes_out.append(
            {
                "name": name,
                "hostname": str(raw.get("hostname") or name),
                "state": states,
                "partitions": partitions,
                "features": features,
                "activeFeatures": active_features,
                "cpus": int(unwrap_slurm_number(raw.get("cpus")) or 0),
                "allocCpus": int(unwrap_slurm_number(raw.get("alloc_cpus")) or 0),
                "idleCpus": int(unwrap_slurm_number(raw.get("alloc_idle_cpus")) or 0),
                "realMemoryMb": int(unwrap_slurm_number(raw.get("real_memory")) or 0),
                "allocMemoryMb": int(unwrap_slurm_number(raw.get("alloc_memory")) or 0),
                "freeMemoryMb": unwrap_slurm_number(raw.get("free_mem")),
                "cpuLoad": unwrap_slurm_number(raw.get("cpu_load")),
                "gres": str(raw.get("gres") or ""),
                "gresUsed": str(raw.get("gres_used") or ""),
                "gpusTotal": gres_total["total"],
                "gpusAllocated": gres_used["total"],
                "gpuTypes": gres_total["byType"],
                "availableGpuTypes": available_gpu_types,
                "allocatedGpuIndices": sorted(alloc_indices),
                "drainedGpus": drained_gpus,
                "availableGpus": available_gpus,
                "reason": str(raw.get("reason") or ""),
                "version": str(raw.get("version") or ""),
                "bootTime": unwrap_slurm_number(raw.get("boot_time"), zero_is_none=True),
                "slurmdStartTime": unwrap_slurm_number(raw.get("slurmd_start_time"), zero_is_none=True),
                "lastBusy": unwrap_slurm_number(raw.get("last_busy"), zero_is_none=True),
            }
        )
    return nodes_out


def parse_squeue_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `squeue --json` or `scontrol show job --json` (Slurm 26.11.1 `data_parser/v0.0.46`)."""
    raw_errors = payload.get("errors") or []
    raw_jobs = payload.get("jobs") or []
    if raw_errors and not raw_jobs:
        msgs = [
            str(e.get("error") or e.get("description") or e) if isinstance(e, Mapping) else str(e)
            for e in raw_errors
        ]
        raise RuntimeError(f"squeue JSON errors: {'; '.join(msgs)}")

    jobs_out: list[dict[str, Any]] = []
    for raw in raw_jobs:
        if not isinstance(raw, Mapping):
            continue
        job_id = raw.get("job_id")
        if job_id is None:
            continue
        raw_states = [str(s).upper() for s in (raw.get("job_state") or []) if str(s).strip()]
        canonical_state = map_slurm_state(raw_states)

        req_gpus, req_gpu_type = _parse_tres_gpu_count(raw.get("tres_req_str"))
        alloc_gpus, alloc_gpu_type = _parse_tres_gpu_count(raw.get("tres_alloc_str"))
        if req_gpus == 0 and raw.get("tres_per_node"):
            parsed_tpn = parse_gres_spec(str(raw.get("tres_per_node")).replace("\\/", "/"))
            req_gpus = parsed_tpn["total"]
            if parsed_tpn["byType"]:
                req_gpu_type = next(iter(parsed_tpn["byType"].keys()))

        nodes_raw = str(raw.get("nodes") or "")
        if nodes_raw.strip().lower() == "none assigned":
            nodes_raw = ""
        node_list = expand_slurm_hostlist(nodes_raw)
        raw_gres_detail = [str(gd) for gd in (raw.get("gres_detail") or [])]

        alloc_by_node: dict[str, list[int]] = {}
        alloc_gpu_indices: list[int] = []
        if node_list and raw_gres_detail:
            if len(node_list) == 1:
                merged_idxs: set[int] = set()
                for gd in raw_gres_detail:
                    merged_idxs.update(parse_gres_spec(gd)["indices"])
                alloc_by_node[node_list[0]] = sorted(merged_idxs)
                alloc_gpu_indices = sorted(merged_idxs)
            elif len(raw_gres_detail) == len(node_list):
                for nname, gd in zip(node_list, raw_gres_detail):
                    idxs = sorted(set(parse_gres_spec(gd)["indices"]))
                    alloc_by_node[nname] = idxs
                    alloc_gpu_indices.extend(idxs)
                alloc_gpu_indices = sorted(set(alloc_gpu_indices))
            else:
                for gd in raw_gres_detail:
                    alloc_gpu_indices.extend(parse_gres_spec(gd)["indices"])
                alloc_gpu_indices = sorted(set(alloc_gpu_indices))
        else:
            for gd in raw_gres_detail:
                alloc_gpu_indices.extend(parse_gres_spec(gd)["indices"])
            alloc_gpu_indices = sorted(set(alloc_gpu_indices))

        exit_rc = None
        exit_obj = raw.get("exit_code")
        if isinstance(exit_obj, Mapping):
            exit_rc = unwrap_slurm_number(exit_obj.get("return_code"))

        features_str = str(raw.get("features") or "").strip()
        req_features, excl_features = _parse_feature_constraints(features_str)
        raw_comment = raw.get("comment")
        comment_str = _normalize_comment(raw_comment)
        extra_str = str(raw.get("extra") or "")
        parsed_report = _parse_job_report_payload(raw_comment, extra_str)

        state_reason = str(raw.get("state_reason") or "").strip()
        if state_reason.lower() == "none":
            state_reason = ""

        cpus_val = int(unwrap_slurm_number(raw.get("cpus")) or unwrap_slurm_number(raw.get("cpus_per_task")) or 0)
        mem_mb = unwrap_slurm_number(raw.get("memory_per_node"))
        if not mem_mb:
            mem_per_cpu = unwrap_slurm_number(raw.get("memory_per_cpu"))
            if mem_per_cpu and cpus_val > 0:
                mem_mb = mem_per_cpu * cpus_val

        batch_host_val = str(raw.get("batch_host") or "").strip() or None
        job_name = str(raw.get("name") or "")
        job_user = str(raw.get("user_name") or raw.get("user") or "")
        raw_user_id = unwrap_slurm_number(raw.get("user_id"))
        if isinstance(raw_user_id, int) and not isinstance(raw_user_id, bool) and raw_user_id >= 0:
            job_user_id: int | None = raw_user_id
        elif (
            isinstance(raw_user_id, float)
            and math.isfinite(raw_user_id)
            and raw_user_id.is_integer()
            and raw_user_id >= 0
        ):
            job_user_id = int(raw_user_id)
        else:
            job_user_id = None
        first_node = batch_host_val or (node_list[0] if node_list else "")

        raw_stdout_exp = str(raw.get("stdout_expanded") or "").replace("\\/", "/").strip()
        stdout_val = (
            raw_stdout_exp
            if raw_stdout_exp
            else _expand_slurm_path_tokens(
                str(raw.get("standard_output") or "") or None,
                job_id=str(job_id),
                node=first_node,
                name=job_name,
                user=job_user,
            )
        )
        raw_stderr_exp = str(raw.get("stderr_expanded") or "").replace("\\/", "/").strip()
        stderr_val = (
            raw_stderr_exp
            if raw_stderr_exp
            else _expand_slurm_path_tokens(
                str(raw.get("standard_error") or "") or None,
                job_id=str(job_id),
                node=first_node,
                name=job_name,
                user=job_user,
            )
        )

        _, parsed_project = parse_rexp_comment(comment_str)
        jobs_out.append(
            {
                "jobId": str(job_id),
                "name": str(raw.get("name") or ""),
                "user": str(raw.get("user_name") or raw.get("user") or ""),
                "userId": job_user_id,
                "account": str(raw.get("account") or ""),
                "partition": str(raw.get("partition") or ""),
                "qos": str(raw.get("qos") or ""),
                "state": canonical_state,
                "slurmStates": raw_states,
                "stateReason": state_reason,
                "stateDescription": str(raw.get("state_description") or ""),
                "nodes": nodes_raw,
                "nodeList": node_list,
                "requiredNodes": str(raw.get("required_nodes") or ""),
                "excludedNodes": str(raw.get("excluded_nodes") or ""),
                "batchHost": batch_host_val,
                "features": features_str,
                "featureList": req_features,
                "requiredFeatures": req_features,
                "excludedFeatures": excl_features,
                "cpus": cpus_val,
                "memoryMb": mem_mb,
                "timeLimitMin": unwrap_slurm_number(raw.get("time_limit"), zero_is_none=True),
                "gpuCount": alloc_gpus or req_gpus,
                "gpuType": alloc_gpu_type or req_gpu_type,
                "allocatedGpuIndices": alloc_gpu_indices,
                "allocatedGpuIndicesByNode": alloc_by_node,
                "submitTime": unwrap_slurm_number(raw.get("submit_time"), zero_is_none=True),
                "eligibleTime": unwrap_slurm_number(raw.get("eligible_time"), zero_is_none=True),
                "startTime": unwrap_slurm_number(raw.get("start_time"), zero_is_none=True),
                "endTime": unwrap_slurm_number(raw.get("end_time"), zero_is_none=True),
                "command": str(raw.get("command") or ""),
                "submitLine": str(raw.get("submit_line") or ""),
                "workdir": str(raw.get("current_working_directory") or "").replace("\\/", "/"),
                "stdout": stdout_val,
                "stderr": stderr_val,
                "comment": comment_str,
                "project": parsed_project,
                "extra": extra_str,
                "report": parsed_report,
                "exitCode": exit_rc,
            }
        )
    return jobs_out


def _sum_sacct_tres_gpus(items: Any) -> tuple[int, str | None]:
    if not isinstance(items, list):
        return 0, None
    generic_total = 0
    typed_totals: dict[str, int] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if item.get("type") != "gres":
            continue
        name_part = str(item.get("name") or "").strip()
        if not (name_part == "gpu" or name_part.startswith("gpu:")):
            continue
        raw_cnt = unwrap_slurm_number(item.get("count"))
        if raw_cnt is None or int(raw_cnt) <= 0:
            continue
        cnt = int(raw_cnt)
        if name_part == "gpu":
            generic_total = max(generic_total, cnt)
        else:
            tname = name_part.split(":", 1)[1]
            typed_totals[tname] = typed_totals.get(tname, 0) + cnt
    total = generic_total if generic_total > 0 else sum(typed_totals.values())
    gpu_type = next(iter(typed_totals.keys())) if len(typed_totals) == 1 else (
        next(iter(typed_totals.keys())) if typed_totals else None
    )
    return total, gpu_type


def parse_sacct_json(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parse `sacct --json` (Slurm 26.11.1 `data_parser/v0.0.46`, handling `NO_VAL=4294967294`)."""
    raw_errors = payload.get("errors") or []
    raw_jobs = payload.get("jobs") or []
    if raw_errors and not raw_jobs:
        msgs = [
            str(e.get("error") or e.get("description") or e) if isinstance(e, Mapping) else str(e)
            for e in raw_errors
        ]
        raise RuntimeError(f"sacct JSON errors: {'; '.join(msgs)}")

    jobs_out: list[dict[str, Any]] = []
    for raw in raw_jobs:
        if not isinstance(raw, Mapping):
            continue
        job_id = raw.get("job_id")
        if job_id is None:
            continue

        state_obj = raw.get("state") if isinstance(raw.get("state"), Mapping) else {}
        raw_states = [str(s).upper() for s in (state_obj.get("current") or []) if str(s).strip()]
        canonical_state = map_slurm_state(raw_states)
        state_reason = str(state_obj.get("reason") or "").strip()
        if state_reason.lower() == "none":
            state_reason = ""

        time_obj = raw.get("time") if isinstance(raw.get("time"), Mapping) else {}
        req_obj = raw.get("required") if isinstance(raw.get("required"), Mapping) else {}
        tres_obj = raw.get("tres") if isinstance(raw.get("tres"), Mapping) else {}

        gpu_count, gpu_type = _sum_sacct_tres_gpus(tres_obj.get("allocated"))
        if gpu_count == 0:
            gpu_count, gpu_type = _sum_sacct_tres_gpus(tres_obj.get("requested"))

        nodes_str = str(raw.get("nodes") or "").strip()
        if nodes_str.lower() == "none assigned":
            nodes_str = ""
        node_list = expand_slurm_hostlist(nodes_str)

        exit_rc = None
        exit_obj = raw.get("exit_code")
        if isinstance(exit_obj, Mapping):
            exit_rc = unwrap_slurm_number(exit_obj.get("return_code"))

        raw_comment = raw.get("comment")
        comment_str = _normalize_comment(raw_comment)
        extra_str = str(raw.get("extra") or "")
        parsed_report = _parse_job_report_payload(raw_comment, extra_str)

        features_str = str(raw.get("constraints") or "").strip()
        req_features, excl_features = _parse_feature_constraints(features_str)

        batch_host_val = str(raw.get("batch_host") or "").strip() or (node_list[0] if node_list else None)
        job_name = str(raw.get("name") or "")
        job_user = str(raw.get("user") or raw.get("user_name") or "")
        first_node = batch_host_val or ""

        raw_stdout_exp = str(raw.get("stdout_expanded") or "").replace("\\/", "/").strip()
        stdout_val = (
            raw_stdout_exp
            if raw_stdout_exp
            else _expand_slurm_path_tokens(
                str(raw.get("stdout") or raw.get("standard_output") or "") or None,
                job_id=str(job_id),
                node=first_node,
                name=job_name,
                user=job_user,
            )
        )
        raw_stderr_exp = str(raw.get("stderr_expanded") or "").replace("\\/", "/").strip()
        stderr_val = (
            raw_stderr_exp
            if raw_stderr_exp
            else _expand_slurm_path_tokens(
                str(raw.get("stderr") or raw.get("standard_error") or "") or None,
                job_id=str(job_id),
                node=first_node,
                name=job_name,
                user=job_user,
            )
        )

        cpus_val = int(unwrap_slurm_number(req_obj.get("CPUs")) or 0)
        mem_mb = unwrap_slurm_number(req_obj.get("memory_per_node"))
        if not mem_mb:
            mem_per_cpu = unwrap_slurm_number(req_obj.get("memory_per_cpu"))
            if mem_per_cpu and cpus_val > 0:
                mem_mb = mem_per_cpu * cpus_val

        _, parsed_project = parse_rexp_comment(comment_str)
        jobs_out.append(
            {
                "jobId": str(job_id),
                "name": str(raw.get("name") or ""),
                "user": str(raw.get("user") or ""),
                "account": str(raw.get("account") or ""),
                "partition": str(raw.get("partition") or ""),
                "qos": str(raw.get("qos") or ""),
                "state": canonical_state,
                "slurmStates": raw_states,
                "stateReason": state_reason,
                "stateDescription": "",
                "nodes": nodes_str,
                "nodeList": node_list,
                "batchHost": batch_host_val,
                "features": features_str,
                "featureList": req_features,
                "requiredFeatures": req_features,
                "excludedFeatures": excl_features,
                "cpus": cpus_val,
                "memoryMb": mem_mb,
                "timeLimitMin": unwrap_slurm_number(time_obj.get("limit"), zero_is_none=True),
                "gpuCount": gpu_count,
                "gpuType": gpu_type,
                "submitTime": unwrap_slurm_number(time_obj.get("submission"), zero_is_none=True),
                "eligibleTime": unwrap_slurm_number(time_obj.get("eligible"), zero_is_none=True),
                "startTime": unwrap_slurm_number(time_obj.get("start"), zero_is_none=True),
                "endTime": unwrap_slurm_number(time_obj.get("end"), zero_is_none=True),
                "elapsedSec": int(unwrap_slurm_number(time_obj.get("elapsed")) or 0),
                "submitLine": str(raw.get("submit_line") or ""),
                "workdir": str(raw.get("working_directory") or "").replace("\\/", "/"),
                "stdout": stdout_val,
                "stderr": stderr_val,
                "comment": comment_str,
                "project": parsed_project,
                "extra": extra_str,
                "report": parsed_report,
                "exitCode": exit_rc,
            }
        )
    return jobs_out


def build_constraint_expr(
    features: Sequence[str],
    exclude_features: Sequence[str],
    *,
    enforce_nvlink: bool = False,
) -> str:
    """Build a Slurm `--constraint` expression like `bf16&fp8&nvlink&!v100&!rtx2080ti`."""
    pos = list(features)
    if enforce_nvlink and "nvlink" not in pos:
        pos.append("nvlink")
    neg = [f"!{f}" for f in exclude_features]
    parts = [*pos, *neg]
    return "&".join(parts)


def _time_limit_to_sleep_seconds(time_limit: str | None) -> int:
    """Convert any valid Slurm time limit format into seconds (min 60s).

    Supports:
    - `MM` (minutes)
    - `MM:SS` (minutes:seconds)
    - `HH:MM:SS` (hours:minutes:seconds)
    - `D-HH` (days-hours)
    - `D-HH:MM` (days-hours:minutes)
    - `D-HH:MM:SS` (days-hours:minutes:seconds)
    """
    if not time_limit:
        return 4 * 3600
    text = str(time_limit).strip()
    if text.isdigit():
        return max(60, int(text) * 60)
    if "-" in text:
        d_part, rest = text.split("-", 1)
        days = int(d_part)
        parts = [int(p) for p in rest.split(":")]
        if len(parts) == 1:
            h, m, s = parts[0], 0, 0
        elif len(parts) == 2:
            h, m, s = parts[0], parts[1], 0
        elif len(parts) == 3:
            h, m, s = parts[0], parts[1], parts[2]
        else:
            return 4 * 3600
        return max(60, days * 86400 + h * 3600 + m * 60 + s)

    parts = [int(p) for p in text.split(":")]
    if len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    elif len(parts) == 3:
        h, m, s = parts[0], parts[1], parts[2]
    else:
        return 4 * 3600
    return max(60, h * 3600 + m * 60 + s)


# ---------------------------------------------------------------------------
# Slurm Enroot + Pyxis (spank_pyxis.so) Container Validation & Command Builder
# ---------------------------------------------------------------------------

_CONTAINER_MAX_LEN = 512
_CONTAINER_MAX_MOUNTS = 32
_CONTAINER_SHELL_META_CHARS = frozenset(";|&$`()<>\n\r'\"\\!*?{}[]~")
_CONTAINER_FORBIDDEN_EXACT: frozenset[str] = frozenset({"/"})
_CONTAINER_FORBIDDEN_ROOTS: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/run/munge",
    "/var/run/munge",
    "/var/lib/munge",
    "/var/lib/slurm",
    "/var/spool/slurm",
    "/run/rexp-preempt",
    "/root/.ssh",
)
_CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SQSH_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.sqsh$")
_OCI_IMAGE_RE = re.compile(r"^(?:(?:docker|enroot)://)?[A-Za-z0-9][A-Za-z0-9._:@#/-]{0,511}$")
_SAFE_STAGE_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _has_unsafe_container_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127 or ch.isspace() or ch in _CONTAINER_SHELL_META_CHARS:
            return True
    return False


def _validate_clean_posix_container_path(
    raw: Any,
    *,
    label: str,
    allow_comma: bool = False,
    allow_colon: bool = False,
) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string")
    if not raw or len(raw) > _CONTAINER_MAX_LEN:
        raise ValueError(f"{label} must be a non-empty path (<= {_CONTAINER_MAX_LEN} chars)")
    if _has_unsafe_container_chars(raw):
        raise ValueError(f"{label} contains forbidden whitespace, control, or shell metacharacters: {raw!r}")
    if not allow_comma and "," in raw:
        raise ValueError(f"{label} must not contain commas: {raw!r}")
    if not allow_colon and ":" in raw:
        raise ValueError(f"{label} must not contain colons: {raw!r}")
    if not raw.startswith("/"):
        raise ValueError(f"{label} must be an absolute POSIX path: {raw!r}")
    if ".." in raw.split("/"):
        raise ValueError(f"{label} must not contain '..' path traversal: {raw!r}")
    norm = posixpath.normpath(raw)
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    return norm


def is_forbidden_container_host_path(
    path: str,
    *,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
) -> bool:
    """Return True if a host path must NEVER be mounted into or overwritten by a container."""
    norm = _normalize_dir_for_compare(path)
    if not norm:
        return True
    if norm in _CONTAINER_FORBIDDEN_EXACT:
        return True
    if any(part.lower() == ".ssh" for part in PurePosixPath(norm).parts):
        return True
    for root in _CONTAINER_FORBIDDEN_ROOTS:
        if _dir_overlaps(norm, root):
            return True
    def_state_dirs, def_prot_files = _default_hub_sensitive_guards()
    for hs_raw in (*def_state_dirs, *(hub_state_dirs or ())):
        hs_norm = _normalize_dir_for_compare(hs_raw)
        if hs_norm and _dir_overlaps(norm, hs_norm):
            return True
    for pf_raw in (*def_prot_files, *(protected_files or ())):
        pf_norm = _normalize_dir_for_compare(pf_raw)
        if pf_norm and (norm == pf_norm or _dir_is_same_or_inside(pf_norm, norm)):
            return True
    return False


def validate_container_image(
    raw: Any,
    *,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
) -> str:
    """Validate an Enroot/Pyxis `--container-image` value (OCI URI or absolute `.sqsh` file path)."""
    if not isinstance(raw, str):
        raise ValueError("container_image must be a string")
    if not raw or len(raw) > _CONTAINER_MAX_LEN:
        raise ValueError(f"container_image must be non-empty and <= {_CONTAINER_MAX_LEN} chars")
    if _has_unsafe_container_chars(raw):
        raise ValueError(f"container_image contains forbidden whitespace, control, or shell metacharacters: {raw!r}")
    if raw.startswith("-"):
        raise ValueError(f"container_image must not start with '-': {raw!r}")
    if ".." in raw.split("/") or ".." in raw:
        raise ValueError(f"container_image must not contain '..': {raw!r}")
    if raw.startswith("/"):
        if raw.endswith("/"):
            raise ValueError(f"Local container_image file path must not end with '/': {raw!r}")
        norm = _validate_clean_posix_container_path(raw, label="container_image")
        if not norm.endswith(".sqsh"):
            raise ValueError(f"Local container_image file path must end with '.sqsh': {raw!r}")
        if is_forbidden_container_host_path(
            norm,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
        ):
            raise ValueError(f"container_image path is in a forbidden host directory: {norm!r}")
        return norm
    if not _OCI_IMAGE_RE.fullmatch(raw):
        raise ValueError(f"Invalid OCI container_image URI: {raw!r}")
    body = raw
    for prefix in ("docker://", "enroot://"):
        if body.startswith(prefix):
            body = body[len(prefix):]
            break
    if not body or body.startswith("/") or body.endswith("/") or "//" in body:
        raise ValueError(f"Invalid OCI container_image URI: {raw!r}")
    return raw


def validate_container_mounts(
    raw: Any,
    *,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
) -> list[str]:
    """Validate Enroot/Pyxis `--container-mounts` entries (`host_src:ctr_dst[:ro|rw]`)."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("container_mounts must be a list of 'host_src:ctr_dst[:ro|rw]' strings")
    if len(raw) > _CONTAINER_MAX_MOUNTS:
        raise ValueError(f"container_mounts exceeds maximum count ({_CONTAINER_MAX_MOUNTS})")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Each container_mounts entry must be a non-empty string, got {item!r}")
        if len(item) > (_CONTAINER_MAX_LEN * 2 + 8):
            raise ValueError(f"container_mounts entry too long: {item!r}")
        if _has_unsafe_container_chars(item) or "," in item:
            raise ValueError(f"container_mounts entry contains forbidden characters: {item!r}")
        parts = item.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"container_mounts entry must have format 'host_src:ctr_dst' or 'host_src:ctr_dst:ro|rw': {item!r}"
            )
        src_raw, dst_raw = parts[0], parts[1]
        mode = parts[2] if len(parts) == 3 else None
        src = _validate_clean_posix_container_path(src_raw, label="container_mounts source")
        dst = _validate_clean_posix_container_path(dst_raw, label="container_mounts destination")
        if dst == "/":
            raise ValueError(f"container_mounts destination cannot be '/': {item!r}")
        if mode is not None and mode not in ("ro", "rw"):
            raise ValueError(f"container_mounts mode must be 'ro' or 'rw', got {mode!r} in {item!r}")
        if is_forbidden_container_host_path(
            src,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
        ):
            raise ValueError(f"Refused forbidden host path in container_mounts: {src!r}")
        cleaned.append(f"{src}:{dst}:{mode}" if mode else f"{src}:{dst}")
    return cleaned


def validate_container_workdir(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw):
        return None
    return _validate_clean_posix_container_path(raw, label="container_workdir")


def validate_container_name(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw):
        return None
    if not isinstance(raw, str) or not _CONTAINER_NAME_RE.fullmatch(raw):
        raise ValueError(
            f"container_name must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$, got {raw!r}"
        )
    return raw


def validate_container_save(
    raw: Any,
    *,
    allowed_dirs: Sequence[str] = (),
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw):
        return None
    if isinstance(raw, str) and raw.endswith("/"):
        raise ValueError(f"container_save must not end with '/': {raw!r}")
    norm = _validate_clean_posix_container_path(raw, label="container_save")
    if not norm.endswith(".sqsh"):
        raise ValueError(f"container_save must be an absolute path ending with '.sqsh': {raw!r}")
    if is_forbidden_container_host_path(
        norm,
        hub_state_dirs=hub_state_dirs,
        protected_files=protected_files,
    ):
        raise ValueError(f"Refused forbidden host path in container_save: {norm!r}")
    clean_allowed = [_normalize_dir_for_compare(d) for d in (allowed_dirs or ())]
    clean_allowed = [d for d in clean_allowed if d]
    if clean_allowed:
        if not any(_dir_is_same_or_inside(norm, root) and norm != root for root in clean_allowed):
            raise ValueError(
                f"container_save ({norm}) must reside inside an allowed image directory or job workdir "
                f"({', '.join(clean_allowed)})"
            )
    return norm


def normalize_enroot_import_uri(image: str) -> str:
    """Normalize an OCI image reference into Enroot's `docker://[registry#]repo[:tag]` import URI."""
    clean = validate_container_image(image)
    if clean.startswith("/"):
        raise ValueError(f"enroot import requires an OCI image URI, not a local .sqsh path: {clean!r}")
    if clean.startswith("enroot://"):
        return clean
    if clean.startswith("docker://"):
        body = clean[len("docker://"):]
    else:
        body = clean
    if "#" in body:
        return f"docker://{body}"
    if "/" in body:
        first, rest = body.split("/", 1)
        if "." in first or ":" in first or first == "localhost":
            return f"docker://{first}#{rest}"
    return f"docker://{body}"


def derive_sqsh_filename(image: str, requested_name: str | None = None) -> str:
    """Validate an explicit `.sqsh` filename or deterministically derive a safe `.sqsh` name from an OCI URI."""
    if requested_name is not None and str(requested_name).strip() != "":
        raw = str(requested_name).strip()
        if not raw.endswith(".sqsh"):
            raw = f"{raw}.sqsh"
        if not _SQSH_FILENAME_RE.fullmatch(raw) or ".." in raw:
            raise ValueError(
                f"Invalid container image filename {requested_name!r}; must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,120}}\\.sqsh$"
            )
        return raw
    base = str(image or "").strip()
    for prefix in ("docker://", "enroot://"):
        if base.startswith(prefix):
            base = base[len(prefix):]
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip(".-_")
    if not base:
        base = "container-image"
    if not base[0].isalnum():
        base = f"img-{base}"
    stem = base[:115].rstrip(".-_") or "container-image"
    fname = f"{stem}.sqsh"
    if not _SQSH_FILENAME_RE.fullmatch(fname):
        raise ValueError(f"Could not derive a valid .sqsh filename from image {image!r}")
    return fname


@dataclass
class ContainerSpec:
    """Validated Enroot + Pyxis (`spank_pyxis.so`) container execution options."""

    container_image: str | None = None
    container_mounts: list[str] = field(default_factory=list)
    container_workdir: str | None = None
    container_writable: bool = False
    container_remap_root: bool = False
    container_name: str | None = None
    container_save: str | None = None
    container_mount_home: bool | None = None

    def validate(
        self,
        *,
        hub_state_dirs: Sequence[str] = (),
        protected_files: Sequence[str] = (),
        allowed_save_dirs: Sequence[str] = (),
    ) -> "ContainerSpec":
        self.container_image = validate_container_image(
            self.container_image,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
        )
        self.container_mounts = validate_container_mounts(
            self.container_mounts,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
        )
        self.container_workdir = validate_container_workdir(self.container_workdir)
        self.container_writable = parse_strict_bool(self.container_writable, "container_writable", default=False)
        self.container_remap_root = parse_strict_bool(self.container_remap_root, "container_remap_root", default=False)
        self.container_name = validate_container_name(self.container_name)
        self.container_save = validate_container_save(
            self.container_save,
            allowed_dirs=allowed_save_dirs,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
        )
        if self.container_mount_home is not None:
            self.container_mount_home = parse_strict_bool(
                self.container_mount_home,
                "container_mount_home",
                default=True,
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.container_image,
            "mounts": list(self.container_mounts),
            "workdir": self.container_workdir,
            "writable": bool(self.container_writable),
            "remapRoot": bool(self.container_remap_root),
            "name": self.container_name,
            "save": self.container_save,
            "mountHome": True if self.container_mount_home is None else bool(self.container_mount_home),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
        *,
        hub_state_dirs: Sequence[str] = (),
        protected_files: Sequence[str] = (),
        allowed_save_dirs: Sequence[str] = (),
    ) -> "ContainerSpec | None":
        if not isinstance(data, Mapping):
            return None

        def _pick(camel: str, snake: str) -> Any:
            has_c = camel in data and data[camel] is not None
            has_s = snake in data and data[snake] is not None
            if has_c and has_s and data[camel] != data[snake]:
                raise ValueError(f"Conflicting duplicate container parameters: '{camel}' and '{snake}'")
            if has_c:
                return data[camel]
            if has_s:
                return data[snake]
            return None

        nested = data.get("container") if isinstance(data.get("container"), Mapping) else None
        raw_image = _pick("containerImage", "container_image")
        if raw_image is None and nested is not None:
            raw_image = nested.get("image")
        raw_mounts = _pick("containerMounts", "container_mounts")
        if raw_mounts is None and nested is not None:
            raw_mounts = nested.get("mounts")
        raw_workdir = _pick("containerWorkdir", "container_workdir")
        if raw_workdir is None and nested is not None:
            raw_workdir = nested.get("workdir")
        raw_writable = _pick("containerWritable", "container_writable")
        if raw_writable is None and nested is not None:
            raw_writable = nested.get("writable")
        raw_remap = _pick("containerRemapRoot", "container_remap_root")
        if raw_remap is None and nested is not None:
            raw_remap = nested.get("remapRoot")
        raw_name = _pick("containerName", "container_name")
        if raw_name is None and nested is not None:
            raw_name = nested.get("name")
        raw_save = _pick("containerSave", "container_save")
        if raw_save is None and nested is not None:
            raw_save = nested.get("save")
        raw_mount_home = _pick("containerMountHome", "container_mount_home")
        if raw_mount_home is None and nested is not None:
            raw_mount_home = nested.get("mountHome")

        has_aux = (
            bool(raw_mounts)
            or bool(raw_workdir)
            or (raw_writable is True)
            or (raw_remap is True)
            or bool(raw_name)
            or bool(raw_save)
            or (raw_mount_home is False)
        )
        if raw_image is None or (isinstance(raw_image, str) and raw_image == ""):
            if has_aux:
                raise ValueError("container_image is required when container options are specified")
            return None

        spec = cls(
            container_image=raw_image,
            container_mounts=list(raw_mounts) if isinstance(raw_mounts, (list, tuple)) else ([] if raw_mounts is None else raw_mounts),  # type: ignore[arg-type]
            container_workdir=raw_workdir,
            container_writable=False if raw_writable is None else raw_writable,
            container_remap_root=False if raw_remap is None else raw_remap,
            container_name=raw_name,
            container_save=raw_save,
            container_mount_home=raw_mount_home,
        )
        return spec.validate(
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
            allowed_save_dirs=allowed_save_dirs,
        )


def extract_container_spec(
    obj: Any,
    *,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
    allowed_save_dirs: Sequence[str] = (),
) -> ContainerSpec | None:
    """Extract and validate a `ContainerSpec` from a `ContainerSpec`, `SubmitJobSpec`, or mapping."""
    if obj is None:
        return None
    if isinstance(obj, ContainerSpec):
        if not obj.container_image:
            return None
        return obj.validate(
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
            allowed_save_dirs=allowed_save_dirs,
        )
    if isinstance(obj, Mapping):
        return ContainerSpec.from_dict(
            obj,
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
            allowed_save_dirs=allowed_save_dirs,
        )
    attached = getattr(obj, "container", None)
    if isinstance(attached, ContainerSpec):
        if not attached.container_image:
            return None
        return attached.validate(
            hub_state_dirs=hub_state_dirs,
            protected_files=protected_files,
            allowed_save_dirs=allowed_save_dirs,
        )
    raw_img = getattr(obj, "container_image", None)
    raw_mounts = getattr(obj, "container_mounts", None)
    raw_wd = getattr(obj, "container_workdir", None)
    raw_writable = getattr(obj, "container_writable", False)
    raw_remap = getattr(obj, "container_remap_root", False)
    raw_name = getattr(obj, "container_name", None)
    raw_save = getattr(obj, "container_save", None)
    raw_mh = getattr(obj, "container_mount_home", None)
    if raw_img is None and not (
        raw_mounts or raw_wd or raw_writable or raw_remap or raw_name or raw_save or (raw_mh is False)
    ):
        return None
    return ContainerSpec(
        container_image=raw_img,
        container_mounts=list(raw_mounts) if isinstance(raw_mounts, (list, tuple)) else ([] if raw_mounts is None else raw_mounts),  # type: ignore[arg-type]
        container_workdir=raw_wd,
        container_writable=raw_writable,
        container_remap_root=raw_remap,
        container_name=raw_name,
        container_save=raw_save,
        container_mount_home=raw_mh,
    ).validate(
        hub_state_dirs=hub_state_dirs,
        protected_files=protected_files,
        allowed_save_dirs=allowed_save_dirs,
    )


def attach_container_spec(spec: SubmitJobSpec, container: ContainerSpec | None) -> SubmitJobSpec:
    """Attach validated container attributes to a `SubmitJobSpec` instance."""
    if container is None:
        return spec
    setattr(spec, "container", container)
    setattr(spec, "container_image", container.container_image)
    setattr(spec, "container_mounts", list(container.container_mounts))
    setattr(spec, "container_workdir", container.container_workdir)
    setattr(spec, "container_writable", bool(container.container_writable))
    setattr(spec, "container_remap_root", bool(container.container_remap_root))
    setattr(spec, "container_name", container.container_name)
    setattr(spec, "container_save", container.container_save)
    setattr(spec, "container_mount_home", container.container_mount_home)
    return spec


def build_pyxis_srun_command(
    spec: ContainerSpec | SubmitJobSpec | Mapping[str, Any],
    user_command: str,
    *,
    gpu_count: int = 0,
    multi_node: bool = False,
    extra_mounts: Sequence[str] = (),
    stage_mount_var: str | None = None,
    default_workdir: str | None = None,
    hub_state_dirs: Sequence[str] = (),
    protected_files: Sequence[str] = (),
) -> str:
    """Build an injection-safe NVIDIA Pyxis (`spank_pyxis.so`) `srun` wrapper command.

    Runs inside a Slurm `sbatch` allocation (inheriting batch CPUs/GPUs without re-specifying `--gres`)
    with explicit `--ntasks=1` (preventing duplicate parallel steps on hyperthreaded `CR_Core_Memory` nodes),
    propagates `NVIDIA_VISIBLE_DEVICES` / `NVIDIA_DRIVER_CAPABILITIES` strictly according to `gpu_count`
    (so GPU jobs on generic OCI images get isolated Slurm-allocated GPU passthrough while CPU-only jobs stay
    isolated via `NVIDIA_VISIBLE_DEVICES=void`), and unsets host `LD_PRELOAD` on BOTH the host `srun` invocation
    and inside the container so host-compiled preloads (such as `librexp_gpu_gate.so`) never enter the
    container's `ld.so` or trigger glibc mismatches inside arbitrary OCI / Enroot images.
    """
    if not isinstance(user_command, str) or not user_command.strip() or "\x00" in user_command:
        raise ValueError("user_command must be a non-empty string without NUL bytes")
    container = extract_container_spec(
        spec,
        hub_state_dirs=hub_state_dirs,
        protected_files=protected_files,
    )
    if container is None or not container.container_image:
        raise ValueError("container_image is required to build a Pyxis srun command")

    static_mounts = list(container.container_mounts)
    if extra_mounts:
        static_mounts.extend(
            validate_container_mounts(
                list(extra_mounts),
                hub_state_dirs=hub_state_dirs,
                protected_files=protected_files,
            )
        )

    _root_id_expr = (
        "$(stat -c '%d:%i' / 2>/dev/null || true)|"
        "$(awk '$5==\"/\"{print $3\":\"$4; exit}' /proc/self/mountinfo 2>/dev/null || true)"
    )

    preamble: list[str] = []
    if container.container_image.startswith("/"):
        q_img = shlex.quote(container.container_image)
        preamble.append(
            f'[ -r {q_img} ] || {{ echo "Container image not found on ${{SLURMD_NODENAME:-$(hostname)}}: "{q_img} >&2; exit 127; }}'
        )
    # Fail-closed guard against silent bare-metal fallback when spank_pyxis.so is marked `optional`
    # in /etc/slurm/plugstack.conf (e.g. enroot import timeout or runtime Pyxis error).
    # Keep host root identity in a local shell variable and pass via positional argv ($2) so
    # SLURM_EXPORT_ENV cannot strip it and it never leaks into the container environment.
    preamble.append(f'_rexp_host_root_id="{_root_id_expr}"')

    parts: list[str] = [
        "env",
        "-u",
        "LD_PRELOAD",
    ]
    if int(gpu_count or 0) > 0:
        if multi_node:
            # Multi-node container job: NEVER resolve head-node GPU UUIDs once in the batch preamble
            # and export them across peer nodes (UUIDs are node-local). Let Slurm/Pyxis propagate
            # each node's own allocated GPU devices per rank.
            parts.append('NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"')
        else:
            # Single-node container job: resolve authoritative GPU UUID(s) inside the Slurm allocation
            # using standard Linux nvidia-smi paths + strict exit-code & UUID-line filtering so driver
            # error text written to stdout can NEVER poison NVIDIA_VISIBLE_DEVICES.
            nv_paths = " ".join(shlex.quote(p) for p in LINUX_NVIDIA_SMI_PATHS)
            preamble.append(
                f'_rexp_nv_smi=""; for _c in {nv_paths}; do '
                'if [ -x "$_c" ]; then _rexp_nv_smi="$_c"; break; fi; done; '
                'if [ -z "$_rexp_nv_smi" ]; then _rexp_nv_smi="$(command -v nvidia-smi 2>/dev/null || true)"; fi; '
                '_rexp_nv_devs=""; '
                'if [ -n "$_rexp_nv_smi" ] && _rexp_nv_raw="$("$_rexp_nv_smi" '
                '-i "${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-}}}" '
                '--query-gpu=uuid --format=csv,noheader 2>/dev/null)"; then '
                '_rexp_nv_devs="$(printf \'%s\\n\' "$_rexp_nv_raw" | grep -E \'^(GPU|MIG)-\' | paste -sd, - || true)"; '
                "fi"
            )
            preamble.append(
                '_rexp_nv_devs="${_rexp_nv_devs:-${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-void}}}}"'
            )
            parts.append('NVIDIA_VISIBLE_DEVICES="$_rexp_nv_devs"')
            parts.append('NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"')
    else:
        parts.append("NVIDIA_VISIBLE_DEVICES=void")
    parts.extend(
        [
            "srun",
            "--ntasks=1",
            f"--container-image={shlex.quote(container.container_image)}",
        ]
    )

    if stage_mount_var is not None:
        if not _SAFE_STAGE_VAR_RE.fullmatch(stage_mount_var):
            raise ValueError(f"Invalid stage_mount_var: {stage_mount_var!r}")
        stage_expr = f'"${{{stage_mount_var}}}:${{{stage_mount_var}}}:rw"'
        if static_mounts:
            parts.append(f"--container-mounts={shlex.quote(','.join(static_mounts))},{stage_expr}")
        else:
            parts.append(f"--container-mounts={stage_expr}")
    elif static_mounts:
        parts.append(f"--container-mounts={shlex.quote(','.join(static_mounts))}")

    if container.container_workdir:
        parts.append(f"--container-workdir={shlex.quote(container.container_workdir)}")
    elif default_workdir is not None:
        clean_default_wd = _validate_clean_posix_container_path(default_workdir, label="default_workdir")
        parts.append(f"--container-workdir={shlex.quote(clean_default_wd)}")
    elif stage_mount_var is not None:
        parts.append(f'--container-workdir="${{{stage_mount_var}}}"')

    if container.container_writable:
        parts.append("--container-writable")
    if container.container_remap_root:
        parts.append("--container-remap-root")
    if container.container_name:
        parts.append(f"--container-name={shlex.quote(container.container_name)}")
    if container.container_save:
        parts.append(f"--container-save={shlex.quote(container.container_save)}")
    if container.container_mount_home is False:
        parts.append("--no-container-mount-home")

    shell_dispatch = (
        f'_rexp_cur_root_id="{_root_id_expr}"; '
        'if [ -n "${2:-}" ] && [ "$2" != "|" ] '
        '&& [ "$_rexp_cur_root_id" = "$2" ]; then '
        'echo "FATAL: Pyxis failed to enter container rootfs (refusing bare-metal fallback)" >&2; exit 125; '
        "fi; "
        'if command -v bash >/dev/null 2>&1; then exec bash -lc "$1"; else exec sh -c "$1"; fi'
    )
    parts.extend(
        [
            "--",
            "env",
            "-u",
            "LD_PRELOAD",
            "-u",
            "CUDA_VISIBLE_DEVICES",
            "sh",
            "-c",
            shlex.quote(shell_dispatch),
            "_",
            shlex.quote(user_command),
            '"$_rexp_host_root_id"',
        ]
    )
    srun_cmd = " ".join(parts)
    if preamble:
        return "; ".join([*preamble, srun_cmd])
    return srun_cmd


def is_staged_workdir_deferred(spec: SubmitJobSpec) -> bool:
    """Return True when `spec.workdir` equals or resides inside a not-yet-created `stage_target_dir`."""
    if not getattr(spec, "stage_id", None):
        return False
    norm_wd = _normalize_dir_for_compare(spec.workdir)
    norm_target = _normalize_dir_for_compare(spec.stage_target_dir)
    if not norm_wd or not norm_target:
        return False
    return _dir_is_same_or_inside(norm_wd, norm_target)


def build_sbatch_argv(spec: SubmitJobSpec, *, default_log_dir: str | None = None) -> list[str]:
    """Build a strict, injection-safe `sbatch` argv list (`shell=False`)."""
    spec.validate()
    container_spec = extract_container_spec(spec)
    deferred_stage_wd = is_staged_workdir_deferred(spec)
    norm_stage_target = _normalize_dir_for_compare(spec.stage_target_dir) if (spec.stage_id and spec.stage_target_dir) else None
    if norm_stage_target:
        if spec.output_path:
            norm_out = _normalize_dir_for_compare(spec.output_path)
            if norm_out and _dir_is_same_or_inside(norm_out, norm_stage_target):
                raise ValueError(
                    f"output_path ({spec.output_path!r}) cannot reside inside deferred stage_target_dir "
                    f"({spec.stage_target_dir!r}) because the directory does not exist before job start"
                )
        if spec.error_path:
            norm_err = _normalize_dir_for_compare(spec.error_path)
            if norm_err and _dir_is_same_or_inside(norm_err, norm_stage_target):
                raise ValueError(
                    f"error_path ({spec.error_path!r}) cannot reside inside deferred stage_target_dir "
                    f"({spec.stage_target_dir!r}) because the directory does not exist before job start"
                )

    argv = ["sbatch", "--parsable", f"--job-name={spec.name}"]
    if spec.partition:
        argv.append(f"--partition={spec.partition}")
    if spec.nodelist:
        if len(spec.nodelist) > 1:
            argv.append(f"--nodes={len(spec.nodelist)}")
        argv.append(f"--nodelist={','.join(spec.nodelist)}")
    if spec.exclude_nodes:
        argv.append(f"--exclude={','.join(spec.exclude_nodes)}")
    if spec.gpu_count > 0:
        if spec.gpu_type:
            argv.append(f"--gres=gpu:{spec.gpu_type}:{spec.gpu_count}")
        else:
            argv.append(f"--gres=gpu:{spec.gpu_count}")
    constraint = build_constraint_expr(
        spec.features,
        spec.exclude_features,
        enforce_nvlink=spec.enforce_nvlink,
    )
    if constraint:
        argv.append(f"--constraint={constraint}")
    if len(spec.nodelist) > 1:
        argv.append(f"--ntasks={len(spec.nodelist)}")
    else:
        argv.append("--ntasks=1")
    argv.append(f"--cpus-per-task={spec.cpus}")
    argv.append(f"--mem={spec.mem_mb}M")
    if spec.time_limit:
        argv.append(f"--time={spec.time_limit}")
    if deferred_stage_wd:
        # Stage extraction directory does not exist on compute node before prologue runs.
        argv.append("--chdir=/tmp")
    elif spec.workdir:
        argv.append(f"--chdir={spec.workdir}")
    elif default_log_dir:
        argv.append(f"--chdir={str(default_log_dir).rstrip('/') or '/'}")
    else:
        argv.append("--chdir=/tmp")
    if spec.output_path:
        argv.append(f"--output={spec.output_path}")
    elif default_log_dir:
        norm_log = _normalize_dir_for_compare(default_log_dir)
        if deferred_stage_wd and norm_stage_target and norm_log and _dir_is_same_or_inside(norm_log, norm_stage_target):
            argv.append("--output=/tmp/rexp-slurm-%j.out")
        else:
            argv.append(f"--output={str(default_log_dir).rstrip('/')}/rexp-slurm-%j.out")
    elif deferred_stage_wd:
        argv.append("--output=/tmp/rexp-slurm-%j.out")
    if spec.error_path:
        argv.append(f"--error={spec.error_path}")
    if spec.signal_before_end:
        argv.append(f"--signal={spec.signal_before_end}")
    eff_env = spec.effective_env()
    if eff_env:
        # Pass ONLY variable names on CLI argv; values are injected via subprocess env
        # so secrets never appear in process args, submit_line, or Slurm command logs.
        export_keys = ",".join(sorted(eff_env.keys()))
        argv.append(f"--export=ALL,{export_keys}")
    argv.append(
        f"--comment={format_rexp_comment(spec.job_kind, spec.project, container=(container_spec is not None))}"
    )

    if spec.job_kind == "interactive":
        sleep_sec = _time_limit_to_sleep_seconds(spec.time_limit)
        wrap_cmd = spec.command or f"sleep {sleep_sec}"
    else:
        wrap_cmd = spec.command
    if container_spec is not None and not getattr(spec, "_container_wrapped", False):
        wrap_cmd = build_pyxis_srun_command(
            container_spec,
            wrap_cmd,
            gpu_count=spec.gpu_count,
            multi_node=(len(spec.nodelist) > 1),
        )
    argv.append(f"--wrap={wrap_cmd}")
    return argv


def _redacted_spec_dict(spec: SubmitJobSpec) -> dict[str, Any]:
    """Return a JSON-safe spec dict with `extraEnv` secret values stripped."""
    d = spec.to_dict()
    raw_env = d.pop("extraEnv", None)
    if isinstance(raw_env, Mapping) and raw_env:
        d["extraEnvKeys"] = sorted(str(k) for k in raw_env.keys())
    else:
        d["extraEnvKeys"] = []
    container = extract_container_spec(spec)
    if container is not None:
        d["container"] = container.to_dict()
    return d


def build_drain_gpu_argv(node: str, gpu_index: int, reason: str) -> list[str]:
    """Build Slurm 26.11 single-GPU Drain command argv (`shell=False`)."""
    clean_node = validate_slurm_ident(node, label="node")
    clean_idx = validate_gpu_index(gpu_index)
    clean_reason = validate_reason(reason)
    return [
        "scontrol",
        "update",
        "TresName=gres/gpu",
        f"NodeName={clean_node}",
        f"Index={clean_idx}",
        "Action=Drain",
        f"Reason={clean_reason}",
    ]


def build_resume_gpu_argv(node: str, gpu_index: int) -> list[str]:
    """Build Slurm 26.11 single-GPU Resume command argv (`shell=False`)."""
    clean_node = validate_slurm_ident(node, label="node")
    clean_idx = validate_gpu_index(gpu_index)
    return [
        "scontrol",
        "update",
        "TresName=gres/gpu",
        f"NodeName={clean_node}",
        f"Index={clean_idx}",
        "Action=Resume",
    ]


def build_update_job_argv(
    job_id: str,
    *,
    nodelist: Sequence[str] | None = None,
    exclude_nodes: Sequence[str] | None = None,
    partition: str | None = None,
    time_limit: str | None = None,
    comment: str | None = None,
) -> list[str]:
    """Build strict, injection-safe `scontrol update JobId=<id> ...` argv (`shell=False`)."""
    clean_id = validate_job_id(job_id)
    updates: list[str] = []
    clean_nl: list[str] | None = None
    clean_ex: list[str] | None = None
    if nodelist is not None:
        clean_nl = validate_node_list(nodelist, label="nodelist")
        updates.append(f"NodeList={','.join(clean_nl)}")
    if exclude_nodes is not None:
        clean_ex = validate_node_list(exclude_nodes, label="exclude_nodes")
        updates.append(f"ExcNodeList={','.join(clean_ex)}")
    if clean_nl is not None and clean_ex is not None:
        overlap = set(clean_nl) & set(clean_ex)
        if overlap:
            raise ValueError(f"Nodes cannot be both selected and excluded: {sorted(overlap)}")
    if partition is not None:
        clean_part = validate_slurm_ident(partition, label="partition")
        updates.append(f"Partition={clean_part}")
    if time_limit is not None:
        clean_tl = validate_time_limit(time_limit)
        if clean_tl is None:
            raise ValueError("time_limit must be a valid Slurm duration string")
        updates.append(f"TimeLimit={clean_tl}")
    if comment is not None:
        clean_comment = validate_job_comment(comment)
        updates.append(f"Comment={clean_comment}")
    if not updates:
        raise ValueError(
            "At least one updatable field (nodelist, exclude_nodes, partition, time_limit, comment) is required"
        )
    return ["scontrol", "update", f"JobId={clean_id}", *updates]


def build_interactive_session_info(
    job_id: str,
    *,
    node: str | None = None,
    workdir: str | None = None,
    user: str | None = None,
    time_limit: str | None = None,
) -> dict[str, Any]:
    """Build Contract-3 interactive session attachment info (never using synthetic 'local-admin')."""
    clean_user = str(user).strip() if user else ""
    if clean_user.lower() == "local-admin":
        clean_user = ""
    eff_user = clean_user or resolve_local_os_user()
    target_dir = (str(workdir).strip() if workdir is not None else "") or "/tmp"
    srun_cmd = f"srun --jobid={job_id} --overlap --pty bash -l"

    if not node:
        return {
            "jobId": str(job_id),
            "status": "pending_allocation",
            "node": None,
            "sshAlias": None,
            "user": eff_user,
            "workdir": target_dir,
            "timeLimit": time_limit,
            "sshCommand": None,
            "srunAttachCommand": srun_cmd,
            "vscodeUri": None,
        }

    ssh_target = f"{eff_user}@{node}" if eff_user else node
    return {
        "jobId": str(job_id),
        "status": "ready",
        "node": node,
        "sshAlias": node,
        "user": eff_user,
        "workdir": target_dir,
        "timeLimit": time_limit,
        "sshCommand": f"ssh {ssh_target}",
        "srunAttachCommand": srun_cmd,
        "vscodeUri": f"vscode://vscode-remote/ssh-remote+{ssh_target}{target_dir}",
    }


def _extract_sbatch_job_id(stdout: str) -> str:
    """Scan `sbatch --parsable` stdout bottom-up for the job ID line."""
    for raw_line in reversed(str(stdout or "").splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        m = _SBATCH_PARSABLE_JOBID_RE.fullmatch(line)
        if m:
            return validate_job_id(m.group(1))
    raise ValueError(f"Could not parse Slurm job_id from sbatch output: {stdout!r}")


_POSIX_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")

_HUB_PROTECTED_USERS = frozenset(
    {
        "root",
        "ubuntu",
        "debian",
        "admin",
        "slurm",
        "munge",
        "nobody",
        "daemon",
        "www-data",
        "sync",
        "bin",
        "sys",
    }
)


def _validate_sudo_target_user(raw: str | None) -> str:
    clean = str(raw or "").strip()
    if not clean or clean.lower() == "local-admin" or clean.lower() in _HUB_PROTECTED_USERS:
        raise ValueError(f"Refused unsafe Slurm target user: {raw!r}")
    if not _POSIX_USER_RE.fullmatch(clean):
        raise ValueError(f"Invalid POSIX username for Slurm sudo execution: {raw!r}")
    return clean


class SlurmSchedulerPlugin:
    """Real Slurm 26.11.1 (`data_parser/v0.0.46`) scheduler plugin."""

    id = "slurm"
    name = "Slurm 26.11 Scheduler"
    version = "0.2.0"
    description = "对接 Slurm 26.11.1（支持机器/卡型/精度能力筛选、节点排除、单卡 Drain/Resume 与交互开卡）。"
    supports_in_memory_logs = False

    def __init__(
        self,
        *,
        timeout_s: float = 15.0,
        runner: Any = None,
        log_dir: str | None = None,
        extra_log_roots: Sequence[str] | None = None,
        squashed_log_roots: Sequence[Mapping[str, Any]] | None = None,
        history_days: int = 7,
        interactive_poll_timeout_s: float = 2.5,
        interactive_poll_interval_s: float = 0.5,
        submit_as_user: bool = False,
        sudo_bin: str = "sudo",
    ) -> None:
        self.timeout_s = max(1.0, float(timeout_s))
        self._runner = runner
        self.log_dir = resolve_default_slurm_log_dir(log_dir)
        self.extra_log_roots: list[str] = [str(r).strip() for r in (extra_log_roots or []) if str(r or "").strip()]
        self.squashed_log_roots: list[dict[str, Any]] = normalize_squashed_log_roots(squashed_log_roots)
        self.history_days = max(1, int(history_days))
        self.interactive_poll_timeout_s = max(0.0, float(interactive_poll_timeout_s))
        self.interactive_poll_interval_s = max(0.05, float(interactive_poll_interval_s))
        self.submit_as_user = bool(submit_as_user)
        self.sudo_bin = str(sudo_bin or "sudo").strip() or "sudo"
        self.last_history_warning: str | None = None

    def reconfigure(self, cfg: Mapping[str, Any], *, auth_strategy: str | None = None) -> None:
        """Hot-reload scheduler settings from plugin configuration."""
        if not isinstance(cfg, Mapping):
            cfg = {}
        raw_log_dir = cfg.get("logDir") if "logDir" in cfg else cfg.get("log_dir")
        if raw_log_dir is not None:
            self.log_dir = resolve_default_slurm_log_dir(str(raw_log_dir) if str(raw_log_dir).strip() else None)
        elif "logDir" in cfg or "log_dir" in cfg:
            self.log_dir = resolve_default_slurm_log_dir(None)

        if "extraLogRoots" in cfg or "extra_log_roots" in cfg:
            raw_roots = cfg.get("extraLogRoots") if "extraLogRoots" in cfg else cfg.get("extra_log_roots")
            if isinstance(raw_roots, (list, tuple, set)):
                self.extra_log_roots = [str(r).strip() for r in raw_roots if str(r or "").strip()]
            elif raw_roots is None:
                self.extra_log_roots = []

        if "squashedLogRoots" in cfg or "squashed_log_roots" in cfg:
            raw_sq = cfg.get("squashedLogRoots") if "squashedLogRoots" in cfg else cfg.get("squashed_log_roots")
            self.squashed_log_roots = normalize_squashed_log_roots(raw_sq)

        if "historyDays" in cfg or "history_days" in cfg:
            raw_hd = cfg.get("historyDays") if "historyDays" in cfg else cfg.get("history_days")
            if raw_hd is not None and not isinstance(raw_hd, bool):
                try:
                    self.history_days = max(1, int(raw_hd))
                except (TypeError, ValueError):
                    pass

        raw_sau = cfg.get("submitAsUser") if "submitAsUser" in cfg else cfg.get("submit_as_user")
        if raw_sau is not None:
            self.submit_as_user = bool(raw_sau)
        elif auth_strategy is not None:
            self.submit_as_user = str(auth_strategy).strip().lower() != "none"

        if "sudoBin" in cfg or "sudo_bin" in cfg:
            raw_sudo = cfg.get("sudoBin") if "sudoBin" in cfg else cfg.get("sudo_bin")
            self.sudo_bin = str(raw_sudo or "sudo").strip() or "sudo"

    def _sudo_prefix(
        self,
        target_user: str | None,
        *,
        preserve_env_keys: Sequence[str] = (),
    ) -> tuple[list[str], str | None]:
        if not self.submit_as_user:
            return [], None
        clean = str(target_user or "").strip()
        if not clean:
            return [], None
        validated = _validate_sudo_target_user(clean)
        current_os = resolve_local_os_user()
        if current_os and validated == current_os:
            return [], None
        prefix = [self.sudo_bin, "-n", "-u", validated]
        if preserve_env_keys:
            clean_keys = sorted({str(k).strip() for k in preserve_env_keys if str(k).strip()})
            if clean_keys:
                prefix.append(f"--preserve-env={','.join(clean_keys)}")
        return prefix, validated

    def allowed_log_roots(self) -> list[str]:
        return build_allowed_log_roots(log_dir=self.log_dir, extra_log_roots=self.extra_log_roots)

    def _run(
        self,
        argv: list[str],
        *,
        extra_env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if callable(self._runner):
            if extra_env:
                try:
                    return self._runner(argv, extra_env=dict(extra_env))
                except TypeError:
                    return self._runner(argv)
            return self._runner(argv)
        run_argv = list(argv)
        if os.name == "nt" and run_argv:
            resolved = shutil.which(run_argv[0])
            if resolved and resolved.lower().endswith((".cmd", ".bat")):
                run_argv = ["cmd.exe", "/c", resolved, *run_argv[1:]]
        run_env: dict[str, str] = {}
        for k, v in os.environ.items():
            ku = k.upper()
            if ku in _HUB_SECRET_ENV_EXACT or ku.startswith(_HUB_SECRET_ENV_PREFIXES) or _is_secret_key_name(k):
                continue
            run_env[k] = v
        if extra_env:
            for k, v in extra_env.items():
                run_env[str(k)] = str(v)
        return subprocess.run(
            run_argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_s,
            shell=False,
            env=run_env,
        )

    def is_available(self) -> bool:
        if callable(self._runner):
            return True
        return all(bool(shutil.which(cmd)) for cmd in ("scontrol", "squeue", "sbatch", "scancel"))

    def status(self) -> dict[str, Any]:
        if not self.is_available():
            return {
                "available": False,
                "backend": self.id,
                "reason": "Slurm CLI (scontrol/squeue/sbatch/scancel) is not installed on this host",
            }
        try:
            res = self._run(["scontrol", "show", "node", "--json"])
            if res.returncode != 0:
                return {
                    "available": False,
                    "backend": self.id,
                    "reason": (res.stderr or res.stdout or f"scontrol exited {res.returncode}").strip(),
                }
            data = json.loads(res.stdout or "{}")
            raw_errors = data.get("errors") or []
            if raw_errors and not (data.get("nodes") or []):
                msgs = [
                    str(e.get("error") or e.get("description") or e) if isinstance(e, Mapping) else str(e)
                    for e in raw_errors
                ]
                return {"available": False, "backend": self.id, "reason": "; ".join(msgs)}
            meta = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
            slurm_meta = meta.get("slurm") if isinstance(meta.get("slurm"), Mapping) else {}
            plugin_meta = meta.get("plugin") if isinstance(meta.get("plugin"), Mapping) else {}
            return {
                "available": True,
                "backend": self.id,
                "release": slurm_meta.get("release", ""),
                "cluster": slurm_meta.get("cluster", ""),
                "dataParser": plugin_meta.get("data_parser", ""),
                "nodeCount": len(data.get("nodes") or []),
                "logDir": self.log_dir,
            }
        except Exception as exc:
            return {"available": False, "backend": self.id, "reason": str(exc)}

    def list_nodes(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        res = self._run(["scontrol", "show", "node", "--json"])
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol exited {res.returncode}").strip())
        return parse_scontrol_nodes_json(json.loads(res.stdout or "{}"))

    def list_jobs(self) -> list[dict[str, Any]]:
        if not self.is_available():
            return []
        res = self._run(["squeue", "--json"])
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"squeue exited {res.returncode}").strip())
        return parse_squeue_json(json.loads(res.stdout or "{}"))

    def get_job_detail(self, job_id: str) -> dict[str, Any] | None:
        """Query live job details via `squeue -j <id> --json` or `scontrol show job <id> --json`."""
        clean_id = validate_job_id(job_id)
        if not self.is_available():
            return None
        for argv in (
            ["squeue", "-j", clean_id, "--json"],
            ["scontrol", "show", "job", clean_id, "--json"],
        ):
            try:
                res = self._run(argv)
                if res.returncode == 0 and (res.stdout or "").strip():
                    jobs = parse_squeue_json(json.loads(res.stdout))
                    if jobs:
                        return jobs[0]
            except Exception:
                continue
        return None

    def get_sacct_jobs(self, job_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Batch-query specific jobs from a single `sacct -a -X -j <csv> --json` call."""
        clean_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in job_ids or ():
            cid = validate_job_id(raw_id)
            if cid not in seen:
                seen.add(cid)
                clean_ids.append(cid)
        if not clean_ids:
            return {}
        if not self.is_available():
            return {}
        if not callable(self._runner) and not shutil.which("sacct"):
            return {}
        try:
            res = self._run(["sacct", "-a", "-X", "-j", ",".join(clean_ids), "--json"])
            if res.returncode == 0 and (res.stdout or "").strip():
                jobs = parse_sacct_json(json.loads(res.stdout))
                out: dict[str, dict[str, Any]] = {}
                for item in jobs:
                    jid = str(item.get("jobId") or "").strip()
                    if jid and jid not in out:
                        out[jid] = item
                return out
        except Exception:
            pass
        return {}

    def get_sacct_job(self, job_id: str) -> dict[str, Any] | None:
        """Query a specific job from `sacct -a -X -j <id> --json`."""
        clean_id = validate_job_id(job_id)
        return self.get_sacct_jobs([clean_id]).get(clean_id)

    def read_job_logs(
        self,
        job_id: str,
        *,
        lines: int = 200,
        stream: str = "stdout",
    ) -> dict[str, Any]:
        """Read bounded local tail logs for a Slurm job (direct scheduler helper)."""
        clean_id = validate_job_id(job_id)
        eff_lines = max(1, min(2000, int(lines)))
        eff_stream = str(stream or "stdout").strip().lower()
        if eff_stream not in ("stdout", "stderr"):
            raise ValueError("stream must be 'stdout' or 'stderr'")
        detail = self.get_job_detail(clean_id) or self.get_sacct_job(clean_id)
        target_path = None
        target_node = None
        if detail:
            target_path = detail.get(eff_stream) or (detail.get("stdout") if eff_stream == "stderr" else None)
            nlist = detail.get("nodeList") or []
            target_node = detail.get("batchHost") or (nlist[0] if nlist else None)
            target_path = _expand_slurm_path_tokens(
                target_path,
                job_id=clean_id,
                node=str(target_node or ""),
                name=str(detail.get("name") or ""),
                user=str(detail.get("user") or ""),
            )
        if not target_path:
            ext = "err" if eff_stream == "stderr" else "out"
            base = self.log_dir if self.log_dir == "/" else self.log_dir.rstrip("/")
            target_path = f"{base}/rexp-slurm-{clean_id}.{ext}" if base != "/" else f"/rexp-slurm-{clean_id}.{ext}"
        allowed_roots = self.allowed_log_roots()
        if not is_safe_local_log_path(target_path, allowed_roots=allowed_roots):
            raise PermissionError(f"Refused to read log path outside allowed roots: {target_path}")
        p = Path(target_path)
        if p.is_file():
            content, count, truncated = read_local_log_tail(target_path, eff_lines)
            return {
                "ok": True,
                "jobId": clean_id,
                "stream": eff_stream,
                "path": target_path,
                "node": target_node,
                "lines": count,
                "truncated": truncated,
                "content": content,
                "warning": None,
            }
        return {
            "ok": True,
            "jobId": clean_id,
            "stream": eff_stream,
            "path": target_path,
            "node": target_node,
            "lines": 0,
            "truncated": False,
            "content": "",
            "warning": f"Log file not found locally at {target_path}",
        }

    def job_history(self, limit: int = 50, *, days: int | None = None) -> list[dict[str, Any]]:
        self.last_history_warning = None
        if not self.is_available():
            self.last_history_warning = "Slurm CLI is not available"
            return []
        if not callable(self._runner) and not shutil.which("sacct"):
            self.last_history_warning = "sacct command is not installed"
            return []
        eff_days = max(1, int(days if days is not None else self.history_days))
        try:
            res = self._run(["sacct", "-a", "-X", "-S", f"now-{eff_days}days", "--json"])
            if res.returncode != 0:
                self.last_history_warning = (res.stderr or res.stdout or f"sacct exited {res.returncode}").strip()
                return []
            jobs = parse_sacct_json(json.loads(res.stdout or "{}"))
        except Exception as exc:
            self.last_history_warning = str(exc)
            return []
        jobs.sort(key=lambda j: j.get("submitTime") or 0, reverse=True)
        return jobs[: max(1, int(limit))]

    def _poll_allocated_job(self, job_id: str) -> dict[str, Any] | None:
        if self.interactive_poll_timeout_s <= 0:
            return self.get_job_detail(job_id)
        deadline = time.monotonic() + self.interactive_poll_timeout_s
        last_seen: dict[str, Any] | None = None
        while True:
            detail = self.get_job_detail(job_id)
            if detail:
                last_seen = detail
                node_list = detail.get("nodeList") or []
                if detail.get("batchHost") or node_list:
                    return detail
            if time.monotonic() >= deadline:
                return last_seen
            time.sleep(min(self.interactive_poll_interval_s, max(0.01, deadline - time.monotonic())))

    def submit_job(
        self,
        spec: SubmitJobSpec,
        *,
        workdir_log_users: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        eff_env = spec.effective_env()
        env_keys = sorted(eff_env.keys()) if eff_env else []
        sudo_prefix, eff_sudo_user = self._sudo_prefix(spec.user, preserve_env_keys=env_keys)
        allowed_roots = self.allowed_log_roots()
        def_state_dirs, def_prot_files = _default_hub_sensitive_guards()
        explicit_dirs = [self.log_dir, *self.extra_log_roots]
        if spec.output_path and (
            not is_safe_local_log_path(spec.output_path, allowed_roots=allowed_roots)
            or is_hub_sensitive_log_path(
                spec.output_path,
                hub_state_dirs=def_state_dirs,
                protected_files=def_prot_files,
                explicit_log_dirs=explicit_dirs,
            )
        ):
            raise ValueError(f"output_path must be inside an allowed log root: {spec.output_path!r}")
        if spec.error_path and (
            not is_safe_local_log_path(spec.error_path, allowed_roots=allowed_roots)
            or is_hub_sensitive_log_path(
                spec.error_path,
                hub_state_dirs=def_state_dirs,
                protected_files=def_prot_files,
                explicit_log_dirs=explicit_dirs,
            )
        ):
            raise ValueError(f"error_path must be inside an allowed log root: {spec.error_path!r}")
        effective_log_dir = self.log_dir
        deferred_stage_wd = is_staged_workdir_deferred(spec)
        if deferred_stage_wd and not spec.output_path:
            # Avoid placing default Slurm stdout inside a not-yet-created stageTargetDir.
            norm_log = _normalize_dir_for_compare(effective_log_dir)
            norm_target = _normalize_dir_for_compare(spec.stage_target_dir)
            if eff_sudo_user or (norm_log and norm_target and _dir_is_same_or_inside(norm_log, norm_target)):
                effective_log_dir = "/tmp"
        elif eff_sudo_user and not spec.output_path and spec.workdir:
            # When running as a non-Hub OS user, Hub's private log_dir (e.g. 0750 owned by the Hub user)
            # is typically unwritable by the target user; write auto-generated logs inside their workdir
            # ONLY when workdir passes strict safety checks (otherwise fall back to /tmp).
            hub_protected = collect_hub_protected_dirs(log_dir=self.log_dir)
            log_user_candidates: list[str] = [eff_sudo_user]
            if workdir_log_users:
                for raw_u in workdir_log_users:
                    cu = str(raw_u or "").strip()
                    if cu and cu not in log_user_candidates:
                        log_user_candidates.append(cu)
            if is_safe_default_workdir_log_root(
                spec.workdir,
                hub_protected_dirs=hub_protected,
                sudo_user=log_user_candidates,
                allowed_roots=allowed_roots,
            ):
                effective_log_dir = spec.workdir
            else:
                effective_log_dir = "/tmp"
        argv = build_sbatch_argv(spec, default_log_dir=effective_log_dir)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (sbatch) is not available on this host")
        exec_argv = [*sudo_prefix, *argv] if sudo_prefix else argv
        res = self._run(exec_argv, extra_env=eff_env)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"sbatch exited {res.returncode}").strip())
        job_id = _extract_sbatch_job_id(res.stdout or "")

        out_template = spec.output_path or f"{effective_log_dir.rstrip('/')}/rexp-slurm-%j.out"
        resolved_stdout = out_template.replace("%j", job_id).replace("%J", job_id)
        resolved_stderr = (
            spec.error_path.replace("%j", job_id).replace("%J", job_id) if spec.error_path else None
        )

        job_state = "queued"
        assigned_node: str | None = None
        details: dict[str, Any] = {
            "argv": exec_argv,
            "spec": _redacted_spec_dict(spec),
            "stdout": resolved_stdout,
            "stderr": resolved_stderr,
            "submittedAs": eff_sudo_user or resolve_local_os_user(),
        }
        extra_top: dict[str, Any] = {}

        if spec.job_kind == "interactive":
            polled = self._poll_allocated_job(job_id)
            if polled:
                job_state = polled.get("state") or "queued"
                node_list = polled.get("nodeList") or []
                assigned_node = polled.get("batchHost") or (node_list[0] if node_list else None)
                if polled.get("stdout"):
                    resolved_stdout = polled["stdout"]
                    details["stdout"] = resolved_stdout
                if polled.get("stderr"):
                    resolved_stderr = polled["stderr"]
                    details["stderr"] = resolved_stderr
            details["assignedNode"] = assigned_node
            resolved_workdir = spec.workdir or (polled or {}).get("workdir") or self.log_dir
            session_info = build_interactive_session_info(
                job_id,
                node=assigned_node,
                workdir=resolved_workdir,
                user=spec.user,
                time_limit=spec.time_limit,
            )
            details["interactive"] = session_info
            extra_top.update(session_info)

        return ok_envelope(
            job_id=job_id,
            state=job_state,
            message=f"Submitted Slurm {spec.job_kind} job {job_id}",
            next_action="GET /api/plugins/jobs/list",
            details=details,
            **extra_top,
        )

    def create_interactive(self, spec: SubmitJobSpec) -> dict[str, Any]:
        spec.job_kind = "interactive"
        return self.submit_job(spec)

    def _resolve_sudo_user_from_detail(
        self,
        user: str | None,
        detail: Mapping[str, Any] | None,
        *,
        job_id: str | None = None,
        allow_detail_lookup: bool = False,
        action: str = "cancel_job",
    ) -> str | None:
        """Resolve local Hub sudo target user (supporting `rexp_u<uid>` UID placeholder fallback)."""
        target_user = str(user or "").strip() or None
        job_detail = detail
        if not target_user and allow_detail_lookup and self.submit_as_user:
            if job_detail is None and job_id:
                job_detail = self.get_job_detail(job_id)
            if job_detail and job_detail.get("user"):
                target_user = str(job_detail["user"]).strip() or None
        if not target_user and not allow_detail_lookup:
            return None
        if self.submit_as_user and pwd is not None and job_detail is not None:
            current_os = resolve_local_os_user()
            target_exists_locally = False
            if target_user:
                try:
                    pwd.getpwnam(target_user)
                    target_exists_locally = True
                except KeyError:
                    target_exists_locally = False
            if not target_exists_locally:
                raw_uid = job_detail.get("userId")
                if raw_uid is None:
                    raw_uid = job_detail.get("uid")
                uid_val: int | None = None
                if isinstance(raw_uid, int) and not isinstance(raw_uid, bool):
                    uid_val = raw_uid
                elif isinstance(raw_uid, float) and math.isfinite(raw_uid) and raw_uid.is_integer():
                    uid_val = int(raw_uid)
                elif isinstance(raw_uid, str):
                    stripped_uid = raw_uid.strip()
                    if stripped_uid and stripped_uid.isascii() and stripped_uid.isdigit():
                        uid_val = int(stripped_uid)
                if uid_val is not None:
                    if uid_val < 1000:
                        raise ValueError(
                            f"Refused unsafe system UID fallback ({uid_val}) for Slurm {action}"
                        )
                    try:
                        pw_entry = pwd.getpwuid(uid_val)
                    except KeyError:
                        pw_entry = None
                    if pw_entry is not None:
                        pw_name = str(pw_entry.pw_name or "").strip()
                        pw_uid = int(pw_entry.pw_uid)
                        if (
                            not pw_name
                            or pw_uid < 1000
                            or pw_name.lower() in _HUB_PROTECTED_USERS
                            or pw_name.lower() == "local-admin"
                        ):
                            raise ValueError(
                                f"Refused UID fallback to protected Hub account {pw_name!r} (uid={uid_val})"
                            )
                        if current_os and pw_name == current_os:
                            raise ValueError(
                                f"Refused UID fallback to Hub service user {current_os!r} (uid={uid_val})"
                            )
                        target_user = pw_name
        return target_user

    def update_job(
        self,
        job_id: str,
        *,
        nodelist: Sequence[str] | None = None,
        exclude_nodes: Sequence[str] | None = None,
        partition: str | None = None,
        time_limit: str | None = None,
        comment: str | None = None,
        user: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update a pending Slurm job via `scontrol update JobId=<id> ...` (`shell=False`)."""
        clean_id = validate_job_id(job_id)
        base_argv = build_update_job_argv(
            clean_id,
            nodelist=nodelist,
            exclude_nodes=exclude_nodes,
            partition=partition,
            time_limit=time_limit,
            comment=comment,
        )
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scontrol) is not available on this host")
        target_user = self._resolve_sudo_user_from_detail(
            user,
            detail,
            job_id=clean_id,
            allow_detail_lookup=False,
            action="update_job",
        )
        sudo_prefix, _ = self._sudo_prefix(target_user)
        exec_argv = [*sudo_prefix, *base_argv] if sudo_prefix else base_argv
        res = self._run(exec_argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol update exited {res.returncode}").strip())
        updated: dict[str, Any] = {}
        if nodelist is not None:
            updated["nodelist"] = validate_node_list(nodelist, label="nodelist")
        if exclude_nodes is not None:
            updated["excludeNodes"] = validate_node_list(exclude_nodes, label="exclude_nodes")
        if partition is not None:
            updated["partition"] = validate_slurm_ident(partition, label="partition")
        if time_limit is not None:
            updated["timeLimit"] = validate_time_limit(time_limit)
        if comment is not None:
            updated["comment"] = validate_job_comment(comment)
        return ok_envelope(
            job_id=clean_id,
            message=f"Updated Slurm job {clean_id}",
            details={"argv": exec_argv, "updated": updated},
        )

    def cancel_job(
        self,
        job_id: str,
        *,
        user: str | None = None,
        detail: Mapping[str, Any] | None = None,
        only_if_pending: bool = False,
    ) -> dict[str, Any]:
        clean_id = validate_job_id(job_id)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scancel) is not available on this host")
        target_user = self._resolve_sudo_user_from_detail(
            user,
            detail,
            job_id=clean_id,
            allow_detail_lookup=True,
            action="cancel_job",
        )
        sudo_prefix, _ = self._sudo_prefix(target_user)
        if only_if_pending:
            argv = [*sudo_prefix, "scancel", "--state=PENDING", clean_id]
        else:
            argv = [*sudo_prefix, "scancel", clean_id]
        res = self._run(argv)
        if res.returncode != 0:
            err_msg = (res.stderr or res.stdout or f"scancel exited {res.returncode}").strip()
            if only_if_pending:
                raise JobNotPendingError(err_msg)
            raise RuntimeError(err_msg)
        if only_if_pending:
            after = self.get_job_detail(clean_id)
            if after is not None:
                after_state = str(after.get("state") or "").strip().lower()
                if after_state != "cancelled" and not is_strictly_pending_slurm_job(after):
                    raise JobNotPendingError(
                        f"Slurm job {clean_id} is still active in non-pending state '{after_state}'"
                    )
        return ok_envelope(
            job_id=clean_id,
            state="cancelling",
            message=f"Cancelled Slurm job {clean_id}",
            details={"argv": argv},
        )

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict[str, Any]:
        argv = build_drain_gpu_argv(node, gpu_index, reason)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scontrol) is not available on this host")
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol drain exited {res.returncode}").strip())
        return ok_envelope(
            message=f"Drained GPU {gpu_index} on {node}",
            details={"node": node, "gpuIndex": gpu_index, "reason": reason, "argv": argv},
        )

    def resume_gpu(
        self,
        node: str,
        gpu_index: int,
        *,
        expected_reason_prefix: str | None = None,
    ) -> dict[str, Any]:
        argv = build_resume_gpu_argv(node, gpu_index)
        if not self.is_available():
            raise RuntimeError("Slurm CLI (scontrol) is not available on this host")
        if expected_reason_prefix is not None and str(expected_reason_prefix).strip() != "":
            exp_prefix = str(expected_reason_prefix).strip()
            try:
                live_nodes = list(self.list_nodes() or [])
            except Exception as exc:
                return {
                    "ok": False,
                    "skipped": True,
                    "node": node,
                    "gpuIndex": gpu_index,
                    "expectedReasonPrefix": exp_prefix,
                    "message": f"Refused to resume GPU {gpu_index} on {node}: failed to verify live drain reason ({exc})",
                }
            live_node = next(
                (n for n in live_nodes if isinstance(n, Mapping) and str(n.get("name") or "") == node),
                None,
            )
            drained_entry = None
            if live_node is not None:
                for dg in live_node.get("drainedGpus") or ():
                    if isinstance(dg, Mapping):
                        try:
                            if int(dg.get("index")) == int(gpu_index):
                                drained_entry = dg
                                break
                        except (TypeError, ValueError):
                            continue
            if drained_entry is None:
                return {
                    "ok": False,
                    "skipped": True,
                    "node": node,
                    "gpuIndex": gpu_index,
                    "reason": "",
                    "expectedReasonPrefix": exp_prefix,
                    "message": f"Skipped resuming GPU {gpu_index} on {node}: GPU is not currently drained",
                }
            live_reason = str(drained_entry.get("reason") or "").strip()
            lower_reason = live_reason.lower()
            if (
                lower_reason.startswith("hardware_fault:")
                or lower_reason.startswith("manual_exclude:")
                or not live_reason.startswith(exp_prefix)
            ):
                return {
                    "ok": False,
                    "skipped": True,
                    "node": node,
                    "gpuIndex": gpu_index,
                    "reason": live_reason,
                    "expectedReasonPrefix": exp_prefix,
                    "message": (
                        f"Refused to resume GPU {gpu_index} on {node}: live drain reason "
                        f"{live_reason!r} does not safely match expected prefix {exp_prefix!r}"
                    ),
                }
        res = self._run(argv)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"scontrol resume exited {res.returncode}").strip())
        return ok_envelope(
            message=f"Resumed GPU {gpu_index} on {node}",
            details={"node": node, "gpuIndex": gpu_index, "argv": argv},
        )


class MockSlurmSchedulerPlugin:
    """In-memory Slurm 26.11 simulator for CI Playwright visual QA & offline UI dev."""

    id = "slurm"
    name = "Mock Slurm 26.11 Scheduler"
    version = "0.2.0"
    description = "内存级 Slurm 26.11 模拟器（支持选卡、精度约束、单卡 Drain/Resume、历史作业与交互开卡）。"
    supports_in_memory_logs = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_job_id = 105
        self.log_dir = "/scratch"
        self.extra_log_roots: list[str] = []
        self.squashed_log_roots: list[dict[str, Any]] = []
        self.last_history_warning: str | None = None
        now = int(time.time())
        self._nodes: dict[str, dict[str, Any]] = {
            "node-flagship": {
                "name": "node-flagship",
                "hostname": "flagship-a",
                "state": ["MIXED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "fp8", "fp4", "vram32g", "rtx5090", "rtx4090", "zone-a"],
                "cpus": 64,
                "allocCpus": 16,
                "idleCpus": 48,
                "realMemoryMb": 512000,
                "allocMemoryMb": 96000,
                "freeMemoryMb": 410000,
                "cpuLoad": 240,
                "gres": "gpu:rtx4090:2(S:0),gpu:rtx5090:2(S:1)",
                "gresUsed": "gpu:rtx4090:1(IDX:0),gpu:rtx5090:1(IDX:2)",
                "gpusTotal": 4,
                "gpusAllocated": 2,
                "gpuTypes": {"rtx4090": 2, "rtx5090": 2},
                "availableGpuTypes": {"rtx4090": 1, "rtx5090": 1},
                "allocatedGpuIndices": [0, 2],
                "drainedGpus": [],
                "availableGpus": 2,
                "reason": "",
                "version": "26.11.1",
            },
            "node-main": {
                "name": "node-main",
                "hostname": "main-gpu8",
                "state": ["MIXED", "DEGRADED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "nvlink", "vram24g", "rtx3090", "zone-a"],
                "cpus": 128,
                "allocCpus": 32,
                "idleCpus": 96,
                "realMemoryMb": 512000,
                "allocMemoryMb": 128000,
                "freeMemoryMb": 380000,
                "cpuLoad": 410,
                "gres": "gpu:rtx3090:8(S:0-1)",
                "gresUsed": "gpu:rtx3090:4(IDX:0-3)",
                "gpusTotal": 8,
                "gpusAllocated": 4,
                "gpuTypes": {"rtx3090": 8},
                "availableGpuTypes": {"rtx3090": 3},
                "allocatedGpuIndices": [0, 1, 2, 3],
                "drainedGpus": [
                    {
                        "index": 5,
                        "tresName": "gres/gpu:rtx3090",
                        "gpuType": "rtx3090",
                        "reason": "external_process:alice_pid18204",
                        "uuid": "",
                    }
                ],
                "availableGpus": 3,
                "reason": "",
                "version": "26.11.1",
            },
            "node-mixed-a": {
                "name": "node-mixed-a",
                "hostname": "mixed-4080s",
                "state": ["IDLE", "DEGRADED"],
                "partitions": ["zone-a"],
                "features": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "activeFeatures": ["fp16", "bf16", "fp8", "vram32g", "rtx4080s", "zone-a"],
                "cpus": 32,
                "allocCpus": 0,
                "idleCpus": 32,
                "realMemoryMb": 480000,
                "allocMemoryMb": 0,
                "freeMemoryMb": 201084,
                "cpuLoad": 138,
                "gres": "gpu:rtx4080s:1(S:0)",
                "gresUsed": "gpu:rtx4080s:0(IDX:N/A)",
                "gpusTotal": 1,
                "gpusAllocated": 0,
                "gpuTypes": {"rtx4080s": 1},
                "availableGpuTypes": {"rtx4080s": 0},
                "allocatedGpuIndices": [],
                "drainedGpus": [
                    {
                        "index": 0,
                        "tresName": "gres/gpu:rtx4080s",
                        "gpuType": "rtx4080s",
                        "reason": "external_process:researcher_pid13138",
                        "uuid": "",
                    }
                ],
                "availableGpus": 0,
                "reason": "",
                "version": "26.11.1",
            },
            "node-win-b": {
                "name": "node-win-b",
                "hostname": "win11-ws",
                "state": ["IDLE"],
                "partitions": ["zone-b"],
                "features": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "activeFeatures": ["fp16", "bf16", "vram24g", "rtx3090", "zone-b"],
                "cpus": 24,
                "allocCpus": 0,
                "idleCpus": 24,
                "realMemoryMb": 65536,
                "allocMemoryMb": 0,
                "freeMemoryMb": 49152,
                "cpuLoad": 18,
                "gres": "gpu:rtx3090:1(S:0)",
                "gresUsed": "gpu:rtx3090:0(IDX:N/A)",
                "gpusTotal": 1,
                "gpusAllocated": 0,
                "gpuTypes": {"rtx3090": 1},
                "availableGpuTypes": {"rtx3090": 1},
                "allocatedGpuIndices": [],
                "drainedGpus": [],
                "availableGpus": 1,
                "reason": "",
                "version": "26.11.1",
            },
        }
        self._jobs: dict[str, dict[str, Any]] = {
            "101": {
                "jobId": "101",
                "name": "qwen3-sft-bf16",
                "user": "alice",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-main",
                "nodeList": ["node-main"],
                "requiredNodes": "node-main",
                "excludedNodes": "",
                "batchHost": "node-main",
                "features": "bf16&nvlink",
                "featureList": ["bf16", "nvlink"],
                "requiredFeatures": ["bf16", "nvlink"],
                "excludedFeatures": [],
                "cpus": 16,
                "memoryMb": 65536,
                "timeLimitMin": 720,
                "gpuCount": 4,
                "gpuType": "rtx3090",
                "allocatedGpuIndices": [0, 1, 2, 3],
                "allocatedGpuIndicesByNode": {"node-main": [0, 1, 2, 3]},
                "submitTime": now - 3600,
                "eligibleTime": now - 3600,
                "startTime": now - 3590,
                "endTime": None,
                "command": "torchrun --nproc_per_node=4 train.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx3090:4 --constraint=bf16&nvlink",
                "workdir": "/srv/rexp/projects/qwen3",
                "stdout": "/scratch/rexp-slurm-101.out",
                "stderr": None,
                "comment": "rexp:command",
                "exitCode": None,
            },
            "102": {
                "jobId": "102",
                "name": "fp8-eval-5090",
                "user": "bob",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-flagship",
                "nodeList": ["node-flagship"],
                "requiredNodes": "",
                "excludedNodes": "",
                "batchHost": "node-flagship",
                "features": "bf16&fp8",
                "featureList": ["bf16", "fp8"],
                "requiredFeatures": ["bf16", "fp8"],
                "excludedFeatures": [],
                "cpus": 8,
                "memoryMb": 32768,
                "timeLimitMin": 180,
                "gpuCount": 1,
                "gpuType": "rtx5090",
                "allocatedGpuIndices": [2],
                "allocatedGpuIndicesByNode": {"node-flagship": [2]},
                "submitTime": now - 2400,
                "eligibleTime": now - 2400,
                "startTime": now - 2395,
                "endTime": None,
                "command": "python eval_fp8.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx5090:1 --constraint=bf16&fp8",
                "workdir": "/srv/rexp/projects/fp8-eval",
                "stdout": "/scratch/rexp-slurm-102.out",
                "stderr": None,
                "comment": "rexp:command",
                "container": {
                    "image": "nvcr.io/nvidia/pytorch:25.01-py3",
                    "mounts": ["/mnt/zone-shared:/mnt/zone-shared:ro"],
                    "workdir": "/workspace",
                    "writable": True,
                    "remapRoot": False,
                    "name": None,
                    "save": None,
                    "mountHome": True,
                },
                "exitCode": None,
            },
            "104": {
                "jobId": "104",
                "name": "sft-eval-4090",
                "user": "bob",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "running",
                "slurmStates": ["RUNNING"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-flagship",
                "nodeList": ["node-flagship"],
                "requiredNodes": "",
                "excludedNodes": "",
                "batchHost": "node-flagship",
                "features": "bf16&fp8",
                "featureList": ["bf16", "fp8"],
                "requiredFeatures": ["bf16", "fp8"],
                "excludedFeatures": [],
                "cpus": 8,
                "memoryMb": 32768,
                "timeLimitMin": 180,
                "gpuCount": 1,
                "gpuType": "rtx4090",
                "allocatedGpuIndices": [0],
                "allocatedGpuIndicesByNode": {"node-flagship": [0]},
                "submitTime": now - 2400,
                "eligibleTime": now - 2400,
                "startTime": now - 2395,
                "endTime": None,
                "command": "python eval_4090.py",
                "submitLine": "sbatch --partition=zone-a --gres=gpu:rtx4090:1 --constraint=bf16&fp8",
                "workdir": "/srv/rexp/projects/sft-eval",
                "stdout": "/scratch/rexp-slurm-104.out",
                "stderr": None,
                "comment": "rexp:command",
                "exitCode": None,
            },
            "103": {
                "jobId": "103",
                "name": "waiting-4080s",
                "user": "carol",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "queued",
                "slurmStates": ["PENDING"],
                "stateReason": "Resources",
                "stateDescription": "Waiting for GPU on node-mixed-a (currently drained)",
                "nodes": "",
                "nodeList": [],
                "requiredNodes": "node-mixed-a",
                "excludedNodes": "",
                "batchHost": None,
                "features": "bf16",
                "featureList": ["bf16"],
                "requiredFeatures": ["bf16"],
                "excludedFeatures": [],
                "cpus": 4,
                "memoryMb": 8192,
                "timeLimitMin": 60,
                "gpuCount": 1,
                "gpuType": "rtx4080s",
                "allocatedGpuIndices": [],
                "allocatedGpuIndicesByNode": {},
                "submitTime": now - 300,
                "eligibleTime": now - 300,
                # Realistic Slurm sched/backfill future estimated start time on a PENDING job
                "startTime": now + 1800,
                "endTime": None,
                "command": "python bench.py",
                "submitLine": "sbatch --partition=zone-a --nodelist=node-mixed-a --gres=gpu:rtx4080s:1 --constraint=bf16",
                "workdir": "/srv/rexp/projects/bench",
                "stdout": "/scratch/rexp-slurm-103.out",
                "stderr": None,
                "comment": "rexp:command",
                "exitCode": None,
            },
        }
        self._history: list[dict[str, Any]] = [
            {
                "jobId": "100",
                "name": "smoke-bf16",
                "user": "alice",
                "account": "lab",
                "partition": "zone-a",
                "qos": "normal",
                "state": "completed",
                "slurmStates": ["COMPLETED"],
                "stateReason": "",
                "stateDescription": "",
                "nodes": "node-mixed-a",
                "nodeList": ["node-mixed-a"],
                "batchHost": "node-mixed-a",
                "features": "bf16",
                "featureList": ["bf16"],
                "requiredFeatures": ["bf16"],
                "excludedFeatures": [],
                "cpus": 2,
                "memoryMb": 512,
                "timeLimitMin": 10,
                "gpuCount": 0,
                "gpuType": None,
                "submitTime": now - 7200,
                "eligibleTime": now - 7200,
                "startTime": now - 7198,
                "endTime": now - 7190,
                "elapsedSec": 8,
                "submitLine": "srun --partition=zone-a --constraint=bf16 --cpus-per-task=2 --mem=512M",
                "workdir": "/srv/rexp/projects/smoke",
                "stdout": "/scratch/rexp-slurm-100.out",
                "stderr": None,
                "comment": "rexp:command",
                "exitCode": 0,
            }
        ]
        self._logs: dict[str, str] = {
            "101": "[step 1200] epoch 3/5 loss=1.284 lr=2e-5 tokens/s=18400\n[step 1250] epoch 3/5 loss=1.261 lr=2e-5 tokens/s=18520\n",
            "102": "[eval] 340/1000 samples, fp8 acc=0.712 (bf16 delta=-0.004)\n",
            "104": "[eval] 4090 sft checkpoint eval running...\n",
            "100": "smoke-bf16 ok, exit 0\n",
        }

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": True,
                "backend": "slurm-mock",
                "release": "26.11.1-mock",
                "cluster": "rexp-lab-mock",
                "dataParser": "data_parser/v0.0.46",
                "nodeCount": len(self._nodes),
                "activeJobs": len(self._jobs),
                "logDir": self.log_dir,
            }

    def list_nodes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [json.loads(json.dumps(n)) for n in self._nodes.values()]

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for j in self._jobs.values():
                item = json.loads(json.dumps(j))
                if "project" not in item:
                    _, parsed_proj = parse_rexp_comment(item.get("comment"))
                    item["project"] = parsed_proj
                out.append(item)
            return out

    def get_job_detail(self, job_id: str) -> dict[str, Any] | None:
        clean_id = validate_job_id(job_id)
        with self._lock:
            job = self._jobs.get(clean_id)
            if job is None:
                return None
            item = json.loads(json.dumps(job))
            if "project" not in item:
                _, parsed_proj = parse_rexp_comment(item.get("comment"))
                item["project"] = parsed_proj
            return item

    def get_sacct_jobs(self, job_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        clean_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in job_ids or ():
            cid = validate_job_id(raw_id)
            if cid not in seen:
                seen.add(cid)
                clean_ids.append(cid)
        if not clean_ids:
            return {}
        wanted = set(clean_ids)
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for h in self._history:
                jid = str(h.get("jobId") or "")
                if jid in wanted and jid not in out:
                    item = json.loads(json.dumps(h))
                    if "project" not in item:
                        _, parsed_proj = parse_rexp_comment(item.get("comment"))
                        item["project"] = parsed_proj
                    out[jid] = item
        return out

    def get_sacct_job(self, job_id: str) -> dict[str, Any] | None:
        clean_id = validate_job_id(job_id)
        return self.get_sacct_jobs([clean_id]).get(clean_id)

    def job_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for j in self._history[: max(1, int(limit))]:
                item = json.loads(json.dumps(j))
                if "project" not in item:
                    _, parsed_proj = parse_rexp_comment(item.get("comment"))
                    item["project"] = parsed_proj
                out.append(item)
            return out

    def read_job_logs(self, job_id: str, *, lines: int = 200, stream: str = "stdout") -> dict[str, Any]:
        clean_id = validate_job_id(job_id)
        with self._lock:
            job = self._jobs.get(clean_id) or next((h for h in self._history if h["jobId"] == clean_id), None)
            raw_text = self._logs.get(clean_id, "")
            if stream == "stderr":
                raw_text = ""
            all_lines = raw_text.splitlines()
            clipped = all_lines[-max(1, int(lines)):]
            return {
                "ok": True,
                "jobId": clean_id,
                "stream": stream,
                "path": (job.get("stderr") if stream == "stderr" else job.get("stdout")) if job else f"{self.log_dir}/rexp-slurm-{clean_id}.out",
                "node": (job.get("batchHost") or (job.get("nodeList") or [None])[0]) if job else None,
                "lines": len(clipped),
                "truncated": len(all_lines) > len(clipped),
                "content": "\n".join(clipped),
                "warning": None if (job or raw_text) else f"No mock log output for job {clean_id}",
            }

    def _recompute_node_capacity_locked(self, node: dict[str, Any]) -> None:
        alloc = sorted(set(int(i) for i in node.get("allocatedGpuIndices") or []))
        drained = [int(d["index"]) for d in node.get("drainedGpus") or [] if "index" in d]
        node["allocatedGpuIndices"] = alloc
        node["gpusAllocated"] = len(alloc)
        unavail = len(set(alloc) | set(drained))
        node["availableGpus"] = max(0, int(node["gpusTotal"]) - unavail)
        # Reconstruct gresUsed from allocatedGpuIndices
        by_type_idxs: dict[str, list[int]] = {}
        for idx in alloc:
            gt = _gpu_type_for_index(node["gpuTypes"], idx)
            by_type_idxs.setdefault(gt, []).append(idx)
        if by_type_idxs:
            node["gresUsed"] = ",".join(
                f"gpu:{gt}:{len(idxs)}(IDX:{','.join(str(x) for x in sorted(idxs))})"
                for gt, idxs in by_type_idxs.items()
            )
        else:
            first_gt = next(iter(node["gpuTypes"].keys()), "generic")
            node["gresUsed"] = f"gpu:{first_gt}:0(IDX:N/A)"
        node["availableGpuTypes"] = _compute_available_gpu_types(
            node["gpuTypes"],
            gres_used_str=node["gresUsed"],
            allocated_indices=alloc,
            drained_gpus=node.get("drainedGpus") or [],
            available_gpus=node["availableGpus"],
        )

    def _allocate_gpus_on_node_locked(self, node: dict[str, Any], gpu_count: int, gpu_type: str | None) -> list[int]:
        if gpu_count <= 0:
            return []
        busy = set(int(i) for i in node.get("allocatedGpuIndices") or []) | {
            int(d["index"]) for d in node.get("drainedGpus") or [] if "index" in d
        }
        picked: list[int] = []
        offset = 0
        for gtype, cnt in node["gpuTypes"].items():
            for idx in range(offset, offset + int(cnt)):
                if idx in busy:
                    continue
                if gpu_type and gtype != gpu_type:
                    continue
                picked.append(idx)
                if len(picked) == gpu_count:
                    return picked
            offset += int(cnt)
        return []

    def _match_candidate_node(self, spec: SubmitJobSpec) -> str | None:
        required_features = set(spec.features)
        if spec.enforce_nvlink:
            required_features.add("nvlink")
        excluded_features = set(spec.exclude_features)

        for name, node in self._nodes.items():
            if spec.partition and spec.partition not in node["partitions"]:
                continue
            if spec.nodelist and name not in spec.nodelist:
                continue
            if name in spec.exclude_nodes:
                continue
            n_feats = set(node["features"])
            if not required_features.issubset(n_feats):
                continue
            if excluded_features & n_feats:
                continue
            if spec.gpu_count > 0:
                if spec.gpu_type:
                    if spec.gpu_type not in node["gpuTypes"]:
                        continue
                    avail_for_type = int((node.get("availableGpuTypes") or {}).get(spec.gpu_type, 0))
                    if avail_for_type < spec.gpu_count:
                        continue
                elif node["availableGpus"] < spec.gpu_count:
                    continue
            return name
        return None

    def submit_job(self, spec: SubmitJobSpec) -> dict[str, Any]:
        argv = build_sbatch_argv(spec, default_log_dir=self.log_dir)
        allowed_roots = build_allowed_log_roots(log_dir=self.log_dir, extra_log_roots=self.extra_log_roots)
        def_state_dirs, def_prot_files = _default_hub_sensitive_guards()
        explicit_dirs = [self.log_dir, *self.extra_log_roots]
        if spec.output_path and (
            not is_safe_local_log_path(spec.output_path, allowed_roots=allowed_roots)
            or is_hub_sensitive_log_path(
                spec.output_path,
                hub_state_dirs=def_state_dirs,
                protected_files=def_prot_files,
                explicit_log_dirs=explicit_dirs,
            )
        ):
            raise ValueError(f"output_path must be inside an allowed log root: {spec.output_path!r}")
        if spec.error_path and (
            not is_safe_local_log_path(spec.error_path, allowed_roots=allowed_roots)
            or is_hub_sensitive_log_path(
                spec.error_path,
                hub_state_dirs=def_state_dirs,
                protected_files=def_prot_files,
                explicit_log_dirs=explicit_dirs,
            )
        ):
            raise ValueError(f"error_path must be inside an allowed log root: {spec.error_path!r}")
        with self._lock:
            job_id = str(self._next_job_id)
            self._next_job_id += 1
            now = int(time.time())
            matched_node = self._match_candidate_node(spec)
            allocated_indices: list[int] = []
            if matched_node and spec.gpu_count > 0:
                allocated_indices = self._allocate_gpus_on_node_locked(
                    self._nodes[matched_node], spec.gpu_count, spec.gpu_type
                )
                if len(allocated_indices) == spec.gpu_count:
                    self._nodes[matched_node]["allocatedGpuIndices"].extend(allocated_indices)
                    self._recompute_node_capacity_locked(self._nodes[matched_node])
                else:
                    matched_node = None
                    allocated_indices = []
            state = "running" if matched_node else "queued"
            slurm_states = ["RUNNING"] if matched_node else ["PENDING"]
            constraint = build_constraint_expr(
                spec.features,
                spec.exclude_features,
                enforce_nvlink=spec.enforce_nvlink,
            )
            stdout_path = (spec.output_path or f"{self.log_dir}/rexp-slurm-%j.out").replace("%j", job_id)
            eff_user = spec.user if (spec.user and spec.user != "local-admin") else (resolve_local_os_user() or "researcher")
            record = {
                "jobId": job_id,
                "name": spec.name,
                "user": eff_user,
                "account": "lab",
                "partition": spec.partition or "zone-a",
                "qos": "normal",
                "state": state,
                "slurmStates": slurm_states,
                "stateReason": "" if matched_node else "Resources",
                "stateDescription": "",
                "nodes": matched_node or "",
                "nodeList": [matched_node] if matched_node else [],
                "requiredNodes": ",".join(spec.nodelist),
                "excludedNodes": ",".join(spec.exclude_nodes),
                "batchHost": matched_node,
                "features": constraint,
                "featureList": list(spec.features),
                "requiredFeatures": list(spec.features),
                "excludedFeatures": list(spec.exclude_features),
                "cpus": spec.cpus,
                "memoryMb": spec.mem_mb,
                "timeLimitMin": _time_limit_to_sleep_seconds(spec.time_limit) // 60 if spec.time_limit else 240,
                "gpuCount": spec.gpu_count,
                "gpuType": spec.gpu_type,
                "allocatedGpuIndices": allocated_indices,
                "allocatedGpuIndicesByNode": {matched_node: allocated_indices} if (matched_node and allocated_indices) else {},
                "submitTime": now,
                "eligibleTime": now,
                "startTime": now if matched_node else None,
                "endTime": None,
                "command": spec.command or "sleep 14400",
                "submitLine": " ".join(argv),
                "workdir": spec.workdir or "/tmp",
                "stdout": stdout_path,
                "stderr": spec.error_path.replace("%j", job_id) if spec.error_path else None,
                "comment": format_rexp_comment(
                    spec.job_kind,
                    spec.project,
                    container=(extract_container_spec(spec) is not None),
                ),
                "project": spec.project,
                "container": (extract_container_spec(spec).to_dict() if extract_container_spec(spec) is not None else None),
                "exitCode": None,
            }
            self._jobs[job_id] = record
            self._logs[job_id] = f"[mock-slurm] started job {job_id} ({spec.name}) on {matched_node or 'queue'}\n"
            details: dict[str, Any] = {
                "argv": argv,
                "spec": _redacted_spec_dict(spec),
                "assignedNode": matched_node,
                "stdout": stdout_path,
                "stderr": record["stderr"],
            }
            extra_top: dict[str, Any] = {}
            if spec.job_kind == "interactive":
                session_info = build_interactive_session_info(
                    job_id,
                    node=matched_node,
                    workdir=record["workdir"],
                    user=spec.user,
                    time_limit=spec.time_limit,
                )
                details["interactive"] = session_info
                extra_top.update(session_info)
            return ok_envelope(
                job_id=job_id,
                state=state,
                message=f"Submitted mock Slurm {spec.job_kind} job {job_id}",
                next_action="GET /api/plugins/jobs/list",
                details=details,
                **extra_top,
            )

    def create_interactive(self, spec: SubmitJobSpec) -> dict[str, Any]:
        spec.job_kind = "interactive"
        return self.submit_job(spec)

    def update_job(
        self,
        job_id: str,
        *,
        nodelist: Sequence[str] | None = None,
        exclude_nodes: Sequence[str] | None = None,
        partition: str | None = None,
        time_limit: str | None = None,
        comment: str | None = None,
        user: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del user, detail
        clean_id = validate_job_id(job_id)
        argv = build_update_job_argv(
            clean_id,
            nodelist=nodelist,
            exclude_nodes=exclude_nodes,
            partition=partition,
            time_limit=time_limit,
            comment=comment,
        )
        updated: dict[str, Any] = {}
        with self._lock:
            job = self._jobs.get(clean_id)
            if job is None:
                raise KeyError(f"Job not found: {clean_id}")
            if nodelist is not None:
                clean_nl = validate_node_list(nodelist, label="nodelist")
                job["requiredNodes"] = ",".join(clean_nl)
                updated["nodelist"] = clean_nl
            if exclude_nodes is not None:
                clean_ex = validate_node_list(exclude_nodes, label="exclude_nodes")
                job["excludedNodes"] = ",".join(clean_ex)
                updated["excludeNodes"] = clean_ex
            if partition is not None:
                clean_part = validate_slurm_ident(partition, label="partition")
                job["partition"] = clean_part
                updated["partition"] = clean_part
            if time_limit is not None:
                clean_tl = validate_time_limit(time_limit)
                if clean_tl is None:
                    raise ValueError("time_limit must be a valid Slurm duration string")
                job["timeLimitMin"] = _time_limit_to_sleep_seconds(clean_tl) // 60
                updated["timeLimit"] = clean_tl
            if comment is not None:
                clean_comment = validate_job_comment(comment)
                job["comment"] = clean_comment
                updated["comment"] = clean_comment
            state = str(job.get("state") or "queued")
        return ok_envelope(
            job_id=clean_id,
            state=state,
            message=f"Updated mock Slurm job {clean_id}",
            details={"argv": argv, "updated": updated},
        )

    def cancel_job(
        self,
        job_id: str,
        *,
        user: str | None = None,
        detail: Mapping[str, Any] | None = None,
        only_if_pending: bool = False,
    ) -> dict[str, Any]:
        del user, detail
        clean_id = validate_job_id(job_id)
        with self._lock:
            job = self._jobs.get(clean_id)
            if job is None:
                if only_if_pending:
                    raise JobNotPendingError(f"Mock Slurm job {clean_id} is not active in pending queue")
                raise KeyError(f"Job not found: {clean_id}")
            if only_if_pending and not is_strictly_pending_slurm_job(job):
                raise JobNotPendingError(
                    f"Mock Slurm job {clean_id} is not strictly PENDING (state={job.get('state')})"
                )
            self._jobs.pop(clean_id, None)
            node_name = job.get("batchHost") or job.get("nodes")
            if node_name and node_name in self._nodes and job.get("allocatedGpuIndices"):
                n = self._nodes[node_name]
                released = set(int(i) for i in job["allocatedGpuIndices"])
                n["allocatedGpuIndices"] = [i for i in n["allocatedGpuIndices"] if i not in released]
                self._recompute_node_capacity_locked(n)
            job["state"] = "cancelled"
            job["slurmStates"] = ["CANCELLED"]
            job["endTime"] = int(time.time())
            self._history.insert(0, job)
            return ok_envelope(
                job_id=clean_id,
                state="cancelled",
                message=f"Cancelled mock Slurm job {clean_id}",
            )

    def drain_gpu(self, node: str, gpu_index: int, reason: str) -> dict[str, Any]:
        argv = build_drain_gpu_argv(node, gpu_index, reason)
        with self._lock:
            n = self._nodes.get(node)
            if n is None:
                raise KeyError(f"Slurm node not found: {node}")
            gpus_total = int(n.get("gpusTotal") or 0)
            if not (0 <= gpu_index < gpus_total):
                raise ValueError(f"GPU index {gpu_index} out of range for {node} (gpusTotal={gpus_total})")
            drained = [d for d in n["drainedGpus"] if int(d["index"]) != gpu_index]
            gpu_type = _gpu_type_for_index(n["gpuTypes"], gpu_index)
            drained.append(
                {
                    "index": gpu_index,
                    "tresName": f"gres/gpu:{gpu_type}",
                    "gpuType": gpu_type,
                    "reason": reason,
                    "uuid": "",
                }
            )
            n["drainedGpus"] = drained
            if "DEGRADED" not in n["state"]:
                n["state"].append("DEGRADED")
            self._recompute_node_capacity_locked(n)
            return ok_envelope(
                message=f"Drained GPU {gpu_index} on {node}",
                details={"node": node, "gpuIndex": gpu_index, "reason": reason, "argv": argv},
            )

    def resume_gpu(
        self,
        node: str,
        gpu_index: int,
        *,
        expected_reason_prefix: str | None = None,
    ) -> dict[str, Any]:
        argv = build_resume_gpu_argv(node, gpu_index)
        with self._lock:
            n = self._nodes.get(node)
            if n is None:
                raise KeyError(f"Slurm node not found: {node}")
            gpus_total = int(n.get("gpusTotal") or 0)
            if not (0 <= gpu_index < gpus_total):
                raise ValueError(f"GPU index {gpu_index} out of range for {node} (gpusTotal={gpus_total})")
            if expected_reason_prefix is not None and str(expected_reason_prefix).strip() != "":
                exp_prefix = str(expected_reason_prefix).strip()
                drained_entry = next(
                    (d for d in n["drainedGpus"] if int(d["index"]) == gpu_index),
                    None,
                )
                if drained_entry is None:
                    return {
                        "ok": False,
                        "skipped": True,
                        "node": node,
                        "gpuIndex": gpu_index,
                        "reason": "",
                        "expectedReasonPrefix": exp_prefix,
                        "message": f"Skipped resuming GPU {gpu_index} on {node}: GPU is not currently drained",
                    }
                live_reason = str(drained_entry.get("reason") or "").strip()
                lower_reason = live_reason.lower()
                if (
                    lower_reason.startswith("hardware_fault:")
                    or lower_reason.startswith("manual_exclude:")
                    or not live_reason.startswith(exp_prefix)
                ):
                    return {
                        "ok": False,
                        "skipped": True,
                        "node": node,
                        "gpuIndex": gpu_index,
                        "reason": live_reason,
                        "expectedReasonPrefix": exp_prefix,
                        "message": (
                            f"Refused to resume GPU {gpu_index} on {node}: live drain reason "
                            f"{live_reason!r} does not safely match expected prefix {exp_prefix!r}"
                        ),
                    }
            n["drainedGpus"] = [d for d in n["drainedGpus"] if int(d["index"]) != gpu_index]
            if not n["drainedGpus"] and "DEGRADED" in n["state"]:
                n["state"].remove("DEGRADED")
            self._recompute_node_capacity_locked(n)
            return ok_envelope(
                message=f"Resumed GPU {gpu_index} on {node}",
                details={"node": node, "gpuIndex": gpu_index, "argv": argv},
            )
