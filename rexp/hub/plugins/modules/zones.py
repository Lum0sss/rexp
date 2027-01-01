"""Module 8: Zone Shared Storage Disclosure & Management (multi-level read-only browsing, disk usage, admin config).

Exposes:
- `GET /api/plugins/zones/storage[?zone=<id>&subpath=<rel>&refresh=1]` (`viewer+`): inspect each Zone's
  auto-mounted shared folder (default `/mnt/zone-shared`), live mount health (`mountpoint -q` /
  `os.path.ismount`), disk usage (`shutil.disk_usage` / `df -B1 -P`), cached multi-level read-only
  directory listing, config metadata, and `HF_HUB_OFFLINE=1` guidance.
- `PUT /api/plugins/zones/storage/:zone` (`admin`): update and persist a Zone's shared storage config.
- `DELETE /api/plugins/zones/storage/:zone` (`admin`): remove custom override for a Zone and persist.
- `POST /api/plugins/zones/storage/:zone/refresh` (`viewer+`): clear cache and re-probe a Zone (or `all`).
"""
from __future__ import annotations

import base64
import copy
import logging
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from typing import Any, Mapping

from rexp.hub.kernel.contracts import parse_strict_bool
from rexp.hub.kernel.host import RouteError

_LOG = logging.getLogger("rexp.hub.modules.zones")

DEFAULT_ZONE_MOUNT_PATH = "/mnt/zone-shared"
DEFAULT_CACHE_TTL_S = 30.0
DEFAULT_MAX_ENTRIES = 100
_MAX_ALLOWED_ENTRIES = 500
_MAX_CACHE_KEYS = 256
_PROBE_TIMEOUT_S = 8.0
_MAX_MOUNT_PATH_LEN = 512
_MAX_SUBPATH_LEN = 1024
_MAX_SUBPATH_DEPTH = 32
_MAX_NOTE_LEN = 200

_ZONE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ADMIN_ZONE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SLURM_ZONE_FEATURE_RE = re.compile(r"^zone-[a-z0-9][a-z0-9_-]{0,31}$")
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_MARKER_PREFIX_RE = re.compile(r"^[A-Za-z0-9_]+$")
_CLOUD_PROVIDER_IDS = frozenset({"autodl", "scnet", "mornai"})


def is_cloud_zone_id(zone_id: Any) -> bool:
    """Return True if `zone_id` belongs to the ephemeral cloud zone taxonomy (no LAN shared NFS)."""
    z = str(zone_id or "").strip().lower()
    return (
        z == "cloud"
        or z == "zone-cloud"
        or z.startswith("cloud-")
        or z.startswith("zone-cloud-")
    )


def is_cloud_node(node: Mapping[str, Any]) -> bool:
    """Return True if a store or scheduler node represents an ephemeral cloud instance/container."""
    if is_cloud_zone_id(node.get("zone")):
        return True
    if str(node.get("provider") or "").strip().lower() in _CLOUD_PROVIDER_IDS:
        return True
    for raw in (*(node.get("features") or ()), *(node.get("tags") or ()), *(node.get("partitions") or ())):
        tok = str(raw or "").strip().rstrip("*").lower()
        if tok == "cloud" or tok == "slurm-attached" or is_cloud_zone_id(tok):
            return True
    return False

_FORBIDDEN_EXACT_POSIX_PATHS: tuple[str, ...] = ("/", "/home")
_FORBIDDEN_POSIX_ROOTS: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/usr",
    "/var",
    "/var/lib",
    "/run",
)


def _has_control_or_bidi(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            cp < 0x20
            or cp == 0x7F
            or (0x80 <= cp <= 0x9F)
            or cp in (0x200E, 0x200F, 0x061C)
            or (0x202A <= cp <= 0x202E)
            or (0x2066 <= cp <= 0x2069)
        ):
            return True
    return False


def _check_forbidden_posix_path(normalized: str, raw: Any) -> None:
    if normalized in _FORBIDDEN_EXACT_POSIX_PATHS:
        raise ValueError(f"Mount path {normalized!r} is not allowed: {raw!r}")
    for forbidden in _FORBIDDEN_POSIX_ROOTS:
        if normalized == forbidden or normalized.startswith(forbidden + "/"):
            raise ValueError(f"Mount path under forbidden system root {forbidden!r} is not allowed: {raw!r}")
    parts = PurePosixPath(normalized).parts
    if ".ssh" in parts:
        raise ValueError(f"Mount path must not target '.ssh': {raw!r}")


def validate_zone_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text or not _ZONE_ID_RE.fullmatch(text):
        raise ValueError(f"Invalid zone identifier: {raw!r}")
    return text


def validate_admin_zone_id(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Invalid zone identifier: {raw!r}")
    text = raw.strip()
    if not text or text == "all" or not _ADMIN_ZONE_ID_RE.fullmatch(text):
        raise ValueError(
            f"Invalid zone identifier (must match ^[a-z0-9][a-z0-9_-]{{0,31}}$ and not be 'all'): {raw!r}"
        )
    return text


def validate_probe_node(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("probeNode must be a string or null")
    clean = raw.strip()
    if not clean:
        return None
    if ".." in clean or not _NODE_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid probeNode identifier: {raw!r}")
    return clean


def validate_zone_note(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("note must be a string")
    if _has_control_or_bidi(raw) or not raw.isprintable():
        raise ValueError("note must contain only printable characters without control or bidi characters")
    clean = raw.strip()
    if len(clean) > _MAX_NOTE_LEN:
        raise ValueError(f"note must be at most {_MAX_NOTE_LEN} characters")
    return clean


def validate_mount_path(
    raw: Any,
    *,
    require_posix: bool = False,
    forbid_system_roots: bool = True,
) -> str:
    if raw is None:
        raise ValueError("Mount path must be non-empty")
    if isinstance(raw, os.PathLike) and not require_posix:
        text = os.fspath(raw)
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError("Mount path must be a string")
    text = text.strip()
    if not text:
        raise ValueError("Mount path must be non-empty")
    if len(text) > _MAX_MOUNT_PATH_LEN:
        raise ValueError(f"Mount path exceeds maximum length ({_MAX_MOUNT_PATH_LEN})")
    if "\x00" in text or _has_control_or_bidi(text):
        raise ValueError(f"Mount path contains invalid control or bidi characters: {raw!r}")
    if require_posix:
        if "\\" in text or not text.startswith("/"):
            raise ValueError(f"Remote mount path must be a clean absolute POSIX path: {raw!r}")
        raw_segments = text.split("/")
        if ".." in raw_segments:
            raise ValueError(f"Mount path must not contain '..': {raw!r}")
        normalized = posixpath.normpath(text)
        if normalized.startswith("//"):
            normalized = "/" + normalized.lstrip("/")
        parts = PurePosixPath(normalized).parts
        if ".." in parts:
            raise ValueError(f"Mount path must not contain '..': {raw!r}")
        if forbid_system_roots:
            _check_forbidden_posix_path(normalized, raw)
        return normalized
    p = Path(text)
    if ".." in p.parts:
        raise ValueError(f"Mount path must not contain '..': {raw!r}")
    if forbid_system_roots:
        if any(part.lower() == ".ssh" for part in p.parts):
            raise ValueError(f"Mount path must not target '.ssh': {raw!r}")
        if text.startswith("/") and "\\" not in text:
            normalized = posixpath.normpath(text)
            if normalized.startswith("//"):
                normalized = "/" + normalized.lstrip("/")
            _check_forbidden_posix_path(normalized, raw)
    if not p.is_absolute():
        raise ValueError(f"Mount path must be absolute: {raw!r}")
    return text


def validate_subpath(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("subpath must be a string")
    if raw == "":
        return ""
    if len(raw) > _MAX_SUBPATH_LEN:
        raise ValueError(f"subpath exceeds maximum length ({_MAX_SUBPATH_LEN})")
    if "\x00" in raw or _has_control_or_bidi(raw):
        raise ValueError(f"subpath contains invalid control or bidi characters: {raw!r}")
    if "\\" in raw:
        raise ValueError(f"subpath must use POSIX '/' separators without backslashes: {raw!r}")
    if raw.startswith("/"):
        raise ValueError(f"subpath must be relative without leading '/': {raw!r}")
    if "//" in raw:
        raise ValueError(f"subpath must not contain empty path segments: {raw!r}")
    trimmed = raw[:-1] if raw.endswith("/") else raw
    if not trimmed:
        raise ValueError(f"Invalid subpath: {raw!r}")
    segments = trimmed.split("/")
    if len(segments) > _MAX_SUBPATH_DEPTH:
        raise ValueError(f"subpath depth exceeds limit ({_MAX_SUBPATH_DEPTH})")
    for seg in segments:
        if not seg or seg in (".", "..") or seg.startswith("."):
            raise ValueError(f"subpath contains forbidden segment {seg!r}")
    return "/".join(segments)


def _sort_entries(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    order = {"dir": 0, "symlink": 1, "file": 2, "other": 3}
    return sorted(
        entries,
        key=lambda item: (order.get(item.get("kind", "other"), 3), item.get("name", "").lower(), item.get("name", "")),
    )


def _build_inode_usage(total_inodes: int, used_inodes: int, avail_inodes: int) -> dict[str, int | float] | None:
    total_i = int(total_inodes)
    if total_i <= 0:
        return None
    used_i = max(0, int(used_inodes))
    avail_i = max(0, int(avail_inodes))
    used_pct = round(used_i * 100.0 / total_i, 2)
    return {
        "totalInodes": total_i,
        "usedInodes": used_i,
        "availInodes": avail_i,
        "usedPct": used_pct,
    }


_INODE_EXHAUSTED_MAX_AVAIL = 10_000


def _is_inode_exhausted(
    inode_usage: Mapping[str, Any] | None,
    *,
    read_only: bool = False,
) -> bool:
    if read_only:
        return False
    if not isinstance(inode_usage, Mapping):
        return False
    total_i = int(inode_usage.get("totalInodes") or 0)
    if total_i <= 0:
        return False
    avail_i = int(inode_usage.get("availInodes") or 0)
    used_pct = float(inode_usage.get("usedPct") or 0.0)
    if avail_i <= 0:
        return True
    return used_pct >= 99.5 and avail_i < _INODE_EXHAUSTED_MAX_AVAIL


def _inode_exhausted_warning(
    inode_usage: Mapping[str, Any] | None,
    *,
    read_only: bool = False,
) -> str:
    if not _is_inode_exhausted(inode_usage, read_only=read_only) or not isinstance(inode_usage, Mapping):
        return ""
    avail_i = int(inode_usage.get("availInodes") or 0)
    used_pct = float(inode_usage.get("usedPct") or 0.0)
    pct_text = f"{int(round(used_pct))}%" if abs(used_pct - round(used_pct)) < 1e-6 else f"{used_pct:.2f}%"
    return f"Inode quota exhausted ({pct_text} used, {avail_i} free inodes); writes will fail with ENOSPC"


_PROC_NFSD_EXPORTS_PATH = "/proc/fs/nfsd/exports"
_ETC_EXPORTS_PATH = "/etc/exports"
_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")


def _parse_nfs_export_paths(exports_file: str) -> list[str]:
    """Safely parse exported directory paths from `/proc/fs/nfsd/exports` or `/etc/exports`."""
    try:
        with open(exports_file, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return []
    paths: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith('"'):
            end_q = line.find('"', 1)
            if end_q <= 1:
                continue
            token = line[1:end_q]
        else:
            parts = line.split()
            if not parts:
                continue
            token = parts[0]
        unescaped = _OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), token).strip()
        if not unescaped or not (os.path.isabs(unescaped) or unescaped.startswith("/")):
            continue
        norm = os.path.normpath(unescaped)
        if norm and norm.rstrip("/\\") != "":
            paths.append(norm)
            try:
                resolved = os.path.realpath(unescaped)
                resolved_norm = os.path.normpath(resolved)
                if resolved_norm and resolved_norm.rstrip("/\\") != "" and resolved_norm != norm:
                    paths.append(resolved_norm)
            except OSError:
                pass
    return paths


def _is_active_nfs_export(
    clean_path: str,
    root_real: str,
    *,
    proc_exports_path: str | None = None,
    etc_exports_path: str | None = None,
) -> bool:
    """Return True if `clean_path` or `root_real` (or a non-root parent) is exported via local NFS."""
    candidates: set[str] = set()
    for raw in (clean_path, root_real):
        if raw:
            norm = os.path.normpath(raw)
            if norm and norm.rstrip("/\\") != "":
                candidates.add(norm)
    if not candidates:
        return False

    proc_path = _PROC_NFSD_EXPORTS_PATH if proc_exports_path is None else proc_exports_path
    etc_path = _ETC_EXPORTS_PATH if etc_exports_path is None else etc_exports_path
    for exports_file in (proc_path, etc_path):
        if not exports_file:
            continue
        for exp in _parse_nfs_export_paths(exports_file):
            exp_prefix = exp.rstrip("/") + "/"
            exp_win_prefix = exp.rstrip("\\") + "\\"
            for cand in candidates:
                if cand == exp or cand.startswith(exp_prefix) or cand.startswith(exp_win_prefix):
                    return True
    return False


def _probe_local_mount(
    mount_path: str,
    *,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    subpath: str = "",
) -> dict[str, Any]:
    checked_at = int(time.time() * 1000)
    try:
        clean_path = validate_mount_path(mount_path, require_posix=False, forbid_system_roots=True)
        clean_subpath = validate_subpath(subpath)
    except ValueError as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "invalid_path",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": "",
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    is_mount = False
    check_method = "os.path.ismount"
    try:
        is_mount = bool(os.path.ismount(clean_path))
    except OSError:
        is_mount = False

    if os.name == "posix":
        mp_bin = shutil.which("mountpoint")
        if mp_bin:
            check_method = "mountpoint"
            try:
                proc = subprocess.run(
                    [mp_bin, "-q", "--", clean_path],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    shell=False,
                    check=False,
                )
                is_mount = is_mount or (proc.returncode == 0)
            except (OSError, subprocess.SubprocessError):
                check_method = "os.path.ismount"

    try:
        root_exists = os.path.isdir(clean_path)
    except OSError as exc:
        return {
            "exists": False,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    if not root_exists:
        return {
            "exists": False,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "unmounted",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": "",
        }

    # Validate resolved canonical root BEFORE disk usage or listing (blocks symlinks to /etc, /root/.ssh, etc.)
    root_real = os.path.realpath(clean_path)
    try:
        validate_mount_path(root_real, require_posix=(os.name == "posix"), forbid_system_roots=True)
    except ValueError as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "invalid_realroot",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": f"Resolved mount path is forbidden: {exc}",
        }

    if not is_mount and _is_active_nfs_export(clean_path, root_real):
        is_mount = True
        check_method = "nfs_export"

    disk_usage: dict[str, int] | None = None
    try:
        du = shutil.disk_usage(root_real)
        disk_usage = {
            "totalBytes": int(du.total),
            "usedBytes": int(du.used),
            "availBytes": int(du.free),
        }
    except OSError:
        disk_usage = None

    inode_usage: dict[str, int | float] | None = None
    read_only = False
    if hasattr(os, "statvfs"):
        try:
            st = os.statvfs(root_real)
            st_rdonly = int(getattr(os, "ST_RDONLY", 1))
            if hasattr(st, "f_flag") and (int(st.f_flag) & st_rdonly):
                read_only = True
            total_i = int(st.f_files)
            if total_i > 0:
                free_i = int(st.f_ffree)
                avail_i = int(st.f_favail)
                used_i = max(0, total_i - free_i)
                inode_usage = _build_inode_usage(total_i, used_i, avail_i)
        except OSError:
            inode_usage = None
    inode_exhausted = _is_inode_exhausted(inode_usage, read_only=read_only)
    inode_warning = _inode_exhausted_warning(inode_usage, read_only=read_only)

    target_real = root_real
    if clean_subpath:
        target_candidate = os.path.join(root_real, *clean_subpath.split("/"))
        target_real = os.path.realpath(target_candidate)
        try:
            within_root = os.path.commonpath([root_real, target_real]) == root_real
        except ValueError:
            within_root = False
        if within_root:
            rel_parts = Path(os.path.relpath(target_real, root_real)).parts
            if any(part.startswith(".") and part != "." for part in rel_parts):
                within_root = False
        if not within_root:
            return {
                "exists": False,
                "mounted": is_mount,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": disk_usage,
                "inodeUsage": inode_usage,
                "readOnly": read_only,
                "inodeExhausted": inode_exhausted,
                "warning": inode_warning,
                "checkedAt": checked_at,
                "error": "Subpath resolves outside zone mount path or into a hidden directory",
                "subpathEscaped": True,
            }
        try:
            target_exists = os.path.isdir(target_real)
        except OSError as exc:
            return {
                "exists": False,
                "mounted": is_mount,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": disk_usage,
                "inodeUsage": inode_usage,
                "readOnly": read_only,
                "inodeExhausted": inode_exhausted,
                "warning": inode_warning,
                "checkedAt": checked_at,
                "error": str(exc),
            }
        if not target_exists:
            return {
                "exists": False,
                "mounted": is_mount,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": disk_usage,
                "inodeUsage": inode_usage,
                "readOnly": read_only,
                "inodeExhausted": inode_exhausted,
                "warning": inode_warning,
                "checkedAt": checked_at,
                "error": f"Subpath not found or not a directory: {clean_subpath}",
            }

    entries: list[dict[str, str]] = []
    try:
        with os.scandir(target_real) as it:
            for entry in it:
                name = entry.name
                if not name or name.startswith("."):
                    continue
                try:
                    if entry.is_symlink():
                        kind = "symlink"
                    elif entry.is_dir(follow_symlinks=False):
                        kind = "dir"
                    elif entry.is_file(follow_symlinks=False):
                        kind = "file"
                    else:
                        kind = "other"
                except OSError:
                    kind = "other"
                entries.append({"name": name, "kind": kind})
    except OSError as exc:
        return {
            "exists": True,
            "mounted": is_mount,
            "mountCheckMethod": check_method,
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": disk_usage,
            "inodeUsage": inode_usage,
            "readOnly": read_only,
            "inodeExhausted": inode_exhausted,
            "warning": inode_warning,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    sorted_entries = _sort_entries(entries)
    total_count = len(sorted_entries)
    truncated = total_count > max_entries
    visible = sorted_entries[:max_entries]
    health = "healthy" if is_mount else "directory_only"
    return {
        "exists": True,
        "mounted": is_mount,
        "mountCheckMethod": check_method,
        "health": health,
        "entries": visible,
        "entryCount": total_count,
        "truncated": truncated,
        "subpath": clean_subpath,
        "diskUsage": disk_usage,
        "inodeUsage": inode_usage,
        "readOnly": read_only,
        "inodeExhausted": inode_exhausted,
        "warning": inode_warning,
        "checkedAt": checked_at,
        "error": "",
    }


def _parse_ls_f_line(line: str) -> dict[str, str] | None:
    text = line.rstrip("\r\n")
    if not text or text.startswith("."):
        return None
    if text.endswith("/"):
        name = text[:-1]
        kind = "dir"
    elif text.endswith("@"):
        name = text[:-1]
        kind = "symlink"
    elif text.endswith("*"):
        name = text[:-1]
        kind = "file"
    elif text[-1] in ("|", "=", ">"):
        name = text[:-1]
        kind = "other"
    else:
        name = text
        kind = "file"
    if not name or "/" in name:
        return None
    return {"name": name, "kind": kind}


def _remote_forbidden_root_case_pattern() -> str:
    patterns = list(_FORBIDDEN_EXACT_POSIX_PATHS)
    for root in _FORBIDDEN_POSIX_ROOTS:
        patterns.append(root)
        patterns.append(f"{root}/*")
    patterns.extend(["*/.ssh", "*/.ssh/*"])
    return "|".join(patterns)


def _build_remote_probe_command(
    mount_path: str,
    *,
    max_entries: int,
    subpath: str = "",
    marker_prefix: str | None = None,
) -> str:
    pfx = marker_prefix if marker_prefix else f"REXP_ZM_{secrets.token_hex(6)}_"
    if not _MARKER_PREFIX_RE.fullmatch(pfx):
        raise ValueError(f"Invalid marker_prefix: {pfx!r}")
    quoted_root = shlex.quote(mount_path)
    limit = max(1, int(max_entries))
    forbidden_pat = _remote_forbidden_root_case_pattern()
    df_dot_cmd = (
        "df -B1 -P -- . 2>/dev/null | awk '"
        "NR==2 {for (i=4; i<=NF; i++) "
        "if ($i ~ /^([0-9]+%|-)$/ && $(i-3) ~ /^[0-9]+$/ && $(i-2) ~ /^[0-9]+$/ && $(i-1) ~ /^[0-9]+$/) "
        f'{{printf "{pfx}DF=%s %s %s\\n", $(i-3), $(i-2), $(i-1); exit}}}}\''
    )
    df_inodes_dot_cmd = (
        "df -i -P -- . 2>/dev/null | awk '"
        "NR==2 {for (i=4; i<=NF; i++) "
        "if ($i ~ /^([0-9]+%|-)$/ && $(i-3) ~ /^[0-9]+$/ && $(i-2) ~ /^[0-9]+$/ && $(i-1) ~ /^[0-9]+$/) "
        f'{{printf "{pfx}INODES=%s %s %s\\n", $(i-3), $(i-2), $(i-1); exit}}}}\''
    )
    df_rp_cmd = (
        "df -B1 -P -- \"$rp/\" 2>/dev/null | awk '"
        "NR==2 {for (i=4; i<=NF; i++) "
        "if ($i ~ /^([0-9]+%|-)$/ && $(i-3) ~ /^[0-9]+$/ && $(i-2) ~ /^[0-9]+$/ && $(i-1) ~ /^[0-9]+$/) "
        f'{{printf "{pfx}DF=%s %s %s\\n", $(i-3), $(i-2), $(i-1); exit}}}}\''
    )
    df_inodes_rp_cmd = (
        "df -i -P -- \"$rp/\" 2>/dev/null | awk '"
        "NR==2 {for (i=4; i<=NF; i++) "
        "if ($i ~ /^([0-9]+%|-)$/ && $(i-3) ~ /^[0-9]+$/ && $(i-2) ~ /^[0-9]+$/ && $(i-1) ~ /^[0-9]+$/) "
        f'{{printf "{pfx}INODES=%s %s %s\\n", $(i-3), $(i-2), $(i-1); exit}}}}\''
    )
    ro_check_cmd = (
        "ro_opts=''; "
        "if command -v findmnt >/dev/null 2>&1; then "
        "  ro_opts=$(findmnt -n -o OPTIONS -T \"$rp\" 2>/dev/null | head -n 1 || true); "
        "fi; "
        "if [ -z \"$ro_opts\" ] && [ -r /proc/mounts ]; then "
        "  ro_opts=$(awk -v p=\"$rp\" '"
        "{mp=$2; gsub(/\\\\040/, \" \", mp); "
        "if (p == mp || (mp == \"/\" ? 1 : index(p, mp \"/\") == 1)) "
        "{if (length(mp) >= best_len) {best_len=length(mp); best_opts=$4}}} "
        "END {print best_opts}' /proc/mounts 2>/dev/null || true); "
        "fi; "
        f"case \",$ro_opts,\" in *,ro,*) echo '{pfx}READONLY=1' ;; *) echo '{pfx}READONLY=0' ;; esac"
    )
    ls_dot_cmd = (
        f"ls -1F -- . 2>/dev/null | awk -v lim={limit} "
        f'\'{{if ($0 != "" && substr($0,1,1) != ".") {{n++; if (n <= lim) print}}}} END {{printf "{pfx}TOTAL=%d\\n", n+0}}\''
    )

    if not subpath:
        return (
            f"p={quoted_root}; "
            "if command -v mountpoint >/dev/null 2>&1; then "
            f"  if mountpoint -q -- \"$p\" 2>/dev/null; then echo '{pfx}MOUNTED=1'; else echo '{pfx}MOUNTED=0'; fi; "
            f"else echo '{pfx}MOUNTED=UNKNOWN'; fi; "
            "if [ -d \"$p\" ]; then "
            f"  echo '{pfx}EXISTS=1'; "
            "  ( "
            f"    cd -P -- \"$p\" 2>/dev/null || {{ echo '{pfx}FORBIDDEN_ROOT=1'; exit 0; }}; "
            "    rp=$(pwd -P); "
            f"    printf '%s%s\\n' '{pfx}REALROOT=' \"$rp\"; "
            f"    case \"$rp\" in {forbidden_pat}) echo '{pfx}FORBIDDEN_ROOT=1'; exit 0 ;; esac; "
            f"    {df_dot_cmd}; "
            f"    {df_inodes_dot_cmd}; "
            f"    {ro_check_cmd}; "
            f"    {ls_dot_cmd}; "
            "  ); "
            f"else echo '{pfx}EXISTS=0'; fi"
        )

    target_posix = str(PurePosixPath(mount_path) / subpath)
    quoted_target = shlex.quote(target_posix)
    return (
        f"p={quoted_root}; t={quoted_target}; "
        "if command -v mountpoint >/dev/null 2>&1; then "
        f"  if mountpoint -q -- \"$p\" 2>/dev/null; then echo '{pfx}MOUNTED=1'; else echo '{pfx}MOUNTED=0'; fi; "
        f"else echo '{pfx}MOUNTED=UNKNOWN'; fi; "
        "if [ -d \"$p\" ]; then "
        f"  echo '{pfx}EXISTS=1'; "
        "  rp=$(cd -P -- \"$p\" 2>/dev/null && pwd -P); "
        "  if [ -n \"$rp\" ]; then "
        f"    printf '%s%s\\n' '{pfx}REALROOT=' \"$rp\"; "
        "    case \"$rp\" in "
        f"      {forbidden_pat}) echo '{pfx}FORBIDDEN_ROOT=1'; ;; "
        "      *) "
        f"        {df_rp_cmd}; "
        f"        {df_inodes_rp_cmd}; "
        f"        {ro_check_cmd}; "
        "        if [ -d \"$t\" ]; then "
        "          ( "
        f"            cd -P -- \"$t\" 2>/dev/null || {{ echo '{pfx}SUBPATH_EXISTS=0'; exit 0; }}; "
        "            rt=$(pwd -P); "
        f"            printf '%s%s\\n' '{pfx}REALTARGET=' \"$rt\"; "
        "            case \"$rt\" in "
        "              \"$rp\") "
        f"                echo '{pfx}SUBPATH_EXISTS=1'; "
        f"                {ls_dot_cmd}; ;; "
        "              \"$rp\"/*) "
        "                rel=\"${rt#\"$rp\"/}\"; "
        "                case \"/$rel\" in "
        f"                  */.*) echo '{pfx}SUBPATH_ESCAPE=1'; ;; "
        "                  *) "
        f"                    echo '{pfx}SUBPATH_EXISTS=1'; "
        f"                    {ls_dot_cmd}; ;; "
        "                esac; ;; "
        f"              *) echo '{pfx}SUBPATH_ESCAPE=1'; ;; "
        "            esac; "
        "          ); "
        f"        else echo '{pfx}SUBPATH_EXISTS=0'; fi; ;; "
        "    esac; "
        f"  else echo '{pfx}FORBIDDEN_ROOT=1'; fi; "
        f"else echo '{pfx}EXISTS=0'; fi"
    )


def _wrap_windows_wsl_probe_command(posix_cmd: str) -> str:
    """Wrap a POSIX probe script for Windows SSH targets (cmd.exe -> WSL2) without shell/GBK corruption."""
    b64 = base64.b64encode(posix_cmd.encode("utf-8")).decode("ascii")
    return f'wsl -- sh -c "printf %s {b64} | base64 -d | sh"'


def _probe_remote_mount(
    ssh_runner: Any,
    ssh_target: Mapping[str, Any],
    mount_path: str,
    *,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    subpath: str = "",
    is_windows: bool = False,
) -> dict[str, Any]:
    checked_at = int(time.time() * 1000)
    try:
        clean_path = validate_mount_path(mount_path, require_posix=True, forbid_system_roots=True)
        clean_subpath = validate_subpath(subpath)
    except ValueError as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:invalid_path",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": "",
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    marker_prefix = f"REXP_ZM_{secrets.token_hex(6)}_"
    posix_cmd = _build_remote_probe_command(
        clean_path,
        max_entries=max_entries,
        subpath=clean_subpath,
        marker_prefix=marker_prefix,
    )
    cmd = _wrap_windows_wsl_probe_command(posix_cmd) if is_windows else posix_cmd
    try:
        res = ssh_runner.exec(ssh_target, cmd, timeout_s=_PROBE_TIMEOUT_S)
    except Exception as exc:
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:wsl_mountpoint" if is_windows else "ssh:mountpoint",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": str(exc),
        }

    stdout = str(res.get("stdout") or "").replace("\x00", "")
    lines = stdout.splitlines()
    mounted_marker: str | None = None
    exists_marker: str | None = None
    realroot_marker: str | None = None
    realtarget_marker: str | None = None
    forbidden_root_marker: str | None = None
    subpath_exists_marker: str | None = None
    subpath_escape_marker: str | None = None
    disk_usage: dict[str, int] | None = None
    inode_usage: dict[str, int | float] | None = None
    readonly_marker: str | None = None
    total_marker: int | None = None
    raw_entries: list[dict[str, str]] = []
    pfx_len = len(marker_prefix)

    for ln in lines:
        if ln.startswith(marker_prefix):
            rest = ln[pfx_len:]
            if rest.startswith("MOUNTED="):
                mounted_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("EXISTS="):
                exists_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("REALROOT="):
                realroot_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("REALTARGET="):
                realtarget_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("FORBIDDEN_ROOT="):
                forbidden_root_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("SUBPATH_EXISTS="):
                subpath_exists_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("SUBPATH_ESCAPE="):
                subpath_escape_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("DF="):
                parts = rest.split("=", 1)[1].strip().split()
                if len(parts) == 3 and all(p.isdigit() for p in parts):
                    disk_usage = {
                        "totalBytes": int(parts[0]),
                        "usedBytes": int(parts[1]),
                        "availBytes": int(parts[2]),
                    }
            elif rest.startswith("INODES="):
                parts = rest.split("=", 1)[1].strip().split()
                if len(parts) == 3 and all(p.isdigit() for p in parts):
                    inode_usage = _build_inode_usage(int(parts[0]), int(parts[1]), int(parts[2]))
            elif rest.startswith("READONLY="):
                readonly_marker = rest.split("=", 1)[1].strip()
            elif rest.startswith("TOTAL="):
                raw_tot = rest.split("=", 1)[1].strip()
                if raw_tot.isdigit():
                    total_marker = int(raw_tot)
            continue
        if (not clean_subpath and exists_marker == "1") or (clean_subpath and subpath_exists_marker == "1"):
            parsed = _parse_ls_f_line(ln)
            if parsed is not None:
                raw_entries.append(parsed)

    if exists_marker is None:
        err_text = (
            str(res.get("stderr") or "").replace("\x00", "").strip()
            or f"Remote mount probe exited with code {res.get('returncode')}"
        )
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": "ssh:wsl_mountpoint" if is_windows else "ssh:mountpoint",
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": err_text[:240],
        }

    exists = exists_marker == "1"
    mounted = mounted_marker == "1"
    check_method = "ssh:mountpoint" if mounted_marker in ("0", "1") else "ssh:test_dir"
    if not exists:
        return {
            "exists": False,
            "mounted": mounted,
            "mountCheckMethod": check_method,
            "health": "unmounted",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": "",
        }

    # Defense-in-depth validation of canonical realroot on remote host
    if forbidden_root_marker == "1":
        return {
            "exists": False,
            "mounted": False,
            "mountCheckMethod": check_method,
            "health": "error",
            "entries": [],
            "entryCount": 0,
            "truncated": False,
            "subpath": clean_subpath,
            "diskUsage": None,
            "checkedAt": checked_at,
            "error": f"Resolved mount path is forbidden: {realroot_marker or clean_path}",
        }
    if realroot_marker is not None:
        try:
            validate_mount_path(realroot_marker, require_posix=True, forbid_system_roots=True)
        except ValueError as exc:
            return {
                "exists": False,
                "mounted": False,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": None,
                "checkedAt": checked_at,
                "error": f"Resolved mount path is forbidden: {exc}",
            }

    read_only = readonly_marker == "1"
    inode_exhausted = _is_inode_exhausted(inode_usage, read_only=read_only)
    inode_warning = _inode_exhausted_warning(inode_usage, read_only=read_only)

    if clean_subpath:
        if realroot_marker and realtarget_marker:
            norm_rr = posixpath.normpath(realroot_marker)
            norm_rt = posixpath.normpath(realtarget_marker)
            if norm_rt != norm_rr and not norm_rt.startswith(norm_rr.rstrip("/") + "/"):
                subpath_escape_marker = "1"
            elif norm_rt != norm_rr:
                rel_t = norm_rt[len(norm_rr.rstrip("/")) + 1 :]
                if any(seg.startswith(".") for seg in rel_t.split("/") if seg):
                    subpath_escape_marker = "1"
        if subpath_escape_marker == "1":
            return {
                "exists": False,
                "mounted": mounted,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": disk_usage,
                "inodeUsage": inode_usage,
                "readOnly": read_only,
                "inodeExhausted": inode_exhausted,
                "warning": inode_warning,
                "checkedAt": checked_at,
                "error": "Subpath resolves outside zone mount path or into a hidden directory",
                "subpathEscaped": True,
            }
        if subpath_exists_marker != "1":
            return {
                "exists": False,
                "mounted": mounted,
                "mountCheckMethod": check_method,
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": clean_subpath,
                "diskUsage": disk_usage,
                "inodeUsage": inode_usage,
                "readOnly": read_only,
                "inodeExhausted": inode_exhausted,
                "warning": inode_warning,
                "checkedAt": checked_at,
                "error": f"Subpath not found or not a directory: {clean_subpath}",
            }

    sorted_entries = _sort_entries(raw_entries)
    total_count = max(total_marker, len(sorted_entries)) if total_marker is not None else len(sorted_entries)
    truncated = total_count > max_entries
    visible = sorted_entries[:max_entries]
    health = "healthy" if mounted else "directory_only"
    return {
        "exists": True,
        "mounted": mounted,
        "mountCheckMethod": check_method,
        "health": health,
        "entries": visible,
        "entryCount": total_count,
        "truncated": truncated,
        "subpath": clean_subpath,
        "diskUsage": disk_usage,
        "inodeUsage": inode_usage,
        "readOnly": read_only,
        "inodeExhausted": inode_exhausted,
        "warning": inode_warning,
        "checkedAt": checked_at,
        "error": "",
    }


def _require_user(req: Mapping[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_admin(req: Mapping[str, Any]) -> Any:
    user = _require_user(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")
    return user


class ZonesModulePlugin:
    id = "zones"
    name = "Zone Shared Storage"
    version = "0.3.0"
    description = "分区共享存储目录多级只读浏览、容量统计与管理员配置管理（挂载点健康检查与离线加载环境变量约定）。"

    def __init__(self) -> None:
        self._cache_lock = threading.Lock()
        self._config_lock = threading.Lock()
        self._cache: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

    def _prune_cache_locked(self, now_mono: float, ttl_s: float) -> None:
        if ttl_s <= 0.0:
            self._cache.clear()
            return
        expired = [k for k, (ts, _val) in self._cache.items() if (now_mono - ts) >= ttl_s]
        for k in expired:
            self._cache.pop(k, None)
        while len(self._cache) > _MAX_CACHE_KEYS:
            self._cache.pop(next(iter(self._cache)), None)

    def _clear_cache(self, zone_id: str | None = None) -> None:
        with self._cache_lock:
            if zone_id is None:
                self._cache.clear()
                return
            stale = [k for k in self._cache if k[0] == zone_id]
            for k in stale:
                self._cache.pop(k, None)

    @staticmethod
    def _save_zones_config(ctx: Any, new_cfg: dict[str, Any]) -> bool:
        registry = getattr(ctx, "registry", None)
        if registry is None:
            return False
        try:
            try:
                registry.set_plugin_config("modules", "zones", new_cfg, persist=True, replace=True)
            except TypeError as exc:
                if "replace" not in str(exc):
                    raise
                registry.set_plugin_config("modules", "zones", new_cfg, persist=True)
            return True
        except RuntimeError as exc:
            _LOG.warning("Refused to persist zones config due to invalid plugin manifest: %s", exc)
            raise RouteError(409, str(exc), code="MANIFEST_INVALID") from exc
        except OSError as exc:
            _LOG.warning("Failed to persist zones config to disk: %s", exc)
            return False

    @staticmethod
    def _record_audit(
        ctx: Any,
        actor: Any,
        *,
        action: str,
        target_node: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        hub_store = ctx.get_hub_store() if hasattr(ctx, "get_hub_store") else None
        if hub_store is not None and hasattr(hub_store, "record_audit"):
            try:
                hub_store.record_audit(
                    actor=str(getattr(actor, "user_id", "admin")),
                    role=str(getattr(actor, "role", "admin")),
                    action=action,
                    target_node=target_node,
                    detail=detail,
                )
            except Exception as exc:
                _LOG.warning("Failed to record audit log for action=%s: %s", action, exc)

    def _read_config(self, ctx: Any) -> dict[str, Any]:
        cfg = dict(ctx.get_plugin_config() or {})
        registry = getattr(ctx, "registry", None)
        manifest = registry.get_manifest() if registry is not None else {}
        if isinstance(manifest, Mapping) and isinstance(manifest.get("zoneStorage"), Mapping):
            fallback = dict(manifest["zoneStorage"])
            if registry is not None and hasattr(registry, "has_explicit_plugin_config"):
                zones_explicit = bool(registry.has_explicit_plugin_config("modules", "zones", "zones"))
            else:
                zones_explicit = ("zones" in cfg and cfg["zones"] is not None)
            if "zones" in fallback and not zones_explicit and not cfg.get("zones"):
                cfg["zones"] = fallback["zones"]
            for key in ("defaultMountPath", "cacheTtlSeconds", "maxEntries"):
                if key in fallback and key not in cfg:
                    cfg[key] = fallback[key]
        return cfg

    def _collect_zone_specs(
        self,
        ctx: Any,
        cfg: Mapping[str, Any],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], str, float, int]:
        default_mount = str(cfg.get("defaultMountPath") or DEFAULT_ZONE_MOUNT_PATH).strip() or DEFAULT_ZONE_MOUNT_PATH
        try:
            cache_ttl_s = max(0.0, float(cfg.get("cacheTtlSeconds", DEFAULT_CACHE_TTL_S)))
        except (TypeError, ValueError):
            cache_ttl_s = DEFAULT_CACHE_TTL_S
        try:
            max_entries = max(1, min(_MAX_ALLOWED_ENTRIES, int(cfg.get("maxEntries", DEFAULT_MAX_ENTRIES))))
        except (TypeError, ValueError):
            max_entries = DEFAULT_MAX_ENTRIES

        nodes_by_zone: dict[str, list[dict[str, Any]]] = {}
        store_nodes_by_id: dict[str, dict[str, Any]] = {}
        raw_nodes = list(ctx.store.list_nodes()) if hasattr(ctx.store, "list_nodes") else list((ctx.store.nodes or {}).values())
        for node in raw_nodes:
            if not isinstance(node, Mapping):
                continue
            nd = dict(node)
            nid = str(nd.get("id") or "").strip()
            if nid:
                store_nodes_by_id[nid] = nd
            sname = str(nd.get("slurmNode") or "").strip()
            if sname:
                store_nodes_by_id.setdefault(sname, nd)
            z = str(nd.get("zone") or "").strip()
            if not z:
                continue
            try:
                z_clean = validate_zone_id(z)
            except ValueError:
                continue
            nodes_by_zone.setdefault(z_clean, []).append(nd)

        specs: dict[str, dict[str, Any]] = {}

        # 1. Explicit zone configurations
        raw_zones = cfg.get("zones")
        if isinstance(raw_zones, Mapping):
            for raw_zid, raw_val in raw_zones.items():
                try:
                    zid = validate_zone_id(raw_zid)
                except ValueError:
                    continue
                if isinstance(raw_val, str):
                    specs[zid] = {
                        "zone": zid,
                        "label": zid,
                        "mountPath": raw_val.strip() or default_mount,
                        "autoMounted": True,
                        "hfOffline": True,
                        "probeNode": None,
                        "note": "",
                        "local": False,
                        "custom": True,
                    }
                elif isinstance(raw_val, Mapping):
                    specs[zid] = {
                        "zone": zid,
                        "label": str(raw_val.get("label") or zid).strip() or zid,
                        "mountPath": str(raw_val.get("mountPath") or raw_val.get("path") or default_mount).strip() or default_mount,
                        "autoMounted": bool(raw_val.get("autoMounted", True)),
                        "hfOffline": bool(raw_val.get("hfOffline", True)),
                        "probeNode": str(raw_val.get("probeNode") or "").strip() or None,
                        "note": str(raw_val.get("note") or "").strip(),
                        "local": bool(raw_val.get("local", False)),
                        "custom": True,
                    }

        # 2. Discovered zones from store nodes (excluding cloud/zone-cloud & cloud-only zones unless explicitly configured)
        for zid in sorted(nodes_by_zone.keys()):
            if zid in specs:
                continue
            zone_nodes = nodes_by_zone[zid]
            if is_cloud_zone_id(zid) or (zone_nodes and all(is_cloud_node(n) for n in zone_nodes)):
                continue
            specs.setdefault(
                zid,
                {
                    "zone": zid,
                    "label": zid,
                    "mountPath": default_mount,
                    "autoMounted": True,
                    "hfOffline": True,
                    "probeNode": None,
                    "note": "",
                    "local": False,
                    "custom": False,
                },
            )

        # 3. Discovered zone-* features from active scheduler nodes (excluding cloud nodes and cloud zones)
        sched = ctx.get_scheduler() if hasattr(ctx, "get_scheduler") else None
        if sched is not None and hasattr(sched, "is_available") and sched.is_available():
            try:
                for sn in sched.list_nodes() or []:
                    if not isinstance(sn, Mapping):
                        continue
                    sn_name = str(sn.get("name") or "").strip()
                    linked_store_node = store_nodes_by_id.get(sn_name) if sn_name else None
                    if is_cloud_node(sn) or (linked_store_node is not None and is_cloud_node(linked_store_node)):
                        continue
                    for feat in sn.get("features") or []:
                        f_str = str(feat or "").strip().lower()
                        if _SLURM_ZONE_FEATURE_RE.fullmatch(f_str) and not is_cloud_zone_id(f_str):
                            specs.setdefault(
                                f_str,
                                {
                                    "zone": f_str,
                                    "label": f_str,
                                    "mountPath": default_mount,
                                    "autoMounted": True,
                                    "hfOffline": True,
                                    "probeNode": None,
                                    "note": "",
                                    "local": False,
                                    "custom": False,
                                },
                            )
            except Exception:
                pass

        return specs, nodes_by_zone, default_mount, cache_ttl_s, max_entries

    def _select_probe_target(
        self,
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        ctx: Any,
    ) -> tuple[str, str | None, Mapping[str, Any] | None]:
        """Return `(probe_mode, probe_node_id, ssh_target_or_none)`."""
        if spec.get("local"):
            return "local", spec.get("probeNode"), None

        explicit_node_id = spec.get("probeNode")
        if explicit_node_id:
            node = ctx.store.get_node(explicit_node_id)
            if node is None:
                return "missing_node", explicit_node_id, None
            ssh_cfg = node.get("ssh")
            if isinstance(ssh_cfg, Mapping):
                if ssh_cfg.get("local"):
                    return "local", explicit_node_id, None
                return "ssh", explicit_node_id, ssh_cfg
            return "unprobed", explicit_node_id, None

        # Prefer a local node in this zone
        for node in zone_nodes:
            ssh_cfg = node.get("ssh")
            if isinstance(ssh_cfg, Mapping) and ssh_cfg.get("local"):
                return "local", str(node.get("id") or ""), None

        # Next prefer a running node with SSH configured (Linux nodes before Windows/WSL2 nodes)
        running_ssh = sorted(
            (
                n for n in zone_nodes
                if n.get("status") == "running" and isinstance(n.get("ssh"), Mapping) and not n["ssh"].get("local")
            ),
            key=lambda n: 1 if str(n.get("os") or "").strip().lower() == "windows" else 0,
        )
        if running_ssh:
            chosen = running_ssh[0]
            return "ssh", str(chosen.get("id") or ""), chosen["ssh"]

        # Any node with SSH configured (Linux before Windows)
        any_ssh = sorted(
            (n for n in zone_nodes if isinstance(n.get("ssh"), Mapping) and not n["ssh"].get("local")),
            key=lambda n: 1 if str(n.get("os") or "").strip().lower() == "windows" else 0,
        )
        if any_ssh:
            chosen = any_ssh[0]
            return "ssh", str(chosen.get("id") or ""), chosen["ssh"]

        # Local fallback (e.g., single-host Hub or mock mode)
        first_id = str(zone_nodes[0].get("id") or "") if zone_nodes else None
        return "local", first_id or None, None

    def _probe_zone(
        self,
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        ctx: Any,
        *,
        cache_ttl_s: float,
        max_entries: int,
        refresh: bool = False,
        subpath: str = "",
    ) -> dict[str, Any]:
        zid = str(spec["zone"])
        mount_path = str(spec["mountPath"])
        probe_mode, probe_node_id, ssh_target = self._select_probe_target(spec, zone_nodes, ctx)
        cache_key = (zid, mount_path, f"{probe_mode}:{probe_node_id or ''}:{max_entries}:{subpath}")
        now_mono = time.monotonic()

        if not refresh and cache_ttl_s > 0.0:
            with self._cache_lock:
                self._prune_cache_locked(now_mono, cache_ttl_s)
                hit = self._cache.get(cache_key)
                if hit is not None:
                    cached_at_mono, cached_probe = hit
                    if (now_mono - cached_at_mono) < cache_ttl_s:
                        # Refresh LRU order on cache hit
                        self._cache.pop(cache_key, None)
                        self._cache[cache_key] = hit
                        probe_result = dict(cached_probe)
                        probe_result["cached"] = True
                        return self._format_zone_payload(spec, zone_nodes, probe_mode, probe_node_id, probe_result)

        if probe_mode == "missing_node":
            probe_result = {
                "exists": False,
                "mounted": False,
                "mountCheckMethod": "unprobed",
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": subpath,
                "diskUsage": None,
                "checkedAt": int(time.time() * 1000),
                "error": f"Configured probeNode not found in Hub store: {probe_node_id}",
            }
        elif probe_mode == "unprobed":
            probe_result = {
                "exists": False,
                "mounted": False,
                "mountCheckMethod": "unprobed",
                "health": "error",
                "entries": [],
                "entryCount": 0,
                "truncated": False,
                "subpath": subpath,
                "diskUsage": None,
                "checkedAt": int(time.time() * 1000),
                "error": f"Configured probeNode has no SSH or local execution config: {probe_node_id}",
            }
        elif probe_mode == "ssh" and ssh_target is not None and getattr(ctx, "ssh_runner", None) is not None:
            probe_node_obj = ctx.store.get_node(probe_node_id) if (probe_node_id and hasattr(ctx.store, "get_node")) else None
            if not isinstance(probe_node_obj, Mapping):
                probe_node_obj = next(
                    (n for n in zone_nodes if str(n.get("id") or "") == str(probe_node_id or "")),
                    None,
                )
            is_win_probe = (
                isinstance(probe_node_obj, Mapping)
                and str(probe_node_obj.get("os") or "").strip().lower() == "windows"
            )
            probe_result = _probe_remote_mount(
                ctx.ssh_runner,
                ssh_target,
                mount_path,
                max_entries=max_entries,
                subpath=subpath,
                is_windows=is_win_probe,
            )
        else:
            probe_result = _probe_local_mount(mount_path, max_entries=max_entries, subpath=subpath)

        if probe_result.get("subpathEscaped"):
            raise RouteError(
                400,
                str(probe_result.get("error") or "Subpath resolves outside zone mount path"),
                code="INVALID_SUBPATH",
            )

        if cache_ttl_s > 0.0:
            write_mono = time.monotonic()
            with self._cache_lock:
                self._prune_cache_locked(write_mono, cache_ttl_s)
                self._cache.pop(cache_key, None)
                while len(self._cache) >= _MAX_CACHE_KEYS:
                    self._cache.pop(next(iter(self._cache)), None)
                self._cache[cache_key] = (write_mono, dict(probe_result))

        probe_result = dict(probe_result)
        probe_result["cached"] = False
        return self._format_zone_payload(spec, zone_nodes, probe_mode, probe_node_id, probe_result)

    @staticmethod
    def _format_zone_payload(
        spec: Mapping[str, Any],
        zone_nodes: list[dict[str, Any]],
        probe_mode: str,
        probe_node_id: str | None,
        probe_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        mount_path = str(spec["mountPath"])
        hf_offline = bool(spec.get("hfOffline", True))
        env_hints = {
            "HF_HUB_OFFLINE": "1" if hf_offline else "0",
            "TRANSFORMERS_OFFLINE": "1" if hf_offline else "0",
            "REXP_ZONE_SHARED_DIR": mount_path,
        }
        raw_du = probe_result.get("diskUsage")
        disk_usage: dict[str, int] | None = None
        if isinstance(raw_du, Mapping):
            disk_usage = {
                "totalBytes": int(raw_du.get("totalBytes") or 0),
                "usedBytes": int(raw_du.get("usedBytes") or 0),
                "availBytes": int(raw_du.get("availBytes") or 0),
            }
        raw_iu = probe_result.get("inodeUsage")
        inode_usage: dict[str, int | float] | None = None
        if isinstance(raw_iu, Mapping):
            inode_usage = _build_inode_usage(
                int(raw_iu.get("totalInodes") or 0),
                int(raw_iu.get("usedInodes") or 0),
                int(raw_iu.get("availInodes") or 0),
            )
        read_only = bool(probe_result.get("readOnly", False))
        inode_exhausted = _is_inode_exhausted(inode_usage, read_only=read_only)
        warning = str(probe_result.get("warning") or "")
        if not warning and inode_exhausted:
            warning = _inode_exhausted_warning(inode_usage, read_only=read_only)
        return {
            "zone": str(spec["zone"]),
            "label": str(spec.get("label") or spec["zone"]),
            "mountPath": mount_path,
            "subpath": str(probe_result.get("subpath") or ""),
            "diskUsage": disk_usage,
            "inodeUsage": inode_usage,
            "readOnly": read_only,
            "inodeExhausted": inode_exhausted,
            "warning": warning,
            "config": {
                "mountPath": mount_path,
                "probeNode": spec.get("probeNode"),
                "note": str(spec.get("note") or ""),
                "custom": bool(spec.get("custom", False)),
            },
            "autoMounted": bool(spec.get("autoMounted", True)),
            "hfOffline": hf_offline,
            "envHints": env_hints,
            "nodes": sorted(str(n.get("id")) for n in zone_nodes if n.get("id")),
            "probeNode": probe_node_id,
            "probeMode": probe_mode,
            "mountCheckMethod": str(probe_result.get("mountCheckMethod") or "os.path.ismount"),
            "exists": bool(probe_result.get("exists")),
            "mounted": bool(probe_result.get("mounted")),
            "health": str(probe_result.get("health") or "unmounted"),
            "entries": list(probe_result.get("entries") or []),
            "entryCount": int(probe_result.get("entryCount") or 0),
            "truncated": bool(probe_result.get("truncated")),
            "checkedAt": int(probe_result.get("checkedAt") or int(time.time() * 1000)),
            "cached": bool(probe_result.get("cached")),
            "error": str(probe_result.get("error") or ""),
        }

    def get_storage_report(
        self,
        ctx: Any,
        *,
        zone: str | None = None,
        refresh: bool = False,
        subpath: str | None = None,
    ) -> dict[str, Any]:
        try:
            clean_subpath = validate_subpath(subpath)
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_SUBPATH") from exc

        cfg = self._read_config(ctx)
        specs, nodes_by_zone, default_mount, cache_ttl_s, max_entries = self._collect_zone_specs(ctx, cfg)
        zone_filter: str | None = None
        if zone is not None and str(zone).strip() != "":
            try:
                zone_filter = validate_zone_id(zone)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_ZONE") from exc
            if zone_filter not in specs:
                raise RouteError(404, f"Zone not found: {zone_filter}", code="ZONE_NOT_FOUND")
            target_ids = [zone_filter]
        else:
            if clean_subpath:
                raise RouteError(400, "Query parameter 'subpath' requires 'zone'", code="INVALID_SUBPATH")
            target_ids = sorted(specs.keys())

        results = [
            self._probe_zone(
                specs[zid],
                nodes_by_zone.get(zid, []),
                ctx,
                cache_ttl_s=cache_ttl_s,
                max_entries=max_entries,
                refresh=refresh,
                subpath=clean_subpath if zone_filter is not None else "",
            )
            for zid in target_ids
        ]

        payload: dict[str, Any] = {
            "zones": results,
            "defaultMountPath": default_mount,
            "hfOfflineRecommended": True,
            "checkedAt": int(time.time() * 1000),
        }
        if zone_filter is not None and results:
            payload["zone"] = results[0]
            filter_obj: dict[str, str] = {"zone": zone_filter}
            if clean_subpath:
                filter_obj["subpath"] = clean_subpath
            payload["filter"] = filter_obj
        return payload

    def update_zone_storage(
        self,
        ctx: Any,
        raw_zone: Any,
        body: Any,
        actor: Any,
    ) -> dict[str, Any]:
        try:
            zone_id = validate_admin_zone_id(raw_zone)
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_ZONE") from exc

        if not isinstance(body, Mapping):
            raise RouteError(400, "Request body must be a JSON object", code="INVALID_BODY")

        raw_mount = body.get("mountPath")
        if not isinstance(raw_mount, str) or not raw_mount.strip():
            raise RouteError(400, "mountPath must be a non-empty POSIX path string", code="INVALID_MOUNT_PATH")
        try:
            clean_mount_path = validate_mount_path(raw_mount, require_posix=True, forbid_system_roots=True)
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_MOUNT_PATH") from exc

        try:
            clean_probe_node = validate_probe_node(body.get("probeNode"))
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_PROBE_NODE") from exc

        try:
            clean_note = validate_zone_note(body.get("note"))
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_NOTE") from exc

        with self._config_lock:
            cur_cfg = dict(ctx.registry.get_plugin_config("modules", "zones") or {})
            raw_zones = cur_cfg.get("zones")
            zones_map = dict(raw_zones) if isinstance(raw_zones, Mapping) else {}
            prev = copy.deepcopy(zones_map.get(zone_id))

            entry: dict[str, Any] = {"mountPath": clean_mount_path}
            if isinstance(prev, Mapping):
                if prev.get("label"):
                    entry["label"] = str(prev["label"])
                if "autoMounted" in prev:
                    entry["autoMounted"] = bool(prev["autoMounted"])
                if "hfOffline" in prev:
                    entry["hfOffline"] = bool(prev["hfOffline"])
                if clean_probe_node is None and prev.get("local"):
                    entry["local"] = True

            if clean_probe_node is not None:
                entry["probeNode"] = clean_probe_node
            if clean_note:
                entry["note"] = clean_note

            zones_map[zone_id] = entry
            new_cfg = dict(cur_cfg)
            new_cfg["zones"] = zones_map
            persisted = self._save_zones_config(ctx, new_cfg)
            self._clear_cache(zone_id)

        # Audit IMMEDIATELY after config mutation (before re-probing) with before/after diff
        self._record_audit(
            ctx,
            actor,
            action="zones.storage.update",
            target_node=clean_probe_node,
            detail={
                "zone": zone_id,
                "before": prev,
                "after": copy.deepcopy(entry),
                "mountPath": clean_mount_path,
                "probeNode": clean_probe_node,
                "note": clean_note,
                "persisted": persisted,
            },
        )

        report = self.get_storage_report(ctx, zone=zone_id, refresh=True)
        fresh_zone = report["zone"]
        return {
            "ok": True,
            "zone": fresh_zone,
            "persisted": persisted,
        }

    def reset_zone_storage(
        self,
        ctx: Any,
        raw_zone: Any,
        actor: Any,
    ) -> dict[str, Any]:
        with self._config_lock:
            cur_cfg = dict(ctx.registry.get_plugin_config("modules", "zones") or {})
            raw_zones = cur_cfg.get("zones")
            zones_map = dict(raw_zones) if isinstance(raw_zones, Mapping) else {}
            try:
                zone_id = validate_admin_zone_id(raw_zone)
            except ValueError as exc:
                try:
                    fallback_id = validate_zone_id(raw_zone)
                except ValueError:
                    raise RouteError(400, str(exc), code="INVALID_ZONE") from exc
                if fallback_id not in zones_map:
                    raise RouteError(400, str(exc), code="INVALID_ZONE") from exc
                zone_id = fallback_id

            had_override = zone_id in zones_map
            if not had_override:
                return {
                    "ok": True,
                    "zone": zone_id,
                    "reset": False,
                    "persisted": False,
                }
            before = copy.deepcopy(zones_map.get(zone_id))
            zones_map.pop(zone_id, None)
            new_cfg = dict(cur_cfg)
            new_cfg["zones"] = zones_map
            persisted = self._save_zones_config(ctx, new_cfg)
            self._clear_cache(zone_id)

        self._record_audit(
            ctx,
            actor,
            action="zones.storage.reset",
            detail={
                "zone": zone_id,
                "before": before,
                "after": None,
                "hadCustomOverride": had_override,
                "persisted": persisted,
            },
        )
        return {
            "ok": True,
            "reset": True,
            "zone": zone_id,
            "persisted": persisted,
        }

    def refresh_zone_storage(self, ctx: Any, raw_zone: Any) -> dict[str, Any]:
        zone_text = str(raw_zone or "").strip()
        if zone_text == "all":
            self._clear_cache(None)
            report = self.get_storage_report(ctx, zone=None, refresh=True)
            return {
                "ok": True,
                "zones": report["zones"],
                "checkedAt": report["checkedAt"],
            }
        try:
            zone_id = validate_zone_id(zone_text)
        except ValueError as exc:
            raise RouteError(400, str(exc), code="INVALID_ZONE") from exc
        self._clear_cache(zone_id)
        report = self.get_storage_report(ctx, zone=zone_id, refresh=True)
        return {
            "ok": True,
            "zones": report["zones"],
            "zone": report.get("zone"),
            "checkedAt": report["checkedAt"],
        }

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_zone_storage(req: dict[str, Any]) -> dict[str, Any]:
            _require_user(req)
            query = req.get("query") or {}
            raw_zone = query.get("zone")
            raw_refresh = query.get("refresh")
            raw_subpath = query.get("subpath")
            try:
                refresh = parse_strict_bool(raw_refresh, "refresh", default=False)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            return self.get_storage_report(ctx, zone=raw_zone, refresh=refresh, subpath=raw_subpath)

        def put_zone_storage(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            raw_zone = (req.get("params") or {}).get("zone")
            return self.update_zone_storage(ctx, raw_zone, req.get("body"), actor)

        def delete_zone_storage(req: dict[str, Any]) -> dict[str, Any]:
            actor = _require_admin(req)
            raw_zone = (req.get("params") or {}).get("zone")
            return self.reset_zone_storage(ctx, raw_zone, actor)

        def post_zone_storage_refresh(req: dict[str, Any]) -> dict[str, Any]:
            _require_user(req)
            raw_zone = (req.get("params") or {}).get("zone")
            return self.refresh_zone_storage(ctx, raw_zone)

        router.get("/api/plugins/zones/storage", get_zone_storage)
        router.put("/api/plugins/zones/storage/:zone", put_zone_storage)
        router.delete("/api/plugins/zones/storage/:zone", delete_zone_storage)
        router.post("/api/plugins/zones/storage/:zone/refresh", post_zone_storage_refresh)
