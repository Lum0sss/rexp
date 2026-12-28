"""Content-addressed Slurm job file/code staging store, archive validator, and POSIX pull bootstrap.

Pure Python stdlib (Python 3.10+ compatible). Provides:
- Safe relative path & target directory validation (blocks Tar Slip, symlinks, hardlinks, `.ssh`, system roots)
- Deterministic `.tar.gz` builder & local directory/file packer (identical content -> identical SHA-256 `stageId`)
- Streaming `.tar.gz` inspector with tar-bomb / file-count / size / member-type defenses
- SQLite WAL + atomic disk blob `JobStageStore` with HMAC-SHA256 scoped download tokens
- Pure POSIX `/bin/sh` job-start bootstrap (`build_staged_job_command`) using `curl -K -` (zero token in `ps` argv),
  local SHA-256 content-addressed cache, and fail-closed verification (zero `python3` PATH assumption).
"""
from __future__ import annotations

import base64
import binascii
from fnmatch import fnmatch
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
import secrets
import shlex
import sqlite3
import stat
import tarfile
import tempfile
import threading
import time
from typing import Any, BinaryIO, Mapping, Sequence
import zlib

DEFAULT_MAX_STAGE_BYTES = 256 * 1024 * 1024  # 256 MiB compressed archive limit
DEFAULT_MAX_UNPACKED_BYTES = 1024 * 1024 * 1024  # 1 GiB unpacked limit
DEFAULT_MAX_STAGE_FILES = 10_000
DEFAULT_STAGE_TTL_S = 7 * 86400  # 7 days
DEFAULT_MAX_REF_RETENTION_S = 30 * 86400  # 30 days max queue retention when active_job_ids is omitted
STAGE_ID_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_STAGE_EXCLUDES: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".DS_Store",
)

_CHUNK_BYTES = 65536
_MAX_RELPATH_LEN = 1024
_MAX_RELPATH_DEPTH = 64
_MAX_TARGET_DIR_LEN = 512
_MAX_LABEL_LEN = 128
_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

_FORBIDDEN_EXACT_TARGET_DIRS: tuple[str, ...] = ("/", "/home", "/root")
_FORBIDDEN_SYSTEM_ROOTS: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/usr",
    "/var",
    "/run",
)


class JobStageError(RuntimeError):
    """Structured error raised by job staging validation, storage, or token checks."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "STAGE_ERROR",
        http_status: int = 400,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(str(message))
        self.code = str(code)
        self.http_status = int(http_status)
        self.details: dict[str, Any] = dict(details) if details else {}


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


def validate_stage_id(raw_id: Any) -> str:
    if not isinstance(raw_id, str):
        raise JobStageError("stageId must be a 64-character lowercase hex SHA-256 string", code="INVALID_STAGE_ID")
    clean = raw_id.strip()
    if not STAGE_ID_RE.fullmatch(clean):
        raise JobStageError(f"Invalid stageId: {raw_id!r}", code="INVALID_STAGE_ID")
    return clean


def validate_stage_relpath(raw_path: str) -> str:
    """Validate and normalize a strictly relative POSIX file path for staged archives."""
    if not isinstance(raw_path, str):
        raise JobStageError("Staged file path must be a string", code="INVALID_STAGE_PATH")
    text = raw_path
    if not text or len(text) > _MAX_RELPATH_LEN:
        raise JobStageError(
            f"Staged file path must be 1..{_MAX_RELPATH_LEN} characters",
            code="INVALID_STAGE_PATH",
        )
    if "\x00" in text or _has_control_or_bidi(text):
        raise JobStageError(f"Staged file path contains invalid control/bidi characters: {raw_path!r}", code="INVALID_STAGE_PATH")
    if "\\" in text:
        raise JobStageError(f"Staged file path must use POSIX '/' separators: {raw_path!r}", code="INVALID_STAGE_PATH")
    if _WIN_DRIVE_PREFIX_RE.match(text) or PureWindowsPath(text).drive:
        raise JobStageError(f"Windows drive prefix is forbidden in staged file path: {raw_path!r}", code="INVALID_STAGE_PATH")
    if text.startswith("/"):
        raise JobStageError(f"Absolute path is forbidden in staged archive: {raw_path!r}", code="INVALID_STAGE_PATH")
    while text.startswith("./"):
        text = text[2:]
    if not text or text == "." or text.endswith("/"):
        raise JobStageError(f"Invalid staged file path: {raw_path!r}", code="INVALID_STAGE_PATH")
    if "//" in text:
        raise JobStageError(f"Empty path segment is forbidden in staged file path: {raw_path!r}", code="INVALID_STAGE_PATH")
    segments = text.split("/")
    if len(segments) > _MAX_RELPATH_DEPTH:
        raise JobStageError(
            f"Staged file path depth exceeds maximum ({_MAX_RELPATH_DEPTH}): {raw_path!r}",
            code="INVALID_STAGE_PATH",
        )
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise JobStageError(f"Path traversal segment {seg!r} is forbidden: {raw_path!r}", code="INVALID_STAGE_PATH")
        if seg.lower() == ".ssh":
            raise JobStageError(f"'.ssh' path segment is forbidden: {raw_path!r}", code="INVALID_STAGE_PATH")
    return "/".join(segments)


def _validate_stage_dir_member_name(raw_name: str) -> None:
    """Validate a directory entry inside a tar archive (allows root '.' or './')."""
    if not isinstance(raw_name, str) or not raw_name:
        raise JobStageError("Empty directory member name in archive", code="INVALID_STAGE_PATH")
    if "\x00" in raw_name or _has_control_or_bidi(raw_name):
        raise JobStageError(f"Invalid control/bidi characters in archive directory: {raw_name!r}", code="INVALID_STAGE_PATH")
    if "\\" in raw_name or _WIN_DRIVE_PREFIX_RE.match(raw_name) or PureWindowsPath(raw_name).drive:
        raise JobStageError(f"Invalid Windows path syntax in archive directory: {raw_name!r}", code="INVALID_STAGE_PATH")
    if raw_name.startswith("/"):
        raise JobStageError(f"Absolute directory path forbidden in archive: {raw_name!r}", code="INVALID_STAGE_PATH")
    trimmed = raw_name.rstrip("/")
    while trimmed.startswith("./"):
        trimmed = trimmed[2:]
    if trimmed in ("", "."):
        return
    if "//" in trimmed:
        raise JobStageError(f"Empty path segment in archive directory: {raw_name!r}", code="INVALID_STAGE_PATH")
    segments = trimmed.split("/")
    if len(segments) > _MAX_RELPATH_DEPTH:
        raise JobStageError(f"Directory depth exceeds maximum ({_MAX_RELPATH_DEPTH})", code="INVALID_STAGE_PATH")
    for seg in segments:
        if not seg or seg in (".", "..") or seg.lower() == ".ssh":
            raise JobStageError(f"Forbidden directory segment {seg!r} in archive: {raw_name!r}", code="INVALID_STAGE_PATH")


def validate_stage_target_dir(raw_dir: Any) -> str | None:
    """Validate an optional explicit POSIX extraction directory for staged jobs."""
    if raw_dir is None:
        return None
    if not isinstance(raw_dir, str):
        raise JobStageError("stageTargetDir must be a string or null", code="INVALID_STAGE_TARGET_DIR")
    text = raw_dir.strip()
    if not text:
        return None
    if len(text) > _MAX_TARGET_DIR_LEN:
        raise JobStageError(f"stageTargetDir exceeds maximum length ({_MAX_TARGET_DIR_LEN})", code="INVALID_STAGE_TARGET_DIR")
    if "\x00" in text or _has_control_or_bidi(text):
        raise JobStageError("stageTargetDir contains invalid control/bidi characters", code="INVALID_STAGE_TARGET_DIR")
    if "\\" in text or not text.startswith("/"):
        raise JobStageError(f"stageTargetDir must be a clean absolute POSIX path: {raw_dir!r}", code="INVALID_STAGE_TARGET_DIR")
    if ".." in text.split("/"):
        raise JobStageError(f"stageTargetDir must not contain '..': {raw_dir!r}", code="INVALID_STAGE_TARGET_DIR")
    normalized = posixpath.normpath(text)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if normalized in _FORBIDDEN_EXACT_TARGET_DIRS:
        raise JobStageError(f"stageTargetDir {normalized!r} is forbidden", code="INVALID_STAGE_TARGET_DIR")
    for root in _FORBIDDEN_SYSTEM_ROOTS:
        if normalized == root or normalized.startswith(root + "/"):
            raise JobStageError(f"stageTargetDir under system root {root!r} is forbidden", code="INVALID_STAGE_TARGET_DIR")
    if any(part.lower() == ".ssh" for part in PurePosixPath(normalized).parts):
        raise JobStageError(f"stageTargetDir must not target '.ssh': {raw_dir!r}", code="INVALID_STAGE_TARGET_DIR")
    return normalized


def _parse_safe_file_mode(raw_mode: Any) -> int:
    """Parse and clamp file permissions to safe regular-file bits (no setuid/setgid/sticky/world-write)."""
    if raw_mode is None or raw_mode == "":
        return 0o644
    if isinstance(raw_mode, bool):
        raise JobStageError(f"Invalid file mode: {raw_mode!r}", code="INVALID_STAGE_MODE")
    if isinstance(raw_mode, int):
        mode_val = raw_mode
    elif isinstance(raw_mode, str):
        clean = raw_mode.strip()
        if clean.startswith(("0o", "0O")):
            clean = clean[2:]
        if not clean or not all(c in "01234567" for c in clean):
            raise JobStageError(f"Invalid octal file mode string: {raw_mode!r}", code="INVALID_STAGE_MODE")
        mode_val = int(clean, 8)
    else:
        raise JobStageError(f"Invalid file mode type: {type(raw_mode).__name__}", code="INVALID_STAGE_MODE")
    if mode_val < 0 or mode_val > 0o7777:
        raise JobStageError(f"File mode out of range: {raw_mode!r}", code="INVALID_STAGE_MODE")
    # Strip special bits (setuid/setgid/sticky) and world-writable bit; always keep owner read
    safe_bits = (mode_val & 0o775) | 0o400
    return safe_bits


def _write_deterministic_tar_gz_entries(
    entries: Sequence[tuple[str, bytes, int]],
) -> tuple[bytes, list[dict[str, Any]]]:
    """Write pre-validated `(rel_path, content_bytes, mode)` tuples into a deterministic `.tar.gz`."""
    sorted_entries = sorted(entries, key=lambda item: item[0])
    buf = io.BytesIO()
    manifest: list[dict[str, Any]] = []
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for rel, data, mode in sorted_entries:
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mode = mode
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.type = tarfile.REGTYPE
                tf.addfile(info, io.BytesIO(data))
                manifest.append(
                    {
                        "path": rel,
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
    return buf.getvalue(), manifest


def build_deterministic_tar_gz(
    files: Sequence[Mapping[str, Any]],
    *,
    max_files: int = DEFAULT_MAX_STAGE_FILES,
    max_unpacked_bytes: int = DEFAULT_MAX_UNPACKED_BYTES,
) -> tuple[bytes, list[dict[str, Any]]]:
    """Build a deterministic `.tar.gz` from inline file dicts (`path` + `content` XOR `contentBase64`)."""
    if not isinstance(files, Sequence) or isinstance(files, (str, bytes, bytearray)):
        raise JobStageError("files must be a non-empty list of file objects", code="INVALID_STAGE_FILES")
    if len(files) == 0:
        raise JobStageError("At least one file is required to build a stage", code="EMPTY_STAGE")
    if len(files) > max_files:
        raise JobStageError(
            f"Staged file count {len(files)} exceeds limit ({max_files})",
            code="TOO_MANY_STAGE_FILES",
            http_status=413,
        )

    seen_paths: set[str] = set()
    prepared: list[tuple[str, bytes, int]] = []
    total_unpacked = 0

    for idx, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            raise JobStageError(f"files[{idx}] must be an object", code="INVALID_STAGE_FILES")
        rel = validate_stage_relpath(entry.get("path"))  # type: ignore[arg-type]
        if rel in seen_paths:
            raise JobStageError(f"Duplicate staged file path: {rel!r}", code="DUPLICATE_STAGE_PATH")
        seen_paths.add(rel)

        has_text = "content" in entry and entry["content"] is not None
        has_b64 = "contentBase64" in entry and entry["contentBase64"] is not None
        if has_text == has_b64:
            raise JobStageError(
                f"File {rel!r} must specify exactly one of 'content' or 'contentBase64'",
                code="INVALID_STAGE_CONTENT",
            )
        if has_text:
            raw_text = entry["content"]
            if not isinstance(raw_text, str):
                raise JobStageError(f"File {rel!r} 'content' must be a string", code="INVALID_STAGE_CONTENT")
            data = raw_text.encode("utf-8")
        else:
            raw_b64 = entry["contentBase64"]
            if not isinstance(raw_b64, str):
                raise JobStageError(f"File {rel!r} 'contentBase64' must be a base64 string", code="INVALID_STAGE_CONTENT")
            try:
                data = base64.b64decode(raw_b64.encode("ascii"), validate=True)
            except (ValueError, binascii.Error, UnicodeEncodeError) as exc:
                raise JobStageError(f"File {rel!r} has invalid base64 content: {exc}", code="INVALID_BASE64") from exc

        total_unpacked += len(data)
        if total_unpacked > max_unpacked_bytes:
            raise JobStageError(
                f"Unpacked stage size exceeds limit ({max_unpacked_bytes} bytes)",
                code="STAGE_UNPACKED_TOO_LARGE",
                http_status=413,
            )
        mode = _parse_safe_file_mode(entry.get("mode"))
        prepared.append((rel, data, mode))

    return _write_deterministic_tar_gz_entries(prepared)


def _inspect_tar_stream(
    stream: BinaryIO,
    *,
    max_unpacked_bytes: int,
    max_files: int,
) -> list[dict[str, Any]]:
    seen_paths: set[str] = set()
    manifest: list[dict[str, Any]] = []
    total_unpacked = 0
    file_count = 0
    entry_count = 0
    max_entries_total = max(max_files * 2, max_files + 1024)

    try:
        with tarfile.open(fileobj=stream, mode="r:gz") as tf:
            for member in tf:
                entry_count += 1
                if entry_count > max_entries_total:
                    raise JobStageError(
                        f"Archive contains too many entries (> {max_entries_total})",
                        code="TOO_MANY_STAGE_FILES",
                        http_status=413,
                    )
                if member.issym() or member.islnk():
                    raise JobStageError(
                        f"Symlink/hardlink member is forbidden in staged archive: {member.name!r}",
                        code="UNSAFE_ARCHIVE_MEMBER",
                    )
                if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                    raise JobStageError(
                        f"Device/FIFO member is forbidden in staged archive: {member.name!r}",
                        code="UNSAFE_ARCHIVE_MEMBER",
                    )
                if member.isdir():
                    _validate_stage_dir_member_name(member.name)
                    continue
                if not member.isfile():
                    raise JobStageError(
                        f"Unsupported tar member type ({member.type!r}) for {member.name!r}",
                        code="UNSAFE_ARCHIVE_MEMBER",
                    )

                rel = validate_stage_relpath(member.name)
                if rel in seen_paths:
                    raise JobStageError(f"Duplicate file path in archive: {rel!r}", code="DUPLICATE_STAGE_PATH")
                seen_paths.add(rel)

                file_count += 1
                if file_count > max_files:
                    raise JobStageError(
                        f"Archive file count exceeds limit ({max_files})",
                        code="TOO_MANY_STAGE_FILES",
                        http_status=413,
                    )
                if member.size < 0 or (total_unpacked + member.size) > max_unpacked_bytes:
                    raise JobStageError(
                        f"Unpacked archive size exceeds limit ({max_unpacked_bytes} bytes)",
                        code="STAGE_UNPACKED_TOO_LARGE",
                        http_status=413,
                    )

                extracted = tf.extractfile(member)
                if extracted is None:
                    raise JobStageError(f"Failed to read archive member {rel!r}", code="INVALID_ARCHIVE")
                fhash = hashlib.sha256()
                actual_size = 0
                while True:
                    chunk = extracted.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    actual_size += len(chunk)
                    total_unpacked += len(chunk)
                    if total_unpacked > max_unpacked_bytes:
                        raise JobStageError(
                            f"Unpacked archive size exceeds limit ({max_unpacked_bytes} bytes)",
                            code="STAGE_UNPACKED_TOO_LARGE",
                            http_status=413,
                        )
                    fhash.update(chunk)
                manifest.append(
                    {
                        "path": rel,
                        "size": actual_size,
                        "sha256": fhash.hexdigest(),
                    }
                )
    except JobStageError:
        raise
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, OSError) as exc:
        raise JobStageError(f"Invalid or corrupt .tar.gz archive: {exc}", code="INVALID_ARCHIVE") from exc

    if file_count == 0:
        raise JobStageError("Archive contains no regular files", code="EMPTY_STAGE")

    manifest.sort(key=lambda item: item["path"])
    return manifest


def validate_and_inspect_tar_gz(
    archive_path_or_bytes: Path | str | bytes | bytearray | memoryview,
    *,
    max_stage_bytes: int = DEFAULT_MAX_STAGE_BYTES,
    max_unpacked_bytes: int = DEFAULT_MAX_UNPACKED_BYTES,
    max_files: int = DEFAULT_MAX_STAGE_FILES,
) -> tuple[str, int, list[dict[str, Any]]]:
    """Stream-validate a `.tar.gz` archive (file path or bytes) and return `(sha256, size_bytes, manifest)`."""
    if isinstance(archive_path_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(archive_path_or_bytes)
        size_bytes = len(raw)
        if size_bytes <= 0:
            raise JobStageError("Archive is empty", code="EMPTY_ARCHIVE")
        if size_bytes > max_stage_bytes:
            raise JobStageError(
                f"Archive size {size_bytes} exceeds limit ({max_stage_bytes} bytes)",
                code="STAGE_TOO_LARGE",
                http_status=413,
            )
        archive_sha = hashlib.sha256(raw).hexdigest()
        manifest = _inspect_tar_stream(
            io.BytesIO(raw),
            max_unpacked_bytes=max_unpacked_bytes,
            max_files=max_files,
        )
        return archive_sha, size_bytes, manifest

    path = Path(archive_path_or_bytes)
    if not path.is_file():
        raise JobStageError(f"Archive file not found: {path}", code="ARCHIVE_NOT_FOUND")
    hasher = hashlib.sha256()
    size_bytes = 0
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(_CHUNK_BYTES)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_stage_bytes:
                    raise JobStageError(
                        f"Archive size exceeds limit ({max_stage_bytes} bytes)",
                        code="STAGE_TOO_LARGE",
                        http_status=413,
                    )
                hasher.update(chunk)
            if size_bytes <= 0:
                raise JobStageError("Archive is empty", code="EMPTY_ARCHIVE")
            fh.seek(0)
            manifest = _inspect_tar_stream(
                fh,
                max_unpacked_bytes=max_unpacked_bytes,
                max_files=max_files,
            )
    except JobStageError:
        raise
    except OSError as exc:
        raise JobStageError(f"Failed to read archive file: {exc}", code="INVALID_ARCHIVE") from exc

    return hasher.hexdigest(), size_bytes, manifest


def _is_excluded_name(name: str, excludes: Sequence[str]) -> bool:
    if name.lower() == ".ssh":
        return True
    for pat in excludes:
        if name == pat or fnmatch(name, pat):
            return True
    return False


def _parse_gitignore_file(gitignore_path: Path) -> list[tuple[str, bool, bool, bool]]:
    """Parse simple root `.gitignore` patterns into `(pattern, dir_only, anchored, negated)` tuples."""
    if not gitignore_path.is_file() or gitignore_path.is_symlink():
        return []
    try:
        raw_text = gitignore_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    rules: list[tuple[str, bool, bool, bool]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip(" \t\r")
        if not line or line.lstrip().startswith("#"):
            continue
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if "/" in line:
            anchored = True
        if not line:
            continue
        rules.append((line, dir_only, anchored, negated))
    return rules


def _match_gitignore_pattern(rel_posix: str, name: str, pattern: str, anchored: bool) -> bool:
    if pattern.startswith("**/"):
        sub_pat = pattern[3:]
        if fnmatch(rel_posix, sub_pat) or fnmatch(name, sub_pat) or fnmatch(rel_posix, pattern):
            return True
        parts = rel_posix.split("/")
        for i in range(1, len(parts)):
            if fnmatch("/".join(parts[i:]), sub_pat):
                return True
        return False
    if anchored:
        return fnmatch(rel_posix, pattern)
    return fnmatch(name, pattern) or fnmatch(rel_posix, pattern)


def _is_gitignored(
    rel_posix: str,
    is_dir: bool,
    rules: Sequence[tuple[str, bool, bool, bool]],
) -> bool:
    if not rules:
        return False
    name = rel_posix.rsplit("/", 1)[-1]
    ignored = False
    for pattern, dir_only, anchored, negated in rules:
        if dir_only and not is_dir:
            continue
        if _match_gitignore_pattern(rel_posix, name, pattern, anchored):
            ignored = not negated
    return ignored


def pack_local_path_to_tar_gz(
    source_path: Path | str,
    *,
    excludes: Sequence[str] = DEFAULT_STAGE_EXCLUDES,
    max_files: int = DEFAULT_MAX_STAGE_FILES,
    max_unpacked_bytes: int = DEFAULT_MAX_UNPACKED_BYTES,
    respect_gitignore: bool = True,
) -> tuple[bytes, list[dict[str, Any]]]:
    """Pack a local file or directory into a deterministic `.tar.gz`, skipping caches, `.gitignore`, and escaping symlinks."""
    src = Path(source_path)
    if not src.exists():
        raise JobStageError(f"Source path not found: {source_path}", code="SOURCE_NOT_FOUND")

    entries: list[tuple[str, bytes, int]] = []
    total_unpacked = 0

    if src.is_file():
        rel = validate_stage_relpath(src.name)
        data = src.read_bytes()
        if len(data) > max_unpacked_bytes:
            raise JobStageError(
                f"File size exceeds limit ({max_unpacked_bytes} bytes)",
                code="STAGE_UNPACKED_TOO_LARGE",
                http_status=413,
            )
        st_mode = src.stat().st_mode
        mode = 0o755 if (os.name != "nt" and (st_mode & stat.S_IXUSR)) else 0o644
        entries.append((rel, data, mode))
        return _write_deterministic_tar_gz_entries(entries)

    if not src.is_dir():
        raise JobStageError(f"Source path must be a regular file or directory: {source_path}", code="INVALID_SOURCE")

    root_real = os.path.realpath(str(src))
    gitignore_rules = _parse_gitignore_file(Path(root_real) / ".gitignore") if respect_gitignore else []

    for dirpath, dirnames, filenames in os.walk(root_real, topdown=True, followlinks=False):
        # Prune excluded, gitignored, or symlinked subdirectories in-place
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if _is_excluded_name(dname, excludes):
                continue
            full_d = os.path.join(dirpath, dname)
            if os.path.islink(full_d):
                continue
            rel_d = os.path.relpath(full_d, root_real).replace("\\", "/")
            if gitignore_rules and _is_gitignored(rel_d, True, gitignore_rules):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if _is_excluded_name(fname, excludes):
                continue
            full_f = os.path.join(dirpath, fname)
            rel_os = os.path.relpath(full_f, root_real)
            rel_posix = rel_os.replace("\\", "/")
            if gitignore_rules and _is_gitignored(rel_posix, False, gitignore_rules):
                continue
            if os.path.islink(full_f):
                # Skip symlinks that escape the source root, point to dirs/specials, or are broken
                real_target = os.path.realpath(full_f)
                try:
                    within = os.path.commonpath([root_real, real_target]) == root_real
                except ValueError:
                    within = False
                if not within or not os.path.isfile(real_target):
                    continue
                target_path = real_target
            else:
                if not os.path.isfile(full_f):
                    continue
                target_path = full_f

            rel = validate_stage_relpath(rel_posix)

            if len(entries) + 1 > max_files:
                raise JobStageError(
                    f"Source file count exceeds limit ({max_files})",
                    code="TOO_MANY_STAGE_FILES",
                    http_status=413,
                )
            st = os.stat(target_path)
            if not stat.S_ISREG(st.st_mode):
                continue
            if total_unpacked + st.st_size > max_unpacked_bytes:
                raise JobStageError(
                    f"Unpacked source size exceeds limit ({max_unpacked_bytes} bytes)",
                    code="STAGE_UNPACKED_TOO_LARGE",
                    http_status=413,
                )
            data = Path(target_path).read_bytes()
            total_unpacked += len(data)
            if total_unpacked > max_unpacked_bytes:
                raise JobStageError(
                    f"Unpacked source size exceeds limit ({max_unpacked_bytes} bytes)",
                    code="STAGE_UNPACKED_TOO_LARGE",
                    http_status=413,
                )
            mode = 0o755 if (os.name != "nt" and (st.st_mode & stat.S_IXUSR)) else 0o644
            entries.append((rel, data, mode))

    if not entries:
        raise JobStageError(f"No regular files found under {source_path}", code="EMPTY_STAGE")

    return _write_deterministic_tar_gz_entries(entries)


def _sanitize_label(raw_label: str) -> str:
    clean = str(raw_label or "").strip()
    if _has_control_or_bidi(clean):
        raise JobStageError("label must not contain control or bidi characters", code="INVALID_STAGE_LABEL")
    return clean[:_MAX_LABEL_LEN]


class JobStageStore:
    """Thread-safe content-addressed stage store backed by SQLite WAL, atomic blobs, and HMAC tokens."""

    def __init__(
        self,
        stage_dir: str | Path,
        *,
        max_stage_bytes: int = DEFAULT_MAX_STAGE_BYTES,
        max_unpacked_bytes: int = DEFAULT_MAX_UNPACKED_BYTES,
        max_files: int = DEFAULT_MAX_STAGE_FILES,
        default_ttl_s: int = DEFAULT_STAGE_TTL_S,
    ) -> None:
        self.stage_dir = Path(stage_dir)
        self.blobs_dir = self.stage_dir / "blobs"
        self.tmp_dir = self.stage_dir / ".tmp"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.max_stage_bytes = max(1024, int(max_stage_bytes))
        self.max_unpacked_bytes = max(1024, int(max_unpacked_bytes))
        self.max_files = max(1, int(max_files))
        self.default_ttl_s = max(60, int(default_ttl_s))

        self._lock = threading.RLock()
        self._hmac_key = self._load_or_create_hmac_key()

        self.db_path = self.stage_dir / "stages.db"
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS job_stages (
                    stage_id TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    file_count INTEGER NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    files_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_job_stages_expires
                    ON job_stages (expires_at);
                CREATE INDEX IF NOT EXISTS idx_job_stages_creator
                    ON job_stages (created_by, created_at DESC);
                CREATE TABLE IF NOT EXISTS stage_job_refs (
                    stage_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (stage_id, job_id)
                );
                CREATE INDEX IF NOT EXISTS idx_stage_job_refs_job
                    ON stage_job_refs (job_id);
                """
            )
            self._conn.commit()

    def _load_or_create_hmac_key(self) -> bytes:
        key_path = self.stage_dir / ".stage_hmac_key"
        if key_path.is_file():
            raw = key_path.read_bytes()
            if len(raw) >= 32:
                return raw[:32]
        secret = secrets.token_bytes(32)
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            fd = os.open(str(key_path), flags, 0o600)
            try:
                os.write(fd, secret)
                os.fsync(fd)
            finally:
                os.close(fd)
            if os.name != "nt":
                try:
                    os.chmod(str(key_path), 0o600)
                except OSError:
                    pass
            return secret
        except FileExistsError:
            raw = key_path.read_bytes()
            if len(raw) >= 32:
                return raw[:32]
            # Corrupt/truncated key file -> atomically replace
            tmp_key = self.stage_dir / f".stage_hmac_key.{secrets.token_hex(6)}.tmp"
            tmp_key.write_bytes(secret)
            if os.name != "nt":
                try:
                    os.chmod(str(tmp_key), 0o600)
                except OSError:
                    pass
            os.replace(str(tmp_key), str(key_path))
            return secret

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _blob_path_for(self, stage_id: str) -> Path:
        return self.blobs_dir / f"{stage_id}.tar.gz"

    @staticmethod
    def _row_to_public_dict(row: sqlite3.Row, *, deduplicated: bool | None = None) -> dict[str, Any]:
        try:
            files = json.loads(row["files_json"] or "[]")
            if not isinstance(files, list):
                files = []
        except ValueError:
            files = []
        out: dict[str, Any] = {
            "stageId": str(row["stage_id"]),
            "sha256": str(row["sha256"]),
            "sizeBytes": int(row["size_bytes"]),
            "fileCount": int(row["file_count"]),
            "label": str(row["label"] or ""),
            "createdBy": str(row["created_by"] or ""),
            "createdAt": int(row["created_at"]),
            "expiresAt": int(row["expires_at"]),
            "files": files,
        }
        if deduplicated is not None:
            out["deduplicated"] = bool(deduplicated)
        return out

    def stage_archive_file(
        self,
        tmp_archive_path: Path | str,
        *,
        created_by: str,
        label: str = "",
        expected_sha256: str = "",
        ttl_s: int | None = None,
    ) -> dict[str, Any]:
        src_path = Path(tmp_archive_path)
        clean_label = _sanitize_label(label)
        clean_creator = str(created_by or "unknown").strip()[:128] or "unknown"

        archive_sha, size_bytes, manifest = validate_and_inspect_tar_gz(
            src_path,
            max_stage_bytes=self.max_stage_bytes,
            max_unpacked_bytes=self.max_unpacked_bytes,
            max_files=self.max_files,
        )

        if expected_sha256:
            exp = validate_stage_id(expected_sha256.strip().lower())
            if not hmac.compare_digest(archive_sha, exp):
                raise JobStageError(
                    f"Archive SHA-256 mismatch: expected {exp}, got {archive_sha}",
                    code="SHA256_MISMATCH",
                )

        now = int(time.time())
        eff_ttl = max(60, int(ttl_s if ttl_s is not None else self.default_ttl_s))
        new_expires = now + eff_ttl
        blob_path = self._blob_path_for(archive_sha)
        files_json = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM job_stages WHERE stage_id = ?",
                (archive_sha,),
            ).fetchone()
            blob_exists = blob_path.is_file()
            if existing is not None and blob_exists and int(existing["expires_at"]) > now:
                merged_exp = max(int(existing["expires_at"]), new_expires)
                merged_label = str(existing["label"] or "") or clean_label
                self._conn.execute(
                    "UPDATE job_stages SET expires_at = ?, label = ? WHERE stage_id = ?",
                    (merged_exp, merged_label, archive_sha),
                )
                self._conn.commit()
                refreshed = self._conn.execute(
                    "SELECT * FROM job_stages WHERE stage_id = ?",
                    (archive_sha,),
                ).fetchone()
                return self._row_to_public_dict(refreshed, deduplicated=True)

            # Atomically stage blob via same-filesystem `.tmp` dir before `os.replace`
            tmp_dst: str | None = None
            try:
                self.tmp_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=str(self.tmp_dir),
                    prefix=f".{archive_sha[:12]}.",
                    suffix=".tmp",
                    delete=False,
                ) as tf:
                    tmp_dst = tf.name
                    with open(src_path, "rb") as sf:
                        while True:
                            chunk = sf.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            tf.write(chunk)
                    tf.flush()
                    try:
                        os.fsync(tf.fileno())
                    except OSError:
                        pass
                if os.name != "nt":
                    try:
                        os.chmod(tmp_dst, 0o600)
                    except OSError:
                        pass
                try:
                    os.replace(tmp_dst, str(blob_path))
                    tmp_dst = None
                except OSError:
                    # On Windows, concurrent os.replace on identical content-addressed blob can race;
                    # if destination blob is already present with matching byte size, treat as committed.
                    if blob_path.is_file() and blob_path.stat().st_size == size_bytes:
                        pass
                    else:
                        raise
            finally:
                if tmp_dst is not None:
                    try:
                        os.unlink(tmp_dst)
                    except OSError:
                        pass

            # TOCTOU-safe concurrent insert: INSERT OR IGNORE detects a simultaneous uploader cleanly
            deduplicated = False
            try:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO job_stages (
                        stage_id, sha256, size_bytes, file_count, label,
                        created_by, created_at, expires_at, files_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        archive_sha,
                        archive_sha,
                        size_bytes,
                        len(manifest),
                        clean_label,
                        clean_creator,
                        now,
                        new_expires,
                        files_json,
                    ),
                )
                inserted = cur.rowcount > 0
            except sqlite3.IntegrityError:
                inserted = False

            if not inserted:
                raced = self._conn.execute(
                    "SELECT * FROM job_stages WHERE stage_id = ?",
                    (archive_sha,),
                ).fetchone()
                if raced is not None and int(raced["expires_at"]) > now:
                    merged_exp = max(int(raced["expires_at"]), new_expires)
                    merged_label = str(raced["label"] or "") or clean_label
                    self._conn.execute(
                        "UPDATE job_stages SET expires_at = ?, label = ? WHERE stage_id = ?",
                        (merged_exp, merged_label, archive_sha),
                    )
                    deduplicated = True
                else:
                    self._conn.execute(
                        """
                        UPDATE job_stages SET
                            sha256 = ?, size_bytes = ?, file_count = ?, label = ?,
                            created_by = ?, created_at = ?, expires_at = ?, files_json = ?
                        WHERE stage_id = ?
                        """,
                        (
                            archive_sha,
                            size_bytes,
                            len(manifest),
                            clean_label,
                            clean_creator,
                            now,
                            new_expires,
                            files_json,
                            archive_sha,
                        ),
                    )
                    deduplicated = False

            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM job_stages WHERE stage_id = ?",
                (archive_sha,),
            ).fetchone()
            return self._row_to_public_dict(row, deduplicated=deduplicated)

    def stage_archive_bytes(
        self,
        raw: bytes,
        *,
        created_by: str,
        label: str = "",
        expected_sha256: str = "",
        ttl_s: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise JobStageError("Archive payload must be bytes", code="INVALID_ARCHIVE")
        raw_bytes = bytes(raw)
        if len(raw_bytes) == 0:
            raise JobStageError("Archive payload is empty", code="EMPTY_ARCHIVE")
        if len(raw_bytes) > self.max_stage_bytes:
            raise JobStageError(
                f"Archive size {len(raw_bytes)} exceeds limit ({self.max_stage_bytes} bytes)",
                code="STAGE_TOO_LARGE",
                http_status=413,
            )
        tmp_path: str | None = None
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(self.tmp_dir),
                prefix=".upload.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = tf.name
                tf.write(raw_bytes)
                tf.flush()
            return self.stage_archive_file(
                Path(tmp_path),
                created_by=created_by,
                label=label,
                expected_sha256=expected_sha256,
                ttl_s=ttl_s,
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def stage_files(
        self,
        files: Sequence[Mapping[str, Any]],
        *,
        created_by: str,
        label: str = "",
        ttl_s: int | None = None,
    ) -> dict[str, Any]:
        archive_bytes, _manifest = build_deterministic_tar_gz(
            files,
            max_files=self.max_files,
            max_unpacked_bytes=self.max_unpacked_bytes,
        )
        return self.stage_archive_bytes(
            archive_bytes,
            created_by=created_by,
            label=label,
            ttl_s=ttl_s,
        )

    def _has_active_ref_locked(self, stage_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM stage_job_refs WHERE stage_id = ? LIMIT 1",
            (stage_id,),
        ).fetchone()
        return row is not None

    def stage_exists(self, stage_id: str, *, extend_ttl_s: int | None = None) -> bool:
        """Zero-upload pre-check: returns True if live stage + blob exist, refreshing `expires_at` on hit."""
        if not isinstance(stage_id, str):
            return False
        clean_id = stage_id.strip()
        if not STAGE_ID_RE.fullmatch(clean_id):
            return False
        now = int(time.time())
        eff_ttl = max(60, int(extend_ttl_s if extend_ttl_s is not None else self.default_ttl_s))
        with self._lock:
            row = self._conn.execute(
                "SELECT expires_at FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return False
            if int(row["expires_at"]) <= now and not self._has_active_ref_locked(clean_id):
                return False
            if not self._blob_path_for(clean_id).is_file():
                return False
            new_exp = max(int(row["expires_at"]), now + eff_ttl)
            self._conn.execute(
                "UPDATE job_stages SET expires_at = ? WHERE stage_id = ?",
                (new_exp, clean_id),
            )
            self._conn.commit()
            return True

    def pin_stage_for_job(self, stage_id: str, job_id: str) -> bool:
        """Pin `stage_id` for a pending/running `job_id` so GC cannot evict it before execution."""
        clean_id = validate_stage_id(stage_id)
        clean_job = str(job_id or "").strip()
        if not clean_job:
            raise JobStageError("job_id must be a non-empty string", code="INVALID_JOB_ID")
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None or not self._blob_path_for(clean_id).is_file():
                return False
            self._conn.execute(
                """
                INSERT OR REPLACE INTO stage_job_refs (stage_id, job_id, created_at)
                VALUES (?, ?, ?)
                """,
                (clean_id, clean_job, float(time.time())),
            )
            self._conn.commit()
            return True

    def unpin_job(self, job_id: str) -> int:
        """Remove all stage pins held by `job_id` once the job completes or is cancelled."""
        clean_job = str(job_id or "").strip()
        if not clean_job:
            return 0
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM stage_job_refs WHERE job_id = ?",
                (clean_job,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def list_pinned_jobs(self, stage_id: str) -> list[str]:
        clean_id = validate_stage_id(stage_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM stage_job_refs WHERE stage_id = ? ORDER BY created_at ASC, job_id ASC",
                (clean_id,),
            ).fetchall()
        return [str(r["job_id"]) for r in rows]

    def get_stage(self, stage_id: str, *, include_expired: bool = False) -> dict[str, Any] | None:
        clean_id = validate_stage_id(stage_id)
        now = int(time.time())
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            if not include_expired and int(row["expires_at"]) <= now and not self._has_active_ref_locked(clean_id):
                return None
        if not self._blob_path_for(clean_id).is_file():
            return None
        return self._row_to_public_dict(row)

    def get_stage_blob_path(self, stage_id: str) -> Path | None:
        clean_id = validate_stage_id(stage_id)
        now = int(time.time())
        with self._lock:
            row = self._conn.execute(
                "SELECT expires_at FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            if int(row["expires_at"]) <= now and not self._has_active_ref_locked(clean_id):
                return None
        blob_path = self._blob_path_for(clean_id)
        if not blob_path.is_file():
            return None
        return blob_path

    def list_stages(
        self,
        *,
        created_by: str | None = None,
        include_expired: bool = False,
    ) -> list[dict[str, Any]]:
        now = int(time.time())
        clauses: list[str] = []
        params: list[Any] = []
        if created_by is not None and str(created_by).strip():
            clauses.append("created_by = ?")
            params.append(str(created_by).strip())
        if not include_expired:
            clauses.append("(expires_at > ? OR EXISTS (SELECT 1 FROM stage_job_refs r WHERE r.stage_id = job_stages.stage_id))")
            params.append(now)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM job_stages {where_sql} ORDER BY created_at DESC, stage_id ASC",
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            if not self._blob_path_for(str(row["stage_id"])).is_file():
                continue
            out.append(self._row_to_public_dict(row))
        return out

    def delete_stage(self, stage_id: str) -> bool:
        clean_id = validate_stage_id(stage_id)
        blob_path = self._blob_path_for(clean_id)
        with self._lock:
            self._conn.execute("DELETE FROM stage_job_refs WHERE stage_id = ?", (clean_id,))
            cur = self._conn.execute("DELETE FROM job_stages WHERE stage_id = ?", (clean_id,))
            self._conn.commit()
            removed_row = cur.rowcount > 0
            removed_blob = False
            try:
                blob_path.unlink()
                removed_blob = True
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return bool(removed_row or removed_blob)

    def cleanup_expired(
        self,
        *,
        now: int | None = None,
        active_job_ids: set[str] | None = None,
        max_ref_retention_s: int = DEFAULT_MAX_REF_RETENTION_S,
        min_ref_age_s: float = 0.0,
    ) -> int:
        """Garbage-collect expired stages while preserving any stage pinned by active/pending jobs."""
        cutoff = int(time.time()) if now is None else int(now)
        grace_age = max(0.0, float(min_ref_age_s))
        with self._lock:
            ref_rows = self._conn.execute(
                "SELECT stage_id, job_id, created_at FROM stage_job_refs"
            ).fetchall()
            protected_ids: set[str] = set()
            stale_ref_jobs: list[tuple[str, str]] = []

            if active_job_ids is not None:
                active_clean = {str(j).strip() for j in active_job_ids if str(j).strip()}
                for r in ref_rows:
                    sid = str(r["stage_id"])
                    jid = str(r["job_id"])
                    ref_age = float(cutoff) - float(r["created_at"])
                    if jid in active_clean or (grace_age > 0.0 and ref_age < grace_age):
                        protected_ids.add(sid)
                    else:
                        stale_ref_jobs.append((sid, jid))
            else:
                ref_cutoff = float(cutoff) - max(60, int(max_ref_retention_s))
                for r in ref_rows:
                    sid = str(r["stage_id"])
                    jid = str(r["job_id"])
                    if float(r["created_at"]) > ref_cutoff:
                        protected_ids.add(sid)
                    else:
                        stale_ref_jobs.append((sid, jid))

            if stale_ref_jobs:
                self._conn.executemany(
                    "DELETE FROM stage_job_refs WHERE stage_id = ? AND job_id = ?",
                    stale_ref_jobs,
                )

            rows = self._conn.execute(
                "SELECT stage_id FROM job_stages WHERE expires_at <= ?",
                (cutoff,),
            ).fetchall()
            expired_ids = [str(r["stage_id"]) for r in rows if str(r["stage_id"]) not in protected_ids]
            if expired_ids:
                placeholders = ",".join("?" for _ in expired_ids)
                self._conn.execute(
                    f"DELETE FROM stage_job_refs WHERE stage_id IN ({placeholders})",
                    expired_ids,
                )
                self._conn.execute(
                    f"DELETE FROM job_stages WHERE stage_id IN ({placeholders})",
                    expired_ids,
                )
            self._conn.commit()

            for sid in expired_ids:
                try:
                    self._blob_path_for(sid).unlink(missing_ok=True)
                except OSError:
                    pass
            # Sweep stale temporary files older than 1 hour from both `.tmp/` and `blobs/`
            stale_tmp_cutoff = cutoff - 3600
            for scan_dir in (self.tmp_dir, self.blobs_dir):
                try:
                    if not scan_dir.is_dir():
                        continue
                    for entry in scan_dir.iterdir():
                        if entry.name.endswith(".tmp") and entry.is_file():
                            try:
                                if entry.stat().st_mtime <= stale_tmp_cutoff:
                                    entry.unlink(missing_ok=True)
                            except OSError:
                                pass
                except OSError:
                    pass
        return len(expired_ids)

    def issue_download_token(self, stage_id: str, *, ttl_s: int = 86400) -> str:
        """Issue an HMAC-SHA256 download token strictly scoped to `stage_id`."""
        clean_id = validate_stage_id(stage_id)
        eff_ttl = max(1, int(ttl_s))
        exp = int(time.time()) + eff_ttl
        payload = f"{clean_id}.{exp}".encode("ascii")
        mac = hmac.new(self._hmac_key, payload, hashlib.sha256).hexdigest()
        return f"{clean_id}.{exp}.{mac}"

    def verify_download_token(
        self,
        token: str,
        expected_stage_id: str,
        *,
        now: int | None = None,
    ) -> bool:
        """Verify scoped HMAC-SHA256 download token in constant time."""
        if not isinstance(token, str) or not isinstance(expected_stage_id, str):
            return False
        clean_expected = expected_stage_id.strip()
        if not STAGE_ID_RE.fullmatch(clean_expected):
            return False
        parts = token.strip().split(".")
        if len(parts) != 3:
            return False
        tok_stage_id, exp_str, tok_mac = parts
        if not hmac.compare_digest(tok_stage_id, clean_expected):
            return False
        if not exp_str.isdigit() or len(tok_mac) != 64:
            return False
        now_ts = int(time.time()) if now is None else int(now)
        if int(exp_str) < now_ts:
            return False
        payload = f"{tok_stage_id}.{exp_str}".encode("ascii")
        expected_mac = hmac.new(self._hmac_key, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(tok_mac.lower(), expected_mac)


def build_staged_job_command(
    *,
    user_command: str,
    stage_id: str,
    stage_target_dir: str | None = None,
) -> str:
    """Wrap `user_command` in a pure POSIX `/bin/sh` content-addressed pull + cache + SHA-256 verify bootstrap.

    Environment contract expected by the wrapper:
    - `REXP_STAGE_URLS`: space- or comma-separated candidate Hub base URLs
    - `REXP_STAGE_TOKEN`: scoped HMAC download token (passed via `curl -K -` stdin so it NEVER appears in `ps` argv)
    - `REXP_STAGE_SHA256`: expected archive SHA-256 (defaults to `stage_id`)
    - `REXP_STAGE_INSECURE_TLS`: optional `"1"` to pass `-k` to `curl` for self-signed TLS
    """
    clean_stage_id = validate_stage_id(stage_id)
    clean_target_dir = validate_stage_target_dir(stage_target_dir)
    if not isinstance(user_command, str) or not user_command.strip() or "\x00" in user_command:
        raise JobStageError("user_command must be a non-empty string without NUL bytes", code="INVALID_COMMAND")

    q_stage_id = shlex.quote(clean_stage_id)
    if clean_target_dir is not None:
        q_target = shlex.quote(clean_target_dir)
        work_dir_block = f"_rexp_work_dir={q_target}"
    else:
        work_dir_block = (
            'if [ -d /root/autodl-tmp ] && [ -w /root/autodl-tmp ]; then\n'
            '  _rexp_work_dir="/root/autodl-tmp/rexp-jobs/${_rexp_uid}/${SLURM_JOB_ID:-$$}"\n'
            'else\n'
            '  _rexp_work_dir="${TMPDIR:-/tmp}/rexp-jobs-${_rexp_uid}/${SLURM_JOB_ID:-$$}"\n'
            'fi'
        )

    return (
        f"_rexp_stage_id={q_stage_id}\n"
        '_rexp_expect_sha="${REXP_STAGE_SHA256:-$_rexp_stage_id}"\n'
        '_rexp_uid="${USER:-$(id -u 2>/dev/null || echo user)}"\n'
        'if [ -d /root/autodl-tmp ] && [ -w /root/autodl-tmp ]; then\n'
        '  _rexp_cache_dir="/root/autodl-tmp/.rexp-stage-cache-${_rexp_uid}"\n'
        'else\n'
        '  _rexp_cache_dir="${TMPDIR:-/tmp}/.rexp-stage-cache-${_rexp_uid}"\n'
        'fi\n'
        'mkdir -p "$_rexp_cache_dir" || exit 1\n'
        '_rexp_cached_tgz="${_rexp_cache_dir}/${_rexp_expect_sha}.tar.gz"\n'
        '_rexp_need_dl=1\n'
        'if [ -f "$_rexp_cached_tgz" ]; then\n'
        '  _rexp_got_sha="$(sha256sum "$_rexp_cached_tgz" 2>/dev/null)"\n'
        '  _rexp_got_sha="${_rexp_got_sha%% *}"\n'
        '  if [ "$_rexp_got_sha" = "$_rexp_expect_sha" ]; then\n'
        '    _rexp_need_dl=0\n'
        '  else\n'
        '    rm -f "$_rexp_cached_tgz"\n'
        '  fi\n'
        'fi\n'
        'if [ "$_rexp_need_dl" -eq 1 ]; then\n'
        '  _rexp_ensure_cached() {\n'
        '    if [ -f "$_rexp_cached_tgz" ]; then\n'
        '      _rexp_got_sha="$(sha256sum "$_rexp_cached_tgz" 2>/dev/null)"\n'
        '      _rexp_got_sha="${_rexp_got_sha%% *}"\n'
        '      if [ "$_rexp_got_sha" = "$_rexp_expect_sha" ]; then\n'
        '        return 0\n'
        '      fi\n'
        '      rm -f "$_rexp_cached_tgz"\n'
        '    fi\n'
        '    if [ -n "${REXP_STAGE_TOKEN:-}" ]; then\n'
        '      case "$REXP_STAGE_TOKEN" in\n'
        '        *\'"\'*|*\'\\\'*) echo "[rexp-stage] ERROR: invalid stage token characters" >&2; return 1 ;;\n'
        '      esac\n'
        '    fi\n'
        '    _rexp_dl_ok=0\n'
        '    _rexp_tls_flag=""\n'
        '    if [ "${REXP_STAGE_INSECURE_TLS:-0}" = "1" ]; then _rexp_tls_flag="-k"; fi\n'
        '    _rexp_tmp_tgz="$(mktemp "${_rexp_cache_dir}/.tmp.XXXXXX" 2>/dev/null || printf \'%s/.tmp.%s\' "$_rexp_cache_dir" "$$")"\n'
        '    _rexp_urls="${REXP_STAGE_URLS:-}"\n'
        '    while [ -n "$_rexp_urls" ]; do\n'
        '      case "$_rexp_urls" in\n'
        '        " "*) _rexp_urls="${_rexp_urls# }"; continue ;;\n'
        '        ","*) _rexp_urls="${_rexp_urls#,}"; continue ;;\n'
        '        "\t"*) _rexp_urls="${_rexp_urls#\t}"; continue ;;\n'
        '      esac\n'
        '      _rexp_raw_url="${_rexp_urls%%[ ,\t]*}"\n'
        '      [ -n "$_rexp_raw_url" ] || break\n'
        '      _rexp_urls="${_rexp_urls#"$_rexp_raw_url"}"\n'
        '      _rexp_base="${_rexp_raw_url%/}"\n'
        '      [ -n "$_rexp_base" ] || continue\n'
        '      case "$_rexp_base" in *\'"\'*|*\'\\\'*) continue ;; esac\n'
        '      rm -f "$_rexp_tmp_tgz"\n'
        '      if {\n'
        '        printf \'url = "%s/api/plugins/jobs/stages/%s/download"\\n\' "$_rexp_base" "$_rexp_stage_id"\n'
        '        if [ -n "${REXP_STAGE_TOKEN:-}" ]; then\n'
        '          printf \'header = "Authorization: Bearer %s"\\n\' "$REXP_STAGE_TOKEN"\n'
        '        fi\n'
        '      } | curl -fsSL --connect-timeout 10 --max-time 300 $_rexp_tls_flag -K - -o "$_rexp_tmp_tgz"; then\n'
        '        _rexp_got_sha="$(sha256sum "$_rexp_tmp_tgz" 2>/dev/null)"\n'
        '        _rexp_got_sha="${_rexp_got_sha%% *}"\n'
        '        if [ "$_rexp_got_sha" = "$_rexp_expect_sha" ]; then\n'
        '          mv -f "$_rexp_tmp_tgz" "$_rexp_cached_tgz" || { rm -f "$_rexp_tmp_tgz"; return 1; }\n'
        '          _rexp_dl_ok=1\n'
        '          break\n'
        '        else\n'
        '          echo "[rexp-stage] ERROR: SHA-256 mismatch from ${_rexp_base} (expected ${_rexp_expect_sha}, got ${_rexp_got_sha})" >&2\n'
        '          rm -f "$_rexp_tmp_tgz"\n'
        '        fi\n'
        '      fi\n'
        '    done\n'
        '    rm -f "$_rexp_tmp_tgz"\n'
        '    if [ "$_rexp_dl_ok" -ne 1 ]; then\n'
        '      echo "[rexp-stage] ERROR: failed to download and verify stage ${_rexp_stage_id}" >&2\n'
        '      return 1\n'
        '    fi\n'
        '    return 0\n'
        '  }\n'
        '  if command -v flock >/dev/null 2>&1; then\n'
        '    ( flock 9 || exit 1; _rexp_ensure_cached ) 9>"${_rexp_cached_tgz}.lock" || exit 1\n'
        '  else\n'
        '    _rexp_ensure_cached || exit 1\n'
        '  fi\n'
        '  unset -f _rexp_ensure_cached\n'
        'fi\n'
        f"{work_dir_block}\n"
        'mkdir -p "$_rexp_work_dir" || exit 1\n'
        'tar -xzf "$_rexp_cached_tgz" -C "$_rexp_work_dir" || exit 1\n'
        'unset REXP_STAGE_TOKEN\n'
        'export REXP_STAGED_DIR="$_rexp_work_dir"\n'
        'cd "$_rexp_work_dir" || exit 1\n'
        f"{user_command}"
    )
