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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
import secrets
import shlex
import socket
import sqlite3
import stat
import tarfile
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable, Mapping, Sequence
from urllib.parse import urlsplit
import zlib

DEFAULT_MAX_STAGE_BYTES = 256 * 1024 * 1024  # 256 MiB compressed archive limit
DEFAULT_MAX_UNPACKED_BYTES = 1024 * 1024 * 1024  # 1 GiB unpacked limit
DEFAULT_MAX_STAGE_FILES = 10_000
MIN_STAGE_TTL_S = 60
MAX_STAGE_TTL_S = 30 * 86400  # 2,592,000 seconds (30 days)
DEFAULT_STAGE_TTL_S = 7 * 86400  # 7 days
DEFAULT_MAX_REF_RETENTION_S = 30 * 86400  # 30 days max queue retention when active_job_ids is omitted
STAGE_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_STAGE_DOWNLOAD_TOKEN_RE = re.compile(r"^[0-9a-f]{64}\.[0-9]+\.[0-9a-f]{64}$")
_STAGE_ONLY_DOWNLOAD_PATH_RE = re.compile(r"^/api/plugins/jobs/stages/([0-9a-f]{64})/download$")

DEFAULT_STAGE_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".ssh",
    ".env",
    ".env.*",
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
_STAGE_TARGET_FORBIDDEN_CHARS = frozenset(",:;|&$`()<>\n\r'\"\\!*?{}[]~")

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


def validate_stage_ttl(raw_ttl: Any, *, default: int = DEFAULT_STAGE_TTL_S) -> int:
    """Strictly validate stage TTL in seconds within `[MIN_STAGE_TTL_S, MAX_STAGE_TTL_S]`."""
    if raw_ttl is None:
        return int(default)
    if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
        raise JobStageError(
            f"ttlSeconds must be an integer between {MIN_STAGE_TTL_S} and {MAX_STAGE_TTL_S}",
            code="INVALID_TTL",
            http_status=400,
        )
    if raw_ttl < MIN_STAGE_TTL_S or raw_ttl > MAX_STAGE_TTL_S:
        raise JobStageError(
            f"ttlSeconds {raw_ttl} out of allowed range ({MIN_STAGE_TTL_S}..{MAX_STAGE_TTL_S})",
            code="INVALID_TTL",
            http_status=400,
        )
    return int(raw_ttl)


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
    if any(ch in _STAGE_TARGET_FORBIDDEN_CHARS for ch in text):
        raise JobStageError(
            f"stageTargetDir contains forbidden punctuation or shell metacharacters: {raw_dir!r}",
            code="INVALID_STAGE_TARGET_DIR",
        )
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
                        "md5": hashlib.md5(data, usedforsecurity=False).hexdigest(),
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
        has_b64_camel = "contentBase64" in entry and entry["contentBase64"] is not None
        has_b64_snake = "content_base64" in entry and entry["content_base64"] is not None
        if has_b64_camel and has_b64_snake and entry["contentBase64"] != entry["content_base64"]:
            raise JobStageError(
                f"File {rel!r} has conflicting duplicate keys 'contentBase64' and 'content_base64'",
                code="INVALID_STAGE_CONTENT",
            )
        has_b64 = has_b64_camel or has_b64_snake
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
            raw_b64 = entry["contentBase64"] if has_b64_camel else entry["content_base64"]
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
        raw_executable = entry.get("executable")
        if raw_executable is not None and not isinstance(raw_executable, bool):
            raise ValueError(f"File {rel!r} 'executable' must be a boolean")
        raw_mode = entry.get("mode")
        if raw_mode is None or raw_mode == "":
            mode = 0o755 if raw_executable is True else 0o644
        else:
            mode = _parse_safe_file_mode(raw_mode)
        prepared.append((rel, data, mode))

    return _write_deterministic_tar_gz_entries(prepared)


class _BoundedStreamReader:
    """Strictly bounds total uncompressed bytes read from a gzip stream (blocks PAX/GNU header memory bombs).

    Maintains a small trailing window so `tarfile`'s end-of-archive offset can be re-inspected
    in O(1) without rewinding `gzip.GzipFile`.
    """

    _TAIL_WINDOW_BYTES = 4096

    def __init__(self, stream: BinaryIO, *, limit: int, max_unpacked_bytes: int) -> None:
        self._stream = stream
        self._limit = max(1024, int(limit))
        self._max_unpacked_bytes = int(max_unpacked_bytes)
        self._pos = 0
        self._total_read = 0
        self._tail_start = 0
        self._tail = bytearray()
        self._replay = b""

    def _raise_limit(self) -> None:
        raise JobStageError(
            f"Unpacked archive size exceeds limit ({self._max_unpacked_bytes} bytes)",
            code="STAGE_UNPACKED_TOO_LARGE",
            http_status=413,
        )

    def _append_tail(self, data: bytes) -> None:
        if not data:
            return
        self._tail.extend(data)
        overflow = len(self._tail) - self._TAIL_WINDOW_BYTES
        if overflow > 0:
            del self._tail[:overflow]
            self._tail_start += overflow

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        parts: list[bytes] = []
        remaining_req = -1 if (n is None or n < 0) else int(n)

        if self._replay:
            if remaining_req < 0 or remaining_req >= len(self._replay):
                take = self._replay
                self._replay = b""
            else:
                take = self._replay[:remaining_req]
                self._replay = self._replay[remaining_req:]
            parts.append(take)
            self._pos += len(take)
            if remaining_req >= 0:
                remaining_req -= len(take)
                if remaining_req == 0:
                    return take

        while True:
            budget = self._limit - self._total_read
            if budget < 0:
                self._raise_limit()
            if remaining_req < 0:
                to_read = min(_CHUNK_BYTES, budget + 1)
            else:
                if remaining_req == 0:
                    break
                to_read = min(remaining_req, _CHUNK_BYTES, budget + 1)
            chunk = self._stream.read(to_read)
            if not chunk:
                break
            self._total_read += len(chunk)
            if self._total_read > self._limit:
                self._raise_limit()
            self._pos += len(chunk)
            self._append_tail(chunk)
            parts.append(chunk)
            if remaining_req >= 0:
                remaining_req -= len(chunk)
                if remaining_req <= 0:
                    break

        if not parts:
            return b""
        if len(parts) == 1:
            return parts[0]
        return b"".join(parts)

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            target = int(offset)
        elif whence == 1:
            target = self._pos + int(offset)
        else:
            raise JobStageError("Unsupported seek whence in tar stream", code="INVALID_ARCHIVE")
        if target < 0:
            raise JobStageError("Negative seek in tar stream", code="INVALID_ARCHIVE")
        if target == self._pos:
            return self._pos
        if target > self._pos:
            to_skip = target - self._pos
            while to_skip > 0:
                step = min(to_skip, _CHUNK_BYTES)
                chunk = self.read(step)
                if not chunk:
                    break
                to_skip -= len(chunk)
            return self._pos
        # Small backward seek served from bounded in-memory tail window
        tail_end = self._tail_start + len(self._tail)
        if self._tail_start <= target <= tail_end:
            self._replay = bytes(self._tail[target - self._tail_start :])
            self._pos = target
            return self._pos
        raise JobStageError("Invalid non-sequential tar stream", code="INVALID_ARCHIVE")


class _HashingWriter:
    """Pass-through binary writer computing SHA-256 and exact byte count in one streaming pass."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target
        self._hasher = hashlib.sha256()
        self.size_bytes = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        buf = bytes(data)
        written = self._target.write(buf)
        if written:
            self._hasher.update(buf[:written])
            self.size_bytes += written
        return written

    def flush(self) -> None:
        self._target.flush()

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _CountingMemberReader:
    """Streaming wrapper over a tar member's fileobj enforcing unpacked budget and computing file SHA-256 & MD5."""

    def __init__(
        self,
        source: BinaryIO,
        *,
        remaining_budget: int,
        max_unpacked_bytes: int,
    ) -> None:
        self._source = source
        self._remaining_budget = remaining_budget
        self._max_unpacked_bytes = max_unpacked_bytes
        self._hasher = hashlib.sha256()
        self._md5_hasher = hashlib.md5(usedforsecurity=False)
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._source.read(_CHUNK_BYTES if (n is None or n < 0) else min(int(n), _CHUNK_BYTES))
        if not chunk:
            return b""
        self.bytes_read += len(chunk)
        if self.bytes_read > self._remaining_budget:
            raise JobStageError(
                f"Unpacked archive size exceeds limit ({self._max_unpacked_bytes} bytes)",
                code="STAGE_UNPACKED_TOO_LARGE",
                http_status=413,
            )
        self._hasher.update(chunk)
        self._md5_hasher.update(chunk)
        return chunk

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def md5_hexdigest(self) -> str:
        return self._md5_hasher.hexdigest()


def _compute_stream_read_limit(max_unpacked_bytes: int, max_files: int) -> int:
    """Compute bounded total uncompressed stream limit (file payloads + strictly bounded tar header/padding overhead)."""
    overhead_cap = min(max(max_unpacked_bytes // 4, 32768), max(max_files * 1024, 65536), 2 * 1024 * 1024)
    return int(max_unpacked_bytes) + int(overhead_cap)


class _FileSliceReader:
    """Bounded read-only view over `[offset, offset + length)` of a seekable binary file."""

    def __init__(self, fh: BinaryIO, offset: int, length: int) -> None:
        self._fh = fh
        self._rem = int(length)
        self._fh.seek(int(offset))

    def read(self, size: int = -1) -> bytes:
        if self._rem <= 0:
            return b""
        to_read = self._rem if size is None or size < 0 else min(int(size), self._rem)
        chunk = self._fh.read(to_read)
        if not chunk:
            return b""
        self._rem -= len(chunk)
        return chunk


def _inspect_tar_stream(
    stream: BinaryIO,
    *,
    max_unpacked_bytes: int,
    max_files: int,
    repack_out_path: Path | None = None,
) -> tuple[list[dict[str, Any]], str | None, int | None]:
    seen_paths: set[str] = set()
    manifest: list[dict[str, Any]] = []
    total_unpacked = 0
    file_count = 0
    entry_count = 0
    max_entries_total = max(max_files * 2, max_files + 1024)
    stream_limit = _compute_stream_read_limit(max_unpacked_bytes, max_files)

    spool_fh: BinaryIO | None = None
    spooled_entries: list[tuple[str, int, int, int]] = []
    out_fh: BinaryIO | None = None
    hash_writer: _HashingWriter | None = None
    out_gz: gzip.GzipFile | None = None
    out_tf: tarfile.TarFile | None = None

    try:
        if repack_out_path is not None:
            spool_fh = tempfile.TemporaryFile(mode="w+b", dir=str(repack_out_path.parent))

        with gzip.GzipFile(fileobj=stream, mode="rb") as gz_in:
            bounded = _BoundedStreamReader(
                gz_in,
                limit=stream_limit,
                max_unpacked_bytes=max_unpacked_bytes,
            )
            with tarfile.open(fileobj=bounded, mode="r:") as tf:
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
                    reader = _CountingMemberReader(
                        extracted,
                        remaining_budget=max_unpacked_bytes - total_unpacked,
                        max_unpacked_bytes=max_unpacked_bytes,
                    )
                    if spool_fh is not None:
                        # Strip special bits (setuid/setgid/sticky) and world-writable bit; ensure owner read
                        safe_mode = (int(member.mode) & 0o775) | 0o400
                        start_off = spool_fh.tell()
                        while True:
                            chunk = reader.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            spool_fh.write(chunk)
                        spooled_entries.append((rel, safe_mode, start_off, reader.bytes_read))
                    else:
                        while True:
                            chunk = reader.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                    actual_size = reader.bytes_read
                    if actual_size != int(member.size):
                        raise JobStageError(
                            f"Truncated archive member {rel!r}: expected {member.size} bytes, got {actual_size}",
                            code="INVALID_ARCHIVE",
                        )
                    total_unpacked += actual_size
                    manifest.append(
                        {
                            "path": rel,
                            "size": actual_size,
                            "sha256": reader.hexdigest(),
                            "md5": reader.md5_hexdigest(),
                        }
                    )

                # Close Python tarfile vs GNU tar parser differential (P1-8):
                # Python's tarfile silently stops on a mid-archive bad-checksum header instead of raising,
                # whereas GNU tar may skip the bad block and extract hidden trailing entries!
                # Verify that EVERY byte from `tf.offset` to true gzip EOF is strictly NUL (`\x00`).
                bounded.seek(tf.offset)
                while True:
                    tail_chunk = bounded.read(_CHUNK_BYTES)
                    if not tail_chunk:
                        break
                    if tail_chunk.strip(b"\x00"):
                        raise JobStageError(
                            "Archive contains invalid tar header or unexpected trailing non-zero data",
                            code="INVALID_ARCHIVE",
                        )

        if file_count == 0:
            raise JobStageError("Archive contains no regular files", code="EMPTY_STAGE")

        if repack_out_path is not None and spool_fh is not None:
            spooled_entries.sort(key=lambda item: item[0])
            out_fh = open(repack_out_path, "wb")
            hash_writer = _HashingWriter(out_fh)
            out_gz = gzip.GzipFile(filename="", mode="wb", fileobj=hash_writer, compresslevel=6, mtime=0)
            out_tf = tarfile.open(fileobj=out_gz, mode="w", format=tarfile.PAX_FORMAT)
            for rel, safe_mode, start_off, entry_size in spooled_entries:
                clean_info = tarfile.TarInfo(name=rel)
                clean_info.size = int(entry_size)
                clean_info.mode = safe_mode
                clean_info.mtime = 0
                clean_info.uid = 0
                clean_info.gid = 0
                clean_info.uname = ""
                clean_info.gname = ""
                clean_info.type = tarfile.REGTYPE
                out_tf.addfile(clean_info, fileobj=_FileSliceReader(spool_fh, start_off, entry_size))

        if out_tf is not None:
            out_tf.close()
            out_tf = None
        if out_gz is not None:
            out_gz.close()
            out_gz = None
        if out_fh is not None:
            out_fh.flush()
            try:
                os.fsync(out_fh.fileno())
            except OSError:
                pass
            out_fh.close()
            out_fh = None
    except JobStageError:
        raise
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, OSError) as exc:
        raise JobStageError(f"Invalid or corrupt .tar.gz archive: {exc}", code="INVALID_ARCHIVE") from exc
    finally:
        for handle in (out_tf, out_gz, out_fh, spool_fh):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

    if file_count == 0:
        raise JobStageError("Archive contains no regular files", code="EMPTY_STAGE")

    manifest.sort(key=lambda item: item["path"])
    if hash_writer is not None:
        return manifest, hash_writer.hexdigest(), hash_writer.size_bytes
    return manifest, None, None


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
        manifest, _, _ = _inspect_tar_stream(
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
            manifest, _, _ = _inspect_tar_stream(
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
                # Skip symlinks that escape the source root, point to dirs/specials, are broken,
                # or resolve into excluded/sensitive (.git/.ssh/.env) or .gitignore-matched targets.
                real_target = os.path.realpath(full_f)
                try:
                    within = os.path.commonpath([root_real, real_target]) == root_real
                except ValueError:
                    within = False
                if not within or not os.path.isfile(real_target):
                    continue
                target_rel_posix = os.path.relpath(real_target, root_real).replace("\\", "/")
                target_parts = [p for p in target_rel_posix.split("/") if p]
                if not target_parts or any(
                    _is_excluded_name(part, excludes)
                    or part.lower() in (".git", ".ssh", ".env")
                    or part.lower().startswith(".env.")
                    for part in target_parts
                ):
                    continue
                if gitignore_rules:
                    target_ignored = False
                    for idx in range(len(target_parts) - 1):
                        anc_posix = "/".join(target_parts[: idx + 1])
                        if _is_gitignored(anc_posix, True, gitignore_rules):
                            target_ignored = True
                            break
                    if target_ignored or _is_gitignored(target_rel_posix, False, gitignore_rules):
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
        self.default_ttl_s = validate_stage_ttl(default_ttl_s, default=DEFAULT_STAGE_TTL_S)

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
                CREATE TABLE IF NOT EXISTS stage_owners (
                    stage_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    PRIMARY KEY (stage_id, owner)
                );
                CREATE INDEX IF NOT EXISTS idx_stage_owners_owner
                    ON stage_owners (owner, created_at DESC);
                CREATE TABLE IF NOT EXISTS stage_job_refs (
                    stage_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (stage_id, job_id)
                );
                CREATE INDEX IF NOT EXISTS idx_stage_job_refs_job
                    ON stage_job_refs (job_id);
                INSERT OR IGNORE INTO stage_owners (stage_id, owner, label, created_at)
                SELECT stage_id, created_by, label, created_at
                FROM job_stages
                WHERE created_by != '';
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
    def _row_to_public_dict(
        row: sqlite3.Row,
        *,
        deduplicated: bool | None = None,
        owner_override: str | None = None,
        label_override: str | None = None,
        created_at_override: int | None = None,
    ) -> dict[str, Any]:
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
            "label": str(row["label"] or "") if label_override is None else str(label_override),
            "createdBy": str(row["created_by"] or "") if owner_override is None else str(owner_override),
            "createdAt": int(row["created_at"]) if created_at_override is None else int(created_at_override),
            "expiresAt": int(row["expires_at"]),
            "files": files,
        }
        if deduplicated is not None:
            out["deduplicated"] = bool(deduplicated)
        return out

    def _upsert_stage_owner_locked(
        self,
        stage_id: str,
        owner: str,
        label: str,
        now: int,
    ) -> tuple[str, int]:
        """Add or refresh an owner entry in `stage_owners`, returning `(effective_label, effective_created_at)`."""
        existing_own = self._conn.execute(
            "SELECT label, created_at FROM stage_owners WHERE stage_id = ? AND owner = ?",
            (stage_id, owner),
        ).fetchone()
        if existing_own is not None:
            eff_label = str(existing_own["label"] or "") or label
            eff_created = int(existing_own["created_at"])
            if eff_label != str(existing_own["label"] or ""):
                self._conn.execute(
                    "UPDATE stage_owners SET label = ? WHERE stage_id = ? AND owner = ?",
                    (eff_label, stage_id, owner),
                )
            return eff_label, eff_created
        self._conn.execute(
            """
            INSERT INTO stage_owners (stage_id, owner, label, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (stage_id, owner, label, now),
        )
        return label, now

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
        eff_ttl = validate_stage_ttl(ttl_s, default=self.default_ttl_s)

        if not src_path.is_file():
            raise JobStageError(f"Archive file not found: {src_path}", code="ARCHIVE_NOT_FOUND")

        # Validate raw uploaded archive size & optional transport SHA-256, then stream-validate & repack
        # into a clean deterministic `.tar.gz` (stripping special bits & eliminating tar parser differentials).
        raw_hasher = hashlib.sha256()
        raw_size = 0
        repack_tmp: str | None = None
        try:
            with open(src_path, "rb") as sf:
                while True:
                    chunk = sf.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    raw_size += len(chunk)
                    if raw_size > self.max_stage_bytes:
                        raise JobStageError(
                            f"Archive size exceeds limit ({self.max_stage_bytes} bytes)",
                            code="STAGE_TOO_LARGE",
                            http_status=413,
                        )
                    raw_hasher.update(chunk)
                if raw_size <= 0:
                    raise JobStageError("Archive is empty", code="EMPTY_ARCHIVE")
                raw_sha = raw_hasher.hexdigest()
                if expected_sha256:
                    exp = validate_stage_id(expected_sha256.strip().lower())
                    if not hmac.compare_digest(raw_sha, exp):
                        raise JobStageError(
                            f"Archive SHA-256 mismatch: expected {exp}, got {raw_sha}",
                            code="SHA256_MISMATCH",
                        )

                self.tmp_dir.mkdir(parents=True, exist_ok=True)
                fd_tmp, repack_tmp = tempfile.mkstemp(
                    prefix=f".repack.{raw_sha[:12]}.",
                    suffix=".tmp",
                    dir=str(self.tmp_dir),
                )
                os.close(fd_tmp)
                sf.seek(0)
                manifest, repacked_sha, repacked_size = _inspect_tar_stream(
                    sf,
                    max_unpacked_bytes=self.max_unpacked_bytes,
                    max_files=self.max_files,
                    repack_out_path=Path(repack_tmp),
                )
            if repacked_sha is None or repacked_size is None:
                raise JobStageError("Failed to repack staged archive", code="INVALID_ARCHIVE")
            if repacked_size > self.max_stage_bytes:
                raise JobStageError(
                    f"Repacked archive size {repacked_size} exceeds limit ({self.max_stage_bytes} bytes)",
                    code="STAGE_TOO_LARGE",
                    http_status=413,
                )

            archive_sha = repacked_sha
            size_bytes = repacked_size
            now = int(time.time())
            new_expires = now + eff_ttl
            blob_path = self._blob_path_for(archive_sha)
            files_json = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))

            with self._lock:
                existing = self._conn.execute(
                    "SELECT * FROM job_stages WHERE stage_id = ?",
                    (archive_sha,),
                ).fetchone()
                blob_exists = blob_path.is_file()
                if (
                    existing is not None
                    and blob_exists
                    and (int(existing["expires_at"]) > now or self._has_active_ref_locked(archive_sha))
                ):
                    merged_exp = max(int(existing["expires_at"]), new_expires)
                    self._conn.execute(
                        "UPDATE job_stages SET expires_at = ?, files_json = ? WHERE stage_id = ?",
                        (merged_exp, files_json, archive_sha),
                    )
                    own_label, own_created = self._upsert_stage_owner_locked(
                        archive_sha, clean_creator, clean_label, now
                    )
                    self._conn.commit()
                    refreshed = self._conn.execute(
                        "SELECT * FROM job_stages WHERE stage_id = ?",
                        (archive_sha,),
                    ).fetchone()
                    return self._row_to_public_dict(
                        refreshed,
                        deduplicated=True,
                        owner_override=clean_creator,
                        label_override=own_label,
                        created_at_override=own_created,
                    )

                if os.name != "nt":
                    try:
                        os.chmod(repack_tmp, 0o600)
                    except OSError:
                        pass

                created_new_blob = not blob_exists
                try:
                    os.replace(repack_tmp, str(blob_path))
                    repack_tmp = None
                except OSError:
                    # On Windows, concurrent os.replace on identical content-addressed blob can race;
                    # if destination blob is already present with matching byte size, treat as committed.
                    if blob_path.is_file() and blob_path.stat().st_size == size_bytes:
                        created_new_blob = False
                    else:
                        raise

                # TOCTOU-safe concurrent insert: rollback newly written blob if DB commit fails (P2-12)
                deduplicated = False
                try:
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
                        if raced is not None and (
                            int(raced["expires_at"]) > now or self._has_active_ref_locked(archive_sha)
                        ):
                            merged_exp = max(int(raced["expires_at"]), new_expires)
                            self._conn.execute(
                                "UPDATE job_stages SET expires_at = ?, files_json = ? WHERE stage_id = ?",
                                (merged_exp, files_json, archive_sha),
                            )
                            deduplicated = True
                        else:
                            # Expired stage replaced fresh: clear stale owners from previous lifecycle
                            self._conn.execute(
                                "DELETE FROM stage_owners WHERE stage_id = ?",
                                (archive_sha,),
                            )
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

                    own_label, own_created = self._upsert_stage_owner_locked(
                        archive_sha, clean_creator, clean_label, now
                    )
                    self._conn.commit()
                except Exception:
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
                    if created_new_blob:
                        try:
                            blob_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    raise

                row = self._conn.execute(
                    "SELECT * FROM job_stages WHERE stage_id = ?",
                    (archive_sha,),
                ).fetchone()
                return self._row_to_public_dict(
                    row,
                    deduplicated=deduplicated,
                    owner_override=clean_creator,
                    label_override=own_label,
                    created_at_override=own_created,
                )
        finally:
            if repack_tmp is not None:
                try:
                    os.unlink(repack_tmp)
                except OSError:
                    pass

    def stage_archive_bytes(
        self,
        raw: bytes,
        *,
        created_by: str,
        label: str = "",
        expected_sha256: str = "",
        ttl_s: int | None = None,
    ) -> dict[str, Any]:
        validate_stage_ttl(ttl_s, default=self.default_ttl_s)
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

    def stage_exists(
        self,
        stage_id: str,
        *,
        owner: str | None = None,
        extend_ttl_s: int | None = None,
    ) -> bool:
        """Zero-upload pre-check: returns True if live stage + blob exist (scoped to `owner` when set), refreshing TTL."""
        if not isinstance(stage_id, str):
            return False
        clean_id = stage_id.strip()
        if not STAGE_ID_RE.fullmatch(clean_id):
            return False
        now = int(time.time())
        eff_ttl = validate_stage_ttl(extend_ttl_s, default=self.default_ttl_s)
        clean_owner = str(owner).strip() if owner is not None else None
        with self._lock:
            row = self._conn.execute(
                "SELECT expires_at FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return False
            if int(row["expires_at"]) <= now and not self._has_active_ref_locked(clean_id):
                return False
            if clean_owner is not None:
                own_row = self._conn.execute(
                    "SELECT 1 FROM stage_owners WHERE stage_id = ? AND owner = ?",
                    (clean_id, clean_owner),
                ).fetchone()
                if own_row is None:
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

    def get_stage(
        self,
        stage_id: str,
        *,
        owner: str | None = None,
        include_expired: bool = False,
    ) -> dict[str, Any] | None:
        clean_id = validate_stage_id(stage_id)
        now = int(time.time())
        clean_owner = str(owner).strip() if owner is not None else None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM job_stages WHERE stage_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            if not include_expired and int(row["expires_at"]) <= now and not self._has_active_ref_locked(clean_id):
                return None
            own_row = None
            if clean_owner is not None:
                own_row = self._conn.execute(
                    "SELECT owner, label, created_at FROM stage_owners WHERE stage_id = ? AND owner = ?",
                    (clean_id, clean_owner),
                ).fetchone()
                if own_row is None:
                    return None
        if not self._blob_path_for(clean_id).is_file():
            return None
        if own_row is not None:
            return self._row_to_public_dict(
                row,
                owner_override=str(own_row["owner"]),
                label_override=str(own_row["label"] or ""),
                created_at_override=int(own_row["created_at"]),
            )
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
        clean_owner = str(created_by).strip() if created_by is not None and str(created_by).strip() else None
        with self._lock:
            if clean_owner is not None:
                clauses = ["o.owner = ?"]
                params: list[Any] = [clean_owner]
                if not include_expired:
                    clauses.append(
                        "(s.expires_at > ? OR EXISTS (SELECT 1 FROM stage_job_refs r WHERE r.stage_id = s.stage_id))"
                    )
                    params.append(now)
                where_sql = f"WHERE {' AND '.join(clauses)}"
                rows = self._conn.execute(
                    f"""
                    SELECT s.*, o.owner AS own_owner, o.label AS own_label, o.created_at AS own_created_at
                    FROM job_stages s
                    INNER JOIN stage_owners o ON o.stage_id = s.stage_id
                    {where_sql}
                    ORDER BY o.created_at DESC, s.stage_id ASC
                    """,
                    params,
                ).fetchall()
                out: list[dict[str, Any]] = []
                for row in rows:
                    if not self._blob_path_for(str(row["stage_id"])).is_file():
                        continue
                    out.append(
                        self._row_to_public_dict(
                            row,
                            owner_override=str(row["own_owner"]),
                            label_override=str(row["own_label"] or ""),
                            created_at_override=int(row["own_created_at"]),
                        )
                    )
                return out

            clauses = []
            params = []
            if not include_expired:
                clauses.append(
                    "(expires_at > ? OR EXISTS (SELECT 1 FROM stage_job_refs r WHERE r.stage_id = job_stages.stage_id))"
                )
                params.append(now)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM job_stages {where_sql} ORDER BY created_at DESC, stage_id ASC",
                params,
            ).fetchall()
        out = []
        for row in rows:
            if not self._blob_path_for(str(row["stage_id"])).is_file():
                continue
            out.append(self._row_to_public_dict(row))
        return out

    def delete_stage(
        self,
        stage_id: str,
        *,
        owner: str | None = None,
        force: bool = False,
    ) -> bool:
        """Delete a stage (or remove caller's ownership when shared); refuses with 409 STAGE_IN_USE if pinned."""
        clean_id = validate_stage_id(stage_id)
        blob_path = self._blob_path_for(clean_id)
        clean_owner = str(owner).strip() if owner is not None else None
        with self._lock:
            if clean_owner is not None:
                own_row = self._conn.execute(
                    "SELECT 1 FROM stage_owners WHERE stage_id = ? AND owner = ?",
                    (clean_id, clean_owner),
                ).fetchone()
                if own_row is None:
                    return False
                other_owners = self._conn.execute(
                    "SELECT owner, label, created_at FROM stage_owners WHERE stage_id = ? AND owner != ? ORDER BY created_at ASC",
                    (clean_id, clean_owner),
                ).fetchall()
                if other_owners:
                    # Detach ONLY caller's ownership; preserve shared blob & other owners' access
                    self._conn.execute(
                        "DELETE FROM stage_owners WHERE stage_id = ? AND owner = ?",
                        (clean_id, clean_owner),
                    )
                    next_own = other_owners[0]
                    self._conn.execute(
                        "UPDATE job_stages SET created_by = ?, label = ? WHERE stage_id = ? AND created_by = ?",
                        (str(next_own["owner"]), str(next_own["label"] or ""), clean_id, clean_owner),
                    )
                    self._conn.commit()
                    return True

            pinned_rows = self._conn.execute(
                "SELECT job_id FROM stage_job_refs WHERE stage_id = ? ORDER BY created_at ASC, job_id ASC",
                (clean_id,),
            ).fetchall()
            if pinned_rows and not force:
                pinned_jobs = [str(r["job_id"]) for r in pinned_rows]
                raise JobStageError(
                    f"Stage {clean_id} is pinned by active job(s): {', '.join(pinned_jobs[:5])}",
                    code="STAGE_IN_USE",
                    http_status=409,
                    details={"stageId": clean_id, "pinnedJobs": pinned_jobs},
                )

            self._conn.execute("DELETE FROM stage_owners WHERE stage_id = ?", (clean_id,))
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
        """Garbage-collect expired stages & orphan blobs while preserving any stage pinned by active/pending jobs."""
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
                    f"DELETE FROM stage_owners WHERE stage_id IN ({placeholders})",
                    expired_ids,
                )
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

            # Sweep orphan `.tar.gz` blobs without matching `job_stages` DB rows (P2-12)
            live_ids = {
                str(r["stage_id"])
                for r in self._conn.execute("SELECT stage_id FROM job_stages").fetchall()
            }
            try:
                if self.blobs_dir.is_dir():
                    for entry in self.blobs_dir.iterdir():
                        if entry.name.endswith(".tar.gz") and entry.is_file():
                            cand_id = entry.name[:-7]
                            if STAGE_ID_RE.fullmatch(cand_id) and cand_id not in live_ids:
                                try:
                                    entry.unlink(missing_ok=True)
                                except OSError:
                                    pass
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


class StageDownloadServer(ThreadingHTTPServer):
    """Dedicated hardened HTTP listener serving ONLY HMAC-authenticated stage `.tar.gz` downloads.

    Security invariants (P0-1):
    - Accepts ONLY `GET` and `HEAD` on `/api/plugins/jobs/stages/<64hex>/download`.
    - Returns `404 NOT_FOUND` for EVERY other path (`/api/*`, `/api/v1/*`, `/mcp`, `/events`, `/`, etc.).
    - Authenticates EXCLUSIVELY via a single `Authorization: Bearer <stage_id>.<exp>.<mac>` header
      verified by `stage_store.verify_download_token`.
    - Completely ignores `X-Forwarded-*`, `Remote-*`, `X-Auth-Request-*`, `?token=`, API keys,
      and `auth.strategy == "none"`.
    """

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        stage_store: JobStageStore | Callable[[], JobStageStore],
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        is_enabled: Callable[[], bool] | None = None,
        max_connections: int = 64,
    ) -> None:
        clean_host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        if clean_host.startswith("[") and clean_host.endswith("]"):
            clean_host = clean_host[1:-1]
        self._bind_host = clean_host
        self.address_family = socket.AF_INET6 if ":" in clean_host else socket.AF_INET
        self._stage_store_ref = stage_store
        self._is_enabled_fn = is_enabled
        self._conn_sem = threading.BoundedSemaphore(max(4, int(max_connections)))
        self._sock_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._lifecycle_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stopped = False

        parent_srv = self

        class _StageOnlyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "REXP-Stage"
            sys_version = ""
            timeout = 30.0

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json_err(self, status: int, code: str, message: str) -> None:
                body = json.dumps(
                    {
                        "ok": False,
                        "error": message,
                        "errorDetail": {"code": code, "message": message},
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                self.wfile.flush()

            def _handle(self) -> None:
                self.close_connection = True
                raw_path = urlsplit(self.path).path
                m = _STAGE_ONLY_DOWNLOAD_PATH_RE.fullmatch(raw_path)
                if m is None:
                    self._send_json_err(404, "NOT_FOUND", "Not found")
                    return
                if self.command not in ("GET", "HEAD"):
                    self._send_json_err(405, "METHOD_NOT_ALLOWED", "Method not allowed")
                    return
                if parent_srv._is_enabled_fn is not None:
                    try:
                        if not parent_srv._is_enabled_fn():
                            self._send_json_err(404, "NOT_FOUND", "Not found")
                            return
                    except Exception:
                        self._send_json_err(404, "NOT_FOUND", "Not found")
                        return

                stage_id = m.group(1)
                auth_vals = self.headers.get_all("Authorization") or []
                if len(auth_vals) != 1:
                    self._send_json_err(401, "UNAUTHORIZED", "Missing or invalid stage download token")
                    return
                raw_auth = str(auth_vals[0] or "").strip()
                if not raw_auth.startswith("Bearer "):
                    self._send_json_err(401, "UNAUTHORIZED", "Missing or invalid stage download token")
                    return
                token = raw_auth[7:].strip()
                if not _STAGE_DOWNLOAD_TOKEN_RE.fullmatch(token):
                    self._send_json_err(401, "UNAUTHORIZED", "Invalid stage download token")
                    return

                try:
                    store = parent_srv._get_store()
                    valid = store.verify_download_token(token, stage_id)
                except Exception:
                    valid = False
                if not valid:
                    self._send_json_err(401, "UNAUTHORIZED", "Invalid or expired stage download token")
                    return

                blob_path = store.get_stage_blob_path(stage_id)
                if blob_path is None:
                    self._send_json_err(404, "STAGE_NOT_FOUND", f"Stage not found: {stage_id}")
                    return

                open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                blob_fd = -1
                headers_sent = False
                try:
                    blob_fd = os.open(str(blob_path), open_flags)
                    blob_st = os.fstat(blob_fd)
                    if not stat.S_ISREG(blob_st.st_mode):
                        self._send_json_err(404, "STAGE_NOT_FOUND", f"Stage not found: {stage_id}")
                        return
                    blob_size = int(blob_st.st_size)

                    headers_sent = True
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(blob_size))
                    self.send_header("X-REXP-Stage-Sha256", stage_id)
                    self.send_header("Cache-Control", "private, no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        with os.fdopen(blob_fd, "rb") as bf:
                            blob_fd = -1
                            while True:
                                chunk = bf.read(_CHUNK_BYTES)
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    if not headers_sent:
                        self._send_json_err(404, "STAGE_NOT_FOUND", f"Stage not found: {stage_id}")
                        return
                    raise
                finally:
                    if blob_fd >= 0:
                        try:
                            os.close(blob_fd)
                        except OSError:
                            pass

            do_GET = _handle
            do_HEAD = _handle
            do_POST = _handle
            do_PUT = _handle
            do_PATCH = _handle
            do_DELETE = _handle
            do_OPTIONS = _handle

        super().__init__((clean_host, int(port)), _StageOnlyHandler)

    def _get_store(self) -> JobStageStore:
        ref = self._stage_store_ref
        return ref() if callable(ref) else ref

    @property
    def host(self) -> str:
        return self._bind_host

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def base_url(self) -> str:
        if ":" in self._bind_host:
            return f"http://[{self._bind_host}]:{self.port}"
        return f"http://{self._bind_host}:{self.port}"

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                msg = b'{"ok":false,"error":"Too many connections"}'
                request.settimeout(1.0)
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json; charset=utf-8\r\n"
                    b"Connection: close\r\n"
                    + f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii")
                    + msg
                )
            except OSError:
                pass
            finally:
                try:
                    request.close()
                except OSError:
                    pass
            return
        with self._sock_lock:
            self._active_sockets.add(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            with self._sock_lock:
                self._active_sockets.discard(request)
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._sock_lock:
                self._active_sockets.discard(request)
            self._conn_sem.release()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                raise RuntimeError("StageDownloadServer has already been stopped")
            if self._thread is not None and self._thread.is_alive():
                return
            t = threading.Thread(
                target=self.serve_forever,
                kwargs={"poll_interval": 0.2},
                name=f"rexp-stage-dl-{self.port}",
                daemon=True,
            )
            self._thread = t
            t.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                return
            self._stopped = True
            t = self._thread
            self._thread = None
        try:
            self.shutdown()
        except Exception:
            pass
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)
        with self._sock_lock:
            open_socks = list(self._active_sockets)
            self._active_sockets.clear()
        for sock in open_socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            self.server_close()
        except Exception:
            pass


def build_staged_job_command(
    *,
    user_command: str,
    stage_id: str,
    stage_target_dir: str | None = None,
    post_extract_workdir: str | None = None,
    command_wrapper: Callable[[str], str] | None = None,
) -> str:
    """Wrap `user_command` in a hardened pure POSIX `/bin/sh` pull + cache + SHA-256 verify bootstrap.

    Security invariants (P0-3):
    - Sets `umask 077` before creating any cache/workdir/temp artifact.
    - Prefers per-user private NVMe dir `/root/autodl-tmp/rexp-users/${_rexp_uid}` or `$HOME/.cache/rexp-stages`
      before falling back to `${TMPDIR:-/tmp}/.rexp-stage-cache-${_rexp_uid}`.
    - Verifies cache dir is an owner-owned, non-symlink `0700` directory (fail-closed on `0777` or symlink).
    - Places `.lock` inside verified `0700` cache dir and rejects symlinked lock/cache files.
    - Creates default workdir atomically via `mktemp -d` (`0700`, unpredictable) and verifies ownership/mode.
    - Copies verified archive into a private temp file inside `0700` workdir, re-verifies `sha256sum` on that
      private copy immediately before `tar -xzf`, then removes the temp copy before executing `user_command`.
    """
    clean_stage_id = validate_stage_id(stage_id)
    clean_target_dir = validate_stage_target_dir(stage_target_dir)
    clean_post_workdir = validate_stage_target_dir(post_extract_workdir) if post_extract_workdir is not None else None
    if clean_post_workdir is not None and clean_target_dir is not None:
        if clean_post_workdir != clean_target_dir and not clean_post_workdir.startswith(clean_target_dir.rstrip("/") + "/"):
            raise JobStageError(
                f"post_extract_workdir ({clean_post_workdir}) must be inside stageTargetDir ({clean_target_dir})",
                code="INVALID_STAGE_TARGET_DIR",
            )
    if not isinstance(user_command, str) or not user_command.strip() or "\x00" in user_command:
        raise JobStageError("user_command must be a non-empty string without NUL bytes", code="INVALID_COMMAND")
    final_exec_cmd = command_wrapper(user_command) if callable(command_wrapper) else user_command
    if not isinstance(final_exec_cmd, str) or not final_exec_cmd.strip() or "\x00" in final_exec_cmd:
        raise JobStageError("Wrapped user_command must be a non-empty string without NUL bytes", code="INVALID_COMMAND")
    post_cd_line = ""
    if clean_post_workdir is not None and clean_post_workdir != clean_target_dir:
        q_post_wd = shlex.quote(clean_post_workdir)
        post_cd_line = f'mkdir -p {q_post_wd} && cd {q_post_wd} || exit 1\n'

    q_stage_id = shlex.quote(clean_stage_id)
    if clean_target_dir is not None:
        q_target = shlex.quote(clean_target_dir)
        work_dir_block = (
            f"_rexp_work_dir={q_target}\n"
            'mkdir -m 0700 -p "$_rexp_work_dir" || exit 1\n'
            'if [ ! -d "$_rexp_work_dir" ] || [ -L "$_rexp_work_dir" ] || [ ! -O "$_rexp_work_dir" ]; then\n'
            '  echo "[rexp-stage] ERROR: unsafe stageTargetDir: ${_rexp_work_dir}" >&2\n'
            '  exit 1\n'
            'fi'
        )
    else:
        work_dir_block = (
            'if [ -n "${SLURM_TMPDIR:-}" ] && [ -d "$SLURM_TMPDIR" ] && [ ! -L "$SLURM_TMPDIR" ] && [ -O "$SLURM_TMPDIR" ] && [ -w "$SLURM_TMPDIR" ]; then\n'
            '  _rexp_work_base="$SLURM_TMPDIR"\n'
            'elif [ -d "$_rexp_nvme_user_dir" ] && [ ! -L "$_rexp_nvme_user_dir" ] && [ -O "$_rexp_nvme_user_dir" ] && [ -w "$_rexp_nvme_user_dir" ]; then\n'
            '  _rexp_work_base="$_rexp_nvme_user_dir"\n'
            'else\n'
            '  _rexp_work_base="${TMPDIR:-/tmp}"\n'
            'fi\n'
            '_rexp_work_dir="$(mktemp -d "${_rexp_work_base}/rexp-job-${SLURM_JOB_ID:-$$}.XXXXXX")" || exit 1\n'
            'chmod 0700 "$_rexp_work_dir" || exit 1\n'
            '_rexp_verify_private_dir "$_rexp_work_dir" || exit 1'
        )

    return (
        '_rexp_orig_umask="$(umask)"\n'
        'umask 077\n'
        f"_rexp_stage_id={q_stage_id}\n"
        '_rexp_expect_sha="${REXP_STAGE_SHA256:-$_rexp_stage_id}"\n'
        '_rexp_uid="${USER:-$(id -u 2>/dev/null || echo user)}"\n'
        '_rexp_nvme_user_dir="/root/autodl-tmp/rexp-users/${_rexp_uid}"\n'
        '_rexp_verify_private_dir() {\n'
        '  _d="$1"\n'
        '  if [ ! -d "$_d" ] || [ -L "$_d" ] || [ ! -O "$_d" ]; then\n'
        '    echo "[rexp-stage] ERROR: unsafe non-private directory: ${_d}" >&2\n'
        '    return 1\n'
        '  fi\n'
        '  _perm="$(stat -c \'%a\' "$_d" 2>/dev/null || stat -f \'%Lp\' "$_d" 2>/dev/null || true)"\n'
        '  case "$_perm" in\n'
        '    700|0700|2700) ;;\n'
        '    *[!0-7]*|"")\n'
        '      echo "[rexp-stage] ERROR: directory ${_d} must have mode 0700/2700 (got ${_perm:-unknown})" >&2\n'
        '      return 1\n'
        '      ;;\n'
        '    *)\n'
        '      if [ "$(( 0${_perm} & 077 ))" -ne 0 ] || [ "$(( 0${_perm} & 0700 ))" -ne "$(( 0700 ))" ]; then\n'
        '        echo "[rexp-stage] ERROR: directory ${_d} must have mode 0700/2700 (got ${_perm:-unknown})" >&2\n'
        '        return 1\n'
        '      fi\n'
        '      ;;\n'
        '  esac\n'
        '  return 0\n'
        '}\n'
        'if [ -d "$_rexp_nvme_user_dir" ] && [ ! -L "$_rexp_nvme_user_dir" ] && [ -O "$_rexp_nvme_user_dir" ] && [ -w "$_rexp_nvme_user_dir" ]; then\n'
        '  _rexp_cache_dir="${_rexp_nvme_user_dir}/.rexp-stage-cache"\n'
        'elif [ -n "${HOME:-}" ] && [ -d "$HOME" ] && [ ! -L "$HOME" ] && [ -O "$HOME" ] && [ -w "$HOME" ]; then\n'
        '  _rexp_cache_dir="${HOME}/.cache/rexp-stages"\n'
        'else\n'
        '  _rexp_cache_dir="${TMPDIR:-/tmp}/.rexp-stage-cache-${_rexp_uid}"\n'
        'fi\n'
        'mkdir -m 0700 -p "$_rexp_cache_dir" || exit 1\n'
        '_rexp_verify_private_dir "$_rexp_cache_dir" || exit 1\n'
        '_rexp_cached_tgz="${_rexp_cache_dir}/${_rexp_expect_sha}.tar.gz"\n'
        '_rexp_lock_file="${_rexp_cache_dir}/${_rexp_expect_sha}.tar.gz.lock"\n'
        'if [ -L "$_rexp_cached_tgz" ]; then\n'
        '  echo "[rexp-stage] ERROR: symlinked cache file refused: ${_rexp_cached_tgz}" >&2\n'
        '  exit 1\n'
        'fi\n'
        'if [ -L "$_rexp_lock_file" ]; then\n'
        '  echo "[rexp-stage] ERROR: symlinked lock file refused: ${_rexp_lock_file}" >&2\n'
        '  exit 1\n'
        'fi\n'
        '_rexp_need_dl=1\n'
        'if [ -f "$_rexp_cached_tgz" ] && [ ! -L "$_rexp_cached_tgz" ]; then\n'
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
        '    if [ -L "$_rexp_cached_tgz" ]; then\n'
        '      echo "[rexp-stage] ERROR: symlinked cache file refused: ${_rexp_cached_tgz}" >&2\n'
        '      return 1\n'
        '    fi\n'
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
        '    _rexp_tmp_tgz=""\n'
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
        '      _rexp_tmp_tgz="$(mktemp "${_rexp_cache_dir}/.tmp.XXXXXX")" || return 1\n'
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
        '  if [ -L "$_rexp_lock_file" ]; then\n'
        '    echo "[rexp-stage] ERROR: symlinked lock file refused: ${_rexp_lock_file}" >&2\n'
        '    exit 1\n'
        '  fi\n'
        '  if command -v flock >/dev/null 2>&1; then\n'
        '    ( flock 9 || exit 1; _rexp_ensure_cached ) 9>"$_rexp_lock_file" || exit 1\n'
        '  else\n'
        '    _rexp_ensure_cached || exit 1\n'
        '  fi\n'
        '  unset -f _rexp_ensure_cached\n'
        'fi\n'
        f"{work_dir_block}\n"
        'if [ -L "$_rexp_cached_tgz" ] || [ ! -f "$_rexp_cached_tgz" ]; then\n'
        '  echo "[rexp-stage] ERROR: cached stage archive missing or symlinked" >&2\n'
        '  exit 1\n'
        'fi\n'
        '_rexp_private_tgz="$(mktemp "${_rexp_work_dir}/.rexp-stage-unpack.XXXXXX")" || exit 1\n'
        'cp -f "$_rexp_cached_tgz" "$_rexp_private_tgz" || { rm -f "$_rexp_private_tgz"; exit 1; }\n'
        '_rexp_unpack_sha="$(sha256sum "$_rexp_private_tgz" 2>/dev/null)"\n'
        '_rexp_unpack_sha="${_rexp_unpack_sha%% *}"\n'
        'if [ "$_rexp_unpack_sha" != "$_rexp_expect_sha" ]; then\n'
        '  echo "[rexp-stage] ERROR: private stage copy SHA-256 mismatch (expected ${_rexp_expect_sha}, got ${_rexp_unpack_sha})" >&2\n'
        '  rm -f "$_rexp_private_tgz"\n'
        '  exit 1\n'
        'fi\n'
        'if tar --version 2>/dev/null | grep -qi "gnu tar"; then\n'
        '  tar --no-same-owner --unlink-first -xzf "$_rexp_private_tgz" -C "$_rexp_work_dir" || { rm -f "$_rexp_private_tgz"; exit 1; }\n'
        'else\n'
        '  tar -xzf "$_rexp_private_tgz" -C "$_rexp_work_dir" || { rm -f "$_rexp_private_tgz"; exit 1; }\n'
        'fi\n'
        'rm -f "$_rexp_private_tgz"\n'
        'unset -f _rexp_verify_private_dir\n'
        'unset REXP_STAGE_TOKEN\n'
        'export REXP_STAGED_DIR="$_rexp_work_dir"\n'
        'export REXP_STAGE_DIR="$_rexp_work_dir"\n'
        'cd "$_rexp_work_dir" || exit 1\n'
        f"{post_cd_line}"
        'umask "$_rexp_orig_umask" 2>/dev/null || true\n'
        'unset _rexp_orig_umask\n'
        f"{final_exec_cmd}"
    )
