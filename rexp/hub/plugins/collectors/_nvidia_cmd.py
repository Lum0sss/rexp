"""Shared NVIDIA SMI binary discovery, GPU-index filtering, and cross-platform command builders.

Centralizes `nvidia-smi` resolution across Linux standard paths
(`/usr/bin/nvidia-smi`, `/opt/bin/nvidia-smi`, `/usr/local/nvidia/bin/nvidia-smi`,
`/usr/local/bin/nvidia-smi`, `command -v nvidia-smi`, plus optional validated custom `binary`)
and Windows (`nvidia-smi.exe`, wrapped with `cmd.exe /d /c` for PowerShell OpenSSH compatibility),
plus shared healthy-GPU index resolution for `-i <healthy_csv>` exclusion shielding.
"""
from __future__ import annotations

from pathlib import Path
import re
import shlex
import shutil
import sys
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import num_or_null

LINUX_NVIDIA_SMI_PATHS: tuple[str, ...] = (
    "/usr/bin/nvidia-smi",
    "/opt/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/usr/local/bin/nvidia-smi",
)
LINUX_NVIDIA_SMI_DIRS: tuple[str, ...] = (
    "/usr/bin",
    "/opt/bin",
    "/usr/local/nvidia/bin",
    "/usr/local/bin",
)
WINDOWS_NVIDIA_SMI_PATHS: tuple[str, ...] = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)
WINDOWS_NVIDIA_SMI_DIRS: tuple[str, ...] = (
    r"C:\Windows\System32",
    r"C:\Program Files\NVIDIA Corporation\NVSMI",
)

_SAFE_LINUX_BIN_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,256}$")
_SAFE_WIN_BIN_RE = re.compile(r"^[A-Za-z0-9_./:\\() -]{1,256}$")
_WIN_FORBIDDEN_CHARS = frozenset('&|><%^"\'\r\n\x00;`')


def validate_nvidia_binary(binary: str | None, *, is_windows: bool = False) -> str | None:
    """Validate an optional user/config-provided `nvidia-smi` binary path."""
    if binary is None:
        return None
    clean = str(binary).strip()
    if not clean:
        return None
    if clean.startswith("-"):
        raise ValueError(f"Unsafe nvidia-smi binary path: {binary!r}")
    if is_windows:
        if any(ch in _WIN_FORBIDDEN_CHARS for ch in clean) or not _SAFE_WIN_BIN_RE.fullmatch(clean):
            raise ValueError(f"Unsafe Windows nvidia-smi binary path: {binary!r}")
        return clean
    if not _SAFE_LINUX_BIN_RE.fullmatch(clean):
        raise ValueError(f"Unsafe Linux nvidia-smi binary path: {binary!r}")
    return clean


def find_local_nvidia_smi(configured: str | None = None) -> str | None:
    """Discover a local `nvidia-smi` executable across configured path, PATH, and standard locations."""
    cand = str(configured or "nvidia-smi").strip() or "nvidia-smi"
    if Path(cand).is_file():
        return cand
    found = shutil.which(cand)
    if found:
        return found
    base = Path(cand).name.lower()
    if base in ("nvidia-smi", "nvidia-smi.exe"):
        fallbacks = WINDOWS_NVIDIA_SMI_PATHS if sys.platform == "win32" else LINUX_NVIDIA_SMI_PATHS
        for path_str in fallbacks:
            if Path(path_str).is_file():
                return path_str
        if sys.platform == "win32":
            found_exe = shutil.which("nvidia-smi.exe")
            if found_exe:
                return found_exe
    return None


def normalize_gpu_indices_csv(gpu_indices: Sequence[int] | set[int] | str | None) -> str:
    """Normalize GPU indices (sequence, set, or legacy `-i 1,2` string) into sorted CSV."""
    if gpu_indices is None:
        return ""
    if isinstance(gpu_indices, str):
        raw = gpu_indices.strip()
        if not raw:
            return ""
        if raw.startswith("-i"):
            raw = raw[2:].strip()
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        vals: list[int] = []
        for tok in tokens:
            if tok.isdigit():
                vals.append(int(tok))
        return ",".join(str(i) for i in sorted(set(vals)))
    cleaned = sorted({int(i) for i in gpu_indices if not isinstance(i, bool) and int(i) >= 0})
    return ",".join(str(i) for i in cleaned)


def resolve_healthy_gpu_indices(
    node: Mapping[str, Any],
    live_node: Mapping[str, Any] | None = None,
    *,
    excluded_gpus: Sequence[int] | set[int] | None = None,
    known_real_indices: Sequence[int] | None = None,
) -> tuple[list[int] | None, bool]:
    """Return `(healthy_indices_or_none, all_known_excluded)` when `excluded_gpus` is non-empty.

    When no GPU inventory is known yet, returns `(None, False)` so the first query can
    discover available GPUs while still shielding excluded rows in the parser.
    """
    raw_excl = excluded_gpus
    if raw_excl is None:
        if isinstance(live_node, Mapping) and live_node.get("excludedGpus") is not None:
            raw_excl = live_node.get("excludedGpus")
        else:
            raw_excl = node.get("excludedGpus")
    excluded_set = (
        {int(i) for i in raw_excl if i is not None and not isinstance(i, bool) and int(i) >= 0}
        if raw_excl
        else set()
    )
    if not excluded_set:
        return None, False

    known: set[int] = set()
    if known_real_indices is not None:
        for raw_i in known_real_indices:
            if isinstance(raw_i, bool):
                continue
            try:
                idx_val = int(raw_i)
            except (TypeError, ValueError):
                continue
            if idx_val >= 0:
                known.add(idx_val)

    for src in (live_node, node):
        if not isinstance(src, Mapping):
            continue
        for g in src.get("gpus") or []:
            if isinstance(g, Mapping) and not g.get("_syntheticExcluded"):
                gi = num_or_null(g.get("index"))
                if gi is not None and int(gi) >= 0:
                    known.add(int(gi))
        pmap = src.get("physicalToSlurmIndex") or src.get("physical_to_slurm_index")
        if isinstance(pmap, Mapping):
            for k in pmap.keys():
                ki = num_or_null(k)
                if ki is not None and int(ki) >= 0:
                    known.add(int(ki))
        raw_cnt = src.get("gpuCount") or src.get("gpu_count")
        if raw_cnt is None and isinstance(src.get("meta"), Mapping):
            raw_cnt = src["meta"].get("gpuCount") or src["meta"].get("gpu_count")
        cnt_val = num_or_null(raw_cnt)
        if cnt_val is not None and int(cnt_val) > 0:
            known.update(range(int(cnt_val)))

    if not known:
        return None, False

    healthy = sorted(i for i in known if i not in excluded_set)
    if not healthy:
        return [], True
    return healthy, False


def linux_nvidia_path_preamble(*, binary: str | None = None) -> tuple[str, str]:
    """Return `(preamble, smi_cmd_token)` for POSIX Linux shells.

    When `binary` is omitted, extends `PATH` with `/usr/bin`, `/opt/bin`,
    `/usr/local/nvidia/bin`, and `/usr/local/bin` and checks `command -v nvidia-smi`
    so bare `nvidia-smi` resolves reliably in non-login SSH shells and container images.
    """
    clean_bin = validate_nvidia_binary(binary, is_windows=False)
    if clean_bin:
        quoted = shlex.quote(clean_bin)
        return "", quoted
    extra_dirs = ":".join(LINUX_NVIDIA_SMI_DIRS)
    preamble = (
        f'PATH="${{PATH:+$PATH:}}{extra_dirs}"; export PATH; '
        "command -v nvidia-smi >/dev/null 2>&1 || { echo 'NVIDIA_SMI_NOT_FOUND' >&2; exit 127; }; "
    )
    return preamble, "nvidia-smi"


def windows_nvidia_cmd_wrap(inner_cmd: str, *, binary: str | None = None) -> str:
    """Wrap a Windows `nvidia-smi` command safely with `cmd.exe /d /c` for PowerShell OpenSSH compatibility."""
    _ = validate_nvidia_binary(binary, is_windows=True)
    extra_dirs = ";".join(WINDOWS_NVIDIA_SMI_DIRS)
    return f'cmd.exe /d /c "set PATH=%PATH%;{extra_dirs} && {inner_cmd}"'


def build_nvidia_smi_cmd(
    args: str,
    *,
    gpu_indices: Sequence[int] | set[int] | str | None = None,
    is_windows: bool = False,
    binary: str | None = None,
    exec_replace: bool = False,
) -> str:
    """Build a cross-platform `nvidia-smi` command with optional `-i <csv>` filtering."""
    idx_csv = normalize_gpu_indices_csv(gpu_indices)
    idx_flag = f" -i {idx_csv}" if idx_csv else ""
    clean_args = str(args or "").strip()
    suffix = f"{idx_flag} {clean_args}".strip() if clean_args else idx_flag.strip()

    if is_windows:
        clean_bin = validate_nvidia_binary(binary, is_windows=True)
        exe_tok = clean_bin if clean_bin else "nvidia-smi"
        inner = f"{exe_tok} {suffix}".strip()
        return windows_nvidia_cmd_wrap(inner, binary=clean_bin)

    preamble, smi_tok = linux_nvidia_path_preamble(binary=binary)
    exec_pfx = "exec " if exec_replace else ""
    return f"{preamble}{exec_pfx}{smi_tok} {suffix}".strip()
