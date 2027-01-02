"""Automated Cloud-to-Slurm 26.11 provisioning, attachment, detachment, and auto-reconciliation.

Implements the container Slurm 26.11 workflow verified on cloud GPU containers (no `/dev/net/tun`,
no `systemd`, no `munged`):
- `AuthType=auth/slurm` + `CredType=cred/slurm` (`/etc/slurm/slurm.key`, `0600 slurm:slurm`)
- `/etc/slurm/cgroup.conf` with `CgroupPlugin=disabled`
- `/etc/slurm/slurm.conf` with `ProctrackType=proctrack/linuxproc`, `TaskPlugin=task/none`,
  `JobAcctGatherType=jobacct_gather/none`, `SlurmctldHost=<controllerHost>(127.0.0.1)`, and exact
  topology parsed from `/usr/sbin/slurmd -C` (`RealMemory * 0.92`, floor 1024 MiB)
- `/run/slurm` and `/var/spool/slurmd` owned by `root:root` (`0755`)
- Fail-open hook stubs `/usr/local/lib/rexp/{prolog,epilog,task_prolog}.sh` (`exit 0`)
- Unified execution accounts synced from `syncUsers` / Hub `user_node_bindings` (`uid >= 1000`)
- Bidirectional SSH tunnel (`-L <controllerIp>:<localPort>:127.0.0.1:6818` +
  `-R 127.0.0.1:6817:<controllerIp>:6817`) with optional direct TCP probe + `jumpHost` fallback
- Clean full teardown on manual detach or background reconciliation (`shutdown`/`stopped`/`terminated`/`missing`)
"""
from __future__ import annotations

import base64
import codecs
import copy
from dataclasses import dataclass, field
import fnmatch
import gzip
import hashlib
import inspect
import io
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Collection, Mapping, Sequence, Union
import yaml

from rexp.hub.kernel.contracts import (
    parse_strict_bool,
    parse_strict_int,
    validate_slurm_ident,
)
from rexp.hub.kernel.ssh_runner import (
    validate_ssh_host,
    validate_ssh_jump_host,
    validate_ssh_path,
    validate_ssh_user,
)
from rexp.hub.store import AccountBindingError, validate_posix_username

_LOG = logging.getLogger("rexp.hub.slurm_cloud")

DEFAULT_CLOUD_PARTITION = "zone-cloud"
DEFAULT_PORT_RANGE = (16818, 16899)
DEFAULT_SLURMCTLD_PORT = 6817
DEFAULT_SLURMD_PORT = 6818
DEFAULT_HUB_STAGE_FORWARD_PORT = 16800
DEFAULT_RECONCILE_INTERVAL_S = 60.0
DEFAULT_TUNNEL_READY_TIMEOUT_S = 8.0
DEFAULT_AUTO_ATTACH_MAX_RETRIES = 5


def is_provider_snapshot_unhealthy(pstate: Mapping[str, Any] | None) -> bool:
    """Return True when a cloud provider snapshot is stale, errored, or partially failed."""
    if not isinstance(pstate, Mapping):
        return False
    return bool(
        pstate.get("stale")
        or pstate.get("error")
        or pstate.get("regionErrors")
        or pstate.get("accountErrors")
    )
DEFAULT_AUTO_ATTACH_BACKOFF_BASE_S = 60.0
_MAX_AUTO_ATTACH_FAILURES = 256
DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH = "/usr/local/bin/cuda-checkpoint"
DEFAULT_PREEMPT_GATE_LIB_PATH = "/usr/local/lib/rexp/librexp_gpu_gate.so"
DEFAULT_PREEMPT_MIN_IDLE_S = 60.0
DEFAULT_PREEMPT_MEM_RESERVE_MIB = 8192
DEFAULT_PREEMPT_CONTROL_SOCKET = "/run/rexp-preempt/control.sock"
DEFAULT_PREEMPT_REXP_BIN = "/usr/local/bin/rexp"
_PREEMPT_HOOK_FILENAMES = ("prolog.sh", "epilog.sh", "task_prolog.sh")
_PREEMPT_MIN_IDLE_FLOOR_S = 5.0
REAL_MEMORY_SCALE = 0.92
REAL_MEMORY_FLOOR_MIB = 1024

DEFAULT_SLURM_ATTACHABLE_PROVIDERS = frozenset({"autodl", "scnet", "mornai", "colab"})
ALLOWED_CLOUD_PROVIDERS = DEFAULT_SLURM_ATTACHABLE_PROVIDERS
_ACTIVE_CLOUD_STATUSES = frozenset(
    {"running", "starting", "booting", "creating", "pending", "restarting", "initializing", "pulling", "waiting"}
)
_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CONTAINER_TASK_PROLOG_FALLBACK = (
    "#!/bin/sh\n"
    "# REXP-PREEMPT-HOOK\n"
    "# Minimal POSIX no-op TaskProlog bind-mounted into Enroot/Pyxis containers\n"
    "# at /usr/local/lib/rexp/task_prolog.sh via /etc/enroot/mounts.d/50-rexp-task-prolog.fstab.\n"
    "exit 0\n"
)
_ENROOT_TASK_PROLOG_FSTAB = (
    "/usr/local/lib/rexp/task_prolog_container.sh /usr/local/lib/rexp/task_prolog.sh "
    "none x-create=file,bind,ro,nosuid,nodev,private 0 -1\n"
)
_ACTIVE_ATTACHMENT_STATUSES = ("attached", "attaching")
_ACTIVE_SLURM_JOB_STATES = frozenset(
    {"running", "preparing", "completing", "verifying", "configuring", "stage_out", "suspended"}
)
_FORBIDDEN_BIN_CHARS = frozenset(";|&$`'\"<>()[]{}\n\r\t\x00")
_FORBIDDEN_SSH_KEY_CHARS = frozenset("'\"#\n\r\t\x00")
_CLUSTER_NAME_LINE_RE = re.compile(r"(?m)^\s*ClusterName\s*=\s*([^\s#]+)")
_REMOTE_TEMP_DIR_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")
_PRIVILEGED_ATOMIC_WRITE_PY = (
    "import os, pathlib, sys, tempfile\n"
    "dest = pathlib.Path(sys.argv[1])\n"
    "mode = int(sys.argv[2], 8)\n"
    "data = sys.stdin.buffer.read()\n"
    "dest.parent.mkdir(parents=True, exist_ok=True)\n"
    "fd, tmp = tempfile.mkstemp(prefix='.' + dest.name + '.', suffix='.tmp', dir=str(dest.parent))\n"
    "try:\n"
    "    with os.fdopen(fd, 'wb') as f:\n"
    "        f.write(data)\n"
    "        f.flush()\n"
    "        os.fsync(f.fileno())\n"
    "    os.chmod(tmp, mode)\n"
    "    if hasattr(os, 'chown') and hasattr(os, 'geteuid') and os.geteuid() == 0:\n"
    "        os.chown(tmp, 0, 0)\n"
    "    os.replace(tmp, str(dest))\n"
    "    tmp = None\n"
    "    if hasattr(os, 'O_DIRECTORY'):\n"
    "        try:\n"
    "            dfd = os.open(str(dest.parent), os.O_RDONLY | os.O_DIRECTORY)\n"
    "            try:\n"
    "                os.fsync(dfd)\n"
    "            finally:\n"
    "                os.close(dfd)\n"
    "        except OSError:\n"
    "            pass\n"
    "finally:\n"
    "    if tmp is not None:\n"
    "        try:\n"
    "            os.unlink(tmp)\n"
    "        except OSError:\n"
    "            pass\n"
)


class CloudSlurmConflictError(RuntimeError):
    """Structured conflict error (e.g., active Slurm jobs blocking detach/re-attach -> HTTP 409)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "NODE_HAS_ACTIVE_JOBS",
        http_status: int = 409,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.http_status = int(http_status)
        self.details = dict(details or {})


class CloudSlurmError(CloudSlurmConflictError):
    """Structured Cloud-to-Slurm operational error (e.g., 503 ACTIVE_JOB_CHECK_FAILED)."""

    def __init__(
        self,
        http_status_or_message: int | str,
        message: str | None = None,
        *,
        code: str = "CLOUD_SLURM_ERROR",
        http_status: int = 502,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(http_status_or_message, int) and not isinstance(http_status_or_message, bool):
            eff_status = int(http_status_or_message)
            eff_msg = str(message or "")
        else:
            eff_status = int(http_status)
            eff_msg = str(http_status_or_message)
        super().__init__(eff_msg, code=code, http_status=eff_status, details=details)

_NODE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,47}$")
_GPU_TYPE_RE = re.compile(r"^[a-z0-9_]{1,32}$")
_INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_CTRL_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SLURMD_KV_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)=([^\s]+)")

_GPU_TYPE_RULES: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (re.compile(r"rtx\s*pro\s*6000", re.IGNORECASE), "rtx_pro_6000"),
    (re.compile(r"rtx\s*pro\s*(\d{4})", re.IGNORECASE), lambda m: f"rtx_pro_{m.group(1)}"),
    (re.compile(r"rtx\s*5090\s*d\b", re.IGNORECASE), "rtx5090d"),
    (re.compile(r"rtx\s*5090\b", re.IGNORECASE), "rtx5090"),
    (re.compile(r"rtx\s*4090\s*d\b", re.IGNORECASE), "rtx4090d"),
    (re.compile(r"rtx\s*4090\b", re.IGNORECASE), "rtx4090"),
    (re.compile(r"rtx\s*4080\s*(?:super|s)\b", re.IGNORECASE), "rtx4080s"),
    (re.compile(r"rtx\s*4080\b", re.IGNORECASE), "rtx4080"),
    (re.compile(r"rtx\s*3090\s*ti\b", re.IGNORECASE), "rtx3090ti"),
    (re.compile(r"rtx\s*3090\b", re.IGNORECASE), "rtx3090"),
    (re.compile(r"rtx\s*3080\s*ti\b", re.IGNORECASE), "rtx3080ti"),
    (re.compile(r"rtx\s*3080\b", re.IGNORECASE), "rtx3080"),
    (re.compile(r"\brtx\s*a(\d{4})\b", re.IGNORECASE), lambda m: f"a{m.group(1)}"),
    (re.compile(r"\b(?:bw[-_\s]?1000|bw[-_\s]?1)\b", re.IGNORECASE), "bw1000"),
    (re.compile(r"\bgb200\b", re.IGNORECASE), "gb200"),
    (re.compile(r"\bb200\b", re.IGNORECASE), "b200"),
    (re.compile(r"\bb100\b", re.IGNORECASE), "b100"),
    (re.compile(r"\bh200\b", re.IGNORECASE), "h200"),
    (re.compile(r"\bh100\b", re.IGNORECASE), "h100"),
    (re.compile(r"\bh800\b", re.IGNORECASE), "h800"),
    (re.compile(r"\bh20\b", re.IGNORECASE), "h20"),
    (re.compile(r"\ba100\b", re.IGNORECASE), "a100"),
    (re.compile(r"\ba800\b", re.IGNORECASE), "a800"),
    (re.compile(r"\ba6000\b", re.IGNORECASE), "a6000"),
    (re.compile(r"\ba40\b", re.IGNORECASE), "a40"),
    (re.compile(r"\ba30\b", re.IGNORECASE), "a30"),
    (re.compile(r"\ba10\b", re.IGNORECASE), "a10"),
    (re.compile(r"\bl40s\b", re.IGNORECASE), "l40s"),
    (re.compile(r"\bl40\b", re.IGNORECASE), "l40"),
    (re.compile(r"\bl20\b", re.IGNORECASE), "l20"),
    (re.compile(r"\bl4\b", re.IGNORECASE), "l4"),
    (re.compile(r"\bv100s\b", re.IGNORECASE), "v100s"),
    (re.compile(r"\bv100\b", re.IGNORECASE), "v100"),
    (re.compile(r"\bt4\b", re.IGNORECASE), "t4"),
)


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True)
class CommandResult:
    """Result returned by `cmd_runner` (always executed with `shell=False`)."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CmdRunner = Callable[..., CommandResult]
TcpProber = Callable[[str, int, float], bool]
PortProber = Callable[[str, int], bool]


def default_cmd_runner(
    argv: Sequence[str],
    *,
    input_text: str | None = None,
    input_bytes: bytes | None = None,
    timeout_s: float = 60.0,
    cwd: str | Path | None = None,
) -> CommandResult:
    """Execute a subprocess command strictly with `shell=False`."""
    if not argv or not all(isinstance(a, str) and a != "" for a in argv):
        raise ValueError(f"Invalid command argv: {argv!r}")
    run_kw: dict[str, Any] = {
        "capture_output": True,
        "timeout": timeout_s,
        "shell": False,
    }
    if cwd is not None:
        run_kw["cwd"] = str(cwd)
    if input_bytes is not None:
        proc = subprocess.run(
            list(argv),
            input=input_bytes,
            **run_kw,
        )
        return CommandResult(
            returncode=int(proc.returncode),
            stdout=proc.stdout.decode("utf-8", errors="replace"),
            stderr=proc.stderr.decode("utf-8", errors="replace"),
        )
    proc_t = subprocess.run(
        list(argv),
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        **run_kw,
    )
    return CommandResult(
        returncode=int(proc_t.returncode),
        stdout=proc_t.stdout or "",
        stderr=proc_t.stderr or "",
    )


def default_tcp_prober(host: str, port: int, timeout_s: float = 3.0) -> bool:
    """Return True if a direct TCP connection to `(host, port)` succeeds within `timeout_s`."""
    try:
        with socket.create_connection((host, int(port)), timeout=max(0.2, float(timeout_s))):
            return True
    except OSError:
        return False


def default_port_is_free(bind_ip: str, port: int) -> bool:
    """Return True if `(bind_ip, port)` can be bound locally."""
    addr = bind_ip or "127.0.0.1"
    family = socket.AF_INET6 if ":" in addr else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((addr, int(port)))
        return True
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Strict validators & pure helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectTcpTransport:
    """Direct TCP SSH transport to a cloud instance (`HostName <host>`, `Port <port>`)."""

    host: str
    port: int = 22
    user: str = "root"
    ssh_key: str = ""
    kind: str = "direct"


@dataclass(frozen=True)
class JumpHostTransport:
    """SSH transport via OpenSSH `ProxyJump` bastion/relay host."""

    host: str
    port: int = 22
    user: str = "root"
    jump_host: str = ""
    ssh_key: str = ""
    kind: str = "jump"


@dataclass(frozen=True)
class ProxyCommandTransport:
    """SSH transport via an owner-only executable `ProxyCommand` wrapper script (e.g. Google Colab)."""

    proxy_argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    hostname: str = "colab-session"
    port: int = 22
    user: str = "root"
    ssh_key: str = ""
    wrapper_dir: str | Path | None = None
    kind: str = "proxy_command"


SshTransportSpec = Union[DirectTcpTransport, JumpHostTransport, ProxyCommandTransport]


def render_proxy_wrapper_script(transport: ProxyCommandTransport) -> str:
    """Render POSIX `#!/bin/sh` wrapper exporting env vars internally and `exec`ing `proxy_argv`.

    Keeps proxy credentials and `XDG_CONFIG_HOME` off `ps` command-line argv and out of `ssh_config`.
    """
    if not transport.proxy_argv:
        raise ValueError("ProxyCommandTransport.proxy_argv must be non-empty")
    clean_bin = validate_executable_bin(transport.proxy_argv[0], "proxyArgv[0]")
    clean_argv: list[str] = [clean_bin]
    for idx, raw_tok in enumerate(transport.proxy_argv[1:], start=1):
        tok = str(raw_tok)
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in tok):
            raise ValueError(f"ProxyCommandTransport.proxy_argv[{idx}] contains control characters")
        clean_argv.append(tok)

    lines = [
        "#!/bin/sh",
        "# Managed by REXP CloudSlurmManager (proxy wrapper)",
        "set -eu",
    ]
    for key in sorted(transport.env or {}):
        k_str = str(key)
        if not _ENV_VAR_NAME_RE.fullmatch(k_str):
            raise ValueError(f"Invalid ProxyCommandTransport environment variable name: {key!r}")
        v_str = str(transport.env[key])
        if "\x00" in v_str:
            raise ValueError(f"Invalid NUL byte in ProxyCommandTransport env value for {k_str!r}")
        lines.append(f"export {k_str}={shlex.quote(v_str)}")

    # Prevent `colab ssh --proxy-mode -s <sess>` from silently auto-creating a default CPU runtime
    # when the original GPU session expired and was pruned from `sessions.json`.
    colab_sess_name = ""
    if "--proxy-mode" in clean_argv:
        for i, tok in enumerate(clean_argv):
            if tok in ("-s", "--session") and i + 1 < len(clean_argv):
                colab_sess_name = str(clean_argv[i + 1]).strip()
                break
    if colab_sess_name:
        quoted_key = shlex.quote(f'"{colab_sess_name}"')
        err_prefix = shlex.quote(f"[rexp] Refusing colab ssh auto-create: session {colab_sess_name} absent from")
        lines.extend(
            [
                '_REXP_SESS_FILE=""',
                'if [ -n "${COLAB_CONFIG_DIR:-}" ] && [ -f "${COLAB_CONFIG_DIR}/sessions.json" ]; then',
                '  _REXP_SESS_FILE="${COLAB_CONFIG_DIR}/sessions.json"',
                'elif [ -f "${XDG_CONFIG_HOME:-$HOME/.config}/colab-cli/sessions.json" ]; then',
                '  _REXP_SESS_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/colab-cli/sessions.json"',
                "fi",
                f'if [ -n "$_REXP_SESS_FILE" ] && ! grep -qF {quoted_key} "$_REXP_SESS_FILE"; then',
                f'  printf "%s %s\\n" {err_prefix} "$_REXP_SESS_FILE" >&2',
                "  exit 1",
                "fi",
            ]
        )

    lines.append("exec " + " ".join(shlex.quote(tok) for tok in clean_argv))
    return "\n".join(lines) + "\n"


def write_proxy_wrapper_script(
    node_name: str,
    transport: ProxyCommandTransport,
    *,
    wrapper_dir: str | Path | None = None,
) -> Path:
    """Atomically write an owner-only executable wrapper script at `<wrapper_dir>/<node>.sh`."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    base_dir = (
        Path(str(wrapper_dir)).expanduser()
        if wrapper_dir is not None
        else (
            Path(str(transport.wrapper_dir)).expanduser()
            if transport.wrapper_dir is not None
            else (Path.home() / ".ssh" / "rexp-proxy")
        )
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(base_dir, 0o700)
        except OSError:
            pass

    target = base_dir / f"{clean_node}.sh"
    payload = _normalize_lf(render_proxy_wrapper_script(transport)).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(base_dir))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp_name, 0o700)
        os.replace(tmp_name, str(target))
        tmp_name = ""
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def validate_cloud_provider(
    provider: Any,
    *,
    allowed_providers: Collection[str] | None = None,
) -> str:
    clean = str(provider or "").strip().lower()
    allowed = allowed_providers if allowed_providers is not None else ALLOWED_CLOUD_PROVIDERS
    if clean not in allowed or not _PROVIDER_RE.fullmatch(clean):
        raise ValueError(f"Unsupported cloud provider: {provider!r}")
    return clean


def validate_cloud_instance_id(instance_id: Any) -> str:
    clean = str(instance_id or "").strip()
    if not clean or ".." in clean or not _INSTANCE_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid cloud instance ID: {instance_id!r}")
    return clean


def validate_controller_host(value: Any) -> str:
    clean = str(value or "").strip()
    if not clean or not _CTRL_HOST_RE.fullmatch(clean):
        raise ValueError(f"Invalid controllerHost: {value!r}")
    return clean


def validate_controller_ip(value: Any) -> str:
    clean = str(value or "").strip()
    if not clean:
        raise ValueError("controllerIp is required")
    try:
        ipaddress.ip_address(clean)
        return clean
    except ValueError:
        pass
    return validate_ssh_host(clean, "controllerIp")


def validate_slurm_gpu_type(gpu_type: Any) -> str:
    clean = str(gpu_type or "").strip().lower()
    if not clean or not _GPU_TYPE_RE.fullmatch(clean):
        raise ValueError(f"Invalid Slurm gpu_type {gpu_type!r}; must match ^[a-z0-9_]{{1,32}}$")
    return clean


def validate_executable_bin(value: Any, label: str) -> str:
    """Validate an executable binary name or path passed as `argv[0]` (`shell=False`)."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid {label}: {value!r}")
    clean = str(value).strip()
    if not clean or clean.startswith("-"):
        raise ValueError(f"Invalid {label}: {value!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch in _FORBIDDEN_BIN_CHARS for ch in clean):
        raise ValueError(f"Invalid {label}: {value!r}")
    if any(ch.isspace() for ch in clean) and not Path(clean).is_file():
        raise ValueError(f"Invalid {label} (whitespace disallowed unless existing executable file): {value!r}")
    return clean


def validate_ssh_identity_path(value: Any, label: str = "sshKey") -> str:
    """Validate an SSH IdentityFile path safe for OpenSSH config (no whitespace, quotes, or comments)."""
    clean = validate_ssh_path(value, label)
    if any(ch.isspace() or ch in _FORBIDDEN_SSH_KEY_CHARS for ch in clean):
        raise ValueError(f"Invalid SSH {label} (whitespace, quotes, or '#' not allowed): {value!r}")
    return clean


def parse_slurm_cluster_name(slurm_conf_text: str) -> str | None:
    """Extract and validate `ClusterName=...` from Hub `slurm.conf` content, or None if absent."""
    match = _CLUSTER_NAME_LINE_RE.search(_normalize_lf(str(slurm_conf_text or "")))
    if match is None:
        return None
    return validate_slurm_ident(match.group(1), label="ClusterName")


def _jump_host_short_aliases(jump_host: str) -> list[str]:
    """Return short alias hostnames from `ProxyJump`, stripping `user@` and `:port` and skipping IP literals."""
    aliases: list[str] = []
    for raw_hop in str(jump_host or "").split(","):
        hop = raw_hop.strip()
        if not hop:
            continue
        if "@" in hop:
            hop = hop.split("@", 1)[1].strip()
        if not hop:
            continue
        if hop.startswith("["):
            # Bracketed IPv6 literal (e.g. `[2001:db8::1]:2222`)
            continue
        host_part = hop.rsplit(":", 1)[0].strip() if ":" in hop else hop
        if not host_part:
            continue
        try:
            ipaddress.ip_address(host_part)
            continue
        except ValueError:
            pass
        if host_part not in aliases:
            aliases.append(host_part)
    return aliases


def sanitize_cloud_node_name(
    provider: str,
    instance_id: str,
    custom_name: str | None = None,
) -> str:
    """Validate an explicit cloud node name or derive a strict `^[a-z0-9][a-z0-9-]{1,47}$` name."""
    if custom_name is not None and str(custom_name).strip() != "":
        candidate = str(custom_name).strip()
        if not _NODE_NAME_RE.fullmatch(candidate):
            raise ValueError(
                f"Invalid cloud node name {custom_name!r}; must match ^[a-z0-9][a-z0-9-]{{1,47}}$"
            )
        return candidate

    clean_prov = str(provider or "").strip().lower()
    if not clean_prov or not _PROVIDER_RE.fullmatch(clean_prov):
        raise ValueError(f"Invalid cloud provider: {provider!r}")
    clean_prov_slug = re.sub(r"[^a-z0-9]+", "-", clean_prov).strip("-")

    raw_id = str(instance_id or "").strip()
    if not raw_id:
        raise ValueError("instance_id is required to derive a cloud node name")
    slug = re.sub(r"[^a-z0-9]+", "-", raw_id.lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot derive cloud node name from instance_id {instance_id!r}")
    if slug.startswith(f"{clean_prov_slug}-"):
        slug = slug[len(clean_prov_slug) + 1 :].strip("-")
    if not slug:
        slug = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:8]

    base = f"cloud-{clean_prov_slug}-{slug}"
    if len(base) > 48:
        digest = hashlib.sha256(f"{clean_prov}:{raw_id}".encode("utf-8")).hexdigest()[:6]
        prefix = base[: 48 - 7].rstrip("-")
        base = f"{prefix}-{digest}"
    base = base.rstrip("-")
    if not _NODE_NAME_RE.fullmatch(base):
        raise ValueError(f"Derived invalid cloud node name {base!r}")
    return base


def infer_slurm_gpu_type(gpu_name: str) -> str:
    """Infer a strict Slurm GRES GPU type (`^[a-z0-9_]{1,32}$`) from a vendor GPU display name."""
    raw = str(gpu_name or "").strip()
    if not raw:
        return "gpu"
    for pattern, target in _GPU_TYPE_RULES:
        match = pattern.search(raw)
        if match is not None:
            resolved = target(match) if callable(target) else target
            return validate_slurm_gpu_type(resolved)

    cleaned = re.sub(r"\b(?:nvidia|geforce|tesla|quadro|server|edition|blackwell|ada|gpu|dcu)\b", " ", raw, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_")
    if not slug:
        slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    slug = (slug or "gpu")[:32].rstrip("_") or "gpu"
    return validate_slurm_gpu_type(slug)


def parse_slurmd_c_topology(output: str) -> dict[str, int]:
    """Parse `/usr/sbin/slurmd -C` output into exact Slurm node topology fields.

    Supports both `Sockets=` and `SocketsPerBoard=` (multiplied by `Boards=` when present),
    and caps `real_memory` at 92% of reported `RealMemory` with a floor of 1024 MiB.
    """
    text = str(output or "")
    kv: dict[str, str] = {}
    for key, val in _SLURMD_KV_RE.findall(text):
        kv[key] = val

    def _req_pos_int(name: str) -> int:
        raw = kv.get(name)
        if raw is None or not raw.isdigit():
            raise ValueError(f"slurmd -C output missing integer field {name!r}")
        parsed = int(raw)
        if parsed < 1:
            raise ValueError(f"slurmd -C field {name!r} must be >= 1, got {parsed}")
        return parsed

    cpus = _req_pos_int("CPUs")
    boards = 1
    if "Boards" in kv:
        boards = _req_pos_int("Boards")

    if "Sockets" in kv:
        sockets = _req_pos_int("Sockets")
        sockets_per_board = max(1, sockets // boards) if boards > 1 else sockets
    elif "SocketsPerBoard" in kv:
        sockets_per_board = _req_pos_int("SocketsPerBoard")
        sockets = boards * sockets_per_board
    else:
        raise ValueError("slurmd -C output missing both 'Sockets' and 'SocketsPerBoard'")

    cores_per_socket = _req_pos_int("CoresPerSocket")
    threads_per_core = _req_pos_int("ThreadsPerCore")
    raw_real_memory = _req_pos_int("RealMemory")
    scaled_memory = max(REAL_MEMORY_FLOOR_MIB, int(raw_real_memory * REAL_MEMORY_SCALE))

    return {
        "cpus": cpus,
        "boards": boards,
        "sockets": sockets,
        "sockets_per_board": sockets_per_board,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": threads_per_core,
        "raw_real_memory": raw_real_memory,
        "real_memory": scaled_memory,
    }


# ---------------------------------------------------------------------------
# Pure config rendering & managed file editing helpers
# ---------------------------------------------------------------------------


_GPU_DEV_MARKER = "---REXP-GPU-DEVS---"
_GPU_SMI_MARKER = "---REXP-GPU-SMI---"
_GPU_PROC_MARKER = "---REXP-GPU-PROC---"
_NVIDIA_DEV_RE = re.compile(r"^/dev/nvidia(\d+)$")
_PROC_HEADER_BUS_RE = re.compile(r"^===/proc/driver/nvidia/gpus/([^/]+)/information===$")


def _normalize_pci_bus_id(raw: str) -> str:
    clean = str(raw or "").strip().lower()
    if not clean:
        return ""
    parts = clean.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        parts[0] = parts[0][4:]
        return ":".join(parts)
    return clean


def parse_remote_gpu_devices(output: str) -> list[str]:
    """Extract sorted real `/dev/nvidia<N>` container device paths after `_GPU_DEV_MARKER`."""
    text = str(output or "")
    if _GPU_DEV_MARKER not in text:
        return []
    _, tail = text.split(_GPU_DEV_MARKER, 1)
    found: dict[int, str] = {}
    for line in tail.splitlines():
        clean = line.strip()
        if clean.startswith("---REXP-GPU-"):
            break
        m = _NVIDIA_DEV_RE.fullmatch(clean)
        if m:
            idx = int(m.group(1))
            found[idx] = f"/dev/nvidia{idx}"
    return [found[k] for k in sorted(found)]


def parse_remote_gpu_uuid_map(output: str) -> dict[int, int]:
    """Resolve authoritative `{nvidia_device_minor: container_nvidia_smi_index}` via GPU UUID / PCI Bus ID.

    Correlates `nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader,nounits`
    against `/proc/driver/nvidia/gpus/*/information` (`GPU UUID`, `Bus Location`, `Device Minor`).
    Returns `{}` when either section is absent or incomplete so callers fall back safely.
    """
    text = str(output or "")
    if _GPU_SMI_MARKER not in text or _GPU_PROC_MARKER not in text:
        return {}

    _, after_smi = text.split(_GPU_SMI_MARKER, 1)
    smi_section, _, after_proc = after_smi.partition(_GPU_PROC_MARKER)
    proc_section = after_proc

    smi_rows: list[tuple[int, str, str]] = []
    for raw_line in smi_section.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("---REXP-GPU-"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            local_idx = int(parts[0])
        except ValueError:
            continue
        if local_idx < 0:
            continue
        uuid_val = parts[1].strip()
        pci_val = _normalize_pci_bus_id(parts[2]) if len(parts) >= 3 else ""
        smi_rows.append((local_idx, uuid_val, pci_val))

    if not smi_rows:
        return {}

    proc_by_uuid: dict[str, int] = {}
    proc_by_pci: dict[str, int] = {}
    cur_bus = ""
    cur_uuid = ""
    cur_minor: int | None = None

    def _flush_proc_record() -> None:
        nonlocal cur_bus, cur_uuid, cur_minor
        if cur_minor is not None and cur_minor >= 0:
            if cur_uuid and cur_uuid.lower() not in ("n/a", "[n/a]", "unknown"):
                proc_by_uuid[cur_uuid.lower()] = cur_minor
            if cur_bus:
                proc_by_pci[_normalize_pci_bus_id(cur_bus)] = cur_minor
        cur_bus = ""
        cur_uuid = ""
        cur_minor = None

    for raw_line in proc_section.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("---REXP-GPU-"):
            break
        m_hdr = _PROC_HEADER_BUS_RE.fullmatch(line)
        if m_hdr:
            _flush_proc_record()
            cur_bus = _normalize_pci_bus_id(m_hdr.group(1))
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k_low = k.strip().lower()
        v_clean = v.strip()
        if k_low == "gpu uuid":
            cur_uuid = v_clean
        elif k_low == "bus location":
            if v_clean:
                cur_bus = _normalize_pci_bus_id(v_clean)
        elif k_low == "device minor":
            try:
                cur_minor = int(v_clean)
            except ValueError:
                cur_minor = None
    _flush_proc_record()

    minor_to_local: dict[int, int] = {}
    used_locals: set[int] = set()
    for local_idx, uuid_val, pci_val in smi_rows:
        minor: int | None = None
        if uuid_val and uuid_val.lower() in proc_by_uuid:
            minor = proc_by_uuid[uuid_val.lower()]
        elif pci_val and pci_val in proc_by_pci:
            minor = proc_by_pci[pci_val]
        if minor is None or minor in minor_to_local or local_idx in used_locals:
            continue
        minor_to_local[minor] = local_idx
        used_locals.add(local_idx)
    return minor_to_local


def render_container_cgroup_conf() -> str:
    """Render container `/etc/slurm/cgroup.conf` with `CgroupPlugin=disabled`."""
    return (
        "# Managed by REXP CloudSlurmManager (container mode)\n"
        "CgroupPlugin=disabled\n"
    )


def _is_dcu_gpu_type(gpu_type: str) -> bool:
    gt_low = str(gpu_type or "").strip().lower()
    return any(tok in gt_low for tok in ("bw1000", "dcu", "gfx9", "k100", "z100", "rocm"))


def _infer_cloud_accelerator(
    *,
    provider: str = "",
    gpu_type: str = "",
    gpu_count: int = 0,
    features: Sequence[str] = (),
) -> str:
    """Infer node accelerator family (`dcu`/`nvidia`/`none`) for cloud-attached Slurm nodes."""
    prov_low = str(provider or "").strip().lower()
    if _is_dcu_gpu_type(gpu_type) or any(_is_dcu_gpu_type(str(f or "")) for f in (features or ())):
        return "dcu"
    if int(gpu_count or 0) > 0:
        if prov_low == "scnet":
            return "dcu"
        return "nvidia"
    return "none"


def render_container_gres_conf(
    node_name: str,
    gpu_type: str,
    gpu_count: int,
    *,
    device_files: Sequence[str] | None = None,
) -> str:
    """Render `gres.conf` line(s) for a Slurm node using real container GPU device paths."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    count = parse_strict_int(gpu_count, "gpu_count", default=0)
    if count < 0 or count > 64:
        raise ValueError(f"gpu_count must be between 0 and 64, got {count}")
    if count == 0:
        return f"# No GPUs configured for {clean_node}\n"
    clean_type = validate_slurm_gpu_type(gpu_type)
    if _is_dcu_gpu_type(clean_type):
        if count == 1:
            return f"NodeName={clean_node} Name=gpu Type={clean_type} File=/dev/kfd\n"
        return f"NodeName={clean_node} AutoDetect=rsmi\n"
    if device_files:
        valid_devs: dict[int, str] = {}
        for raw in device_files:
            clean_dev = str(raw or "").strip()
            m = _NVIDIA_DEV_RE.fullmatch(clean_dev)
            if not m:
                raise ValueError(f"Invalid NVIDIA device file path: {raw!r}")
            idx = int(m.group(1))
            valid_devs[idx] = f"/dev/nvidia{idx}"
        ordered = [valid_devs[k] for k in sorted(valid_devs)]
        if len(ordered) < count:
            raise ValueError(
                f"Container exposed {len(ordered)} NVIDIA device(s) ({ordered}) but gpu_count={count}"
            )
        selected = ordered[:count]
        return "".join(
            f"NodeName={clean_node} Name=gpu Type={clean_type} File={dev}\n"
            for dev in selected
        )
    dev_file = "/dev/nvidia0" if count == 1 else f"/dev/nvidia[0-{count - 1}]"
    return f"NodeName={clean_node} Name=gpu Type={clean_type} File={dev_file}\n"


def _format_slurm_node_line(
    *,
    node_name: str,
    node_addr: str,
    port: int,
    topology: Mapping[str, int],
    gpu_type: str = "",
    gpu_count: int = 0,
    features: Sequence[str] = (),
) -> str:
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    clean_addr = validate_controller_ip(node_addr)
    port_int = parse_strict_int(port, "port")
    if not (1 <= port_int <= 65535):
        raise ValueError(f"Invalid Slurm port: {port_int}")

    cpus = parse_strict_int(topology["cpus"], "cpus")
    sockets = parse_strict_int(topology["sockets"], "sockets")
    cores = parse_strict_int(topology["cores_per_socket"], "cores_per_socket")
    threads = parse_strict_int(topology["threads_per_core"], "threads_per_core")
    real_mem = parse_strict_int(topology["real_memory"], "real_memory")

    parts = [
        f"NodeName={clean_node}",
        f"NodeAddr={clean_addr}",
        f"Port={port_int}",
        f"CPUs={cpus}",
        f"Sockets={sockets}",
        f"CoresPerSocket={cores}",
        f"ThreadsPerCore={threads}",
        f"RealMemory={real_mem}",
    ]
    gcount = parse_strict_int(gpu_count, "gpu_count", default=0)
    if gcount < 0 or gcount > 64:
        raise ValueError(f"gpu_count out of range: {gcount}")
    if gcount > 0:
        gtype = validate_slurm_gpu_type(gpu_type)
        parts.append(f"Gres=gpu:{gtype}:{gcount}")
    clean_feats: list[str] = []
    for f in features:
        ft = str(f or "").strip()
        if ft:
            clean_feats.append(validate_slurm_ident(ft, label="feature"))
    if clean_feats:
        parts.append(f"Features={','.join(dict.fromkeys(clean_feats))}")
    parts.append("State=UNKNOWN")
    return " ".join(parts)


def render_container_slurm_conf(
    *,
    node_name: str,
    controller_host: str,
    topology: Mapping[str, int],
    partition: str = DEFAULT_CLOUD_PARTITION,
    gpu_type: str = "",
    gpu_count: int = 0,
    cluster_name: str = "rexp",
    slurmctld_port: int = DEFAULT_SLURMCTLD_PORT,
    slurmd_port: int = DEFAULT_SLURMD_PORT,
    features: Sequence[str] = (),
) -> str:
    """Render container-side `/etc/slurm/slurm.conf` for Slurm 26.11 without systemd or munged."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    clean_ctrl = validate_controller_host(controller_host)
    clean_part = validate_slurm_ident(partition, label="partition")
    clean_cluster = validate_slurm_ident(cluster_name, label="cluster_name")
    ctld_port = parse_strict_int(slurmctld_port, "slurmctld_port")
    d_port = parse_strict_int(slurmd_port, "slurmd_port")
    if not (1 <= ctld_port <= 65535) or not (1 <= d_port <= 65535):
        raise ValueError("Slurm ports must be in 1..65535")

    node_line = _format_slurm_node_line(
        node_name=clean_node,
        node_addr="127.0.0.1",
        port=d_port,
        topology=topology,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        features=features,
    )
    lines = [
        "# Managed by REXP CloudSlurmManager (container Slurm 26.11)",
        f"ClusterName={clean_cluster}",
        f"SlurmctldHost={clean_ctrl}(127.0.0.1)",
        f"SlurmctldPort={ctld_port}",
        f"SlurmdPort={d_port}",
        "AuthType=auth/slurm",
        "CredType=cred/slurm",
        "SlurmUser=slurm",
        "SlurmdUser=root",
        "SlurmdPidFile=/run/slurm/slurmd.pid",
        "SlurmdLogFile=/var/log/slurmd.log",
        "SlurmdSpoolDir=/var/spool/slurmd",
        "StateSaveLocation=/var/spool/slurmctld",
        "SwitchType=switch/none",
        "ProctrackType=proctrack/linuxproc",
        "TaskPlugin=task/none",
        "JobAcctGatherType=jobacct_gather/none",
        "ReturnToService=2",
        "SelectType=select/cons_tres",
        "SelectTypeParameters=CR_Core_Memory",
        "Prolog=/usr/local/lib/rexp/prolog.sh",
        "Epilog=/usr/local/lib/rexp/epilog.sh",
        "TaskProlog=/usr/local/lib/rexp/task_prolog.sh",
    ]
    if int(gpu_count or 0) > 0:
        lines.append("GresTypes=gpu")
    lines.extend(
        [
            "",
            node_line,
            f"PartitionName={clean_part} Nodes={clean_node} Default=NO MaxTime=INFINITE State=UP",
            "",
        ]
    )
    return "\n".join(lines)


def proxy_control_socket_path(wrapper_path: str | Path, node_name: str) -> Path:
    """Deterministic owner-dir OpenSSH ControlPath socket for single-WebSocket ProxyCommand multiplexing."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    digest = hashlib.sha256(clean_node.encode("utf-8")).hexdigest()[:12]
    return Path(str(wrapper_path)).expanduser().parent / f"cm-{digest}.sock"


def render_ssh_config_block(
    *,
    node_name: str,
    ssh_host: str = "",
    ssh_port: int = 22,
    ssh_user: str = "root",
    ssh_key: str = "",
    jump_host: str = "",
    include_user_ssh_config: bool = True,
    transport: SshTransportSpec | None = None,
    proxy_wrapper_path: str | Path | None = None,
) -> str:
    """Render an OpenSSH config `Host` stanza with strict input validation."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)

    if isinstance(transport, ProxyCommandTransport):
        if proxy_wrapper_path is None or not str(proxy_wrapper_path).strip():
            raise ValueError("proxy_wrapper_path is required when rendering ProxyCommandTransport")
        clean_wrapper = validate_ssh_path(str(proxy_wrapper_path).strip(), "proxyWrapperPath")
        clean_host = validate_ssh_host(transport.hostname or "colab-session", "sshHost")
        port_int = parse_strict_int(transport.port, "sshPort", default=22)
        if not (1 <= port_int <= 65535):
            raise ValueError(f"SSH port out of range: {port_int}")
        clean_user = validate_ssh_user(transport.user or "root", "sshUser")
        eff_key = str(transport.ssh_key or ssh_key or "").strip()
        lines = [
            f"Host {clean_node}",
            f"    HostName {clean_host}",
            f"    Port {port_int}",
            f"    User {clean_user}",
        ]
        if eff_key:
            clean_key = validate_ssh_identity_path(eff_key, "sshKey")
            lines.append(f'    IdentityFile "{clean_key}"')
            lines.append("    IdentitiesOnly yes")
        lines.extend(
            [
                f"    ProxyCommand {shlex.quote(clean_wrapper)}",
                "    StrictHostKeyChecking no",
                "    UserKnownHostsFile /dev/null",
            ]
        )
        ctrl_sock = proxy_control_socket_path(clean_wrapper, clean_node)
        ctrl_sock_str = str(ctrl_sock).replace("\\", "/")
        if len(ctrl_sock_str) <= 95:
            lines.extend(
                [
                    "    ControlMaster auto",
                    f'    ControlPath "{ctrl_sock_str}"',
                    "    ControlPersist no",
                ]
            )
        lines.extend(
            [
                "    ServerAliveInterval 15",
                "    ServerAliveCountMax 3",
            ]
        )
        return "\n".join(lines) + "\n"

    if isinstance(transport, DirectTcpTransport):
        ssh_host = transport.host
        ssh_port = transport.port
        ssh_user = transport.user
        ssh_key = transport.ssh_key or ssh_key
        jump_host = ""
    elif isinstance(transport, JumpHostTransport):
        ssh_host = transport.host
        ssh_port = transport.port
        ssh_user = transport.user
        ssh_key = transport.ssh_key or ssh_key
        jump_host = transport.jump_host

    clean_host = validate_ssh_host(ssh_host, "sshHost")
    port_int = parse_strict_int(ssh_port, "sshPort")
    if not (1 <= port_int <= 65535):
        raise ValueError(f"SSH port out of range: {port_int}")
    clean_user = validate_ssh_user(ssh_user or "root", "sshUser")

    clean_jump = validate_ssh_jump_host(str(jump_host).strip(), "jumpHost") if (jump_host and str(jump_host).strip()) else ""
    lines = []
    if clean_jump and include_user_ssh_config:
        short_aliases = _jump_host_short_aliases(clean_jump)
        if short_aliases:
            lines.append(f"Host {' '.join(short_aliases)}")
            lines.append("    Include ~/.ssh/config")

    lines.extend(
        [
            f"Host {clean_node}",
            f"    HostName {clean_host}",
            f"    Port {port_int}",
            f"    User {clean_user}",
        ]
    )
    if ssh_key and str(ssh_key).strip():
        clean_key = validate_ssh_identity_path(str(ssh_key).strip(), "sshKey")
        lines.append(f'    IdentityFile "{clean_key}"')
        lines.append("    IdentitiesOnly yes")
    if clean_jump:
        lines.append(f"    ProxyJump {clean_jump}")
    lines.extend(
        [
            "    StrictHostKeyChecking accept-new",
            "    ServerAliveInterval 15",
            "    ServerAliveCountMax 3",
        ]
    )
    return "\n".join(lines) + "\n"


def _normalize_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def upsert_managed_block(
    content: str,
    marker_id: str,
    block_body: str,
    *,
    prefix: str = "REXP_CLOUD",
) -> str:
    """Insert or idempotently replace a `# BEGIN <prefix> <marker_id>` managed block (CRLF-tolerant)."""
    clean_id = str(marker_id or "").strip()
    if not clean_id or any(ch in clean_id for ch in ("\r", "\n")):
        raise ValueError(f"Invalid managed block marker_id: {marker_id!r}")
    norm_content = _normalize_lf(content)
    norm_body = _normalize_lf(block_body).rstrip("\n")
    begin_line = f"# BEGIN {prefix} {clean_id}"
    end_line = f"# END {prefix} {clean_id}"
    new_block = f"{begin_line}\n{norm_body}\n{end_line}\n"

    pattern = re.compile(
        rf"(?m)^{re.escape(begin_line)}\n(?:.*?\n)?^{re.escape(end_line)}\n?",
        re.DOTALL,
    )
    if pattern.search(norm_content):
        return pattern.sub(lambda _m: new_block, norm_content, count=1)

    base = norm_content
    if base and not base.endswith("\n"):
        base += "\n"
    if base and not base.endswith("\n\n"):
        base += "\n"
    return base + new_block


def remove_managed_block(
    content: str,
    marker_id: str,
    *,
    prefix: str = "REXP_CLOUD",
) -> str:
    """Remove a `# BEGIN <prefix> <marker_id>` ... `# END <prefix> <marker_id>` block cleanly (CRLF-tolerant)."""
    clean_id = str(marker_id or "").strip()
    if not clean_id or any(ch in clean_id for ch in ("\r", "\n")):
        raise ValueError(f"Invalid managed block marker_id: {marker_id!r}")
    norm_content = _normalize_lf(content)
    begin_line = f"# BEGIN {prefix} {clean_id}"
    end_line = f"# END {prefix} {clean_id}"
    pattern = re.compile(
        rf"(?m)\n?^{re.escape(begin_line)}\n(?:.*?\n)?^{re.escape(end_line)}\n?",
        re.DOTALL,
    )
    updated = pattern.sub("\n", norm_content)
    updated = re.sub(r"\n{3,}", "\n\n", updated)
    updated = updated.lstrip("\n")
    if updated and not updated.endswith("\n"):
        updated += "\n"
    return updated


def _split_partition_nodes(raw_nodes: str) -> list[str]:
    return [n.strip() for n in str(raw_nodes or "").split(",") if n.strip()]


def _rewrite_partition_nodes(line: str, nodes: Sequence[str]) -> str:
    nodes_csv = ",".join(nodes)
    nodes_re = re.compile(r"\bNodes=[^\s]*")
    if nodes_re.search(line):
        if nodes_csv:
            return nodes_re.sub(f"Nodes={nodes_csv}", line, count=1)
        return re.sub(r"\s+\bNodes=[^\s]*", "", line, count=1)
    if not nodes_csv:
        return line
    return re.sub(r"^(PartitionName=[^\s]+)", rf"\1 Nodes={nodes_csv}", line, count=1)


def upsert_slurm_conf_node(
    content: str,
    *,
    node_name: str,
    controller_ip: str,
    local_port: int,
    topology: Mapping[str, int],
    partition: str = DEFAULT_CLOUD_PARTITION,
    gpu_type: str = "",
    gpu_count: int = 0,
    features: Sequence[str] = (),
) -> str:
    """Upsert Hub `slurm.conf` `NodeName=...` managed block and add node to `PartitionName=<partition>`."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    clean_part = validate_slurm_ident(partition, label="partition")
    node_line = _format_slurm_node_line(
        node_name=clean_node,
        node_addr=controller_ip,
        port=local_port,
        topology=topology,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        features=features,
    )
    updated = upsert_managed_block(content, clean_node, node_line, prefix="REXP_CLOUD")

    if int(gpu_count or 0) > 0 and str(gpu_type or "").strip():
        tres_gpu_tok = f"gres/gpu:{validate_slurm_gpu_type(gpu_type)}"
        tres_re = re.compile(r"(?m)^(AccountingStorageTRES=)([^\r\n#]+)(.*)$")
        tres_m = tres_re.search(updated)
        if tres_m is not None:
            raw_vals = tres_m.group(2).strip()
            existing_tres = [t.strip() for t in raw_vals.split(",") if t.strip()]
            if tres_gpu_tok not in existing_tres:
                new_tres_line = f"{tres_m.group(1)}{raw_vals},{tres_gpu_tok}{tres_m.group(3)}"
                updated = updated[: tres_m.start()] + new_tres_line + updated[tres_m.end() :]

    part_re = re.compile(rf"(?m)^PartitionName={re.escape(clean_part)}(?:\s+.*)?$")
    match = part_re.search(updated)
    if match is not None:
        old_line = match.group(0)
        nodes_m = re.search(r"\bNodes=([^\s]*)", old_line)
        existing_nodes = _split_partition_nodes(nodes_m.group(1)) if nodes_m else []
        if clean_node not in existing_nodes:
            existing_nodes.append(clean_node)
        new_line = _rewrite_partition_nodes(old_line, existing_nodes)
        updated = updated[: match.start()] + new_line + updated[match.end() :]
    else:
        part_line = f"PartitionName={clean_part} Nodes={clean_node} Default=NO MaxTime=INFINITE State=UP"
        updated = upsert_managed_block(updated, clean_part, part_line, prefix="REXP_CLOUD_PARTITION")

    return updated


def remove_slurm_conf_node(
    content: str,
    *,
    node_name: str,
    partition: str | None = None,
) -> str:
    """Remove a cloud node from Hub `slurm.conf` and prune it from `PartitionName=...`."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    clean_part = validate_slurm_ident(partition, label="partition") if partition else None

    updated = remove_managed_block(_normalize_lf(content), clean_node, prefix="REXP_CLOUD")
    # Also remove any unmanaged bare `NodeName=<node_name> ...` line if present
    bare_node_re = re.compile(rf"(?m)^NodeName={re.escape(clean_node)}(?:\s+.*)?\n?")
    updated = bare_node_re.sub("", updated)

    # First check managed partition blocks
    managed_part_re = re.compile(
        r"(?m)^# BEGIN REXP_CLOUD_PARTITION (?P<pname>[^\s]+)\n(?P<body>.*?)\n^# END REXP_CLOUD_PARTITION (?P=pname)\n?",
        re.DOTALL,
    )

    def _update_managed_part(m: re.Match[str]) -> str:
        pname = m.group("pname")
        if clean_part and pname != clean_part:
            return m.group(0)
        body = m.group("body").strip()
        nodes_m = re.search(r"\bNodes=([^\s]*)", body)
        if not nodes_m:
            return m.group(0)
        existing = _split_partition_nodes(nodes_m.group(1))
        if clean_node not in existing:
            return m.group(0)
        remaining = [n for n in existing if n != clean_node]
        if not remaining:
            return ""
        new_body = _rewrite_partition_nodes(body, remaining)
        return f"# BEGIN REXP_CLOUD_PARTITION {pname}\n{new_body}\n# END REXP_CLOUD_PARTITION {pname}\n"

    updated = managed_part_re.sub(_update_managed_part, updated)

    # Also update any unmanaged `PartitionName=...` line mentioning `clean_node`
    part_line_re = re.compile(r"(?m)^PartitionName=(?P<pname>[^\s]+)(?P<rest>.*)$")

    def _update_unmanaged_part(m: re.Match[str]) -> str:
        pname = m.group("pname")
        if clean_part and pname != clean_part:
            return m.group(0)
        line = m.group(0)
        nodes_m = re.search(r"\bNodes=([^\s]*)", line)
        if not nodes_m:
            return line
        existing = _split_partition_nodes(nodes_m.group(1))
        if clean_node not in existing:
            return line
        remaining = [n for n in existing if n != clean_node]
        return _rewrite_partition_nodes(line, remaining)

    updated = part_line_re.sub(_update_unmanaged_part, updated)
    updated = re.sub(r"\n{3,}", "\n\n", updated).lstrip("\n")
    if updated and not updated.endswith("\n"):
        updated += "\n"
    return updated


def upsert_gres_conf_node(
    content: str,
    *,
    node_name: str,
    gpu_type: str,
    gpu_count: int,
    device_files: Sequence[str] | None = None,
) -> str:
    """Upsert Hub `gres.conf` managed block for a cloud node (or remove when `gpu_count == 0`)."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    count = parse_strict_int(gpu_count, "gpu_count", default=0)
    if count <= 0:
        return remove_gres_conf_node(content, node_name=clean_node)
    line = render_container_gres_conf(clean_node, gpu_type, count, device_files=device_files)
    return upsert_managed_block(content, clean_node, line, prefix="REXP_CLOUD")


def remove_gres_conf_node(content: str, *, node_name: str) -> str:
    """Remove Hub `gres.conf` entries for a cloud node."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    updated = remove_managed_block(_normalize_lf(content), clean_node, prefix="REXP_CLOUD")
    bare_re = re.compile(rf"(?m)^NodeName={re.escape(clean_node)}(?:\s+.*)?\n?")
    updated = bare_re.sub("", updated)
    updated = re.sub(r"\n{3,}", "\n\n", updated).lstrip("\n")
    if updated and not updated.endswith("\n"):
        updated += "\n"
    return updated


def build_ssh_tunnel_argv(
    *,
    ssh_bin: str = "ssh",
    ssh_config_path: str | Path,
    controller_ip: str,
    local_port: int,
    node_name: str,
    slurmctld_port: int = DEFAULT_SLURMCTLD_PORT,
    slurmd_port: int = DEFAULT_SLURMD_PORT,
    hub_stage_forward_port: int = 0,
    hub_local_host: str = "127.0.0.1",
    hub_local_port: int = 0,
    control_master: bool = False,
) -> list[str]:
    """Build strict `shell=False` argv for the bidirectional Hub <-> cloud Slurm SSH tunnel."""
    clean_bin = validate_executable_bin(ssh_bin or "ssh", "sshBin")
    clean_cfg = validate_ssh_path(str(ssh_config_path), "sshConfigPath")
    clean_ip = validate_controller_ip(controller_ip)
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    lport = parse_strict_int(local_port, "local_port")
    cport = parse_strict_int(slurmctld_port, "slurmctld_port")
    dport = parse_strict_int(slurmd_port, "slurmd_port")
    hsport = parse_strict_int(hub_stage_forward_port, "hub_stage_forward_port", default=0)
    hlport = parse_strict_int(hub_local_port, "hub_local_port", default=0)
    if not (1 <= lport <= 65535 and 1 <= cport <= 65535 and 1 <= dport <= 65535):
        raise ValueError("Tunnel ports must be in 1..65535")
    if not (0 <= hsport <= 65535 and 0 <= hlport <= 65535):
        raise ValueError("Hub staging tunnel ports must be in 0..65535")
    if hsport > 0 and hlport > 0 and hsport in (cport, dport):
        raise ValueError(
            f"hub_stage_forward_port ({hsport}) cannot collide with slurmctld_port ({cport}) or slurmd_port ({dport})"
        )
    clean_hub_host = validate_controller_ip(str(hub_local_host or "127.0.0.1").strip() or "127.0.0.1")
    bind_ip = f"[{clean_ip}]" if ":" in clean_ip else clean_ip
    hub_bind = f"[{clean_hub_host}]" if ":" in clean_hub_host else clean_hub_host
    argv = [
        clean_bin,
        "-F",
        clean_cfg,
        "-N",
        *(["-M", "-o", "ControlPersist=no"] if control_master else []),
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"{bind_ip}:{lport}:127.0.0.1:{dport}",
        "-R",
        f"127.0.0.1:{cport}:{bind_ip}:{cport}",
    ]
    if hsport > 0 and hlport > 0:
        argv.extend(["-R", f"127.0.0.1:{hsport}:{hub_bind}:{hlport}"])
    argv.append(clean_node)
    return argv


def validate_sync_users(raw_users: Sequence[Any]) -> list[tuple[str, int | None]]:
    """Validate execution accounts (`(posix_username, uid_or_None)` with explicit `uid >= 1000`).

    Merges duplicate usernames preferring an explicit concrete `uid >= 1000` over `None`.
    Entries with an explicit `uid < 1000` (or non-integer/bool uid) are rejected rather
    than silently degraded to `None`.
    """
    out: list[tuple[str, int | None]] = []
    idx_by_name: dict[str, int] = {}
    for item in raw_users or ():
        uname: Any = None
        has_uid = False
        uid_val: Any = None
        if isinstance(item, Mapping):
            uname = item.get("username") or item.get("server_username") or item.get("serverUsername")
            if "uid" in item and item["uid"] is not None:
                has_uid = True
                uid_val = item["uid"]
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            uname = item[0]
            if len(item) >= 2 and item[1] is not None:
                has_uid = True
                uid_val = item[1]
        elif isinstance(item, str):
            uname = item
        else:
            continue
        try:
            clean_name = validate_posix_username(uname, label="syncUser", forbid_system=True)
        except AccountBindingError:
            continue
        clean_uid: int | None = None
        if has_uid:
            if isinstance(uid_val, bool):
                continue
            try:
                parsed_uid = parse_strict_int(uid_val, "uid")
            except ValueError:
                continue
            if parsed_uid < 1000:
                continue
            clean_uid = parsed_uid

        existing_idx = idx_by_name.get(clean_name)
        if existing_idx is None:
            idx_by_name[clean_name] = len(out)
            out.append((clean_name, clean_uid))
        elif out[existing_idx][1] is None and clean_uid is not None:
            out[existing_idx] = (clean_name, clean_uid)
    return out


def validate_container_root_users(raw_users: Sequence[Any] | None) -> tuple[str, ...]:
    """Strictly validate explicit POSIX usernames allowed container-local passwordless sudo (`containerRootUsers`)."""
    if raw_users is None:
        return ()
    if isinstance(raw_users, (str, bytes, bytearray)) or not isinstance(raw_users, Sequence):
        raise ValueError(f"containerRootUsers must be a list of POSIX usernames, got {type(raw_users).__name__}")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_users:
        if not isinstance(item, str):
            raise ValueError(f"containerRootUsers entries must be strings, got {item!r}")
        try:
            clean = validate_posix_username(item, label="containerRootUser", forbid_system=True)
        except AccountBindingError as exc:
            raise ValueError(str(exc)) from exc
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


def render_remote_bootstrap_script(
    *,
    container_cgroup_conf: str,
    container_slurm_conf: str,
    container_gres_conf: str,
    node_name: str | None = None,
    sync_users: Sequence[tuple[str, int | None]] = (),
    slurm_key_b64: str | None = None,
    grant_container_root: bool = False,
    container_root_users: Sequence[str] = (),
) -> str:
    """Render deterministic POSIX shell script fed to `ssh ... sh -s` via stdin (zero argv injection)."""
    if node_name is not None and str(node_name).strip() != "":
        clean_node = sanitize_cloud_node_name("cloud", str(node_name), custom_name=str(node_name))
    else:
        m_node = re.search(r"(?m)^NodeName=([^\s]+)", str(container_slurm_conf or ""))
        if m_node is None:
            raise ValueError("node_name is required for render_remote_bootstrap_script")
        clean_node = sanitize_cloud_node_name("cloud", m_node.group(1), custom_name=m_node.group(1))

    cgroup_b64 = base64.b64encode(container_cgroup_conf.encode("utf-8")).decode("ascii")
    slurm_b64 = base64.b64encode(container_slurm_conf.encode("utf-8")).decode("ascii")
    gres_b64 = base64.b64encode(container_gres_conf.encode("utf-8")).decode("ascii")
    validated_root_users = validate_container_root_users(container_root_users)

    lines = [
        "set -eu",
        "_REXP_KEY_OK=0",
        "trap 'if [ \"$_REXP_KEY_OK\" != \"1\" ]; then rm -f /etc/slurm/slurm.key; fi' EXIT",
        "chmod 1777 /tmp 2>/dev/null || true",
        "if [ -x /opt/bin/nvidia-smi ] && [ ! -e /usr/local/bin/nvidia-smi ]; then ln -sf /opt/bin/nvidia-smi /usr/local/bin/nvidia-smi; fi",
        "if [ -d /usr/lib64-nvidia ]; then echo /usr/lib64-nvidia > /etc/ld.so.conf.d/rexp-colab-nvidia.conf && ldconfig 2>/dev/null || true; fi",
        "if ! id -u slurm >/dev/null 2>&1; then",
        "    useradd -r -M -g slurm -s /usr/sbin/nologin slurm 2>/dev/null || useradd -r -M -s /usr/sbin/nologin slurm || true",
        "fi",
        "mkdir -p /etc/slurm /run/slurm /var/spool/slurmd /var/spool/slurmctld /usr/local/lib/rexp",
        "chown root:root /run/slurm /var/spool/slurmd",
        "chmod 0755 /run/slurm /var/spool/slurmd",
        f"printf '%s' {shlex.quote(cgroup_b64)} | base64 -d > /etc/slurm/cgroup.conf",
        f"printf '%s' {shlex.quote(slurm_b64)} | base64 -d > /etc/slurm/slurm.conf",
        f"printf '%s' {shlex.quote(gres_b64)} | base64 -d > /etc/slurm/gres.conf",
        "chmod 0644 /etc/slurm/cgroup.conf /etc/slurm/slurm.conf /etc/slurm/gres.conf",
    ]
    if slurm_key_b64:
        lines.extend(
            [
                f"(umask 077; rm -f /etc/slurm/slurm.key && printf '%s' {shlex.quote(slurm_key_b64)} | base64 -d > /etc/slurm/slurm.key)",
            ]
        )
    lines.extend(
        [
            "if [ -f /etc/slurm/slurm.key ]; then",
            "    chown slurm:slurm /etc/slurm/slurm.key",
            "    chmod 0600 /etc/slurm/slurm.key",
            "fi",
            "for hook in prolog epilog task_prolog; do",
            "    printf '#!/bin/sh\\nexit 0\\n' > \"/usr/local/lib/rexp/${hook}.sh\"",
            "    chmod 0755 \"/usr/local/lib/rexp/${hook}.sh\"",
            "done",
        ]
    )

    validated_users = validate_sync_users(sync_users)
    for uname, uid_val in validated_users:
        q_user = shlex.quote(uname)
        if uid_val is not None:
            expected_uid = int(uid_val)
            lines.extend(
                [
                    f"if id -u {q_user} >/dev/null 2>&1; then",
                    f"    CUR_UID=$(id -u {q_user})",
                    f'    if [ "$CUR_UID" != "{expected_uid}" ]; then',
                    f'        echo "UID conflict for user {uname}: existing UID=$CUR_UID != expected {expected_uid}" >&2',
                    "        exit 1",
                    "    fi",
                    "else",
                    f"    useradd -m -u {expected_uid} -s /bin/bash {q_user}",
                    "fi",
                ]
            )
        else:
            lines.extend(
                [
                    f"if ! id -u {q_user} >/dev/null 2>&1; then",
                    f"    useradd -m -s /bin/bash {q_user}",
                    "fi",
                ]
            )

    # Per-user private 0700 NVMe workspaces under /root/autodl-tmp/rexp-users/<uname> (ZERO 1777 hijack risk)
    if validated_users:
        lines.extend(
            [
                "if [ -d /root/autodl-tmp ]; then",
                "    chmod 0711 /root 2>/dev/null || true",
                "    chmod 0711 /root/autodl-tmp 2>/dev/null || true",
                "    mkdir -p /root/autodl-tmp/rexp-users",
                "    chmod 0711 /root/autodl-tmp/rexp-users 2>/dev/null || true",
            ]
        )
        for uname, _uid_val in validated_users:
            q_user = shlex.quote(uname)
            lines.extend(
                [
                    f'    mkdir -m 0700 -p "/root/autodl-tmp/rexp-users/{uname}"',
                    f'    chown {q_user}:{q_user} "/root/autodl-tmp/rexp-users/{uname}" 2>/dev/null || true',
                    f'    chmod 0700 "/root/autodl-tmp/rexp-users/{uname}" 2>/dev/null || true',
                    (
                        f'    if [ ! -d "/home/{uname}/autodl-tmp" -o -L "/home/{uname}/autodl-tmp" ]; then '
                        f'ln -sfn "/root/autodl-tmp/rexp-users/{uname}" "/home/{uname}/autodl-tmp"; '
                        f'chown -h {q_user}:{q_user} "/home/{uname}/autodl-tmp" 2>/dev/null || true; fi'
                    ),
                ]
            )
        lines.append("fi")

    if grant_container_root:
        lines.append("chmod 0755 /root 2>/dev/null || true")
        for uname, _uid_val in validated_users:
            q_user = shlex.quote(uname)
            lines.append(
                f'if [ -d /root/autodl-fs ] && [ ! -d "/home/{uname}/autodl-fs" -o -L "/home/{uname}/autodl-fs" ]; then '
                f'ln -sfn /root/autodl-fs "/home/{uname}/autodl-fs"; '
                f'chown -h {q_user}:{q_user} "/home/{uname}/autodl-fs" 2>/dev/null || true; fi'
            )
        # P0-2: NEVER bulk-grant passwordless sudo to all sync_users; grant ONLY to explicit `containerRootUsers`!
        if validated_root_users:
            for uname in validated_root_users:
                q_user = shlex.quote(uname)
                lines.append(
                    f'for g in root sudo video; do getent group "$g" >/dev/null 2>&1 && usermod -aG "$g" {q_user} 2>/dev/null || true; done'
                )
            sudoers_text = "".join(f"{uname} ALL=(ALL:ALL) NOPASSWD: ALL\n" for uname in validated_root_users)
            sudoers_b64 = base64.b64encode(sudoers_text.encode("utf-8")).decode("ascii")
            lines.extend(
                [
                    "_REXP_NO_NEW_PRIVS=0",
                    'if grep -qE \'^NoNewPrivs:[[:space:]]*1$\' "${REXP_PROC_STATUS:-/proc/self/status}" 2>/dev/null; then',
                    "    _REXP_NO_NEW_PRIVS=1",
                    "fi",
                    'if [ "$_REXP_NO_NEW_PRIVS" = "1" ]; then',
                    '    echo "REXP_CONTAINER_ROOT_STATUS=blocked_no_new_privs"',
                    "else",
                    "    if ! command -v sudo >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then "
                    "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends sudo >/dev/null 2>&1 "
                    "|| (apt-get update -qq >/dev/null 2>&1 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends sudo >/dev/null 2>&1) "
                    "|| true; fi",
                    "    if command -v sudo >/dev/null 2>&1; then",
                    "        mkdir -p /etc/sudoers.d",
                    f"        rm -f /etc/sudoers.d/.rexp-cloud-users.tmp && (umask 0077; printf '%s' {shlex.quote(sudoers_b64)} | base64 -d > /etc/sudoers.d/.rexp-cloud-users.tmp)",
                    "        chown root:root /etc/sudoers.d/.rexp-cloud-users.tmp",
                    "        chmod 0440 /etc/sudoers.d/.rexp-cloud-users.tmp",
                    "        if ! command -v visudo >/dev/null 2>&1 || visudo -cf /etc/sudoers.d/.rexp-cloud-users.tmp >/dev/null 2>&1; then",
                    "            mv -f /etc/sudoers.d/.rexp-cloud-users.tmp /etc/sudoers.d/rexp-cloud-users",
                    '            echo "REXP_CONTAINER_ROOT_STATUS=granted"',
                    "        else",
                    "            rm -f /etc/sudoers.d/.rexp-cloud-users.tmp",
                    '            echo "REXP_CONTAINER_ROOT_STATUS=visudo_failed"',
                    "        fi",
                    "    else",
                    '        echo "REXP_CONTAINER_ROOT_STATUS=sudo_missing"',
                    "    fi",
                    "fi",
                ]
            )
        else:
            lines.append('echo "REXP_CONTAINER_ROOT_STATUS=no_allowed_users"')

    q_node = shlex.quote(clean_node)
    lines.extend(
        [
            "pkill -x slurmd >/dev/null 2>&1 || true",
            "rm -f /run/slurm/slurmd.pid",
            "sleep 0.2",
            ": > /var/log/slurmd.log",
            f"nohup /usr/sbin/slurmd -N {q_node} -f /etc/slurm/slurm.conf >/var/log/slurmd.log 2>&1 </dev/null &",
            "SLURMD_BG_PID=$!",
            "sleep 0.5",
            'SLURMD_PID=""',
            "if [ -s /run/slurm/slurmd.pid ]; then",
            "    CAND_PID=$(cat /run/slurm/slurmd.pid 2>/dev/null || true)",
            '    if [ -n "$CAND_PID" ] && kill -0 "$CAND_PID" 2>/dev/null; then',
            '        SLURMD_PID="$CAND_PID"',
            "    fi",
            "fi",
            'if [ -z "$SLURMD_PID" ]; then',
            "    CAND_PID=$(pgrep -x slurmd 2>/dev/null | head -n 1 || true)",
            '    if [ -n "$CAND_PID" ] && kill -0 "$CAND_PID" 2>/dev/null; then',
            '        SLURMD_PID="$CAND_PID"',
            '    elif kill -0 "$SLURMD_BG_PID" 2>/dev/null; then',
            '        SLURMD_PID="$SLURMD_BG_PID"',
            "    fi",
            "fi",
            "if [ -z \"$SLURMD_PID\" ]; then",
            '    echo "slurmd failed to stay alive after launch:" >&2',
            "    tail -n 50 /var/log/slurmd.log >&2 || true",
            "    exit 1",
            "fi",
            "if grep -qiE 'Waiting for gres\\.conf|fatal:' /var/log/slurmd.log 2>/dev/null; then",
            '    echo "slurmd reported startup error in /var/log/slurmd.log:" >&2',
            "    tail -n 50 /var/log/slurmd.log >&2 || true",
            '    kill "$SLURMD_PID" >/dev/null 2>&1 || true',
            "    exit 1",
            "fi",
            "_REXP_KEY_OK=1",
            'echo "$SLURMD_PID"',
        ]
    )
    return "\n".join(lines) + "\n"


build_container_bootstrap_script = render_remote_bootstrap_script


# ---------------------------------------------------------------------------
# Opt-in container GPU preemption helpers (strictly default OFF)
# ---------------------------------------------------------------------------


def build_slurm_to_local_gpu_map(
    device_files: Sequence[str] | None,
    gpu_count: int,
    *,
    uuid_minor_to_local: Mapping[int, int] | None = None,
) -> dict[int, int]:
    """Map `/dev/nvidia<N>` minors to 0-based container `nvidia-smi` indices.

    Prefers authoritative `uuid_minor_to_local` (resolved by GPU UUID / PCI Bus ID)
    when complete, falling back safely to sorted minor-to-ordinal order.
    """
    count = parse_strict_int(gpu_count, "gpu_count", default=0)
    if count < 0 or count > 64:
        raise ValueError(f"gpu_count must be between 0 and 64, got {count}")
    if count == 0:
        return {}

    clean_uuid_map: dict[int, int] = {}
    if isinstance(uuid_minor_to_local, Mapping):
        used_locals: set[int] = set()
        for raw_m, raw_l in uuid_minor_to_local.items():
            if isinstance(raw_m, bool) or isinstance(raw_l, bool):
                continue
            try:
                m_int = int(raw_m)
                l_int = int(raw_l)
            except (TypeError, ValueError):
                continue
            if m_int >= 0 and l_int >= 0 and l_int not in used_locals:
                clean_uuid_map[m_int] = l_int
                used_locals.add(l_int)

    if device_files:
        minors: set[int] = set()
        for raw in device_files:
            clean_dev = str(raw or "").strip()
            m = _NVIDIA_DEV_RE.fullmatch(clean_dev)
            if not m:
                raise ValueError(f"Invalid NVIDIA device file path: {raw!r}")
            minors.add(int(m.group(1)))
        ordered = sorted(minors)
        if len(ordered) < count:
            raise ValueError(
                f"Container exposed {len(ordered)} NVIDIA device(s) ({ordered}) but gpu_count={count}"
            )
        selected = ordered[:count]
        if clean_uuid_map and all(minor in clean_uuid_map for minor in selected):
            return {minor: clean_uuid_map[minor] for minor in selected}
        return {minor: local_idx for local_idx, minor in enumerate(selected)}

    if len(clean_uuid_map) >= count:
        by_local = sorted(clean_uuid_map.items(), key=lambda kv: (kv[1], kv[0]))[:count]
        return {minor: local_idx for minor, local_idx in sorted(by_local, key=lambda kv: kv[0])}
    return {idx: idx for idx in range(count)}


def render_container_preempt_yaml(
    *,
    node_name: str,
    gpu_count: int,
    device_files: Sequence[str] | None = None,
    uuid_minor_to_local: Mapping[int, int] | None = None,
    default_borrow_user: str = "",
    min_idle_s: float = DEFAULT_PREEMPT_MIN_IDLE_S,
    mem_reserve_mib: int = DEFAULT_PREEMPT_MEM_RESERVE_MIB,
) -> str:
    """Render `/etc/rexp/preempt.yaml` for container `env-pgid` mode (`use_systemd_scope: false`)."""
    clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
    count = parse_strict_int(gpu_count, "gpu_count", default=0)
    if count < 0 or count > 64:
        raise ValueError(f"gpu_count must be between 0 and 64, got {count}")
    clean_min_idle = _parse_non_negative_float(
        min_idle_s, "preemptMinIdleSeconds", default=DEFAULT_PREEMPT_MIN_IDLE_S
    )
    if clean_min_idle < _PREEMPT_MIN_IDLE_FLOOR_S:
        raise ValueError(
            f"preemptMinIdleSeconds must be a finite number >= {_PREEMPT_MIN_IDLE_FLOOR_S}, got {min_idle_s!r}"
        )
    clean_mem_reserve = parse_strict_int(
        mem_reserve_mib, "preemptMemReserveMiB", default=DEFAULT_PREEMPT_MEM_RESERVE_MIB
    )
    if clean_mem_reserve < 0:
        raise ValueError(f"preemptMemReserveMiB must be >= 0, got {mem_reserve_mib!r}")
    clean_borrow_user = str(default_borrow_user or "").strip()
    if clean_borrow_user:
        clean_borrow_user = validate_posix_username(
            clean_borrow_user, label="default_borrow_user", forbid_system=True
        )
    slurm_to_phys = build_slurm_to_local_gpu_map(
        device_files, count, uuid_minor_to_local=uuid_minor_to_local
    )
    enabled_gpus = sorted(set(slurm_to_phys.values())) if slurm_to_phys else list(range(count))
    payload: dict[str, Any] = {
        "node_id": clean_node,
        "slurm_node": clean_node,
        "enabled_gpus": enabled_gpus,
        "slurm_to_physical_gpu": slurm_to_phys,
        "use_systemd_scope": False,
        "allow_root_borrow": False,
        "default_borrow_user": clean_borrow_user,
        "min_idle_s": float(clean_min_idle),
        "mem_reserve_mib": int(clean_mem_reserve),
        "cuda_checkpoint_bin": DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH,
        "gate_lib_path": DEFAULT_PREEMPT_GATE_LIB_PATH,
        "runtime_dir": "/run/rexp-preempt",
        "state_db_path": "/var/lib/rexp-preempt/state.db",
        "borrow_log_dir": "/var/log/rexp-preempt",
    }
    rendered = "# Managed by REXP CloudSlurmManager (container preemption)\n" + yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=False
    )
    return _normalize_lf(rendered)


def _discover_preempt_hooks_dir(configured_dir: str | Path | None = None) -> Path:
    """Locate directory containing `prolog.sh`, `epilog.sh`, and `task_prolog.sh`."""
    if configured_dir is not None and str(configured_dir).strip():
        return Path(str(configured_dir).strip()).expanduser()
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "tools" / "slurm-preempt",
        Path("/usr/local/lib/rexp"),
        Path("/opt/rexp/tools/slurm-preempt"),
    ]
    for cand in candidates:
        if cand.is_dir() and all((cand / fn).is_file() for fn in _PREEMPT_HOOK_FILENAMES):
            return cand
    raise RuntimeError(
        "Could not locate preemption hook scripts (prolog.sh, epilog.sh, task_prolog.sh); "
        "configure preemptHooksDir explicitly"
    )


def _validate_preempt_bundle_inputs(
    *,
    cuda_checkpoint_path: str | Path,
    gate_lib_path: str | Path,
    hooks_dir: str | Path,
) -> tuple[bytes, bytes, dict[str, bytes]]:
    """Fail-closed preflight verifying all preemption host artifacts exist and are readable regular files."""
    cc_path = Path(str(cuda_checkpoint_path or "")).expanduser()
    if not str(cuda_checkpoint_path or "").strip() or not cc_path.is_file():
        raise RuntimeError(
            f"Preemption preflight failed: cuda-checkpoint binary not found or not a regular file: {cc_path}"
        )
    try:
        cc_bytes = cc_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Preemption preflight failed: cannot read cuda-checkpoint at {cc_path}: {exc}") from exc
    if not cc_bytes:
        raise RuntimeError(f"Preemption preflight failed: cuda-checkpoint binary is empty: {cc_path}")

    gl_path = Path(str(gate_lib_path or "")).expanduser()
    if not str(gate_lib_path or "").strip() or not gl_path.is_file():
        raise RuntimeError(
            f"Preemption preflight failed: gate library not found or not a regular file: {gl_path}"
        )
    try:
        gl_bytes = gl_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Preemption preflight failed: cannot read gate library at {gl_path}: {exc}") from exc
    if not gl_bytes:
        raise RuntimeError(f"Preemption preflight failed: gate library is empty: {gl_path}")

    hd_path = Path(str(hooks_dir or "")).expanduser()
    if not str(hooks_dir or "").strip() or not hd_path.is_dir():
        raise RuntimeError(f"Preemption preflight failed: hooks directory not found: {hd_path}")

    hook_payloads: dict[str, bytes] = {}
    for fname in _PREEMPT_HOOK_FILENAMES:
        hp = hd_path / fname
        if not hp.is_file():
            raise RuntimeError(
                f"Preemption preflight failed: hook script {fname!r} not found or not a regular file: {hp}"
            )
        try:
            raw_text = hp.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"Preemption preflight failed: cannot read hook script {hp}: {exc}") from exc
        norm_text = _normalize_lf(raw_text)
        if not norm_text.strip():
            raise RuntimeError(f"Preemption preflight failed: hook script is empty: {hp}")
        if not norm_text.endswith("\n"):
            norm_text += "\n"
        hook_payloads[fname] = norm_text.encode("utf-8")

    return cc_bytes, gl_bytes, hook_payloads


_MINIMAL_STATE_STORE_STUB = (
    '"""Minimal standalone timestamp helper for container preemption bundle."""\n'
    "from __future__ import annotations\n\n"
    "from datetime import datetime, timezone\n\n\n"
    "def now_iso() -> str:\n"
    '    return datetime.now(timezone.utc).isoformat(timespec="seconds")\n'
)


def build_preempt_container_bundle(
    *,
    cuda_checkpoint_path: str | Path,
    gate_lib_path: str | Path,
    hooks_dir: str | Path,
    preempt_yaml_text: str,
) -> bytes:
    """Build deterministic offline `.tar.gz` bundle for container `rexp-preemptd` deployment."""
    cc_bytes, gl_bytes, hook_payloads = _validate_preempt_bundle_inputs(
        cuda_checkpoint_path=cuda_checkpoint_path,
        gate_lib_path=gate_lib_path,
        hooks_dir=hooks_dir,
    )
    yaml_norm = _normalize_lf(str(preempt_yaml_text or ""))
    if not yaml_norm.strip():
        raise RuntimeError("Preemption preflight failed: preempt.yaml text is empty")
    if not yaml_norm.endswith("\n"):
        yaml_norm += "\n"

    rexp_pkg_root = Path(__file__).resolve().parents[1]
    preempt_dir = rexp_pkg_root / "preempt"
    if not preempt_dir.is_dir():
        raise RuntimeError(f"Preemption package directory missing in local installation: {preempt_dir}")

    container_hook_path = Path(str(hooks_dir or "")).expanduser() / "task_prolog_container.sh"
    if container_hook_path.is_file():
        ch_norm = _normalize_lf(container_hook_path.read_text(encoding="utf-8"))
        if ch_norm and not ch_norm.endswith("\n"):
            ch_norm += "\n"
        container_hook_bytes = ch_norm.encode("utf-8")
    else:
        container_hook_bytes = _CONTAINER_TASK_PROLOG_FALLBACK.encode("utf-8")

    entries: list[tuple[str, int, bytes]] = [
        ("bin/cuda-checkpoint", 0o755, cc_bytes),
        ("etc/50-rexp-task-prolog.fstab", 0o644, _ENROOT_TASK_PROLOG_FSTAB.encode("utf-8")),
        ("etc/preempt.yaml", 0o644, yaml_norm.encode("utf-8")),
        ("lib/epilog.sh", 0o755, hook_payloads["epilog.sh"]),
        ("lib/librexp_gpu_gate.so", 0o755, gl_bytes),
        ("lib/prolog.sh", 0o755, hook_payloads["prolog.sh"]),
        ("lib/task_prolog.sh", 0o755, hook_payloads["task_prolog.sh"]),
        ("lib/task_prolog_container.sh", 0o755, container_hook_bytes),
        ("py/rexp/__init__.py", 0o644, b'"""Minimal standalone REXP preemption container package."""\n'),
        ("py/rexp/core/__init__.py", 0o644, b'"""Minimal standalone REXP core namespace."""\n'),
        ("py/rexp/core/state_store.py", 0o644, _MINIMAL_STATE_STORE_STUB.encode("utf-8")),
        ("py/rexp/hub/__init__.py", 0o644, b'"""Minimal standalone REXP hub namespace."""\n'),
        ("py/rexp/hub/kernel/__init__.py", 0o644, b'"""Minimal standalone REXP hub kernel namespace."""\n'),
    ]

    def _read_py_lf(src_path: Path) -> bytes:
        if not src_path.is_file():
            raise RuntimeError(f"Preemption bundle source module missing: {src_path}")
        txt = _normalize_lf(src_path.read_text(encoding="utf-8"))
        if txt and not txt.endswith("\n"):
            txt += "\n"
        return txt.encode("utf-8")

    preempt_py_files = sorted(p for p in preempt_dir.glob("*.py") if p.is_file())
    preempt_names = {p.name for p in preempt_py_files}
    for req_name in ("__init__.py", "daemon.py", "models.py"):
        if req_name not in preempt_names:
            raise RuntimeError(f"Preemption bundle missing required module: {preempt_dir / req_name}")
    for py_file in preempt_py_files:
        entries.append((f"py/rexp/preempt/{py_file.name}", 0o644, _read_py_lf(py_file)))

    extra_py_sources = (
        ("py/rexp/hub/kernel/contracts.py", rexp_pkg_root / "hub" / "kernel" / "contracts.py"),
        ("py/rexp/hub/store.py", rexp_pkg_root / "hub" / "store.py"),
        ("py/rexp/core/process.py", rexp_pkg_root / "core" / "process.py"),
    )
    for arcname, src in extra_py_sources:
        entries.append((arcname, 0o644, _read_py_lf(src)))

    entries.sort(key=lambda item: item[0])

    out_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out_buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for arcname, mode, data in entries:
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mode = mode
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = "root"
                ti.gname = "root"
                tf.addfile(ti, io.BytesIO(data))
    return out_buf.getvalue()


def render_remote_preempt_bootstrap_script(*, bundle_b64: str) -> str:
    """Render atomic POSIX shell deployment script for container `rexp-preemptd` (fed via stdin)."""
    clean_b64 = "".join(str(bundle_b64 or "").split())
    if not clean_b64:
        raise ValueError("bundle_b64 must be a non-empty base64 string")
    try:
        decoded = base64.b64decode(clean_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"bundle_b64 is not valid base64: {exc}") from exc
    if not decoded:
        raise ValueError("bundle_b64 decoded to empty bytes")

    wrapped_b64 = "\n".join(clean_b64[i : i + 76] for i in range(0, len(clean_b64), 76))
    lines = [
        "set -eu",
        '_REXP_STAGE=$(mktemp -d -t rexp-preempt-bundle.XXXXXX)',
        "trap 'rm -rf \"$_REXP_STAGE\"' EXIT",
        'base64 -d <<\'__REXP_PREEMPT_BUNDLE_EOF__\' > "$_REXP_STAGE/bundle.tar.gz"',
        wrapped_b64,
        "__REXP_PREEMPT_BUNDLE_EOF__",
        'tar -xzf "$_REXP_STAGE/bundle.tar.gz" -C "$_REXP_STAGE"',
        "mkdir -p /usr/local/bin /usr/local/lib/rexp /etc/rexp /run/rexp-preempt /var/lib/rexp-preempt /var/log/rexp-preempt",
        "chmod 0755 /usr/local/lib/rexp /etc/rexp /run/rexp-preempt /var/lib/rexp-preempt /var/log/rexp-preempt",
        'cp -f "$_REXP_STAGE/bin/cuda-checkpoint" /usr/local/bin/.cuda-checkpoint.tmp',
        "chmod 0755 /usr/local/bin/.cuda-checkpoint.tmp",
        "mv -f /usr/local/bin/.cuda-checkpoint.tmp /usr/local/bin/cuda-checkpoint",
        'cp -f "$_REXP_STAGE/lib/librexp_gpu_gate.so" /usr/local/lib/rexp/.librexp_gpu_gate.so.tmp',
        "chmod 0755 /usr/local/lib/rexp/.librexp_gpu_gate.so.tmp",
        "mv -f /usr/local/lib/rexp/.librexp_gpu_gate.so.tmp /usr/local/lib/rexp/librexp_gpu_gate.so",
        "for hook in prolog epilog task_prolog task_prolog_container; do",
        '    cp -f "$_REXP_STAGE/lib/${hook}.sh" "/usr/local/lib/rexp/.${hook}.sh.tmp"',
        '    chmod 0755 "/usr/local/lib/rexp/.${hook}.sh.tmp"',
        '    mv -f "/usr/local/lib/rexp/.${hook}.sh.tmp" "/usr/local/lib/rexp/${hook}.sh"',
        "done",
        "if [ -d /etc/enroot/mounts.d ] || command -v enroot >/dev/null 2>&1; then",
        "    mkdir -p /etc/enroot/mounts.d",
        '    cp -f "$_REXP_STAGE/etc/50-rexp-task-prolog.fstab" /etc/enroot/mounts.d/.50-rexp-task-prolog.fstab.tmp',
        "    chmod 0644 /etc/enroot/mounts.d/.50-rexp-task-prolog.fstab.tmp",
        "    mv -f /etc/enroot/mounts.d/.50-rexp-task-prolog.fstab.tmp /etc/enroot/mounts.d/50-rexp-task-prolog.fstab",
        "fi",
        'cp -f "$_REXP_STAGE/etc/preempt.yaml" /etc/rexp/.preempt.yaml.tmp',
        "chmod 0644 /etc/rexp/.preempt.yaml.tmp",
        "mv -f /etc/rexp/.preempt.yaml.tmp /etc/rexp/preempt.yaml",
        "rm -rf /usr/local/lib/rexp/py.new /usr/local/lib/rexp/py.old",
        'cp -R "$_REXP_STAGE/py" /usr/local/lib/rexp/py.new',
        "chmod -R a+rX /usr/local/lib/rexp/py.new",
        "if [ -d /usr/local/lib/rexp/py ]; then",
        "    mv /usr/local/lib/rexp/py /usr/local/lib/rexp/py.old",
        "fi",
        "mv /usr/local/lib/rexp/py.new /usr/local/lib/rexp/py",
        "rm -rf /usr/local/lib/rexp/py.old",
        "cat <<'__REXP_WRAPPER_EOF__' > /usr/local/bin/.rexp.tmp",
        "#!/bin/sh",
        "set -eu",
        'PY=""',
        'for cand in /usr/bin/python3 /usr/local/bin/python3 /root/miniconda3/bin/python3 /opt/conda/bin/python3 "$(command -v python3 2>/dev/null || true)"; do',
        '    [ -n "$cand" ] && [ -x "$cand" ] || continue',
        '    if "$cand" -I -c "import yaml, sqlite3" >/dev/null 2>&1; then',
        '        PY="$cand"',
        "        break",
        "    fi",
        "done",
        'if [ -z "$PY" ]; then',
        '    echo "rexp preempt wrapper: no Python 3 interpreter with yaml and sqlite3 found" >&2',
        "    exit 127",
        "fi",
        'exec "$PY" -I -c "import sys; sys.path.insert(0, \'/usr/local/lib/rexp/py\'); from rexp.preempt.standalone_cli import main; raise SystemExit(main(sys.argv[1:]))" "$@"',
        "__REXP_WRAPPER_EOF__",
        "chmod 0755 /usr/local/bin/.rexp.tmp",
        "mv -f /usr/local/bin/.rexp.tmp /usr/local/bin/rexp",
        "if [ -s /run/rexp-preempt/rexp-preemptd.pid ]; then",
        '    OLD_PID=$(cat /run/rexp-preempt/rexp-preemptd.pid 2>/dev/null || true)',
        '    case "$OLD_PID" in',
        '        \'\'|*[!0-9]*) OLD_PID="" ;;',
        "    esac",
        '    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then',
        '        kill -TERM "$OLD_PID" >/dev/null 2>&1 || true',
        "        _w=0",
        '        while [ "$_w" -lt 100 ]; do',
        '            kill -0 "$OLD_PID" 2>/dev/null || break',
        "            sleep 0.1",
        "            _w=$((_w + 1))",
        "        done",
        '        if kill -0 "$OLD_PID" 2>/dev/null; then',
        '            kill -KILL "$OLD_PID" >/dev/null 2>&1 || true',
        "            sleep 0.1",
        "        fi",
        "    fi",
        "fi",
        "rm -f /run/rexp-preempt/control.sock /run/rexp-preempt/gate.sock /run/rexp-preempt/rexp-preemptd.pid",
        ": > /var/log/rexp-preempt/daemon.log",
        "nohup /usr/local/bin/rexp preempt daemon --config /etc/rexp/preempt.yaml >/var/log/rexp-preempt/daemon.log 2>&1 </dev/null &",
        "PREEMPT_BG_PID=$!",
        "_ready=0",
        "_i=0",
        'while [ "$_i" -lt 100 ]; do',
        "    if [ -S /run/rexp-preempt/control.sock ]; then",
        "        if /usr/local/bin/rexp preempt status --socket /run/rexp-preempt/control.sock --json >/dev/null 2>&1; then",
        "            _ready=1",
        "            break",
        "        fi",
        "    fi",
        '    if ! kill -0 "$PREEMPT_BG_PID" 2>/dev/null; then',
        "        break",
        "    fi",
        "    sleep 0.1",
        "    _i=$((_i + 1))",
        "done",
        'if [ "$_ready" != "1" ]; then',
        '    echo "rexp-preemptd failed to become ready within 10s:" >&2',
        "    tail -n 50 /var/log/rexp-preempt/daemon.log >&2 || true",
        '    kill -TERM "$PREEMPT_BG_PID" >/dev/null 2>&1 || true',
        "    exit 1",
        "fi",
        'echo "REXP_PREEMPT_READY=1"',
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Tunnel supervisor handle
# ---------------------------------------------------------------------------


def _terminate_popen(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _parse_non_negative_float(value: Any, label: str, *, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{label} must be a finite number >= 0, got {value!r}")
    return parsed


def _verify_linux_tunnel_pid(
    pid: int,
    expected_node_name: str,
    *,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Verify `/proc/<pid>/cmdline` matches an SSH tunnel process for `expected_node_name`."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    clean_node = str(expected_node_name or "").strip()
    if not clean_node:
        return False
    cmdline_path = proc_root / str(pid) / "cmdline"
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return False
    tokens = [tok for tok in raw.decode("utf-8", errors="replace").split("\x00") if tok]
    if not tokens:
        return False
    has_ssh = any("ssh" in Path(tok).name.lower() for tok in tokens[:2])
    if not has_ssh:
        return False
    return clean_node in tokens


def _pid_is_alive(pid: int, *, proc_root: Path = Path("/proc")) -> bool:
    """Return True if `pid` appears to be a live (non-zombie) process."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    if sys.platform == "win32":
        import ctypes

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
        handle = k32.OpenProcess(0x00101000, 0, int(pid))
        if handle:
            try:
                return int(k32.WaitForSingleObject(handle, 0)) == 0x00000102
            finally:
                k32.CloseHandle(handle)
        err = ctypes.get_last_error()
        if err == 5:  # ERROR_ACCESS_DENIED
            # Retry with query-only access; if still denied, the process exists under another token
            q_handle = k32.OpenProcess(0x1000, 0, int(pid))
            if not q_handle:
                return ctypes.get_last_error() == 5
            try:
                exit_code = ctypes.c_uint32(0)
                if not k32.GetExitCodeProcess(q_handle, ctypes.byref(exit_code)):
                    return False
                return int(exit_code.value) == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(q_handle)
        return False
    stat_path = proc_root / str(pid) / "stat"
    if stat_path.is_file():
        try:
            stat_txt = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen != -1:
                after = stat_txt[rparen + 1 :].lstrip()
                if after.startswith("Z"):
                    return False
        except OSError:
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class SshTunnelHandle:
    """Persistent bidirectional SSH tunnel supervisor with stderr draining, readiness wait & race-free stop."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        reconnect_delay_s: float = 3.0,
        ready_host: str | None = None,
        ready_port: int | None = None,
        ready_timeout_s: float = DEFAULT_TUNNEL_READY_TIMEOUT_S,
        ready_prober: TcpProber | None = None,
        stderr_max_chars: int = 4096,
        on_pid_change: Callable[[int | None], None] | None = None,
    ) -> None:
        self.argv = list(argv)
        self._reconnect_delay_s = max(0.05, float(reconnect_delay_s))
        self._ready_host = str(ready_host or "").strip() or None
        self._ready_port = int(ready_port) if ready_port is not None else None
        self._ready_timeout_s = max(0.05, float(ready_timeout_s))
        self._ready_prober: TcpProber = ready_prober or default_tcp_prober
        self._stderr_max_chars = max(256, int(stderr_max_chars))
        self._on_pid_change = on_pid_change

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._stderr_lock = threading.Lock()
        self._stderr_buf = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._pid: int | None = None
        self._started_event = threading.Event()
        self._start_error: str | None = None
        self._ready = False

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"rexp-cloud-tunnel-{self.argv[-1] if self.argv else 'ssh'}",
            daemon=True,
        )
        self._thread.start()
        wait_limit = self._ready_timeout_s + 2.0
        waited = self._started_event.wait(timeout=wait_limit)
        if not waited or not self.is_ready:
            with self._lock:
                if not self._start_error:
                    self._start_error = (
                        f"SSH tunnel did not become ready within {wait_limit:.1f}s (startup wait timed out)"
                        if not waited
                        else "SSH tunnel failed to become ready"
                    )
            self.stop()

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._pid

    @property
    def start_error(self) -> str | None:
        with self._lock:
            return self._start_error

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def stderr_tail(self) -> str:
        with self._stderr_lock:
            return self._stderr_buf

    @property
    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _notify_pid_change(self, new_pid: int | None) -> None:
        cb = self._on_pid_change
        if cb is None:
            return
        try:
            cb(new_pid)
        except Exception:
            pass

    def _spawn(self) -> subprocess.Popen[bytes]:
        kw: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "shell": False,
        }
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kw["start_new_session"] = True
        return subprocess.Popen(self.argv, **kw)

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        read_fn = getattr(stream, "read1", stream.read)
        try:
            while True:
                raw = read_fn(4096)
                if not raw:
                    tail_str = decoder.decode(b"", final=True)
                    if tail_str:
                        with self._stderr_lock:
                            combined = self._stderr_buf + tail_str
                            if len(combined) > self._stderr_max_chars:
                                combined = combined[-self._stderr_max_chars :]
                            self._stderr_buf = combined
                    break
                chunk = raw if isinstance(raw, str) else decoder.decode(raw, final=False)
                if not chunk:
                    continue
                with self._stderr_lock:
                    combined = self._stderr_buf + chunk
                    if len(combined) > self._stderr_max_chars:
                        combined = combined[-self._stderr_max_chars :]
                    self._stderr_buf = combined
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _wait_initial_ready(
        self,
        proc: subprocess.Popen[bytes],
        drainer: threading.Thread,
    ) -> str | None:
        """Wait for initial tunnel startup readiness; return error string or None if ready."""
        if self._ready_host and self._ready_port is not None:
            deadline = time.monotonic() + self._ready_timeout_s
            while not self._stop_event.is_set():
                rc = proc.poll()
                if rc is not None:
                    drainer.join(timeout=0.5)
                    tail = self.stderr_tail.strip()
                    return (
                        f"SSH tunnel exited prematurely with code {rc}: {tail}"
                        if tail
                        else f"SSH tunnel exited prematurely with code {rc}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                probe_timeout = min(0.5, max(0.05, remaining))
                try:
                    if self._ready_prober(self._ready_host, self._ready_port, probe_timeout):
                        if proc.poll() is None:
                            return None
                except Exception:
                    pass
                if self._stop_event.wait(timeout=min(0.05, max(0.01, deadline - time.monotonic()))):
                    return "SSH tunnel stopped during startup"
            rc = proc.poll()
            if rc is not None:
                drainer.join(timeout=0.5)
                tail = self.stderr_tail.strip()
                return (
                    f"SSH tunnel exited prematurely with code {rc}: {tail}"
                    if tail
                    else f"SSH tunnel exited prematurely with code {rc}"
                )
            tail = self.stderr_tail.strip()
            base_msg = (
                f"SSH tunnel local forward {self._ready_host}:{self._ready_port} "
                f"did not become ready within {self._ready_timeout_s:.1f}s"
            )
            return f"{base_msg}: {tail}" if tail else base_msg

        # No readiness port configured: brief settle check to catch immediate ssh startup failure
        settle_deadline = time.monotonic() + min(0.35, self._ready_timeout_s)
        while time.monotonic() < settle_deadline and not self._stop_event.is_set():
            rc = proc.poll()
            if rc is not None:
                drainer.join(timeout=0.5)
                tail = self.stderr_tail.strip()
                return (
                    f"SSH tunnel exited prematurely with code {rc}: {tail}"
                    if tail
                    else f"SSH tunnel exited prematurely with code {rc}"
                )
            self._stop_event.wait(timeout=0.02)
        if self._stop_event.is_set():
            return "SSH tunnel stopped during startup"
        rc = proc.poll()
        if rc is not None:
            drainer.join(timeout=0.5)
            tail = self.stderr_tail.strip()
            return (
                f"SSH tunnel exited prematurely with code {rc}: {tail}"
                if tail
                else f"SSH tunnel exited prematurely with code {rc}"
            )
        return None

    def _run_loop(self) -> None:
        first_launch = True
        while not self._stop_event.is_set():
            try:
                proc = self._spawn()
            except Exception as exc:
                with self._lock:
                    self._start_error = str(exc)
                    self._pid = None
                self._started_event.set()
                return

            drainer = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                name=f"rexp-tunnel-stderr-{proc.pid}",
                daemon=True,
            )
            drainer.start()

            aborted = False
            with self._lock:
                if self._stop_event.is_set():
                    aborted = True
                else:
                    self._proc = proc
                    self._pid = proc.pid
            if aborted:
                _terminate_popen(proc)
                drainer.join(timeout=1.0)
                self._started_event.set()
                return

            if first_launch:
                first_launch = False
                err = self._wait_initial_ready(proc, drainer)
                if err is not None:
                    with self._lock:
                        self._start_error = err
                        if self._proc is proc:
                            self._proc = None
                            self._pid = None
                    _terminate_popen(proc)
                    drainer.join(timeout=1.0)
                    self._started_event.set()
                    return
                with self._lock:
                    self._ready = True
                self._started_event.set()
            else:
                # Persist newly spawned PID after automatic reconnect
                self._notify_pid_change(proc.pid)

            try:
                proc.wait()
            except Exception:
                pass
            drainer.join(timeout=1.0)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._pid = None
            if self._stop_event.wait(timeout=self._reconnect_delay_s):
                break

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            proc = self._proc
            self._proc = None
            self._pid = None
        if proc is not None:
            _terminate_popen(proc)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)


TunnelStarter = Callable[[Sequence[str]], Any]


# ---------------------------------------------------------------------------
# Declarative rollback transaction
# ---------------------------------------------------------------------------


class _AttachTransaction:
    """Declarative LIFO rollback transaction for multi-step Hub/cloud attach mutations."""

    def __init__(self, label: str) -> None:
        self._label = label
        self._undo_steps: list[tuple[str, Callable[[], None]]] = []
        self._committed = False
        self.slurm_reconfigure_needed = False

    def register_undo(
        self,
        step_name: str,
        fn: Callable[[], None],
        *,
        touches_slurm: bool = False,
    ) -> None:
        self._undo_steps.append((step_name, fn))
        if touches_slurm:
            self.slurm_reconfigure_needed = True

    def commit(self) -> None:
        self._committed = True
        self._undo_steps.clear()

    def rollback(self, *, on_slurm_reload: Callable[[], None] | None = None) -> list[str]:
        if self._committed:
            return []
        errors: list[str] = []
        for step_name, fn in reversed(self._undo_steps):
            try:
                fn()
            except Exception as exc:
                errors.append(f"{step_name}: {exc}")
                _LOG.warning("Rollback step '%s' failed for %s: %s", step_name, self._label, exc)
        self._undo_steps.clear()
        if self.slurm_reconfigure_needed and on_slurm_reload is not None:
            try:
                on_slurm_reload()
            except Exception as exc:
                errors.append(f"reload_slurmctld: {exc}")
                _LOG.warning("Best-effort slurmctld reload during rollback of %s failed: %s", self._label, exc)
        return errors


# ---------------------------------------------------------------------------
# CloudSlurmManager
# ---------------------------------------------------------------------------


class CloudSlurmManager:
    """Manages automated Cloud-to-Slurm 26.11 attachment, adoption, detachment, and reconciliation."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        db_path: str | Path = ":memory:",
        partition: str = DEFAULT_CLOUD_PARTITION,
        controller_host: str = "",
        controller_ip: str = "",
        slurmctld_port: int = DEFAULT_SLURMCTLD_PORT,
        slurmd_port: int = DEFAULT_SLURMD_PORT,
        port_range: tuple[int, int] = DEFAULT_PORT_RANGE,
        ssh_config_path: str | Path = "",
        ssh_key: str = "",
        jump_host: str = "",
        force_jump_host: bool = False,
        grant_container_root: bool = False,
        container_root_users: Sequence[str] = (),
        hub_stage_forward_port: int = DEFAULT_HUB_STAGE_FORWARD_PORT,
        hub_local_host: str = "127.0.0.1",
        hub_local_port: int = 0,
        slurm_conf_path: str | Path = "/etc/slurm/slurm.conf",
        gres_conf_path: str | Path = "/etc/slurm/gres.conf",
        slurm_key_path: str | Path | None = "/etc/slurm/slurm.key",
        deb_bundle_path: str | Path = "",
        enable_preemption: bool = False,
        preempt_cuda_checkpoint_path: str | Path = DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH,
        preempt_gate_lib_path: str | Path = DEFAULT_PREEMPT_GATE_LIB_PATH,
        preempt_hooks_dir: str | Path = "",
        preempt_default_borrow_user: str = "",
        preempt_min_idle_s: float = DEFAULT_PREEMPT_MIN_IDLE_S,
        preempt_mem_reserve_mib: int = DEFAULT_PREEMPT_MEM_RESERVE_MIB,
        sync_users: Sequence[Any] = (),
        auto_attach_providers: Sequence[str] = (),
        reconcile_interval_s: float = DEFAULT_RECONCILE_INTERVAL_S,
        tunnel_ready_timeout_s: float = DEFAULT_TUNNEL_READY_TIMEOUT_S,
        auto_attach_max_retries: int = DEFAULT_AUTO_ATTACH_MAX_RETRIES,
        auto_attach_backoff_base_s: float = DEFAULT_AUTO_ATTACH_BACKOFF_BASE_S,
        use_sudo: bool = True,
        sudo_bin: str = "sudo",
        scontrol_bin: str = "scontrol",
        ssh_bin: str = "ssh",
        scp_bin: str = "scp",
        privileged_write_bin: str = "",
        python_bin: str = "python3",
        cluster_name: str = "rexp",
        hub_config_path: str | Path = "",
        hub_ctx: Any = None,
        hub_store: Any = None,
        registry: Any = None,
        telemetry_store: Any = None,
        plugin_host: Any = None,
        scheduler: Any = None,
        cmd_runner: CmdRunner | None = None,
        tcp_prober: TcpProber | None = None,
        port_prober: PortProber | None = None,
        tunnel_starter: TunnelStarter | None = None,
        tunnel_ready_prober: TcpProber | None = None,
        cloud_instances_fetcher: Callable[[], tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
        proc_root: str | Path = "/proc",
        user_ssh_config_path: str | Path | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.db_path = str(db_path)
        self.partition = validate_slurm_ident(partition or DEFAULT_CLOUD_PARTITION, label="partition")

        raw_ctrl_host = str(controller_host or "").strip()
        self.controller_host = validate_controller_host(raw_ctrl_host) if raw_ctrl_host else ""
        raw_ctrl_ip = str(controller_ip or "").strip()
        self.controller_ip = validate_controller_ip(raw_ctrl_ip) if raw_ctrl_ip else ""

        self.slurmctld_port = parse_strict_int(slurmctld_port, "slurmctldPort", default=DEFAULT_SLURMCTLD_PORT)
        self.slurmd_port = parse_strict_int(slurmd_port, "slurmdPort", default=DEFAULT_SLURMD_PORT)
        if not (1 <= self.slurmctld_port <= 65535):
            raise ValueError(f"slurmctldPort out of range (1..65535): {self.slurmctld_port}")
        if not (1 <= self.slurmd_port <= 65535):
            raise ValueError(f"slurmdPort out of range (1..65535): {self.slurmd_port}")

        if not isinstance(port_range, (list, tuple)) or len(port_range) != 2:
            raise ValueError(f"Invalid portRange: {port_range!r}")
        p_start = parse_strict_int(port_range[0], "portRange[0]")
        p_end = parse_strict_int(port_range[1], "portRange[1]")
        if p_start < 1024 or p_end > 65535 or p_start > p_end:
            raise ValueError(f"Invalid portRange: {port_range!r}")
        self.port_range = (p_start, p_end)

        self.ssh_config_path = (
            Path(str(ssh_config_path)).expanduser()
            if str(ssh_config_path or "").strip()
            else Path.home() / ".ssh" / "config.hub"
        )
        raw_ssh_key = str(ssh_key or "").strip()
        self.ssh_key = validate_ssh_identity_path(raw_ssh_key, "sshKey") if raw_ssh_key else ""
        raw_jump_host = str(jump_host or "").strip()
        self.jump_host = validate_ssh_jump_host(raw_jump_host, "jumpHost") if raw_jump_host else ""
        self.force_jump_host = bool(force_jump_host)
        if self.force_jump_host and not self.jump_host:
            raise ValueError("forceJumpHost=True requires a non-empty jumpHost")
        self.grant_container_root = bool(grant_container_root)
        self.container_root_users = validate_container_root_users(container_root_users)
        self.hub_stage_forward_port = parse_strict_int(
            hub_stage_forward_port,
            "hubStageForwardPort",
            default=DEFAULT_HUB_STAGE_FORWARD_PORT,
        )
        self.hub_local_port = parse_strict_int(hub_local_port, "hubLocalPort", default=0)
        if not (0 <= self.hub_stage_forward_port <= 65535):
            raise ValueError(f"hubStageForwardPort out of range (0..65535): {self.hub_stage_forward_port}")
        if not (0 <= self.hub_local_port <= 65535):
            raise ValueError(f"hubLocalPort out of range (0..65535): {self.hub_local_port}")
        if (
            self.hub_stage_forward_port > 0
            and self.hub_local_port > 0
            and self.hub_stage_forward_port in (self.slurmctld_port, self.slurmd_port)
        ):
            raise ValueError(
                f"hubStageForwardPort ({self.hub_stage_forward_port}) cannot collide with "
                f"slurmctldPort ({self.slurmctld_port}) or slurmdPort ({self.slurmd_port})"
            )
        self.hub_local_host = validate_controller_ip(str(hub_local_host or "127.0.0.1").strip() or "127.0.0.1")

        self.slurm_conf_path = Path(str(slurm_conf_path)).expanduser()
        self.gres_conf_path = Path(str(gres_conf_path)).expanduser()
        raw_key_path = "" if slurm_key_path is None else str(slurm_key_path).strip()
        self.slurm_key_path: Path | None = Path(raw_key_path).expanduser() if raw_key_path else None
        self.deb_bundle_path = Path(str(deb_bundle_path)).expanduser() if str(deb_bundle_path or "").strip() else None
        self.enable_preemption = parse_strict_bool(enable_preemption, "enablePreemption", default=False)
        raw_cc_path = (
            str(
                preempt_cuda_checkpoint_path
                if preempt_cuda_checkpoint_path is not None
                else DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH
            ).strip()
            or DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH
        )
        self.preempt_cuda_checkpoint_path = Path(raw_cc_path).expanduser()
        raw_gl_path = (
            str(
                preempt_gate_lib_path
                if preempt_gate_lib_path is not None
                else DEFAULT_PREEMPT_GATE_LIB_PATH
            ).strip()
            or DEFAULT_PREEMPT_GATE_LIB_PATH
        )
        self.preempt_gate_lib_path = Path(raw_gl_path).expanduser()
        raw_hooks_dir = str(preempt_hooks_dir or "").strip()
        self.preempt_hooks_dir: Path | None = Path(raw_hooks_dir).expanduser() if raw_hooks_dir else None
        raw_borrow_user = str(preempt_default_borrow_user or "").strip()
        self.preempt_default_borrow_user = (
            validate_posix_username(raw_borrow_user, label="preemptDefaultBorrowUser", forbid_system=True)
            if raw_borrow_user
            else ""
        )
        parsed_min_idle = _parse_non_negative_float(
            preempt_min_idle_s, "preemptMinIdleSeconds", default=DEFAULT_PREEMPT_MIN_IDLE_S
        )
        if parsed_min_idle < _PREEMPT_MIN_IDLE_FLOOR_S:
            raise ValueError(
                f"preemptMinIdleSeconds must be a finite number >= {_PREEMPT_MIN_IDLE_FLOOR_S}, got {preempt_min_idle_s!r}"
            )
        self.preempt_min_idle_s = parsed_min_idle
        parsed_mem_reserve = parse_strict_int(
            preempt_mem_reserve_mib, "preemptMemReserveMiB", default=DEFAULT_PREEMPT_MEM_RESERVE_MIB
        )
        if parsed_mem_reserve < 0:
            raise ValueError(f"preemptMemReserveMiB must be >= 0, got {preempt_mem_reserve_mib!r}")
        self.preempt_mem_reserve_mib = parsed_mem_reserve
        self.sync_users = validate_sync_users(sync_users)
        self._ctx = hub_ctx
        self._explicit_hub_store = hub_store
        self._explicit_registry = registry
        self._explicit_telemetry_store = telemetry_store
        self._explicit_plugin_host = plugin_host
        self._explicit_scheduler = scheduler

        allowed_attachable = self._discover_attachable_providers()
        self.auto_attach_providers: tuple[str, ...] = tuple(
            sorted(
                {
                    str(p).strip().lower()
                    for p in (auto_attach_providers or ())
                    if str(p).strip().lower() in allowed_attachable
                }
            )
        )
        self.reconcile_interval_s = _parse_non_negative_float(
            reconcile_interval_s, "reconcileIntervalSeconds", default=DEFAULT_RECONCILE_INTERVAL_S
        )
        self.tunnel_ready_timeout_s = max(
            0.05,
            _parse_non_negative_float(
                tunnel_ready_timeout_s, "tunnelReadyTimeoutSeconds", default=DEFAULT_TUNNEL_READY_TIMEOUT_S
            ),
        )
        self.auto_attach_max_retries = max(
            1,
            parse_strict_int(
                auto_attach_max_retries, "autoAttachMaxRetries", default=DEFAULT_AUTO_ATTACH_MAX_RETRIES
            ),
        )
        self.auto_attach_backoff_base_s = _parse_non_negative_float(
            auto_attach_backoff_base_s, "autoAttachBackoffBaseSeconds", default=DEFAULT_AUTO_ATTACH_BACKOFF_BASE_S
        )

        self.use_sudo = bool(use_sudo)
        self.sudo_bin = validate_executable_bin(sudo_bin, "sudoBin")
        self.scontrol_bin = validate_executable_bin(scontrol_bin, "scontrolBin")
        self.ssh_bin = validate_executable_bin(ssh_bin, "sshBin")
        self.scp_bin = validate_executable_bin(scp_bin, "scpBin")
        raw_priv_bin = str(privileged_write_bin or "").strip()
        self.privileged_write_bin = validate_executable_bin(raw_priv_bin, "privilegedWriteBin") if raw_priv_bin else ""
        self.python_bin = validate_executable_bin(python_bin, "pythonBin")
        self.cluster_name = validate_slurm_ident(cluster_name, label="clusterName")
        self._cluster_name_explicit = self.cluster_name != "rexp"
        self.hub_config_path = Path(str(hub_config_path)).expanduser() if str(hub_config_path or "").strip() else None
        self._proc_root = Path(str(proc_root))
        self._user_ssh_config_path = (
            Path(str(user_ssh_config_path)).expanduser() if user_ssh_config_path is not None else None
        )

        self._cmd_runner: CmdRunner = cmd_runner or default_cmd_runner
        self._tcp_prober: TcpProber = tcp_prober or default_tcp_prober
        self._port_prober: PortProber = port_prober or default_port_is_free
        self._custom_tunnel_starter: TunnelStarter | None = tunnel_starter
        self._explicit_tunnel_ready_prober: TcpProber | None = tunnel_ready_prober
        self._tunnel_ready_prober: TcpProber = tunnel_ready_prober or default_tcp_prober
        self._cloud_instances_fetcher = cloud_instances_fetcher

        self._db_lock = threading.RLock()
        self._op_lock = threading.RLock()
        self._reconcile_lock = threading.Lock()
        self._auto_attach_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._tunnels_lock = threading.Lock()
        self._op_local = threading.local()
        self._tunnels: dict[tuple[str, str], Any] = {}
        self._auto_attach_failures: dict[tuple[str, str], dict[str, Any]] = {}
        self._stop_event = threading.Event()
        self._reconcile_thread: threading.Thread | None = None
        self._stopping = False
        self._closed = False

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def is_op_active_on_current_thread(self) -> bool:
        """Return True if the current thread currently holds `self._op_lock` inside a lifecycle op."""
        return bool(getattr(self._op_local, "depth", 0) > 0)

    def _resolve_stage_tunnel_target(self, *, ensure_listener: bool = False) -> tuple[str, int]:
        """Resolve `(local_host, local_port)` targeted by `-R 127.0.0.1:<hubStageForwardPort>:...`.

        Security invariant (P0-1):
        - When a Hub `plugin_host` is present, ALWAYS route through the dedicated `StageDownloadServer`
          (even when `hubLocalPort` is `0` or misconfigured to the main Hub API port).
        - NEVER forward the main Hub HTTP API port (`runtime_port`) into a cloud container.
        """
        if self.hub_stage_forward_port <= 0:
            return "", 0

        host = self._get_plugin_host()
        if host is not None:
            is_jobs_enabled = True
            if hasattr(host, "is_module_enabled"):
                try:
                    is_jobs_enabled = bool(host.is_module_enabled("jobs"))
                except Exception:
                    is_jobs_enabled = True
            if not is_jobs_enabled:
                return "", 0

            stage_port = getattr(host, "stage_download_port", None)
            stage_host = str(getattr(host, "stage_download_host", None) or "127.0.0.1").strip() or "127.0.0.1"
            if (not isinstance(stage_port, int) or isinstance(stage_port, bool) or stage_port <= 0) and ensure_listener:
                try:
                    from rexp.hub.plugins.modules.jobs import ensure_stage_download_server

                    srv = ensure_stage_download_server(host, force=True)
                    if srv is not None:
                        stage_host = srv.host
                        stage_port = srv.port
                except Exception as exc:
                    _LOG.warning("Failed to start dedicated StageDownloadServer for cloud tunnel: %s", exc)
            if isinstance(stage_port, int) and not isinstance(stage_port, bool) and 1 <= stage_port <= 65535:
                return stage_host, int(stage_port)

            runtime_port = getattr(host, "runtime_port", None)
            if self.hub_local_port > 0:
                if runtime_port is not None and int(self.hub_local_port) == int(runtime_port):
                    _LOG.warning(
                        "Refusing to forward main Hub HTTP API port %s into cloud container without StageDownloadServer",
                        runtime_port,
                    )
                    return "", 0
                return self.hub_local_host, int(self.hub_local_port)
            return "", 0

        if self.hub_local_port > 0:
            return self.hub_local_host, int(self.hub_local_port)
        return "", 0

    def effective_hub_stage_forward_port(self) -> int:
        """Return active cloud-side reverse tunnel port for Hub job staging, or 0 when disabled."""
        if self.hub_stage_forward_port <= 0:
            return 0
        _target_host, target_port = self._resolve_stage_tunnel_target(ensure_listener=False)
        if target_port > 0:
            return int(self.hub_stage_forward_port)
        # Also report active when Hub plugin_host has jobs module enabled (listener auto-starts on attach)
        host = self._get_plugin_host()
        if host is not None:
            is_jobs_enabled = True
            if hasattr(host, "is_module_enabled"):
                try:
                    is_jobs_enabled = bool(host.is_module_enabled("jobs"))
                except Exception:
                    is_jobs_enabled = True
            if is_jobs_enabled and self.enabled:
                return int(self.hub_stage_forward_port)
        return 0

    def _enter_op_depth(self) -> None:
        self._op_local.depth = int(getattr(self._op_local, "depth", 0)) + 1

    def _exit_op_depth(self) -> None:
        self._op_local.depth = max(0, int(getattr(self._op_local, "depth", 0)) - 1)

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any] | None,
        *,
        db_path: str | Path = ":memory:",
        hub_ctx: Any = None,
        scheduler: Any = None,
        cloud_instances_fetcher: Callable[[], tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
        cmd_runner: CmdRunner | None = None,
        tcp_prober: TcpProber | None = None,
        port_prober: PortProber | None = None,
        tunnel_starter: TunnelStarter | None = None,
        tunnel_ready_prober: TcpProber | None = None,
    ) -> "CloudSlurmManager":
        c = dict(cfg) if isinstance(cfg, Mapping) else {}
        if "portRange" in c and c["portRange"] is not None:
            raw_pr = c["portRange"]
            if not isinstance(raw_pr, (list, tuple)) or len(raw_pr) != 2:
                raise ValueError(f"Invalid portRange: {raw_pr!r}")
            port_range = (
                parse_strict_int(raw_pr[0], "portRange[0]"),
                parse_strict_int(raw_pr[1], "portRange[1]"),
            )
        else:
            port_range = DEFAULT_PORT_RANGE

        slurmctld_port = parse_strict_int(
            c.get("slurmctldPort"), "slurmctldPort", default=DEFAULT_SLURMCTLD_PORT
        )
        slurmd_port = parse_strict_int(
            c.get("slurmdPort"), "slurmdPort", default=DEFAULT_SLURMD_PORT
        )
        enabled = parse_strict_bool(c.get("enabled"), "enabled", default=False)
        use_sudo = parse_strict_bool(c.get("useSudo"), "useSudo", default=True)
        force_jump_host = parse_strict_bool(c.get("forceJumpHost"), "forceJumpHost", default=False)
        grant_container_root = parse_strict_bool(
            c.get("grantContainerRoot"), "grantContainerRoot", default=False
        )
        container_root_users = validate_container_root_users(
            c.get("containerRootUsers") if "containerRootUsers" in c else ()
        )
        hub_stage_forward_port = parse_strict_int(
            c.get("hubStageForwardPort"),
            "hubStageForwardPort",
            default=DEFAULT_HUB_STAGE_FORWARD_PORT,
        )
        hub_local_host = str(c.get("hubLocalHost") or "127.0.0.1").strip() or "127.0.0.1"
        hub_local_port = parse_strict_int(c.get("hubLocalPort"), "hubLocalPort", default=0)
        slurm_key_path = c["slurmKeyPath"] if "slurmKeyPath" in c else "/etc/slurm/slurm.key"

        raw_enable_preempt = c["enablePreemption"] if "enablePreemption" in c else c.get("enable_preemption")
        enable_preemption = parse_strict_bool(raw_enable_preempt, "enablePreemption", default=False)
        raw_cc = (
            c.get("preemptCudaCheckpointPath")
            if "preemptCudaCheckpointPath" in c
            else c.get("preempt_cuda_checkpoint_path")
        )
        raw_gl = (
            c.get("preemptGateLibPath")
            if "preemptGateLibPath" in c
            else c.get("preempt_gate_lib_path")
        )
        raw_hd = (
            c.get("preemptHooksDir")
            if "preemptHooksDir" in c
            else c.get("preempt_hooks_dir")
        )
        raw_bu = (
            c.get("preemptDefaultBorrowUser")
            if "preemptDefaultBorrowUser" in c
            else c.get("preempt_default_borrow_user")
        )
        raw_min_idle = (
            c.get("preemptMinIdleSeconds")
            if "preemptMinIdleSeconds" in c
            else c.get("preempt_min_idle_s")
        )
        raw_mem_res = (
            c.get("preemptMemReserveMiB")
            if "preemptMemReserveMiB" in c
            else c.get("preempt_mem_reserve_mib")
        )

        return cls(
            enabled=enabled,
            db_path=str(c.get("sqlitePath") or c.get("dbPath") or db_path),
            partition=str(c.get("partition") or DEFAULT_CLOUD_PARTITION),
            controller_host=str(c.get("controllerHost") or ""),
            controller_ip=str(c.get("controllerIp") or ""),
            slurmctld_port=slurmctld_port,
            slurmd_port=slurmd_port,
            port_range=port_range,
            ssh_config_path=str(c.get("sshConfigPath") or ""),
            ssh_key=str(c.get("sshKey") or ""),
            jump_host=str(c.get("jumpHost") or ""),
            force_jump_host=force_jump_host,
            grant_container_root=grant_container_root,
            container_root_users=container_root_users,
            hub_stage_forward_port=hub_stage_forward_port,
            hub_local_host=hub_local_host,
            hub_local_port=hub_local_port,
            slurm_conf_path=str(c.get("slurmConfPath") or "/etc/slurm/slurm.conf"),
            gres_conf_path=str(c.get("gresConfPath") or "/etc/slurm/gres.conf"),
            slurm_key_path=slurm_key_path,
            deb_bundle_path=str(c.get("debBundlePath") or ""),
            enable_preemption=enable_preemption,
            preempt_cuda_checkpoint_path=(
                str(raw_cc).strip() or DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH
                if raw_cc is not None
                else DEFAULT_PREEMPT_CUDA_CHECKPOINT_PATH
            ),
            preempt_gate_lib_path=(
                str(raw_gl).strip() or DEFAULT_PREEMPT_GATE_LIB_PATH
                if raw_gl is not None
                else DEFAULT_PREEMPT_GATE_LIB_PATH
            ),
            preempt_hooks_dir=str(raw_hd or ""),
            preempt_default_borrow_user=str(raw_bu or ""),
            preempt_min_idle_s=_parse_non_negative_float(
                raw_min_idle, "preemptMinIdleSeconds", default=DEFAULT_PREEMPT_MIN_IDLE_S
            ),
            preempt_mem_reserve_mib=parse_strict_int(
                raw_mem_res, "preemptMemReserveMiB", default=DEFAULT_PREEMPT_MEM_RESERVE_MIB
            ),
            sync_users=list(c.get("syncUsers") or ()),
            auto_attach_providers=list(c.get("autoAttachProviders") or ()),
            reconcile_interval_s=_parse_non_negative_float(
                c.get("reconcileIntervalSeconds"),
                "reconcileIntervalSeconds",
                default=DEFAULT_RECONCILE_INTERVAL_S,
            ),
            tunnel_ready_timeout_s=_parse_non_negative_float(
                c.get("tunnelReadyTimeoutSeconds"),
                "tunnelReadyTimeoutSeconds",
                default=DEFAULT_TUNNEL_READY_TIMEOUT_S,
            ),
            auto_attach_max_retries=parse_strict_int(
                c.get("autoAttachMaxRetries"),
                "autoAttachMaxRetries",
                default=DEFAULT_AUTO_ATTACH_MAX_RETRIES,
            ),
            auto_attach_backoff_base_s=_parse_non_negative_float(
                c.get("autoAttachBackoffBaseSeconds"),
                "autoAttachBackoffBaseSeconds",
                default=DEFAULT_AUTO_ATTACH_BACKOFF_BASE_S,
            ),
            use_sudo=use_sudo,
            sudo_bin=c["sudoBin"] if c.get("sudoBin") is not None else "sudo",
            scontrol_bin=c["scontrolBin"] if c.get("scontrolBin") is not None else "scontrol",
            ssh_bin=c["sshBin"] if c.get("sshBin") is not None else "ssh",
            scp_bin=c["scpBin"] if c.get("scpBin") is not None else "scp",
            privileged_write_bin=str(c.get("privilegedWriteBin") or ""),
            python_bin=c["pythonBin"] if c.get("pythonBin") is not None else "python3",
            cluster_name=c["clusterName"] if c.get("clusterName") is not None else "rexp",
            hub_config_path=str(c.get("hubConfigPath") or ""),
            hub_ctx=hub_ctx,
            scheduler=scheduler,
            cloud_instances_fetcher=cloud_instances_fetcher,
            cmd_runner=cmd_runner,
            tcp_prober=tcp_prober,
            port_prober=port_prober,
            tunnel_starter=tunnel_starter,
            tunnel_ready_prober=tunnel_ready_prober,
        )

    def _require_open_db_locked(self) -> None:
        if self._closed:
            raise RuntimeError("CloudSlurmManager is closed")

    def _init_schema(self) -> None:
        with self._db_lock:
            self._require_open_db_locked()
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cloud_slurm_attachments (
                    provider TEXT NOT NULL,
                    instance_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    partition TEXT NOT NULL,
                    local_port INTEGER NOT NULL,
                    ssh_host TEXT NOT NULL,
                    ssh_port INTEGER NOT NULL,
                    jump_host TEXT NOT NULL DEFAULT '',
                    gpu_type TEXT NOT NULL DEFAULT '',
                    gpu_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    tunnel_pid INTEGER,
                    attached_at_ms INTEGER,
                    updated_at_ms INTEGER NOT NULL,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL DEFAULT '',
                    ssh_user TEXT NOT NULL DEFAULT 'root',
                    external_tunnel INTEGER NOT NULL DEFAULT 0,
                    preemption_enabled INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (provider, instance_id)
                );
                CREATE INDEX IF NOT EXISTS idx_cloud_slurm_status
                    ON cloud_slurm_attachments (status, updated_at_ms DESC);
                CREATE INDEX IF NOT EXISTS idx_cloud_slurm_node_name
                    ON cloud_slurm_attachments (node_name);
                """
            )
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(cloud_slurm_attachments)").fetchall()
            }
            if "external_tunnel" not in cols:
                self._conn.execute(
                    "ALTER TABLE cloud_slurm_attachments ADD COLUMN external_tunnel INTEGER NOT NULL DEFAULT 0"
                )
            if "preemption_enabled" not in cols:
                self._conn.execute(
                    "ALTER TABLE cloud_slurm_attachments ADD COLUMN preemption_enabled INTEGER NOT NULL DEFAULT 0"
                )
            self._conn.commit()

    def _get_hub_store(self) -> Any:
        if self._explicit_hub_store is not None:
            return self._explicit_hub_store
        if self._ctx is not None and hasattr(self._ctx, "get_hub_store"):
            try:
                return self._ctx.get_hub_store()
            except Exception:
                return None
        return None

    def _get_registry(self) -> Any:
        if self._explicit_registry is not None:
            return self._explicit_registry
        if self._ctx is not None:
            return getattr(self._ctx, "registry", None)
        return None

    def _get_telemetry_store(self) -> Any:
        if self._explicit_telemetry_store is not None:
            return self._explicit_telemetry_store
        if self._ctx is not None:
            return getattr(self._ctx, "store", None)
        return None

    def _get_plugin_host(self) -> Any:
        if self._explicit_plugin_host is not None:
            return self._explicit_plugin_host
        if self._ctx is not None:
            return getattr(self._ctx, "host", None)
        return None

    def _discover_attachable_providers(self) -> frozenset[str]:
        discovered = set(DEFAULT_SLURM_ATTACHABLE_PROVIDERS)
        host = self._get_plugin_host()
        providers_map = getattr(host, "providers", None) if host is not None else None
        if isinstance(providers_map, Mapping):
            for raw_pid, entry in providers_map.items():
                pid = str(raw_pid or "").strip().lower()
                if not pid or not _PROVIDER_RE.fullmatch(pid):
                    continue
                plugin = entry.get("plugin") if isinstance(entry, Mapping) else entry
                caps = getattr(plugin, "capabilities", None)
                if isinstance(caps, Mapping) and caps.get("slurmAttachable"):
                    discovered.add(pid)
        return frozenset(discovered)

    def _validate_provider(self, provider: Any) -> str:
        return validate_cloud_provider(provider, allowed_providers=self._discover_attachable_providers())

    def _get_cloud_provider_plugin(self, provider_id: str) -> Any:
        if self._ctx is not None and hasattr(self._ctx, "get_provider"):
            try:
                prov = self._ctx.get_provider(provider_id)
                if prov is not None:
                    return prov
            except Exception:
                pass
        host = self._get_plugin_host()
        providers_map = getattr(host, "providers", None) if host is not None else None
        if isinstance(providers_map, Mapping):
            entry = providers_map.get(provider_id)
            if isinstance(entry, Mapping):
                return entry.get("plugin")
            return entry
        return None

    def _get_colab_scheduler(self) -> Any:
        host = self._get_plugin_host()
        modules_map = getattr(host, "modules", None) if host is not None else None
        if isinstance(modules_map, Mapping):
            entry = modules_map.get("colab")
            plugin = entry.get("plugin") if isinstance(entry, Mapping) else entry
            if plugin is not None:
                if hasattr(plugin, "get_active_scheduler"):
                    try:
                        return plugin.get_active_scheduler()
                    except Exception:
                        return None
                return getattr(plugin, "_scheduler", None)
        return None

    def _parse_colab_instance_key(self, instance_id: str) -> tuple[str | None, str]:
        raw = str(instance_id or "").strip()
        if ":" in raw:
            acct, sess = raw.split(":", 1)
            return acct.strip() or None, sess.strip()
        return None, raw

    def _acquire_colab_slurm_lease(
        self,
        instance_id: str,
        *,
        created_by: str | None = None,
    ) -> tuple[Any, str | None, str] | None:
        sched = self._get_colab_scheduler()
        if sched is None or not hasattr(sched, "mark_session_slurm_attached"):
            return None
        acct, sess = self._parse_colab_instance_key(instance_id)
        if not sess:
            return None
        try:
            sched.mark_session_slurm_attached(sess, account=acct, created_by=created_by)
            return sched, acct, sess
        except Exception as exc:
            _LOG.warning("Failed to mark Colab session %s as slurm_attached: %s", instance_id, exc)
            return None

    def _release_colab_slurm_lease(self, instance_id: str) -> None:
        sched = self._get_colab_scheduler()
        if sched is None or not hasattr(sched, "release_session_slurm_attached"):
            return
        acct, sess = self._parse_colab_instance_key(instance_id)
        if not sess:
            return
        try:
            sched.release_session_slurm_attached(sess, account=acct)
        except Exception as exc:
            _LOG.warning("Failed to release Colab slurm_attached lease for %s: %s", instance_id, exc)

    def _proxy_wrapper_dir(self) -> Path:
        return self.ssh_config_path.parent / "rexp-proxy"

    def _proxy_wrapper_path(self, node_name: str) -> Path:
        clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
        return self._proxy_wrapper_dir() / f"{clean_node}.sh"

    def _close_proxy_control_master(self, node_name: str) -> None:
        """Best-effort exit & cleanup of an OpenSSH ControlMaster socket for a ProxyCommand node."""
        try:
            wrapper_path = self._proxy_wrapper_path(node_name)
            sock_path = proxy_control_socket_path(wrapper_path, node_name)
            if sock_path.exists():
                try:
                    self._cmd_runner(
                        [
                            self.ssh_bin,
                            "-F",
                            str(self.ssh_config_path),
                            "-o",
                            "BatchMode=yes",
                            "-O",
                            "exit",
                            node_name,
                        ],
                        timeout_s=5.0,
                    )
                except Exception:
                    pass
                sock_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _remove_proxy_wrapper(self, node_name: str) -> None:
        self._close_proxy_control_master(node_name)
        try:
            path = self._proxy_wrapper_path(node_name)
            path.unlink(missing_ok=True)
        except Exception:
            pass

    def _restore_proxy_wrapper_snapshot(self, node_name: str, existed: bool, original_bytes: bytes) -> None:
        if not existed:
            self._close_proxy_control_master(node_name)
        try:
            path = self._proxy_wrapper_path(node_name)
            if existed:
                path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(original_bytes)
                        fh.flush()
                        os.fsync(fh.fileno())
                    if os.name != "nt":
                        os.chmod(tmp_name, 0o700)
                    os.replace(tmp_name, str(path))
                    tmp_name = ""
                finally:
                    if tmp_name:
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
            else:
                path.unlink(missing_ok=True)
        except Exception:
            pass

    def _get_scheduler(self) -> Any:
        if self._explicit_scheduler is not None:
            return self._explicit_scheduler
        if self._ctx is not None and hasattr(self._ctx, "get_scheduler"):
            try:
                return self._ctx.get_scheduler()
            except Exception:
                pass
        host = self._get_plugin_host()
        if host is not None and hasattr(host, "get_active_scheduler"):
            try:
                return host.get_active_scheduler()
            except Exception:
                pass
        return None

    def _check_active_jobs_for_node(self, node_name: str) -> list[dict[str, Any]]:
        """Fail-closed query for active Slurm jobs (`running`/`preparing`/`completing`/`suspended`/...) on `node_name`.

        Raises `CloudSlurmError(503, ..., code="ACTIVE_JOB_CHECK_FAILED")` whenever the scheduler is missing,
        unavailable, or raises while listing jobs (P1-1).
        """
        clean_node = str(node_name or "").strip()
        if not clean_node:
            return []
        sched = self._get_scheduler()
        if sched is None:
            raise CloudSlurmError(
                503,
                f"Cannot verify active jobs on Slurm node {clean_node!r}: scheduler unavailable; pass force=true to override",
                code="ACTIVE_JOB_CHECK_FAILED",
                details={"nodeName": clean_node},
            )
        try:
            avail = sched.is_available() if hasattr(sched, "is_available") else True
        except Exception as exc:
            raise CloudSlurmError(
                503,
                f"Cannot verify active jobs on Slurm node {clean_node!r}: scheduler availability check failed ({exc}); pass force=true to override",
                code="ACTIVE_JOB_CHECK_FAILED",
                details={"nodeName": clean_node},
            ) from exc
        if not avail:
            raise CloudSlurmError(
                503,
                f"Cannot verify active jobs on Slurm node {clean_node!r}: scheduler backend unavailable; pass force=true to override",
                code="ACTIVE_JOB_CHECK_FAILED",
                details={"nodeName": clean_node},
            )
        try:
            jobs = sched.list_jobs()
        except Exception as exc:
            _LOG.warning("Failed to query scheduler jobs for active-job guard on %s: %s", clean_node, exc)
            raise CloudSlurmError(
                503,
                f"Cannot verify active jobs on Slurm node {clean_node!r}: scheduler list_jobs failed ({exc}); pass force=true to override",
                code="ACTIVE_JOB_CHECK_FAILED",
                details={"nodeName": clean_node},
            ) from exc
        if jobs is None:
            jobs = []

        expand_fn: Callable[[str | None], list[str]] | None = None
        try:
            from rexp.hub.plugins.schedulers.slurm import expand_slurm_hostlist as _exp

            expand_fn = _exp
        except Exception:
            expand_fn = None

        active: list[dict[str, Any]] = []
        for job in jobs:
            if not isinstance(job, Mapping):
                continue
            states_to_check: set[str] = set()
            st = str(job.get("state") or "").strip().lower()
            if st:
                states_to_check.add(st)
            for raw_st in job.get("slurmStates") or ():
                rs = str(raw_st or "").strip().lower()
                if rs:
                    states_to_check.add(rs)
            if not (states_to_check & _ACTIVE_SLURM_JOB_STATES):
                continue

            job_nodes: set[str] = set()
            for n in job.get("nodeList") or ():
                ns = str(n or "").strip()
                if ns:
                    job_nodes.add(ns)
            bh = str(job.get("batchHost") or "").strip()
            if bh:
                job_nodes.add(bh)
            raw_nodes = str(job.get("nodes") or "").strip()
            if raw_nodes:
                if expand_fn is not None:
                    job_nodes.update(expand_fn(raw_nodes))
                else:
                    job_nodes.update(tok.strip() for tok in raw_nodes.split(",") if tok.strip())

            if clean_node in job_nodes:
                active.append(
                    {
                        "jobId": str(job.get("jobId") or ""),
                        "name": str(job.get("name") or ""),
                        "user": str(job.get("user") or ""),
                        "state": st or next(iter(states_to_check), "running"),
                    }
                )
        return active

    def find_active_jobs_on_node(self, node_name: str) -> list[dict[str, Any]]:
        """Return active Slurm jobs currently occupying `node_name` (fail-closed on scheduler errors)."""
        return self._check_active_jobs_for_node(node_name)

    def _ensure_no_active_jobs(self, node_name: str, *, force: bool = False) -> None:
        if force:
            return
        active = self._check_active_jobs_for_node(node_name)
        if not active:
            return
        ids_summary = ", ".join(f"#{j['jobId']}({j['state']})" for j in active[:5] if j.get("jobId")) or str(len(active))
        raise CloudSlurmConflictError(
            f"Refusing to disrupt Slurm node {node_name!r} while {len(active)} active job(s) "
            f"are running ({ids_summary}); pass force=true to override",
            code="NODE_HAS_ACTIVE_JOBS",
            http_status=409,
            details={"nodeName": node_name, "activeJobs": active},
        )

    def _resolve_effective_cluster_name(self, hub_slurm_conf_text: str) -> str:
        """Align `ClusterName` with Hub `slurm.conf` (inherit when default `'rexp'`, fail-closed on explicit mismatch)."""
        hub_cluster = parse_slurm_cluster_name(hub_slurm_conf_text)
        if not hub_cluster:
            return self.cluster_name
        if not self._cluster_name_explicit or self.cluster_name == "rexp":
            return hub_cluster
        if self.cluster_name != hub_cluster:
            raise RuntimeError(
                f"Configured clusterName {self.cluster_name!r} conflicts with Hub slurm.conf "
                f"ClusterName={hub_cluster!r}; refusing to attach with mismatched cluster name"
            )
        return hub_cluster

    @staticmethod
    def _serialize_row(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
        r = dict(row)
        return {
            "provider": str(r["provider"]),
            "instanceId": str(r["instance_id"]),
            "nodeName": str(r["node_name"]),
            "partition": str(r["partition"]),
            "localPort": int(r["local_port"]),
            "sshHost": str(r["ssh_host"]),
            "sshPort": int(r["ssh_port"]),
            "sshUser": str(r.get("ssh_user") or "root"),
            "jumpHost": str(r.get("jump_host") or ""),
            "gpuType": str(r.get("gpu_type") or ""),
            "gpuCount": int(r.get("gpu_count") or 0),
            "status": str(r["status"]),
            "tunnelPid": r.get("tunnel_pid"),
            "externalTunnel": bool(r.get("external_tunnel") or 0),
            "preemptionEnabled": bool(r.get("preemption_enabled") or 0),
            "attachedAtMs": r.get("attached_at_ms"),
            "updatedAtMs": int(r["updated_at_ms"]),
            "lastError": str(r.get("last_error") or ""),
            "createdBy": str(r.get("created_by") or ""),
        }

    def list_attachments(self, *, include_detached: bool = False) -> list[dict[str, Any]]:
        with self._db_lock:
            if self._closed:
                return []
            if include_detached:
                rows = self._conn.execute(
                    "SELECT * FROM cloud_slurm_attachments ORDER BY updated_at_ms DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM cloud_slurm_attachments WHERE status != 'detached' ORDER BY updated_at_ms DESC"
                ).fetchall()
        return [self._serialize_row(r) for r in rows]

    def get_attachment(self, provider: str, instance_id: str) -> dict[str, Any] | None:
        clean_prov = self._validate_provider(provider)
        clean_id = validate_cloud_instance_id(instance_id)
        with self._db_lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT * FROM cloud_slurm_attachments WHERE provider=? AND instance_id=?",
                (clean_prov, clean_id),
            ).fetchone()
        return self._serialize_row(row) if row is not None else None

    # ------------------------------------------------------------------
    # Safe, fail-closed, atomic Hub file & key I/O primitives
    # ------------------------------------------------------------------

    def _read_text_file_if_exists(self, path: Path, *, allow_sudo: bool = False) -> tuple[bool, str]:
        """Read UTF-8 text file distinguishing missing (`(False, "")`) from `PermissionError` (fail-closed)."""
        try:
            return True, path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return False, ""
        except PermissionError as exc:
            if allow_sudo and self.use_sudo:
                res = self._cmd_runner([self.sudo_bin, "-n", "cat", str(path)], timeout_s=15.0)
                if res.returncode == 0:
                    return True, res.stdout
                # Confirm whether path genuinely does not exist behind an unreadable parent directory
                exists_res = self._cmd_runner([self.sudo_bin, "-n", "test", "-e", str(path)], timeout_s=10.0)
                if exists_res.returncode == 1 and not exists_res.stderr.strip():
                    return False, ""
                raise RuntimeError(
                    f"Failed to read {path} (PermissionError and sudo cat failed rc={res.returncode}): "
                    f"{res.stderr.strip() or exc}"
                ) from exc
            raise RuntimeError(f"Permission denied reading {path}: {exc}") from exc

    def _read_text_file(self, path: Path, *, allow_sudo: bool = False) -> str:
        _exists, text = self._read_text_file_if_exists(path, allow_sudo=allow_sudo)
        return text

    def _write_text_file(
        self,
        path: Path,
        content: str,
        *,
        mode: int = 0o644,
        allow_sudo: bool = False,
    ) -> None:
        """Atomically write UTF-8 text via same-dir temp file + `fsync` + `os.replace` (direct or privileged)."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="\n",
                    dir=str(path.parent),
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as tf:
                    tmp_path = tf.name
                    try:
                        os.chmod(tmp_path, mode)
                    except OSError:
                        pass
                    tf.write(content)
                    tf.flush()
                    try:
                        os.fsync(tf.fileno())
                    except OSError:
                        pass
                os.replace(tmp_path, path)
                tmp_path = None
                try:
                    os.chmod(path, mode)
                except OSError:
                    pass
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            return
        except PermissionError as exc:
            if not (allow_sudo and self.use_sudo):
                raise RuntimeError(f"Permission denied writing {path}: {exc}") from exc

        # Same-directory POSIX atomic privileged write reading content strictly via stdin
        # Uses `python3 -I` + `cwd="/"` so local working-directory modules cannot be hijacked as root (P2-8).
        octal_mode = f"{int(mode) & 0o777:04o}"
        if self.privileged_write_bin:
            argv = [self.sudo_bin, "-n", self.privileged_write_bin, "--mode", octal_mode, "--", str(path)]
        else:
            argv = [self.sudo_bin, "-n", self.python_bin, "-I", "-c", _PRIVILEGED_ATOMIC_WRITE_PY, str(path), octal_mode]
        runner_kw: dict[str, Any] = {"input_text": content, "timeout_s": 15.0}
        try:
            sig = inspect.signature(self._cmd_runner)
            if "cwd" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                runner_kw["cwd"] = "/"
        except (TypeError, ValueError):
            pass
        res = self._cmd_runner(argv, **runner_kw)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to atomically write {path} via privileged helper (rc={res.returncode}): {res.stderr.strip()}"
            )

    def _read_slurm_key_b64(self) -> str | None:
        """Read configured Hub `slurm.key` as base64 (fail-closed when `slurm_key_path` is set)."""
        if self.slurm_key_path is None:
            return None
        try:
            raw_bytes = self.slurm_key_path.read_bytes()
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Configured slurm.key not found at {self.slurm_key_path}; refusing to bootstrap auth/slurm without key"
            ) from exc
        except PermissionError as exc:
            if not self.use_sudo:
                raise RuntimeError(
                    f"Permission denied reading slurm.key at {self.slurm_key_path} (useSudo=False); "
                    "refusing to bootstrap auth/slurm without key"
                ) from exc
            kres = self._cmd_runner(
                [self.sudo_bin, "-n", "base64", "-w", "0", str(self.slurm_key_path)],
                timeout_s=10.0,
            )
            if kres.returncode != 0 or not kres.stdout.strip():
                raise RuntimeError(
                    f"Failed to read slurm.key at {self.slurm_key_path} via sudo base64 "
                    f"(rc={kres.returncode}): {kres.stderr.strip()}"
                ) from exc
            b64 = "".join(kres.stdout.split())
            try:
                decoded = base64.b64decode(b64, validate=True)
            except Exception as dec_exc:
                raise RuntimeError(
                    f"Invalid base64 output reading slurm.key at {self.slurm_key_path}"
                ) from dec_exc
            if not decoded:
                raise RuntimeError(f"Configured slurm.key at {self.slurm_key_path} is empty")
            return b64
        if not raw_bytes:
            raise RuntimeError(f"Configured slurm.key at {self.slurm_key_path} is empty")
        return base64.b64encode(raw_bytes).decode("ascii")

    def _allocate_free_port(
        self,
        preferred_port: int | None = None,
        *,
        exclude_key: tuple[str, str] | None = None,
    ) -> int:
        with self._db_lock:
            self._require_open_db_locked()
            if exclude_key is not None:
                rows = self._conn.execute(
                    """
                    SELECT local_port FROM cloud_slurm_attachments
                    WHERE status IN ('attached', 'attaching')
                      AND NOT (provider=? AND instance_id=?)
                    """,
                    (exclude_key[0], exclude_key[1]),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT local_port FROM cloud_slurm_attachments WHERE status IN ('attached', 'attaching')"
                ).fetchall()
        used_ports = {int(r["local_port"]) for r in rows}
        start_p, end_p = self.port_range
        if (
            preferred_port is not None
            and start_p <= preferred_port <= end_p
            and preferred_port not in used_ports
            and self._port_prober(self.controller_ip or "127.0.0.1", preferred_port)
        ):
            return preferred_port
        for port in range(start_p, end_p + 1):
            if port in used_ports:
                continue
            if self._port_prober(self.controller_ip or "127.0.0.1", port):
                return port
        raise RuntimeError(f"No free tunnel port available in range {start_p}..{end_p}")

    def _collect_execution_users(self) -> list[tuple[str, int | None]]:
        combined: list[Any] = list(self.sync_users)
        hub_store = self._get_hub_store()
        if hub_store is not None and hasattr(hub_store, "list_user_node_bindings"):
            try:
                wildcard_rows = hub_store.list_user_node_bindings(node_id="*") or []
                all_rows = hub_store.list_user_node_bindings() or []
            except Exception as exc:
                _LOG.warning("Failed to list user_node_bindings for cloud user sync: %s", exc)
                wildcard_rows = []
                all_rows = []
            for row in wildcard_rows:
                combined.append(
                    {"username": row.get("server_username") or row.get("username"), "uid": row.get("uid")}
                )
            for row in all_rows:
                uid_v = row.get("uid")
                if isinstance(uid_v, int) and not isinstance(uid_v, bool) and uid_v >= 1000:
                    combined.append(
                        {"username": row.get("server_username") or row.get("username"), "uid": uid_v}
                    )
        return validate_sync_users(combined)

    def _sync_wildcard_bindings_for_node(self, node_name: str) -> list[str]:
        hub_store = self._get_hub_store()
        if hub_store is None or not hasattr(hub_store, "list_user_node_bindings"):
            return []
        copied_users: list[str] = []
        try:
            wildcard_rows = hub_store.list_user_node_bindings(node_id="*") or []
        except Exception as exc:
            _LOG.warning("Failed to read wildcard user_node_bindings: %s", exc)
            return []
        for row in wildcard_rows:
            try:
                hub_store.upsert_user_node_binding(
                    row["username"],
                    node_name,
                    row["server_username"],
                    uid=row.get("uid"),
                    auth_provider=row.get("auth_provider") or "forward-auth",
                    linked_legacy_user=row.get("linked_legacy_user"),
                )
                copied_users.append(str(row["username"]))
            except Exception as exc:
                _LOG.warning("Skipping wildcard binding copy for %s -> %s: %s", row.get("username"), node_name, exc)
        return copied_users

    def _cleanup_bindings_for_node(
        self,
        node_name: str,
        *,
        usernames: Sequence[str] | None = None,
    ) -> int:
        hub_store = self._get_hub_store()
        if hub_store is None or not hasattr(hub_store, "list_user_node_bindings"):
            return 0
        removed = 0
        if usernames is not None:
            targets = list(dict.fromkeys(str(u) for u in usernames if u))
        else:
            try:
                rows = hub_store.list_user_node_bindings(node_id=node_name) or []
            except Exception as exc:
                _LOG.warning("Failed to list bindings for node %s: %s", node_name, exc)
                return 0
            targets = [str(row["username"]) for row in rows if row.get("username")]
        for uname in targets:
            try:
                if hub_store.delete_user_node_binding(uname, node_name):
                    removed += 1
            except Exception as exc:
                _LOG.warning("Failed to delete binding for %s on %s: %s", uname, node_name, exc)
        return removed

    def _update_hub_config_file(
        self,
        *,
        upsert_host: dict[str, Any] | None = None,
        remove_host_id: str | None = None,
    ) -> None:
        if self.hub_config_path is None:
            return
        is_yaml = self.hub_config_path.suffix.lower() in (".yaml", ".yml")
        try:
            exists, raw = self._read_text_file_if_exists(self.hub_config_path)
            if exists and raw.strip():
                loaded = yaml.safe_load(raw) if is_yaml else json.loads(raw)
                if not isinstance(loaded, dict):
                    return
                data = loaded
            else:
                data = {}
        except Exception as exc:
            _LOG.warning("Failed to read hubConfigPath %s: %s", self.hub_config_path, exc)
            return

        plugins_sec = data.setdefault("plugins", {})
        if not isinstance(plugins_sec, dict):
            return

        if upsert_host is not None or remove_host_id is not None:
            providers_sec = plugins_sec.setdefault("providers", {})
            static_sec = providers_sec.setdefault("static-ssh", {})
            hosts = list(static_sec.get("hosts") or [])
            target_id = upsert_host["id"] if upsert_host is not None else remove_host_id
            hosts = [h for h in hosts if not (isinstance(h, Mapping) and h.get("id") == target_id)]
            if upsert_host is not None:
                hosts.append(copy.deepcopy(upsert_host))
            static_sec["hosts"] = hosts

        rendered = (
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
            if is_yaml
            else json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        )
        self._write_text_file(self.hub_config_path, rendered, mode=0o600)

    def _ssh_config_has_host(self, node_name: str) -> bool:
        try:
            exists, txt = self._read_text_file_if_exists(self.ssh_config_path)
            if not exists:
                return False
            return bool(re.search(rf"(?m)^\s*Host\s+(?:.*\s)?{re.escape(node_name)}(?:\s|$)", txt))
        except Exception:
            return False

    def _build_cloud_node_descriptors(
        self,
        *,
        provider: str,
        instance_id: str,
        node_name: str,
        partition: str,
        gpu_type: str = "",
        gpu_count: int = 0,
        ssh_host: str = "",
        ssh_port: int = 22,
        ssh_user: str = "root",
        jump_host: str = "",
        region: str = "",
        features: Sequence[str] = (),
        use_ssh_config_alias: bool = True,
        preemption_enabled: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build `(telemetry_node_descriptor, static_ssh_host_entry)` from canonical attachment metadata."""
        feat_list = list(dict.fromkeys([*(features or ()), partition, "cloud", provider, *([gpu_type] if gpu_type else [])]))
        accel = _infer_cloud_accelerator(
            provider=provider,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            features=feat_list,
        )
        no_gpu = int(gpu_count or 0) <= 0
        is_proxy_node = str(provider or "").strip().lower() == "colab" or str(ssh_host or "").strip() == "colab-session"
        eff_jump = "" if is_proxy_node else str(jump_host or "").strip()
        if not is_proxy_node and self.force_jump_host and not eff_jump:
            eff_jump = self.jump_host
        if not is_proxy_node and self.force_jump_host and not eff_jump:
            raise ValueError("forceJumpHost=True requires a non-empty jumpHost")

        if use_ssh_config_alias:
            ssh_desc: dict[str, Any] = {
                "alias": node_name,
                "configFile": str(self.ssh_config_path),
                "commandHint": f"ssh -F {self.ssh_config_path} {node_name}",
            }
            if eff_jump:
                ssh_desc["jumpHost"] = eff_jump
            if is_proxy_node:
                ssh_desc["useControlMaster"] = True
        elif ssh_host:
            ssh_desc = {
                "host": ssh_host,
                "port": int(ssh_port or 22),
                "user": str(ssh_user or "root"),
                "commandHint": (
                    f"ssh -J {eff_jump} -p {int(ssh_port or 22)} {ssh_user or 'root'}@{ssh_host}"
                    if eff_jump
                    else f"ssh -p {int(ssh_port or 22)} {ssh_user or 'root'}@{ssh_host}"
                ),
            }
            if eff_jump:
                ssh_desc["jumpHost"] = eff_jump
        else:
            ssh_desc = {"alias": node_name, "commandHint": f"ssh {node_name}"}
            if eff_jump:
                ssh_desc["jumpHost"] = eff_jump

        node_desc: dict[str, Any] = {
            "id": node_name,
            "provider": "cloud-slurm",
            "name": node_name,
            "group": f"Cloud / {provider.upper()}",
            "region": str(region or provider),
            "zone": partition,
            "status": "running",
            "os": "linux",
            "accelerator": accel,
            "noGpu": no_gpu,
            "protected": False,
            "ssh": ssh_desc,
            "slurmNode": node_name,
            "features": feat_list,
            "tags": ["cloud", provider, "slurm-attached"],
            "capabilities": {
                "listInstances": True,
                "telemetryGpu": True,
                "telemetryCpu": True,
                "healthCheck": True,
                "market": False,
                "billing": False,
                "create": False,
                "power": False,
                "release": False,
                "nonGpu": False,
            },
            "meta": {"note": f"Cloud Slurm ({provider}/{instance_id})"},
        }
        host_entry: dict[str, Any] = {
            "id": node_name,
            "name": node_name,
            "group": f"Cloud / {provider.upper()}",
            "region": str(region or provider),
            "zone": partition,
            "alias": node_name,
            "configFile": str(self.ssh_config_path),
            "os": "linux",
            "accelerator": accel,
            "noGpu": no_gpu,
            "slurmNode": node_name,
            "features": feat_list,
            "tags": ["cloud", provider, "slurm-attached"],
            "note": f"Cloud Slurm ({provider}/{instance_id})",
            "enabled": True,
        }
        if is_proxy_node:
            host_entry["useControlMaster"] = True
        if preemption_enabled and not no_gpu:
            preempt_cfg: dict[str, Any] = {
                "enabled": True,
                "rexpBin": DEFAULT_PREEMPT_REXP_BIN,
                "controlSocket": DEFAULT_PREEMPT_CONTROL_SOCKET,
            }
            node_desc["preemption"] = dict(preempt_cfg)
            host_entry["preemption"] = dict(preempt_cfg)
        return node_desc, host_entry

    def _register_cloud_node_telemetry(
        self,
        node_desc: dict[str, Any],
        host_entry: dict[str, Any] | None = None,
        *,
        update_hub_config: bool = True,
    ) -> None:
        """Register cloud node directly in PluginHost/TelemetryStore (SSOT = cloud_slurm.db, zero static-ssh reload)."""
        if update_hub_config and host_entry is not None:
            self._update_hub_config_file(upsert_host=host_entry)
        host = self._get_plugin_host()
        if host is not None and hasattr(host, "upsert_node_and_sync"):
            try:
                host.upsert_node_and_sync(node_desc)
                return
            except Exception as exc:
                _LOG.warning("Failed to upsert cloud node telemetry via PluginHost: %s", exc)
        store = self._get_telemetry_store()
        if store is not None and hasattr(store, "upsert_node"):
            try:
                store.upsert_node(node_desc)
            except Exception as exc:
                _LOG.warning("Failed to upsert cloud node telemetry via TelemetryStore: %s", exc)

    def _unregister_cloud_node_telemetry(self, node_name: str) -> None:
        """Remove cloud node from PluginHost/TelemetryStore and optional hubConfigPath (no static-ssh reload)."""
        registry = self._get_registry()
        if registry is not None:
            try:
                cfg = registry.get_plugin_config("providers", "static-ssh") or {}
                existing_hosts = list(cfg.get("hosts") or [])
                filtered = [
                    h for h in existing_hosts
                    if not (isinstance(h, Mapping) and h.get("id") == node_name)
                ]
                if len(filtered) != len(existing_hosts):
                    registry.set_plugin_config("providers", "static-ssh", {"hosts": filtered}, persist=False)
            except Exception:
                pass
        self._update_hub_config_file(remove_host_id=node_name)
        host = self._get_plugin_host()
        if host is not None and hasattr(host, "remove_node_and_detach"):
            try:
                host.remove_node_and_detach(node_name)
                return
            except Exception:
                pass
        store = self._get_telemetry_store()
        if store is not None and hasattr(store, "remove_node"):
            try:
                store.remove_node(node_name)
            except Exception:
                pass

    def _remove_ssh_config_entry(self, node_name: str) -> None:
        self._remove_proxy_wrapper(node_name)
        exists, ssh_text = self._read_text_file_if_exists(self.ssh_config_path)
        if not exists:
            return
        updated_ssh = remove_managed_block(ssh_text, node_name, prefix="REXP_CLOUD")
        self._write_text_file(self.ssh_config_path, updated_ssh, mode=0o600)

    def _restore_ssh_config_snapshot(self, existed: bool, original_text: str, node_name: str) -> None:
        if existed:
            self._write_text_file(self.ssh_config_path, original_text, mode=0o600)
        else:
            self._remove_ssh_config_entry(node_name)

    def _remove_slurm_conf_entry(self, node_name: str, partition: str | None = None) -> bool:
        exists, slurm_text = self._read_text_file_if_exists(self.slurm_conf_path, allow_sudo=True)
        if not exists:
            return False
        updated_slurm = remove_slurm_conf_node(slurm_text, node_name=node_name, partition=partition)
        self._write_text_file(self.slurm_conf_path, updated_slurm, mode=0o644, allow_sudo=True)
        return True

    def _remove_gres_conf_entry(self, node_name: str) -> bool:
        exists, gres_text = self._read_text_file_if_exists(self.gres_conf_path, allow_sudo=True)
        if not exists:
            return False
        updated_gres = remove_gres_conf_node(gres_text, node_name=node_name)
        self._write_text_file(self.gres_conf_path, updated_gres, mode=0o644, allow_sudo=True)
        return True

    def _teardown_hub_node_artifacts(
        self,
        node_name: str,
        partition: str | None = None,
    ) -> tuple[int, bool]:
        """Remove all Hub-side artifacts for `node_name`; returns `(bindings_removed, slurm_touched)`."""
        slurm_touched = self._remove_slurm_conf_entry(node_name, partition)
        gres_touched = self._remove_gres_conf_entry(node_name)
        self._remove_ssh_config_entry(node_name)
        self._unregister_cloud_node_telemetry(node_name)
        bindings_removed = self._cleanup_bindings_for_node(node_name)
        return bindings_removed, (slurm_touched or gres_touched)

    def _resolve_preempt_hooks_dir(self) -> Path:
        return _discover_preempt_hooks_dir(self.preempt_hooks_dir)

    def _resolve_preempt_default_borrow_user(
        self,
        exec_users: Sequence[tuple[str, int | None]],
    ) -> str:
        if self.preempt_default_borrow_user:
            return self.preempt_default_borrow_user
        for uname, _uid in exec_users:
            if uname and uname != "root":
                return uname
        return ""

    def _teardown_remote_preemptd(self, node_name: str, *, timeout_s: float = 20.0) -> bool:
        """Best-effort graceful remote `rexp-preemptd` stop (SIGTERM + 10s wait) & fail-open hook restore."""
        clean_cmd = (
            "if [ -s /run/rexp-preempt/rexp-preemptd.pid ]; then "
            "PID=$(cat /run/rexp-preempt/rexp-preemptd.pid 2>/dev/null || true); "
            "case \"$PID\" in ''|*[!0-9]*) PID='' ;; esac; "
            "if [ -n \"$PID\" ] && kill -0 \"$PID\" 2>/dev/null; then "
            "kill -TERM \"$PID\" >/dev/null 2>&1 || true; "
            "_w=0; while [ \"$_w\" -lt 100 ]; do kill -0 \"$PID\" 2>/dev/null || break; sleep 0.1; _w=$((_w + 1)); done; "
            "if kill -0 \"$PID\" 2>/dev/null; then kill -KILL \"$PID\" >/dev/null 2>&1 || true; fi; "
            "fi; fi; "
            "rm -f /run/rexp-preempt/control.sock /run/rexp-preempt/gate.sock /run/rexp-preempt/rexp-preemptd.pid "
            "/etc/enroot/mounts.d/50-rexp-task-prolog.fstab; "
            "mkdir -p /usr/local/lib/rexp; "
            "for hook in prolog epilog task_prolog; do "
            "printf '#!/bin/sh\\nexit 0\\n' > \"/usr/local/lib/rexp/${hook}.sh\" && "
            "chmod 0755 \"/usr/local/lib/rexp/${hook}.sh\"; "
            "done"
        )
        try:
            res = self._cmd_runner([*self._ssh_base_argv(node_name), clean_cmd], timeout_s=timeout_s)
            if res.returncode == 0:
                return True
            _LOG.warning(
                "Best-effort remote rexp-preemptd teardown on %s exited rc=%s: %s",
                node_name,
                res.returncode,
                res.stderr.strip() or res.stdout.strip(),
            )
            return False
        except Exception as exc:
            _LOG.warning("Best-effort remote rexp-preemptd teardown on %s failed: %s", node_name, exc)
            return False

    def _teardown_remote_slurmd(self, node_name: str, *, timeout_s: float = 15.0) -> bool:
        """Best-effort bounded-timeout idempotent remote slurmd stop & secret/config purge."""
        clean_cmd = (
            "pkill -x slurmd >/dev/null 2>&1 || true; "
            "rm -f /run/slurm/slurmd.pid /etc/slurm/slurm.key /etc/slurm/slurm.conf "
            "/etc/slurm/gres.conf /etc/slurm/cgroup.conf"
        )
        try:
            res = self._cmd_runner([*self._ssh_base_argv(node_name), clean_cmd], timeout_s=timeout_s)
            if res.returncode == 0:
                return True
            _LOG.warning(
                "Best-effort remote slurmd teardown on %s exited rc=%s: %s",
                node_name,
                res.returncode,
                res.stderr.strip() or res.stdout.strip(),
            )
            return False
        except Exception as exc:
            _LOG.warning("Best-effort remote slurmd teardown on %s failed: %s", node_name, exc)
            return False

    @staticmethod
    def _node_registered_in_slurm_conf(node_name: str, slurm_conf_text: str) -> bool:
        clean_node = str(node_name or "").strip()
        if not clean_node or not slurm_conf_text:
            return False
        return bool(re.search(rf"(?m)^\s*NodeName={re.escape(clean_node)}(?:\s|$)", _normalize_lf(slurm_conf_text)))

    def _drain_slurm_node(self, node_name: str, *, reason: str = "rexp_cloud_reconfigure") -> None:
        clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
        clean_reason = re.sub(r"[^A-Za-z0-9._:-]+", "_", str(reason or "rexp_cloud_reconfigure").strip()) or "rexp_cloud_reconfigure"
        argv = [
            self.scontrol_bin,
            "update",
            f"NodeName={clean_node}",
            "State=DRAIN",
            f"Reason={clean_reason}",
        ]
        if self.use_sudo:
            argv = [self.sudo_bin, "-n", *argv]
        res = self._cmd_runner(argv, timeout_s=20.0)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to drain Slurm node {clean_node} before reconfigure "
                f"(rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )

    def _resume_slurm_node(self, node_name: str) -> None:
        clean_node = sanitize_cloud_node_name("cloud", node_name, custom_name=node_name)
        argv = [
            self.scontrol_bin,
            "update",
            f"NodeName={clean_node}",
            "State=RESUME",
        ]
        if self.use_sudo:
            argv = [self.sudo_bin, "-n", *argv]
        try:
            res = self._cmd_runner(argv, timeout_s=20.0)
            if res.returncode != 0:
                _LOG.warning(
                    "Best-effort scontrol RESUME for %s exited rc=%s: %s",
                    clean_node,
                    res.returncode,
                    res.stderr.strip() or res.stdout.strip(),
                )
        except Exception as exc:
            _LOG.warning("Best-effort scontrol RESUME for %s failed: %s", clean_node, exc)

    def _reload_slurmctld(self) -> None:
        argv = [self.scontrol_bin, "reconfigure"]
        if self.use_sudo:
            argv = [self.sudo_bin, "-n", *argv]
        res = self._cmd_runner(argv, timeout_s=20.0)
        if res.returncode != 0:
            raise RuntimeError(
                f"scontrol reconfigure failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        host = self._get_plugin_host()
        if host is not None and "slurm-nodes" in host.providers and host.providers["slurm-nodes"].get("enabled"):
            try:
                host.reload_provider("slurm-nodes")
            except Exception as exc:
                _LOG.warning("Failed to refresh slurm-nodes provider: %s", exc)

    def _ssh_base_argv(self, node_name: str, *, connect_timeout_s: int = 15) -> list[str]:
        return [
            self.ssh_bin,
            "-F",
            str(self.ssh_config_path),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(5, int(connect_timeout_s))}",
            node_name,
        ]

    def _find_compat_libs_tarball(self) -> Path | None:
        if self.deb_bundle_path is None:
            return None
        base_dir = self.deb_bundle_path if self.deb_bundle_path.is_dir() else self.deb_bundle_path.parent
        candidate = base_dir / "slurm-compat-libs.tar.gz"
        return candidate if candidate.is_file() else None

    def _ensure_remote_slurmd(self, node_name: str, *, connect_timeout_s: int = 15) -> None:
        ssh_timeout_s = max(30.0, float(connect_timeout_s) + 20.0)
        check = self._cmd_runner(
            [
                *self._ssh_base_argv(node_name, connect_timeout_s=connect_timeout_s),
                "test -x /usr/sbin/slurmd && /usr/sbin/slurmd -V >/dev/null 2>&1 && echo INSTALLED || echo MISSING",
            ],
            timeout_s=ssh_timeout_s,
        )
        if check.returncode != 0:
            raise RuntimeError(
                f"SSH connectivity check failed for {node_name}: {check.stderr.strip() or check.stdout.strip()}"
            )
        if "INSTALLED" in check.stdout:
            return
        if self.deb_bundle_path is None or not self.deb_bundle_path.exists():
            raise RuntimeError(
                f"/usr/sbin/slurmd is missing on {node_name} and debBundlePath is not configured or missing"
            )
        mk = self._cmd_runner(
            [
                *self._ssh_base_argv(node_name, connect_timeout_s=connect_timeout_s),
                "d=$(mktemp -d -t rexp-slurm-debs.XXXXXX) && chmod 0700 \"$d\" && printf '%s\\n' \"$d\"",
            ],
            timeout_s=ssh_timeout_s,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed to create remote deb staging dir on {node_name}: {mk.stderr.strip()}")
        raw_lines = [ln.strip() for ln in (mk.stdout or "").splitlines() if ln.strip()]
        remote_deb_dir = raw_lines[-1] if raw_lines else ""
        if (
            not remote_deb_dir
            or ".." in remote_deb_dir.split("/")
            or remote_deb_dir in ("/", "/tmp", "/var/tmp")
            or not _REMOTE_TEMP_DIR_RE.fullmatch(remote_deb_dir)
        ):
            raise RuntimeError(f"Invalid remote mktemp deb staging dir on {node_name}: {remote_deb_dir!r}")
        q_deb_dir = shlex.quote(remote_deb_dir)
        scp_opts = [
            self.scp_bin,
            "-F",
            str(self.ssh_config_path),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(15, int(connect_timeout_s))}",
            "--",
        ]
        compat_tar = self._find_compat_libs_tarball()
        compat_install_snip = (
            "if [ -f slurm-compat-libs.tar.gz ]; then "
            "mkdir -p _compat /usr/local/lib/rexp-slurm-compat && "
            "tar -xzf slurm-compat-libs.tar.gz -C _compat && "
            "for f in _compat/*.so*; do [ -f \"$f\" ] || continue; bn=$(basename \"$f\"); "
            "if [ ! -e \"/usr/lib/x86_64-linux-gnu/$bn\" ] && [ ! -e \"/lib/x86_64-linux-gnu/$bn\" ]; then "
            "install -m 0644 \"$f\" \"/usr/local/lib/rexp-slurm-compat/$bn\"; fi; done && "
            "echo /usr/local/lib/rexp-slurm-compat > /etc/ld.so.conf.d/rexp-slurm-compat.conf && ldconfig; "
            "fi"
        )
        dpkg_fallback_snip = (
            "((dpkg -i *.deb || "
            "(DEBIAN_FRONTEND=noninteractive apt-get update && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -f -y)) && "
            "test -x /usr/sbin/slurmd && /usr/sbin/slurmd -V >/dev/null 2>&1) || "
            "(DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmunge2 libyaml-0-2 libmariadb3 libdbus-1-3 libhttp-parser2.9 libjson-c5 2>/dev/null || true; "
            "(dpkg --force-depends -i slurm-smd_*.deb slurm-smd-client_*.deb slurm-smd-slurmd_*.deb 2>/dev/null || dpkg --force-depends -i *.deb) && "
            "(ldconfig 2>/dev/null || true))"
        )
        if self.deb_bundle_path.is_dir():
            deb_files = sorted(str(p) for p in self.deb_bundle_path.glob("*.deb"))
            if not deb_files:
                raise RuntimeError(f"No .deb packages found in debBundlePath: {self.deb_bundle_path}")
            upload_files = list(deb_files)
            if compat_tar is not None:
                upload_files.append(str(compat_tar))
            scp_argv = [*scp_opts, *upload_files, f"{node_name}:{remote_deb_dir}/"]
            dir_dpkg_snip = (
                f"((dpkg -i {q_deb_dir}/*.deb || "
                "(DEBIAN_FRONTEND=noninteractive apt-get update && "
                "DEBIAN_FRONTEND=noninteractive apt-get install -f -y)) && "
                "test -x /usr/sbin/slurmd && /usr/sbin/slurmd -V >/dev/null 2>&1) || "
                "(DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmunge2 libyaml-0-2 libmariadb3 libdbus-1-3 libhttp-parser2.9 libjson-c5 2>/dev/null || true; "
                f"(dpkg --force-depends -i {q_deb_dir}/slurm-smd_*.deb {q_deb_dir}/slurm-smd-client_*.deb {q_deb_dir}/slurm-smd-slurmd_*.deb 2>/dev/null || dpkg --force-depends -i {q_deb_dir}/*.deb) && "
                "(ldconfig 2>/dev/null || true))"
            )
            install_cmd = (
                f"(cd {q_deb_dir} && ({compat_install_snip}) && ({dir_dpkg_snip})); "
                f'rc=$?; rm -rf {q_deb_dir}; [ "$rc" -eq 0 ] && test -x /usr/sbin/slurmd && /usr/sbin/slurmd -V >/dev/null 2>&1'
            )
        else:
            if compat_tar is not None:
                bundle_name = shlex.quote(self.deb_bundle_path.name)
                scp_argv = [*scp_opts, str(self.deb_bundle_path), str(compat_tar), f"{node_name}:{remote_deb_dir}/"]
                unpack_snip = f"(tar -xf {bundle_name} 2>/dev/null || mv {bundle_name} bundle.deb)"
            else:
                scp_argv = [*scp_opts, str(self.deb_bundle_path), f"{node_name}:{remote_deb_dir}/bundle"]
                unpack_snip = "(tar -xf bundle 2>/dev/null || mv bundle bundle.deb)"
            install_cmd = (
                f"(cd {q_deb_dir} && {unpack_snip} && ({compat_install_snip}) && ({dpkg_fallback_snip})); "
                f'rc=$?; rm -rf {q_deb_dir}; [ "$rc" -eq 0 ] && test -x /usr/sbin/slurmd && /usr/sbin/slurmd -V >/dev/null 2>&1'
            )
        scp_res = self._cmd_runner(scp_argv, timeout_s=180.0)
        if scp_res.returncode != 0:
            try:
                self._cmd_runner(
                    [*self._ssh_base_argv(node_name, connect_timeout_s=connect_timeout_s), f"rm -rf {q_deb_dir}"],
                    timeout_s=15.0,
                )
            except Exception:
                pass
            raise RuntimeError(f"Failed to upload Slurm deb bundle to {node_name}: {scp_res.stderr.strip()}")
        inst_res = self._cmd_runner(
            [*self._ssh_base_argv(node_name, connect_timeout_s=connect_timeout_s), install_cmd],
            timeout_s=300.0,
        )
        if inst_res.returncode != 0:
            raise RuntimeError(
                f"Failed to install Slurm debs on {node_name}: {inst_res.stderr.strip() or inst_res.stdout.strip()}"
            )

    def _update_persisted_tunnel_pid(self, key: tuple[str, str], new_pid: int | None) -> None:
        """Persist updated tunnel PID into SQLite after automatic SSH reconnect."""
        with self._db_lock:
            if self._closed:
                return
            try:
                self._conn.execute(
                    """
                    UPDATE cloud_slurm_attachments
                    SET tunnel_pid=?, updated_at_ms=?
                    WHERE provider=? AND instance_id=? AND status='attached'
                    """,
                    (new_pid, _now_ms(), key[0], key[1]),
                )
                self._conn.commit()
            except Exception as exc:
                _LOG.warning("Failed to persist updated tunnel PID %s for %s: %s", new_pid, key, exc)

    def _start_tunnel(
        self,
        tunnel_argv: Sequence[str],
        *,
        ready_host: str,
        ready_port: int,
        attachment_key: tuple[str, str] | None = None,
        ready_timeout_s: float | None = None,
    ) -> Any:
        eff_ready_timeout_s = (
            max(1.0, float(ready_timeout_s)) if ready_timeout_s is not None else self.tunnel_ready_timeout_s
        )
        if self._custom_tunnel_starter is None:
            pid_cb = (
                (lambda new_pid, k=attachment_key: self._update_persisted_tunnel_pid(k, new_pid))
                if attachment_key is not None
                else None
            )
            handle = SshTunnelHandle(
                tunnel_argv,
                ready_host=ready_host,
                ready_port=ready_port,
                ready_timeout_s=eff_ready_timeout_s,
                ready_prober=self._tunnel_ready_prober,
                on_pid_change=pid_cb,
            )
            if handle.start_error or not handle.is_ready:
                err_msg = handle.start_error or f"SSH tunnel {ready_host}:{ready_port} did not become ready"
                handle.stop()
                raise RuntimeError(f"Failed to start SSH tunnel: {err_msg}")
            return handle

        handle = self._custom_tunnel_starter(tunnel_argv)
        if getattr(handle, "start_error", None):
            try:
                handle.stop()
            except Exception:
                pass
            raise RuntimeError(f"Failed to start SSH tunnel: {handle.start_error}")
        if hasattr(handle, "is_ready") and not handle.is_ready:
            try:
                handle.stop()
            except Exception:
                pass
            raise RuntimeError(f"Failed to start SSH tunnel: tunnel handle reported is_ready=False")

        if self._explicit_tunnel_ready_prober is not None:
            deadline = time.monotonic() + eff_ready_timeout_s
            ready = False
            while time.monotonic() < deadline and not self._stop_event.is_set():
                if getattr(handle, "start_error", None):
                    break
                if hasattr(handle, "is_alive") and not handle.is_alive:
                    break
                remaining = max(0.05, deadline - time.monotonic())
                try:
                    if self._explicit_tunnel_ready_prober(ready_host, ready_port, min(0.5, remaining)):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(min(0.05, max(0.01, deadline - time.monotonic())))
            if not ready:
                err_detail = getattr(handle, "start_error", None) or getattr(handle, "stderr_tail", "")
                try:
                    handle.stop()
                except Exception:
                    pass
                msg = f"SSH tunnel {ready_host}:{ready_port} did not become ready within {eff_ready_timeout_s:.1f}s"
                if err_detail:
                    msg = f"{msg}: {err_detail}"
                raise RuntimeError(msg)
        return handle

    def _stop_tunnel_for(
        self,
        key: tuple[str, str],
        persisted_pid: int | None = None,
        *,
        expected_node_name: str = "",
        wait_timeout_s: float = 2.0,
    ) -> bool:
        with self._tunnels_lock:
            handle = self._tunnels.pop(key, None)
        if handle is not None:
            try:
                handle.stop()
            except Exception as exc:
                _LOG.warning("Error stopping tunnel handle for %s: %s", key, exc)
            return True
        if persisted_pid is not None and isinstance(persisted_pid, int) and not isinstance(persisted_pid, bool) and persisted_pid > 1:
            can_verify_proc = sys.platform.startswith("linux") or self._proc_root != Path("/proc")
            if not can_verify_proc:
                _LOG.info(
                    "Skipping SIGTERM for unverified persisted tunnel PID %s (%s) on non-Linux platform",
                    persisted_pid,
                    expected_node_name or key,
                )
                return False
            if not _verify_linux_tunnel_pid(persisted_pid, expected_node_name, proc_root=self._proc_root):
                _LOG.warning(
                    "Refusing to kill persisted PID %s for %s: /proc/%s/cmdline does not match ssh + %r",
                    persisted_pid,
                    key,
                    persisted_pid,
                    expected_node_name,
                )
                return False
            try:
                os.kill(persisted_pid, signal.SIGTERM)
            except OSError:
                return False
            deadline = time.monotonic() + max(0.1, float(wait_timeout_s))
            while time.monotonic() < deadline:
                if not _pid_is_alive(persisted_pid, proc_root=self._proc_root):
                    return True
                time.sleep(0.05)
            # Still alive after SIGTERM grace -> re-verify /proc/<pid>/cmdline before escalating to SIGKILL
            if _verify_linux_tunnel_pid(persisted_pid, expected_node_name, proc_root=self._proc_root):
                kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
                try:
                    os.kill(persisted_pid, kill_sig)
                except OSError:
                    pass
                kill_deadline = time.monotonic() + 0.5
                while time.monotonic() < kill_deadline and _pid_is_alive(persisted_pid, proc_root=self._proc_root):
                    time.sleep(0.05)
            return True
        return False

    def _wait_port_free(self, bind_ip: str, port: int, *, timeout_s: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline:
            if self._port_prober(bind_ip or "127.0.0.1", port):
                return True
            time.sleep(0.05)
        return self._port_prober(bind_ip or "127.0.0.1", port)

    def _save_attachment_row(
        self,
        *,
        provider: str,
        instance_id: str,
        node_name: str,
        partition: str,
        local_port: int,
        ssh_host: str,
        ssh_port: int,
        ssh_user: str,
        jump_host: str,
        gpu_type: str,
        gpu_count: int,
        status: str,
        tunnel_pid: int | None,
        attached_at_ms: int | None,
        last_error: str,
        created_by: str,
        external_tunnel: bool = False,
        preemption_enabled: bool = False,
    ) -> dict[str, Any]:
        now = _now_ms()
        with self._db_lock:
            self._require_open_db_locked()
            self._conn.execute(
                """
                INSERT INTO cloud_slurm_attachments (
                    provider, instance_id, node_name, partition, local_port,
                    ssh_host, ssh_port, jump_host, gpu_type, gpu_count,
                    status, tunnel_pid, attached_at_ms, updated_at_ms,
                    last_error, created_by, ssh_user, external_tunnel, preemption_enabled
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, instance_id) DO UPDATE SET
                    node_name=excluded.node_name,
                    partition=excluded.partition,
                    local_port=excluded.local_port,
                    ssh_host=excluded.ssh_host,
                    ssh_port=excluded.ssh_port,
                    jump_host=excluded.jump_host,
                    gpu_type=excluded.gpu_type,
                    gpu_count=excluded.gpu_count,
                    status=excluded.status,
                    tunnel_pid=excluded.tunnel_pid,
                    attached_at_ms=COALESCE(excluded.attached_at_ms, cloud_slurm_attachments.attached_at_ms),
                    updated_at_ms=excluded.updated_at_ms,
                    last_error=excluded.last_error,
                    created_by=excluded.created_by,
                    ssh_user=excluded.ssh_user,
                    external_tunnel=excluded.external_tunnel,
                    preemption_enabled=excluded.preemption_enabled
                """,
                (
                    provider,
                    instance_id,
                    node_name,
                    partition,
                    int(local_port),
                    ssh_host,
                    int(ssh_port),
                    jump_host,
                    gpu_type,
                    int(gpu_count),
                    status,
                    tunnel_pid,
                    attached_at_ms,
                    now,
                    last_error,
                    created_by,
                    ssh_user,
                    1 if external_tunnel else 0,
                    1 if preemption_enabled else 0,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM cloud_slurm_attachments WHERE provider=? AND instance_id=?",
                (provider, instance_id),
            ).fetchone()
        return self._serialize_row(row)

    def _should_include_user_ssh_config(self) -> bool:
        """Return False if `ssh_config_path` IS `~/.ssh/config` or is already `Include`d by `~/.ssh/config`."""
        user_cfg = self._user_ssh_config_path if self._user_ssh_config_path is not None else (Path.home() / ".ssh" / "config")
        try:
            target_resolved = self.ssh_config_path.resolve()
            user_resolved = user_cfg.resolve()
            if target_resolved == user_resolved:
                return False
        except OSError:
            return True

        try:
            if not user_cfg.is_file():
                return True
            raw = user_cfg.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True

        ssh_dir = user_cfg.parent
        target_str = str(target_resolved)
        target_posix = target_resolved.as_posix()
        for line in _normalize_lf(raw).splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            m = re.match(r"(?i)^Include\s+(.+)$", stripped)
            if not m:
                continue
            try:
                patterns = shlex.split(m.group(1))
            except ValueError:
                patterns = m.group(1).split()
            for raw_pat in patterns:
                expanded = Path(raw_pat).expanduser()
                if not expanded.is_absolute():
                    expanded = ssh_dir / expanded
                try:
                    if expanded.resolve() == target_resolved:
                        return False
                except OSError:
                    pass
                pat_str = str(expanded)
                pat_posix = expanded.as_posix()
                if fnmatch.fnmatch(target_str, pat_str) or fnmatch.fnmatch(target_posix, pat_posix):
                    return False
        return True

    def adopt(
        self,
        *,
        provider: str,
        instance_id: str,
        node_name: str,
        local_port: int,
        partition: str | None = None,
        ssh_host: str = "",
        ssh_port: int = 22,
        ssh_user: str = "root",
        jump_host: str = "",
        gpu_name: str = "",
        gpu_type: str | None = None,
        gpu_count: int = 0,
        tunnel_pid: int | None = None,
        external_tunnel: bool = True,
        preemption_enabled: bool = False,
        region: str = "",
        created_by: str = "admin",
    ) -> dict[str, Any]:
        """Zero-disruption adoption of an already-running cloud Slurm node (never kills slurmd or tunnels)."""
        clean_provider = self._validate_provider(provider)
        clean_inst_id = validate_cloud_instance_id(instance_id)
        clean_node = sanitize_cloud_node_name(clean_provider, clean_inst_id, custom_name=node_name)
        clean_part = validate_slurm_ident(partition or self.partition, label="partition")
        clean_local_port = parse_strict_int(local_port, "localPort")
        if not (1 <= clean_local_port <= 65535):
            raise ValueError(f"localPort out of range (1..65535): {clean_local_port}")
        clean_ssh_host = validate_ssh_host(ssh_host, "sshHost") if str(ssh_host or "").strip() else ""
        clean_ssh_port = parse_strict_int(ssh_port, "sshPort", default=22)
        if not (1 <= clean_ssh_port <= 65535):
            raise ValueError(f"SSH port out of range (1..65535): {clean_ssh_port}")
        clean_ssh_user = validate_ssh_user(ssh_user or "root", "sshUser")
        raw_jump = str(jump_host or "").strip()
        if not raw_jump and self.force_jump_host:
            raw_jump = self.jump_host
        clean_jump = validate_ssh_jump_host(raw_jump, "jumpHost") if raw_jump else ""
        if self.force_jump_host and not clean_jump:
            raise ValueError("forceJumpHost=True requires a non-empty jumpHost")
        clean_gpu_count = parse_strict_int(gpu_count, "gpuCount", default=0)
        if clean_gpu_count < 0 or clean_gpu_count > 64:
            raise ValueError(f"gpuCount must be between 0 and 64, got {clean_gpu_count}")
        if gpu_type is not None and str(gpu_type).strip() != "":
            clean_gpu_type = validate_slurm_gpu_type(gpu_type)
        elif clean_gpu_count > 0 and str(gpu_name or "").strip():
            clean_gpu_type = infer_slurm_gpu_type(gpu_name)
        else:
            clean_gpu_type = ""
        clean_pid: int | None = None
        if tunnel_pid is not None:
            clean_pid = parse_strict_int(tunnel_pid, "tunnelPid")
            if clean_pid <= 1:
                raise ValueError(f"tunnelPid must be > 1, got {clean_pid}")

        with self._op_lock:
            self._enter_op_depth()
            try:
                if self._stopping or self._closed:
                    raise RuntimeError("CloudSlurmManager is stopping or closed")
                with self._db_lock:
                    self._require_open_db_locked()
                    conflict = self._conn.execute(
                        """
                        SELECT provider, instance_id FROM cloud_slurm_attachments
                        WHERE node_name=? AND status IN ('attached', 'attaching')
                          AND NOT (provider=? AND instance_id=?)
                        """,
                        (clean_node, clean_provider, clean_inst_id),
                    ).fetchone()
                    if conflict is not None:
                        raise ValueError(
                            f"Node name {clean_node!r} is already attached to {conflict['provider']}/{conflict['instance_id']}"
                        )

                now = _now_ms()
                record = self._save_attachment_row(
                    provider=clean_provider,
                    instance_id=clean_inst_id,
                    node_name=clean_node,
                    partition=clean_part,
                    local_port=clean_local_port,
                    ssh_host=clean_ssh_host,
                    ssh_port=clean_ssh_port,
                    ssh_user=clean_ssh_user,
                    jump_host=clean_jump,
                    gpu_type=clean_gpu_type,
                    gpu_count=clean_gpu_count,
                    status="attached",
                    tunnel_pid=clean_pid,
                    attached_at_ms=now,
                    last_error="",
                    created_by=str(created_by or "admin"),
                    external_tunnel=bool(external_tunnel),
                    preemption_enabled=bool(preemption_enabled and clean_gpu_count > 0),
                )
                use_cfg_alias = self._ssh_config_has_host(clean_node)
                node_desc, host_entry = self._build_cloud_node_descriptors(
                    provider=clean_provider,
                    instance_id=clean_inst_id,
                    node_name=clean_node,
                    partition=clean_part,
                    gpu_type=clean_gpu_type,
                    gpu_count=clean_gpu_count,
                    ssh_host=clean_ssh_host,
                    ssh_port=clean_ssh_port,
                    ssh_user=clean_ssh_user,
                    jump_host=clean_jump,
                    region=region,
                    use_ssh_config_alias=use_cfg_alias,
                    preemption_enabled=bool(preemption_enabled and clean_gpu_count > 0),
                )
                # Preserve any already-registered node in TelemetryStore without disrupting live streams,
                # or register it when absent so adopted nodes always appear on the Hub dashboard.
                store = self._get_telemetry_store()
                if store is None or not hasattr(store, "get_node") or store.get_node(clean_node) is None:
                    self._register_cloud_node_telemetry(node_desc, host_entry, update_hub_config=False)
                if clean_provider == "colab":
                    self._acquire_colab_slurm_lease(clean_inst_id, created_by=str(created_by or "admin"))
                with self._auto_attach_lock:
                    self._auto_attach_failures.pop((clean_provider, clean_inst_id), None)
                return {
                    "ok": True,
                    "adopted": True,
                    "attachment": record,
                }
            finally:
                self._exit_op_depth()

    def attach(
        self,
        *,
        provider: str,
        instance_id: str,
        ssh_host: str = "",
        ssh_port: int = 22,
        ssh_user: str = "root",
        node_name: str | None = None,
        partition: str | None = None,
        gpu_name: str = "",
        gpu_type: str | None = None,
        gpu_count: int = 0,
        jump_host: str | None = None,
        ssh_key: str | None = None,
        region: str = "",
        created_by: str = "admin",
        force_jump_host: bool | None = None,
        force: bool = False,
        skip_if_active: bool = False,
        enable_preemption: bool | None = None,
        transport: SshTransportSpec | None = None,
    ) -> dict[str, Any]:
        """Provision container Slurm 26.11 with verify-before-cutover & declarative rollback."""
        clean_provider = self._validate_provider(provider)
        clean_inst_id = validate_cloud_instance_id(instance_id)
        clean_node = sanitize_cloud_node_name(clean_provider, clean_inst_id, custom_name=node_name)
        clean_part = validate_slurm_ident(partition or self.partition, label="partition")

        eff_transport: SshTransportSpec | None = transport
        eff_proxy_key = str(ssh_key if ssh_key is not None else self.ssh_key or "").strip()
        if eff_transport is None and (
            clean_provider == "colab" or not str(ssh_host or "").strip()
        ):
            prov_plugin = self._get_cloud_provider_plugin(clean_provider)
            if prov_plugin is not None and hasattr(prov_plugin, "build_ssh_proxy_spec"):
                if not str(ssh_host or "").strip() or str(ssh_host).strip() == "colab-session":
                    try:
                        pspec = (
                            prov_plugin.build_ssh_proxy_spec(clean_inst_id, ssh_key=eff_proxy_key)
                            if eff_proxy_key
                            else prov_plugin.build_ssh_proxy_spec(clean_inst_id)
                        )
                    except TypeError:
                        pspec = prov_plugin.build_ssh_proxy_spec(clean_inst_id)
                    eff_transport = ProxyCommandTransport(
                        proxy_argv=tuple(pspec["proxyArgv"]),
                        env=dict(pspec.get("env") or {}),
                        hostname=str(pspec.get("hostname") or "colab-session"),
                        port=parse_strict_int(pspec.get("port"), "sshPort", default=22),
                        user=str(ssh_user or pspec.get("user") or "root"),
                        ssh_key=eff_proxy_key,
                    )

        clean_gpu_count = parse_strict_int(gpu_count, "gpuCount", default=0)
        if clean_gpu_count < 0 or clean_gpu_count > 64:
            raise ValueError(f"gpuCount must be between 0 and 64, got {clean_gpu_count}")
        if enable_preemption is None:
            eff_enable_preemption = bool(self.enable_preemption)
        else:
            eff_enable_preemption = parse_strict_bool(enable_preemption, "enablePreemption")
        eff_preemption_active = bool(eff_enable_preemption and clean_gpu_count > 0)
        if gpu_type is not None and str(gpu_type).strip() != "":
            clean_gpu_type = validate_slurm_gpu_type(gpu_type)
        elif clean_gpu_count > 0:
            clean_gpu_type = infer_slurm_gpu_type(gpu_name)
        else:
            clean_gpu_type = ""

        clean_ctrl_host = validate_controller_host(self.controller_host)
        clean_ctrl_ip = validate_controller_ip(self.controller_ip)

        raw_key = str(ssh_key if ssh_key is not None else self.ssh_key or "").strip()
        clean_ssh_key = validate_ssh_identity_path(raw_key, "sshKey") if raw_key else ""

        if isinstance(eff_transport, ProxyCommandTransport):
            clean_ssh_host = validate_ssh_host(eff_transport.hostname or "colab-session", "sshHost")
            clean_ssh_port = parse_strict_int(eff_transport.port, "sshPort", default=22)
            if not (1 <= clean_ssh_port <= 65535):
                raise ValueError(f"SSH port out of range (1..65535): {clean_ssh_port}")
            clean_ssh_user = validate_ssh_user(eff_transport.user or ssh_user or "root", "sshUser")
            if eff_transport.ssh_key and not clean_ssh_key:
                clean_ssh_key = validate_ssh_identity_path(str(eff_transport.ssh_key).strip(), "sshKey")
            # ProxyCommandTransport connects through its own proxy binary (e.g. colab-cli), NEVER TCP probe!
            effective_jump = ""
        elif isinstance(eff_transport, DirectTcpTransport):
            clean_ssh_host = validate_ssh_host(eff_transport.host, "sshHost")
            clean_ssh_port = parse_strict_int(eff_transport.port, "sshPort", default=22)
            if not (1 <= clean_ssh_port <= 65535):
                raise ValueError(f"SSH port out of range (1..65535): {clean_ssh_port}")
            clean_ssh_user = validate_ssh_user(eff_transport.user or "root", "sshUser")
            if eff_transport.ssh_key and not clean_ssh_key:
                clean_ssh_key = validate_ssh_identity_path(str(eff_transport.ssh_key).strip(), "sshKey")
            effective_jump = ""
        elif isinstance(eff_transport, JumpHostTransport):
            clean_ssh_host = validate_ssh_host(eff_transport.host, "sshHost")
            clean_ssh_port = parse_strict_int(eff_transport.port, "sshPort", default=22)
            if not (1 <= clean_ssh_port <= 65535):
                raise ValueError(f"SSH port out of range (1..65535): {clean_ssh_port}")
            clean_ssh_user = validate_ssh_user(eff_transport.user or "root", "sshUser")
            if eff_transport.ssh_key and not clean_ssh_key:
                clean_ssh_key = validate_ssh_identity_path(str(eff_transport.ssh_key).strip(), "sshKey")
            effective_jump = validate_ssh_jump_host(str(eff_transport.jump_host or "").strip(), "jumpHost")
        else:
            clean_ssh_host = validate_ssh_host(ssh_host, "sshHost")
            clean_ssh_port = parse_strict_int(ssh_port, "sshPort", default=22)
            if not (1 <= clean_ssh_port <= 65535):
                raise ValueError(f"SSH port out of range (1..65535): {clean_ssh_port}")
            clean_ssh_user = validate_ssh_user(ssh_user or "root", "sshUser")

            raw_jump = str(jump_host if jump_host is not None else self.jump_host or "").strip()
            if not raw_jump and self.force_jump_host:
                raw_jump = self.jump_host
            candidate_jump = validate_ssh_jump_host(raw_jump, "jumpHost") if raw_jump else ""
            eff_force_jump = bool(self.force_jump_host) if force_jump_host is None else bool(self.force_jump_host or force_jump_host)
            if eff_force_jump and not candidate_jump:
                raise ValueError("forceJumpHost=True requires a non-empty jumpHost")
            if candidate_jump:
                if eff_force_jump:
                    effective_jump = candidate_jump
                else:
                    effective_jump = "" if self._tcp_prober(clean_ssh_host, clean_ssh_port, 3.0) else candidate_jump
            else:
                effective_jump = ""

        with self._op_lock:
            self._enter_op_depth()
            try:
                if self._stopping or self._closed:
                    raise RuntimeError("CloudSlurmManager is stopping or closed")
                key = (clean_provider, clean_inst_id)
                with self._db_lock:
                    self._require_open_db_locked()
                    conflict = self._conn.execute(
                        """
                        SELECT provider, instance_id FROM cloud_slurm_attachments
                        WHERE node_name=? AND status IN ('attached', 'attaching')
                          AND NOT (provider=? AND instance_id=?)
                        """,
                        (clean_node, clean_provider, clean_inst_id),
                    ).fetchone()
                    if conflict is not None:
                        raise ValueError(
                            f"Node name {clean_node!r} is already attached to {conflict['provider']}/{conflict['instance_id']}"
                        )
                    existing_row = self._conn.execute(
                        "SELECT * FROM cloud_slurm_attachments WHERE provider=? AND instance_id=?",
                        (clean_provider, clean_inst_id),
                    ).fetchone()

                had_active_existing = (
                    existing_row is not None and existing_row["status"] in _ACTIVE_ATTACHMENT_STATUSES
                )
                if skip_if_active and had_active_existing:
                    return {
                        "ok": True,
                        "skipped": True,
                        "reason": "already_active",
                        "attachment": self._serialize_row(existing_row),
                    }

                # Guard against disrupting active running Slurm jobs BEFORE touching anything
                if had_active_existing:
                    old_node = str(existing_row["node_name"])
                    old_part = str(existing_row["partition"])
                    self._ensure_no_active_jobs(old_node, force=force)
                    if clean_node != old_node:
                        self._ensure_no_active_jobs(clean_node, force=force)
                else:
                    old_node = ""
                    old_part = ""
                    self._ensure_no_active_jobs(clean_node, force=force)

                # ----------------------------------------------------------
                # Phase A: Verify-before-cutover (zero disruption to any live tunnel/slurm.conf!)
                # ----------------------------------------------------------
                preflight_tx = _AttachTransaction(f"preflight:{clean_provider}/{clean_inst_id}:{clean_node}")
                orig_ssh_exists, orig_ssh_text = self._read_text_file_if_exists(self.ssh_config_path)
                orig_wrapper_path = self._proxy_wrapper_path(clean_node)
                orig_wrapper_exists = orig_wrapper_path.is_file()
                orig_wrapper_bytes = orig_wrapper_path.read_bytes() if orig_wrapper_exists else b""
                drained_nodes: list[str] = []
                try:
                    # A1. Read Hub slurm.key & slurm.conf/gres.conf fail-closed + align ClusterName
                    slurm_key_b64 = self._read_slurm_key_b64()
                    _hub_slurm_exists, hub_slurm_text = self._read_text_file_if_exists(
                        self.slurm_conf_path, allow_sudo=True
                    )
                    _hub_gres_exists, _hub_gres_text = self._read_text_file_if_exists(
                        self.gres_conf_path, allow_sudo=True
                    )
                    effective_cluster_name = self._resolve_effective_cluster_name(hub_slurm_text)

                    # Fail-closed preemption artifact preflight BEFORE draining or touching the remote container!
                    preempt_hooks_dir: Path | None = None
                    if eff_preemption_active:
                        preempt_hooks_dir = self._resolve_preempt_hooks_dir()
                        _validate_preempt_bundle_inputs(
                            cuda_checkpoint_path=self.preempt_cuda_checkpoint_path,
                            gate_lib_path=self.preempt_gate_lib_path,
                            hooks_dir=preempt_hooks_dir,
                        )

                    # P1-2: Drain any already-registered node BEFORE remote SSH/scp/install so
                    # no new Slurm job can be dispatched onto it during the preflight/install window!
                    nodes_to_drain: list[str] = []
                    if had_active_existing and old_node:
                        nodes_to_drain.append(old_node)
                    if (
                        (had_active_existing or self._node_registered_in_slurm_conf(clean_node, hub_slurm_text))
                        and clean_node not in nodes_to_drain
                    ):
                        nodes_to_drain.append(clean_node)
                    for dn in nodes_to_drain:
                        self._drain_slurm_node(dn, reason="rexp_cloud_reconfigure")
                        drained_nodes.append(dn)
                        preflight_tx.register_undo(
                            f"resume_drained:{dn}",
                            lambda target_n=dn: self._resume_slurm_node(target_n),
                        )

                    # A2. Write optional ProxyCommand wrapper + SSH Host stanza (with exact snapshot restore on preflight failure)
                    proxy_wrapper_path: Path | None = None
                    if isinstance(eff_transport, ProxyCommandTransport):
                        wrapper_dir_override = eff_transport.wrapper_dir or self._proxy_wrapper_dir()
                        proxy_wrapper_path = write_proxy_wrapper_script(
                            clean_node,
                            eff_transport,
                            wrapper_dir=wrapper_dir_override,
                        )
                        preflight_tx.register_undo(
                            "restore_proxy_wrapper",
                            lambda: self._restore_proxy_wrapper_snapshot(
                                clean_node, orig_wrapper_exists, orig_wrapper_bytes
                            ),
                        )
                    ssh_block = render_ssh_config_block(
                        node_name=clean_node,
                        ssh_host=clean_ssh_host,
                        ssh_port=clean_ssh_port,
                        ssh_user=clean_ssh_user,
                        ssh_key=clean_ssh_key,
                        jump_host=effective_jump,
                        include_user_ssh_config=self._should_include_user_ssh_config(),
                        transport=eff_transport,
                        proxy_wrapper_path=proxy_wrapper_path,
                    )
                    updated_ssh_cfg = upsert_managed_block(orig_ssh_text, clean_node, ssh_block, prefix="REXP_CLOUD")
                    self._write_text_file(self.ssh_config_path, updated_ssh_cfg, mode=0o600)
                    preflight_tx.register_undo(
                        "restore_ssh_config",
                        lambda: self._restore_ssh_config_snapshot(orig_ssh_exists, orig_ssh_text, clean_node),
                    )

                    # A3. Verify SSH reachability, ensure slurmd binary, and inspect container topology
                    is_proxy_transport = isinstance(eff_transport, ProxyCommandTransport)
                    ssh_connect_timeout = 45 if is_proxy_transport else 15
                    early_proxy_tunnel: Any = None
                    early_local_port: int | None = None
                    early_argv: list[str] = []
                    if (
                        is_proxy_transport
                        and self._custom_tunnel_starter is None
                        and not had_active_existing
                    ):
                        # Open ONE foreground ControlMaster SSH tunnel (ControlPersist=no) up front so
                        # single-session WebSocket backends (e.g. Google Colab HTTP 429 limit=1) multiplex
                        # all preflight/bootstrap/telemetry/log channels over this exact 1 WebSocket with
                        # zero background-fork pipe FD hangs and zero second connections!
                        early_local_port = self._allocate_free_port(preferred_port=None, exclude_key=key)
                        early_stage_host, early_stage_port = self._resolve_stage_tunnel_target(ensure_listener=True)
                        early_argv = build_ssh_tunnel_argv(
                            ssh_bin=self.ssh_bin,
                            ssh_config_path=self.ssh_config_path,
                            controller_ip=clean_ctrl_ip,
                            local_port=early_local_port,
                            node_name=clean_node,
                            slurmctld_port=self.slurmctld_port,
                            slurmd_port=self.slurmd_port,
                            hub_stage_forward_port=self.hub_stage_forward_port if early_stage_port > 0 else 0,
                            hub_local_host=early_stage_host or self.hub_local_host,
                            hub_local_port=early_stage_port,
                            control_master=True,
                        )
                        early_proxy_tunnel = self._start_tunnel(
                            early_argv,
                            ready_host=clean_ctrl_ip,
                            ready_port=early_local_port,
                            attachment_key=key,
                            ready_timeout_s=max(self.tunnel_ready_timeout_s, 45.0),
                        )
                        preflight_tx.register_undo(
                            "early_proxy_tunnel",
                            lambda h=early_proxy_tunnel, n=clean_node: (h.stop(), self._close_proxy_control_master(n)),
                        )
                        if proxy_wrapper_path is not None:
                            ctrl_sock = proxy_control_socket_path(proxy_wrapper_path, clean_node)
                            sock_deadline = time.monotonic() + 3.0
                            while not ctrl_sock.exists() and time.monotonic() < sock_deadline:
                                time.sleep(0.05)

                    self._ensure_remote_slurmd(clean_node, connect_timeout_s=ssh_connect_timeout)
                    topo_cmd = "/usr/sbin/slurmd -C"
                    if clean_gpu_count > 0 and not _is_dcu_gpu_type(clean_gpu_type) and clean_provider != "scnet":
                        topo_cmd = (
                            f"/usr/sbin/slurmd -C && printf '\\n{_GPU_DEV_MARKER}\\n' "
                            "&& (ls -1 /dev/nvidia[0-9]* 2>/dev/null || true) "
                            f"&& printf '\\n{_GPU_SMI_MARKER}\\n' "
                            "&& (PATH=\"/opt/bin:/usr/local/bin:$PATH\" nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader,nounits 2>/dev/null || true) "
                            f"&& printf '\\n{_GPU_PROC_MARKER}\\n' "
                            "&& (for f in /proc/driver/nvidia/gpus/*/information; do "
                            "[ -r \"$f\" ] || continue; "
                            "printf '===%s===\\n' \"$f\"; cat \"$f\" 2>/dev/null || true; "
                            "done)"
                        )
                    topo_res = self._cmd_runner(
                        [*self._ssh_base_argv(clean_node, connect_timeout_s=ssh_connect_timeout), topo_cmd],
                        timeout_s=45.0 if is_proxy_transport else 20.0,
                    )
                    if topo_res.returncode != 0:
                        raise RuntimeError(
                            f"/usr/sbin/slurmd -C failed on {clean_node}: "
                            f"{topo_res.stderr.strip() or topo_res.stdout.strip()}"
                        )
                    topology = parse_slurmd_c_topology(topo_res.stdout)
                    discovered_gpu_devices = parse_remote_gpu_devices(topo_res.stdout)
                    discovered_gpu_uuid_map = parse_remote_gpu_uuid_map(topo_res.stdout)
                    if (
                        clean_gpu_count > 0
                        and not _is_dcu_gpu_type(clean_gpu_type)
                        and clean_provider != "scnet"
                        and _GPU_DEV_MARKER in topo_res.stdout
                        and len(discovered_gpu_devices) < clean_gpu_count
                    ):
                        raise RuntimeError(
                            f"Container {clean_node} exposed {len(discovered_gpu_devices)} NVIDIA device(s) "
                            f"({discovered_gpu_devices}), fewer than requested gpu_count={clean_gpu_count}"
                        )

                    exec_users = self._collect_execution_users()
                    preempt_bootstrap_script = ""
                    if eff_preemption_active:
                        assert preempt_hooks_dir is not None
                        borrow_user = self._resolve_preempt_default_borrow_user(exec_users)
                        preempt_yaml_text = render_container_preempt_yaml(
                            node_name=clean_node,
                            gpu_count=clean_gpu_count,
                            device_files=discovered_gpu_devices or None,
                            uuid_minor_to_local=discovered_gpu_uuid_map or None,
                            default_borrow_user=borrow_user,
                            min_idle_s=self.preempt_min_idle_s,
                            mem_reserve_mib=self.preempt_mem_reserve_mib,
                        )
                        preempt_bundle_bytes = build_preempt_container_bundle(
                            cuda_checkpoint_path=self.preempt_cuda_checkpoint_path,
                            gate_lib_path=self.preempt_gate_lib_path,
                            hooks_dir=preempt_hooks_dir,
                            preempt_yaml_text=preempt_yaml_text,
                        )
                        preempt_bootstrap_script = render_remote_preempt_bootstrap_script(
                            bundle_b64=base64.b64encode(preempt_bundle_bytes).decode("ascii"),
                        )

                    # P1-2: Re-check active jobs right before cutover / stopping tunnel / restarting slurmd!
                    # If a job raced in before DRAIN took effect (or scheduler became unavailable),
                    # preflight_tx.rollback() resumes the drained node and preserves the live node untouched!
                    if had_active_existing or drained_nodes:
                        if old_node:
                            self._ensure_no_active_jobs(old_node, force=force)
                        if clean_node != old_node:
                            self._ensure_no_active_jobs(clean_node, force=force)
                except Exception as exc:
                    preflight_tx.rollback()
                    # If an active healthy attachment already existed, leave it 100% intact (zero disruption!).
                    # Otherwise record 'error' status cleanly with zero Hub artifacts left behind.
                    if not had_active_existing:
                        try:
                            err_port = (
                                int(existing_row["local_port"])
                                if existing_row is not None
                                else self.port_range[0]
                            )
                            self._save_attachment_row(
                                provider=clean_provider,
                                instance_id=clean_inst_id,
                                node_name=clean_node,
                                partition=clean_part,
                                local_port=err_port,
                                ssh_host=clean_ssh_host,
                                ssh_port=clean_ssh_port,
                                ssh_user=clean_ssh_user,
                                jump_host=effective_jump,
                                gpu_type=clean_gpu_type,
                                gpu_count=clean_gpu_count,
                                status="error",
                                tunnel_pid=None,
                                attached_at_ms=None,
                                last_error=str(exc),
                                created_by=str(created_by or "admin"),
                            )
                        except Exception:
                            pass
                    raise
                preflight_tx.commit()

                # ----------------------------------------------------------
                # Phase B: Cutover with declarative LIFO rollback (zero ghost guarantee)
                # ----------------------------------------------------------
                tx = _AttachTransaction(f"{clean_provider}/{clean_inst_id}:{clean_node}")
                local_port: int | None = None
                torn_down_existing = False
                try:
                    # Register base SSH + wrapper cleanup first (runs LAST in LIFO order, AFTER remote_slurmd teardown!)
                    tx.register_undo("ssh_config", lambda: self._remove_ssh_config_entry(clean_node))

                    # Allocate local_port BEFORE tearing down any existing live tunnel or Hub node artifacts!
                    if early_proxy_tunnel is not None and early_local_port is not None:
                        local_port = early_local_port
                        with self._tunnels_lock:
                            self._tunnels[key] = early_proxy_tunnel
                        tx.register_undo(
                            "ssh_tunnel",
                            lambda: self._stop_tunnel_for(key, expected_node_name=clean_node),
                        )
                    else:
                        preferred_port: int | None = int(existing_row["local_port"]) if had_active_existing else None
                        local_port = self._allocate_free_port(preferred_port=preferred_port, exclude_key=key)

                    if had_active_existing:
                        torn_down_existing = True
                        old_preempt_enabled = (
                            bool(existing_row["preemption_enabled"])
                            if "preemption_enabled" in existing_row.keys()
                            else False
                        )
                        if old_preempt_enabled and not eff_preemption_active:
                            self._teardown_remote_preemptd(old_node)
                        self._stop_tunnel_for(key, existing_row["tunnel_pid"], expected_node_name=old_node)
                        if is_proxy_transport and self._custom_tunnel_starter is None:
                            # Allow single-session WebSocket backends (e.g. Google Colab HTTP 429 limit=1)
                            # to release the closed ControlMaster session before opening the replacement tunnel.
                            time.sleep(2.5)
                        if preferred_port is not None and local_port == preferred_port:
                            self._wait_port_free(clean_ctrl_ip, preferred_port, timeout_s=2.0)
                        if old_node != clean_node:
                            _removed, slurm_touched = self._teardown_hub_node_artifacts(old_node, old_part)
                            if slurm_touched:
                                tx.slurm_reconfigure_needed = True
                        else:
                            # Re-attaching same node_name: guarantee zero ghost node remains in slurm.conf/gres.conf/Hub
                            # even if Phase B fails BEFORE Steps 5-8 execute!
                            if old_part != clean_part:
                                if self._remove_slurm_conf_entry(old_node, old_part):
                                    tx.slurm_reconfigure_needed = True
                            tx.register_undo(
                                "cutover_slurm_conf",
                                lambda: self._remove_slurm_conf_entry(clean_node, None),
                                touches_slurm=True,
                            )
                            tx.register_undo(
                                "cutover_gres_conf",
                                lambda: self._remove_gres_conf_entry(clean_node),
                                touches_slurm=True,
                            )
                            tx.register_undo(
                                "cutover_telemetry",
                                lambda: self._unregister_cloud_node_telemetry(clean_node),
                            )
                            tx.register_undo(
                                "cutover_bindings",
                                lambda: self._cleanup_bindings_for_node(clean_node),
                            )

                    if clean_provider == "colab":
                        lease_info = self._acquire_colab_slurm_lease(
                            clean_inst_id, created_by=str(created_by or "admin")
                        )
                        if lease_info is not None:
                            tx.register_undo(
                                "colab_slurm_lease",
                                lambda: self._release_colab_slurm_lease(clean_inst_id),
                            )

                    self._save_attachment_row(
                        provider=clean_provider,
                        instance_id=clean_inst_id,
                        node_name=clean_node,
                        partition=clean_part,
                        local_port=local_port,
                        ssh_host=clean_ssh_host,
                        ssh_port=clean_ssh_port,
                        ssh_user=clean_ssh_user,
                        jump_host=effective_jump,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        status="attaching",
                        tunnel_pid=None,
                        attached_at_ms=None,
                        last_error="",
                        created_by=str(created_by or "admin"),
                        external_tunnel=False,
                    )
                    # 3. Render container Slurm 26.11 configs & bootstrap remote slurmd -N <clean_node>
                    features = [clean_part, "cloud", clean_provider]
                    if clean_gpu_type:
                        features.append(clean_gpu_type)

                    container_cgroup_conf = render_container_cgroup_conf()
                    container_slurm_conf = render_container_slurm_conf(
                        node_name=clean_node,
                        controller_host=clean_ctrl_host,
                        topology=topology,
                        partition=clean_part,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        cluster_name=effective_cluster_name,
                        slurmctld_port=self.slurmctld_port,
                        slurmd_port=self.slurmd_port,
                        features=features,
                    )
                    container_gres_conf = render_container_gres_conf(
                        clean_node,
                        clean_gpu_type,
                        clean_gpu_count,
                        device_files=discovered_gpu_devices or None,
                    )
                    bootstrap_script = render_remote_bootstrap_script(
                        node_name=clean_node,
                        container_cgroup_conf=container_cgroup_conf,
                        container_slurm_conf=container_slurm_conf,
                        container_gres_conf=container_gres_conf,
                        sync_users=exec_users,
                        slurm_key_b64=slurm_key_b64,
                        grant_container_root=self.grant_container_root,
                        container_root_users=self.container_root_users,
                    )
                    # P1-3: Register idempotent remote slurmd + slurm.key cleanup BEFORE running bootstrap
                    # so failure OR 90s SSH timeout ALWAYS cleans up `/etc/slurm/slurm.key` (runs before ssh_config undo!)
                    tx.register_undo("remote_slurmd", lambda: self._teardown_remote_slurmd(clean_node))
                    boot_res = self._cmd_runner(
                        [*self._ssh_base_argv(clean_node), "sh", "-s"],
                        input_text=bootstrap_script,
                        timeout_s=90.0,
                    )
                    if boot_res.returncode != 0:
                        raise RuntimeError(
                            f"Remote Slurm bootstrap failed on {clean_node}: "
                            f"{boot_res.stderr.strip() or boot_res.stdout.strip()}"
                        )
                    container_root_status = "disabled"
                    m_root_st = re.search(
                        r"(?m)^REXP_CONTAINER_ROOT_STATUS=([A-Za-z0-9_-]+)\s*$",
                        str(boot_res.stdout or ""),
                    )
                    if m_root_st is not None:
                        container_root_status = m_root_st.group(1)

                    # 3b. Opt-in container GPU preemption deployment (strictly skipped when OFF or CPU-only)
                    if eff_preemption_active:
                        tx.register_undo("remote_preemptd", lambda: self._teardown_remote_preemptd(clean_node))
                        preempt_res = self._cmd_runner(
                            [*self._ssh_base_argv(clean_node), "sh", "-s"],
                            input_text=preempt_bootstrap_script,
                            timeout_s=90.0,
                        )
                        if preempt_res.returncode != 0:
                            raise RuntimeError(
                                f"Remote preemption bootstrap failed on {clean_node}: "
                                f"{preempt_res.stderr.strip() or preempt_res.stdout.strip()}"
                            )

                    # 4. Start bidirectional SSH tunnel supervisor and verify readiness before touching slurm.conf
                    if early_proxy_tunnel is not None:
                        started_tunnel = early_proxy_tunnel
                        tunnel_argv = early_argv
                    else:
                        stage_target_host, stage_target_port = self._resolve_stage_tunnel_target(ensure_listener=True)
                        tunnel_argv = build_ssh_tunnel_argv(
                            ssh_bin=self.ssh_bin,
                            ssh_config_path=self.ssh_config_path,
                            controller_ip=clean_ctrl_ip,
                            local_port=local_port,
                            node_name=clean_node,
                            slurmctld_port=self.slurmctld_port,
                            slurmd_port=self.slurmd_port,
                            hub_stage_forward_port=self.hub_stage_forward_port if stage_target_port > 0 else 0,
                            hub_local_host=stage_target_host or self.hub_local_host,
                            hub_local_port=stage_target_port,
                            control_master=is_proxy_transport,
                        )
                        started_tunnel = self._start_tunnel(
                            tunnel_argv,
                            ready_host=clean_ctrl_ip,
                            ready_port=local_port,
                            attachment_key=key,
                            ready_timeout_s=max(self.tunnel_ready_timeout_s, 45.0) if is_proxy_transport else None,
                        )
                        with self._tunnels_lock:
                            self._tunnels[key] = started_tunnel
                        tx.register_undo(
                            "ssh_tunnel",
                            lambda: self._stop_tunnel_for(key, expected_node_name=clean_node),
                        )
                    tunnel_pid = getattr(started_tunnel, "pid", None)

                    # 5. Register node in Hub slurm.conf (fail-closed read + atomic write)
                    slurm_text = self._read_text_file(self.slurm_conf_path, allow_sudo=True)
                    updated_slurm = upsert_slurm_conf_node(
                        slurm_text,
                        node_name=clean_node,
                        controller_ip=clean_ctrl_ip,
                        local_port=local_port,
                        topology=topology,
                        partition=clean_part,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        features=features,
                    )
                    self._write_text_file(self.slurm_conf_path, updated_slurm, mode=0o644, allow_sudo=True)
                    tx.register_undo(
                        "slurm_conf",
                        lambda: self._remove_slurm_conf_entry(clean_node, clean_part),
                        touches_slurm=True,
                    )

                    # 6. Register node in Hub gres.conf (fail-closed read + atomic write)
                    gres_text = self._read_text_file(self.gres_conf_path, allow_sudo=True)
                    updated_gres = upsert_gres_conf_node(
                        gres_text,
                        node_name=clean_node,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        device_files=discovered_gpu_devices or None,
                    )
                    self._write_text_file(self.gres_conf_path, updated_gres, mode=0o644, allow_sudo=True)
                    tx.register_undo(
                        "gres_conf",
                        lambda: self._remove_gres_conf_entry(clean_node),
                        touches_slurm=True,
                    )

                    # 7. Sync wildcard user_node_bindings -> concrete cloud node
                    copied_users = self._sync_wildcard_bindings_for_node(clean_node)
                    if copied_users:
                        tx.register_undo(
                            "user_node_bindings",
                            lambda u=list(copied_users): self._cleanup_bindings_for_node(clean_node, usernames=u),
                        )

                    # 8. Register cloud node telemetry directly via PluginHost/TelemetryStore (+ optional hubConfigPath)
                    node_desc, host_entry = self._build_cloud_node_descriptors(
                        provider=clean_provider,
                        instance_id=clean_inst_id,
                        node_name=clean_node,
                        partition=clean_part,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        ssh_host=clean_ssh_host,
                        ssh_port=clean_ssh_port,
                        ssh_user=clean_ssh_user,
                        jump_host=effective_jump,
                        region=region,
                        features=features,
                        use_ssh_config_alias=True,
                        preemption_enabled=eff_preemption_active,
                    )
                    self._register_cloud_node_telemetry(node_desc, host_entry, update_hub_config=True)
                    tx.register_undo("cloud_node_telemetry", lambda: self._unregister_cloud_node_telemetry(clean_node))

                    # 9. Reload slurmctld & slurm-nodes overlay, and resume drained node if reconfigured
                    self._reload_slurmctld()
                    if clean_node in drained_nodes:
                        self._resume_slurm_node(clean_node)

                    now = _now_ms()
                    record = self._save_attachment_row(
                        provider=clean_provider,
                        instance_id=clean_inst_id,
                        node_name=clean_node,
                        partition=clean_part,
                        local_port=local_port,
                        ssh_host=clean_ssh_host,
                        ssh_port=clean_ssh_port,
                        ssh_user=clean_ssh_user,
                        jump_host=effective_jump,
                        gpu_type=clean_gpu_type,
                        gpu_count=clean_gpu_count,
                        status="attached",
                        tunnel_pid=tunnel_pid,
                        attached_at_ms=now,
                        last_error="",
                        created_by=str(created_by or "admin"),
                        external_tunnel=False,
                        preemption_enabled=eff_preemption_active,
                    )
                    tx.commit()
                    with self._auto_attach_lock:
                        self._auto_attach_failures.pop(key, None)
                    return {
                        "ok": True,
                        "attachment": record,
                        "topology": topology,
                        "clusterName": effective_cluster_name,
                        "bindingsCopied": len(copied_users),
                        "tunnelArgv": tunnel_argv,
                        "containerRootStatus": container_root_status,
                    }
                except Exception as exc:
                    if had_active_existing and not torn_down_existing:
                        # Existing live attachment was NOT torn down (e.g. port allocation failed first):
                        # restore SSH config/wrapper snapshots and resume drained nodes with zero disruption!
                        self._restore_ssh_config_snapshot(orig_ssh_exists, orig_ssh_text, clean_node)
                        self._restore_proxy_wrapper_snapshot(clean_node, orig_wrapper_exists, orig_wrapper_bytes)
                        for dn in drained_nodes:
                            self._resume_slurm_node(dn)
                        raise
                    tx.rollback(on_slurm_reload=self._reload_slurmctld)
                    try:
                        err_port = (
                            local_port
                            if local_port is not None
                            else (
                                int(existing_row["local_port"])
                                if existing_row is not None
                                else self.port_range[0]
                            )
                        )
                        self._save_attachment_row(
                            provider=clean_provider,
                            instance_id=clean_inst_id,
                            node_name=clean_node,
                            partition=clean_part,
                            local_port=err_port,
                            ssh_host=clean_ssh_host,
                            ssh_port=clean_ssh_port,
                            ssh_user=clean_ssh_user,
                            jump_host=effective_jump,
                            gpu_type=clean_gpu_type,
                            gpu_count=clean_gpu_count,
                            status="error",
                            tunnel_pid=None,
                            attached_at_ms=None,
                            last_error=str(exc),
                            created_by=str(created_by or "admin"),
                            external_tunnel=False,
                        )
                    except Exception:
                        pass
                    raise
            finally:
                self._exit_op_depth()

    def detach(
        self,
        provider: str,
        instance_id: str,
        *,
        reason: str = "manual",
        ignore_missing: bool = False,
        force: bool = False,
        expected_max_attached_at_ms: int | None = None,
    ) -> dict[str, Any]:
        """Stop tunnel, best-effort purge remote container slurmd/key, remove Hub artifacts, and reload slurmctld."""
        clean_provider = self._validate_provider(provider)
        clean_inst_id = validate_cloud_instance_id(instance_id)
        key = (clean_provider, clean_inst_id)

        with self._op_lock:
            self._enter_op_depth()
            try:
                if self._closed:
                    raise RuntimeError("CloudSlurmManager is closed")
                with self._db_lock:
                    self._require_open_db_locked()
                    row = self._conn.execute(
                        "SELECT * FROM cloud_slurm_attachments WHERE provider=? AND instance_id=?",
                        (clean_provider, clean_inst_id),
                    ).fetchone()
                if row is None:
                    if ignore_missing:
                        return {
                            "ok": True,
                            "provider": clean_provider,
                            "instanceId": clean_inst_id,
                            "alreadyDetached": True,
                        }
                    raise KeyError(f"Cloud Slurm attachment not found: {clean_provider}/{clean_inst_id}")

                if (
                    expected_max_attached_at_ms is not None
                    and row["attached_at_ms"] is not None
                    and int(row["attached_at_ms"]) >= int(expected_max_attached_at_ms)
                ):
                    return {
                        "ok": True,
                        "skipped": True,
                        "reason": "reattached_after_fetch",
                        "provider": clean_provider,
                        "instanceId": clean_inst_id,
                        "nodeName": str(row["node_name"]),
                        "attachment": self._serialize_row(row),
                    }

                node_name = str(row["node_name"])
                partition = str(row["partition"])
                persisted_pid = row["tunnel_pid"]
                att_preemption_enabled = (
                    bool(row["preemption_enabled"]) if "preemption_enabled" in row.keys() else False
                )

                # 0. Guard against disrupting active running Slurm jobs unless force=True
                self._ensure_no_active_jobs(node_name, force=force)

                # 1. Stop tunnel (verifying persisted PID identity on Linux before SIGTERM -> SIGKILL)
                self._stop_tunnel_for(key, persisted_pid, expected_node_name=node_name)

                # 1b. If preemption was enabled, gracefully stop rexp-preemptd & restore fail-open hooks
                preempt_cleaned = True
                if att_preemption_enabled:
                    preempt_cleaned = self._teardown_remote_preemptd(node_name)

                # 2. Best-effort remote container slurmd stop & secret/config cleanup BEFORE deleting SSH config
                remote_cleaned = self._teardown_remote_slurmd(node_name)

                # 3-6. Remove all Hub Slurm/GRES/SSH/telemetry/binding artifacts atomically
                bindings_removed, _slurm_touched = self._teardown_hub_node_artifacts(node_name, partition)

                # 7. Reload slurmctld so zero NOT_RESPONDING ghost cards remain
                reloaded_slurm = True
                reload_error = ""
                try:
                    self._reload_slurmctld()
                except Exception as exc:
                    reloaded_slurm = False
                    reload_error = str(exc)
                    _LOG.warning("scontrol reconfigure failed during cloud detach of %s: %s", node_name, exc)

                # 8. Mark detached in SQLite
                record = self._save_attachment_row(
                    provider=clean_provider,
                    instance_id=clean_inst_id,
                    node_name=node_name,
                    partition=partition,
                    local_port=int(row["local_port"]),
                    ssh_host=str(row["ssh_host"]),
                    ssh_port=int(row["ssh_port"]),
                    ssh_user=str(row["ssh_user"] or "root"),
                    jump_host=str(row["jump_host"] or ""),
                    gpu_type=str(row["gpu_type"] or ""),
                    gpu_count=int(row["gpu_count"] or 0),
                    status="detached",
                    tunnel_pid=None,
                    attached_at_ms=row["attached_at_ms"],
                    last_error=reload_error,
                    created_by=str(row["created_by"] or ""),
                    external_tunnel=False,
                )
                if clean_provider == "colab":
                    self._release_colab_slurm_lease(clean_inst_id)
                with self._auto_attach_lock:
                    self._auto_attach_failures.pop(key, None)
                return {
                    "ok": True,
                    "provider": clean_provider,
                    "instanceId": clean_inst_id,
                    "nodeName": node_name,
                    "reason": reason,
                    "attachment": record,
                    "cleaned": {
                        "bindingsRemoved": bindings_removed,
                        "slurmReloaded": reloaded_slurm,
                        "remoteCleaned": remote_cleaned,
                        "preemptCleaned": preempt_cleaned,
                    },
                }
            finally:
                self._exit_op_depth()

    def recover_tunnels(self) -> list[dict[str, Any]]:
        """Restore telemetry descriptors & safely recover SSH tunnels for persisted `status='attached'` rows."""
        if not self.enabled or self._stopping or self._closed:
            return []
        recovered: list[dict[str, Any]] = []
        with self._op_lock:
            self._enter_op_depth()
            try:
                if self._stopping or self._closed:
                    return []
                with self._db_lock:
                    if self._closed:
                        return []
                    rows = self._conn.execute(
                        "SELECT * FROM cloud_slurm_attachments WHERE status='attached' ORDER BY updated_at_ms DESC"
                    ).fetchall()
                for row in rows:
                    if self._stopping or self._closed:
                        break
                    pid_str = str(row["provider"])
                    iid_str = str(row["instance_id"])
                    node_name = str(row["node_name"])
                    partition = str(row["partition"])
                    local_port = int(row["local_port"])
                    is_external = bool(row["external_tunnel"]) if "external_tunnel" in row.keys() else False
                    is_preempt = bool(row["preemption_enabled"]) if "preemption_enabled" in row.keys() else False
                    key = (pid_str, iid_str)

                    # Always rebuild live Hub telemetry descriptor from cloud_slurm.db (SSOT across restarts & reloads)
                    use_cfg_alias = self._ssh_config_has_host(node_name)
                    node_desc, host_entry = self._build_cloud_node_descriptors(
                        provider=pid_str,
                        instance_id=iid_str,
                        node_name=node_name,
                        partition=partition,
                        gpu_type=str(row["gpu_type"] or ""),
                        gpu_count=int(row["gpu_count"] or 0),
                        ssh_host=str(row["ssh_host"] or ""),
                        ssh_port=int(row["ssh_port"] or 22),
                        ssh_user=str(row["ssh_user"] or "root"),
                        jump_host=str(row["jump_host"] or ""),
                        use_ssh_config_alias=use_cfg_alias,
                        preemption_enabled=is_preempt,
                    )
                    self._register_cloud_node_telemetry(node_desc, host_entry, update_hub_config=False)

                    if is_external:
                        recovered.append(
                            {
                                "provider": pid_str,
                                "instanceId": iid_str,
                                "nodeName": node_name,
                                "tunnelPid": row["tunnel_pid"],
                                "externalTunnel": True,
                                "ok": True,
                            }
                        )
                        continue

                    if not self.controller_ip:
                        continue

                    with self._tunnels_lock:
                        existing_handle = self._tunnels.get(key)
                    if existing_handle is not None:
                        alive = getattr(existing_handle, "is_alive", True) and not getattr(existing_handle, "start_error", None)
                        if alive:
                            continue

                    # Preserve an already-live verified SSH tunnel serving (controller_ip, local_port) without stealing port
                    persisted_pid = row["tunnel_pid"]
                    if (
                        isinstance(persisted_pid, int)
                        and not isinstance(persisted_pid, bool)
                        and persisted_pid > 1
                        and _pid_is_alive(persisted_pid, proc_root=self._proc_root)
                        and _verify_linux_tunnel_pid(persisted_pid, node_name, proc_root=self._proc_root)
                        and self._tunnel_ready_prober(self.controller_ip, local_port, 0.5)
                    ):
                        recovered.append(
                            {
                                "provider": pid_str,
                                "instanceId": iid_str,
                                "nodeName": node_name,
                                "tunnelPid": persisted_pid,
                                "reusedExistingTunnel": True,
                                "ok": True,
                            }
                        )
                        continue

                    # Stop any stale persisted tunnel matching this node and wait for port release before respawning
                    if persisted_pid is not None:
                        stopped_old = self._stop_tunnel_for(key, persisted_pid, expected_node_name=node_name)
                        if stopped_old:
                            self._wait_port_free(self.controller_ip, local_port, timeout_s=2.0)
                    try:
                        stage_target_host, stage_target_port = self._resolve_stage_tunnel_target(ensure_listener=True)
                        tunnel_argv = build_ssh_tunnel_argv(
                            ssh_bin=self.ssh_bin,
                            ssh_config_path=self.ssh_config_path,
                            controller_ip=self.controller_ip,
                            local_port=local_port,
                            node_name=node_name,
                            slurmctld_port=self.slurmctld_port,
                            slurmd_port=self.slurmd_port,
                            hub_stage_forward_port=self.hub_stage_forward_port if stage_target_port > 0 else 0,
                            hub_local_host=stage_target_host or self.hub_local_host,
                            hub_local_port=stage_target_port,
                            control_master=(pid_str == "colab"),
                        )
                        handle = self._start_tunnel(
                            tunnel_argv,
                            ready_host=self.controller_ip,
                            ready_port=local_port,
                            attachment_key=key,
                            ready_timeout_s=max(self.tunnel_ready_timeout_s, 45.0) if pid_str == "colab" else None,
                        )
                        new_pid = getattr(handle, "pid", None)
                        with self._tunnels_lock:
                            if self._stopping or self._closed:
                                handle.stop()
                                break
                            self._tunnels[key] = handle
                        with self._db_lock:
                            if not self._closed:
                                self._conn.execute(
                                    """
                                    UPDATE cloud_slurm_attachments
                                    SET tunnel_pid=?, last_error='', updated_at_ms=?
                                    WHERE provider=? AND instance_id=? AND status='attached'
                                    """,
                                    (new_pid, _now_ms(), pid_str, iid_str),
                                )
                                self._conn.commit()
                        recovered.append(
                            {
                                "provider": pid_str,
                                "instanceId": iid_str,
                                "nodeName": node_name,
                                "tunnelPid": new_pid,
                                "ok": True,
                            }
                        )
                    except Exception as exc:
                        _LOG.warning(
                            "Failed to recover SSH tunnel for persisted cloud node %s (%s/%s): %s",
                            node_name,
                            pid_str,
                            iid_str,
                            exc,
                        )
                        with self._db_lock:
                            if not self._closed:
                                self._conn.execute(
                                    """
                                    UPDATE cloud_slurm_attachments
                                    SET tunnel_pid=NULL, last_error=?, updated_at_ms=?
                                    WHERE provider=? AND instance_id=? AND status='attached'
                                    """,
                                    (str(exc), _now_ms(), pid_str, iid_str),
                                )
                                self._conn.commit()
                        recovered.append(
                            {
                                "provider": pid_str,
                                "instanceId": iid_str,
                                "nodeName": node_name,
                                "ok": False,
                                "error": str(exc),
                            }
                        )
            finally:
                self._exit_op_depth()
        return recovered

    def reconcile_once(
        self,
        cloud_instances: Sequence[Mapping[str, Any]],
        *,
        provider_states: Mapping[str, Mapping[str, Any]] | None = None,
        fetch_started_ms: int | None = None,
    ) -> dict[str, Any]:
        """Serialized auto-detach (with atomic TOCTOU guard) and auto-attach (with skip_if_active & backoff)."""
        with self._reconcile_lock:
            if self._stopping or self._closed:
                return {"ok": True, "detached": [], "attached": [], "errors": []}

            inst_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
            for inst in cloud_instances or ():
                if not isinstance(inst, Mapping):
                    continue
                pid = str(inst.get("provider") or "").strip().lower()
                iid = str(inst.get("id") or "").strip()
                if pid and iid:
                    inst_by_key[(pid, iid)] = inst

            detached: list[dict[str, Any]] = []
            attached: list[dict[str, Any]] = []
            errors: list[dict[str, Any]] = []

            current = self.list_attachments(include_detached=False)
            attached_keys: set[tuple[str, str]] = set()

            def _is_provider_unhealthy(provider_id: str) -> bool:
                if not isinstance(provider_states, Mapping):
                    return False
                return is_provider_snapshot_unhealthy(provider_states.get(provider_id))

            for rec in current:
                if self._stopping or self._closed:
                    break
                pid = rec["provider"]
                iid = rec["instanceId"]
                key = (pid, iid)
                if rec["status"] in _ACTIVE_ATTACHMENT_STATUSES:
                    attached_keys.add(key)
                if rec["status"] != "attached":
                    continue

                # Pre-check TOCTOU guard using the REAL upstream snapshot start time when available
                # (re-verified atomically inside detach() under _op_lock!)
                pstate = provider_states.get(pid) if isinstance(provider_states, Mapping) else None
                snap_started_ms: int | None = None
                if isinstance(pstate, Mapping) and pstate.get("snapshotStartedAtMs") is not None:
                    try:
                        snap_started_ms = int(pstate["snapshotStartedAtMs"])
                    except (TypeError, ValueError):
                        snap_started_ms = None
                if snap_started_ms is not None and fetch_started_ms is not None:
                    eff_fetch_started_ms: int | None = min(snap_started_ms, int(fetch_started_ms))
                elif snap_started_ms is not None:
                    eff_fetch_started_ms = snap_started_ms
                else:
                    eff_fetch_started_ms = int(fetch_started_ms) if fetch_started_ms is not None else None

                att_ms = rec.get("attachedAtMs")
                if eff_fetch_started_ms is not None and att_ms is not None and int(att_ms) >= eff_fetch_started_ms:
                    continue

                # Never act on stale, errored, or partial-region-errored provider snapshots
                if _is_provider_unhealthy(pid):
                    continue

                live = inst_by_key.get(key)
                if live is not None:
                    live_status = str(live.get("status") or "").strip().lower()
                    is_non_gpu = bool(live.get("nonGpuMode")) or str(live.get("startMode") or "").strip().lower() == "non_gpu"
                    if live_status not in _ACTIVE_CLOUD_STATUSES:
                        try:
                            res = self.detach(
                                pid,
                                iid,
                                reason=f"reconcile_status:{live_status or 'unknown'}",
                                force=True,
                                expected_max_attached_at_ms=eff_fetch_started_ms,
                            )
                            if not res.get("skipped"):
                                detached.append(res)
                                attached_keys.discard(key)
                        except Exception as exc:
                            errors.append({"provider": pid, "instanceId": iid, "action": "detach", "error": str(exc)})
                    elif is_non_gpu:
                        try:
                            res = self.detach(
                                pid,
                                iid,
                                reason="reconcile_non_gpu",
                                force=True,
                                expected_max_attached_at_ms=eff_fetch_started_ms,
                            )
                            if not res.get("skipped"):
                                detached.append(res)
                                attached_keys.discard(key)
                        except Exception as exc:
                            errors.append({"provider": pid, "instanceId": iid, "action": "detach", "error": str(exc)})
                    continue

                # Missing from cloud_instances: detach ONLY when pstate is explicitly present, configured=True, and healthy
                if not isinstance(pstate, Mapping):
                    continue
                if pstate.get("configured") is not True or is_provider_snapshot_unhealthy(pstate):
                    continue
                try:
                    res = self.detach(
                        pid,
                        iid,
                        reason="reconcile_missing",
                        force=True,
                        expected_max_attached_at_ms=eff_fetch_started_ms,
                    )
                    if not res.get("skipped"):
                        detached.append(res)
                        attached_keys.discard(key)
                except Exception as exc:
                    errors.append({"provider": pid, "instanceId": iid, "action": "detach", "error": str(exc)})

            # Clear stale auto-attach backoff entries for instances that are no longer running and enforce cap
            # (skip providers whose current snapshot is stale/errored/partial so backoff is never prematurely reset)
            with self._auto_attach_lock:
                for fkey in list(self._auto_attach_failures.keys()):
                    if _is_provider_unhealthy(fkey[0]):
                        continue
                    live_f = inst_by_key.get(fkey)
                    if live_f is None or str(live_f.get("status") or "").strip().lower() != "running":
                        self._auto_attach_failures.pop(fkey, None)
                while len(self._auto_attach_failures) > _MAX_AUTO_ATTACH_FAILURES:
                    self._auto_attach_failures.pop(next(iter(self._auto_attach_failures)), None)

            if self.auto_attach_providers and not (self._stopping or self._closed):
                now_mono = time.monotonic()
                for (pid, iid), live in inst_by_key.items():
                    if self._stopping or self._closed:
                        break
                    if pid not in self.auto_attach_providers:
                        continue
                    if _is_provider_unhealthy(pid):
                        continue
                    if (pid, iid) in attached_keys:
                        continue
                    live_status = str(live.get("status") or "").strip().lower()
                    if live_status != "running":
                        continue
                    if bool(live.get("nonGpuMode")) or str(live.get("startMode") or "").strip().lower() == "non_gpu":
                        continue

                    with self._auto_attach_lock:
                        fail_state = dict(self._auto_attach_failures[(pid, iid)]) if (pid, iid) in self._auto_attach_failures else None
                    if fail_state is not None:
                        if int(fail_state["count"]) >= self.auto_attach_max_retries:
                            continue
                        if now_mono < float(fail_state["next_retry_mono"]):
                            continue

                    try:
                        raw_gpu_count = live.get("gpuCount")
                        gpu_count = parse_strict_int(raw_gpu_count, "gpuCount", default=0) if raw_gpu_count is not None else 0
                        if gpu_count <= 0:
                            continue
                        ssh_info = live.get("ssh") if isinstance(live.get("ssh"), Mapping) else {}
                        ssh_host = str(ssh_info.get("host") or "").strip()
                        if not ssh_host:
                            continue
                        raw_ssh_port = ssh_info.get("port")
                        ssh_port = parse_strict_int(raw_ssh_port, "port", default=22) if raw_ssh_port not in (None, "") else 22
                        ssh_user = str(ssh_info.get("user") or "root").strip() or "root"
                    except Exception as exc:
                        errors.append({"provider": pid, "instanceId": iid, "action": "parse", "error": str(exc)})
                        continue

                    try:
                        res = self.attach(
                            provider=pid,
                            instance_id=iid,
                            ssh_host=ssh_host,
                            ssh_port=ssh_port,
                            ssh_user=ssh_user,
                            gpu_name=str(live.get("gpuName") or ""),
                            gpu_type=(str(live.get("gpuType")).strip() or None) if live.get("gpuType") else None,
                            gpu_count=gpu_count,
                            region=str(live.get("region") or ""),
                            created_by="auto-reconciler",
                            skip_if_active=True,
                        )
                        if not res.get("skipped"):
                            attached.append(res)
                        attached_keys.add((pid, iid))
                        with self._auto_attach_lock:
                            self._auto_attach_failures.pop((pid, iid), None)
                    except Exception as exc:
                        with self._auto_attach_lock:
                            prev_count = int((self._auto_attach_failures.get((pid, iid)) or {}).get("count") or 0)
                            next_count = prev_count + 1
                            delay = min(3600.0, self.auto_attach_backoff_base_s * (2 ** (next_count - 1)))
                            self._auto_attach_failures.pop((pid, iid), None)
                            while len(self._auto_attach_failures) >= _MAX_AUTO_ATTACH_FAILURES:
                                self._auto_attach_failures.pop(next(iter(self._auto_attach_failures)), None)
                            self._auto_attach_failures[(pid, iid)] = {
                                "count": next_count,
                                "next_retry_mono": time.monotonic() + delay,
                                "last_error": str(exc),
                            }
                        errors.append({"provider": pid, "instanceId": iid, "action": "attach", "error": str(exc)})

            return {
                "ok": len(errors) == 0,
                "detached": detached,
                "attached": attached,
                "errors": errors,
            }

    def start(self) -> None:
        """Recover persisted tunnels and start the background reconciliation daemon thread when `enabled=True`."""
        if not self.enabled:
            return
        with self._lifecycle_lock:
            if self._stopping or self._closed:
                return
            self._stop_event.clear()

        # Respawn SSH tunnels for any persisted `status='attached'` rows after Hub restart
        self.recover_tunnels()

        if self.reconcile_interval_s <= 0 or self._cloud_instances_fetcher is None:
            return
        with self._lifecycle_lock:
            if self._stopping or self._closed:
                return
            if self._reconcile_thread is not None and self._reconcile_thread.is_alive():
                return

            def _loop() -> None:
                while not self._stop_event.wait(self.reconcile_interval_s):
                    if self._stopping or self._closed:
                        break
                    try:
                        fetch_started_ms = _now_ms()
                        instances, states = self._cloud_instances_fetcher()  # type: ignore[misc]
                        if self._stop_event.is_set() or self._stopping or self._closed:
                            break
                        self.reconcile_once(
                            instances,
                            provider_states=states,
                            fetch_started_ms=fetch_started_ms,
                        )
                    except Exception as exc:
                        _LOG.warning("CloudSlurmManager background reconciliation tick failed: %s", exc)

            self._reconcile_thread = threading.Thread(
                target=_loop,
                name="rexp-cloud-slurm-reconciler",
                daemon=True,
            )
            self._reconcile_thread.start()

    def stop(self) -> None:
        """Stop background reconciler (without holding `_op_lock`), terminate tunnels, and close SQLite."""
        with self._lifecycle_lock:
            self._stopping = True
            self._stop_event.set()
            t = self._reconcile_thread
            self._reconcile_thread = None

        with self._tunnels_lock:
            tunnels = list(self._tunnels.items())
            self._tunnels.clear()
        for _key, handle in tunnels:
            try:
                handle.stop()
            except Exception:
                pass

        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)

        with self._op_lock:
            with self._tunnels_lock:
                extra_tunnels = list(self._tunnels.items())
                self._tunnels.clear()
            for _key, handle in extra_tunnels:
                try:
                    handle.stop()
                except Exception:
                    pass
            with self._db_lock:
                if not self._closed:
                    self._closed = True
                    try:
                        self._conn.close()
                    except Exception:
                        pass
