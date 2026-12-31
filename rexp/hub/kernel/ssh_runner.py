"""Cross-platform zero-agent SSH & local command runner.

Directly reuses `~/.ssh/config` aliases (no separate credential store), supports
`local: True` direct execution without SSH, runs all subprocesses with `shell=False`,
supports exponential-backoff persistent streams, and terminates all active process
groups cleanly on timeout / standby / shutdown.
"""
from __future__ import annotations

from collections import deque
import ipaddress
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping

_GIT_SSH_WIN = r"C:\Program Files\Git\usr\bin\ssh.exe"
_SSH_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SSH_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SSH_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
_SSH_IPV6_HOP_RE = re.compile(r"^(?:(?P<user>[^@]+)@)?\[(?P<host>[0-9A-Fa-f:]+)\](?::(?P<port>\d{1,5}))?$")
_SSH_STD_HOP_RE = re.compile(r"^(?:(?P<user>[^@]+)@)?(?P<host>[^@:\s]+)(?::(?P<port>\d{1,5}))?$")
_MAX_STREAM_LINE_BYTES = 1024 * 1024


def _reject_ctrl_or_space(text: str, label: str, raw: Any) -> None:
    if not text or text.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in text):
        raise ValueError(f"Invalid SSH {label}: {raw!r}")


def validate_ssh_user(value: Any, label: str = "user") -> str:
    text = str(value or "").strip()
    _reject_ctrl_or_space(text, label, value)
    if "@" in text or not _SSH_USER_RE.fullmatch(text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def validate_ssh_alias(value: Any, label: str = "alias") -> str:
    text = str(value or "").strip()
    _reject_ctrl_or_space(text, label, value)
    if "@" in text or not _SSH_ALIAS_RE.fullmatch(text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def validate_ssh_host(value: Any, label: str = "host") -> str:
    text = str(value or "").strip()
    _reject_ctrl_or_space(text, label, value)
    if "@" in text or "%" in text:
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    bare = text[1:-1] if (text.startswith("[") and text.endswith("]")) else text
    try:
        ip_obj = ipaddress.ip_address(bare)
        if getattr(ip_obj, "scope_id", None) is not None:
            raise ValueError(f"SSH {label} IPv6 zone-id is forbidden: {value!r}")
        return bare
    except ValueError as exc:
        if "zone-id" in str(exc):
            raise
    if not _SSH_HOSTNAME_RE.fullmatch(text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def validate_ssh_jump_host(value: Any, label: str = "jumpHost") -> str:
    text = str(value or "").strip()
    _reject_ctrl_or_space(text, label, value)
    hops = text.split(",")
    validated: list[str] = []
    for raw_hop in hops:
        hop = raw_hop.strip()
        if not hop or hop.startswith("-"):
            raise ValueError(f"Invalid SSH {label}: {value!r}")
        m6 = _SSH_IPV6_HOP_RE.fullmatch(hop)
        if m6:
            user = m6.group("user")
            host = m6.group("host")
            port = m6.group("port")
            if user is not None:
                validate_ssh_user(user, label=f"{label} user")
            if "%" in host:
                raise ValueError(f"Invalid SSH {label} IPv6 zone-id: {value!r}")
            try:
                ip6 = ipaddress.IPv6Address(host)
                if getattr(ip6, "scope_id", None) is not None:
                    raise ValueError(f"Invalid SSH {label} IPv6 zone-id: {value!r}")
            except ValueError as exc:
                raise ValueError(f"Invalid SSH {label} IPv6 host: {value!r}") from exc
            if port is not None and not (1 <= int(port) <= 65535):
                raise ValueError(f"Invalid SSH {label} port: {value!r}")
            validated.append(hop)
            continue
        ms = _SSH_STD_HOP_RE.fullmatch(hop)
        if not ms:
            raise ValueError(f"Invalid SSH {label}: {value!r}")
        user = ms.group("user")
        host = ms.group("host")
        port = ms.group("port")
        if user is not None:
            validate_ssh_user(user, label=f"{label} user")
        validate_ssh_host(host, label=f"{label} host")
        if port is not None and not (1 <= int(port) <= 65535):
            raise ValueError(f"Invalid SSH {label} port: {value!r}")
        validated.append(hop)
    return ",".join(validated)


def validate_ssh_token(value: Any, label: str) -> str:
    """Role-aware SSH token validator blocking option/argument injection."""
    low = str(label or "").strip().lower()
    if low == "host":
        return validate_ssh_host(value, label=label)
    if low == "user":
        return validate_ssh_user(value, label=label)
    if low in ("jumphost", "jump_host"):
        return validate_ssh_jump_host(value, label=label)
    return validate_ssh_alias(value, label=label)


def validate_ssh_path(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text or text.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def detect_ssh_binary(configured: str | None = None) -> str:
    if configured:
        cfg_str = str(configured).strip()
        if Path(cfg_str).is_file():
            return cfg_str
        resolved = shutil.which(cfg_str)
        if resolved:
            return resolved
    if sys.platform == "win32" and Path(_GIT_SSH_WIN).is_file():
        return _GIT_SSH_WIN
    found = shutil.which("ssh")
    return found or "ssh"


_WIN_SHELL_META_CHARS = frozenset("&|><%^\r\n")


def _has_unquoted_win_shell_meta(command: str) -> bool:
    in_quote: str | None = None
    for ch in command:
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch in _WIN_SHELL_META_CHARS:
            return True
    return False


def _split_win_argv(command: str) -> list[str]:
    parts = shlex.split(command, posix=False)
    cleaned: list[str] = []
    for p in parts:
        if len(p) >= 2 and ((p[0] == '"' and p[-1] == '"') or (p[0] == "'" and p[-1] == "'")):
            cleaned.append(p[1:-1])
        else:
            cleaned.append(p)
    return cleaned


def _local_shell_argv(command: str) -> list[str]:
    if sys.platform == "win32":
        stripped = command.strip()
        low = stripped.lower()
        if low.startswith("powershell ") or low.startswith("pwsh "):
            return _split_win_argv(stripped)
        if not _has_unquoted_win_shell_meta(stripped):
            return _split_win_argv(stripped)
        return ["cmd.exe", "/d", "/c", command]
    bash = shutil.which("bash")
    if bash:
        return [bash, "-c", command]
    sh = shutil.which("sh") or "/bin/sh"
    return [sh, "-c", command]


class _ManagedProc:
    """Per-process synchronization state preventing PID-reuse killpg hazards."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self.lock = threading.Lock()
        self.reaped = False


class StreamHandle:
    """Thread-safe handle returned by `SshRunner.stream()` with idempotent `.stop()`."""

    def __init__(self, stop_fn: Callable[[], None]) -> None:
        self._stop_fn = stop_fn
        self._lock = threading.Lock()
        self._stopped = False

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_fn()


class SshRunner:
    """Subprocess manager for SSH aliases and local telemetry collectors."""

    def __init__(
        self,
        *,
        binary: str | None = None,
        connect_timeout_s: int = 15,
        server_alive_interval_s: int = 15,
        server_alive_count_max: int = 3,
        reconnect_base_s: float = 5.0,
        reconnect_max_s: float = 60.0,
    ) -> None:
        self.binary = detect_ssh_binary(binary)
        self.connect_timeout_s = max(1, int(connect_timeout_s))
        self.server_alive_interval_s = max(1, int(server_alive_interval_s))
        self.server_alive_count_max = max(1, int(server_alive_count_max))
        self.reconnect_base_s = max(0.1, float(reconnect_base_s))
        self.reconnect_max_s = max(self.reconnect_base_s, float(reconnect_max_s))

        self._lock = threading.RLock()
        self._active_procs: set[_ManagedProc] = set()
        self._active_handles: set[StreamHandle] = set()

    @property
    def active_process_count(self) -> int:
        with self._lock:
            alive = [m for m in self._active_procs if not m.reaped and m.proc.poll() is None]
            return len(alive)

    def active_pids(self) -> list[int]:
        """Return PIDs of currently running child processes (for diagnostics/gray-box checks)."""
        with self._lock:
            return [m.proc.pid for m in self._active_procs if not m.reaped and m.proc.poll() is None]

    def build_ssh_argv(self, target: Mapping[str, Any], remote_command: str) -> list[str]:
        """Build a safe argv list for `ssh` (`shell=False`, option-injection hardened)."""
        use_ctrl_master = bool(target.get("useControlMaster"))
        eff_connect_timeout = max(self.connect_timeout_s, 30) if use_ctrl_master else self.connect_timeout_s
        args = [
            self.binary,
            "-o", "BatchMode=yes",
        ]
        if use_ctrl_master:
            args.extend([
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
            ])
        else:
            args.extend([
                "-o", "ControlMaster=no",
                "-o", "ControlPath=none",
                "-o", "StrictHostKeyChecking=accept-new",
            ])
        args.extend([
            "-o", f"ConnectTimeout={eff_connect_timeout}",
            "-o", f"ServerAliveInterval={self.server_alive_interval_s}",
            "-o", f"ServerAliveCountMax={self.server_alive_count_max}",
        ])
        if target.get("configFile"):
            args.extend(["-F", validate_ssh_path(target["configFile"], "configFile")])
        if target.get("keyFile"):
            args.extend(["-i", validate_ssh_path(target["keyFile"], "keyFile")])
        if target.get("jumpHost"):
            args.extend(["-J", validate_ssh_jump_host(target["jumpHost"], "jumpHost")])

        if target.get("alias"):
            destination = validate_ssh_alias(target["alias"], "alias")
        else:
            raw_port = target.get("port", 22)
            if isinstance(raw_port, bool):
                raise ValueError(f"Invalid SSH port: {raw_port!r}")
            port = int(raw_port if raw_port is not None else 22)
            if not 1 <= port <= 65535:
                raise ValueError(f"SSH port out of range (1..65535): {port}")
            if port != 22:
                args.extend(["-p", str(port)])
            user = validate_ssh_user(target.get("user") or "root", "user")
            host = validate_ssh_host(target.get("host"), "host")
            destination = f"{user}@{host}"

        # Explicit `--` prevents any target string from being interpreted as an ssh flag
        args.extend(["--", destination, remote_command])
        return args

    def _build_command_argv(self, target: Mapping[str, Any], remote_command: str) -> list[str]:
        if target.get("local"):
            return _local_shell_argv(remote_command)
        return self.build_ssh_argv(target, remote_command)

    def _popen_kwargs(self, *, line_buffered: bool = False, local: bool = False) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "shell": False,
        }
        if local:
            from rexp.hub.kernel.contracts import _is_secret_key_name
            _secret_prefixes = ("AUTODL_", "SCNET_", "MORNAI_")
            _secret_exact = frozenset({"REXP_HUB_TOKEN", "REXP_NODE_TOKEN"})
            kwargs["env"] = {
                k: v for k, v in os.environ.items()
                if k.upper() not in _secret_exact
                and not k.upper().startswith(_secret_prefixes)
                and not _is_secret_key_name(k)
            }
        if line_buffered:
            kwargs["bufsize"] = 1
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        return kwargs

    def exec(
        self,
        target: Mapping[str, Any],
        remote_command: str,
        *,
        timeout_s: float = 20.0,
        stdin_data: str | None = None,
    ) -> dict[str, Any]:
        """Run a bounded one-shot command locally or over SSH (`shell=False`) with process-group kill on timeout."""
        argv = self._build_command_argv(target, remote_command)
        managed: _ManagedProc | None = None
        try:
            popen_kw = self._popen_kwargs(line_buffered=False, local=bool(target.get("local")))
            if stdin_data is not None:
                popen_kw["stdin"] = subprocess.PIPE
            proc = subprocess.Popen(argv, **popen_kw)
            managed = _ManagedProc(proc)
            with self._lock:
                self._active_procs.add(managed)
            try:
                stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout_s)
                with managed.lock:
                    managed.reaped = True
                return {
                    "ok": proc.returncode == 0,
                    "returncode": proc.returncode,
                    "stdout": stdout or "",
                    "stderr": stderr or "",
                }
            except subprocess.TimeoutExpired as exc:
                # Kill the entire process group first so grandchildren cannot hold pipes open
                self._terminate_managed(managed, close_pipes=True)
                raw_out = exc.stdout
                if isinstance(raw_out, bytes):
                    partial_out = raw_out.decode("utf-8", errors="replace")
                elif isinstance(raw_out, str):
                    partial_out = raw_out
                else:
                    partial_out = ""
                return {
                    "ok": False,
                    "returncode": -1,
                    "stdout": partial_out,
                    "stderr": f"Command timed out after {timeout_s}s",
                }
            except BaseException:
                self._terminate_managed(managed, close_pipes=True)
                raise
        except OSError as exc:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
            }
        finally:
            if managed is not None:
                with self._lock:
                    self._active_procs.discard(managed)

    def stream(
        self,
        target: Mapping[str, Any],
        remote_command: str,
        *,
        on_line: Callable[[str], None] | None = None,
        on_state: Callable[[str, dict[str, Any]], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        inactivity_timeout_s: float | None = None,
    ) -> StreamHandle:
        """Open a persistent line-oriented command stream with exponential backoff reconnect."""
        stop_event = threading.Event()
        proc_lock = threading.Lock()
        current_managed: list[_ManagedProc | None] = [None]
        watchdog_timeout_s = (
            float(inactivity_timeout_s)
            if (inactivity_timeout_s is not None and float(inactivity_timeout_s) > 0.0)
            else None
        )

        def _terminate_current() -> None:
            with proc_lock:
                managed = current_managed[0]
            if managed is not None:
                # Never close pipes from external thread; worker & stderr reader own pipe close
                self._terminate_managed(managed, close_pipes=False)

        def _worker() -> None:
            attempt = 0
            while not stop_event.is_set():
                attempt += 1
                if on_state:
                    on_state("connecting" if attempt == 1 else "reconnecting", {"attempt": attempt})
                try:
                    argv = self._build_command_argv(target, remote_command)
                    proc = subprocess.Popen(argv, **self._popen_kwargs(line_buffered=True, local=bool(target.get("local"))))
                except Exception as exc:
                    if on_error:
                        on_error(str(exc))
                    delay = min(self.reconnect_max_s, self.reconnect_base_s * (2 ** min(attempt - 1, 4)))
                    if on_state and not stop_event.is_set():
                        on_state("reconnecting", {"attempt": attempt, "retryInMs": int(delay * 1000)})
                    if stop_event.wait(delay):
                        break
                    continue

                managed = _ManagedProc(proc)
                with proc_lock:
                    if stop_event.is_set():
                        self._terminate_managed(managed, close_pipes=True)
                        break
                    current_managed[0] = managed
                with self._lock:
                    self._active_procs.add(managed)

                opened_at = time.monotonic()
                last_activity = [opened_at]
                stream_done = threading.Event()
                inactivity_tripped = [False]
                got_line = False
                stderr_buf: deque[str] = deque(maxlen=64)

                def _drain_stderr(stream_err: Any) -> None:
                    try:
                        while True:
                            err_line = stream_err.readline(_MAX_STREAM_LINE_BYTES)
                            if not err_line:
                                break
                            stderr_buf.append(err_line.rstrip("\r\n"))
                    except Exception:
                        pass
                    finally:
                        try:
                            stream_err.close()
                        except Exception:
                            pass

                stderr_thread: threading.Thread | None = None
                if proc.stderr is not None:
                    stderr_thread = threading.Thread(
                        target=_drain_stderr,
                        args=(proc.stderr,),
                        name="rexp-ssh-stderr",
                        daemon=True,
                    )
                    stderr_thread.start()

                watchdog_thread: threading.Thread | None = None
                if watchdog_timeout_s is not None:
                    def _watch_inactivity(limit_s: float = watchdog_timeout_s) -> None:
                        poll_step = min(1.0, max(0.05, limit_s / 4.0))
                        while not stream_done.wait(timeout=poll_step):
                            if stop_event.is_set():
                                return
                            if (time.monotonic() - last_activity[0]) >= limit_s:
                                inactivity_tripped[0] = True
                                self._terminate_managed(managed, close_pipes=False)
                                return

                    watchdog_thread = threading.Thread(
                        target=_watch_inactivity,
                        name="rexp-ssh-watchdog",
                        daemon=True,
                    )
                    watchdog_thread.start()

                try:
                    if proc.stdout is not None:
                        while not stop_event.is_set():
                            raw_line = proc.stdout.readline(_MAX_STREAM_LINE_BYTES)
                            if not raw_line:
                                break
                            last_activity[0] = time.monotonic()
                            line = raw_line.rstrip("\r\n")
                            if not got_line:
                                got_line = True
                                if on_state:
                                    on_state("connected", {})
                            if on_line:
                                try:
                                    on_line(line)
                                except Exception:
                                    pass
                finally:
                    stream_done.set()
                    # Terminate process group FIRST so pipes hit EOF cleanly without deadlock
                    self._terminate_managed(managed, close_pipes=False)
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except Exception:
                            pass
                    if watchdog_thread is not None:
                        watchdog_thread.join(timeout=1.5)
                    if stderr_thread is not None:
                        stderr_thread.join(timeout=2.0)
                    stderr_tail = "\n".join(stderr_buf).strip()[-300:]
                    with proc_lock:
                        if current_managed[0] is managed:
                            current_managed[0] = None
                    with self._lock:
                        self._active_procs.discard(managed)

                if stop_event.is_set():
                    break
                if inactivity_tripped[0] and on_error:
                    timeout_msg = f"Stream inactive for {watchdog_timeout_s:.1f}s; reconnecting"
                    on_error(f"{stderr_tail} ({timeout_msg})" if stderr_tail else timeout_msg)
                elif stderr_tail and on_error:
                    on_error(stderr_tail)
                if (time.monotonic() - opened_at) > 30.0:
                    attempt = 0
                delay = min(self.reconnect_max_s, self.reconnect_base_s * (2 ** min(max(attempt - 1, 0), 4)))
                if on_state:
                    on_state("reconnecting", {"attempt": attempt + 1, "retryInMs": int(delay * 1000)})
                if stop_event.wait(delay):
                    break

        thread = threading.Thread(target=_worker, name="rexp-ssh-stream", daemon=True)

        def _stop() -> None:
            stop_event.set()
            _terminate_current()
            if threading.current_thread() is not thread and thread.is_alive():
                thread.join(timeout=3.0)
            with self._lock:
                self._active_handles.discard(handle)

        handle = StreamHandle(_stop)
        with self._lock:
            self._active_handles.add(handle)
        thread.start()
        return handle

    def _terminate_managed(self, managed: _ManagedProc, *, close_pipes: bool = False) -> None:
        proc = managed.proc
        with managed.lock:
            if not managed.reaped:
                try:
                    if sys.platform == "win32":
                        if proc.poll() is None:
                            try:
                                subprocess.run(
                                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                    stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                    timeout=3.0,
                                    shell=False,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                )
                            except Exception:
                                pass
                            if proc.poll() is None:
                                proc.kill()
                            try:
                                proc.wait(timeout=1.5)
                            except subprocess.TimeoutExpired:
                                pass
                        managed.reaped = proc.poll() is not None
                    else:
                        # POSIX: signal process group BEFORE reaping so the unreaped zombie pins
                        # the PGID and the kernel CANNOT reuse `proc.pid` for another process group!
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except (ProcessLookupError, PermissionError, OSError):
                            if proc.poll() is None:
                                try:
                                    proc.terminate()
                                except OSError:
                                    pass
                        deadline = time.monotonic() + 1.5
                        has_waitid = hasattr(os, "waitid") and hasattr(os, "P_PID") and hasattr(os, "WNOWAIT")
                        while time.monotonic() < deadline:
                            if has_waitid:
                                try:
                                    info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
                                    if info is not None:
                                        break
                                except ChildProcessError:
                                    break
                                except OSError:
                                    break
                            else:
                                if proc.poll() is not None:
                                    managed.reaped = True
                                    break
                            time.sleep(0.03)
                        if not managed.reaped:
                            # Process is still unreaped, so PGID is safely pinned; finish off any grandchildren
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except (ProcessLookupError, PermissionError, OSError):
                                try:
                                    proc.kill()
                                except OSError:
                                    pass
                            try:
                                proc.wait(timeout=1.5)
                            except subprocess.TimeoutExpired:
                                pass
                            managed.reaped = proc.poll() is not None
                except Exception:
                    pass
        if close_pipes:
            for stream in (proc.stdout, proc.stderr, proc.stdin):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        with self._lock:
            self._active_procs.discard(managed)

    def _terminate_proc(self, proc: subprocess.Popen[str]) -> None:
        self._terminate_managed(_ManagedProc(proc), close_pipes=True)

    def stop_streams(self) -> None:
        """Stop all persistent collector streams without aborting in-flight one-shot `exec()` calls."""
        with self._lock:
            handles = list(self._active_handles)
            self._active_handles.clear()
        for h in handles:
            try:
                h.stop()
            except Exception:
                pass

    def stop_all(self) -> None:
        """Stop all active streams and terminate all child process groups cleanly."""
        self.stop_streams()
        with self._lock:
            procs = list(self._active_procs)
        for m in procs:
            self._terminate_managed(m, close_pipes=False)
        with self._lock:
            self._active_procs.clear()
