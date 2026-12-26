"""Cross-platform zero-agent SSH & local command runner.

Directly reuses `~/.ssh/config` aliases (no separate credential store), supports
`local: True` direct execution without SSH, runs all subprocesses with `shell=False`,
supports exponential-backoff persistent streams, and terminates all active children on
standby / shutdown.
"""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping

_GIT_SSH_WIN = r"C:\Program Files\Git\usr\bin\ssh.exe"
_SSH_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/,+-]{0,127}$")


def validate_ssh_token(value: Any, label: str) -> str:
    """Reject leading `-`, whitespace, and control chars to block SSH option injection."""
    text = str(value or "").strip()
    if not text or text.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    if not _SSH_TOKEN_RE.fullmatch(text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def validate_ssh_path(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text or text.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"Invalid SSH {label}: {value!r}")
    return text


def detect_ssh_binary(configured: str | None = None) -> str:
    if configured and Path(configured).is_file():
        return configured
    if sys.platform == "win32" and Path(_GIT_SSH_WIN).is_file():
        return _GIT_SSH_WIN
    found = shutil.which("ssh")
    return found or "ssh"


def _local_shell_argv(command: str) -> list[str]:
    if sys.platform == "win32":
        if command.lower().startswith("powershell "):
            import shlex
            return shlex.split(command, posix=False)
        return ["cmd.exe", "/c", command]
    bash = shutil.which("bash") or "/bin/bash"
    return [bash, "-lc", command]


class StreamHandle:
    """Handle returned by `SshRunner.stream()` with idempotent `.stop()`."""

    def __init__(self, stop_fn: Callable[[], None]) -> None:
        self._stop_fn = stop_fn
        self._stopped = False

    def stop(self) -> None:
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
        self._active_procs: set[subprocess.Popen[str]] = set()
        self._active_handles: set[StreamHandle] = set()

    @property
    def active_process_count(self) -> int:
        with self._lock:
            alive = [p for p in self._active_procs if p.poll() is None]
            return len(alive)

    def build_ssh_argv(self, target: Mapping[str, Any], remote_command: str) -> list[str]:
        """Build a safe argv list for `ssh` (`shell=False`, option-injection hardened)."""
        args = [
            self.binary,
            "-o", "BatchMode=yes",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"ConnectTimeout={self.connect_timeout_s}",
            "-o", f"ServerAliveInterval={self.server_alive_interval_s}",
            "-o", f"ServerAliveCountMax={self.server_alive_count_max}",
        ]
        if target.get("configFile"):
            args.extend(["-F", validate_ssh_path(target["configFile"], "configFile")])
        if target.get("keyFile"):
            args.extend(["-i", validate_ssh_path(target["keyFile"], "keyFile")])
        if target.get("jumpHost"):
            args.extend(["-J", validate_ssh_token(target["jumpHost"], "jumpHost")])

        if target.get("alias"):
            destination = validate_ssh_token(target["alias"], "alias")
        else:
            raw_port = target.get("port", 22)
            if isinstance(raw_port, bool):
                raise ValueError(f"Invalid SSH port: {raw_port!r}")
            port = int(raw_port if raw_port is not None else 22)
            if not 1 <= port <= 65535:
                raise ValueError(f"SSH port out of range (1..65535): {port}")
            if port != 22:
                args.extend(["-p", str(port)])
            user = validate_ssh_token(target.get("user") or "root", "user")
            host = validate_ssh_token(target.get("host"), "host")
            destination = f"{user}@{host}"

        # Explicit `--` prevents any target string from being interpreted as an ssh flag
        args.extend(["--", destination, remote_command])
        return args

    def _build_command_argv(self, target: Mapping[str, Any], remote_command: str) -> list[str]:
        if target.get("local"):
            return _local_shell_argv(remote_command)
        return self.build_ssh_argv(target, remote_command)

    def exec(
        self,
        target: Mapping[str, Any],
        remote_command: str,
        *,
        timeout_s: float = 20.0,
    ) -> dict[str, Any]:
        """Run a bounded one-shot command locally or over SSH (`shell=False`)."""
        argv = self._build_command_argv(target, remote_command)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            proc = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                shell=False,
                creationflags=creationflags,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                "stderr": f"Command timed out after {timeout_s}s",
            }
        except OSError as exc:
            return {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(exc),
            }

    def stream(
        self,
        target: Mapping[str, Any],
        remote_command: str,
        *,
        on_line: Callable[[str], None] | None = None,
        on_state: Callable[[str, dict[str, Any]], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> StreamHandle:
        """Open a persistent line-oriented command stream with exponential backoff reconnect."""
        stop_event = threading.Event()
        proc_lock = threading.Lock()
        current_proc: list[subprocess.Popen[str] | None] = [None]

        def _terminate_current() -> None:
            with proc_lock:
                proc = current_proc[0]
                current_proc[0] = None
            if proc is None:
                return
            self._terminate_proc(proc)

        def _worker() -> None:
            attempt = 0
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            while not stop_event.is_set():
                attempt += 1
                if on_state:
                    on_state("connecting" if attempt == 1 else "reconnecting", {"attempt": attempt})
                try:
                    argv = self._build_command_argv(target, remote_command)
                    popen_kwargs: dict[str, Any] = {
                        "stdin": subprocess.DEVNULL,
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.PIPE,
                        "text": True,
                        "encoding": "utf-8",
                        "errors": "replace",
                        "bufsize": 1,
                        "shell": False,
                    }
                    if sys.platform == "win32":
                        popen_kwargs["creationflags"] = creationflags
                    else:
                        popen_kwargs["start_new_session"] = True
                    proc = subprocess.Popen(argv, **popen_kwargs)
                except Exception as exc:
                    if on_error:
                        on_error(str(exc))
                    delay = min(self.reconnect_max_s, self.reconnect_base_s * (2 ** min(attempt - 1, 4)))
                    if on_state and not stop_event.is_set():
                        on_state("reconnecting", {"attempt": attempt, "retryInMs": int(delay * 1000)})
                    if stop_event.wait(delay):
                        break
                    continue

                with proc_lock:
                    if stop_event.is_set():
                        self._terminate_proc(proc)
                        break
                    current_proc[0] = proc
                with self._lock:
                    self._active_procs.add(proc)

                opened_at = time.monotonic()
                got_line = False
                stderr_buf: deque[str] = deque(maxlen=64)

                def _drain_stderr(stream_err: Any) -> None:
                    try:
                        for err_line in stream_err:
                            stderr_buf.append(err_line.rstrip("\r\n"))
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

                try:
                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            if stop_event.is_set():
                                break
                            line = raw_line.rstrip("\r\n")
                            if not got_line:
                                got_line = True
                                attempt = 0
                                if on_state:
                                    on_state("connected", {})
                            if on_line:
                                try:
                                    on_line(line)
                                except Exception:
                                    pass
                finally:
                    # Terminate child FIRST so stderr pipe reaches EOF without deadlock or stop hang
                    self._terminate_proc(proc)
                    if stderr_thread is not None:
                        stderr_thread.join(timeout=1.0)
                    stderr_tail = "\n".join(stderr_buf).strip()[-300:]
                    with proc_lock:
                        if current_proc[0] is proc:
                            current_proc[0] = None
                    with self._lock:
                        self._active_procs.discard(proc)

                if stop_event.is_set():
                    break
                if stderr_tail and on_error:
                    on_error(stderr_tail)
                if (time.monotonic() - opened_at) > 30.0:
                    attempt = 0
                delay = min(self.reconnect_max_s, self.reconnect_base_s * (2 ** min(max(attempt - 1, 0), 4)))
                if on_state:
                    on_state("reconnecting", {"attempt": attempt + 1, "retryInMs": int(delay * 1000)})
                if stop_event.wait(delay):
                    break

        def _stop() -> None:
            stop_event.set()
            _terminate_current()
            with self._lock:
                self._active_handles.discard(handle)

        handle = StreamHandle(_stop)
        with self._lock:
            self._active_handles.add(handle)
        thread = threading.Thread(target=_worker, name="rexp-ssh-stream", daemon=True)
        thread.start()
        return handle

    def _terminate_proc(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.poll() is None:
                if sys.platform == "win32":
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
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError, OSError):
                            proc.kill()
                        try:
                            proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            pass
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        with self._lock:
            self._active_procs.discard(proc)

    def stop_all(self) -> None:
        """Stop all active streams and terminate all child processes cleanly."""
        with self._lock:
            handles = list(self._active_handles)
            procs = list(self._active_procs)
            self._active_handles.clear()
        for h in handles:
            try:
                h.stop()
            except Exception:
                pass
        for p in procs:
            self._terminate_proc(p)
        with self._lock:
            self._active_procs.clear()
