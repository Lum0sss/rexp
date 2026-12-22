"""Managed OpenSSH local port-forwarding tunnels for cloud rented GPU containers.

Allows Central Hub to connect to SSH-only cloud instances (e.g. AutoDL) without
requiring manual terminal `ssh -N -L` sessions or external `sshpass` packages.
"""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit


def parse_ssh_command(raw: str) -> dict:
    """Parse a user-pasted SSH command (e.g. `ssh -p 27395 root@connect.xxx.com`) safely.

    Only explicit safe flags (-p, -l, -J, -i) and a single `[user@]host` target
    are accepted; arbitrary `-o ProxyCommand=...` or remote commands are rejected.
    """
    text = (raw or "").strip()
    if not text or any(ch in text for ch in ("\n", "\r", "\0")):
        raise ValueError("Provide a valid single-line SSH command or user@host")
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ValueError(f"Malformed SSH command quotes: {exc}") from exc
    if not tokens:
        raise ValueError("Empty SSH command")
    idx = 0
    if tokens[0] in ("ssh", "ssh.exe"):
        idx = 1

    port: int | None = None
    login_user: str | None = None
    jump: str | None = None
    identity_file: str | None = None
    target: str | None = None

    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("-N", "-T"):
            idx += 1
            continue
        if tok in ("-p", "-l", "-J", "-i"):
            if idx + 1 >= len(tokens):
                raise ValueError(f"Missing argument after {tok}")
            val = tokens[idx + 1].strip()
            if not val or val.startswith("-"):
                raise ValueError(f"Invalid value for {tok}: {val!r}")
            if tok == "-p":
                if not val.isdigit() or not (1 <= int(val) <= 65535):
                    raise ValueError(f"Invalid SSH port: {val!r}")
                port = int(val)
            elif tok == "-l":
                login_user = val
            elif tok == "-J":
                jump = val
            elif tok == "-i":
                identity_file = str(Path(val).expanduser())
            idx += 2
            continue
        if tok.startswith("-p") and len(tok) > 2 and tok[2:].isdigit():
            p_val = int(tok[2:])
            if not (1 <= p_val <= 65535):
                raise ValueError(f"Invalid SSH port: {tok!r}")
            port = p_val
            idx += 1
            continue
        if tok.startswith("-"):
            raise ValueError(f"Unsupported SSH option in managed tunnel: {tok}")
        if target is not None:
            raise ValueError("Unexpected extra arguments after SSH host (do not include a remote command)")
        target = tok
        idx += 1

    if not target or target.startswith("-"):
        raise ValueError("SSH target host (e.g. root@host) is required")
    return {
        "target": target,
        "port": port,
        "login_user": login_user,
        "jump": jump,
        "identity_file": identity_file,
    }


def extract_remote_port(api_url: str) -> int:
    parsed = urlsplit((api_url or "").strip())
    if parsed.port:
        if not (1 <= parsed.port <= 65535):
            raise ValueError("Invalid remote node port")
        return int(parsed.port)
    if parsed.scheme == "https":
        return 443
    return 8787


def allocate_local_port(preferred: int | None = None, *, reserved: set[int] | None = None) -> int:
    skip = reserved or set()
    candidates: list[int] = []
    if preferred and 1024 <= preferred <= 65535 and preferred not in skip:
        candidates.append(preferred)
    candidates.extend(p for p in range(18800, 19100) if p not in skip)
    candidates.append(0)
    for cand in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", cand))
            chosen = int(sock.getsockname()[1])
            sock.close()
            if chosen not in skip:
                return chosen
        except OSError:
            sock.close()
    raise RuntimeError("Unable to allocate a free local TCP port for SSH tunnel")


def _is_local_port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


class _TunnelWorker:
    def __init__(
        self,
        *,
        ssh_bin: str,
        askpass_script: Path,
        pid_file: Path | None = None,
        adopted_pid: int | None = None,
        spec: dict,
        ssh_password: str,
        local_port: int,
        remote_port: int,
    ):
        self.ssh_bin = ssh_bin
        self.askpass_script = askpass_script
        self.pid_file = pid_file
        self.adopted_pid = adopted_pid
        self.spec = spec
        self.ssh_password = ssh_password
        self.local_port = local_port
        self.remote_port = remote_port
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.last_error: str | None = None
        self.connected: bool = False
        self.thread = threading.Thread(target=self._run, name=f"rexp-ssh-tunnel-{local_port}", daemon=True)

    def build_cmd_and_env(self) -> tuple[list[str], dict[str, str]]:
        cmd = [
            self.ssh_bin,
            "-N",
            "-T",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=10",
        ]
        env = dict(os.environ)
        if self.ssh_password:
            cmd.extend(["-o", "BatchMode=no", "-o", "NumberOfPasswordPrompts=1"])
            env["REXP_SSH_PASS"] = self.ssh_password
            env["SSH_ASKPASS"] = str(self.askpass_script)
            env["SSH_ASKPASS_REQUIRE"] = "force"
            env.setdefault("DISPLAY", "rexp:0")
        else:
            cmd.extend(["-o", "BatchMode=yes"])
        if self.spec.get("port"):
            cmd.extend(["-p", str(self.spec["port"])])
        if self.spec.get("login_user"):
            cmd.extend(["-l", str(self.spec["login_user"])])
        if self.spec.get("jump"):
            cmd.extend(["-J", str(self.spec["jump"])])
        if self.spec.get("identity_file"):
            cmd.extend(["-i", str(self.spec["identity_file"])])
        cmd.extend(["-L", f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}", str(self.spec["target"])])
        return cmd, env

    def _spawn(self) -> subprocess.Popen:
        cmd, env = self.build_cmd_and_env()
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=(os.name != "nt"),
        )

    def _run(self) -> None:
        first_attempt = True
        if self.adopted_pid and _is_local_port_open(self.local_port):
            with self.lock:
                self.connected = True
                self.last_error = None
            first_attempt = False
            self.ready_event.set()
            while not self.stop_event.is_set() and self.adopted_pid:
                try:
                    os.kill(self.adopted_pid, 0)
                    if not _is_local_port_open(self.local_port):
                        break
                except OSError:
                    break
                self.stop_event.wait(1.0)
            self.adopted_pid = None
            if self.stop_event.is_set():
                return

        while not self.stop_event.is_set():
            try:
                proc = self._spawn()
            except OSError as exc:
                with self.lock:
                    self.last_error = str(exc)
                    self.connected = False
                self.ready_event.set()
                return

            with self.lock:
                self.proc = proc
            if self.pid_file is not None and getattr(proc, "pid", None):
                try:
                    self.pid_file.write_text(str(proc.pid), encoding="utf-8")
                except OSError:
                    pass

            # Poll until local forward port opens or process exits.
            start_t = time.monotonic()
            while not self.stop_event.is_set() and proc.poll() is None:
                if _is_local_port_open(self.local_port):
                    with self.lock:
                        self.connected = True
                        self.last_error = None
                    self.ready_event.set()
                    break
                if first_attempt and (time.monotonic() - start_t) > 15.0:
                    break
                self.stop_event.wait(0.15)

            # Wait while tunnel stays alive.
            while not self.stop_event.is_set() and proc.poll() is None:
                self.stop_event.wait(0.5)

            stderr_out = ""
            if proc.poll() is not None and proc.stderr is not None:
                try:
                    stderr_out = (proc.stderr.read() or "").strip()
                except Exception:
                    stderr_out = ""

            with self.lock:
                self.connected = False
                if stderr_out:
                    # Keep concise tail line(s) without noisy banners.
                    lines = [ln.strip() for ln in stderr_out.splitlines() if ln.strip() and not ln.startswith("Warning: Permanently added")]
                    self.last_error = " | ".join(lines[-2:])[:300] if lines else stderr_out[:300]
                elif not self.stop_event.is_set():
                    self.last_error = f"SSH exited with code {proc.returncode}"

            if first_attempt:
                first_attempt = False
                self.ready_event.set()
            if self.stop_event.is_set():
                break
            self.stop_event.wait(3.0)

    def start(self, *, wait_ready: bool = True, timeout: float = 12.0) -> None:
        self.thread.start()
        if wait_ready:
            self.ready_event.wait(timeout=timeout)
            with self.lock:
                ok = self.connected
                err = self.last_error
            if not ok:
                self.stop()
                raise RuntimeError(err or "SSH tunnel timed out before forwarding port became ready")

    def stop(self, *, detach: bool = False) -> None:
        self.stop_event.set()
        with self.lock:
            proc = self.proc
            adopted = self.adopted_pid
            if not detach:
                self.proc = None
                self.adopted_pid = None
            self.connected = False
        if not detach:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if adopted and adopted > 1:
                import signal
                try:
                    os.kill(adopted, signal.SIGTERM)
                except OSError:
                    pass
            if self.pid_file is not None:
                try:
                    self.pid_file.unlink(missing_ok=True)
                except OSError:
                    pass
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=2.0)


class SshTunnelManager:
    """Manages persistent SSH local port-forwarding workers for cloud nodes."""

    SETTING_KEY = "ssh_tunnels"

    def __init__(self, store):
        self.store = store
        self._lock = threading.RLock()
        self._workers: dict[str, _TunnelWorker] = {}
        self._configs: dict[str, dict] = {}
        self.tunnel_dir: Path = store.hub_dir / "tunnels"
        self.askpass_script: Path = self.tunnel_dir / "askpass.sh"

    def _ensure_askpass(self) -> Path:
        self.tunnel_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.askpass_script.is_file():
            fd = os.open(self.askpass_script, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o700)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nprintf '%s\\n' \"$REXP_SSH_PASS\"\n")
        return self.askpass_script

    def _find_ssh_bin(self) -> str:
        found = shutil.which("ssh")
        if not found:
            raise RuntimeError("OpenSSH client (`ssh`) is not installed on the Hub host")
        return found

    def _save_configs(self) -> None:
        self.store.set_hub_setting(self.SETTING_KEY, self._configs)

    def _pid_file_for(self, key: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in key)
        return self.tunnel_dir / f"tunnel-{safe}.pid"

    def _reap_orphan_pidfile(self, key: str) -> None:
        import signal
        pf = self._pid_file_for(key)
        if not pf.is_file():
            return
        try:
            pid = int(pf.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pf.unlink(missing_ok=True)
            return
        cmdline_file = Path(f"/proc/{pid}/cmdline")
        is_our_ssh = True
        if cmdline_file.is_file():
            try:
                raw_cmd = cmdline_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                is_our_ssh = ("ssh" in raw_cmd and "127.0.0.1:" in raw_cmd)
            except OSError:
                is_our_ssh = False
        if is_our_ssh and pid > 1:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(15):
                    time.sleep(0.05)
                    os.kill(pid, 0)
            except OSError:
                pass
        pf.unlink(missing_ok=True)

    def _check_live_tunnel_pid(self, key: str, expected_local_port: int) -> int | None:
        pf = self._pid_file_for(key)
        if not pf.is_file():
            return None
        try:
            pid = int(pf.read_text(encoding="utf-8").strip())
            if pid <= 1:
                return None
            os.kill(pid, 0)
        except (OSError, ValueError):
            return None
        cmdline_file = Path(f"/proc/{pid}/cmdline")
        if cmdline_file.is_file():
            try:
                raw_cmd = cmdline_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                if "ssh" not in raw_cmd or f"127.0.0.1:{expected_local_port}:" not in raw_cmd:
                    return None
            except OSError:
                return None
        return pid if _is_local_port_open(expected_local_port) else None

    def restore_persisted(self) -> None:
        saved = self.store.get_hub_setting(self.SETTING_KEY)
        if not isinstance(saved, dict) or not saved:
            return
        nodes_by_id = {n["node_id"]: n for n in self.store.list_nodes(include_secret=True)}
        dirty = False
        with self._lock:
            for node_id, cfg in list(saved.items()):
                if node_id not in nodes_by_id or not isinstance(cfg, dict):
                    continue
                if node_id in self._workers:
                    continue
                try:
                    saved_port = int(cfg["local_port"])
                    live_pid = self._check_live_tunnel_pid(node_id, saved_port)
                    if live_pid:
                        spec = parse_ssh_command(str(cfg["ssh_command"]))
                        worker = _TunnelWorker(
                            ssh_bin=self._find_ssh_bin(),
                            askpass_script=self._ensure_askpass(),
                            pid_file=self._pid_file_for(node_id),
                            adopted_pid=live_pid,
                            spec=spec,
                            ssh_password=str(cfg.get("ssh_password") or ""),
                            local_port=saved_port,
                            remote_port=int(cfg["remote_port"]),
                        )
                        self._workers[node_id] = worker
                        worker.start(wait_ready=False)
                    else:
                        worker = self._start_for_key(
                            node_id,
                            ssh_command=str(cfg["ssh_command"]),
                            ssh_password=str(cfg.get("ssh_password") or ""),
                            remote_port=int(cfg["remote_port"]),
                            preferred_local_port=saved_port,
                            wait_ready=False,
                            persist=False,
                        )
                    updated_cfg = {**cfg, "local_port": int(worker.local_port)}
                    self._configs[node_id] = updated_cfg
                    if updated_cfg["local_port"] != cfg.get("local_port"):
                        dirty = True
                    node_rec = nodes_by_id[node_id]
                    scheme = "https" if str(node_rec["api_url"]).startswith("https://") else "http"
                    expected_url = f"{scheme}://127.0.0.1:{worker.local_port}"
                    if node_rec["api_url"] != expected_url:
                        self.store.upsert_node(
                            node_id=node_id,
                            api_url=expected_url,
                            node_instance_id=node_rec["node_instance_id"],
                            token=node_rec["token"],
                            description=node_rec["description"],
                            info=node_rec.get("last_info"),
                        )
                except Exception:
                    self._configs[node_id] = cfg
            if dirty:
                self._save_configs()

    def _reserved_ports(self, exclude_key: str = "") -> set[int]:
        ports: set[int] = set()
        for k, w in self._workers.items():
            if k != exclude_key:
                ports.add(w.local_port)
        for k, c in self._configs.items():
            if k != exclude_key and isinstance(c.get("local_port"), int):
                ports.add(c["local_port"])
        return ports

    def _start_for_key(
        self,
        key: str,
        *,
        ssh_command: str,
        ssh_password: str = "",
        remote_port: int,
        preferred_local_port: int | None = None,
        wait_ready: bool = True,
        persist: bool = True,
    ) -> _TunnelWorker:
        spec = parse_ssh_command(ssh_command)
        ssh_bin = self._find_ssh_bin()
        askpass = self._ensure_askpass()
        with self._lock:
            old = self._workers.pop(key, None)
            if old is not None:
                old.stop()
            self._reap_orphan_pidfile(key)
            prev_port = preferred_local_port or (self._configs.get(key) or {}).get("local_port")
            local_port = allocate_local_port(prev_port, reserved=self._reserved_ports(exclude_key=key))
            worker = _TunnelWorker(
                ssh_bin=ssh_bin,
                askpass_script=askpass,
                pid_file=self._pid_file_for(key),
                spec=spec,
                ssh_password=ssh_password,
                local_port=local_port,
                remote_port=remote_port,
            )
            self._workers[key] = worker

        try:
            worker.start(wait_ready=wait_ready)
        except Exception:
            with self._lock:
                if self._workers.get(key) is worker:
                    self._workers.pop(key, None)
            raise

        if persist:
            with self._lock:
                self._configs[key] = {
                    "ssh_command": ssh_command.strip(),
                    "ssh_password": ssh_password,
                    "remote_port": int(remote_port),
                    "local_port": int(local_port),
                    "target": spec["target"],
                    "ssh_port": spec["port"] or 22,
                }
                self._save_configs()
        return worker

    def open_staging_tunnel(
        self,
        *,
        ssh_command: str,
        ssh_password: str = "",
        remote_port: int,
        preferred_local_port: int | None = None,
    ) -> tuple[str, _TunnelWorker]:
        staging_key = f"__staging_{int(time.monotonic() * 1000)}"
        worker = self._start_for_key(
            staging_key,
            ssh_command=ssh_command,
            ssh_password=ssh_password,
            remote_port=remote_port,
            preferred_local_port=preferred_local_port,
            wait_ready=True,
            persist=False,
        )
        return staging_key, worker

    def commit_staging_tunnel(self, staging_key: str, node_id: str, *, ssh_command: str, ssh_password: str, remote_port: int) -> dict:
        spec = parse_ssh_command(ssh_command)
        with self._lock:
            worker = self._workers.pop(staging_key, None)
            if worker is None:
                raise RuntimeError("Staging SSH tunnel disappeared")
            old = self._workers.pop(node_id, None)
            if old is not None and old is not worker:
                old.stop()
            worker.pid_file = self._pid_file_for(node_id)
            if worker.proc is not None and getattr(worker.proc, "pid", None):
                try:
                    worker.pid_file.write_text(str(worker.proc.pid), encoding="utf-8")
                except OSError:
                    pass
            self._workers[node_id] = worker
            meta = {
                "ssh_command": ssh_command.strip(),
                "ssh_password": ssh_password,
                "remote_port": int(remote_port),
                "local_port": int(worker.local_port),
                "target": spec["target"],
                "ssh_port": spec["port"] or 22,
            }
            self._configs[node_id] = meta
            self._save_configs()
            return self.tunnel_status(node_id) or {}

    def discard_staging_tunnel(self, staging_key: str) -> None:
        with self._lock:
            worker = self._workers.pop(staging_key, None)
        if worker is not None:
            worker.stop()
        self._reap_orphan_pidfile(staging_key)

    def get_tunnel_edit_info(self, node_id: str) -> dict:
        with self._lock:
            cfg = self._configs.get(node_id)
            st = self.tunnel_status(node_id)
            if not cfg and not st:
                return {
                    "enabled": False,
                    "ssh_command": "",
                    "has_password": False,
                    "connected": False,
                    "last_error": None,
                    "local_port": None,
                    "remote_port": 8787,
                }
            return {
                "enabled": True,
                "ssh_command": str((cfg or {}).get("ssh_command") or ""),
                "has_password": bool((cfg or {}).get("ssh_password")),
                "connected": bool(st and st.get("connected")),
                "last_error": st.get("last_error") if st else None,
                "local_port": st.get("local_port") if st else (cfg or {}).get("local_port"),
                "remote_port": int((st.get("remote_port") if st else None) or (cfg or {}).get("remote_port") or 8787),
            }

    def update_node_tunnel(
        self,
        node_id: str,
        *,
        ssh_command: str,
        ssh_password: str | None = None,
        clear_password: bool = False,
        remote_port: int | None = None,
    ) -> dict:
        clean_cmd = (ssh_command or "").strip()
        if not clean_cmd:
            self.remove_tunnel(node_id)
            return self.get_tunnel_edit_info(node_id)
        with self._lock:
            existing = dict(self._configs.get(node_id) or {})
        if clear_password:
            final_pw = ""
        elif ssh_password is not None and ssh_password != "":
            final_pw = str(ssh_password)
        else:
            final_pw = str(existing.get("ssh_password") or "")
        final_remote = int(remote_port or existing.get("remote_port") or 8787)
        pref_local = int(existing["local_port"]) if existing.get("local_port") else None
        self._start_for_key(
            node_id,
            ssh_command=clean_cmd,
            ssh_password=final_pw,
            remote_port=final_remote,
            preferred_local_port=pref_local,
            wait_ready=True,
            persist=True,
        )
        return self.get_tunnel_edit_info(node_id)

    def remove_tunnel(self, node_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(node_id, None)
            removed_cfg = self._configs.pop(node_id, None)
            if removed_cfg is not None:
                self._save_configs()
        if worker is not None:
            worker.stop()
        self._reap_orphan_pidfile(node_id)

    def tunnel_status(self, node_id: str) -> dict | None:
        with self._lock:
            cfg = self._configs.get(node_id)
            worker = self._workers.get(node_id)
            if not cfg and not worker:
                return None
            connected = False
            last_err = None
            local_port = cfg.get("local_port") if cfg else None
            remote_port = cfg.get("remote_port") if cfg else None
            if worker is not None:
                with worker.lock:
                    connected = worker.connected
                    last_err = worker.last_error
                    local_port = worker.local_port
                    remote_port = worker.remote_port
            return {
                "managed": True,
                "target": (cfg or {}).get("target") or (worker.spec["target"] if worker else ""),
                "ssh_port": (cfg or {}).get("ssh_port") or 22,
                "local_port": local_port,
                "remote_port": remote_port,
                "connected": connected,
                "last_error": last_err,
            }

    def stop_all(self, *, detach: bool = False) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop(detach=detach)

    def run_remote_script(self, node_id: str, script: str, *, timeout: float = 90.0) -> dict:
        with self._lock:
            cfg = dict(self._configs.get(node_id) or {})
        if not cfg or not cfg.get("ssh_command"):
            raise ValueError(f"Node {node_id!r} does not have a Hub-managed SSH connection; copy and run the command on the server directly")
        spec = parse_ssh_command(str(cfg["ssh_command"]))
        ssh_bin = self._find_ssh_bin()
        askpass = self._ensure_askpass()
        cmd = [
            ssh_bin,
            "-T",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=12",
        ]
        env = dict(os.environ)
        pw = str(cfg.get("ssh_password") or "")
        if pw:
            cmd.extend(["-o", "BatchMode=no", "-o", "NumberOfPasswordPrompts=1"])
            env["REXP_SSH_PASS"] = pw
            env["SSH_ASKPASS"] = str(askpass)
            env["SSH_ASKPASS_REQUIRE"] = "force"
            env.setdefault("DISPLAY", "rexp:0")
        else:
            cmd.extend(["-o", "BatchMode=yes"])
        if spec.get("port"):
            cmd.extend(["-p", str(spec["port"])])
        if spec.get("login_user"):
            cmd.extend(["-l", str(spec["login_user"])])
        if spec.get("jump"):
            cmd.extend(["-J", str(spec["jump"])])
        if spec.get("identity_file"):
            cmd.extend(["-i", str(spec["identity_file"])])
        cmd.extend([str(spec["target"]), "bash -s"])
        try:
            res = subprocess.run(
                cmd,
                input=script,
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Remote SSH command timed out after {int(timeout)}s") from exc
        except OSError as exc:
            raise RuntimeError(f"Failed to launch SSH command: {exc}") from exc
        return {
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "stdout": (res.stdout or "")[-4000:],
            "stderr": (res.stderr or "")[-2000:],
        }
