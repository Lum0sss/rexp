"""Built-in node daemon lifecycle commands (`rexp api restart` / `rexp api upgrade`).

Persists and auto-discovers the node's startup configuration (`/opt/rexp-lab/deploy.json`)
so administrators never have to re-type or remember startup flags.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from rexp.core.process import is_process_alive


def _runtime_root_from_executable() -> Path:
    # Typical layout: /opt/rexp-lab/runtime/bin/python -> runtime_root = /opt/rexp-lab
    exe = Path(sys.executable).resolve()
    if len(exe.parents) >= 3 and exe.parents[1].name == "runtime":
        return exe.parents[2]
    return Path("/opt/rexp-lab")


def _discover_running_platform_root() -> str:
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return ""
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "rexp" not in cmd or "api serve" not in cmd:
                continue
            raw_env = (entry / "environ").read_bytes().split(b"\x00")
            for item in raw_env:
                if item.startswith(b"PLATFORM_ROOT="):
                    val = item.split(b"=", 1)[1].decode("utf-8", errors="ignore").strip()
                    if val and Path(val).is_dir():
                        return val
        except OSError:
            continue
    return ""


def _discover_systemd_unit(service_default: str = "rexp-lab-node") -> tuple[str, str, str, int, bool, bool]:
    unit_file = Path(f"/etc/systemd/system/{service_default}.service")
    if not unit_file.is_file():
        return service_default, "", "127.0.0.1", 8787, True, False
    text = unit_file.read_text(encoding="utf-8", errors="ignore")
    data_dir = ""
    m_root = re.search(r"^Environment=PLATFORM_ROOT=(.+)$", text, re.MULTILINE)
    if m_root:
        data_dir = m_root.group(1).strip().strip('"')
    m_host = re.search(r"--host\s+(\S+)", text)
    host = m_host.group(1) if m_host else "127.0.0.1"
    m_port = re.search(r"--port\s+(\d+)", text)
    port = int(m_port.group(1)) if m_port else 8787
    allow_http = "--allow-http" in text
    start_sched = "--start-scheduler" in text
    return service_default, data_dir, host, port, allow_http, start_sched


def load_or_discover_deploy_config(runtime_dir: str | Path | None = None) -> dict:
    rt = Path(runtime_dir).resolve() if runtime_dir else _runtime_root_from_executable()
    manifest = rt / "deploy.json"
    if manifest.is_file():
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("data"):
                return saved
        except (OSError, ValueError):
            pass

    service, unit_data, host, port, allow_http, start_sched = _discover_systemd_unit()
    data_dir = (
        os.environ.get("PLATFORM_ROOT")
        or unit_data
        or _discover_running_platform_root()
        or ("/srv/rexp-lab" if Path("/srv/rexp-lab/.platform/lab-control.json").is_file() else "")
    )
    if not data_dir:
        raise RuntimeError(
            "Could not locate existing node data directory. Pass `--root <DIR>` once so REXP can save it."
        )

    data_path = Path(data_dir)
    start_sh = data_path / ".platform" / "start-daemon.sh"
    if start_sh.is_file():
        sh_text = start_sh.read_text(encoding="utf-8", errors="ignore")
        m_host = re.search(r"--host\s+(\S+)", sh_text)
        if m_host:
            host = m_host.group(1)
        m_port = re.search(r"--port\s+(\d+)", sh_text)
        if m_port:
            port = int(m_port.group(1))
        allow_http = "--allow-http" in sh_text
        start_sched = "--start-scheduler" in sh_text

    node_id = "rexp-node"
    pcfg_file = data_path / "configs" / "platform.yaml"
    if pcfg_file.is_file():
        try:
            import yaml
            pcfg = yaml.safe_load(pcfg_file.read_text(encoding="utf-8")) or {}
            if pcfg.get("node_id"):
                node_id = str(pcfg["node_id"])
        except Exception:
            pass

    cloud_container = False
    ctrl_file = data_path / ".platform" / "lab-control.json"
    if ctrl_file.is_file():
        try:
            ctrl = json.loads(ctrl_file.read_text(encoding="utf-8"))
            cloud_container = bool(ctrl.get("cloud_container"))
            if ctrl.get("auto_start_scheduler") is not None:
                start_sched = bool(ctrl["auto_start_scheduler"])
        except Exception:
            pass

    source_dir = "/tmp/rexp-lab" if Path("/tmp/rexp-lab/.git").is_dir() else ""
    cfg = {
        "node_id": node_id,
        "data": str(data_path),
        "runtime": str(rt),
        "service": service,
        "host": host,
        "port": int(port),
        "allow_http": bool(allow_http),
        "cloud_container": bool(cloud_container),
        "start_scheduler": bool(start_sched),
        "enable_boot": bool(start_sched),
        "source_dir": source_dir,
    }
    save_deploy_config(cfg, runtime_dir=rt)
    return cfg


def save_deploy_config(cfg: dict, *, runtime_dir: str | Path | None = None) -> Path:
    rt = Path(runtime_dir or cfg.get("runtime") or _runtime_root_from_executable()).resolve()
    rt.mkdir(parents=True, exist_ok=True)
    target = rt / "deploy.json"
    tmp = target.with_suffix(".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    tmp.replace(target)
    return target


def _has_systemd() -> bool:
    return Path("/run/systemd/system").is_dir() and bool(shutil.which("systemctl"))


def restart_node_daemon(*, runtime_dir: str | Path | None = None) -> dict:
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        raise PermissionError("Run `rexp api restart` as root (e.g. `sudo /opt/rexp-lab/runtime/bin/rexp api restart`)")
    cfg = load_or_discover_deploy_config(runtime_dir)
    service = str(cfg.get("service") or "rexp-lab-node")
    data_dir = Path(str(cfg["data"]))

    if _has_systemd() and Path(f"/etc/systemd/system/{service}.service").is_file():
        subprocess.run(["systemctl", "restart", service], check=True, timeout=30)
        return {"ok": True, "mode": "systemd", "service": service, "node_id": cfg["node_id"], "port": cfg["port"], "data": str(data_dir)}

    start_sh = data_dir / ".platform" / "start-daemon.sh"
    if not start_sh.is_file():
        raise FileNotFoundError(f"Daemon launcher script not found at {start_sh}; run `rexp api upgrade` once to generate it.")
    pid_file = data_dir / ".platform" / "node-daemon.pid"
    if pid_file.is_file():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if old_pid > 1:
                os.kill(old_pid, signal.SIGTERM)
                for _ in range(40):
                    time.sleep(0.25)
                    if not is_process_alive(old_pid):
                        break
        except (OSError, ValueError):
            pass
    log_path = data_dir / ".platform" / "node-daemon.log"
    with log_path.open("ab") as log_f:
        proc = subprocess.Popen(
            ["bash", str(start_sh)],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    return {"ok": True, "mode": "container", "pid": proc.pid, "node_id": cfg["node_id"], "port": cfg["port"], "data": str(data_dir)}


def upgrade_node_daemon(
    *,
    root_dir: str | None = None,
    node_id: str | None = None,
    cloud_container: bool | None = None,
    auto_start: bool | None = None,
    repo_url: str = "https://github.com/Lum0sss/rexp.git",
    runtime_dir: str | Path | None = None,
) -> dict:
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        raise PermissionError("Run `rexp api upgrade` as root (e.g. `sudo /opt/rexp-lab/runtime/bin/rexp api upgrade`)")
    cfg = load_or_discover_deploy_config(runtime_dir)
    src_dir = Path(str(cfg.get("source_dir") or "/tmp/rexp-lab"))
    if not (src_dir / ".git").is_dir():
        src_dir = Path("/tmp/rexp-lab")

    if (src_dir / ".git").is_dir():
        git_cmd = f"git -C '{src_dir}' -c http.version=HTTP/1.1 pull --ff-only"
    else:
        if src_dir.exists():
            shutil.rmtree(src_dir)
        git_cmd = f"git -c http.version=HTTP/1.1 clone '{repo_url}' '{src_dir}'"

    if Path("/etc/network_turbo").is_file():
        shell_pull = f"source /etc/network_turbo && {git_cmd}"
    else:
        shell_pull = git_cmd

    pull_res = subprocess.run(["bash", "-c", shell_pull], capture_output=True, text=True, timeout=90)
    if pull_res.returncode != 0:
        raise RuntimeError(f"git sync failed: {(pull_res.stderr or pull_res.stdout).strip()}")

    eff_node_id = (node_id or "").strip() or str(cfg["node_id"])
    eff_root = (root_dir or "").strip() or str(cfg["data"])
    eff_cloud = bool(cfg.get("cloud_container")) if cloud_container is None else bool(cloud_container)
    eff_auto = bool(cfg.get("start_scheduler")) if auto_start is None else bool(auto_start)

    installer = src_dir / "tools" / "lab-node" / "install-lab-node.sh"
    args = [
        "bash",
        str(installer),
        "--node-id", eff_node_id,
        "--root", eff_root,
        "--runtime", str(cfg["runtime"]),
        "--service", str(cfg.get("service") or "rexp-lab-node"),
        "--host", str(cfg.get("host") or "127.0.0.1"),
        "--port", str(cfg["port"]),
        "--emit-code",
    ]
    if cfg.get("allow_http", True):
        args.append("--allow-http")
    if eff_cloud:
        args.append("--cloud-container")
    if eff_auto:
        args.extend(["--start-scheduler", "--enable-boot"])

    inst_res = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if inst_res.returncode != 0:
        raise RuntimeError(f"node upgrade failed: {(inst_res.stderr or inst_res.stdout).strip()[-1000:]}")

    updated_cfg = load_or_discover_deploy_config(cfg["runtime"])
    return {
        "ok": True,
        "config": updated_cfg,
        "output": (inst_res.stdout or "").strip()[-1500:],
    }
