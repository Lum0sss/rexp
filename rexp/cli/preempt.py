"""CLI subcommands for `rexp preempt` (node daemon, Slurm hooks, borrow jobs, gate build)."""
from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import socket
import sys
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

from rexp.core.process import is_process_alive
from rexp.preempt.daemon import PreemptDaemon, control_request
from rexp.preempt.gate_build import DEFAULT_GATE_LIB_PATH, compile_gate_library
from rexp.preempt.models import PreemptConfig

preempt_app = typer.Typer(
    help="Event-driven transparent GPU borrowing & preemption (`rexp-preemptd`).",
    no_args_is_help=True,
)
_console = Console()

DEFAULT_CONTROL_SOCKET = "/run/rexp-preempt/control.sock"


def _resolve_socket(socket_path: Optional[str]) -> str:
    if socket_path:
        return socket_path
    env_sock = os.environ.get("REXP_PREEMPT_CONTROL_SOCK", "").strip()
    if env_sock:
        return env_sock
    return DEFAULT_CONTROL_SOCKET


def _emit_json(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _emit_json_error(code: str, error: str) -> None:
    typer.echo(json.dumps({"ok": False, "code": str(code), "error": str(error)}, ensure_ascii=False))


def _validate_timeout(timeout_s: float, *, json_output: bool = False) -> float:
    """Validate that a CLI `--timeout` value is strictly positive and finite (exit 2 on violation)."""
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        msg = f"Invalid --timeout value: must be > 0, got {timeout_s!r}"
        if json_output:
            _emit_json_error("INVALID_ARGS", msg)
        else:
            typer.echo(msg, err=True)
        raise typer.Exit(code=2)
    return float(timeout_s)


def _is_daemon_pid_confirmed_dead(socket_path: str | Path | None) -> bool:
    """Return True ONLY when the daemon PID recorded alongside `socket_path` is confirmed no longer alive."""
    if not socket_path:
        return False
    pid_file = Path(socket_path).parent / "rexp-preemptd.pid"
    if not pid_file.is_file():
        return False
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        pid = int(raw)
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    return not is_process_alive(pid)


def _classify_control_error(
    exc: BaseException,
    *,
    socket_path: str | Path | None = None,
    daemon_alive: bool | None = None,
) -> str:
    """Classify a control-socket exception into TIMEOUT_ERROR (live/uncertain daemon) vs TRANSPORT_ERROR (confirmed dead).

    ONLY `FileNotFoundError` (`ENOENT`) or `ConnectionRefusedError` (`ECONNREFUSED`) when the daemon PID
    is confirmed dead are classified as `TRANSPORT_ERROR`. Timeouts, `BlockingIOError` (`EAGAIN`), and
    `ConnectionRefusedError` while the daemon is alive (or unconfirmed) return `TIMEOUT_ERROR` (fail-closed).
    """
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "TIMEOUT_ERROR"
    if isinstance(exc, BlockingIOError):
        return "TIMEOUT_ERROR"
    err_no = getattr(exc, "errno", None)
    if err_no in (errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN)):
        return "TIMEOUT_ERROR"
    if isinstance(exc, FileNotFoundError) or err_no == errno.ENOENT:
        return "TRANSPORT_ERROR"
    if isinstance(exc, ConnectionRefusedError) or err_no == errno.ECONNREFUSED:
        if daemon_alive is False:
            return "TRANSPORT_ERROR"
        if daemon_alive is True:
            return "TIMEOUT_ERROR"
        return "TRANSPORT_ERROR" if _is_daemon_pid_confirmed_dead(socket_path) else "TIMEOUT_ERROR"
    return "TIMEOUT_ERROR"


def _call_daemon(
    socket_path: Optional[str],
    payload: dict,
    *,
    timeout_s: float = 30.0,
    json_output: bool = False,
) -> dict:
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
    sock = _resolve_socket(socket_path)
    try:
        resp = control_request(sock, payload, timeout_s=timeout_s)
    except (TimeoutError, socket.timeout) as exc:
        code = _classify_control_error(exc, socket_path=sock)
        msg = f"Timed out waiting for rexp-preemptd at {sock} after {timeout_s}s: {exc}"
        if json_output:
            _emit_json_error(code, msg)
        else:
            typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        code = _classify_control_error(exc, socket_path=sock)
        msg = f"Failed to contact rexp-preemptd at {sock}: {exc}"
        if json_output:
            _emit_json_error(code, msg)
        else:
            typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        code = _classify_control_error(exc, socket_path=sock)
        msg = f"Failed to contact rexp-preemptd at {sock}: {exc}"
        if json_output:
            _emit_json_error(code, msg)
        else:
            typer.echo(msg, err=True)
        raise typer.Exit(code=1) from exc
    if not resp.get("ok"):
        code = str(resp.get("code") or "DAEMON_ERROR")
        err = str(resp.get("error") or "unknown error")
        if json_output:
            _emit_json_error(code, err)
        else:
            typer.echo(f"rexp-preemptd error ({code}): {err}", err=True)
        raise typer.Exit(code=1)
    return resp


@preempt_app.command("daemon")
def run_daemon(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file for rexp-preemptd."),
    node_id: Optional[str] = typer.Option(None, "--node-id", help="Override node ID."),
    slurm_node: Optional[str] = typer.Option(None, "--slurm-node", help="Override Slurm node name."),
    gpu: Optional[List[int]] = typer.Option(None, "--gpu", help="Explicitly allowlist GPU index (repeatable)."),
    exclude_gpu: Optional[List[int]] = typer.Option(None, "--exclude-gpu", help="Exclude GPU index (repeatable)."),
    min_idle: Optional[float] = typer.Option(None, "--min-idle", help="Minimum continuous idle seconds before lending."),
    poll_interval: Optional[float] = typer.Option(None, "--poll-interval", help="Polling interval in seconds."),
    runtime_dir: Optional[str] = typer.Option(None, "--runtime-dir", help="Runtime socket & shm directory."),
    state_db: Optional[str] = typer.Option(None, "--state-db", help="SQLite WAL state database path."),
    borrow_log_dir: Optional[str] = typer.Option(None, "--borrow-log-dir", help="Borrower stdout/stderr log directory."),
    cuda_checkpoint_bin: Optional[str] = typer.Option(None, "--cuda-checkpoint-bin", help="Path to cuda-checkpoint."),
    gate_lib: Optional[str] = typer.Option(None, "--gate-lib", help="Path to librexp_gpu_gate.so."),
    gpu_probe_bin: Optional[str] = typer.Option(None, "--gpu-probe-bin", help="Path to nvidia-smi or probe binary."),
    no_systemd_scope: bool = typer.Option(False, "--no-systemd-scope", help="Disable systemd-run --scope isolation."),
) -> None:
    """Run the per-node `rexp-preemptd` daemon in the foreground."""
    cfg = PreemptConfig.from_yaml_file(config) if config else PreemptConfig()
    if node_id:
        cfg.node_id = node_id
    if slurm_node:
        cfg.slurm_node = slurm_node
    if gpu:
        cfg.enabled_gpus = list(gpu)
    if exclude_gpu:
        cfg.excluded_gpus = sorted(set([*cfg.excluded_gpus, *exclude_gpu]))
    if min_idle is not None:
        cfg.min_idle_s = max(1.0, float(min_idle))
    if poll_interval is not None:
        cfg.poll_interval_s = max(0.1, float(poll_interval))
    if runtime_dir:
        cfg.runtime_dir = runtime_dir
    if state_db:
        cfg.state_db_path = state_db
    if borrow_log_dir:
        cfg.borrow_log_dir = borrow_log_dir
    if cuda_checkpoint_bin:
        cfg.cuda_checkpoint_bin = cuda_checkpoint_bin
    if gate_lib:
        cfg.gate_lib_path = gate_lib
    if gpu_probe_bin:
        cfg.gpu_probe_bin = gpu_probe_bin
    if no_systemd_scope:
        cfg.use_systemd_scope = False

    daemon = PreemptDaemon(cfg)
    daemon.serve_forever()


@preempt_app.command("status")
def cmd_status(
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Query live status of the local `rexp-preemptd` daemon."""
    resp = _call_daemon(socket_path, {"action": "STATUS"}, json_output=json_output)
    data = resp.get("data") or {}
    if json_output:
        _emit_json(data)
        return

    table = Table(title=f"REXP Preempt Node: {data.get('nodeId', '?')} ({data.get('isolationMode', '?')})")
    table.add_column("GPU", justify="right")
    table.add_column("State")
    table.add_column("Eligible")
    table.add_column("Owner Job")
    table.add_column("Borrower")
    table.add_column("Last Reclaim")
    for g in data.get("gpus") or []:
        table.add_row(
            str(g.get("index")),
            str(g.get("state")),
            "yes" if g.get("eligible") else f"no ({g.get('disabledReason') or ''})",
            str(g.get("ownerJobId") or "-"),
            str(g.get("borrowerName") or g.get("borrowerJobId") or "-"),
            f"{g['lastReclaimMs']}ms" if g.get("lastReclaimMs") is not None else "-",
        )
    _console.print(table)


@preempt_app.command("reclaim")
def cmd_reclaim(
    gpu: int = typer.Option(..., "--gpu", help="GPU index to reclaim."),
    reason: str = typer.Option("cli_reclaim", "--reason", help="Reclaim reason."),
    trigger: str = typer.Option("cli", "--trigger", help="Reclaim trigger label."),
    timeout: float = typer.Option(30.0, "--timeout", help="Socket timeout in seconds."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Synchronously reclaim a borrowed GPU (freeze/evict borrower & restore owner if lent)."""
    valid_timeout = _validate_timeout(timeout, json_output=json_output)
    resp = _call_daemon(
        socket_path,
        {"action": "RECLAIM", "gpu_index": gpu, "reason": reason, "trigger": trigger},
        timeout_s=valid_timeout,
        json_output=json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if err_val == "owner_restore_failed" or (not data.get("reclaimed") and err_val):
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "RECLAIM_FAILED"
        if json_output:
            typer.echo(
                json.dumps(
                    {"ok": False, "code": code, "error": str(err_val), "data": data},
                    ensure_ascii=False,
                )
            )
        else:
            typer.echo(f"GPU {gpu} reclaim failed ({code}): {err_val}", err=True)
        raise typer.Exit(code=1)
    if json_output:
        _emit_json(data)
    else:
        typer.echo(
            f"GPU {gpu}: reclaimed={data.get('reclaimed')} state={data.get('state')} durationMs={data.get('durationMs')}"
        )


@preempt_app.command("release")
def cmd_release(
    gpu: int = typer.Option(..., "--gpu", help="GPU index to release."),
    job_id: Optional[str] = typer.Option(None, "--job-id", help="Optional Slurm owner job ID."),
    trigger: Optional[str] = typer.Option(None, "--trigger", help="Release trigger label (e.g. slurm_epilog, slurm_prolog, cli)."),
    timeout: float = typer.Option(30.0, "--timeout", help="Socket timeout in seconds."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Release an owner registration on a GPU (called by Slurm Epilog or Hub)."""
    valid_timeout = _validate_timeout(timeout, json_output=json_output)
    if trigger is not None:
        eff_trigger = trigger
    elif os.environ.get("SLURM_JOB_GPUS") and job_id and os.environ.get("SLURM_JOB_ID") == job_id:
        eff_trigger = "slurm_epilog"
    else:
        eff_trigger = "cli"
    resp = _call_daemon(
        socket_path,
        {"action": "RELEASE", "gpu_index": gpu, "job_id": job_id, "trigger": eff_trigger},
        timeout_s=valid_timeout,
        json_output=json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if err_val == "owner_restore_failed" or (not data.get("released") and err_val):
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "RELEASE_FAILED"
        if json_output:
            typer.echo(
                json.dumps(
                    {"ok": False, "code": code, "error": str(err_val), "data": data},
                    ensure_ascii=False,
                )
            )
        else:
            typer.echo(f"GPU {gpu} release failed ({code}): {err_val}", err=True)
        raise typer.Exit(code=1)
    if json_output:
        _emit_json(data)
    else:
        typer.echo(f"GPU {gpu}: released={data.get('released')} state={data.get('state')}")


@preempt_app.command("register-owner")
def cmd_register_owner(
    job_id: str = typer.Option(..., "--job-id", help="Slurm job ID."),
    gpu: int = typer.Option(..., "--gpu", help="Physical or Slurm GPU index."),
    uid: Optional[int] = typer.Option(None, "--uid", help="Numeric OS UID of job owner."),
    pid: Optional[int] = typer.Option(None, "--pid", help="Optional known owner PID."),
    gpu_count: int = typer.Option(1, "--gpu-count", help="Number of GPUs allocated to job on this node."),
    nnodes: int = typer.Option(1, "--nnodes", help="Number of Slurm nodes allocated to job."),
    reserved_only: bool = typer.Option(False, "--reserved-only", help="Reserve GPU for owner without enabling lending."),
    timeout: float = typer.Option(10.0, "--timeout", help="Socket timeout in seconds."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Register a Slurm owner job and create its read-only gate shm file (or reserve multi-GPU allocations)."""
    valid_timeout = _validate_timeout(timeout, json_output=json_output)
    eff_uid = uid if uid is not None else (os.getuid() if hasattr(os, "getuid") else 0)
    resp = _call_daemon(
        socket_path,
        {
            "action": "REGISTER_OWNER",
            "job_id": job_id,
            "gpu_index": gpu,
            "uid": eff_uid,
            "pid": pid,
            "gpu_count": gpu_count,
            "nnodes": nnodes,
            "reserved_only": reserved_only,
        },
        timeout_s=valid_timeout,
        json_output=json_output,
    )
    data = resp.get("data") or {}
    if json_output:
        _emit_json(data)
    else:
        typer.echo(
            f"Registered owner job={job_id} gpu={gpu} shm={data.get('shmPath')} sock={data.get('gateSock')}"
        )


@preempt_app.command("submit-borrow")
def cmd_submit_borrow(
    name: Optional[str] = typer.Option(None, "--name", help="Borrowable job name."),
    command: Optional[str] = typer.Option(None, "--command", help="Single-GPU shell command to execute."),
    gpu: Optional[int] = typer.Option(None, "--gpu", help="Optional pinned GPU index."),
    workdir: Optional[str] = typer.Option(None, "--workdir", help="Optional working directory."),
    log_path: Optional[str] = typer.Option(None, "--log-path", help="Optional log path inside borrow log dir."),
    user: Optional[str] = typer.Option(None, "--user", help="Submitting username."),
    auto_requeue: bool = typer.Option(True, "--auto-requeue/--no-auto-requeue", help="Requeue if freeze falls back to eviction."),
    env: Optional[List[str]] = typer.Option(None, "--env", help="KEY=VAL environment override (repeatable)."),
    json_stdin: bool = typer.Option(False, "--json-stdin", help="Read JSON submit payload from stdin (avoids argv secret exposure)."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Submit a single-GPU freezable borrow job to `rexp-preemptd`."""
    if json_stdin:
        raw_stdin = sys.stdin.read()
        try:
            body = json.loads(raw_stdin) if raw_stdin.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("JSON stdin payload must be an object")
        except Exception as exc:
            msg = f"Invalid --json-stdin payload: {exc}"
            if json_output:
                _emit_json_error("INVALID_ARGS", msg)
            else:
                typer.echo(msg, err=True)
            raise typer.Exit(code=2) from exc
        payload: dict[str, object] = dict(body)
        payload["action"] = "SUBMIT_BORROW"
    else:
        if not name or not command:
            msg = "--name and --command are required unless --json-stdin is set"
            if json_output:
                _emit_json_error("INVALID_ARGS", msg)
            else:
                typer.echo(msg, err=True)
            raise typer.Exit(code=2)
        env_dict: dict[str, str] = {}
        for item in env or []:
            if "=" not in item:
                msg = f"Invalid --env entry (expected KEY=VAL): {item}"
                if json_output:
                    _emit_json_error("INVALID_ARGS", msg)
                else:
                    typer.echo(msg, err=True)
                raise typer.Exit(code=2)
            k, v = item.split("=", 1)
            env_dict[k] = v
        payload = {
            "action": "SUBMIT_BORROW",
            "name": name,
            "command": command,
            "gpu_index": gpu,
            "workdir": workdir,
            "log_path": log_path,
            "user": user,
            "auto_requeue": auto_requeue,
            "env": env_dict,
        }
    resp = _call_daemon(socket_path, payload, json_output=json_output)
    data = resp.get("data") or {}
    if json_output:
        _emit_json(data)
    else:
        typer.echo(
            f"Submitted borrow job {data.get('borrowId')} ({data.get('name')}) state={data.get('state')} gpu={data.get('gpuIndex')}"
        )


@preempt_app.command("cancel-borrow")
def cmd_cancel_borrow(
    borrow_id: str = typer.Argument(..., help="Borrow job ID to cancel safely."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Cancel a borrowable job safely (enforcing suspend-before-kill)."""
    resp = _call_daemon(socket_path, {"action": "CANCEL_BORROW", "borrow_id": borrow_id}, json_output=json_output)
    data = resp.get("data") or {}
    if json_output:
        _emit_json(data)
    else:
        typer.echo(
            f"Cancelled {borrow_id}: state={data.get('state')} suspendBeforeKill={data.get('suspendBeforeKill')}"
        )


@preempt_app.command("borrow-logs")
def cmd_borrow_logs(
    borrow_id: str = typer.Argument(..., help="Borrow job ID."),
    lines: int = typer.Option(200, "--lines", "-n", help="Trailing lines to return."),
    socket_path: Optional[str] = typer.Option(None, "--socket", help="Path to control.sock."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Tail stdout/stderr logs for a borrowable job."""
    resp = _call_daemon(
        socket_path,
        {"action": "BORROW_LOGS", "borrow_id": borrow_id, "lines": lines},
        json_output=json_output,
    )
    data = resp.get("data") or {}
    if json_output:
        _emit_json(data)
    else:
        typer.echo(data.get("content") or "")


@preempt_app.command("build-gate")
def cmd_build_gate(
    out: Path = typer.Option(Path(DEFAULT_GATE_LIB_PATH), "--out", "-o", help="Output .so path."),
    compiler: str = typer.Option("gcc", "--compiler", help="C compiler binary."),
    json_output: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Compile `librexp_gpu_gate.c` into `librexp_gpu_gate.so` with `-Wall -Wextra -Werror`."""
    try:
        built = compile_gate_library(out, compiler=compiler)
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if json_output:
        _emit_json({"ok": True, "path": str(built)})
    else:
        typer.echo(f"Built {built}")
