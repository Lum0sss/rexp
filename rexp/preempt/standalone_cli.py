"""Zero-dependency stdlib CLI for `rexp preempt` (container & node standalone entrypoint).

Supports `python3 -m rexp.preempt.standalone_cli [preempt] <subcommand> ...` using ONLY
Python stdlib + `rexp.preempt.*` (zero `typer`, zero `rich`, zero `fastapi`, zero `pydantic`).

Exit codes (contract with `tools/slurm-preempt/prolog.sh` and Hub SSH bridge):
  0 - success
  1 - daemon/application failure (e.g. DAEMON_ERROR, OWNER_RESTORE_FAILED, RECLAIM_FAILED)
  2 - invalid CLI arguments / payload (INVALID_ARGS)
  3 - timeout / live-or-uncertain daemon socket failure (TIMEOUT_ERROR; fail-closed)
  4 - confirmed dead / missing socket transport failure (TRANSPORT_ERROR; fail-open)
"""
from __future__ import annotations

import argparse
import errno
import json
import logging
import math
import os
from pathlib import Path
import socket
import sys
from typing import Any, NoReturn, Sequence

from rexp.preempt.daemon import PreemptDaemon, _pid_alive, control_request
from rexp.preempt.gate_build import DEFAULT_GATE_LIB_PATH, compile_gate_library
from rexp.preempt.models import PreemptConfig

DEFAULT_CONTROL_SOCKET = "/run/rexp-preempt/control.sock"

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_INVALID_ARGS = 2
EXIT_TIMEOUT = 3
EXIT_TRANSPORT = 4


def _resolve_socket(socket_path: str | None) -> str:
    if socket_path:
        return socket_path
    env_sock = os.environ.get("REXP_PREEMPT_CONTROL_SOCK", "").strip()
    if env_sock:
        return env_sock
    return DEFAULT_CONTROL_SOCKET


def _emit_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _emit_json_error(code: str, error: str, *, data: object | None = None) -> None:
    body: dict[str, object] = {"ok": False, "code": str(code), "error": str(error)}
    if data is not None:
        body["data"] = data
    print(json.dumps(body, ensure_ascii=False))


def _validate_timeout(timeout_s: float, *, json_output: bool = False) -> float:
    """Validate that a CLI `--timeout` value is strictly positive and finite (exit 2 on violation)."""
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        msg = f"Invalid --timeout value: must be > 0, got {timeout_s!r}"
        if json_output:
            _emit_json_error("INVALID_ARGS", msg)
        else:
            print(msg, file=sys.stderr)
        raise SystemExit(EXIT_INVALID_ARGS)
    return float(timeout_s)


def _is_daemon_pid_confirmed_dead(socket_path: str | Path | None) -> bool:
    """Return True ONLY when the daemon PID recorded alongside `socket_path` is confirmed dead."""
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
    return not _pid_alive(pid)


def _classify_control_error(
    exc: BaseException,
    *,
    socket_path: str | Path | None = None,
    daemon_alive: bool | None = None,
) -> str:
    """Classify a control-socket exception into TIMEOUT_ERROR vs TRANSPORT_ERROR.

    ONLY `FileNotFoundError` (`ENOENT`) or `ConnectionRefusedError` (`ECONNREFUSED`) when the
    daemon PID is confirmed dead are classified as `TRANSPORT_ERROR`. Timeouts,
    `BlockingIOError` (`EAGAIN`), and `ConnectionRefusedError` while the daemon is alive (or
    unconfirmed) return `TIMEOUT_ERROR` (fail-closed).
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


def _exit_code_for_error(code: str) -> int:
    if code == "TIMEOUT_ERROR":
        return EXIT_TIMEOUT
    if code == "TRANSPORT_ERROR":
        return EXIT_TRANSPORT
    if code == "INVALID_ARGS":
        return EXIT_INVALID_ARGS
    return EXIT_FAILURE


def _call_daemon(
    socket_path: str | None,
    payload: dict[str, Any],
    *,
    timeout_s: float = 30.0,
    json_output: bool = False,
) -> dict[str, Any]:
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
            print(msg, file=sys.stderr)
        raise SystemExit(_exit_code_for_error(code)) from exc
    except Exception as exc:
        code = _classify_control_error(exc, socket_path=sock)
        msg = f"Failed to contact rexp-preemptd at {sock}: {exc}"
        if json_output:
            _emit_json_error(code, msg)
        else:
            print(msg, file=sys.stderr)
        raise SystemExit(_exit_code_for_error(code)) from exc

    if not resp.get("ok"):
        code = str(resp.get("code") or "DAEMON_ERROR")
        err = str(resp.get("error") or "unknown error")
        if json_output:
            _emit_json_error(code, err)
        else:
            print(f"rexp-preemptd error ({code}): {err}", file=sys.stderr)
        raise SystemExit(EXIT_FAILURE)
    return resp


class _StandaloneArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits structured JSON errors when `--json` is requested."""

    def __init__(self, *args: Any, json_hint: bool = False, **kwargs: Any) -> None:
        self._json_hint = json_hint
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        if self._json_hint:
            _emit_json_error("INVALID_ARGS", message)
            raise SystemExit(EXIT_INVALID_ARGS)
        super().error(message)


def _format_status_table(data: dict[str, Any]) -> str:
    header = f"REXP Preempt Node: {data.get('nodeId', '?')} ({data.get('isolationMode', '?')})"
    cols = ("GPU", "State", "Eligible", "Owner Job", "Borrower", "Last Reclaim")
    rows: list[tuple[str, ...]] = []
    for g in data.get("gpus") or []:
        elig = "yes" if g.get("eligible") else f"no ({g.get('disabledReason') or ''})"
        last_ms = f"{g['lastReclaimMs']}ms" if g.get("lastReclaimMs") is not None else "-"
        rows.append(
            (
                str(g.get("index")),
                str(g.get("state")),
                elig,
                str(g.get("ownerJobId") or "-"),
                str(g.get("borrowerName") or g.get("borrowerJobId") or "-"),
                last_ms,
            )
        )
    widths = [len(c) for c in cols]
    for r in rows:
        for idx, cell in enumerate(r):
            widths[idx] = max(widths[idx], len(cell))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [header, fmt.format(*cols), fmt.format(*("-" * w for w in widths))]
    for r in rows:
        lines.append(fmt.format(*r))
    return "\n".join(lines)


def _cmd_daemon(args: argparse.Namespace) -> int:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    try:
        cfg = PreemptConfig.from_yaml_file(args.config) if args.config else PreemptConfig()
    except Exception as exc:
        print(f"Failed to load preempt config: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    if args.socket:
        cfg.control_socket = args.socket
    if args.node_id:
        cfg.node_id = args.node_id
    if args.slurm_node:
        cfg.slurm_node = args.slurm_node
    if args.gpu:
        cfg.enabled_gpus = list(args.gpu)
    if args.exclude_gpu:
        cfg.excluded_gpus = sorted(set([*cfg.excluded_gpus, *args.exclude_gpu]))
    if args.min_idle is not None:
        cfg.min_idle_s = max(1.0, float(args.min_idle))
    if args.poll_interval is not None:
        cfg.poll_interval_s = max(0.1, float(args.poll_interval))
    if args.runtime_dir:
        cfg.runtime_dir = args.runtime_dir
    if args.state_db:
        cfg.state_db_path = args.state_db
    if args.borrow_log_dir:
        cfg.borrow_log_dir = args.borrow_log_dir
    if args.cuda_checkpoint_bin:
        cfg.cuda_checkpoint_bin = args.cuda_checkpoint_bin
    if args.gate_lib:
        cfg.gate_lib_path = args.gate_lib
    if args.gpu_probe_bin:
        cfg.gpu_probe_bin = args.gpu_probe_bin
    if args.no_systemd_scope:
        cfg.use_systemd_scope = False

    daemon = PreemptDaemon(cfg)
    daemon.serve_forever()
    return EXIT_OK


def _cmd_status(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    resp = _call_daemon(
        args.socket,
        {"action": "STATUS"},
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    if args.json_output:
        _emit_json(data)
    else:
        print(_format_status_table(data))
    return EXIT_OK


def _cmd_reclaim(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    resp = _call_daemon(
        args.socket,
        {
            "action": "RECLAIM",
            "gpu_index": args.gpu,
            "reason": args.reason,
            "trigger": args.trigger,
        },
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if err_val == "owner_restore_failed" or (not data.get("reclaimed") and err_val):
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "RECLAIM_FAILED"
        if args.json_output:
            _emit_json_error(code, str(err_val), data=data)
        else:
            print(f"GPU {args.gpu} reclaim failed ({code}): {err_val}", file=sys.stderr)
        return EXIT_FAILURE
    if args.json_output:
        _emit_json(data)
    else:
        print(
            f"GPU {args.gpu}: reclaimed={data.get('reclaimed')} "
            f"state={data.get('state')} durationMs={data.get('durationMs')}"
        )
    return EXIT_OK


def _cmd_register_owner(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    eff_uid = args.uid if args.uid is not None else (os.getuid() if hasattr(os, "getuid") else 0)
    payload: dict[str, Any] = {
        "action": "REGISTER_OWNER",
        "job_id": args.job_id,
        "gpu_index": args.gpu,
        "uid": eff_uid,
        "pid": args.pid,
        "gpu_count": args.gpu_count,
        "nnodes": args.nnodes,
        "reserved_only": args.reserved_only,
    }
    if args.shm_path is not None:
        payload["shm_path"] = args.shm_path
    resp = _call_daemon(
        args.socket,
        payload,
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    if args.json_output:
        _emit_json(data)
    else:
        print(
            f"Registered owner job={args.job_id} gpu={args.gpu} "
            f"shm={data.get('shmPath')} sock={data.get('gateSock')}"
        )
    return EXIT_OK


def _cmd_release(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    if args.trigger is not None:
        eff_trigger = args.trigger
    elif (
        os.environ.get("SLURM_JOB_GPUS")
        and args.job_id
        and os.environ.get("SLURM_JOB_ID") == args.job_id
    ):
        eff_trigger = "slurm_epilog"
    else:
        eff_trigger = "cli"
    resp = _call_daemon(
        args.socket,
        {
            "action": "RELEASE",
            "gpu_index": args.gpu,
            "job_id": args.job_id,
            "trigger": eff_trigger,
        },
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if err_val == "owner_restore_failed" or (not data.get("released") and err_val):
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "RELEASE_FAILED"
        if args.json_output:
            _emit_json_error(code, str(err_val), data=data)
        else:
            print(f"GPU {args.gpu} release failed ({code}): {err_val}", file=sys.stderr)
        return EXIT_FAILURE
    if args.json_output:
        _emit_json(data)
    else:
        print(f"GPU {args.gpu}: released={data.get('released')} state={data.get('state')}")
    return EXIT_OK


def _cmd_prolog_claim(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    gpu_indices: list[int] = []
    if args.gpu:
        gpu_indices.extend(int(g) for g in args.gpu)
    if args.gpus:
        for tok in str(args.gpus).split(","):
            tok_clean = tok.strip()
            if not tok_clean:
                continue
            if not tok_clean.isdigit():
                msg = f"Invalid GPU index in --gpus: {tok_clean!r}"
                if args.json_output:
                    _emit_json_error("INVALID_ARGS", msg)
                else:
                    print(msg, file=sys.stderr)
                return EXIT_INVALID_ARGS
            gpu_indices.append(int(tok_clean))
    if not gpu_indices:
        msg = "At least one --gpu or --gpus value is required"
        if args.json_output:
            _emit_json_error("INVALID_ARGS", msg)
        else:
            print(msg, file=sys.stderr)
        return EXIT_INVALID_ARGS
    eff_uid = args.uid if args.uid is not None else (os.getuid() if hasattr(os, "getuid") else 0)
    eff_gpu_count = args.gpu_count if args.gpu_count is not None else len(gpu_indices)
    payload: dict[str, Any] = {
        "action": "PROLOG_CLAIM",
        "job_id": args.job_id,
        "gpu_indices": gpu_indices,
        "uid": eff_uid,
        "gpu_count": eff_gpu_count,
        "nnodes": args.nnodes,
        "reserved_only": args.reserved_only,
        "reason": args.reason or f"slurm_prolog:job_{args.job_id}",
        "trigger": args.trigger,
    }
    resp = _call_daemon(
        args.socket,
        payload,
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if not data.get("claimed") or err_val:
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "PROLOG_CLAIM_FAILED"
        if args.json_output:
            _emit_json_error(code, str(err_val or "prolog_claim_failed"), data=data)
        else:
            print(f"Prolog claim failed for job {args.job_id} ({code}): {err_val}", file=sys.stderr)
        return EXIT_FAILURE
    if args.json_output:
        _emit_json(data)
    else:
        print(f"Claimed {len(data.get('gpus') or [])} GPU(s) for job={args.job_id}")
    return EXIT_OK


def _cmd_release_by_job_id(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    resp = _call_daemon(
        args.socket,
        {
            "action": "RELEASE_BY_JOB_ID",
            "job_id": args.job_id,
            "trigger": args.trigger,
        },
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    err_val = data.get("error")
    if err_val == "owner_restore_failed" or (not data.get("released") and err_val):
        code = "OWNER_RESTORE_FAILED" if err_val == "owner_restore_failed" else "RELEASE_FAILED"
        if args.json_output:
            _emit_json_error(code, str(err_val), data=data)
        else:
            print(f"Job {args.job_id} release failed ({code}): {err_val}", file=sys.stderr)
        return EXIT_FAILURE
    if args.json_output:
        _emit_json(data)
    else:
        print(f"Job {args.job_id}: releasedGpus={data.get('releasedGpus')}")
    return EXIT_OK


def _cmd_submit_borrow(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    if args.json_stdin:
        raw_stdin = sys.stdin.read()
        try:
            body = json.loads(raw_stdin) if raw_stdin.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("JSON stdin payload must be an object")
        except Exception as exc:
            msg = f"Invalid --json-stdin payload: {exc}"
            if args.json_output:
                _emit_json_error("INVALID_ARGS", msg)
            else:
                print(msg, file=sys.stderr)
            return EXIT_INVALID_ARGS
        payload: dict[str, Any] = dict(body)
        payload["action"] = "SUBMIT_BORROW"
    else:
        if not args.name or not args.command:
            msg = "--name and --command are required unless --json-stdin is set"
            if args.json_output:
                _emit_json_error("INVALID_ARGS", msg)
            else:
                print(msg, file=sys.stderr)
            return EXIT_INVALID_ARGS
        env_dict: dict[str, str] = {}
        for item in args.env or []:
            if "=" not in item:
                msg = f"Invalid --env entry (expected KEY=VAL): {item}"
                if args.json_output:
                    _emit_json_error("INVALID_ARGS", msg)
                else:
                    print(msg, file=sys.stderr)
                return EXIT_INVALID_ARGS
            k, v = item.split("=", 1)
            env_dict[k] = v
        payload = {
            "action": "SUBMIT_BORROW",
            "name": args.name,
            "command": args.command,
            "gpu_index": args.gpu,
            "workdir": args.workdir,
            "log_path": args.log_path,
            "user": args.user,
            "auto_requeue": args.auto_requeue,
            "env": env_dict,
        }
    resp = _call_daemon(
        args.socket,
        payload,
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    if args.json_output:
        _emit_json(data)
    else:
        print(
            f"Submitted borrow job {data.get('borrowId')} ({data.get('name')}) "
            f"state={data.get('state')} gpu={data.get('gpuIndex')}"
        )
    return EXIT_OK


def _cmd_cancel_borrow(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    resp = _call_daemon(
        args.socket,
        {"action": "CANCEL_BORROW", "borrow_id": args.borrow_id},
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    if args.json_output:
        _emit_json(data)
    else:
        print(
            f"Cancelled {args.borrow_id}: state={data.get('state')} "
            f"suspendBeforeKill={data.get('suspendBeforeKill')}"
        )
    return EXIT_OK


def _cmd_borrow_logs(args: argparse.Namespace) -> int:
    valid_timeout = _validate_timeout(args.timeout, json_output=args.json_output)
    resp = _call_daemon(
        args.socket,
        {"action": "BORROW_LOGS", "borrow_id": args.borrow_id, "lines": args.lines},
        timeout_s=valid_timeout,
        json_output=args.json_output,
    )
    data = resp.get("data") or {}
    if args.json_output:
        _emit_json(data)
    else:
        print(data.get("content") or "")
    return EXIT_OK


def _cmd_build_gate(args: argparse.Namespace) -> int:
    try:
        built = compile_gate_library(args.out, compiler=args.compiler)
    except Exception as exc:
        if args.json_output:
            _emit_json_error("BUILD_FAILED", str(exc))
        else:
            print(str(exc), file=sys.stderr)
        return EXIT_FAILURE
    if args.json_output:
        _emit_json({"ok": True, "path": str(built)})
    else:
        print(f"Built {built}")
    return EXIT_OK


def _build_parser(*, json_hint: bool = False) -> _StandaloneArgumentParser:
    parser = _StandaloneArgumentParser(
        prog="rexp preempt",
        description="Event-driven transparent GPU borrowing & preemption (`rexp-preemptd`).",
        json_hint=json_hint,
    )
    sub = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")

    def _add_sub(name: str, help_text: str) -> _StandaloneArgumentParser:
        sp = sub.add_parser(name, help=help_text, description=help_text, json_hint=json_hint)
        return sp  # type: ignore[return-value]

    # 1. daemon
    p_daemon = _add_sub("daemon", "Run the per-node `rexp-preemptd` daemon in the foreground.")
    p_daemon.add_argument("--config", "-c", type=Path, default=None, help="YAML config file for rexp-preemptd.")
    p_daemon.add_argument("--socket", type=str, default=None, help="Override path to control.sock.")
    p_daemon.add_argument("--node-id", type=str, default=None, help="Override node ID.")
    p_daemon.add_argument("--slurm-node", type=str, default=None, help="Override Slurm node name.")
    p_daemon.add_argument("--gpu", type=int, action="append", default=None, help="Explicitly allowlist GPU index (repeatable).")
    p_daemon.add_argument("--exclude-gpu", type=int, action="append", default=None, help="Exclude GPU index (repeatable).")
    p_daemon.add_argument("--min-idle", type=float, default=None, help="Minimum continuous idle seconds before lending.")
    p_daemon.add_argument("--poll-interval", type=float, default=None, help="Polling interval in seconds.")
    p_daemon.add_argument("--runtime-dir", type=str, default=None, help="Runtime socket & shm directory.")
    p_daemon.add_argument("--state-db", type=str, default=None, help="SQLite WAL state database path.")
    p_daemon.add_argument("--borrow-log-dir", type=str, default=None, help="Borrower stdout/stderr log directory.")
    p_daemon.add_argument("--cuda-checkpoint-bin", type=str, default=None, help="Path to cuda-checkpoint.")
    p_daemon.add_argument("--gate-lib", type=str, default=None, help="Path to librexp_gpu_gate.so.")
    p_daemon.add_argument("--gpu-probe-bin", type=str, default=None, help="Path to nvidia-smi or probe binary.")
    p_daemon.add_argument("--no-systemd-scope", action="store_true", default=False, help="Disable systemd-run --scope isolation.")
    p_daemon.set_defaults(_handler=_cmd_daemon)

    # 2. status
    p_status = _add_sub("status", "Query live status of the local `rexp-preemptd` daemon.")
    p_status.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_status.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_status.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_status.set_defaults(_handler=_cmd_status)

    # 3. reclaim
    p_reclaim = _add_sub("reclaim", "Synchronously reclaim a borrowed GPU (freeze/evict borrower & restore owner if lent).")
    p_reclaim.add_argument("--gpu", type=int, required=True, help="GPU index to reclaim.")
    p_reclaim.add_argument("--reason", type=str, default="cli_reclaim", help="Reclaim reason.")
    p_reclaim.add_argument("--trigger", type=str, default="cli", help="Reclaim trigger label.")
    p_reclaim.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_reclaim.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_reclaim.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_reclaim.set_defaults(_handler=_cmd_reclaim)

    # 4. register-owner
    p_reg = _add_sub("register-owner", "Register a Slurm owner job and create its read-only gate shm file.")
    p_reg.add_argument("--job-id", type=str, required=True, help="Slurm job ID.")
    p_reg.add_argument("--gpu", type=int, required=True, help="Physical or Slurm GPU index.")
    p_reg.add_argument("--uid", type=int, default=None, help="Numeric OS UID of job owner.")
    p_reg.add_argument("--pid", type=int, default=None, help="Optional known owner PID.")
    p_reg.add_argument("--gpu-count", type=int, default=1, help="Number of GPUs allocated to job on this node.")
    p_reg.add_argument("--nnodes", type=int, default=1, help="Number of Slurm nodes allocated to job.")
    p_reg.add_argument("--reserved-only", action="store_true", default=False, help="Reserve GPU for owner without enabling lending.")
    p_reg.add_argument("--shm-path", type=str, default=None, help="Optional explicit gate shm path inside shm dir.")
    p_reg.add_argument("--timeout", type=float, default=10.0, help="Socket timeout in seconds.")
    p_reg.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_reg.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_reg.set_defaults(_handler=_cmd_register_owner)

    # 5. release
    p_rel = _add_sub("release", "Release an owner registration on a GPU (called by Slurm Epilog or Hub).")
    p_rel.add_argument("--gpu", type=int, required=True, help="GPU index to release.")
    p_rel.add_argument("--job-id", type=str, default=None, help="Optional Slurm owner job ID.")
    p_rel.add_argument("--trigger", type=str, default=None, help="Release trigger label (e.g. slurm_epilog, slurm_prolog, cli).")
    p_rel.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_rel.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_rel.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_rel.set_defaults(_handler=_cmd_release)

    # 6. submit-borrow
    p_sub = _add_sub("submit-borrow", "Submit a single-GPU freezable borrow job to `rexp-preemptd`.")
    p_sub.add_argument("--name", type=str, default=None, help="Borrowable job name.")
    p_sub.add_argument("--command", type=str, default=None, help="Single-GPU shell command to execute.")
    p_sub.add_argument("--gpu", type=int, default=None, help="Optional pinned GPU index.")
    p_sub.add_argument("--workdir", type=str, default=None, help="Optional working directory.")
    p_sub.add_argument("--log-path", type=str, default=None, help="Optional log path inside borrow log dir.")
    p_sub.add_argument("--user", type=str, default=None, help="Submitting username.")
    p_sub.add_argument(
        "--auto-requeue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Requeue if freeze falls back to eviction.",
    )
    p_sub.add_argument("--env", type=str, action="append", default=None, help="KEY=VAL environment override (repeatable).")
    p_sub.add_argument(
        "--json-stdin",
        action="store_true",
        default=False,
        help="Read JSON submit payload from stdin (avoids argv secret exposure).",
    )
    p_sub.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_sub.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_sub.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_sub.set_defaults(_handler=_cmd_submit_borrow)

    # 7. cancel-borrow
    p_cancel = _add_sub("cancel-borrow", "Cancel a borrowable job safely (enforcing suspend-before-kill).")
    p_cancel.add_argument("borrow_id", type=str, help="Borrow job ID to cancel safely.")
    p_cancel.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_cancel.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_cancel.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_cancel.set_defaults(_handler=_cmd_cancel_borrow)

    # 8. borrow-logs
    p_logs = _add_sub("borrow-logs", "Tail stdout/stderr logs for a borrowable job.")
    p_logs.add_argument("borrow_id", type=str, help="Borrow job ID.")
    p_logs.add_argument("--lines", "-n", type=int, default=200, help="Trailing lines to return.")
    p_logs.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_logs.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_logs.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_logs.set_defaults(_handler=_cmd_borrow_logs)

    # 9. build-gate (parity with rexp/cli/preempt.py)
    p_build = _add_sub("build-gate", "Compile `librexp_gpu_gate.c` into `librexp_gpu_gate.so`.")
    p_build.add_argument("--out", "-o", type=Path, default=Path(DEFAULT_GATE_LIB_PATH), help="Output .so path.")
    p_build.add_argument("--compiler", type=str, default="gcc", help="C compiler binary.")
    p_build.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_build.set_defaults(_handler=_cmd_build_gate)

    # 10. prolog-claim (atomic reclaim + register-owner)
    p_claim = _add_sub("prolog-claim", "Atomically reclaim and register all Slurm Prolog GPUs for a job.")
    p_claim.add_argument("--job-id", type=str, required=True, help="Slurm job ID.")
    p_claim.add_argument("--gpu", type=int, action="append", default=None, help="GPU index (repeatable).")
    p_claim.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU indices.")
    p_claim.add_argument("--uid", type=int, default=None, help="Numeric OS UID of job owner.")
    p_claim.add_argument("--gpu-count", type=int, default=None, help="Total GPUs allocated on this node.")
    p_claim.add_argument("--nnodes", type=int, default=1, help="Number of Slurm nodes allocated to job.")
    p_claim.add_argument("--reserved-only", action="store_true", default=False, help="Reserve GPUs without enabling lending.")
    p_claim.add_argument("--reason", type=str, default=None, help="Reclaim reason.")
    p_claim.add_argument("--trigger", type=str, default="slurm_prolog", help="Trigger label.")
    p_claim.add_argument("--timeout", type=float, default=65.0, help="Socket timeout in seconds.")
    p_claim.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_claim.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_claim.set_defaults(_handler=_cmd_prolog_claim)

    # 11. release-by-job-id (epilog fallback when SLURM_JOB_GPUS is missing or UUID-formatted)
    p_rel_job = _add_sub("release-by-job-id", "Release all GPU owner registrations belonging to a Slurm job ID.")
    p_rel_job.add_argument("--job-id", type=str, required=True, help="Slurm owner job ID.")
    p_rel_job.add_argument("--trigger", type=str, default="slurm_epilog", help="Release trigger label.")
    p_rel_job.add_argument("--timeout", type=float, default=30.0, help="Socket timeout in seconds.")
    p_rel_job.add_argument("--socket", type=str, default=None, help="Path to control.sock.")
    p_rel_job.add_argument("--json", action="store_true", dest="json_output", default=False, help="Print JSON output.")
    p_rel_job.set_defaults(_handler=_cmd_release_by_job_id)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] == "preempt":
        raw_args = raw_args[1:]

    # Inspect tokens before `--` to detect `--json` for structured argparse errors.
    flag_slice = raw_args[: raw_args.index("--")] if "--" in raw_args else raw_args
    json_hint = "--json" in flag_slice
    parser = _build_parser(json_hint=json_hint)

    if not raw_args:
        parser.print_help()
        return EXIT_OK

    try:
        ns = parser.parse_args(raw_args)
        handler = getattr(ns, "_handler", None)
        if handler is None:
            parser.print_help()
            return EXIT_OK
        return int(handler(ns))
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return EXIT_OK if exc.code is None else EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
