"""Zero-agent NVIDIA GPU streaming collector with shielded excluded GPUs & immediate proc poll."""
from __future__ import annotations

import csv
import re
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import num_or_null

GPU_FIELDS = ",".join(
    [
        "index",
        "uuid",
        "name",
        "utilization.gpu",
        "memory.used",
        "memory.total",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "fan.speed",
        "clocks.current.graphics",
        "pstate",
    ]
)

_NVML_ERROR_RE = re.compile(r"NVML|Unknown Error|Failed to initialize|NVIDIA-SMI has failed", re.IGNORECASE)
_NO_PROCS_RE = re.compile(r"No running processes", re.IGNORECASE)
_PSTATE_RE = re.compile(r"^P\d+$")
_PS_MARKER = "---REXP-PS---"


def _parse_csv_line(line: str) -> list[str]:
    try:
        rows = list(csv.reader([line], skipinitialspace=True))
        if rows:
            return [c.strip() for c in rows[0]]
    except csv.Error:
        pass
    return [c.strip() for c in line.split(",")]


def _is_nvml_sentinel(val: str) -> bool:
    s = str(val or "").strip()
    if not s:
        return True
    if s.startswith("[") and s.endswith("]"):
        return True
    if s.upper() in ("N/A", "NOT SUPPORTED", "NONE", "-"):
        return True
    return bool(_NVML_ERROR_RE.search(s))


def parse_nvidia_smi_line(
    line: str,
    *,
    excluded_gpus: Sequence[int] | set[int] | None = None,
    excluded_gpu_reasons: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Parse one CSV line from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.

    Checks the leading GPU `index` against `excluded_gpus` BEFORE running `_NVML_ERROR_RE`.
    When a GPU index is excluded, emits a shielded GPU dict (NEVER `None`!) so the UI and
    `TelemetryStore` always render a visible shielded card instead of losing the slot.
    """
    trimmed = str(line or "").strip()
    if not trimmed:
        return None
    cols = _parse_csv_line(trimmed)
    excluded_set = {int(i) for i in excluded_gpus if not isinstance(i, bool) and int(i) >= 0} if excluded_gpus else set()
    excl_reasons = dict(excluded_gpu_reasons or {})

    if excluded_set and len(cols) >= 2:
        first_idx = num_or_null(cols[0])
        if first_idx is not None and int(first_idx) in excluded_set:
            idx = int(first_idx)
            raw_uuid = cols[1] if len(cols) > 1 and not _is_nvml_sentinel(cols[1]) else f"excluded-gpu-{idx}"
            raw_name = cols[2] if len(cols) > 2 and not _is_nvml_sentinel(cols[2]) else "Excluded GPU"
            clean_name = re.sub(r"^NVIDIA\s+", "", raw_name, flags=re.IGNORECASE)
            clean_name = re.sub(r"^GeForce\s+", "", clean_name, flags=re.IGNORECASE)
            mem_total = int(round(num_or_null(cols[5]) or 0)) if len(cols) > 5 else 0
            return {
                "index": idx,
                "uuid": raw_uuid,
                "name": clean_name or "Excluded GPU",
                "util": 0,
                "memUsedMiB": 0,
                "memTotalMiB": mem_total,
                "powerW": None,
                "powerLimitW": None,
                "tempC": None,
                "fanPct": None,
                "clockGrMHz": None,
                "pstate": None,
                "excluded": True,
                "excludedReason": excl_reasons.get(str(idx), "hardware_fault"),
            }

    if _NVML_ERROR_RE.search(trimmed):
        return {"nvmlError": trimmed}
    if len(cols) < 9:
        return None
    idx_val = num_or_null(cols[0])
    if idx_val is None:
        return None
    idx = int(idx_val)

    name = re.sub(r"^NVIDIA\s+", "", cols[2], flags=re.IGNORECASE)
    name = re.sub(r"^GeForce\s+", "", name, flags=re.IGNORECASE)
    raw_pstate = cols[11].strip().upper() if len(cols) >= 12 and cols[11].strip() else ""
    pstate = raw_pstate if _PSTATE_RE.fullmatch(raw_pstate) else None

    return {
        "index": idx,
        "uuid": cols[1] or f"gpu-{idx}",
        "name": name,
        "util": int(round(num_or_null(cols[3]) or 0)),
        "memUsedMiB": int(round(num_or_null(cols[4]) or 0)),
        "memTotalMiB": int(round(num_or_null(cols[5]) or 0)),
        "powerW": num_or_null(cols[6]),
        "powerLimitW": num_or_null(cols[7]),
        "tempC": num_or_null(cols[8]),
        "fanPct": num_or_null(cols[9]) if len(cols) > 9 else None,
        "clockGrMHz": num_or_null(cols[10]) if len(cols) > 10 else None,
        "pstate": pstate,
    }


def parse_compute_apps_output(stdout: str, *, pid_users: Mapping[int, str] | None = None) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits`."""
    procs: list[dict[str, Any]] = []
    for raw_line in str(stdout or "").splitlines():
        line = raw_line.strip()
        if not line or _NO_PROCS_RE.search(line) or _NVML_ERROR_RE.search(line):
            continue
        cols = _parse_csv_line(line)
        if len(cols) < 4:
            continue
        pid_val = num_or_null(cols[1])
        if pid_val is None:
            continue
        pid = int(pid_val)
        full_path = cols[2]
        short_name = re.split(r"[/\\]", full_path)[-1] or full_path
        entry: dict[str, Any] = {
            "gpuUuid": cols[0],
            "pid": pid,
            "name": short_name,
            "fullName": full_path,
            "usedMiB": int(round(num_or_null(cols[3]) or 0)),
        }
        if pid_users and pid in pid_users:
            entry["user"] = pid_users[pid]
        procs.append(entry)
    return procs


def parse_ps_users_output(stdout: str) -> dict[int, str]:
    """Parse `ps -eo pid=,user:64=` output into `{pid: username}` (supporting usernames >8 chars)."""
    mapping: dict[int, str] = {}
    for raw in str(stdout or "").splitlines():
        parts = raw.strip().split(None, 1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        user = parts[1].strip()
        if user:
            mapping[pid] = user
    return mapping


def parse_combined_compute_apps_with_rc(stdout: str) -> tuple[list[dict[str, Any]], int | None, str]:
    """Parse combined `nvidia-smi --query-compute-apps ...; rc=$?; echo ---REXP-PS---:$rc; ps -eo pid=,user:64=`."""
    text = str(stdout or "")
    if _PS_MARKER in text:
        apps_part, rest = text.split(_PS_MARKER, 1)
        first_nl = rest.find("\n")
        if first_nl == -1:
            rc_token, ps_part = rest.strip(), ""
        else:
            rc_token, ps_part = rest[:first_nl].strip(), rest[first_nl + 1 :]
        apps_rc: int | None = None
        if rc_token.startswith(":"):
            rc_str = rc_token[1:].strip()
            if rc_str.lstrip("-").isdigit():
                apps_rc = int(rc_str)
        pid_users = parse_ps_users_output(ps_part)
        return parse_compute_apps_output(apps_part, pid_users=pid_users), apps_rc, apps_part
    return parse_compute_apps_output(text), None, text


def parse_combined_compute_apps_output(stdout: str) -> list[dict[str, Any]]:
    """Parse combined `nvidia-smi --query-compute-apps` + `ps` output."""
    procs, _, _ = parse_combined_compute_apps_with_rc(stdout)
    return procs


class _CollectorHandle:
    def __init__(self, stop_fn: Any) -> None:
        self._stop_fn = stop_fn
        self._lock = threading.Lock()
        self._stopped = False

    def stop(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_fn()


class NvidiaSmiCollector:
    id = "nvidia-smi"
    name = "NVIDIA SMI Stream Collector"
    version = "0.2.0"
    channel = "gpu"
    description = "通过 SSH 长连接（或本机直采）执行 nvidia-smi -lms 实时采集显卡指标、进程归属与空闲/僵尸时长。"

    def supports(self, node: Mapping[str, Any]) -> bool:
        return bool(node.get("ssh") and not node.get("noGpu") and node.get("accelerator") == "nvidia")

    def attach(self, node: Mapping[str, Any], ctx: Any) -> _CollectorHandle:
        cfg = ctx.get_plugin_config() or {}
        interval_ms = max(500, int(cfg.get("intervalMs", 2000)))
        process_poll_s = max(2.0, float(cfg.get("processPollMs", 10000)) / 1000.0)
        mon_cfg = ctx.registry.get_plugin_config("modules", "monitor") or {}
        idle_util = float(mon_cfg.get("idleUtilThreshold", 5))
        idle_mem = float(mon_cfg.get("idleMemMiBThreshold", 500))
        filter_re = re.compile(str(node["gpuFilter"])) if node.get("gpuFilter") else None

        node_id = str(node["id"])
        ssh_target = node["ssh"]
        by_idx: dict[int, dict[str, Any]] = {}
        seen_in_cycle: set[int] = set()
        last_idx_box: list[int] = [-1]
        flush_timer_box: list[threading.Timer | None] = [None]
        state_lock = threading.Lock()
        connected_flag = [False]
        first_cycle_polled = [False]
        stop_event = threading.Event()
        poll_now_event = threading.Event()

        cmd = f"nvidia-smi --query-gpu={GPU_FIELDS} --format=csv,noheader,nounits -lms {interval_ms}"

        def _flush_snapshot(ordered: list[dict[str, Any]]) -> None:
            if not ordered:
                return
            ctx.store.update_gpus(
                node_id,
                ordered,
                idle_util_threshold=idle_util,
                idle_mem_mib_threshold=idle_mem,
            )
            if not first_cycle_polled[0]:
                first_cycle_polled[0] = True
                poll_now_event.set()

        def _flush_batch() -> None:
            with state_lock:
                t = flush_timer_box[0]
                if t is not None:
                    t.cancel()
                    flush_timer_box[0] = None
                if not by_idx:
                    return
                ordered = [dict(by_idx[k]) for k in sorted(by_idx.keys())]
            _flush_snapshot(ordered)

        def _on_state(state: str, detail: dict[str, Any]) -> None:
            connected_flag[0] = state == "connected"
            if not connected_flag[0]:
                first_cycle_polled[0] = False
            retry_ms = detail.get("retryInMs")
            err_msg = "" if state == "connected" else (f"重连中 ({round(retry_ms / 1000)}s)" if retry_ms else "")
            ctx.store.set_channel_status(
                node_id,
                "gpu",
                {"state": state, "error": err_msg, "at": int(time.time() * 1000)},
            )

        def _on_line(line: str) -> None:
            live_node = ctx.store.get_node(node_id) if hasattr(ctx.store, "get_node") else None
            excluded = (
                live_node.get("excludedGpus")
                if isinstance(live_node, Mapping) and live_node.get("excludedGpus") is not None
                else node.get("excludedGpus")
            )
            excl_reasons = (
                live_node.get("excludedGpuReasons")
                if isinstance(live_node, Mapping) and live_node.get("excludedGpuReasons") is not None
                else node.get("excludedGpuReasons")
            )
            parsed = parse_nvidia_smi_line(
                line,
                excluded_gpus=excluded,
                excluded_gpu_reasons=excl_reasons,
            )
            if not parsed:
                return
            if "nvmlError" in parsed:
                ctx.store.set_channel_status(
                    node_id,
                    "gpu",
                    {"state": "nvml-error", "error": parsed["nvmlError"], "at": int(time.time() * 1000)},
                )
                return
            if filter_re and not parsed.get("excluded") and not filter_re.search(parsed["name"]):
                return

            prev_cycle_snapshot: list[dict[str, Any]] | None = None
            with state_lock:
                idx = int(parsed["index"])
                if last_idx_box[0] >= 0 and idx <= last_idx_box[0]:
                    # Flush PREVIOUS completed cycle BEFORE mutating `by_idx[idx]` (no torn frames!)
                    if seen_in_cycle:
                        for stale_k in [k for k in by_idx if k not in seen_in_cycle]:
                            by_idx.pop(stale_k, None)
                    prev_cycle_snapshot = [dict(by_idx[k]) for k in sorted(by_idx.keys())]
                    t = flush_timer_box[0]
                    if t is not None:
                        t.cancel()
                        flush_timer_box[0] = None
                    seen_in_cycle.clear()
                by_idx[idx] = parsed
                seen_in_cycle.add(idx)
                last_idx_box[0] = idx
                if flush_timer_box[0] is None and not stop_event.is_set():
                    timer = threading.Timer(0.12, _flush_batch)
                    timer.daemon = True
                    flush_timer_box[0] = timer
                    timer.start()

            if prev_cycle_snapshot:
                _flush_snapshot(prev_cycle_snapshot)

        def _on_error(msg: str) -> None:
            ctx.store.set_channel_status(
                node_id,
                "gpu",
                {"state": "error", "error": msg, "at": int(time.time() * 1000)},
            )

        stream = ctx.ssh_runner.stream(
            ssh_target,
            cmd,
            on_line=_on_line,
            on_state=_on_state,
            on_error=_on_error,
        )

        is_windows = str(node.get("os") or "linux").lower() == "windows"

        def _build_proc_cmd() -> tuple[str | None, bool]:
            with state_lock:
                healthy_idxs = sorted(k for k, v in by_idx.items() if not v.get("excluded"))
                has_excluded = any(v.get("excluded") for v in by_idx.values())
                has_any_gpu = bool(by_idx)
            live_node = ctx.store.get_node(node_id) if hasattr(ctx.store, "get_node") else None
            cfg_excluded = (
                live_node.get("excludedGpus")
                if isinstance(live_node, Mapping) and live_node.get("excludedGpus") is not None
                else node.get("excludedGpus")
            )
            if (has_excluded or cfg_excluded) and not healthy_idxs:
                return None, has_any_gpu
            idx_flag = f" -i {','.join(str(i) for i in healthy_idxs)}" if ((has_excluded or cfg_excluded) and healthy_idxs) else ""
            base_proc_cmd = (
                f"nvidia-smi{idx_flag} --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
                "--format=csv,noheader,nounits"
            )
            if is_windows:
                return base_proc_cmd, False
            # Capture nvidia-smi exit code so a broken/timed-out probe NEVER wipes active process list!
            return f"{base_proc_cmd}; rc=$?; echo '{_PS_MARKER}':$rc; ps -eo pid=,user:64=", False

        def _poll_processes() -> None:
            while not stop_event.is_set():
                if poll_now_event.wait(timeout=process_poll_s):
                    poll_now_event.clear()
                if stop_event.is_set():
                    break
                if not connected_flag[0]:
                    continue
                proc_cmd, all_excluded = _build_proc_cmd()
                if proc_cmd is None:
                    if all_excluded:
                        ctx.store.update_processes(
                            node_id,
                            [],
                            idle_util_threshold=idle_util,
                            idle_mem_mib_threshold=idle_mem,
                        )
                    continue
                res = ctx.ssh_runner.exec(ssh_target, proc_cmd, timeout_s=10.0)
                if res.get("returncode") == -1:
                    continue
                stdout = str(res.get("stdout") or "")
                if not is_windows and _PS_MARKER not in stdout:
                    continue
                procs, apps_rc, apps_part = parse_combined_compute_apps_with_rc(stdout)
                if not procs:
                    if is_windows and (not res.get("ok") or _NVML_ERROR_RE.search(apps_part)):
                        continue
                    if not is_windows and ((apps_rc is not None and apps_rc != 0) or _NVML_ERROR_RE.search(apps_part)):
                        continue
                ctx.store.update_processes(
                    node_id,
                    procs,
                    idle_util_threshold=idle_util,
                    idle_mem_mib_threshold=idle_mem,
                )

        proc_thread = threading.Thread(
            target=_poll_processes,
            name=f"rexp-gpu-procs-{node_id}",
            daemon=True,
        )
        proc_thread.start()

        def _stop() -> None:
            stop_event.set()
            poll_now_event.set()
            with state_lock:
                if flush_timer_box[0] is not None:
                    flush_timer_box[0].cancel()
                    flush_timer_box[0] = None
            stream.stop()
            if proc_thread.is_alive():
                proc_thread.join(timeout=2.0)

        return _CollectorHandle(_stop)
