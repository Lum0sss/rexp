"""Zero-agent NVIDIA GPU streaming collector (ported & enhanced from monitor/nvidia-smi.mjs)."""
from __future__ import annotations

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


def parse_nvidia_smi_line(
    line: str,
    *,
    excluded_gpus: Sequence[int] | set[int] | None = None,
) -> dict[str, Any] | None:
    """Parse one CSV line from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.

    Checks the leading GPU `index` against `excluded_gpus` BEFORE running `_NVML_ERROR_RE`
    so a statically excluded faulty GPU printing `Unknown Error` never trips a false node-wide
    NVML error alarm.
    """
    trimmed = str(line or "").strip()
    if not trimmed:
        return None
    cols = [s.strip() for s in trimmed.split(",")]
    excluded_set = {int(i) for i in excluded_gpus} if excluded_gpus else set()
    if excluded_set and len(cols) >= 2:
        first_idx = num_or_null(cols[0])
        if first_idx is not None and int(first_idx) in excluded_set:
            return None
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
    pstate = cols[11].strip().upper() if len(cols) >= 12 and cols[11].strip() else None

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
        if not line or _NO_PROCS_RE.search(line):
            continue
        cols = [s.strip() for s in line.split(",")]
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


_PS_MARKER = "---REXP-PS---"


def parse_ps_users_output(stdout: str) -> dict[int, str]:
    """Parse `ps -eo pid=,user=` output into `{pid: username}`."""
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


def parse_combined_compute_apps_output(stdout: str) -> list[dict[str, Any]]:
    """Parse combined `nvidia-smi --query-compute-apps ... && echo ---REXP-PS--- && ps -eo pid=,user=`."""
    text = str(stdout or "")
    if _PS_MARKER in text:
        apps_part, ps_part = text.split(_PS_MARKER, 1)
        pid_users = parse_ps_users_output(ps_part)
        return parse_compute_apps_output(apps_part, pid_users=pid_users)
    return parse_compute_apps_output(text)


class _CollectorHandle:
    def __init__(self, stop_fn: Any) -> None:
        self._stop_fn = stop_fn
        self._stopped = False

    def stop(self) -> None:
        if not self._stopped:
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
        state_lock = threading.Lock()
        connected_flag = [False]
        stop_event = threading.Event()

        cmd = f"nvidia-smi --query-gpu={GPU_FIELDS} --format=csv,noheader,nounits -lms {interval_ms}"

        def _on_state(state: str, detail: dict[str, Any]) -> None:
            connected_flag[0] = state == "connected"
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
            parsed = parse_nvidia_smi_line(line, excluded_gpus=excluded)
            if not parsed:
                return
            if "nvmlError" in parsed:
                ctx.store.set_channel_status(
                    node_id,
                    "gpu",
                    {"state": "nvml-error", "error": parsed["nvmlError"], "at": int(time.time() * 1000)},
                )
                return
            if filter_re and not filter_re.search(parsed["name"]):
                return
            with state_lock:
                by_idx[parsed["index"]] = parsed
                ordered = [by_idx[k] for k in sorted(by_idx.keys())]
            ctx.store.update_gpus(
                node_id,
                ordered,
                idle_util_threshold=idle_util,
                idle_mem_mib_threshold=idle_mem,
            )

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

        base_proc_cmd = (
            "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
            "--format=csv,noheader,nounits"
        )
        is_windows = str(node.get("os") or "linux").lower() == "windows"
        proc_cmd = (
            base_proc_cmd
            if is_windows
            else f"{base_proc_cmd} && echo '{_PS_MARKER}' && ps -eo pid=,user="
        )

        def _poll_processes() -> None:
            while not stop_event.wait(process_poll_s):
                if not connected_flag[0]:
                    continue
                res = ctx.ssh_runner.exec(ssh_target, proc_cmd, timeout_s=10.0)
                if res.get("ok"):
                    procs = parse_combined_compute_apps_output(res.get("stdout", ""))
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
            stream.stop()

        return _CollectorHandle(_stop)
