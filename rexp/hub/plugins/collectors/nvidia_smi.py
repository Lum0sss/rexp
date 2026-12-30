"""Zero-agent NVIDIA GPU streaming collector with shielded excluded GPUs & immediate proc poll."""
from __future__ import annotations

import csv
import inspect
import re
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import num_or_null
from rexp.hub.plugins.collectors._nvidia_cmd import (
    build_nvidia_smi_cmd,
    linux_nvidia_path_preamble,
    normalize_gpu_indices_csv,
    resolve_healthy_gpu_indices,
    validate_nvidia_binary,
    windows_nvidia_cmd_wrap,
)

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
_PMON_ERROR_RE = re.compile(
    r"NVML|Unknown Error|Failed to initialize|NVIDIA-SMI has failed|Unable to determine|not supported",
    re.IGNORECASE,
)
_NO_PROCS_RE = re.compile(r"No running processes", re.IGNORECASE)
_PSTATE_RE = re.compile(r"^P\d+$")
_PS_MARKER = "---REXP-PS---"
_PMON_MARKER = "---REXP-PMON---"
_PMON_FAILED_SENTINEL = "REXP_PMON_FAILED"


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

    util_num = num_or_null(cols[3])
    mem_used_num = num_or_null(cols[4])
    mem_total_num = num_or_null(cols[5])

    return {
        "index": idx,
        "uuid": cols[1] or f"gpu-{idx}",
        "name": name,
        "util": int(round(util_num)) if util_num is not None else None,
        "memUsedMiB": int(round(mem_used_num)) if mem_used_num is not None else None,
        "memTotalMiB": int(round(mem_total_num)) if mem_total_num is not None else 0,
        "powerW": num_or_null(cols[6]),
        "powerLimitW": num_or_null(cols[7]),
        "tempC": num_or_null(cols[8]),
        "fanPct": num_or_null(cols[9]) if len(cols) > 9 else None,
        "clockGrMHz": num_or_null(cols[10]) if len(cols) > 10 else None,
        "pstate": pstate,
    }


def _is_slurm_cgroup_text(cgroup: str) -> bool:
    text = str(cgroup or "")
    return (
        "slurmstepd.scope" in text
        or "/slurm/uid_" in text
        or "/slurm/job_" in text
        or "slurmstepd" in text
    )


def parse_compute_apps_output(
    stdout: str,
    *,
    pid_users: Mapping[int, str] | None = None,
    pid_in_slurm_cgroup: Mapping[int, bool] | None = None,
) -> list[dict[str, Any]]:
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
        used_num = num_or_null(cols[3])
        entry: dict[str, Any] = {
            "gpuUuid": cols[0],
            "pid": pid,
            "name": short_name,
            "fullName": full_path,
            "usedMiB": int(round(used_num)) if used_num is not None else None,
        }
        if pid_users and pid in pid_users:
            entry["user"] = pid_users[pid]
        if pid_in_slurm_cgroup and pid_in_slurm_cgroup.get(pid):
            entry["inSlurmCgroup"] = True
        procs.append(entry)
    return procs


def parse_ps_output(stdout: str) -> tuple[dict[int, str], dict[int, bool]]:
    """Parse `ps -eo pid=,user:64=,cgroup:128=` (or `ps -eo pid=,user:64=`) output.

    Returns `(pid_to_user, pid_to_in_slurm_cgroup)`.
    """
    users: dict[int, str] = {}
    in_slurm_cg: dict[int, bool] = {}
    for raw in str(stdout or "").splitlines():
        parts = raw.strip().split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        user = parts[1].strip()
        if user:
            users[pid] = user
        if len(parts) >= 3 and _is_slurm_cgroup_text(parts[2]):
            in_slurm_cg[pid] = True
    return users, in_slurm_cg


def parse_ps_users_output(stdout: str) -> dict[int, str]:
    """Parse `ps -eo pid=,user:64=` (or 3-column cgroup variant) into `{pid: username}`."""
    users, _ = parse_ps_output(stdout)
    return users


def _merge_pmon_type(prev: str, curr: str) -> str:
    tokens: list[str] = []
    for raw in (prev, curr):
        for part in str(raw or "").upper().split("+"):
            clean = part.strip()
            if clean and clean != "-" and clean not in tokens:
                tokens.append(clean)
    return "+".join(tokens) if tokens else "-"


def parse_pmon_output(text: str) -> tuple[dict[tuple[int, int], dict[str, Any]], bool]:
    """Parse `nvidia-smi pmon -c 1 -s u` output into `({(gpu_idx, pid): {...}}, pmon_available)`.

    Handles `#` header lines (both 8-column and 10-column driver variants), `-` sentinels -> `None`,
    `C`/`G`/`C+G` process types, idle GPU rows (`0 - - ...`), multi-word Windows command names,
    and empty/unsupported/NVML-error output gracefully (`({}, False)`).
    """
    entries: dict[tuple[int, int], dict[str, Any]] = {}
    raw_text = str(text or "")
    if not raw_text.strip():
        return entries, False

    gpu_col = 0
    pid_col = 1
    type_col = 2
    sm_col = 3
    mem_col = 4
    cmd_col: int | None = None
    saw_header = False
    saw_valid_row = False

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == _PMON_FAILED_SENTINEL:
            return {}, False
        if line.startswith("#"):
            hdr_tokens = [tok.lower() for tok in line.lstrip("#").strip().split()]
            if "gpu" in hdr_tokens and "pid" in hdr_tokens and "sm" in hdr_tokens and "mem" in hdr_tokens:
                saw_header = True
                gpu_col = hdr_tokens.index("gpu")
                pid_col = hdr_tokens.index("pid")
                type_col = hdr_tokens.index("type") if "type" in hdr_tokens else 2
                sm_col = hdr_tokens.index("sm")
                mem_col = hdr_tokens.index("mem")
                cmd_col = hdr_tokens.index("command") if "command" in hdr_tokens else None
            continue

        head_tok = line.split(None, 1)[0]
        gpu_val = num_or_null(head_tok)
        if gpu_val is None:
            if _PMON_ERROR_RE.search(line):
                return {}, False
            continue

        if cmd_col is not None:
            parts = line.split(None, cmd_col)
        else:
            parts = line.split()
        min_cols = max(gpu_col, pid_col, type_col, sm_col, mem_col) + 1
        if len(parts) < min_cols:
            if _PMON_ERROR_RE.search(line):
                return {}, False
            continue

        gpu_idx_f = num_or_null(parts[gpu_col])
        if gpu_idx_f is None or gpu_idx_f < 0:
            continue
        gpu_idx = int(gpu_idx_f)

        pid_tok = parts[pid_col].strip()
        if pid_tok == "-":
            saw_valid_row = True
            continue
        pid_f = num_or_null(pid_tok)
        if pid_f is None or pid_f <= 0:
            continue
        pid = int(pid_f)
        saw_valid_row = True

        proc_type = parts[type_col].strip().upper() or "-"
        sm_pct = num_or_null(parts[sm_col])
        mem_pct = num_or_null(parts[mem_col])

        cmd_name = ""
        if cmd_col is not None and len(parts) > cmd_col:
            raw_cmd = parts[cmd_col].strip()
            cmd_name = "" if raw_cmd == "-" else raw_cmd
        elif len(parts) > min_cols:
            tail = parts[min_cols:]
            idx_cmd = 0
            while idx_cmd < len(tail) and (tail[idx_cmd] == "-" or num_or_null(tail[idx_cmd]) is not None):
                idx_cmd += 1
            if idx_cmd < len(tail):
                raw_cmd = " ".join(tail[idx_cmd:]).strip()
                cmd_name = "" if raw_cmd == "-" else raw_cmd

        key = (gpu_idx, pid)
        prev = entries.get(key)
        if prev is None:
            entries[key] = {
                "gpuIndex": gpu_idx,
                "pid": pid,
                "type": proc_type,
                "smPct": sm_pct,
                "memPct": mem_pct,
                "command": cmd_name,
            }
        else:
            prev["type"] = _merge_pmon_type(str(prev.get("type") or ""), proc_type)
            if sm_pct is not None:
                prev_sm = prev.get("smPct")
                prev["smPct"] = sm_pct if prev_sm is None else max(float(prev_sm), sm_pct)
            if mem_pct is not None:
                prev_mem = prev.get("memPct")
                prev["memPct"] = mem_pct if prev_mem is None else max(float(prev_mem), mem_pct)
            if not prev.get("command") and cmd_name:
                prev["command"] = cmd_name

    return entries, (saw_header or saw_valid_row)


def _normalize_gpu_indices_csv(gpu_indices: Sequence[int] | set[int] | str | None) -> str:
    return normalize_gpu_indices_csv(gpu_indices)


def build_compute_apps_probe_cmd(
    gpu_indices: Sequence[int] | set[int] | str | None = None,
    *,
    is_windows: bool = False,
    binary: str | None = None,
) -> str:
    """Build combined `nvidia-smi --query-compute-apps` (+ `ps` on Linux) + `nvidia-smi pmon -c 1 -s u` command.

    Places `-i <csv>` at the top level for `--query-compute-apps`, and strictly AFTER the `pmon`
    subcommand (`nvidia-smi pmon -i <csv> -c 1 -s u`) because `nvidia-smi -i <csv> pmon` exits 255
    on real NVIDIA drivers (`Option pmon is not recognized`). Preserves `pmon` exit status so
    callers distinguish healthy pmon (`rc == 0`) from failed/unsupported pmon (`rc != 0`).
    """
    idx_csv = _normalize_gpu_indices_csv(gpu_indices)
    top_idx_flag = f" -i {idx_csv}" if idx_csv else ""
    pmon_idx_flag = f" -i {idx_csv}" if idx_csv else ""
    if is_windows:
        clean_bin = validate_nvidia_binary(binary, is_windows=True)
        smi_tok = clean_bin if clean_bin else "nvidia-smi"
        base_proc_cmd = (
            f"{smi_tok}{top_idx_flag} --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
            "--format=csv,noheader,nounits"
        )
        pmon_cmd = f"{smi_tok} pmon{pmon_idx_flag} -c 1 -s u"
        # Run pmon only when compute-apps exits 0 so compute-apps failures stay fail-closed;
        # emit REXP_PMON_FAILED if pmon itself exits non-zero so pmon failures are never masked.
        inner = f"{base_proc_cmd} && (echo {_PMON_MARKER} & ({pmon_cmd} 2>nul || echo {_PMON_FAILED_SENTINEL}))"
        return windows_nvidia_cmd_wrap(inner, binary=clean_bin)

    preamble, smi_tok = linux_nvidia_path_preamble(binary=binary)
    base_proc_cmd = (
        f"{smi_tok}{top_idx_flag} --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
        "--format=csv,noheader,nounits"
    )
    pmon_cmd = f"{smi_tok} pmon{pmon_idx_flag} -c 1 -s u"
    # Capture compute-apps exit code, remote Linux process user + cgroup, and pmon exit code.
    return (
        f"{preamble}{base_proc_cmd}; rc=$?; echo '{_PS_MARKER}':$rc; "
        f"ps -eo pid=,user:64=,cgroup:128= 2>/dev/null || ps -eo pid=,user:64=; "
        f"pmon_out=$({pmon_cmd} 2>/dev/null); pmon_rc=$?; echo '{_PMON_MARKER}':$pmon_rc; "
        'printf \'%s\\n\' "$pmon_out"'
    )


def parse_combined_compute_apps_and_pmon(
    stdout: str,
    *,
    uuid_to_index: Mapping[str, int] | None = None,
    index_to_uuid: Mapping[int, str] | None = None,
) -> tuple[list[dict[str, Any]], int | None, str, dict[tuple[int, int], dict[str, Any]], bool]:
    """Parse combined compute-apps (+ Linux `ps`) + `pmon -c 1 -s u` output.

    Returns `(processes, apps_rc, apps_part, pmon_map, pmon_available)`.
    Attaches `smPct`, `memPct`, and `pmonType` to matched compute processes, and
    preserves active pmon-only compute processes (`C` in type with positive `smPct`/`memPct`).
    Explicit non-zero `---REXP-PMON---:<rc>` (or `REXP_PMON_FAILED`) strictly yields `pmon_available=False`.
    """
    text = str(stdout or "")
    pmon_part = ""
    pmon_rc: int | None = None
    head = text
    if _PMON_MARKER in text:
        head, pmon_rest = text.split(_PMON_MARKER, 1)
        first_pmon_nl = pmon_rest.find("\n")
        if first_pmon_nl == -1:
            pmon_rc_token, pmon_part = pmon_rest.strip(), ""
        else:
            pmon_rc_token, pmon_part = pmon_rest[:first_pmon_nl].strip(), pmon_rest[first_pmon_nl + 1 :]
        if pmon_rc_token.startswith(":"):
            rc_str = pmon_rc_token[1:].strip()
            if rc_str.lstrip("-").isdigit():
                pmon_rc = int(rc_str)

    apps_rc: int | None = None
    pid_users: dict[int, str] = {}
    pid_in_slurm_cg: dict[int, bool] = {}
    if _PS_MARKER in head:
        apps_part, rest = head.split(_PS_MARKER, 1)
        first_nl = rest.find("\n")
        if first_nl == -1:
            rc_token, ps_part = rest.strip(), ""
        else:
            rc_token, ps_part = rest[:first_nl].strip(), rest[first_nl + 1 :]
        if rc_token.startswith(":"):
            rc_str = rc_token[1:].strip()
            if rc_str.lstrip("-").isdigit():
                apps_rc = int(rc_str)
        pid_users, pid_in_slurm_cg = parse_ps_output(ps_part)
    else:
        apps_part = head

    procs = parse_compute_apps_output(
        apps_part,
        pid_users=pid_users or None,
        pid_in_slurm_cgroup=pid_in_slurm_cg or None,
    )
    if pmon_rc is not None and pmon_rc != 0:
        pmon_map, pmon_available = {}, False
    else:
        pmon_map, pmon_available = parse_pmon_output(pmon_part)

    u2i = dict(uuid_to_index or {})
    i2u = dict(index_to_uuid or {})
    if u2i and not i2u:
        i2u = {int(idx): str(uuid) for uuid, idx in u2i.items()}
    elif i2u and not u2i:
        u2i = {str(uuid): int(idx) for idx, uuid in i2u.items()}

    pmon_by_pid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for (g_idx, pid), pm in pmon_map.items():
        pmon_by_pid.setdefault(pid, []).append((g_idx, pm))

    matched_keys: set[tuple[int, int]] = set()
    for proc in procs:
        pid = int(proc["pid"])
        gpu_uuid = str(proc.get("gpuUuid") or "").strip()
        gpu_idx = u2i.get(gpu_uuid) if gpu_uuid else None
        pm_match: dict[str, Any] | None = None
        if gpu_idx is not None and (gpu_idx, pid) in pmon_map:
            pm_match = pmon_map[(gpu_idx, pid)]
            matched_keys.add((gpu_idx, pid))
            proc["gpuIndex"] = gpu_idx
        elif gpu_idx is None:
            candidates = pmon_by_pid.get(pid) or []
            if len(candidates) == 1:
                cand_idx, cand_pm = candidates[0]
                pm_match = cand_pm
                matched_keys.add((cand_idx, pid))
                proc["gpuIndex"] = cand_idx
        if pm_match is not None:
            proc["smPct"] = pm_match["smPct"]
            proc["memPct"] = pm_match["memPct"]
            proc["pmonType"] = pm_match["type"]

    # Preserve active pmon-only compute processes (type containing 'C' with positive smPct or memPct)
    for (g_idx, pid), pm in sorted(pmon_map.items()):
        if (g_idx, pid) in matched_keys:
            continue
        type_parts = {p.strip() for p in str(pm.get("type") or "").upper().split("+") if p.strip()}
        if "C" not in type_parts:
            continue
        sm_val = pm.get("smPct")
        mem_val = pm.get("memPct")
        has_positive_compute = (sm_val is not None and float(sm_val) > 0.0) or (
            mem_val is not None and float(mem_val) > 0.0
        )
        if not has_positive_compute:
            continue
        raw_cmd = str(pm.get("command") or "").strip()
        short_name = re.split(r"[/\\]", raw_cmd)[-1] if raw_cmd else f"pid-{pid}"
        entry: dict[str, Any] = {
            "gpuUuid": i2u.get(g_idx, ""),
            "gpuIndex": g_idx,
            "pid": pid,
            "name": short_name or f"pid-{pid}",
            "fullName": raw_cmd or short_name or f"pid-{pid}",
            "usedMiB": 0,
            "smPct": sm_val,
            "memPct": mem_val,
            "pmonType": pm["type"],
            "pmonOnly": True,
        }
        if pid in pid_users:
            entry["user"] = pid_users[pid]
        if pid_in_slurm_cg.get(pid):
            entry["inSlurmCgroup"] = True
        procs.append(entry)

    return procs, apps_rc, apps_part, pmon_map, pmon_available


def parse_combined_compute_apps_with_rc(stdout: str) -> tuple[list[dict[str, Any]], int | None, str]:
    """Parse combined `nvidia-smi --query-compute-apps` (+ `ps` + optional `pmon`) returning 3-tuple."""
    procs, apps_rc, apps_part, _, _ = parse_combined_compute_apps_and_pmon(stdout)
    return procs, apps_rc, apps_part


def parse_combined_compute_apps_output(stdout: str) -> list[dict[str, Any]]:
    """Parse combined `nvidia-smi --query-compute-apps` + `ps` (+ optional `pmon`) output."""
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
        interval_s = interval_ms / 1000.0
        process_poll_s = max(2.0, float(cfg.get("processPollMs", 10000)) / 1000.0)
        binary = cfg.get("binary")
        mon_cfg = ctx.registry.get_plugin_config("modules", "monitor") or {}
        idle_util = float(mon_cfg.get("idleUtilThreshold", 5))
        idle_mem = float(mon_cfg.get("idleMemMiBThreshold", 500))
        filter_re = re.compile(str(node["gpuFilter"])) if node.get("gpuFilter") else None

        node_id = str(node["id"])
        ssh_target = node["ssh"]
        is_windows = str(node.get("os") or "linux").lower() == "windows"
        by_idx: dict[int, dict[str, Any]] = {}
        seen_in_cycle: set[int] = set()
        cycle_dirty_box: list[bool] = [False]
        last_idx_box: list[int] = [-1]
        flush_timer_box: list[threading.Timer | None] = [None]
        timer_gen_box: list[int] = [0]
        state_lock = threading.Lock()
        connected_flag = [False]
        first_cycle_polled = [False]
        stop_event = threading.Event()
        poll_now_event = threading.Event()

        init_live_node = ctx.store.get_node(node_id) if hasattr(ctx.store, "get_node") else None
        known_real_indices = (
            ctx.store.get_known_real_gpu_indices(node_id)
            if hasattr(ctx.store, "get_known_real_gpu_indices")
            else None
        )
        stream_healthy_idxs, _all_excluded_init = resolve_healthy_gpu_indices(
            node,
            init_live_node if isinstance(init_live_node, Mapping) else None,
            known_real_indices=known_real_indices,
        )
        cmd = build_nvidia_smi_cmd(
            f"--query-gpu={GPU_FIELDS} --format=csv,noheader,nounits -lms {interval_ms}",
            gpu_indices=stream_healthy_idxs if stream_healthy_idxs else None,
            is_windows=is_windows,
            binary=binary,
            exec_replace=not is_windows,
        )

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

        def _take_pending_snapshot_locked(*, prune_stale: bool = False) -> list[dict[str, Any]] | None:
            t = flush_timer_box[0]
            if t is not None:
                t.cancel()
                flush_timer_box[0] = None
                timer_gen_box[0] += 1
            if prune_stale and seen_in_cycle:
                for stale_k in [k for k in by_idx if k not in seen_in_cycle]:
                    by_idx.pop(stale_k, None)
            if not cycle_dirty_box[0] or not by_idx:
                cycle_dirty_box[0] = False
                return None
            ordered = [dict(by_idx[k]) for k in sorted(by_idx.keys())]
            cycle_dirty_box[0] = False
            return ordered

        def _flush_batch(expected_gen: int) -> None:
            with state_lock:
                if expected_gen != timer_gen_box[0]:
                    return
                # 120ms timer flush NEVER prunes unreceived GPU slots (prevents slow-SSH partial-cycle flicker)
                ordered = _take_pending_snapshot_locked(prune_stale=False)
            if ordered:
                _flush_snapshot(ordered)

        def _on_state(state: str, detail: dict[str, Any]) -> None:
            connected_flag[0] = state == "connected"
            if not connected_flag[0]:
                first_cycle_polled[0] = False
                with state_lock:
                    t = flush_timer_box[0]
                    if t is not None:
                        t.cancel()
                        flush_timer_box[0] = None
                    timer_gen_box[0] += 1
                    by_idx.clear()
                    seen_in_cycle.clear()
                    cycle_dirty_box[0] = False
                    last_idx_box[0] = -1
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
                    # Cycle wrap boundary: prune slots missing across the ENTIRE completed cycle,
                    # and flush PREVIOUS cycle ONLY if not already flushed by the 120ms timer.
                    prev_cycle_snapshot = _take_pending_snapshot_locked(prune_stale=True)
                    seen_in_cycle.clear()
                by_idx[idx] = parsed
                seen_in_cycle.add(idx)
                cycle_dirty_box[0] = True
                last_idx_box[0] = idx
                if flush_timer_box[0] is None and not stop_event.is_set():
                    timer_gen_box[0] += 1
                    my_gen = timer_gen_box[0]
                    timer = threading.Timer(0.12, _flush_batch, args=(my_gen,))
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

        inactivity_timeout_s = max(30.0, 5.0 * interval_s)
        stream_kwargs: dict[str, Any] = {
            "on_line": _on_line,
            "on_state": _on_state,
            "on_error": _on_error,
        }
        try:
            sig = inspect.signature(ctx.ssh_runner.stream)
            if "inactivity_timeout_s" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                stream_kwargs["inactivity_timeout_s"] = inactivity_timeout_s
        except (TypeError, ValueError):
            pass

        stream = ctx.ssh_runner.stream(
            ssh_target,
            cmd,
            **stream_kwargs,
        )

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
            target_indices = healthy_idxs if ((has_excluded or cfg_excluded) and healthy_idxs) else None
            return build_compute_apps_probe_cmd(target_indices, is_windows=is_windows, binary=binary), False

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
                            pmon_available=False,
                        )
                    continue
                res = ctx.ssh_runner.exec(ssh_target, proc_cmd, timeout_s=10.0)
                if res.get("returncode") == -1:
                    continue
                stdout = str(res.get("stdout") or "")
                if not is_windows and _PS_MARKER not in stdout:
                    continue
                with state_lock:
                    uuid_to_index = {
                        str(v["uuid"]): int(k)
                        for k, v in by_idx.items()
                        if v.get("uuid") and not v.get("excluded")
                    }
                    index_to_uuid = {idx_v: u for u, idx_v in uuid_to_index.items()}
                procs, apps_rc, apps_part, _, pmon_available = parse_combined_compute_apps_and_pmon(
                    stdout,
                    uuid_to_index=uuid_to_index,
                    index_to_uuid=index_to_uuid,
                )
                # Fail-closed error checks MUST run unconditionally (even when partial procs were parsed).
                if is_windows:
                    # When _PMON_MARKER is present, compute-apps exited 0 (via `&&`) even if pmon returned non-zero.
                    if _NVML_ERROR_RE.search(apps_part):
                        continue
                    if _PMON_MARKER not in stdout and not res.get("ok"):
                        continue
                else:
                    if (apps_rc is not None and apps_rc != 0) or _NVML_ERROR_RE.search(apps_part):
                        continue
                ctx.store.update_processes(
                    node_id,
                    procs,
                    idle_util_threshold=idle_util,
                    idle_mem_mib_threshold=idle_mem,
                    pmon_available=pmon_available,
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
                timer_gen_box[0] += 1
            stream.stop()
            if proc_thread.is_alive():
                proc_thread.join(timeout=2.0)

        return _CollectorHandle(_stop)
