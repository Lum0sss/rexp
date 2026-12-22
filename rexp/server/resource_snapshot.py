"""Vendor CLI telemetry and external device occupancy detection.

No Torch imports and no invented zero measurements.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from pathlib import Path

from rexp.core.accelerators import accelerator_runtime_environment, node_backend
from rexp.core.device_policy import devices_from_node
from rexp.core.state_store import now_iso
from rexp.server.node import detect_local_node, public_hardware

EXTERNAL_VRAM_THRESHOLD_MIB = 512.0


def vram_busy_threshold_mb(backend: str | None, total_gib: float | None = None, default_mb: float = 512.0) -> float:
    """Return proc-less VRAM threshold (MiB) above which a device is treated as non-idle.

    Huawei Ascend 910B/A3 CANN firmware reserves ~2.8–3.3 GiB of HBM at idle even
    with zero compute processes, so proc-less occupancy on NPU uses a 4.5 GiB / 8%
    floor while any listed compute process still marks the chip busy immediately.
    """
    if (backend or "").lower() == "npu":
        total_mb = (float(total_gib) * 1024.0) if total_gib else 65536.0
        return max(4608.0, total_mb * 0.08)
    return float(default_mb)


def command(args: list[str]) -> str:
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=15,
        env=accelerator_runtime_environment(),
    )
    if result.returncode:
        raise ValueError("Accelerator probe failed")
    return result.stdout


def number(value) -> float | None:
    text = str(value if value is not None else "").replace("[", "").replace("]", "")
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:%|W|C|MiB|MB|MHz)?\s*", text)
    return float(match[1]) if match else None


def process_username(pid: int) -> str | None:
    """Resolve the OS username owning a process ID without failing on exit."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    status_path = Path(f"/proc/{pid}/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Uid:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        import pwd
                        return pwd.getpwuid(int(parts[1])).pw_name
        except (OSError, KeyError, ValueError):
            pass
    if os.name != "nt":
        try:
            result = subprocess.run(
                ["ps", "-o", "user=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.returncode == 0:
                user = result.stdout.strip()
                if user:
                    return user
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


def _resolve_usernames(processes: list[dict]) -> list[dict]:
    cache: dict[int, str | None] = {}
    for proc in processes:
        pid = proc.get("pid")
        if isinstance(pid, int):
            if pid not in cache:
                cache[pid] = process_username(pid)
            proc["username"] = cache[pid]
        else:
            proc["username"] = None
    return processes


def _nvidia_smi_bin() -> str:
    import shutil
    found = shutil.which("nvidia-smi")
    if found:
        return found
    wsl_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_smi.is_file():
        return str(wsl_smi)
    return "nvidia-smi"


def _cuda_processes(gpus: list[dict]) -> tuple[list[dict], str | None]:
    by_uuid = {gpu["uuid"]: gpu["index"] for gpu in gpus if gpu.get("uuid")}
    if not by_uuid:
        return [], None
    try:
        output = command([
            _nvidia_smi_bin(),
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return [], f"Failed to query CUDA compute processes: {exc}"
    processes = []
    for row in csv.reader(output.splitlines()):
        if len(row) != 4:
            continue
        uuid = row[0].strip()
        pid_text = row[1].strip()
        if uuid not in by_uuid or not pid_text.isdigit():
            continue
        mem_mib = number(row[3])
        processes.append({
            "gpuIndex": by_uuid[uuid],
            "gpuUuid": uuid,
            "pid": int(pid_text),
            "processName": row[2].strip() or None,
            "usedMemory": mem_mib / 1024 if mem_mib is not None else None,
        })
    return _resolve_usernames(processes), None


def _musa_processes(rows: list[dict], gpus: list[dict]) -> list[dict]:
    by_index = {gpu["index"]: gpu for gpu in gpus}
    processes = []
    for row in rows:
        try:
            idx = int(row.get("Index"))
        except (TypeError, ValueError):
            continue
        if idx not in by_index:
            continue
        raw_procs = row.get("Processes")
        if isinstance(raw_procs, dict):
            entries = raw_procs.get("Process Info") or raw_procs.get("Processes") or []
            if isinstance(entries, dict):
                entries = [entries]
        elif isinstance(raw_procs, list):
            entries = raw_procs
        else:
            entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            pid_val = entry.get("PID") or entry.get("Pid") or entry.get("pid")
            if pid_val is None or not str(pid_val).strip().isdigit():
                continue
            mem_val = (
                entry.get("Used GPU Memory")
                or entry.get("Used Memory")
                or entry.get("used_memory")
            )
            mem_mib = number(mem_val)
            name = (
                entry.get("Process Name")
                or entry.get("Name")
                or entry.get("process_name")
            )
            processes.append({
                "gpuIndex": idx,
                "gpuUuid": by_index[idx].get("uuid"),
                "pid": int(str(pid_val).strip()),
                "processName": str(name).strip() if name else None,
                "usedMemory": mem_mib / 1024 if mem_mib is not None else None,
            })
    return _resolve_usernames(processes)


def _npu_processes(text: str, devices: list[dict], gpus: list[dict]) -> list[dict]:
    by_board_chip = {
        (d.get("card_id"), d.get("chip_id")): d["index"]
        for d in devices
        if d.get("card_id") is not None and d.get("chip_id") is not None
    }
    by_index = {gpu["index"]: gpu for gpu in gpus}
    processes = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) < 4:
            continue
        loc = re.fullmatch(r"(\d+)\s+(\d+)", cells[0])
        if not loc or not cells[1].isdigit():
            continue
        key = (int(loc[1]), int(loc[2]))
        if key not in by_board_chip:
            continue
        idx = by_board_chip[key]
        mem_mib = number(cells[3])
        host_pid = int(cells[1])
        chosen_pid = host_pid
        if len(cells) >= 5 and cells[4].isdigit():
            cont_pid = int(cells[4])
            if cont_pid > 0 and (Path("/proc") / str(cont_pid)).exists():
                chosen_pid = cont_pid
        processes.append({
            "gpuIndex": idx,
            "gpuUuid": by_index.get(idx, {}).get("uuid"),
            "pid": chosen_pid,
            "processName": cells[2] or None,
            "usedMemory": mem_mib / 1024 if mem_mib is not None else None,
        })
    return _resolve_usernames(processes)


def resource_snapshot(node: dict | None = None) -> dict:
    source = public_hardware(detect_local_node()) if node is None else node
    backend = node_backend(source)
    devices = devices_from_node(source)
    gpus = [
        {
            "index": d["index"],
            "uuid": d.get("uuid") or f"npu-{d.get('card_id')}-{d.get('chip_id')}",
            "name": d.get("name", ""),
            "totalMemory": d.get("memory_mb", 0) / 1024 or None,
        }
        for d in devices
    ]
    processes: list[dict] = []
    process_error: str | None = None

    if backend == "cuda" and devices:
        names = [
            "index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total",
            "temperature.gpu", "fan.speed", "power.draw", "power.limit",
        ]
        rows = list(csv.reader(
            command([_nvidia_smi_bin(), "--query-gpu=" + ",".join(names), "--format=csv,noheader,nounits"]).splitlines()
        ))
        allowed = {d["index"] for d in devices}
        gpus = []
        for row in rows:
            if len(row) < 10 or not row[0].strip().isdigit() or int(row[0]) not in allowed:
                continue
            values = [number(v) for v in row[3:]]
            gpus.append(dict(
                index=int(row[0]),
                uuid=row[1].strip(),
                name=row[2].strip(),
                utilization=values[0],
                usedMemory=values[1] / 1024 if values[1] is not None else None,
                totalMemory=values[2] / 1024 if values[2] is not None else None,
                temperature=values[3],
                fanPercent=values[4],
                powerWatts=values[5],
                powerLimitWatts=values[6],
            ))
        processes, process_error = _cuda_processes(gpus)
    elif backend == "musa" and devices:
        rows = json.loads(command(["mthreads-gmi", "-q", "--json"]))["GPU"]
        for gpu in gpus:
            row = next((r for r in rows if int(r["Index"]) == gpu["index"]), {})
            memory = row.get("FB Memory Usage", {})
            used = number(memory.get("Used"))
            raw_power = row.get("Power Readings") or row.get("GPU Power Readings") or {}
            power_map = {str(k).strip(): v for k, v in raw_power.items()} if isinstance(raw_power, dict) else {}
            power_draw = number(power_map.get("Power Draw") or power_map.get("Average Power Draw"))
            power_limit = number(
                power_map.get("Current Power Limit")
                or power_map.get("Power Limit")
                or power_map.get("Default Power Limit")
            )
            fan_speed = (row.get("Fan") or {}).get("Speed")
            fan_pct = None
            if isinstance(fan_speed, dict):
                vals = [v for v in (number(x) for x in fan_speed.values()) if v is not None]
                fan_pct = round(sum(vals) / len(vals), 1) if vals else None
            else:
                fan_pct = number(fan_speed)
            gpu.update(
                utilization=number(row.get("Utilization", {}).get("Gpu")),
                usedMemory=(used / 1024 if used is not None else None),
                temperature=number(row.get("Temperature", {}).get("GPU Current Temp")),
                powerWatts=power_draw,
                powerLimitWatts=power_limit,
                fanPercent=fan_pct,
            )
        processes = _musa_processes(rows, gpus)
    elif backend == "npu" and devices:
        text = command(["npu-smi", "info"])
        board = None
        board_values: dict = {}
        for line in text.splitlines():
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if len(cells) < 3:
                continue
            identity = re.fullmatch(r"(\d+)(?:\s+(.+))?", cells[0])
            if not identity:
                continue
            if identity[2] and not identity[2].isdigit():
                board = int(identity[1])
                facts = cells[2].split()
                board_values = {
                    "powerWatts": number(facts[0]) if facts else None,
                    "temperature": number(facts[1]) if len(facts) > 1 else None,
                }
            elif board is not None and (not identity[2] or identity[2].isdigit()) and not cells[1].isdigit():
                device = next(
                    (d for d in devices if d.get("card_id") == board and d.get("chip_id") == int(identity[1])),
                    None,
                )
                gpu = next((g for g in gpus if device and g["index"] == device["index"]), None)
                facts = re.fullmatch(r"(\S+)\s+\S+\s*/\s*\S+\s+(\d+)\s*/\s*(\d+)", cells[2])
                if gpu:
                    gpu.update(board_values)
                    if facts:
                        gpu.update(
                            utilization=number(facts[1]),
                            usedMemory=int(facts[2]) / 1024,
                            totalMemory=int(facts[3]) / 1024,
                        )
        processes = _npu_processes(text, devices, gpus)

    return {
        "acceleratorBackend": backend,
        "gpus": gpus,
        "processes": processes,
        "processError": process_error,
        "sampledAt": now_iso(),
    }


def _format_occupancy_summary(users: list[str], procs: list[dict], used_gib: float | None, total_gib: float | None) -> str:
    parts = []
    if users:
        parts.append(", ".join(users))
    elif procs:
        pids = ",".join(str(p["pid"]) for p in procs[:3])
        parts.append(f"pid {pids}")
    if used_gib is not None and total_gib is not None:
        parts.append(f"{used_gib:.1f}/{total_gib:.1f} GiB")
    elif used_gib is not None:
        parts.append(f"{used_gib:.1f} GiB")
    return ", ".join(parts) if parts else "in use"


def external_occupancy(
    node_info: dict,
    *,
    vram_threshold_mb: float | None = None,
    snapshot: dict | None = None,
) -> dict[int, dict]:
    """Identify accelerator devices currently non-idle at the hardware level.

    A device is treated as non-idle if it has any active compute process or its
    used VRAM meets/exceeds `vram_threshold_mb`. Callers exclude platform-owned
    devices so any remaining entry represents an external (non-platform) user
    or lingering unreleased memory.
    """
    if node_backend(node_info) not in ("cuda", "musa", "npu"):
        return {}
    if snapshot is None:
        try:
            snapshot = resource_snapshot(node=node_info)
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
            return {}
    procs_by_gpu: dict[int, list[dict]] = {}
    for proc in snapshot.get("processes") or []:
        idx = proc.get("gpuIndex")
        if isinstance(idx, int):
            procs_by_gpu.setdefault(idx, []).append(proc)
    busy: dict[int, dict] = {}
    for gpu in snapshot.get("gpus") or []:
        idx = gpu.get("index")
        if not isinstance(idx, int):
            continue
        procs = procs_by_gpu.get(idx, [])
        used_gib = gpu.get("usedMemory")
        total_gib = gpu.get("totalMemory")
        used_mb = used_gib * 1024.0 if used_gib is not None else None
        eff_thresh = (
            float(vram_threshold_mb)
            if vram_threshold_mb is not None
            else vram_busy_threshold_mb(node_backend(node_info), total_gib)
        )
        if not procs and (used_mb is None or used_mb < eff_thresh):
            continue
        users = sorted({p["username"] for p in procs if p.get("username")})
        busy[idx] = {
            "index": idx,
            "used_mb": round(used_mb, 1) if used_mb is not None else None,
            "total_mb": round(total_gib * 1024.0, 1) if total_gib is not None else None,
            "used_gib": round(used_gib, 1) if used_gib is not None else None,
            "total_gib": round(total_gib, 1) if total_gib is not None else None,
            "processes": procs,
            "users": users,
            "summary": _format_occupancy_summary(users, procs, used_gib, total_gib),
        }
    return busy
