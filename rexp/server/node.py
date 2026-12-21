"""Local node hardware detection (fault-tolerant, offline)."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import os
import platform as _platform
import re
import shutil
import socket
import subprocess

from rexp.core.accelerators import ascend_visible_ids, ascend_runtime_environment, musa_visible_ids, accelerator_runtime_environment


HARDWARE_FIELDS = (
    "hostname", "os", "cpu_cores", "ram_gb", "gpu_name", "gpu_count",
    "gpu_vram_mb", "gpu_driver", "gpu_devices", "accelerator_backend", "accelerator_probe_error",
)


def public_hardware(detected: dict) -> dict:
    """Return host facts without the platform interpreter's legacy DB fields."""
    facts = {key: detected.get(key) for key in HARDWARE_FIELDS}
    if isinstance(facts["gpu_devices"], str):
        facts["gpu_devices"] = json.loads(facts["gpu_devices"])
    return facts


def detect_local_node(platform_version: str = "") -> dict:
    hostname = socket.gethostname()
    cpu_cores = _available_cpu_cores()
    ram_gb = _available_ram_gb()
    diagnostics = {}
    gpu_name, gpu_count, gpu_vram_mb, driver, devices = _detect_gpus(diagnostics)
    return {
        "hostname": hostname,
        "os": _platform.platform(),
        "cpu_cores": cpu_cores,
        "ram_gb": round(ram_gb, 1),
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "gpu_vram_mb": gpu_vram_mb,
        "gpu_driver": driver,
        "gpu_devices": json.dumps(devices),
        "accelerator_backend": devices[0].get("backend", "cuda") if devices else diagnostics.get('backend'),
        "accelerator_probe_error": diagnostics.get("error"),
        # Keep legacy DB columns cleared; CUDA/PyTorch belong to experiment envs.
        "cuda": None,
        "torch": None,
        "python": _platform.python_version(),
        "platform_version": platform_version,
    }


def _read_resource_file(filename: str) -> str:
    try:
        return Path(filename).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _cgroup_paths(controller: str, filename: str) -> list[str]:
    """Check process groups and parents as well as container-mounted roots."""
    if _platform.system() != "Linux":
        return []
    root = Path("/sys/fs/cgroup") / controller if controller else Path("/sys/fs/cgroup")
    groups = [root]
    for line in _read_resource_file("/proc/self/cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3 or (controller not in fields[1].split(",") if controller else fields[1] != ""):
            continue
        relative = Path(fields[2].lstrip("/"))
        if ".." in relative.parts:
            continue
        current = root / relative
        while current != root:
            groups.append(current)
            current = current.parent
    return [str(group / filename) for group in dict.fromkeys(groups)]


def _available_cpu_cores() -> int:
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    for filename in _cgroup_paths("", "cpu.max"):
        fields = _read_resource_file(filename).split()
        if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit() and int(fields[1]) > 0:
            limits.append(max(1, math.ceil(int(fields[0]) / int(fields[1]))))
    for filename in _cgroup_paths("cpu", "cpu.cfs_quota_us"):
        quota = _read_resource_file(filename)
        period = _read_resource_file(str(Path(filename).with_name("cpu.cfs_period_us")))
        if quota.isdigit() and period.isdigit() and int(quota) > 0 and int(period) > 0:
            limits.append(max(1, math.ceil(int(quota) / int(period))))
    return max(1, min(limits))


def _available_ram_gb() -> float:
    host = _total_ram_gb()
    limits = [host] if host > 0 else []
    for controller, name in (("", "memory.max"), ("memory", "memory.limit_in_bytes")):
        for filename in _cgroup_paths(controller, name):
            value = _read_resource_file(filename)
            # v1 uses a near-int64 maximum to represent unlimited memory.
            if value.isdigit() and 0 < int(value) < (1 << 60):
                limits.append(int(value) / (1024**3))
    return min(limits) if limits else 0.0


def _total_ram_gb() -> float:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024**3)
        return 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return pages * page_size / (1024**3)
    except (OSError, ValueError, AttributeError):
        pass
    if _platform.system() == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=5)
            if out.returncode == 0:
                return int(out.stdout.strip()) / (1024**3)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return 0.0


def _detect_gpus(diagnostics=None) -> tuple[str, int, int, str, list[dict]]:
    diagnostics = diagnostics if diagnostics is not None else {}
    detected = _detect_nvidia_gpus()
    if detected[1]:
        return detected
    detected = _detect_musa_gpus(diagnostics)
    if detected[1] or diagnostics.get('backend') == 'musa':
        return detected
    detected = _detect_npus(diagnostics)
    if detected[1]:
        diagnostics.pop('error', None)
    return detected


def _detect_musa_gpus(diagnostics=None) -> tuple[str, int, int, str, list[dict]]:
    """Read vendor JSON only; never import torch or initialize MUSA."""
    diagnostics = diagnostics if diagnostics is not None else {}
    try:
        out = subprocess.run(['mthreads-gmi', '-q', '--json'], capture_output=True,
                             text=True, timeout=15, env=accelerator_runtime_environment())
    except FileNotFoundError:
        return '', 0, 0, '', []
    except (OSError, subprocess.TimeoutExpired) as exc:
        diagnostics.update(backend='musa', error=f'mthreads-gmi probe failed: {exc}')
        return '', 0, 0, '', []
    # Other vendor probes/tests may return their own text for unknown commands.
    if out.returncode != 0:
        diagnostics.update(backend='musa', error='mthreads-gmi failed: ' + (getattr(out, 'stderr', '') or out.stdout)[-1000:])
        return '', 0, 0, '', []
    try:
        payload = json.loads(out.stdout)
        rows = payload['GPU']
        if not isinstance(rows, list):
            raise ValueError('GPU must be a list')
        diagnostics['backend'] = 'musa'
        allowed = musa_visible_ids(os.environ.get('MUSA_VISIBLE_DEVICES'))
        devices, seen = [], set()
        for row in rows:
            index = int(row['Index'])
            if index < 0 or index in seen:
                raise ValueError('invalid or duplicate device index')
            seen.add(index)
            if allowed is not None and index not in allowed:
                continue
            # MPC partitions require a separately verified instance identity and
            # runtime mapping. Do not grant the parent physical GPU as a fallback.
            if row.get('DeviceType', 'Physical').lower() != 'physical':
                raise ValueError('MUSA partition mapping is not supported')
            memory = re.fullmatch(r'(\d+)\s*(?:MiB|\[MiB\])', row['FB Memory Usage']['Total'])
            if not memory:
                raise ValueError('unknown MUSA memory units')
            devices.append(dict(index=index, uuid=row.get('GPU UUID'), name=row['Product Name'],
                                memory_mb=int(memory[1]), backend='musa'))
        return ', '.join(d['name'] for d in devices), len(devices), max((d['memory_mb'] for d in devices), default=0), payload.get('Driver Version', ''), devices
    except (ValueError, TypeError, KeyError) as exc:
        diagnostics['error'] = f'mthreads-gmi returned unrecognized inventory: {exc}'
        return '', 0, 0, '', []


def _nvidia_smi_bin() -> str:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    wsl_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_smi.is_file():
        return str(wsl_smi)
    return "nvidia-smi"


def _detect_nvidia_gpus() -> tuple[str, int, int, str, list[dict]]:
    try:
        out = subprocess.run(
            [_nvidia_smi_bin(), "--query-gpu=index,uuid,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            return "", 0, 0, "", []
        lines = [ln for ln in out.stdout.strip().splitlines() if ln.strip()]
        names, vrams, driver, devices = [], [], "", []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 5:
                names.append(parts[2])
                try:
                    memory_mb = int(parts[3])
                    vrams.append(memory_mb)
                    devices.append({"index": int(parts[0]), "uuid": parts[1],
                                    "name": parts[2], "memory_mb": memory_mb})
                except ValueError:
                    pass
                driver = parts[4]
        return ", ".join(names), len(devices), (max(vrams) if vrams else 0), driver, devices
    except Exception:
        return "", 0, 0, "", []


def _detect_npus(diagnostics=None) -> tuple[str, int, int, str, list[dict]]:
    """Read Ascend board/chip/runtime logical mappings without importing torch.

    First delivery targets homogeneous, unpartitioned Ascend Linux nodes.
    Unknown topology is not guessed: no fabricated contiguous device IDs.
    """
    diagnostics = diagnostics if diagnostics is not None else {}
    runtime_env = ascend_runtime_environment()
    try:
        result = subprocess.run(["npu-smi", "info", "-m"], capture_output=True,
                                text=True, timeout=15, env=runtime_env)
        if result.returncode != 0:
            diagnostics["error"] = "npu-smi failed: " + (getattr(result, "stderr", "") or result.stdout)[-1000:]
            return "", 0, 0, "", []
        devices = []
        seen = set()
        # Newer npu-smi includes a physical ID between the runtime ID and name.
        name_start = 4 if re.search(r"Chip\s+Phy-ID", result.stdout, re.IGNORECASE) else 3
        allowed = ascend_visible_ids(os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
        for line in result.stdout.splitlines():
            fields = line.replace("|", " ").split()
            if len(fields) < 4 or not all(value.isdigit() for value in fields[:3]):
                continue
            card, chip, logical = map(int, fields[:3])
            if allowed is not None and logical not in allowed:
                continue
            if logical in seen:
                continue
            seen.add(logical)
            memory_mb = 0
            try:
                memory = subprocess.run(
                    ["npu-smi", "info", "-t", "memory", "-i", str(card), "-c", str(chip)],
                    capture_output=True, text=True, timeout=10, env=runtime_env)
                if memory.returncode == 0:
                    capacity = re.search(r"(?:HBM|Memory)\s+Capacity\s*\(\s*MB\s*\)\s*:\s*(\d+)",
                                         memory.stdout, re.IGNORECASE)
                    if capacity:
                        memory_mb = int(capacity.group(1))
            except (OSError, subprocess.TimeoutExpired):
                pass
            devices.append({"index": logical, "uuid": None, "name": " ".join(fields[name_start:]),
                            "memory_mb": memory_mb, "backend": "npu",
                            "card_id": card, "chip_id": chip})
        if not devices and allowed is None:
            diagnostics["error"] = "npu-smi returned no recognized logical devices; inspect npu-smi info -m"
        devices.sort(key=lambda device: device["index"])
        return (", ".join(d["name"] for d in devices), len(devices),
                max((d["memory_mb"] for d in devices), default=0), "", devices)
    except FileNotFoundError:
        return "", 0, 0, "", []
    except (OSError, subprocess.TimeoutExpired) as exc:
        diagnostics["error"] = f"npu-smi probe failed: {exc}"
        return "", 0, 0, "", []
