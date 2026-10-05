"""Local node hardware detection (fault-tolerant, offline)."""

from __future__ import annotations

import ctypes
import json
import os
import platform as _platform
import socket
import subprocess


HARDWARE_FIELDS = (
    "hostname", "os", "cpu_cores", "ram_gb", "gpu_name", "gpu_count",
    "gpu_vram_mb", "gpu_driver", "gpu_devices",
)


def public_hardware(detected: dict) -> dict:
    """Return host facts without the platform interpreter's legacy DB fields."""
    facts = {key: detected.get(key) for key in HARDWARE_FIELDS}
    if isinstance(facts["gpu_devices"], str):
        facts["gpu_devices"] = json.loads(facts["gpu_devices"])
    return facts


def detect_local_node(platform_version: str = "") -> dict:
    hostname = socket.gethostname()
    cpu_cores = os.cpu_count() or 1
    ram_gb = _total_ram_gb()
    gpu_name, gpu_count, gpu_vram_mb, driver, devices = _detect_gpus()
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
        # Keep legacy DB columns cleared; CUDA/PyTorch belong to experiment envs.
        "cuda": None,
        "torch": None,
        "python": _platform.python_version(),
        "platform_version": platform_version,
    }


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


def _detect_gpus() -> tuple[str, int, int, str, list[dict]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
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
