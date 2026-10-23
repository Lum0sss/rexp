"""Backend-specific environment checks and runner device visibility.

Importing this module does not import PyTorch or initialize a device runtime.
"""

from __future__ import annotations

import json
import re


def ascend_visible_ids(mask: str | None) -> set[int] | None:
    """Accept complete, increasing runtime masks; malformed masks expose nothing.

    A missing mask means unrestricted. Empty / -1 hide all devices. Rejecting
    malformed lists avoids granting a device beyond torch_npu's parsed prefix.
    """
    if mask is None:
        return None
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
        return set()
    ids = [int(part) for part in mask.split(",")]
    return set(ids) if all(a < b for a, b in zip(ids, ids[1:])) else set()


def node_backend(node: dict) -> str:
    """Old databases with NVIDIA inventory predate the backend field."""
    return node.get("accelerator_backend") or "cuda"


def environment_error(cache: dict | None, backend: str) -> str | None:
    if backend == "npu":
        if not cache or cache.get("npu_available") is None:
            return "Ascend NPU capability has not been checked; refresh the experiment environment"
        if not cache.get("npu_available"):
            return cache.get("npu_error") or "experiment environment has no usable Ascend PyTorch NPU runtime"
    elif cache and cache.get("cuda_available") == 0:
        return "experiment environment has no CUDA-capable PyTorch"
    return None


def runner_device_environment(node: dict, device_ids: list[int], inherited: dict) -> dict:
    """Build masks before the runner imports torch; never alter parent settings.

    ASCEND_RT_VISIBLE_DEVICES uses runtime logical IDs, not board/chip IDs.
    ASCEND_VISIBLE_DEVICES is a container-launch setting and is not rewritten.
    """
    env = dict(inherited)
    backend = node_backend(node)
    devices = node.get("gpu_devices") or []
    if isinstance(devices, str):
        devices = json.loads(devices)
    visibility = {d["index"]: d.get("uuid") or str(d["index"]) for d in devices}
    env["CUDA_VISIBLE_DEVICES"] = "" if backend == "npu" else ",".join(
        visibility.get(index, str(index)) for index in device_ids
    )
    if backend == "npu":
        allowed = ascend_visible_ids(inherited.get("ASCEND_RT_VISIBLE_DEVICES"))
        if allowed is not None:
            if not set(device_ids).issubset(allowed):
                raise ValueError("assigned NPU is outside inherited ASCEND_RT_VISIBLE_DEVICES")
        # An invalid first ID is treated as an empty visible list by torch_npu.
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, sorted(device_ids))) if device_ids else "-1"
    return env
