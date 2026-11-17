"""Backend-specific environment checks and runner device visibility.

Importing this module does not import PyTorch or initialize a device runtime.
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
import re


def ascend_runtime_environment(inherited=None):
    """Use installed vendor libraries for non-login SSH, without running shell profiles.

    Preserve user-supplied paths and container masks. Only existing standard
    installation directories are appended; no driver/framework installation.
    """
    env = dict(os.environ if inherited is None else inherited)
    root = Path('/usr/local/Ascend')
    # CANN 9 images use cann/; older installations use ascend-toolkit/latest.
    # Select one installation, preserving an explicitly configured version.
    toolkit = next((path for path in [
        Path(env[key]) for key in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME') if env.get(key)
    ] + [root / 'cann', root / 'ascend-toolkit/latest'] if path.is_dir()), None)
    paths = {
        'PATH': [root / 'driver/tools', root / 'driver/bin'],
        'LD_LIBRARY_PATH': [root / 'driver/lib64', root / 'driver/lib64/common',
                            root / 'driver/lib64/driver'],
    }
    if toolkit:
        paths['PATH'] += [toolkit / 'bin', toolkit / 'tools/ccec_compiler/bin']
        paths['LD_LIBRARY_PATH'] += [toolkit / 'lib64', toolkit / 'lib64/plugin/opskernel',
            toolkit / 'lib64/plugin/nnengine',
            toolkit / f'opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/{platform.machine()}']
        paths['PYTHONPATH'] = [toolkit / 'python/site-packages', toolkit / 'opp/built-in/op_impl/ai_core/tbe']
        for key, path in {'ASCEND_HOME_PATH': toolkit, 'ASCEND_TOOLKIT_HOME': toolkit,
                          'ASCEND_OPP_PATH': toolkit / 'opp', 'ASCEND_AICPU_PATH': toolkit}.items():
            if path.is_dir():
                env.setdefault(key, str(path))
    for key, candidates in paths.items():
        values = [v for v in env.get(key, '').split(os.pathsep) if v]
        for path in candidates:
            if path.is_dir() and str(path) not in values:
                values.append(str(path))
        if values:
            env[key] = os.pathsep.join(values)
    return env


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


def musa_visible_ids(mask: str | None) -> set[int] | None:
    """MUSA accepts numeric IDs. Invalid strings can silently expose every card."""
    if mask is None:
        return None
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
        return set()
    ids = [int(part) for part in mask.split(',')]
    return set(ids) if len(ids) == len(set(ids)) else set()


def accelerator_runtime_environment(inherited=None):
    env = ascend_runtime_environment(inherited)
    root = Path(env.get('MUSA_HOME') or '/usr/local/musa')
    for key, paths in {'PATH': [root / 'bin'], 'LD_LIBRARY_PATH': [root / 'lib', root / 'lib64']}.items():
        values = [part for part in env.get(key, '').split(os.pathsep) if part]
        for path in paths:
            if path.is_dir() and str(path) not in values:
                values.append(str(path))
        if values:
            env[key] = os.pathsep.join(values)
    return env


def node_backend(node: dict) -> str:
    """Old databases with NVIDIA inventory predate the backend field."""
    return node.get("accelerator_backend") or "cuda"


def environment_error(cache: dict | None, backend: str) -> str | None:
    if backend == 'musa':
        if not cache or cache.get('musa_available') is None:
            return 'MUSA capability has not been checked; refresh the experiment environment'
        if not cache.get('musa_available'):
            return cache.get('musa_error') or 'experiment environment has no usable torch_musa runtime'
        return None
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
    env["REXP_ACCELERATOR_BACKEND"] = backend
    devices = node.get("gpu_devices") or []
    if isinstance(devices, str):
        devices = json.loads(devices)
    visibility = {d["index"]: d.get("uuid") or str(d["index"]) for d in devices}
    env["CUDA_VISIBLE_DEVICES"] = "" if backend in ("npu", "musa") else ",".join(
        visibility.get(index, str(index)) for index in device_ids
    )
    if backend == "npu":
        allowed = ascend_visible_ids(inherited.get("ASCEND_RT_VISIBLE_DEVICES"))
        if allowed is not None:
            if not set(device_ids).issubset(allowed):
                raise ValueError("assigned NPU is outside inherited ASCEND_RT_VISIBLE_DEVICES")
        # An invalid first ID is treated as an empty visible list by torch_npu.
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, sorted(device_ids))) if device_ids else "-1"
    if backend == 'musa':
        allowed = musa_visible_ids(inherited.get('MUSA_VISIBLE_DEVICES'))
        if allowed is not None and not set(device_ids).issubset(allowed):
            raise ValueError('assigned GPU is outside inherited MUSA_VISIBLE_DEVICES')
        if any(index not in visibility for index in device_ids):
            raise ValueError('assigned MUSA GPU has no verified runtime index')
        env['MUSA_VISIBLE_DEVICES'] = ','.join(map(str, device_ids)) if device_ids else '-1'
        env['ASCEND_RT_VISIBLE_DEVICES'] = '-1'
    return env


def search_controller_environment(node: dict, inherited: dict) -> dict:
    """No compute lease on the controller; preserve the host scope for workers.

    Ray owns CPU slots only. Prevent its NPU manager from clearing the mask
    before each non-reused worker can obtain a platform lease.
    """
    env = dict(inherited)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["REXP_ACCELERATOR_BACKEND"] = node_backend(node)
    if node_backend(node) == "npu":
        env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
    if node_backend(node) == 'musa':
        # Preserve the inherited MUSA mask for workers. Only the platform lease
        # selects a device; Ray has zero GPU resources and must not set the mask.
        env['RAY_EXPERIMENTAL_NOSET_MUSA_VISIBLE_DEVICES'] = '1'
    return env
