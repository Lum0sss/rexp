"""Environment probing shared by services and the scheduler.

Request paths (platform_facts / env_list) must NEVER block on a stale env
probe: probing spawns a subprocess that imports torch in the target conda env
and can take up to 180s. Instead, serve the last-known cache immediately and
refresh in a background thread (single in-flight refresh per env).
Only the very first probe (no cache at all) blocks, so a fresh platform still
returns real data once.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone as dt_timezone

from rexp.core.paths import Paths
from rexp.core.state_store import StateStore

_STALE_AFTER_SECONDS = 300
_PROBE_LOCKS: dict[str, threading.Lock] = {}
_PROBE_LOCKS_GUARD = threading.Lock()


def _probe_lock(name: str) -> threading.Lock:
    with _PROBE_LOCKS_GUARD:
        return _PROBE_LOCKS.setdefault(name, threading.Lock())


def env_cache_stale(store: StateStore, name: str) -> bool:
    cache = store.get_env_cache(name)
    if not cache or not cache.get("detected_at"):
        return True
    try:
        age = (
            datetime.now(dt_timezone.utc)
            - datetime.fromisoformat(cache["detected_at"])
        ).total_seconds()
        return age >= _STALE_AFTER_SECONDS
    except (ValueError, TypeError):
        return True


def probe_env_cache_sync(store: StateStore, node_cfg, name: str) -> None:
    """Blocking probe for the first query or an explicit detail refresh."""
    from rexp.core.provenance import environment_snapshot, installed_packages
    from rexp.server.scheduler import resolve_env_python

    py = resolve_env_python(node_cfg, name)
    if not py:
        store.set_env_cache(name, package_inventory_error="Could not resolve environment interpreter")
        return
    try:
        from rexp.server.lab import probe_options
        options = probe_options(store.paths, name)
        info = environment_snapshot(py, **options)
        inventory = installed_packages(py, **options)
        store.set_env_cache(
            name,
            python=py,
            python_version=info.get("python"),
            torch=info.get("torch"),
            cuda=info.get("cuda"),
            cuda_available=(None if info.get("cuda_available") is None else int(bool(info["cuda_available"]))),
            torch_npu=info.get("torch_npu"),
            npu_available=(None if info.get("npu_available") is None else int(bool(info["npu_available"]))),
            npu_device_count=info.get("npu_device_count"),
            npu_error=info.get("npu_error"),
            torch_musa=info.get('torch_musa'),
            musa_available=(None if info.get('musa_available') is None else int(bool(info['musa_available']))),
            musa_device_count=info.get('musa_device_count'),
            musa_error=info.get('musa_error'),
            packages=inventory.get("packages") if not inventory.get("package_inventory_error") else None,
            package_inventory_error=inventory.get("package_inventory_error"),
        )
    except Exception as exc:
        store.set_env_cache(name, python=py, package_inventory_error=f"{type(exc).__name__}: {exc}")


def ensure_env_cache_async(paths: Paths, node_cfg, name: str) -> bool:
    """Start a background refresh if none is in flight; never blocks."""
    lock = _probe_lock(name)
    if not lock.acquire(blocking=False):
        return False

    def task() -> None:
        try:
            store = StateStore(paths)
            try:
                probe_env_cache_sync(store, node_cfg, name)
            finally:
                store.close()
        finally:
            lock.release()

    threading.Thread(target=task, daemon=True).start()
    return True


def probe_env(store: StateStore, node_cfg, name: str, paths: Paths) -> None:
    """Request-path entry: stale cache -> background refresh; no cache -> sync once."""
    if not env_cache_stale(store, name):
        return
    if store.get_env_cache(name) is None:
        probe_env_cache_sync(store, node_cfg, name)
    else:
        ensure_env_cache_async(paths, node_cfg, name)
