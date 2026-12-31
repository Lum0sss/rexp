"""Module 5: Unified Cloud Compute API (AutoDL, SCNet + HPC/efile, MornAI, Cloud-to-Slurm + Mock fallback)."""
from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait as futures_wait
import copy
import inspect
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import parse_strict_bool, parse_strict_int
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.providers.scnet import _validate_efile_path, _validate_hpc_ident
from rexp.hub.slurm_cloud import (
    CloudSlurmConflictError,
    CloudSlurmManager,
    DEFAULT_CLOUD_PARTITION,
    ProxyCommandTransport,
    is_provider_snapshot_unhealthy,
    validate_cloud_instance_id,
    validate_ssh_identity_path,
)

_LOG = logging.getLogger("rexp.hub.modules.cloud")
_BUILTIN_CLOUD_PROVIDER_IDS = ("autodl", "scnet", "mornai", "colab")
CLOUD_PROVIDER_IDS = _BUILTIN_CLOUD_PROVIDER_IDS
_DETACH_TRIGGER_POWER_ACTIONS = frozenset({"off", "non_gpu", "release"})
_DEFAULT_PROVIDER_BUDGET_S = 8.0
_DEFAULT_CACHE_FRESH_TTL_S = 5.0
_DEFAULT_CACHE_MAX_STALE_S = 300.0


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _slurm_cloud_config_fingerprint(sc_cfg: Mapping[str, Any], db_path: str) -> str:
    return json.dumps(
        {"dbPath": str(db_path), "cfg": dict(sc_cfg)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _require_authenticated(req: dict[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_writer(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) not in ("writer", "admin"):
        raise RouteError(403, "Writer or admin role required", code="FORBIDDEN")
    return user


def _require_admin(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")
    return user


def _infer_cloud_slurm_db_path(ctx: Any, cfg: Mapping[str, Any]) -> str:
    explicit = str(cfg.get("sqlitePath") or cfg.get("dbPath") or "").strip()
    if explicit:
        return explicit
    store = getattr(ctx, "store", None)
    conn = getattr(store, "_conn", None)
    if conn is not None:
        try:
            rows = conn.execute("PRAGMA database_list").fetchall()
            for row in rows:
                file_path = str(row[2] or "").strip()
                if file_path:
                    return str(Path(file_path).parent / "cloud_slurm.db")
        except Exception:
            pass
    return ":memory:"


def _translate_cloud_slurm_error(exc: Exception) -> RouteError:
    if isinstance(exc, RouteError):
        return exc
    if isinstance(exc, CloudSlurmConflictError):
        return RouteError(exc.http_status, str(exc), code=exc.code, details=exc.details)
    if isinstance(exc, ValueError):
        return RouteError(400, str(exc), code="INVALID_PARAMETER")
    if isinstance(exc, KeyError):
        return RouteError(404, str(exc), code="NOT_FOUND")
    if isinstance(exc, RuntimeError):
        return RouteError(502, str(exc), code="CLOUD_SLURM_ERROR")
    return RouteError(502, str(exc), code="CLOUD_SLURM_ERROR")


def _extract_opt(body: Mapping[str, Any], camel: str, *aliases: str) -> Any:
    for key in (camel, *aliases):
        if key in body and body[key] is not None:
            return body[key]
    return None


def _opt_str(body: Mapping[str, Any], camel: str, *aliases: str) -> str | None:
    """Extract an optional string field, normalizing empty/whitespace-only strings to `None`."""
    raw = _extract_opt(body, camel, *aliases)
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def _translate_scnet_error(exc: Exception) -> RouteError:
    if isinstance(exc, RouteError):
        return exc
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "BW1000 HPC jobs require ppn >=" in msg or "Final GAP_PPN" in msg:
            return RouteError(400, msg, code="BW1000_LOW_PPN")
        return RouteError(400, msg, code="INVALID_PARAMETER")
    if isinstance(exc, KeyError):
        return RouteError(404, str(exc), code="NOT_FOUND")
    if isinstance(exc, RuntimeError):
        return RouteError(502, str(exc), code="SCNET_UPSTREAM_ERROR")
    return RouteError(502, str(exc), code="SCNET_UPSTREAM_ERROR")


def _parse_strict_json_bool(value: Any, label: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"{label} must be a boolean, got {value!r}")


class CloudModulePlugin:
    id = "cloud"
    name = "Cloud Compute Providers"
    version = "0.3.0"
    description = "统一云算力插件路由（AutoDL / SCNet 实例与 HPC/Slurm/efile 调度 / MornAI 实例列表、余额账单、SSH 信息、开关机控制与一键接入 Slurm 集群）。"

    def __init__(
        self,
        *,
        slurm_manager: CloudSlurmManager | None = None,
        provider_budget_s: float | None = None,
        fresh_ttl_s: float = _DEFAULT_CACHE_FRESH_TTL_S,
        max_stale_s: float = _DEFAULT_CACHE_MAX_STALE_S,
    ) -> None:
        self._explicit_slurm_manager = slurm_manager
        self._slurm_manager: CloudSlurmManager | None = slurm_manager
        self._slurm_cfg_fingerprint: str | None = None
        self._slurm_lock = threading.Lock()
        self._reconfig_lock = threading.RLock()
        self._ctx: Any = None
        self._manifest_unsub: Any = None
        self._default_provider_budget_s = provider_budget_s
        self._fresh_ttl_s = max(0.0, float(fresh_ttl_s))
        self._max_stale_s = max(0.0, float(max_stale_s))
        self._fetch_lock = threading.RLock()
        self._fetch_executor: ThreadPoolExecutor | None = None
        self._stopped = False
        self._cache_generation: int = 0
        self._inflight_futs: dict[
            str,
            tuple[Future[tuple[str, dict[str, Any], list[dict[str, Any]], bool]], int, int],
        ] = {}
        self._inflight_force: dict[str, bool] = {}
        self._provider_cache: dict[str, dict[str, Any]] = {}

    def _discover_cloud_provider_ids(self, ctx: Any) -> tuple[str, ...]:
        """Capability-driven cloud provider discovery (`capabilities.slurmAttachable` + built-in cloud providers)."""
        ordered: list[str] = []
        seen: set[str] = set()
        host = getattr(ctx, "host", None) if ctx is not None else None
        providers_map = getattr(host, "providers", None) if host is not None else None

        if isinstance(providers_map, Mapping):
            for pid in _BUILTIN_CLOUD_PROVIDER_IDS:
                if pid not in seen:
                    seen.add(pid)
                    ordered.append(pid)
            for raw_pid, entry in providers_map.items():
                pid = str(raw_pid or "").strip().lower()
                if not pid or pid in seen or pid in ("mock", "static-ssh", "slurm-nodes"):
                    continue
                plugin = entry.get("plugin") if isinstance(entry, Mapping) else entry
                caps = getattr(plugin, "capabilities", None)
                if isinstance(caps, Mapping) and caps.get("slurmAttachable"):
                    seen.add(pid)
                    ordered.append(pid)
            return tuple(ordered)

        return _BUILTIN_CLOUD_PROVIDER_IDS

    def _is_known_cloud_provider(self, ctx: Any, provider_id: str) -> bool:
        pid = str(provider_id or "").strip().lower()
        if not pid or pid in ("mock", "static-ssh", "slurm-nodes"):
            return False
        if pid in self._discover_cloud_provider_ids(ctx):
            return True
        if ctx is not None and hasattr(ctx, "get_provider"):
            prov = ctx.get_provider(pid)
            caps = getattr(prov, "capabilities", None) if prov is not None else None
            if isinstance(caps, Mapping) and caps.get("slurmAttachable"):
                return True
        return False

    def _resolve_fresh_ttl_s(self, ctx: Any) -> float:
        cfg = ctx.get_plugin_config() if (ctx is not None and hasattr(ctx, "get_plugin_config")) else {}
        if isinstance(cfg, Mapping):
            raw = cfg.get("freshCacheTtlSeconds", cfg.get("fresh_cache_ttl_seconds"))
            if raw is not None:
                try:
                    return max(0.0, min(60.0, float(raw)))
                except (TypeError, ValueError):
                    pass
        return self._fresh_ttl_s

    def _get_fetch_executor(self) -> ThreadPoolExecutor | None:
        with self._fetch_lock:
            if self._stopped:
                return None
            if self._fetch_executor is None:
                self._fetch_executor = ThreadPoolExecutor(
                    max_workers=max(8, len(_BUILTIN_CLOUD_PROVIDER_IDS) * 2),
                    thread_name_prefix="rexp-cloud",
                )
            return self._fetch_executor

    def _is_module_enabled(self, ctx: Any) -> bool:
        host = getattr(ctx, "host", None)
        if host is not None and hasattr(host, "is_module_enabled"):
            try:
                return bool(host.is_module_enabled(self.id))
            except Exception:
                return True
        return True

    def _subscribe_manifest_reload(self, ctx: Any) -> None:
        event_bus = getattr(ctx, "event_bus", None)
        if event_bus is None or not hasattr(event_bus, "on"):
            return
        with self._slurm_lock:
            if self._manifest_unsub is not None:
                return

            def _on_manifest_reloaded(_payload: Any) -> None:
                try:
                    self.reload_manifest(ctx)
                except Exception as exc:
                    _LOG.warning("Failed to refresh CloudSlurmManager on manifest reload: %s", exc)

            self._manifest_unsub = event_bus.on("manifest:reloaded", _on_manifest_reloaded)

    def _unsubscribe_manifest_reload(self) -> None:
        with self._slurm_lock:
            unsub = self._manifest_unsub
            self._manifest_unsub = None
        if unsub is not None:
            try:
                unsub()
            except Exception:
                pass

    def start(self, ctx: Any) -> None:
        """Start/re-enable hook invoked outside PluginHost locks when the cloud module becomes enabled."""
        with self._fetch_lock:
            self._stopped = False
        self._ctx = ctx
        self._subscribe_manifest_reload(ctx)
        if self._is_module_enabled(ctx):
            self.sync_slurm_manager(ctx, create_if_disabled=False)

    def stop(self) -> None:
        self._unsubscribe_manifest_reload()
        with self._fetch_lock:
            self._stopped = True
            self._cache_generation += 1
            ex = self._fetch_executor
            self._fetch_executor = None
            self._inflight_futs.clear()
            self._inflight_force.clear()
            self._provider_cache.clear()
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=False)
        with self._slurm_lock:
            mgr = self._slurm_manager
            if self._explicit_slurm_manager is None:
                self._slurm_manager = None
                self._slurm_cfg_fingerprint = None
        if mgr is not None:
            try:
                mgr.stop()
            except Exception:
                pass

    def _resolve_provider_budget_s(self, ctx: Any, override: float | None = None) -> float:
        if override is not None:
            return max(0.05, min(30.0, float(override)))
        if self._default_provider_budget_s is not None:
            return max(0.05, min(30.0, float(self._default_provider_budget_s)))
        cfg = ctx.get_plugin_config() if hasattr(ctx, "get_plugin_config") else {}
        if isinstance(cfg, Mapping):
            raw = cfg.get("instancesTimeoutSeconds", cfg.get("instances_timeout_seconds"))
            if raw is not None:
                try:
                    return max(1.0, min(30.0, float(raw)))
                except (TypeError, ValueError):
                    pass
        return _DEFAULT_PROVIDER_BUDGET_S

    def _submit_or_join_inflight(
        self,
        pid: str,
        prov: Any,
        budget_s: float,
        *,
        force_refresh: bool = False,
    ) -> tuple[
        Future[tuple[str, dict[str, Any], list[dict[str, Any]], bool]] | None,
        int,
        int,
    ]:
        """Return `(future, started_at_ms, generation)` joining an in-flight call or starting one."""

        def _fetch_one(
            _pid: str,
            _prov: Any,
            _budget_s: float,
            _force_refresh: bool,
        ) -> tuple[str, dict[str, Any], list[dict[str, Any]], bool]:
            was_cfg = False
            try:
                was_cfg = bool(_prov.is_configured()) if hasattr(_prov, "is_configured") else False
                list_fn = _prov.list_instances
                list_kwargs: dict[str, Any] = {}
                if _supports_kwarg(list_fn, "total_budget_s"):
                    list_kwargs["total_budget_s"] = _budget_s
                if _force_refresh and _supports_kwarg(list_fn, "force_refresh"):
                    list_kwargs["force_refresh"] = True
                res = list_fn(**list_kwargs)
                is_cfg = bool(res.get("configured"))
                state: dict[str, Any] = {
                    "configured": is_cfg,
                    "enabled": True,
                    "message": res.get("message", ""),
                }
                if res.get("error"):
                    state["error"] = str(res["error"])
                if res.get("regionErrors"):
                    state["regionErrors"] = dict(res["regionErrors"])
                if res.get("accountErrors"):
                    state["accountErrors"] = dict(res["accountErrors"])
                return _pid, state, list(res.get("instances") or []), is_cfg
            except Exception as exc:
                return _pid, {"configured": was_cfg, "enabled": True, "error": str(exc)}, [], was_cfg

        created_fut: Future[tuple[str, dict[str, Any], list[dict[str, Any]], bool]] | None = None
        with self._fetch_lock:
            existing = self._inflight_futs.get(pid)
            if (
                existing is not None
                and not existing[0].done()
                and existing[2] == self._cache_generation
                and (not force_refresh or self._inflight_force.get(pid, False))
            ):
                return existing
            executor = self._get_fetch_executor()
            if executor is None:
                return None, int(time.time() * 1000), self._cache_generation
            started_at_ms = int(time.time() * 1000)
            gen = self._cache_generation
            try:
                fut = executor.submit(_fetch_one, pid, prov, budget_s, force_refresh)
            except RuntimeError:
                return None, started_at_ms, gen
            self._inflight_futs[pid] = (fut, started_at_ms, gen)
            self._inflight_force[pid] = bool(force_refresh)
            created_fut = fut

        if created_fut is not None:
            def _on_done(
                done_fut: Future[tuple[str, dict[str, Any], list[dict[str, Any]], bool]],
                *,
                _pid: str = pid,
                _started_ms: int = started_at_ms,
                _gen: int = gen,
            ) -> None:
                try:
                    res_pid, res_state, res_insts, res_cfg = done_fut.result()
                    if not is_provider_snapshot_unhealthy(res_state):
                        with self._fetch_lock:
                            if not self._stopped and self._cache_generation == _gen:
                                self._provider_cache[res_pid] = {
                                    "ts": time.monotonic(),
                                    "snapshotStartedAtMs": _started_ms,
                                    "instances": copy.deepcopy(res_insts),
                                    "state": dict(res_state),
                                    "configured": bool(res_cfg),
                                }
                except Exception:
                    pass
                finally:
                    with self._fetch_lock:
                        cur_entry = self._inflight_futs.get(_pid)
                        if cur_entry is not None and cur_entry[0] is done_fut:
                            self._inflight_futs.pop(_pid, None)
                            self._inflight_force.pop(_pid, None)

            created_fut.add_done_callback(_on_done)
        return created_fut, started_at_ms, gen

    def _fetch_all_cloud_instances(
        self,
        ctx: Any,
        *,
        provider_ids: Sequence[str] | None = None,
        provider_budget_s: float | None = None,
        allow_stale: bool = True,
        allow_fresh: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], bool]:
        discovered = self._discover_cloud_provider_ids(ctx)
        if provider_ids is None:
            target_pids = discovered
        else:
            target_pids = tuple(
                str(pid).strip().lower()
                for pid in provider_ids
                if self._is_known_cloud_provider(ctx, str(pid))
            )
        budget_s = self._resolve_provider_budget_s(ctx, override=provider_budget_s)
        fresh_ttl_s = self._resolve_fresh_ttl_s(ctx)
        max_stale_s = self._max_stale_s
        all_instances: list[dict[str, Any]] = []
        provider_states: dict[str, dict[str, Any]] = {}
        any_configured = False

        active_futs: dict[
            str,
            tuple[Future[tuple[str, dict[str, Any], list[dict[str, Any]], bool]], Any, int, int],
        ] = {}
        for pid in target_pids:
            prov = ctx.get_provider(pid)
            if prov is None:
                provider_states[pid] = {"configured": False, "enabled": False}
                with self._fetch_lock:
                    self._provider_cache.pop(pid, None)
                continue

            # True SWR fast-path for UI polling: serve fresh (< fresh_ttl_s) sub-millisecond with 0 upstream calls,
            # or serve stale (fresh_ttl_s < age <= max_stale_s) sub-millisecond while triggering <= 1 background refresh.
            if allow_fresh:
                now_m = time.monotonic()
                cached_copy: dict[str, Any] | None = None
                cached_age_s: float | None = None
                with self._fetch_lock:
                    cached = self._provider_cache.get(pid)
                    if cached is not None:
                        age_s = max(0.0, now_m - float(cached.get("ts") or 0.0))
                        if age_s <= max_stale_s:
                            cached_copy = copy.deepcopy(cached)
                            cached_age_s = age_s
                        else:
                            self._provider_cache.pop(pid, None)
                if cached_copy is not None and cached_age_s is not None:
                    snap_ms = cached_copy.get("snapshotStartedAtMs")
                    if cached_age_s <= fresh_ttl_s:
                        fresh_state = dict(cached_copy["state"])
                        fresh_state["cached"] = True
                        fresh_state["stale"] = False
                        fresh_state["cachedAgeSeconds"] = round(cached_age_s, 1)
                        if snap_ms is not None:
                            fresh_state["snapshotStartedAtMs"] = int(snap_ms)
                        provider_states[pid] = fresh_state
                        if cached_copy.get("configured"):
                            any_configured = True
                        all_instances.extend(list(cached_copy.get("instances") or []))
                        continue
                    if allow_stale:
                        # Trigger at most one single-flight background refresh without blocking the UI poll!
                        self._submit_or_join_inflight(pid, prov, budget_s)
                        stale_state = dict(cached_copy["state"])
                        stale_state["cached"] = True
                        stale_state["stale"] = True
                        stale_state["revalidating"] = True
                        stale_state["cachedAgeSeconds"] = round(cached_age_s, 1)
                        if snap_ms is not None:
                            stale_state["snapshotStartedAtMs"] = int(snap_ms)
                        provider_states[pid] = stale_state
                        if cached_copy.get("configured"):
                            any_configured = True
                        all_instances.extend(list(cached_copy.get("instances") or []))
                        continue

            fut, started_at_ms, gen = self._submit_or_join_inflight(
                pid, prov, budget_s, force_refresh=not allow_fresh
            )
            if fut is None:
                provider_states[pid] = {
                    "configured": False,
                    "enabled": True,
                    "stale": True,
                    "error": "Cloud fetch executor stopped",
                }
                continue
            active_futs[pid] = (fut, prov, started_at_ms, gen)

        if active_futs:
            done_set, _not_done = futures_wait([quad[0] for quad in active_futs.values()], timeout=budget_s)
        else:
            done_set = set()

        for pid in target_pids:
            if pid not in active_futs:
                continue
            fut, prov, started_at_ms, gen = active_futs[pid]
            if fut in done_set:
                try:
                    _, state, insts, is_cfg = fut.result()
                except (RuntimeError, CancelledError):
                    provider_states[pid] = {
                        "configured": False,
                        "enabled": True,
                        "stale": True,
                        "snapshotStartedAtMs": started_at_ms,
                        "error": "Cloud fetch cancelled during shutdown",
                    }
                    continue
                if not is_provider_snapshot_unhealthy(state):
                    with self._fetch_lock:
                        if not self._stopped and self._cache_generation == gen:
                            self._provider_cache[pid] = {
                                "ts": time.monotonic(),
                                "snapshotStartedAtMs": started_at_ms,
                                "instances": copy.deepcopy(insts),
                                "state": dict(state),
                                "configured": bool(is_cfg),
                            }
                out_state = dict(state)
                out_state["snapshotStartedAtMs"] = started_at_ms
                provider_states[pid] = out_state
                if is_cfg:
                    any_configured = True
                all_instances.extend(insts)
            else:
                cached_copy = None
                cached_age_s_r: float | None = None
                if allow_stale:
                    now_m = time.monotonic()
                    with self._fetch_lock:
                        cached = self._provider_cache.get(pid)
                        if cached is not None:
                            age_s = max(0.0, now_m - float(cached.get("ts") or 0.0))
                            if age_s <= max_stale_s:
                                cached_copy = copy.deepcopy(cached)
                                cached_age_s_r = round(age_s, 1)
                            else:
                                self._provider_cache.pop(pid, None)
                if cached_copy is not None:
                    stale_state = dict(cached_copy["state"])
                    stale_state["stale"] = True
                    stale_state["cachedAgeSeconds"] = cached_age_s_r
                    if cached_copy.get("snapshotStartedAtMs") is not None:
                        stale_state["snapshotStartedAtMs"] = int(cached_copy["snapshotStartedAtMs"])
                    stale_state["error"] = f"Upstream timeout after {budget_s:g}s (showing cached snapshot)"
                    provider_states[pid] = stale_state
                    if cached_copy.get("configured"):
                        any_configured = True
                    all_instances.extend(list(cached_copy.get("instances") or []))
                else:
                    try:
                        was_cfg = bool(prov.is_configured()) if hasattr(prov, "is_configured") else False
                    except Exception:
                        was_cfg = False
                    provider_states[pid] = {
                        "configured": was_cfg,
                        "enabled": True,
                        "stale": True,
                        "snapshotStartedAtMs": started_at_ms,
                        "error": f"Upstream timeout after {budget_s:g}s",
                    }
                    if was_cfg:
                        any_configured = True
        return all_instances, provider_states, any_configured

    def sync_slurm_manager(
        self,
        ctx: Any,
        *,
        create_if_disabled: bool = False,
    ) -> CloudSlurmManager | None:
        """Synchronize the managed `CloudSlurmManager` with current manifest config & module enabled state."""
        if self._explicit_slurm_manager is not None:
            if (
                self._is_module_enabled(ctx)
                and self._explicit_slurm_manager.enabled
                and not self._explicit_slurm_manager.is_op_active_on_current_thread()
            ):
                self._explicit_slurm_manager.start()
            return self._explicit_slurm_manager

        mod_enabled = self._is_module_enabled(ctx)
        cloud_cfg = ctx.get_plugin_config() or {}
        sc_cfg = cloud_cfg.get("slurmCloud") if isinstance(cloud_cfg.get("slurmCloud"), Mapping) else {}
        db_path = _infer_cloud_slurm_db_path(ctx, sc_cfg)
        fp = _slurm_cloud_config_fingerprint(sc_cfg, db_path)

        with self._slurm_lock:
            if self._slurm_manager is not None and self._slurm_manager.is_op_active_on_current_thread():
                return self._slurm_manager
            if mod_enabled and self._slurm_manager is not None and self._slurm_cfg_fingerprint == fp:
                return self._slurm_manager
            if not mod_enabled and self._slurm_manager is None:
                return None

        with self._reconfig_lock:
            mod_enabled = self._is_module_enabled(ctx)
            cloud_cfg = ctx.get_plugin_config() or {}
            sc_cfg = cloud_cfg.get("slurmCloud") if isinstance(cloud_cfg.get("slurmCloud"), Mapping) else {}
            db_path = _infer_cloud_slurm_db_path(ctx, sc_cfg)
            fp = _slurm_cloud_config_fingerprint(sc_cfg, db_path)

            old_mgr: CloudSlurmManager | None = None
            with self._slurm_lock:
                if self._slurm_manager is not None and self._slurm_manager.is_op_active_on_current_thread():
                    return self._slurm_manager
                if not mod_enabled:
                    old_mgr = self._slurm_manager
                    self._slurm_manager = None
                    self._slurm_cfg_fingerprint = None
                elif self._slurm_manager is not None and self._slurm_cfg_fingerprint == fp:
                    return self._slurm_manager
                elif not bool(sc_cfg.get("enabled", False)) and not create_if_disabled:
                    old_mgr = self._slurm_manager
                    self._slurm_manager = None
                    self._slurm_cfg_fingerprint = None
                else:
                    old_mgr = self._slurm_manager
                    self._slurm_manager = None
                    self._slurm_cfg_fingerprint = None

            if old_mgr is not None:
                try:
                    old_mgr.stop()
                except Exception:
                    pass

            if not mod_enabled or (not bool(sc_cfg.get("enabled", False)) and not create_if_disabled):
                return None

            def _fetcher() -> tuple[list[dict[str, Any]], dict[str, Any]]:
                insts, states, _any_cfg = self._fetch_all_cloud_instances(
                    ctx, allow_stale=False, allow_fresh=False
                )
                return insts, states

            mgr = CloudSlurmManager.from_config(
                sc_cfg,
                db_path=db_path,
                hub_ctx=ctx,
                cloud_instances_fetcher=_fetcher,
            )
            if mgr.enabled:
                mgr.start()
            with self._slurm_lock:
                self._slurm_manager = mgr
                self._slurm_cfg_fingerprint = fp
            return mgr

    def reload_manifest(self, ctx: Any = None) -> None:
        """Hot-reload `slurmCloud` manager config after `PluginHost.reload_manifest()`."""
        with self._fetch_lock:
            self._cache_generation += 1
            self._provider_cache.clear()
            self._inflight_futs.clear()
            self._inflight_force.clear()
        eff_ctx = ctx if ctx is not None else self._ctx
        if eff_ctx is None:
            return
        self.sync_slurm_manager(eff_ctx, create_if_disabled=False)

    def _get_or_create_slurm_manager(self, ctx: Any) -> CloudSlurmManager:
        mgr = self.sync_slurm_manager(ctx, create_if_disabled=True)
        if mgr is None:
            raise RouteError(503, "Cloud module is disabled", code="CLOUD_MODULE_DISABLED")
        return mgr

    def _resolve_slurm_backend(self, ctx: Any) -> tuple[str, Any]:
        if self._explicit_slurm_manager is not None:
            return "manager", self._explicit_slurm_manager
        cloud_cfg = ctx.get_plugin_config() or {}
        sc_cfg = cloud_cfg.get("slurmCloud") if isinstance(cloud_cfg.get("slurmCloud"), Mapping) else {}
        if bool(sc_cfg.get("enabled", False)):
            return "manager", self._get_or_create_slurm_manager(ctx)
        # Ensure any previously-enabled manager is stopped if slurmCloud was turned off on hot-reload
        self.sync_slurm_manager(ctx, create_if_disabled=False)
        mock_prov = ctx.get_provider("mock")
        if mock_prov is not None and hasattr(mock_prov, "list_mock_slurm_attachments"):
            return "mock", mock_prov
        return "manager", self._get_or_create_slurm_manager(ctx)

    def _check_active_jobs_before_power_off(
        self,
        ctx: Any,
        *,
        provider: str,
        instance_id: str,
        force: bool = False,
    ) -> None:
        """Guard against powering off/releasing a cloud instance currently running active Slurm jobs."""
        if force:
            return
        try:
            clean_id = validate_cloud_instance_id(instance_id)
        except ValueError:
            return
        mode, backend = self._resolve_slurm_backend(ctx)
        if mode == "mock":
            active_att = next(
                (
                    rec
                    for rec in backend.list_mock_slurm_attachments(include_detached=False)
                    if rec.get("provider") == provider
                    and rec.get("instanceId") == clean_id
                    and rec.get("status") in ("attached", "attaching")
                ),
                None,
            )
            if active_att is not None:
                backend._ensure_mock_node_no_active_jobs(ctx, str(active_att["nodeName"]), force=False)
            return
        att = backend.get_attachment(provider, clean_id)
        if att is not None and att.get("status") in ("attached", "attaching"):
            backend._ensure_no_active_jobs(str(att["nodeName"]), force=False)

    def _auto_detach_on_power_action(
        self,
        ctx: Any,
        *,
        user: Any,
        provider: str,
        instance_id: str,
        action: str,
    ) -> tuple[dict[str, Any] | None, str]:
        """Auto-detach an attached Slurm cloud node once cloud-side off/non_gpu/release has succeeded."""
        try:
            clean_id = validate_cloud_instance_id(instance_id)
        except ValueError:
            return None, ""
        try:
            mode, backend = self._resolve_slurm_backend(ctx)
            if mode == "mock":
                active = next(
                    (
                        rec
                        for rec in backend.list_mock_slurm_attachments(include_detached=False)
                        if rec.get("provider") == provider
                        and rec.get("instanceId") == clean_id
                        and rec.get("status") in ("attached", "attaching")
                    ),
                    None,
                )
                if active is None:
                    return None, ""
                det_res = backend.mock_slurm_detach(ctx, provider, clean_id, force=True)
            else:
                att = backend.get_attachment(provider, clean_id)
                if att is None or att.get("status") not in ("attached", "attaching"):
                    return None, ""
                det_res = backend.detach(
                    provider,
                    clean_id,
                    reason=f"power_action:{action}",
                    ignore_missing=True,
                    force=True,
                )
        except Exception as exc:
            _LOG.warning(
                "Auto-detach after cloud power '%s' on %s/%s failed: %s",
                action,
                provider,
                instance_id,
                exc,
            )
            return None, str(exc)

        att_obj = det_res.get("attachment") or {}
        att_node = str(det_res.get("nodeName") or att_obj.get("nodeName") or "")
        actor = str(getattr(user, "user_id", "admin") or "admin")
        self._record_cloud_slurm_audit(
            ctx,
            user=user,
            action="cloud.slurm.detach",
            level="warn",
            provider=provider,
            instance_id=clean_id,
            node_name=att_node,
            message=(
                f"Auto-detached cloud instance {provider}/{clean_id} from Slurm node {att_node} "
                f"after power action '{action}' by {actor}"
            ),
            detail={"trigger": f"power_action:{action}", "mock": mode == "mock"},
        )
        return det_res, ""

    @staticmethod
    def _record_cloud_slurm_audit(
        ctx: Any,
        *,
        user: Any,
        action: str,
        level: str,
        provider: str,
        instance_id: str,
        node_name: str,
        message: str,
        detail: Mapping[str, Any],
    ) -> None:
        actor = str(getattr(user, "user_id", "admin") or "admin")
        role = str(getattr(user, "role", "admin") or "admin")
        store = getattr(ctx, "store", None)
        if store is not None and hasattr(store, "record_event"):
            try:
                store.record_event(
                    level=level,
                    source=f"module:cloud:{provider}",
                    node_id=node_name or None,
                    message=message,
                    meta={"provider": provider, "instanceId": instance_id, "nodeName": node_name, "actor": actor, **dict(detail)},
                )
            except Exception:
                pass
        hub_store = ctx.get_hub_store() if hasattr(ctx, "get_hub_store") else None
        if hub_store is not None and hasattr(hub_store, "record_audit"):
            try:
                hub_store.record_audit(
                    actor=actor,
                    role=role,
                    action=action,
                    target_node=node_name or None,
                    detail={"provider": provider, "instanceId": instance_id, "nodeName": node_name, **dict(detail)},
                )
            except Exception:
                pass

    def _get_cloud_provider(self, ctx: Any, provider_id: str) -> Any:
        pid = str(provider_id or "").strip().lower()
        if not self._is_known_cloud_provider(ctx, pid):
            raise RouteError(404, f"Unknown cloud provider: {provider_id}")
        prov = ctx.get_provider(pid)
        if prov is None:
            raise RouteError(404, f"Cloud provider disabled or not registered: {provider_id}")
        return prov

    def _resolve_scnet_backend(self, ctx: Any) -> tuple[Any, bool]:
        scnet_prov = ctx.get_provider("scnet")
        if scnet_prov is not None and hasattr(scnet_prov, "is_configured") and scnet_prov.is_configured():
            return scnet_prov, False
        mock_prov = ctx.get_provider("mock")
        if mock_prov is not None and hasattr(mock_prov, "get_mock_scnet_hpc_clusters"):
            return mock_prov, True
        if scnet_prov is not None:
            return scnet_prov, False
        raise RouteError(503, "SCNet provider is disabled or not registered", code="SCNET_UNAVAILABLE")

    def _resolve_scnet_cluster_and_jm(
        self,
        prov: Any,
        *,
        cluster_id: str | None,
        job_manager_id: str | None,
        require_cluster: bool = False,
        resolve_jm: bool = True,
        force_refresh: bool = False,
    ) -> tuple[str, str]:
        raw_cid = str(cluster_id or "").strip()
        raw_jm = str(job_manager_id or "").strip()
        cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""

        def _list_clusters(target_cid: str) -> dict[str, Any]:
            if _supports_kwarg(prov.list_hpc_clusters, "force_refresh"):
                return prov.list_hpc_clusters(target_cid, force_refresh=force_refresh)
            return prov.list_hpc_clusters(target_cid)

        if not cid:
            if require_cluster:
                raise ValueError("clusterId is required")
            regions = prov.list_regions()
            if not regions:
                raise RouteError(404, "No authorized SCNet region found", code="SCNET_CLUSTER_NOT_FOUND")
            if not resolve_jm or jm_id:
                cid = str(regions[0]["clusterId"]).strip()
            else:
                last_err: Exception | None = None
                for reg in regions:
                    cand_cid = str(reg.get("clusterId") or "").strip()
                    if not cand_cid:
                        continue
                    try:
                        cl_res = _list_clusters(cand_cid)
                        clusters = list(cl_res.get("clusters") or [])
                        for item in clusters:
                            cand_jm = str(item.get("jobManagerId") or "").strip()
                            if cand_jm:
                                return cand_cid, _validate_hpc_ident(cand_jm, "jobManagerId")
                    except RuntimeError as exc:
                        last_err = exc
                if last_err is not None:
                    raise last_err
                raise RouteError(404, "No authorized SCNet HPC cluster found", code="SCNET_CLUSTER_NOT_FOUND")

        if resolve_jm and not jm_id:
            cl_res = _list_clusters(cid)
            clusters = list(cl_res.get("clusters") or [])
            for item in clusters:
                cand_jm = str(item.get("jobManagerId") or "").strip()
                if cand_jm:
                    jm_id = _validate_hpc_ident(cand_jm, "jobManagerId")
                    break
            if not jm_id:
                raise RouteError(
                    404,
                    f"No HPC job manager found for SCNet cluster {cid}",
                    code="SCNET_CLUSTER_NOT_FOUND",
                )

        return cid, jm_id

    @staticmethod
    def _record_scnet_event(
        ctx: Any,
        *,
        level: str,
        message: str,
        meta: Mapping[str, Any],
    ) -> None:
        store = getattr(ctx, "store", None)
        if store is not None and hasattr(store, "record_event"):
            try:
                store.record_event(
                    level=level,
                    source="module:cloud:scnet",
                    message=message,
                    meta=dict(meta),
                )
            except Exception:
                pass

    def register_routes(self, router: Any, ctx: Any) -> None:
        def list_providers(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            statuses: list[dict[str, Any]] = []
            for pid in self._discover_cloud_provider_ids(ctx):
                prov = ctx.get_provider(pid)
                if prov is None:
                    statuses.append({"id": pid, "configured": False, "enabled": False, "message": "disabled"})
                else:
                    st = prov.provider_status()
                    st["enabled"] = True
                    statuses.append(st)
            return {"providers": statuses}

        def list_instances(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            q = (req or {}).get("query") or {}
            raw_prov = str(q.get("provider") or "").strip().lower()
            target_pids: Sequence[str] | None = None
            if raw_prov:
                if not self._is_known_cloud_provider(ctx, raw_prov):
                    raise RouteError(404, f"Unknown cloud provider: {raw_prov}", code="NOT_FOUND")
                target_pids = (raw_prov,)
            raw_refresh = q.get("refresh") if "refresh" in q else q.get("force")
            try:
                force_refresh = (
                    parse_strict_bool(raw_refresh, "refresh", default=False)
                    if raw_refresh is not None
                    else False
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            all_instances, provider_states, any_configured = self._fetch_all_cloud_instances(
                ctx,
                provider_ids=target_pids,
                allow_fresh=not force_refresh,
            )

            # In mock mode when no live cloud credentials are set, surface mock cloud instances
            mock_prov = ctx.get_provider("mock")
            if not any_configured and mock_prov is not None and hasattr(mock_prov, "get_mock_cloud_instances"):
                mock_insts = mock_prov.get_mock_cloud_instances()
                if raw_prov:
                    mock_insts = [
                        mi for mi in mock_insts if str((mi or {}).get("provider") or "").strip().lower() == raw_prov
                    ]
                all_instances.extend(mock_insts)

            # Look up active Slurm attachments to enrich attached cloud instances with envProfile
            att_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            try:
                active_atts: list[dict[str, Any]] = []
                if self._explicit_slurm_manager is not None:
                    active_atts = self._explicit_slurm_manager.list_attachments(include_detached=False) or []
                else:
                    cloud_cfg = ctx.get_plugin_config() if hasattr(ctx, "get_plugin_config") else {}
                    sc_cfg = (
                        cloud_cfg.get("slurmCloud")
                        if isinstance(cloud_cfg, Mapping) and isinstance(cloud_cfg.get("slurmCloud"), Mapping)
                        else {}
                    )
                    if bool(sc_cfg.get("enabled", False)):
                        mgr = self.sync_slurm_manager(ctx, create_if_disabled=False)
                        if mgr is not None:
                            active_atts = mgr.list_attachments(include_detached=False) or []
                    elif mock_prov is not None and hasattr(mock_prov, "list_mock_slurm_attachments"):
                        active_atts = mock_prov.list_mock_slurm_attachments(include_detached=False) or []
                for att in active_atts:
                    if not isinstance(att, Mapping):
                        continue
                    if str(att.get("status") or "").strip().lower() == "detached":
                        continue
                    key = (
                        str(att.get("provider") or "").strip().lower(),
                        str(att.get("instanceId") or "").strip(),
                    )
                    if key[0] and key[1]:
                        att_by_key[key] = dict(att)
            except Exception:
                att_by_key = {}

            from rexp.hub.plugins.modules.jobs import (
                _find_store_node_for_slurm,
                is_env_profile_non_empty,
                resolve_node_env_profile,
            )

            store = getattr(ctx, "store", None)
            enriched_instances: list[dict[str, Any]] = []
            for raw_inst in all_instances:
                inst = dict(raw_inst) if isinstance(raw_inst, Mapping) else raw_inst
                if isinstance(inst, dict):
                    inst_att = inst.get("slurmAttachment")
                    if not isinstance(inst_att, Mapping):
                        inst_key = (
                            str(inst.get("provider") or "").strip().lower(),
                            str(inst.get("id") or "").strip(),
                        )
                        inst_att = att_by_key.get(inst_key)
                    if isinstance(inst_att, Mapping):
                        node_name = str(inst_att.get("nodeName") or "").strip()
                        if node_name:
                            store_node = (
                                _find_store_node_for_slurm(store, node_name, ctx=ctx)
                                if store is not None
                                else None
                            )
                            env_node_ctx: dict[str, Any] = dict(store_node) if isinstance(store_node, Mapping) else {}
                            env_node_ctx.setdefault("id", node_name)
                            env_node_ctx.setdefault("slurmNode", node_name)
                            env_node_ctx.setdefault("provider", str(inst.get("provider") or "cloud-slurm"))
                            env_node_ctx.setdefault(
                                "zone",
                                str(inst_att.get("partition") or DEFAULT_CLOUD_PARTITION),
                            )
                            profile = resolve_node_env_profile(ctx, node_name, env_node_ctx, probe_live=False)
                            if is_env_profile_non_empty(profile):
                                inst["envProfile"] = profile
                enriched_instances.append(inst)

            return {"instances": enriched_instances, "providers": provider_states}

        def list_slurm_attachments(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            q = req.get("query") or {}
            try:
                include_detached = parse_strict_bool(
                    q.get("includeDetached") if "includeDetached" in q else q.get("include_detached"),
                    "includeDetached",
                    default=False,
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            mode, backend = self._resolve_slurm_backend(ctx)
            if mode == "mock":
                return {
                    "enabled": True,
                    "enablePreemption": False,
                    "mock": True,
                    "autoAttachProviders": [],
                    "partition": DEFAULT_CLOUD_PARTITION,
                    "attachments": backend.list_mock_slurm_attachments(include_detached=include_detached),
                }
            return {
                "enabled": bool(backend.enabled),
                "enablePreemption": bool(backend.enable_preemption),
                "autoAttachProviders": list(backend.auto_attach_providers),
                "partition": backend.partition,
                "attachments": backend.list_attachments(include_detached=include_detached),
            }

        def slurm_attach_instance(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_admin(req)
            pid = str(req["params"]["provider"] or "").strip().lower()
            if not self._is_known_cloud_provider(ctx, pid):
                raise RouteError(404, f"Unknown cloud provider: {pid}", code="NOT_FOUND")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                inst_id = validate_cloud_instance_id(req["params"]["instanceId"])
                node_name = _opt_str(body, "nodeName", "node_name")
                partition = _opt_str(body, "partition")
                gpu_type = _opt_str(body, "gpuType", "gpu_type")
                raw_gpu_count = _extract_opt(body, "gpuCount", "gpu_count")
                gpu_count = parse_strict_int(raw_gpu_count, "gpuCount") if raw_gpu_count is not None else None
                jump_host = _opt_str(body, "jumpHost", "jump_host")
                ssh_key = _opt_str(body, "sshKey", "ssh_key")
                if ssh_key:
                    ssh_key = validate_ssh_identity_path(ssh_key, "sshKey")
                ssh_host = _opt_str(body, "host", "sshHost", "ssh_host")
                raw_port = _extract_opt(body, "port", "sshPort", "ssh_port")
                ssh_port = parse_strict_int(raw_port, "port") if raw_port is not None else None
                ssh_user = _opt_str(body, "user", "sshUser", "ssh_user")
                cluster_id = _opt_str(body, "clusterId", "cluster_id")
                force_attach = _parse_strict_json_bool(_extract_opt(body, "force"), "force", default=False)
                allow_non_running = force_attach or _parse_strict_json_bool(
                    _extract_opt(body, "allowNonRunning", "allow_non_running"),
                    "allowNonRunning",
                    default=False,
                )
                allow_non_gpu = force_attach or _parse_strict_json_bool(
                    _extract_opt(body, "allowNonGpu", "allow_non_gpu"),
                    "allowNonGpu",
                    default=False,
                )
                raw_enable_preempt = _extract_opt(body, "enablePreemption", "enable_preemption")
                enable_preemption: bool | None = (
                    _parse_strict_json_bool(raw_enable_preempt, "enablePreemption")
                    if raw_enable_preempt is not None
                    else None
                )
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            actor = str(getattr(user, "user_id", "admin") or "admin")
            mode, backend = self._resolve_slurm_backend(ctx)
            try:
                if mode == "mock":
                    result = backend.mock_slurm_attach(
                        ctx,
                        pid,
                        inst_id,
                        node_name=node_name,
                        partition=partition,
                        gpu_type=gpu_type,
                        gpu_count=gpu_count,
                        jump_host=jump_host,
                        ssh_key=ssh_key,
                        ssh_host=ssh_host,
                        ssh_port=ssh_port,
                        ssh_user=ssh_user,
                        allow_non_running=allow_non_running,
                        allow_non_gpu=allow_non_gpu,
                        force=force_attach,
                        created_by=actor,
                    )
                else:
                    if not backend.enabled:
                        raise RouteError(
                            503,
                            "Cloud Slurm provisioning is disabled; configure plugins.modules.cloud.slurmCloud.enabled=true",
                            code="CLOUD_SLURM_DISABLED",
                        )
                    gpu_name = _opt_str(body, "gpuName", "gpu_name") or ""
                    region = _opt_str(body, "region") or ""
                    prov = ctx.get_provider(pid)
                    found: Mapping[str, Any] | None = None
                    if prov is not None and hasattr(prov, "is_configured") and prov.is_configured():
                        match_ids = {inst_id}
                        if pid == "colab" and hasattr(prov, "parse_instance_id"):
                            try:
                                c_acct, c_sess = prov.parse_instance_id(inst_id)
                                match_ids.add(f"{c_acct}:{c_sess}")
                            except Exception:
                                pass

                        listed: Mapping[str, Any] = {}
                        used_fresh_cache = False
                        fresh_ttl_s = self._resolve_fresh_ttl_s(ctx)
                        if fresh_ttl_s > 0.0:
                            now_m = time.monotonic()
                            with self._fetch_lock:
                                cached_entry = self._provider_cache.get(pid)
                                if cached_entry is not None:
                                    age_s = max(0.0, now_m - float(cached_entry.get("ts") or 0.0))
                                    cached_state = cached_entry.get("state") or {}
                                    if age_s <= fresh_ttl_s and not is_provider_snapshot_unhealthy(cached_state):
                                        cached_match = next(
                                            (
                                                i
                                                for i in (cached_entry.get("instances") or [])
                                                if isinstance(i, Mapping) and str(i.get("id") or "") in match_ids
                                            ),
                                            None,
                                        )
                                        if isinstance(cached_match, Mapping):
                                            c_status = str(cached_match.get("status") or "").strip().lower()
                                            c_status_ready = (c_status == "running") or allow_non_running
                                            c_is_non_gpu = (
                                                bool(cached_match.get("nonGpuMode"))
                                                or str(cached_match.get("startMode") or "").strip().lower() == "non_gpu"
                                            )
                                            c_gpu_ready = (not c_is_non_gpu) or allow_non_gpu
                                            c_ssh = (
                                                cached_match.get("ssh")
                                                if isinstance(cached_match.get("ssh"), Mapping)
                                                else {}
                                            )
                                            c_ssh_host = str(c_ssh.get("host") or "").strip()
                                            c_ssh_ready = bool(ssh_host) or pid == "colab" or bool(c_ssh_host)
                                            if c_status_ready and c_gpu_ready and c_ssh_ready:
                                                found = copy.deepcopy(dict(cached_match))
                                                used_fresh_cache = True
                        if not used_fresh_cache:
                            try:
                                list_fn = prov.list_instances
                                if _supports_kwarg(list_fn, "force_refresh"):
                                    listed = list_fn(force_refresh=True)
                                else:
                                    listed = list_fn()
                            except Exception as list_exc:
                                if not (allow_non_running and allow_non_gpu):
                                    raise RuntimeError(
                                        f"Failed to verify instance running state from {pid} provider: {list_exc}"
                                    ) from list_exc
                                listed = {}
                            if isinstance(listed, Mapping) and listed.get("error"):
                                if not (allow_non_running and allow_non_gpu):
                                    raise RuntimeError(
                                        f"Failed to verify instance running state from {pid} provider: {listed['error']}"
                                    )
                            elif isinstance(listed, Mapping) and listed.get("configured"):
                                snap_state: dict[str, Any] = {
                                    "configured": True,
                                    "enabled": True,
                                    "message": listed.get("message", ""),
                                }
                                if listed.get("regionErrors"):
                                    snap_state["regionErrors"] = dict(listed["regionErrors"])
                                if listed.get("accountErrors"):
                                    snap_state["accountErrors"] = dict(listed["accountErrors"])
                                if not is_provider_snapshot_unhealthy(snap_state):
                                    with self._fetch_lock:
                                        if not self._stopped:
                                            self._provider_cache[pid] = {
                                                "ts": time.monotonic(),
                                                "snapshotStartedAtMs": int(time.time() * 1000),
                                                "instances": copy.deepcopy(list(listed.get("instances") or [])),
                                                "state": snap_state,
                                                "configured": True,
                                            }
                            candidate = next(
                                (
                                    i
                                    for i in ((listed.get("instances") or []) if isinstance(listed, Mapping) else [])
                                    if str(i.get("id") or "") in match_ids
                                ),
                                None,
                            )
                            if isinstance(candidate, Mapping):
                                found = candidate

                            list_authoritative = (
                                isinstance(listed, Mapping)
                                and bool(listed.get("configured"))
                                and not listed.get("error")
                                and not listed.get("regionErrors")
                                and not listed.get("accountErrors")
                            )
                            if list_authoritative and found is None and not ssh_host:
                                raise RouteError(
                                    404,
                                    f"Cloud instance {pid}/{inst_id} not found",
                                    code="INSTANCE_NOT_FOUND",
                                )

                        if found is not None:
                            inst_status = str(found.get("status") or "").strip().lower()
                            if inst_status and inst_status != "running" and not allow_non_running:
                                raise ValueError(
                                    f"Cloud instance {pid}/{inst_id} is not running (status={found.get('status')!r}); "
                                    "pass allowNonRunning=true to override"
                                )
                            is_non_gpu = (
                                bool(found.get("nonGpuMode"))
                                or str(found.get("startMode") or "").strip().lower() == "non_gpu"
                            )
                            if is_non_gpu and not allow_non_gpu:
                                raise ValueError(
                                    f"Cloud instance {pid}/{inst_id} is in non-GPU mode; pass allowNonGpu=true to override"
                                )
                            f_ssh = found.get("ssh") if isinstance(found.get("ssh"), Mapping) else {}
                            if not ssh_host and f_ssh.get("host"):
                                ssh_host = str(f_ssh["host"]).strip() or None
                            if ssh_port is None and f_ssh.get("port"):
                                ssh_port = parse_strict_int(f_ssh["port"], "port")
                            if not ssh_user and f_ssh.get("user"):
                                ssh_user = str(f_ssh["user"]).strip() or None
                            if not gpu_name and found.get("gpuName"):
                                gpu_name = str(found["gpuName"]).strip()
                            if gpu_count is None and found.get("gpuCount") is not None:
                                gpu_count = parse_strict_int(found["gpuCount"], "gpuCount")
                            if not region and found.get("region"):
                                region = str(found["region"]).strip()
                            if not cluster_id and found.get("clusterId"):
                                cluster_id = str(found["clusterId"]).strip() or None

                        if not ssh_host and hasattr(prov, "get_ssh_info"):
                            try:
                                if pid == "scnet":
                                    ssh_res = prov.get_ssh_info(inst_id, cluster_id=cluster_id)
                                else:
                                    ssh_res = prov.get_ssh_info(inst_id)
                                g_ssh = ssh_res.get("ssh") if isinstance(ssh_res, Mapping) and isinstance(ssh_res.get("ssh"), Mapping) else {}
                                if not ssh_host and g_ssh.get("host"):
                                    ssh_host = str(g_ssh["host"]).strip() or None
                                if ssh_port is None and g_ssh.get("port"):
                                    ssh_port = parse_strict_int(g_ssh["port"], "port")
                                if not ssh_user and g_ssh.get("user"):
                                    ssh_user = str(g_ssh["user"]).strip() or None
                            except Exception:
                                pass
                    proxy_transport: ProxyCommandTransport | None = None
                    if prov is not None and hasattr(prov, "build_ssh_proxy_spec") and (
                        not ssh_host or ssh_host == "colab-session"
                    ):
                        eff_proxy_key = str(ssh_key or getattr(backend, "ssh_key", "") or "").strip()
                        try:
                            pspec = (
                                prov.build_ssh_proxy_spec(inst_id, ssh_key=eff_proxy_key)
                                if eff_proxy_key
                                else prov.build_ssh_proxy_spec(inst_id)
                            )
                        except TypeError:
                            pspec = prov.build_ssh_proxy_spec(inst_id)
                        proxy_transport = ProxyCommandTransport(
                            proxy_argv=tuple(pspec["proxyArgv"]),
                            env=dict(pspec.get("env") or {}),
                            hostname=str(pspec.get("hostname") or "colab-session"),
                            port=parse_strict_int(pspec.get("port"), "port", default=22),
                            user=str(ssh_user or pspec.get("user") or "root"),
                            ssh_key=eff_proxy_key,
                        )
                        if not ssh_host:
                            ssh_host = proxy_transport.hostname
                        if ssh_port is None:
                            ssh_port = proxy_transport.port
                        if not ssh_user:
                            ssh_user = proxy_transport.user

                    if not ssh_host and proxy_transport is None:
                        raise ValueError("host is required (not provided in body and unavailable from cloud provider)")
                    result = backend.attach(
                        provider=pid,
                        instance_id=inst_id,
                        ssh_host=ssh_host or "",
                        ssh_port=ssh_port if ssh_port is not None else 22,
                        ssh_user=ssh_user or "root",
                        node_name=node_name,
                        partition=partition,
                        gpu_name=gpu_name,
                        gpu_type=gpu_type,
                        gpu_count=gpu_count if gpu_count is not None else 0,
                        jump_host=jump_host,
                        ssh_key=ssh_key,
                        region=region,
                        created_by=actor,
                        force=force_attach,
                        enable_preemption=enable_preemption,
                        transport=proxy_transport,
                    )
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            att = result.get("attachment") or {}
            att_node = str(att.get("nodeName") or node_name or "")
            att_part = str(att.get("partition") or partition or DEFAULT_CLOUD_PARTITION)
            self._record_cloud_slurm_audit(
                ctx,
                user=user,
                action="cloud.slurm.attach",
                level="info",
                provider=pid,
                instance_id=inst_id,
                node_name=att_node,
                message=f"Attached cloud instance {pid}/{inst_id} to Slurm node {att_node} ({att_part}) by {actor}",
                detail={
                    "partition": att_part,
                    "gpuType": att.get("gpuType") or "",
                    "gpuCount": att.get("gpuCount") or 0,
                    "localPort": att.get("localPort"),
                    "preemptionEnabled": bool(att.get("preemptionEnabled", False)),
                    "mock": mode == "mock",
                },
            )
            return result

        def slurm_adopt_instance(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_admin(req)
            pid = str(req["params"]["provider"] or "").strip().lower()
            if not self._is_known_cloud_provider(ctx, pid):
                raise RouteError(404, f"Unknown cloud provider: {pid}", code="NOT_FOUND")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                inst_id = validate_cloud_instance_id(req["params"]["instanceId"])
                node_name = _opt_str(body, "nodeName", "node_name")
                if not node_name:
                    raise ValueError("nodeName is required for slurm-adopt")
                raw_local_port = _extract_opt(body, "localPort", "local_port")
                if raw_local_port is None:
                    raise ValueError("localPort is required for slurm-adopt")
                local_port = parse_strict_int(raw_local_port, "localPort")
                partition = _opt_str(body, "partition")
                gpu_type = _opt_str(body, "gpuType", "gpu_type")
                gpu_name = _opt_str(body, "gpuName", "gpu_name") or ""
                raw_gpu_count = _extract_opt(body, "gpuCount", "gpu_count")
                gpu_count = parse_strict_int(raw_gpu_count, "gpuCount") if raw_gpu_count is not None else 0
                jump_host = _opt_str(body, "jumpHost", "jump_host") or ""
                ssh_host = _opt_str(body, "sshHost", "ssh_host", "host") or ""
                raw_ssh_port = _extract_opt(body, "sshPort", "ssh_port", "port")
                ssh_port = parse_strict_int(raw_ssh_port, "sshPort") if raw_ssh_port is not None else 22
                ssh_user = _opt_str(body, "sshUser", "ssh_user", "user") or "root"
                raw_pid = _extract_opt(body, "tunnelPid", "tunnel_pid")
                tunnel_pid = parse_strict_int(raw_pid, "tunnelPid") if raw_pid is not None else None
                external_tunnel = _parse_strict_json_bool(
                    _extract_opt(body, "externalTunnel", "external_tunnel"),
                    "externalTunnel",
                    default=True,
                )
                preemption_enabled = _parse_strict_json_bool(
                    _extract_opt(
                        body,
                        "enablePreemption",
                        "enable_preemption",
                        "preemptionEnabled",
                        "preemption_enabled",
                    ),
                    "enablePreemption",
                    default=False,
                )
                region = _opt_str(body, "region") or ""
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            actor = str(getattr(user, "user_id", "admin") or "admin")
            mode, backend = self._resolve_slurm_backend(ctx)
            try:
                if mode == "mock":
                    result = backend.mock_slurm_adopt(
                        ctx,
                        pid,
                        inst_id,
                        node_name=node_name,
                        local_port=local_port,
                        partition=partition,
                        gpu_type=gpu_type,
                        gpu_count=gpu_count,
                        jump_host=jump_host,
                        ssh_host=ssh_host,
                        ssh_port=ssh_port,
                        ssh_user=ssh_user,
                        tunnel_pid=tunnel_pid,
                        external_tunnel=external_tunnel,
                        created_by=actor,
                    )
                else:
                    if not backend.enabled:
                        raise RouteError(
                            503,
                            "Cloud Slurm provisioning is disabled; configure plugins.modules.cloud.slurmCloud.enabled=true",
                            code="CLOUD_SLURM_DISABLED",
                        )
                    result = backend.adopt(
                        provider=pid,
                        instance_id=inst_id,
                        node_name=node_name,
                        local_port=local_port,
                        partition=partition,
                        ssh_host=ssh_host,
                        ssh_port=ssh_port,
                        ssh_user=ssh_user,
                        jump_host=jump_host,
                        gpu_name=gpu_name,
                        gpu_type=gpu_type,
                        gpu_count=gpu_count,
                        tunnel_pid=tunnel_pid,
                        external_tunnel=external_tunnel,
                        preemption_enabled=preemption_enabled,
                        region=region,
                        created_by=actor,
                    )
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            att = result.get("attachment") or {}
            att_node = str(att.get("nodeName") or node_name)
            att_part = str(att.get("partition") or partition or DEFAULT_CLOUD_PARTITION)
            self._record_cloud_slurm_audit(
                ctx,
                user=user,
                action="cloud.slurm.adopt",
                level="info",
                provider=pid,
                instance_id=inst_id,
                node_name=att_node,
                message=f"Adopted running cloud Slurm node {att_node} ({pid}/{inst_id}, {att_part}) by {actor}",
                detail={
                    "partition": att_part,
                    "localPort": att.get("localPort"),
                    "externalTunnel": bool(att.get("externalTunnel")),
                    "preemptionEnabled": bool(att.get("preemptionEnabled", preemption_enabled)),
                    "mock": mode == "mock",
                },
            )
            return result

        def slurm_detach_instance(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_admin(req)
            pid = str(req["params"]["provider"] or "").strip().lower()
            if not self._is_known_cloud_provider(ctx, pid):
                raise RouteError(404, f"Unknown cloud provider: {pid}", code="NOT_FOUND")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if body.get("confirm") is not True:
                raise RouteError(
                    400,
                    "Detaching a cloud instance from Slurm requires explicit confirm=true",
                    code="CONFIRMATION_REQUIRED",
                )
            try:
                inst_id = validate_cloud_instance_id(req["params"]["instanceId"])
                force_detach = _parse_strict_json_bool(_extract_opt(body, "force"), "force", default=False)
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            actor = str(getattr(user, "user_id", "admin") or "admin")
            mode, backend = self._resolve_slurm_backend(ctx)
            try:
                if mode == "mock":
                    result = backend.mock_slurm_detach(ctx, pid, inst_id, force=force_detach)
                else:
                    if not backend.enabled and backend.get_attachment(pid, inst_id) is None:
                        raise RouteError(
                            503,
                            "Cloud Slurm provisioning is disabled",
                            code="CLOUD_SLURM_DISABLED",
                        )
                    result = backend.detach(pid, inst_id, reason="manual", force=force_detach)
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc

            att = result.get("attachment") or {}
            att_node = str(result.get("nodeName") or att.get("nodeName") or "")
            self._record_cloud_slurm_audit(
                ctx,
                user=user,
                action="cloud.slurm.detach",
                level="warn",
                provider=pid,
                instance_id=inst_id,
                node_name=att_node,
                message=f"Detached cloud instance {pid}/{inst_id} from Slurm node {att_node} by {actor}",
                detail={"mock": mode == "mock", "force": force_detach},
            )
            return result

        def get_wallet(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            pid = req["params"]["provider"]
            prov = self._get_cloud_provider(ctx, pid)
            if not hasattr(prov, "get_wallet"):
                return {"configured": prov.is_configured(), "provider": pid, "balance": None, "message": "Wallet API not supported by provider"}
            q = req.get("query") or {}
            raw_refresh = q.get("refresh") if "refresh" in q else q.get("force")
            try:
                force_refresh = (
                    parse_strict_bool(raw_refresh, "refresh", default=False)
                    if raw_refresh is not None
                    else False
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            try:
                if _supports_kwarg(prov.get_wallet, "force_refresh"):
                    return prov.get_wallet(force_refresh=force_refresh)
                return prov.get_wallet()
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def get_bills(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            pid = req["params"]["provider"]
            prov = self._get_cloud_provider(ctx, pid)
            if not hasattr(prov, "list_bills"):
                return {"configured": prov.is_configured(), "provider": pid, "bills": [], "message": "Billing API not supported by provider"}
            q = req.get("query") or {}
            try:
                page_index = parse_strict_int(q.get("pageIndex") or 1, "pageIndex")
                page_size = parse_strict_int(q.get("pageSize") or 20, "pageSize")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PAGINATION") from exc
            if page_index < 1 or page_index > 10000:
                raise RouteError(400, "pageIndex must be between 1 and 10000", code="INVALID_PAGINATION")
            page_size = max(1, min(200, page_size))
            try:
                return prov.list_bills(
                    date_from=str(q.get("dateFrom") or q.get("date_from") or ""),
                    date_to=str(q.get("dateTo") or q.get("date_to") or ""),
                    page_index=page_index,
                    page_size=page_size,
                )
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def get_ssh(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            pid = req["params"]["provider"]
            inst_id = req["params"]["instanceId"]
            prov = self._get_cloud_provider(ctx, pid)
            q = req.get("query") or {}
            try:
                if pid == "scnet":
                    return prov.get_ssh_info(inst_id, cluster_id=q.get("clusterId") or q.get("cluster_id"))
                return prov.get_ssh_info(inst_id)
            except KeyError as exc:
                raise RouteError(404, str(exc)) from exc
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def power_instance(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_admin(req)
            pid = req["params"]["provider"]
            inst_id = req["params"]["instanceId"]
            prov = self._get_cloud_provider(ctx, pid)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            action = str(body.get("action") or "").strip().lower()
            if not action:
                raise RouteError(400, "action is required (on | off | non_gpu | release)")
            if action == "release":
                if body.get("confirm") is not True:
                    raise RouteError(
                        400,
                        "Releasing a cloud instance permanently destroys it; pass confirm=true explicitly",
                        code="CONFIRMATION_REQUIRED",
                    )
            try:
                force_power = _parse_strict_json_bool(_extract_opt(body, "force"), "force", default=False)
                if action in _DETACH_TRIGGER_POWER_ACTIONS:
                    self._check_active_jobs_before_power_off(
                        ctx,
                        provider=pid,
                        instance_id=inst_id,
                        force=force_power,
                    )
            except Exception as exc:
                raise _translate_cloud_slurm_error(exc) from exc
            try:
                if pid == "scnet":
                    save_env = parse_strict_bool(body.get("saveEnv"), "saveEnv", default=False)
                    result = prov.power_action(
                        inst_id,
                        action,
                        cluster_id=body.get("clusterId") or body.get("cluster_id"),
                        save_env=save_env,
                    )
                elif pid == "autodl":
                    result = prov.power_action(inst_id, action, tier=body.get("tier"))
                else:
                    result = prov.power_action(inst_id, action)
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

            with self._fetch_lock:
                self._provider_cache.pop(str(pid).strip().lower(), None)

            actor = getattr(user, "user_id", "admin")
            ctx.store.record_event(
                level="warn" if action == "release" else "info",
                source=f"module:cloud:{pid}",
                message=f"Cloud power action '{action}' on {pid}/{inst_id} by {actor}",
                meta={"provider": pid, "instanceId": inst_id, "action": action, "actor": actor},
            )
            if (
                action in _DETACH_TRIGGER_POWER_ACTIONS
                and isinstance(result, dict)
                and result.get("ok") is not False
            ):
                det_res, det_err = self._auto_detach_on_power_action(
                    ctx,
                    user=user,
                    provider=pid,
                    instance_id=inst_id,
                    action=action,
                )
                if det_res is not None:
                    result = dict(result)
                    result["slurmDetached"] = True
                    result["slurmDetach"] = det_res
                elif det_err:
                    result = dict(result)
                    result["slurmDetachError"] = det_err
            return result

        # -------- SCNet BW1000 HPC / Slurm & efile routes --------

        def scnet_hpc_clusters(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_refresh = q.get("refresh") if "refresh" in q else q.get("force")
            try:
                force_refresh = (
                    parse_strict_bool(raw_refresh, "refresh", default=False)
                    if raw_refresh is not None
                    else False
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc

            def _call_list_clusters(target_cid: str) -> dict[str, Any]:
                if _supports_kwarg(prov.list_hpc_clusters, "force_refresh"):
                    return prov.list_hpc_clusters(target_cid, force_refresh=force_refresh)
                return prov.list_hpc_clusters(target_cid)

            try:
                if is_mock:
                    return prov.get_mock_scnet_hpc_clusters(cluster_id=raw_cid)
                if raw_cid is not None:
                    cid = _validate_hpc_ident(raw_cid, "clusterId")
                    if not prov.is_configured():
                        return {
                            "configured": False,
                            "provider": "scnet",
                            "clusterId": cid,
                            "regions": [],
                            "clusters": [],
                            "message": "SCNet credentials not configured",
                        }
                    res = _call_list_clusters(cid)
                    regions = prov.list_regions()
                    res["regions"] = regions or [{"clusterId": cid, "clusterName": cid}]
                    return res

                if not prov.is_configured():
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "regions": [],
                        "clusters": [],
                        "message": "SCNet credentials not configured",
                    }
                regions = prov.list_regions()
                all_clusters: list[dict[str, Any]] = []
                region_errors: dict[str, str] = {}
                for reg in regions:
                    cid = str(reg.get("clusterId") or "").strip()
                    if not cid:
                        continue
                    try:
                        cl_res = _call_list_clusters(cid)
                        for cl in list(cl_res.get("clusters") or []):
                            entry = dict(cl)
                            entry.setdefault("clusterName", reg.get("clusterName") or cid)
                            all_clusters.append(entry)
                    except RuntimeError as exc:
                        region_errors[cid] = str(exc)
                out: dict[str, Any] = {
                    "configured": True,
                    "provider": "scnet",
                    "regions": regions,
                    "clusters": all_clusters,
                }
                if region_errors:
                    out["regionErrors"] = region_errors
                return out
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_queues(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_jm = str(q.get("jobManagerId") or q.get("job_manager_id") or "").strip() or None
            raw_refresh = q.get("refresh") if "refresh" in q else q.get("force")
            try:
                force_refresh = (
                    parse_strict_bool(raw_refresh, "refresh", default=False)
                    if raw_refresh is not None
                    else False
                )
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PARAMETER") from exc
            try:
                if is_mock:
                    return prov.get_mock_scnet_hpc_queues(cluster_id=raw_cid, job_manager_id=raw_jm)
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "jobManagerId": jm_id,
                        "queues": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, jm_id = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=raw_jm,
                    require_cluster=False,
                    resolve_jm=True,
                    force_refresh=force_refresh,
                )
                if _supports_kwarg(prov.list_hpc_queues, "force_refresh"):
                    return prov.list_hpc_queues(cid, jm_id, force_refresh=force_refresh)
                return prov.list_hpc_queues(cid, jm_id)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_jobs(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_jm = str(q.get("jobManagerId") or q.get("job_manager_id") or "").strip() or None
            raw_limit = q.get("limit")
            raw_state = str(q.get("state") or "").strip() or None
            raw_job_id = str(q.get("jobId") or q.get("job_id") or "").strip() or None
            try:
                limit = parse_strict_int(raw_limit if raw_limit not in (None, "") else 50, "limit")
                if limit < 1:
                    raise ValueError("limit must be >= 1")
                limit = min(200, limit)

                if is_mock:
                    return prov.get_mock_scnet_hpc_jobs(
                        cluster_id=raw_cid,
                        job_manager_id=raw_jm,
                        limit=limit,
                        job_id=raw_job_id,
                        state=raw_state,
                    )
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "jobManagerId": jm_id,
                        "total": 0,
                        "jobs": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, jm_id = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=raw_jm,
                    require_cluster=False,
                    resolve_jm=True,
                )
                return prov.list_hpc_jobs(
                    cid,
                    jm_id,
                    limit=limit,
                    job_id=raw_job_id,
                    state=raw_state,
                )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_submit(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                raw_jm = body.get("jobManagerId") if "jobManagerId" in body else body.get("job_manager_id")
                raw_queue = body.get("queue")
                queue = _validate_hpc_ident(raw_queue, "queue")
                cmd = str(body.get("cmd") or "").strip()
                if not cmd:
                    raise ValueError("cmd is required for SCNet HPC job submission")
                raw_work_dir = body.get("workDir") if "workDir" in body else body.get("work_dir")
                work_dir = _validate_efile_path(raw_work_dir)
                raw_job_name = body.get("jobName") if "jobName" in body else body.get("job_name")
                job_name = str(raw_job_name or "rexp-hpc-job").strip() or "rexp-hpc-job"

                raw_nnodes = body.get("nnodes")
                nnodes = parse_strict_int(raw_nnodes, "nnodes", default=1)
                if nnodes < 1 or nnodes > 256:
                    raise ValueError("nnodes must be between 1 and 256")
                raw_ppn = body.get("ppn")
                ppn = parse_strict_int(raw_ppn, "ppn") if raw_ppn is not None else None
                if ppn is not None and (ppn < 1 or ppn > 256):
                    raise ValueError("ppn must be between 1 and 256")
                raw_dcu = body.get("dcu")
                dcu = parse_strict_int(raw_dcu, "dcu", default=1)
                if dcu < 0 or dcu > 16:
                    raise ValueError("dcu must be between 0 and 16")

                raw_wall = body.get("wallTime") if "wallTime" in body else body.get("wall_time")
                wall_time = str(raw_wall or "02:00:00").strip() or "02:00:00"
                raw_stdout = body.get("stdoutPath") if "stdoutPath" in body else body.get("stdout_path")
                stdout_path = str(raw_stdout).strip() if raw_stdout else None
                raw_stderr = body.get("stderrPath") if "stderrPath" in body else body.get("stderr_path")
                stderr_path = str(raw_stderr).strip() if raw_stderr else None
                raw_accel = body.get("acceleratorType") if "acceleratorType" in body else body.get("accelerator_type")
                accelerator_type = str(raw_accel).strip() if raw_accel else None

                raw_allow_low = body.get("allowLowPpn") if "allowLowPpn" in body else body.get("allow_low_ppn")
                allow_low_ppn = _parse_strict_json_bool(raw_allow_low, "allowLowPpn", default=False)

                if is_mock:
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else None
                    result = prov.mock_scnet_submit_hpc_job(
                        cid,
                        jm_id,
                        queue=queue,
                        cmd=cmd,
                        work_dir=work_dir,
                        job_name=job_name,
                        nnodes=nnodes,
                        ppn=ppn,
                        dcu=dcu,
                        wall_time=wall_time,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                        accelerator_type=accelerator_type,
                        allow_low_ppn=allow_low_ppn,
                    )
                else:
                    if prov.is_configured():
                        cid, jm_id = self._resolve_scnet_cluster_and_jm(
                            prov,
                            cluster_id=cid,
                            job_manager_id=str(raw_jm or "").strip() or None,
                            require_cluster=True,
                            resolve_jm=True,
                        )
                    else:
                        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else "unconfigured"
                    result = prov.submit_hpc_job(
                        cid,
                        jm_id,
                        queue=queue,
                        cmd=cmd,
                        work_dir=work_dir,
                        job_name=job_name,
                        nnodes=nnodes,
                        ppn=ppn,
                        dcu=dcu,
                        wall_time=wall_time,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                        accelerator_type=accelerator_type,
                        allow_low_ppn=allow_low_ppn,
                    )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="info",
                    message=(
                        f"SCNet HPC job '{result.get('jobName') or job_name}' "
                        f"({result.get('jobId') or '-'}) submitted on cluster {cid} queue {queue} by {actor}"
                    ),
                    meta={
                        "provider": "scnet",
                        "action": "hpc_submit",
                        "clusterId": cid,
                        "jobManagerId": result.get("jobManagerId") or "",
                        "jobId": result.get("jobId") or "",
                        "queue": queue,
                        "nnodes": result.get("nnodes"),
                        "ppn": result.get("ppn"),
                        "dcu": result.get("dcu"),
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        def scnet_hpc_cancel(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if body.get("confirm") is not True:
                raise RouteError(
                    400,
                    "Cancelling an SCNet HPC job requires explicit confirm=true",
                    code="CONFIRMATION_REQUIRED",
                )
            prov, is_mock = self._resolve_scnet_backend(ctx)
            try:
                job_id = _validate_hpc_ident(req["params"]["jobId"], "jobId")
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                raw_jm = body.get("jobManagerId") if "jobManagerId" in body else body.get("job_manager_id")

                if is_mock:
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else None
                    result = prov.mock_scnet_cancel_hpc_job(cid, jm_id, job_id)
                else:
                    if prov.is_configured():
                        cid, jm_id = self._resolve_scnet_cluster_and_jm(
                            prov,
                            cluster_id=cid,
                            job_manager_id=str(raw_jm or "").strip() or None,
                            require_cluster=True,
                            resolve_jm=True,
                        )
                    else:
                        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else "unconfigured"
                    result = prov.cancel_hpc_job(cid, jm_id, job_id)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="warn",
                    message=f"SCNet HPC job {job_id} cancelled on cluster {cid} by {actor}",
                    meta={
                        "provider": "scnet",
                        "action": "hpc_cancel",
                        "clusterId": cid,
                        "jobManagerId": result.get("jobManagerId") or "",
                        "jobId": job_id,
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        def scnet_efile_ls(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_path = str(q.get("path") or "").strip() or None
            raw_start = q.get("start")
            raw_limit = q.get("limit")
            order_by = str(q.get("orderBy") or q.get("order_by") or "name").strip() or "name"
            order = str(q.get("order") or "asc").strip().lower() or "asc"
            try:
                start = parse_strict_int(raw_start if raw_start not in (None, "") else 0, "start")
                if start < 0:
                    raise ValueError("start must be >= 0")
                limit = parse_strict_int(raw_limit if raw_limit not in (None, "") else 100, "limit")
                if limit < 1:
                    raise ValueError("limit must be >= 1")
                limit = min(1000, limit)
                if raw_path is not None:
                    raw_path = _validate_efile_path(raw_path)

                if is_mock:
                    return prov.mock_scnet_efile_ls(
                        cluster_id=raw_cid,
                        path=raw_path,
                        start=start,
                        limit=limit,
                    )
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "path": raw_path or "/",
                        "total": 0,
                        "entries": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, _ = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=None,
                    require_cluster=False,
                    resolve_jm=False,
                )
                target_path = raw_path or prov.default_efile_home(cid)
                return prov.efile_ls(
                    cid,
                    target_path,
                    start=start,
                    limit=limit,
                    order_by=order_by,
                    order=order,
                )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_efile_mkdir(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                clean_path = _validate_efile_path(body.get("path"))
                raw_cp = body.get("createParents") if "createParents" in body else body.get("create_parents")
                create_parents = _parse_strict_json_bool(raw_cp, "createParents", default=True)

                if is_mock:
                    result = prov.mock_scnet_efile_mkdir(
                        cluster_id=cid,
                        path=clean_path,
                        create_parents=create_parents,
                    )
                else:
                    result = prov.efile_mkdir(cid, clean_path, create_parents=create_parents)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="info",
                    message=f"SCNet efile directory '{clean_path}' created on cluster {cid} by {actor}",
                    meta={
                        "provider": "scnet",
                        "action": "efile_mkdir",
                        "clusterId": cid,
                        "path": clean_path,
                        "createParents": create_parents,
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        router.get("/api/plugins/cloud/providers", list_providers)
        router.get("/api/plugins/cloud/instances", list_instances)
        router.get("/api/plugins/cloud/slurm-attachments", list_slurm_attachments)
        router.get("/api/plugins/cloud/scnet/hpc/clusters", scnet_hpc_clusters)
        router.get("/api/plugins/cloud/scnet/hpc/queues", scnet_hpc_queues)
        router.get("/api/plugins/cloud/scnet/hpc/jobs", scnet_hpc_jobs)
        router.post("/api/plugins/cloud/scnet/hpc/jobs/submit", scnet_hpc_submit)
        router.post("/api/plugins/cloud/scnet/hpc/jobs/:jobId/cancel", scnet_hpc_cancel)
        router.get("/api/plugins/cloud/scnet/efile/ls", scnet_efile_ls)
        router.post("/api/plugins/cloud/scnet/efile/mkdir", scnet_efile_mkdir)
        router.get("/api/plugins/cloud/:provider/wallet", get_wallet)
        router.get("/api/plugins/cloud/:provider/bills", get_bills)
        router.get("/api/plugins/cloud/:provider/instances/:instanceId/ssh", get_ssh)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/power", power_instance)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/slurm-attach", slurm_attach_instance)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/slurm-adopt", slurm_adopt_instance)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/slurm-detach", slurm_detach_instance)

        self._ctx = ctx
        # Subscribe to dedicated lock-free `manifest:reloaded` event and start reconciler ONLY when module is enabled
        if self._is_module_enabled(ctx):
            self._subscribe_manifest_reload(ctx)
            self.sync_slurm_manager(ctx, create_if_disabled=False)
