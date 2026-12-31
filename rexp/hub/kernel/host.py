"""Open Micro-Kernel PluginHost, OnDemandController, and lightweight HTTP Router.

Orchestrates 5 plugin protocols (`auth`, `schedulers`, `providers`, `collectors`, `modules`)
with per-plugin fault isolation, lock-free plugin I/O, atomic auth snapshot, zero-viewer
on-demand standby, dynamic module route gating, declarative YAML manifest overrides, and
`importlib.metadata.entry_points(group="rexp.plugins")` auto-discovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import json
import logging
import re
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import unquote

from rexp.hub.kernel.contracts import (
    AuthContext,
    evaluate_node_free_vram,
    extract_external_threshold_overrides,
    normalize_capabilities,
    parse_external_threshold_policy,
)
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore


_LOG = logging.getLogger("rexp.hub.kernel.host")


def _now_ms() -> int:
    return int(time.time() * 1000)


class RouteError(Exception):
    """Structured HTTP route error raised by module plugins."""

    def __init__(self, status: int, message: str, *, code: str = "ROUTE_ERROR", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.code = str(code)
        self.details = details or {}


@dataclass
class HttpResponse:
    """Structured HTTP response returned by module plugins needing custom status/headers/content-type."""

    status: int = 200
    body: Any = None
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)
    cache_control: str = "no-store"


@dataclass
class _RouteEntry:
    method: str
    pattern: str
    regex: re.Pattern[str]
    handler: Callable[[dict[str, Any]], Any]
    enabled_check: Callable[[], bool] | None = None


class Router:
    """Minimal parameter-matching HTTP router (`:param` segments, post-match unquoting)."""

    def __init__(self) -> None:
        self._routes: list[_RouteEntry] = []

    @staticmethod
    def _compile(pattern: str) -> re.Pattern[str]:
        parts = [p for p in pattern.strip("/").split("/") if p]
        expr_parts: list[str] = []
        for part in parts:
            if part.startswith(":"):
                name = part[1:]
                expr_parts.append(f"(?P<{name}>[^/]+)")
            else:
                expr_parts.append(re.escape(part))
        return re.compile("^/" + "/".join(expr_parts) + "$")

    def add(
        self,
        method: str,
        pattern: str,
        handler: Callable[[dict[str, Any]], Any],
        *,
        enabled_check: Callable[[], bool] | None = None,
    ) -> None:
        self._routes.append(
            _RouteEntry(method.upper(), pattern, self._compile(pattern), handler, enabled_check=enabled_check)
        )

    def get(self, pattern: str, handler: Callable[[dict[str, Any]], Any], *, enabled_check: Callable[[], bool] | None = None) -> None:
        self.add("GET", pattern, handler, enabled_check=enabled_check)

    def post(self, pattern: str, handler: Callable[[dict[str, Any]], Any], *, enabled_check: Callable[[], bool] | None = None) -> None:
        self.add("POST", pattern, handler, enabled_check=enabled_check)

    def put(self, pattern: str, handler: Callable[[dict[str, Any]], Any], *, enabled_check: Callable[[], bool] | None = None) -> None:
        self.add("PUT", pattern, handler, enabled_check=enabled_check)

    def delete(self, pattern: str, handler: Callable[[dict[str, Any]], Any], *, enabled_check: Callable[[], bool] | None = None) -> None:
        self.add("DELETE", pattern, handler, enabled_check=enabled_check)

    def patch(self, pattern: str, handler: Callable[[dict[str, Any]], Any], *, enabled_check: Callable[[], bool] | None = None) -> None:
        self.add("PATCH", pattern, handler, enabled_check=enabled_check)

    def match(self, method: str, pathname: str) -> tuple[Callable[[dict[str, Any]], Any], dict[str, str]] | None:
        clean = "/" + pathname.strip("/") if pathname.strip("/") else "/"
        m_upper = method.upper()
        for entry in self._routes:
            if entry.method != m_upper:
                continue
            if entry.enabled_check is not None and not entry.enabled_check():
                continue
            m = entry.regex.match(clean)
            if m:
                params = {k: unquote(v) for k, v in m.groupdict().items()}
                return entry.handler, params
        return None

    def dispatch(
        self,
        method: str,
        pathname: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Any = None,
        raw_body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        user: AuthContext | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> tuple[bool, Any]:
        found = self.match(method, pathname)
        if not found:
            return False, None
        handler, params = found
        req = {
            "method": method.upper(),
            "path": pathname,
            "params": params,
            "query": dict(query or {}),
            "body": body if body is not None else {},
            "raw_body": raw_body,
            "headers": {str(k).lower(): str(v) for k, v in (headers or {}).items()},
            "user": user,
            "meta": dict(meta or {}),
        }
        return True, handler(req)


def authenticate_hub_request(
    plugin_host: PluginHost,
    headers: Mapping[str, str],
    *,
    remote_addr: str | None = None,
    hub_store: Any = None,
) -> AuthContext | None:
    """Authenticate a Hub HTTP/MCP/SSE request via active auth plugin or Personal API Key."""
    auth_ctx = plugin_host.authenticate(headers, remote_addr=remote_addr)
    if auth_ctx is not None:
        return auth_ctx
    active_provider, is_fail_closed, _ = plugin_host.get_auth_snapshot()
    if (
        is_fail_closed
        or active_provider == "none"
        or not plugin_host.is_module_enabled("account-bindings")
    ):
        return None
    auth_vals: list[str] = []
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == "authorization":
                auth_vals.append(str(v))
    elif hasattr(headers, "get"):
        val = headers.get("authorization")
        if val is not None:
            auth_vals.append(str(val))
    if len(auth_vals) != 1:
        return None
    auth_hdr = auth_vals[0].strip()
    parts = auth_hdr.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        raw_token = parts[1].strip()
        if raw_token.startswith("rexp_"):
            store = hub_store if hub_store is not None else plugin_host.get_hub_store()
            if store is not None:
                try:
                    row = store.verify_api_key(raw_token, expected_provider=active_provider)
                except Exception as exc:
                    _LOG.warning("API key verification failed: %s", exc)
                    return None
                cur_provider, cur_fail_closed, _ = plugin_host.get_auth_snapshot()
                if (
                    cur_fail_closed
                    or cur_provider != active_provider
                    or not plugin_host.is_module_enabled("account-bindings")
                ):
                    return None
                if row is not None:
                    role = row.get("role")
                    if role not in ("viewer", "writer", "admin"):
                        return None
                    return AuthContext(
                        user_id=row["auth_subject"],
                        name=row["auth_subject"],
                        groups=(f"role:{role}",),
                        role=role,
                        strategy="api-key",
                        authenticated=True,
                    )
    return None


class _ScopedModuleRouter:
    """Router wrapper binding every route registered by a module to its live enabled state."""

    def __init__(self, router: Router, enabled_check: Callable[[], bool]) -> None:
        self._router = router
        self._enabled_check = enabled_check

    def add(self, method: str, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.add(method, pattern, handler, enabled_check=self._enabled_check)

    def get(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.get(pattern, handler, enabled_check=self._enabled_check)

    def post(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.post(pattern, handler, enabled_check=self._enabled_check)

    def put(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.put(pattern, handler, enabled_check=self._enabled_check)

    def delete(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.delete(pattern, handler, enabled_check=self._enabled_check)

    def patch(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._router.patch(pattern, handler, enabled_check=self._enabled_check)

    def match(self, method: str, pathname: str) -> Any:
        return self._router.match(method, pathname)

    def dispatch(self, *args: Any, **kwargs: Any) -> Any:
        return self._router.dispatch(*args, **kwargs)


class OnDemandController:
    """Zero-viewer standby controller (`on-demand` | `always`) with timer-gen safety."""

    def __init__(
        self,
        *,
        mode: str = "on-demand",
        standby_grace_s: float = 15.0,
        on_wake: Callable[[], Any],
        on_standby: Callable[[], Any],
        on_state_change: Callable[[dict[str, Any]], None] | None = None,
        on_status_changed: Callable[[], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._callback_lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self.mode = "always" if mode == "always" else "on-demand"
        self.standby_grace_s = max(0.0, float(standby_grace_s))
        self._on_wake = on_wake
        self._on_standby = on_standby
        self._on_state_change = on_state_change
        self._on_status_changed = on_status_changed

        self.active_viewers = 0
        self.monitoring_active = self.mode == "always"
        self._applied_active = self.monitoring_active
        self.standby_at_ms: int | None = None
        self._timer: threading.Timer | None = None
        self._timer_gen: int = 0
        self._shutdown: bool = False

    def _cancel_timer_locked(self) -> None:
        self._timer_gen += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _publish_latest_state(self) -> None:
        if not self._on_state_change:
            return
        with self._publish_lock:
            state = self.get_state()
            self._on_state_change(state)

    def _apply_desired_state(self) -> bool:
        """Serialize wake/standby callbacks so concurrent transitions never execute out of order.

        Returns True iff any wake/standby callback reported a collector status change.
        """
        any_changed = False
        with self._callback_lock:
            while True:
                with self._lock:
                    if self._shutdown:
                        return any_changed
                    desired = self.monitoring_active
                    if desired == self._applied_active:
                        return any_changed
                    self._applied_active = desired
                if desired:
                    res = self._on_wake()
                else:
                    res = self._on_standby()
                if res:
                    any_changed = True

    def get_state(self, *, active_ssh_processes: int = 0) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "active": self.monitoring_active,
                "viewers": self.active_viewers,
                "standbyGraceMs": int(round(self.standby_grace_s * 1000)),
                "standbyAt": self.standby_at_ms,
                "activeSshProcesses": int(active_ssh_processes),
            }

    def configure(
        self,
        *,
        mode: str | None = None,
        standby_grace_s: float | None = None,
        emit_status_change: bool = True,
    ) -> None:
        transition_needed = False
        changed = False
        with self._lock:
            if self._shutdown:
                return
            grace_changed = False
            if standby_grace_s is not None:
                new_grace = max(0.0, float(standby_grace_s))
                if new_grace != self.standby_grace_s:
                    self.standby_grace_s = new_grace
                    changed = True
                    grace_changed = True
            mode_changed = False
            if mode is not None:
                new_mode = "always" if mode == "always" else "on-demand"
                if new_mode != self.mode:
                    self.mode = new_mode
                    changed = True
                    mode_changed = True
                    if new_mode == "always":
                        self._cancel_timer_locked()
                        self.standby_at_ms = None
                        if not self.monitoring_active:
                            self.monitoring_active = True
                            transition_needed = True
                    else:
                        if self.active_viewers == 0 and self.monitoring_active:
                            self._cancel_timer_locked()
                            if self.standby_grace_s <= 0:
                                self.monitoring_active = False
                                self.standby_at_ms = None
                                transition_needed = True
                            else:
                                gen = self._timer_gen
                                self.standby_at_ms = _now_ms() + int(round(self.standby_grace_s * 1000))
                                timer = threading.Timer(self.standby_grace_s, self._timer_enter_standby, args=(gen,))
                                timer.daemon = True
                                self._timer = timer
                                timer.start()
            if grace_changed and not mode_changed and self._timer is not None and self.mode == "on-demand" and self.active_viewers == 0 and self.monitoring_active:
                self._cancel_timer_locked()
                if self.standby_grace_s <= 0:
                    self.monitoring_active = False
                    self.standby_at_ms = None
                    transition_needed = True
                else:
                    gen = self._timer_gen
                    self.standby_at_ms = _now_ms() + int(round(self.standby_grace_s * 1000))
                    timer = threading.Timer(self.standby_grace_s, self._timer_enter_standby, args=(gen,))
                    timer.daemon = True
                    self._timer = timer
                    timer.start()
        status_changed = False
        if transition_needed:
            status_changed = self._apply_desired_state()
        if changed:
            self._publish_latest_state()
        if emit_status_change and status_changed and self._on_status_changed:
            self._on_status_changed()

    def set_viewer_count(self, count: int) -> None:
        next_count = max(0, int(count))
        transition_needed = False
        should_publish = False

        with self._lock:
            if self._shutdown:
                return
            prev = self.active_viewers
            self.active_viewers = next_count

            if self.mode == "always":
                should_publish = prev != next_count
            elif next_count > 0:
                self._cancel_timer_locked()
                self.standby_at_ms = None
                if not self.monitoring_active:
                    self.monitoring_active = True
                    transition_needed = True
                should_publish = True
            else:
                if not self.monitoring_active:
                    should_publish = prev != next_count
                else:
                    self._cancel_timer_locked()
                    if self.standby_grace_s <= 0:
                        self.monitoring_active = False
                        self.standby_at_ms = None
                        transition_needed = True
                        should_publish = True
                    else:
                        gen = self._timer_gen
                        self.standby_at_ms = _now_ms() + int(round(self.standby_grace_s * 1000))
                        timer = threading.Timer(self.standby_grace_s, self._timer_enter_standby, args=(gen,))
                        timer.daemon = True
                        self._timer = timer
                        timer.start()
                        should_publish = True

        status_changed = False
        if transition_needed:
            status_changed = self._apply_desired_state()
        if should_publish:
            self._publish_latest_state()
        if status_changed and self._on_status_changed:
            self._on_status_changed()

    def _timer_enter_standby(self, expected_gen: int) -> None:
        transition_needed = False
        should_publish = False
        with self._lock:
            if expected_gen != self._timer_gen:
                return
            self._timer = None
            if self.active_viewers == 0 and self.monitoring_active and self.mode == "on-demand":
                self.monitoring_active = False
                self.standby_at_ms = None
                transition_needed = True
                should_publish = True
        status_changed = False
        if transition_needed:
            status_changed = self._apply_desired_state()
        if should_publish:
            self._publish_latest_state()
        if status_changed and self._on_status_changed:
            self._on_status_changed()

    def cancel_timers(self) -> None:
        with self._lock:
            self._cancel_timer_locked()

    def shutdown(self) -> None:
        """Permanently disable on-demand wake/standby callbacks and wait for any in-flight callback to exit."""
        with self._lock:
            self._shutdown = True
            self._cancel_timer_locked()
            self.monitoring_active = False
            self.standby_at_ms = None
        with self._callback_lock:
            with self._lock:
                self._applied_active = False


class PluginContext:
    """Scoped context object passed into plugin lifecycle hooks and route handlers."""

    def __init__(self, host: "PluginHost", category: str, plugin_id: str) -> None:
        self.host = host
        self.category = category
        self.plugin_id = plugin_id
        self.store = host.store
        self.event_bus = host.event_bus
        self.ssh_runner = host.ssh_runner
        self.registry = host.registry

    def get_plugin_config(self) -> dict[str, Any]:
        return self.host.registry.get_plugin_config(self.category, self.plugin_id)

    def upsert_node(self, raw_node: Mapping[str, Any]) -> dict[str, Any]:
        return self.host.upsert_node_and_sync(raw_node)

    def remove_node(self, node_id: str) -> None:
        self.host.remove_node_and_detach(node_id)

    def get_scheduler(self) -> Any:
        return self.host.get_active_scheduler()

    def get_preemption(self) -> Any:
        return self.host.get_active_preemption()

    def get_provider(self, provider_id: str) -> Any:
        with self.host._lock:
            entry = self.host.providers.get(provider_id)
            return entry["plugin"] if entry and entry["enabled"] else None

    def get_collector(self, collector_id: str) -> Any:
        with self.host._lock:
            entry = self.host.collectors.get(collector_id)
            return entry["plugin"] if entry and entry["enabled"] else None

    def get_hub_store(self) -> Any:
        return self.host.get_hub_store()

    @property
    def hub_store(self) -> Any:
        return self.host.get_hub_store()


def _call_auth_plugin(plugin: Any, headers: Mapping[str, str], remote_addr: str | None) -> AuthContext | None:
    fn = plugin.authenticate
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if "remote_addr" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return fn(headers, remote_addr=remote_addr)
    except (TypeError, ValueError):
        pass
    return fn(headers)


class PluginHost:
    """Fault-isolated open micro-kernel host for all 5 plugin protocols."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        event_bus: EventBus,
        store: TelemetryStore,
        ssh_runner: SshRunner,
        monitoring_mode: str | None = None,
        standby_grace_s: float | None = None,
        hub_store: Any = None,
        hub_store_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._auth_lock = threading.RLock()
        self._reload_lock = threading.Lock()
        self._provider_locks: dict[str, threading.Lock] = {}
        self.registry = registry
        self.event_bus = event_bus
        self.store = store
        self.ssh_runner = ssh_runner
        self._hub_store: Any = hub_store
        self._hub_store_factory = hub_store_factory
        self._owns_hub_store = False

        self.auth_plugins: dict[str, dict[str, Any]] = {}
        self.schedulers: dict[str, dict[str, Any]] = {}
        self.preemption_hooks: dict[str, dict[str, Any]] = {}
        self.providers: dict[str, dict[str, Any]] = {}
        self.collectors: dict[str, dict[str, Any]] = {}
        self.modules: dict[str, dict[str, Any]] = {}

        self.active_auth_id: str = "none"
        self._auth_fail_closed_reason: str | None = None
        self._active_auth_plugin: Any = None
        self.active_scheduler_id: str | None = None
        self._collector_handles: dict[str, Any] = {}
        self._node_ssh_sigs: dict[str, str] = {}
        self._plugin_config_digests: dict[tuple[str, str], str] = {}
        self._entry_point_errors: list[dict[str, Any]] = []
        self._started = False
        self._stopping = False
        self._on_manifest_reloaded_hook: Callable[[Mapping[str, Any]], None] | None = None
        self._explicit_monitoring_mode = monitoring_mode
        self._explicit_standby_grace_s = standby_grace_s
        self._standby_refresh_lock = threading.Lock()
        self._standby_refresh_inflight: threading.Event | None = None
        self._standby_refresh_last_mono: float = 0.0
        self._standby_refresh_last_ok: bool = False

        manifest = registry.get_manifest()
        mon_cfg = manifest.get("monitoring") or {}
        eff_mode = monitoring_mode or str(mon_cfg.get("mode") or "on-demand")
        if standby_grace_s is not None:
            eff_grace = float(standby_grace_s)
        elif mon_cfg.get("standbyGraceMs") is not None:
            eff_grace = max(0.0, float(mon_cfg["standbyGraceMs"]) / 1000.0)
        else:
            eff_grace = float(mon_cfg.get("standbyGraceSeconds", 15.0))

        self.on_demand = OnDemandController(
            mode=eff_mode,
            standby_grace_s=eff_grace,
            on_wake=self._on_monitoring_wake,
            on_standby=self._on_monitoring_standby,
            on_state_change=self._publish_monitoring_state,
            on_status_changed=self._emit_plugin_status_outside_locks,
        )
        self._publish_monitoring_state(self.get_monitoring_state())

    def _get_provider_lock(self, provider_id: str) -> threading.Lock:
        with self._lock:
            lk = self._provider_locks.get(provider_id)
            if lk is None:
                lk = threading.Lock()
                self._provider_locks[provider_id] = lk
            return lk

    def is_module_enabled(self, module_id: str) -> bool:
        with self._lock:
            entry = self.modules.get(module_id)
            return bool(entry and entry.get("enabled"))

    def get_hub_store(self) -> Any:
        with self._lock:
            if self._hub_store is None and self._hub_store_factory is not None:
                self._hub_store = self._hub_store_factory()
                self._owns_hub_store = True
            return self._hub_store

    @property
    def hub_store(self) -> Any:
        return self.get_hub_store()

    # ------------------------------------------------------------------
    # Monitoring & On-Demand lifecycle
    # ------------------------------------------------------------------

    def get_monitoring_state(self) -> dict[str, Any]:
        return self.on_demand.get_state(active_ssh_processes=self.ssh_runner.active_process_count)

    def _publish_monitoring_state(self, state: dict[str, Any]) -> None:
        enriched = {**state, "activeSshProcesses": self.ssh_runner.active_process_count}
        self.store.set_monitoring_state(enriched)

    def set_viewer_count(self, count: int) -> None:
        self.on_demand.set_viewer_count(count)

    def _emit_plugin_status_outside_locks(self) -> None:
        if not self._stopping:
            self.event_bus.emit("plugin:status", self.get_plugin_statuses())

    def _on_monitoring_wake(self) -> bool:
        status_changed = self._sync_all_collectors(emit_status=False)
        with self._lock:
            prov_items = [(pid, entry["plugin"]) for pid, entry in self.providers.items() if entry["enabled"]]
        for pid, plugin in prov_items:
            if hasattr(plugin, "on_monitoring_active"):
                try:
                    plugin.on_monitoring_active(True, PluginContext(self, "providers", pid))
                except Exception:
                    pass
        self.store.record_event(
            level="info",
            source="core:monitoring",
            message=f"Active viewer online ({self.on_demand.active_viewers}); woke on-demand collectors",
        )
        return status_changed

    def _on_monitoring_standby(self) -> bool:
        status_changed = self._detach_all_collectors(emit_status=False)
        # Only stop persistent streams — NEVER abort in-flight one-shot `exec()` health checks / log tails!
        self.ssh_runner.stop_streams()
        with self._lock:
            prov_items = [(pid, entry["plugin"]) for pid, entry in self.providers.items() if entry["enabled"]]
        for pid, plugin in prov_items:
            if hasattr(plugin, "on_monitoring_active"):
                try:
                    plugin.on_monitoring_active(False, PluginContext(self, "providers", pid))
                except Exception:
                    pass
        self.store.record_event(
            level="info",
            source="core:monitoring",
            message="Zero active viewers; released all SSH collectors and entered standby",
        )
        return status_changed

    # ------------------------------------------------------------------
    # Plugin registration (5 categories + entry_points auto-discovery)
    # ------------------------------------------------------------------

    def _make_entry(self, kind: str, plugin: Any, *, enabled: bool) -> dict[str, Any]:
        return {
            "id": str(plugin.id),
            "kind": kind,
            "plugin": plugin,
            "enabled": bool(enabled),
            "status": "registered" if enabled else "disabled",
            "error": None,
            "startedAt": None,
        }

    def register_auth(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("auth", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.auth_plugins[plugin.id] = self._make_entry("auth", plugin, enabled=is_en)

    def register_scheduler(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("schedulers", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.schedulers[plugin.id] = self._make_entry("scheduler", plugin, enabled=is_en)

    def register_preemption(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("schedulers", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.preemption_hooks[plugin.id] = self._make_entry("preemption", plugin, enabled=is_en)

    def register_provider(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("providers", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.providers[plugin.id] = self._make_entry("provider", plugin, enabled=is_en)

    def register_collector(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("collectors", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.collectors[plugin.id] = self._make_entry("collector", plugin, enabled=is_en)

    def register_module(self, plugin: Any, *, enabled: bool | None = None) -> None:
        is_en = self.registry.is_enabled("modules", plugin.id, default=True) if enabled is None else enabled
        with self._lock:
            self.modules[plugin.id] = self._make_entry("module", plugin, enabled=is_en)

    def load_external_entry_points(self) -> int:
        """Discover and register third-party plugins installed via `rexp.plugins` entry points."""
        discovered, errors = self.registry.discover_entry_points()
        self._entry_point_errors = list(errors)
        count = 0
        kind_map = {
            "auth": self.register_auth,
            "scheduler": self.register_scheduler,
            "schedulers": self.register_scheduler,
            "preemption": self.register_preemption,
            "provider": self.register_provider,
            "providers": self.register_provider,
            "collector": self.register_collector,
            "collectors": self.register_collector,
            "module": self.register_module,
            "modules": self.register_module,
        }
        for item in discovered:
            fn = kind_map.get(item["kind"])
            if fn is None:
                self._entry_point_errors.append({"entryPoint": item["name"], "error": f"Unknown plugin kind: {item['kind']}"})
                continue
            try:
                fn(item["plugin"])
                count += 1
            except Exception as exc:
                self._entry_point_errors.append({"entryPoint": item["name"], "error": str(exc)})
        return count

    # ------------------------------------------------------------------
    # Lifecycle orchestration (I/O strictly outside self._lock)
    # ------------------------------------------------------------------

    def _resolve_active_auth(self, manifest: Mapping[str, Any]) -> None:
        """Select active AuthPlugin with strict fail-closed semantics and atomic auth snapshot."""
        desired_auth = str((manifest.get("auth") or {}).get("strategy") or "none").strip() or "none"
        fail_msg: str | None = None
        with self._lock:
            entry = self.auth_plugins.get(desired_auth)
            if entry is not None and entry["enabled"]:
                active_plugin = entry["plugin"]
                fail_reason = None
            else:
                active_plugin = None
                fail_reason = (
                    f"Configured auth strategy {desired_auth!r} is missing or disabled; "
                    "refusing fallback to anonymous access (fail-closed)."
                )
                fail_msg = fail_reason

            with self._auth_lock:
                self.active_auth_id = desired_auth
                self._auth_fail_closed_reason = fail_reason
                self._active_auth_plugin = active_plugin

            for aid, aentry in self.auth_plugins.items():
                if fail_reason is None and aid == desired_auth:
                    aentry["status"] = "active"
                    aentry["startedAt"] = aentry["startedAt"] or _now_ms()
                else:
                    aentry["status"] = "standby" if aentry["enabled"] else "disabled"

        if fail_msg is not None:
            self.store.record_event(level="error", source="core:auth", message=fail_msg)

    def _refresh_schedulers(self) -> None:
        with self._lock:
            sched_snapshot = [(sid, entry["plugin"], entry["enabled"]) for sid, entry in self.schedulers.items()]

        results: list[tuple[str, bool, bool, str | None]] = []
        for sid, plugin, enabled in sched_snapshot:
            if not enabled:
                results.append((sid, False, False, None))
                continue
            try:
                avail = bool(plugin.is_available())
                results.append((sid, True, avail, None))
            except Exception as exc:
                results.append((sid, True, False, str(exc)))

        with self._lock:
            chosen_id: str | None = None
            chosen_avail = False
            now = _now_ms()
            for sid, enabled, avail, err in results:
                entry = self.schedulers.get(sid)
                if not entry:
                    continue
                if not enabled:
                    entry["status"] = "disabled"
                    entry["error"] = None
                elif err is not None:
                    entry["status"] = "error"
                    entry["error"] = err
                else:
                    entry["status"] = "running" if avail else "unavailable"
                    entry["error"] = None
                    entry["startedAt"] = entry["startedAt"] or now
                    if chosen_id is None or (avail and not chosen_avail):
                        chosen_id = sid
                        chosen_avail = avail
            self.active_scheduler_id = chosen_id

    def start_all(self) -> None:
        manifest = self.registry.get_manifest()
        self._resolve_active_auth(manifest)
        self._refresh_schedulers()

        now = _now_ms()
        with self._lock:
            for entry in self.collectors.values():
                if entry["enabled"]:
                    entry["status"] = "running" if self.on_demand.monitoring_active else "standby"
                    entry["startedAt"] = now
                else:
                    entry["status"] = "disabled"
            for entry in self.modules.values():
                if entry["enabled"]:
                    entry["status"] = "running"
                    entry["startedAt"] = now
                else:
                    entry["status"] = "disabled"
            for entry in self.preemption_hooks.values():
                if entry["enabled"]:
                    entry["status"] = "running"
                    entry["startedAt"] = now
                else:
                    entry["status"] = "disabled"
            prov_snapshot = [(pid, entry["plugin"], entry["enabled"]) for pid, entry in self.providers.items()]

        for pid, plugin, enabled in prov_snapshot:
            if not enabled:
                with self._lock:
                    if pid in self.providers:
                        self.providers[pid]["status"] = "disabled"
                continue
            plock = self._get_provider_lock(pid)
            with plock:
                try:
                    ctx = PluginContext(self, "providers", pid)
                    plugin.start(ctx)
                    if hasattr(plugin, "on_monitoring_active"):
                        plugin.on_monitoring_active(self.on_demand.monitoring_active, ctx)
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "running"
                            self.providers[pid]["error"] = None
                            self.providers[pid]["startedAt"] = _now_ms()
                except Exception as exc:
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "error"
                            self.providers[pid]["error"] = str(exc)
                    self.store.record_event(
                        level="error",
                        source=f"provider:{pid}",
                        message=f"Provider start failed: {exc}",
                    )

        with self._lock:
            mod_snapshot = [(mid, entry["plugin"], entry["enabled"]) for mid, entry in self.modules.items()]

        for mid, plugin, enabled in mod_snapshot:
            if not enabled or not hasattr(plugin, "start"):
                continue
            try:
                plugin.start(PluginContext(self, "modules", mid))
            except Exception as exc:
                _LOG.warning("Module '%s' start hook failed on start_all: %s", mid, exc)
                self.store.record_event(
                    level="error",
                    source=f"module:{mid}",
                    message=f"Module start failed: {exc}",
                )

        with self._lock:
            self._started = True
            self._snapshot_plugin_config_digests_locked()
        if self.on_demand.monitoring_active:
            self._sync_all_collectors()
        self.event_bus.emit("plugin:status", self.get_plugin_statuses())

    @staticmethod
    def _config_digest(cfg: Mapping[str, Any]) -> str:
        try:
            raw = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
        except Exception:
            raw = repr(cfg)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _snapshot_plugin_config_digests_locked(self) -> None:
        for category, store_map in (
            ("schedulers", self.schedulers),
            ("providers", self.providers),
            ("collectors", self.collectors),
            ("modules", self.modules),
        ):
            for pid in store_map:
                cfg = self.registry.get_plugin_config(category, pid) or {}
                self._plugin_config_digests[(category, pid)] = self._config_digest(cfg)

    def reload_manifest(self) -> dict[str, Any]:
        """Hot-reload manifest and atomically synchronize auth, schedulers, monitoring, providers, collectors & modules."""
        modules_to_start: list[tuple[str, Any]] = []
        invalid_plugin_statuses: dict[str, Any] | None = None
        with self._reload_lock:
            if self._stopping:
                return self.registry.status()
            manifest_status = self.registry.reload()
            if not manifest_status.get("valid", True):
                invalid_plugin_statuses = self.get_plugin_statuses()
            else:
                plugin_statuses = self._apply_valid_manifest_reload_locked(modules_to_start)

        if invalid_plugin_statuses is not None:
            self.event_bus.emit("plugin:status", invalid_plugin_statuses)
            return manifest_status

        # Invoke re-enabled module start hooks and emit events strictly outside self._reload_lock
        for mid, plugin in modules_to_start:
            try:
                if hasattr(plugin, "start"):
                    plugin.start(PluginContext(self, "modules", mid))
            except Exception as exc:
                _LOG.warning("Module '%s' start hook failed on reload_manifest: %s", mid, exc)
        self.event_bus.emit("manifest:reloaded", manifest_status)
        self.event_bus.emit("plugin:status", plugin_statuses)
        return manifest_status

    def _apply_valid_manifest_reload_locked(self, modules_to_start: list[tuple[str, Any]]) -> dict[str, Any]:
        manifest = self.registry.get_manifest()

        # Atomically synchronize auth FIRST before any slow provider stop/start I/O!
        self._resolve_active_auth(manifest)

        providers_to_stop: list[tuple[str, Any]] = []
        providers_to_start: list[tuple[str, Any]] = []
        providers_to_refresh: list[tuple[str, Any]] = []
        schedulers_to_reconfigure: list[tuple[str, Any, dict[str, Any]]] = []
        modules_to_stop: list[tuple[str, Any]] = []

        with self._lock:
            started = self._started
            mon_active = self.on_demand.monitoring_active
            for category, store_map in (
                ("auth", self.auth_plugins),
                ("schedulers", self.schedulers),
                ("schedulers", self.preemption_hooks),
                ("providers", self.providers),
                ("collectors", self.collectors),
                ("modules", self.modules),
            ):
                for pid, entry in store_map.items():
                    was_enabled = entry["enabled"]
                    now_enabled = self.registry.is_enabled(category, pid, default=was_enabled)
                    entry["enabled"] = now_enabled
                    cur_cfg = self.registry.get_plugin_config(category, pid) or {}
                    new_digest = self._config_digest(cur_cfg)
                    old_digest = self._plugin_config_digests.get((category, pid))
                    cfg_changed = old_digest is not None and old_digest != new_digest
                    self._plugin_config_digests[(category, pid)] = new_digest
                    if category == "providers":
                        if was_enabled and not now_enabled:
                            providers_to_stop.append((pid, entry["plugin"]))
                            entry["status"] = "disabled"
                        elif not was_enabled and now_enabled and started:
                            providers_to_start.append((pid, entry["plugin"]))
                        elif was_enabled and now_enabled and started and cfg_changed:
                            providers_to_refresh.append((pid, entry["plugin"]))
                    elif category == "schedulers" and store_map is self.schedulers:
                        if not now_enabled:
                            entry["status"] = "disabled"
                        elif entry["status"] == "disabled":
                            entry["status"] = "running"
                        if now_enabled and hasattr(entry["plugin"], "reconfigure"):
                            schedulers_to_reconfigure.append((pid, entry["plugin"], cur_cfg))
                    elif category == "modules":
                        if was_enabled and not now_enabled:
                            modules_to_stop.append((pid, entry["plugin"]))
                            entry["status"] = "disabled"
                        elif not was_enabled and now_enabled:
                            entry["status"] = "running"
                            if started:
                                modules_to_start.append((pid, entry["plugin"]))
                        elif not now_enabled:
                            entry["status"] = "disabled"
                        elif entry["status"] == "disabled":
                            entry["status"] = "running"
                    elif category == "collectors":
                        if not now_enabled:
                            entry["status"] = "disabled"
                        elif entry["status"] == "disabled":
                            entry["status"] = "running" if mon_active else "standby"
                    else:
                        if not now_enabled:
                            entry["status"] = "disabled"
                        elif entry["status"] == "disabled":
                            entry["status"] = "running"

        # Execute module & provider stop/start/refresh strictly outside self._lock
        for _mid, plugin in modules_to_stop:
            try:
                if hasattr(plugin, "stop"):
                    plugin.stop()
            except Exception:
                pass

        for pid, plugin in providers_to_stop:
            with self._get_provider_lock(pid):
                try:
                    plugin.stop()
                except Exception:
                    pass

        for pid, plugin in providers_to_start:
            with self._get_provider_lock(pid):
                try:
                    ctx = PluginContext(self, "providers", pid)
                    plugin.start(ctx)
                    if hasattr(plugin, "on_monitoring_active"):
                        plugin.on_monitoring_active(self.on_demand.monitoring_active, ctx)
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "running"
                            self.providers[pid]["error"] = None
                            self.providers[pid]["startedAt"] = _now_ms()
                except Exception as exc:
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "error"
                            self.providers[pid]["error"] = str(exc)

        for pid, plugin in providers_to_refresh:
            with self._get_provider_lock(pid):
                try:
                    ctx = PluginContext(self, "providers", pid)
                    if hasattr(plugin, "refresh"):
                        plugin.refresh(ctx)
                    else:
                        plugin.stop()
                        plugin.start(ctx)
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "running"
                            self.providers[pid]["error"] = None
                except Exception as exc:
                    with self._lock:
                        if pid in self.providers:
                            self.providers[pid]["status"] = "error"
                            self.providers[pid]["error"] = str(exc)

        auth_strategy = str((manifest.get("auth") or {}).get("strategy") or "none").strip().lower()
        for _sid, sched_plugin, scfg in schedulers_to_reconfigure:
            try:
                sched_plugin.reconfigure(scfg, auth_strategy=auth_strategy)
            except TypeError:
                try:
                    sched_plugin.reconfigure(scfg)
                except Exception as exc:
                    _LOG.warning("Scheduler reconfigure failed: %s", exc)
            except Exception as exc:
                _LOG.warning("Scheduler reconfigure failed: %s", exc)

        # Re-verify auth after any enablement flip & refresh schedulers
        self._resolve_active_auth(manifest)
        self._refresh_schedulers()

        jobs_cfg = self.registry.get_plugin_config("modules", "jobs") or {}
        self.store.set_external_threshold(
            parse_external_threshold_policy(jobs_cfg),
            extract_external_threshold_overrides(jobs_cfg),
        )
        mon_mod_cfg = self.registry.get_plugin_config("modules", "monitor") or {}
        self.store.set_zone_labels(mon_mod_cfg.get("zoneLabels") or manifest.get("zoneLabels"))
        if hasattr(self.store, "set_monitor_thresholds"):
            try:
                stall_min = mon_mod_cfg.get("stallThresholdMinutes")
                self.store.set_monitor_thresholds(
                    stall_threshold_ms=int(float(stall_min) * 60 * 1000) if stall_min is not None else None,
                    idle_util_threshold=mon_mod_cfg.get("idleUtilThreshold"),
                    idle_mem_mib_threshold=mon_mod_cfg.get("idleMemMiBThreshold"),
                )
            except (TypeError, ValueError):
                pass

        # Refresh monitoring mode & grace unless explicitly pinned via CLI flags
        mon_cfg = manifest.get("monitoring") if isinstance(manifest.get("monitoring"), Mapping) else {}
        new_mode = self._explicit_monitoring_mode or (str(mon_cfg.get("mode")) if mon_cfg.get("mode") else None)
        new_grace = self._explicit_standby_grace_s
        if new_grace is None:
            if mon_cfg.get("standbyGraceMs") is not None:
                try:
                    new_grace = max(0.0, float(mon_cfg["standbyGraceMs"]) / 1000.0)
                except (TypeError, ValueError):
                    new_grace = None
            elif mon_cfg.get("standbyGraceSeconds") is not None:
                try:
                    new_grace = max(0.0, float(mon_cfg["standbyGraceSeconds"]))
                except (TypeError, ValueError):
                    new_grace = None
        self.on_demand.configure(mode=new_mode, standby_grace_s=new_grace, emit_status_change=False)

        hook = self._on_manifest_reloaded_hook
        if callable(hook):
            try:
                hook(manifest)
            except Exception as exc:
                _LOG.warning("Kernel manifest reload hook failed: %s", exc)

        self._sync_all_collectors(emit_status=False)
        return self.get_plugin_statuses()

    def reload_provider(self, provider_id: str) -> dict[str, Any]:
        with self._lock:
            if self._stopping:
                return self.get_plugin_statuses()
            entry = self.providers.get(provider_id)
            if not entry:
                raise RouteError(404, f"Provider not found: {provider_id}")
            if not entry["enabled"]:
                raise RouteError(400, f"Provider is disabled: {provider_id}")
            plugin = entry["plugin"]

        with self._get_provider_lock(provider_id):
            try:
                ctx = PluginContext(self, "providers", provider_id)
                if hasattr(plugin, "refresh"):
                    plugin.refresh(ctx)
                else:
                    plugin.stop()
                    plugin.start(ctx)
                with self._lock:
                    if provider_id in self.providers:
                        self.providers[provider_id]["status"] = "running"
                        self.providers[provider_id]["error"] = None
            except Exception as exc:
                with self._lock:
                    if provider_id in self.providers:
                        self.providers[provider_id]["status"] = "error"
                        self.providers[provider_id]["error"] = str(exc)
                raise RouteError(500, f"Failed to reload provider {provider_id}: {exc}") from exc

        self._sync_all_collectors()
        self.event_bus.emit("plugin:status", self.get_plugin_statuses())
        return self.get_plugin_statuses()

    def mount_module_routes(self, router: Router) -> None:
        """Mount all registered modules behind live enabled-state checks so reload dynamically gates routes."""
        with self._lock:
            mod_items = [(mid, entry["plugin"]) for mid, entry in self.modules.items()]
        for mid, plugin in mod_items:
            scoped_router = _ScopedModuleRouter(router, lambda m=mid: self.is_module_enabled(m))
            try:
                plugin.register_routes(scoped_router, PluginContext(self, "modules", mid))
            except Exception as exc:
                with self._lock:
                    if mid in self.modules:
                        self.modules[mid]["status"] = "error"
                        self.modules[mid]["error"] = str(exc)
                self.store.record_event(
                    level="error",
                    source=f"module:{mid}",
                    message=f"Route registration failed: {exc}",
                )

    @property
    def is_auth_fail_closed(self) -> bool:
        with self._auth_lock:
            return self._auth_fail_closed_reason is not None

    def get_auth_snapshot(self) -> tuple[str, bool, Any]:
        """Atomically return `(active_auth_id_lower, is_fail_closed, active_auth_plugin)` under `_auth_lock`."""
        with self._auth_lock:
            return (
                str(self.active_auth_id or "none").strip().lower(),
                self._auth_fail_closed_reason is not None,
                self._active_auth_plugin,
            )

    def authenticate(
        self,
        headers: Mapping[str, str],
        *,
        remote_addr: str | None = None,
    ) -> AuthContext | None:
        """Authenticate a request using the atomic auth snapshot (never blocked by plugin I/O)."""
        with self._auth_lock:
            if self._auth_fail_closed_reason is not None:
                return None
            plugin = self._active_auth_plugin
            if plugin is None:
                return None
        try:
            return _call_auth_plugin(plugin, headers, remote_addr)
        except Exception:
            return None

    def get_active_scheduler(self) -> Any:
        with self._lock:
            if self.active_scheduler_id and self.active_scheduler_id in self.schedulers:
                entry = self.schedulers[self.active_scheduler_id]
                if entry["enabled"]:
                    return entry["plugin"]
            for entry in self.schedulers.values():
                if entry["enabled"]:
                    return entry["plugin"]
            return None

    def get_active_preemption(self) -> Any:
        with self._lock:
            for entry in self.preemption_hooks.values():
                if entry["enabled"]:
                    return entry["plugin"]
            return None

    # ------------------------------------------------------------------
    # Collector attachment (zero-agent & on-demand, lock-free I/O)
    # ------------------------------------------------------------------

    @staticmethod
    def _node_ssh_signature(node: Mapping[str, Any]) -> str:
        ssh_obj = node.get("ssh") if isinstance(node.get("ssh"), Mapping) else {}
        parts = {
            "host": ssh_obj.get("host"),
            "port": ssh_obj.get("port"),
            "user": ssh_obj.get("user"),
            "alias": ssh_obj.get("alias"),
            "keyFile": ssh_obj.get("keyFile"),
            "configFile": ssh_obj.get("configFile"),
            "jumpHost": ssh_obj.get("jumpHost"),
            "local": bool(node.get("local") or ssh_obj.get("local")),
            "os": node.get("os"),
            "accelerator": node.get("accelerator"),
            "excludedGpus": node.get("excludedGpus"),
        }
        return json.dumps(parts, sort_keys=True, default=str)

    def upsert_node_and_sync(self, raw_node: Mapping[str, Any]) -> dict[str, Any]:
        node = self.store.upsert_node(raw_node)
        with self._lock:
            if self._stopping:
                return node
            node_id = node["id"]
            new_sig = self._node_ssh_signature(node)
            old_sig = self._node_ssh_sigs.get(node_id)
            self._node_ssh_sigs[node_id] = new_sig
            ssh_changed = old_sig is not None and old_sig != new_sig
        if ssh_changed:
            self._detach_collectors_for_node(node_id)
        if self.on_demand.monitoring_active and not self._stopping:
            self._sync_collectors_for_node(node)
        return node

    def remove_node_and_detach(self, node_id: str) -> None:
        self._detach_collectors_for_node(node_id)
        with self._lock:
            self._node_ssh_sigs.pop(node_id, None)
        self.store.remove_node(node_id)

    def _sync_collectors_for_node(self, node: dict[str, Any]) -> None:
        node_id = node["id"]
        if self._stopping or not self.on_demand.monitoring_active:
            return
        with self._lock:
            col_snapshot = [(cid, entry["plugin"], entry["enabled"]) for cid, entry in self.collectors.items()]

        for cid, plugin, enabled in col_snapshot:
            key = f"{node_id}:{cid}"
            should_run = enabled and node.get("status") == "running" and bool(plugin.supports(node))
            with self._lock:
                existing = self._collector_handles.get(key)
            if should_run and existing is None:
                try:
                    handle = plugin.attach(node, PluginContext(self, "collectors", cid))
                except Exception as exc:
                    with self._lock:
                        if cid in self.collectors:
                            self.collectors[cid]["error"] = str(exc)
                    self.store.record_event(
                        level="error",
                        source=f"collector:{cid}",
                        node_id=node_id,
                        message=f"Collector attach failed: {exc}",
                    )
                    continue
                if handle is not None:
                    # Re-check monitoring_active, node existence, collector enabled & race with concurrent attach
                    stale_handle = None
                    with self._lock:
                        col_entry = self.collectors.get(cid)
                        still_valid = (
                            not self._stopping
                            and self.on_demand.monitoring_active
                            and col_entry is not None
                            and col_entry.get("enabled")
                            and key not in self._collector_handles
                            and self.store.get_node(node_id) is not None
                        )
                        if not still_valid:
                            stale_handle = handle
                        else:
                            self._collector_handles[key] = handle
                    if stale_handle is not None:
                        try:
                            stale_handle.stop()
                        except Exception:
                            pass
            elif not should_run and existing is not None:
                with self._lock:
                    removed = self._collector_handles.pop(key, None)
                if removed is not None:
                    try:
                        removed.stop()
                    except Exception:
                        pass

    def _read_store_node_channels(self, node_id: str) -> dict[str, dict[str, Any]]:
        store_lock = getattr(self.store, "_lock", None)
        store_runtime = getattr(self.store, "runtime", None)
        if store_lock is not None and isinstance(store_runtime, Mapping):
            with store_lock:
                rt = store_runtime.get(node_id)
                if isinstance(rt, Mapping) and isinstance(rt.get("channels"), Mapping):
                    return {
                        str(k): dict(v)
                        for k, v in rt["channels"].items()
                        if isinstance(v, Mapping)
                    }
        return {}

    def _transition_node_channels_to_idle_if_active(
        self,
        node_id: str,
        *,
        channels: tuple[str, ...] = ("gpu", "cpu"),
    ) -> None:
        channels_snapshot = self._read_store_node_channels(node_id)
        for ch in channels:
            cur_state = str((channels_snapshot.get(ch) or {}).get("state") or "").strip().lower()
            if cur_state in ("connected", "connecting"):
                self.store.set_channel_status(node_id, ch, {"state": "idle", "error": "", "at": _now_ms()})

    def _read_store_node_gpu_state(self, node_id: str) -> tuple[str, int, bool]:
        store_lock = getattr(self.store, "_lock", None)
        store_runtime = getattr(self.store, "runtime", None)
        if store_lock is not None and isinstance(store_runtime, Mapping):
            with store_lock:
                rt = store_runtime.get(node_id)
                if isinstance(rt, Mapping):
                    gpu_ch = (rt.get("channels") or {}).get("gpu") if isinstance(rt.get("channels"), Mapping) else None
                    ch_state = str((gpu_ch or {}).get("state") or "").strip().lower() if isinstance(gpu_ch, Mapping) else ""
                    gpu_ts = int(rt.get("gpuUpdatedAt") or 0)
                    has_gpus = bool(rt.get("gpus"))
                    return ch_state, gpu_ts, has_gpus
        return "", 0, False

    def refresh_standby_telemetry(
        self,
        *,
        timeout_s: float = 3.0,
        cooldown_s: float = 15.0,
    ) -> bool:
        """Bounded, coalesced one-shot GPU telemetry refresh for running nodes lacking fresh standby cache.

        Runs temporary GPU collector probes strictly outside `_reload_lock` and `on_demand._callback_lock`,
        detaches all temporary handles before returning, and never leaves monitoring permanently active or
        overwrites `error`/`disconnected` channel states.
        """
        bounded_timeout = max(0.1, min(30.0, float(timeout_s)))
        bounded_cooldown = max(0.0, float(cooldown_s))

        with self._standby_refresh_lock:
            if self._stopping or self.on_demand.monitoring_active:
                return False
            existing_ev = self._standby_refresh_inflight
            if existing_ev is not None:
                wait_ev = existing_ev
                is_leader = False
            else:
                now_mono = time.monotonic()
                if (
                    bounded_cooldown > 0.0
                    and self._standby_refresh_last_mono > 0.0
                    and (now_mono - self._standby_refresh_last_mono) < bounded_cooldown
                ):
                    return False
                wait_ev = threading.Event()
                self._standby_refresh_inflight = wait_ev
                is_leader = True

        if not is_leader:
            wait_ev.wait(timeout=bounded_timeout)
            return bool(self._standby_refresh_last_ok)

        refreshed = False
        temp_handles: list[Any] = []
        poll_threads: list[threading.Thread] = []
        target_baselines: dict[str, tuple[int, bool]] = {}
        try:
            snap = self.store.build_snapshot()
            snap_ts = snap.get("ts")
            with self._lock:
                gpu_collectors = [
                    (cid, entry["plugin"])
                    for cid, entry in self.collectors.items()
                    if entry["enabled"] and str(getattr(entry["plugin"], "channel", "gpu") or "gpu").strip().lower() == "gpu"
                ]
            if not gpu_collectors:
                return False

            targets: list[tuple[dict[str, Any], str, Any, int, bool]] = []
            for sn in snap.get("nodes") or []:
                if not isinstance(sn, Mapping):
                    continue
                if str(sn.get("status") or "").strip().lower() != "running" or sn.get("noGpu"):
                    continue
                channels = sn.get("channels")
                if isinstance(channels, Mapping):
                    gpu_ch = channels.get("gpu")
                    if isinstance(gpu_ch, Mapping):
                        gpu_state = str(gpu_ch.get("state") or "").strip().lower()
                        if gpu_state in ("error", "disconnected", "disabled"):
                            continue
                ev = evaluate_node_free_vram(
                    sn,
                    min_free_mib=0.0,
                    allow_standby_cache=True,
                    now_ms=snap_ts,
                )
                if ev["telemetryAvailable"]:
                    continue
                nid = str(sn.get("id") or "")
                if not nid:
                    continue
                desc = self.store.get_node(nid)
                if not desc:
                    continue
                for cid, plugin in gpu_collectors:
                    try:
                        if bool(plugin.supports(desc)):
                            targets.append((desc, cid, plugin, int(sn.get("gpuUpdatedAt") or 0), bool(sn.get("gpus"))))
                            break
                    except Exception:
                        continue

            if not targets:
                return False

            for desc, cid, plugin, prev_ts, prev_has_gpus in targets:
                if self._stopping or self.on_demand.monitoring_active:
                    break
                nid = str(desc["id"])
                target_baselines[nid] = (prev_ts, prev_has_gpus)
                ctx = PluginContext(self, "collectors", cid)
                if callable(getattr(plugin, "poll_once", None)):
                    def _run_poll_once(
                        _plugin: Any = plugin,
                        _desc: dict[str, Any] = desc,
                        _ctx: Any = ctx,
                        _nid: str = nid,
                    ) -> None:
                        try:
                            _plugin.poll_once(_desc, _ctx, timeout_s=min(bounded_timeout, 10.0))
                        except Exception:
                            pass
                        finally:
                            if not self.on_demand.monitoring_active:
                                self._transition_node_channels_to_idle_if_active(_nid, channels=("gpu",))

                    t = threading.Thread(
                        target=_run_poll_once,
                        name=f"rexp-standby-refresh-{nid}",
                        daemon=True,
                    )
                    t.start()
                    poll_threads.append(t)
                else:
                    try:
                        handle = plugin.attach(desc, ctx)
                        if handle is not None:
                            temp_handles.append(handle)
                    except Exception:
                        continue

            deadline = time.monotonic() + bounded_timeout
            while time.monotonic() < deadline:
                if self._stopping or self.on_demand.monitoring_active:
                    break
                all_settled = True
                for nid, (prev_ts, prev_has_gpus) in target_baselines.items():
                    ch_state, cur_ts, cur_has_gpus = self._read_store_node_gpu_state(nid)
                    if ch_state in ("error", "disconnected", "disabled"):
                        continue
                    if cur_has_gpus and cur_ts > 0 and (cur_ts > prev_ts or not prev_has_gpus):
                        continue
                    all_settled = False
                    break
                if all_settled:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.05, remaining))

            for nid, (prev_ts, prev_has_gpus) in target_baselines.items():
                ch_state, cur_ts, cur_has_gpus = self._read_store_node_gpu_state(nid)
                if ch_state not in ("error", "disconnected", "disabled") and cur_has_gpus and cur_ts > 0 and (
                    cur_ts > prev_ts or not prev_has_gpus
                ):
                    refreshed = True
                    break
            return refreshed
        finally:
            for handle in temp_handles:
                try:
                    handle.stop()
                except Exception:
                    pass
            for t in poll_threads:
                if t.is_alive():
                    t.join(timeout=0.05)
            if not self.on_demand.monitoring_active:
                for nid in target_baselines:
                    self._transition_node_channels_to_idle_if_active(nid, channels=("gpu",))
            with self._standby_refresh_lock:
                self._standby_refresh_last_mono = time.monotonic()
                self._standby_refresh_last_ok = refreshed
                self._standby_refresh_inflight = None
                wait_ev.set()

    def _sync_all_collectors(self, *, emit_status: bool = False) -> bool:
        if not self.on_demand.monitoring_active:
            return self._detach_all_collectors(emit_status=emit_status)
        status_changed = False
        with self._lock:
            for entry in self.collectors.values():
                if entry["enabled"] and entry["status"] != "running":
                    entry["status"] = "running"
                    status_changed = True
        for node in self.store.list_nodes():
            self._sync_collectors_for_node(node)
        self._publish_monitoring_state(self.get_monitoring_state())
        if emit_status and status_changed and not self._stopping:
            self.event_bus.emit("plugin:status", self.get_plugin_statuses())
        return status_changed

    def _detach_collectors_for_node(self, node_id: str) -> None:
        prefix = f"{node_id}:"
        to_stop: list[Any] = []
        with self._lock:
            for key in [k for k in self._collector_handles if k.startswith(prefix)]:
                handle = self._collector_handles.pop(key, None)
                if handle is not None:
                    to_stop.append(handle)
        for handle in to_stop:
            try:
                handle.stop()
            except Exception:
                pass

    def _detach_all_collectors(self, *, emit_status: bool = False) -> bool:
        to_stop: list[Any] = []
        status_changed = False
        with self._lock:
            for key in list(self._collector_handles.keys()):
                handle = self._collector_handles.pop(key, None)
                if handle is not None:
                    to_stop.append(handle)
            for entry in self.collectors.values():
                if entry["enabled"] and entry["status"] == "running":
                    entry["status"] = "standby"
                    status_changed = True
        for handle in to_stop:
            try:
                handle.stop()
            except Exception:
                pass
        for node in self.store.list_nodes():
            node_id = node["id"]
            if node.get("ssh"):
                self._transition_node_channels_to_idle_if_active(node_id, channels=("gpu", "cpu"))
        if emit_status and status_changed and not self._stopping:
            self.event_bus.emit("plugin:status", self.get_plugin_statuses())
        return status_changed

    # ------------------------------------------------------------------
    # Introspection & Shutdown
    # ------------------------------------------------------------------

    def get_plugin_statuses(self) -> dict[str, Any]:
        def _serialize(mapping: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for entry in mapping.values():
                p = entry["plugin"]
                caps = normalize_capabilities(getattr(p, "capabilities", None))
                out.append(
                    {
                        "id": entry["id"],
                        "kind": entry["kind"],
                        "name": str(getattr(p, "name", entry["id"])),
                        "version": str(getattr(p, "version", "0.1.0")),
                        "description": str(getattr(p, "description", "")),
                        "enabled": bool(entry["enabled"]),
                        "status": str(entry["status"]),
                        "error": entry["error"],
                        "startedAt": entry["startedAt"],
                        "capabilities": caps,
                    }
                )
            return out

        with self._lock:
            return {
                "auth": _serialize(self.auth_plugins),
                "schedulers": _serialize(self.schedulers),
                "preemption_hooks": _serialize(self.preemption_hooks),
                "providers": _serialize(self.providers),
                "collectors": _serialize(self.collectors),
                "modules": _serialize(self.modules),
                "manifest": self.registry.status(),
                "authFailClosed": self._auth_fail_closed_reason,
                "entryPointErrors": list(self._entry_point_errors),
            }

    def set_enabled(self, category: str, plugin_id: str, enabled: bool) -> bool:
        """Toggle a registered plugin's enabled state and invoke lifecycle `.stop()` outside `self._lock`."""
        with self._reload_lock:
            if self._stopping:
                return False
            target_enabled, manifest_payload, plugin_statuses = self._set_enabled_locked(
                category, plugin_id, enabled
            )
        if manifest_payload is not None:
            self.event_bus.emit("manifest:reloaded", manifest_payload)
        self.event_bus.emit("plugin:status", plugin_statuses)
        return target_enabled

    def _set_enabled_locked(
        self,
        category: str,
        plugin_id: str,
        enabled: bool,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
        cat = str(category or "").strip().lower()
        pid = str(plugin_id or "").strip()
        target_enabled = bool(enabled)

        module_to_stop: Any = None
        module_to_start: tuple[str, Any] | None = None
        provider_to_stop: tuple[str, Any] | None = None
        provider_to_start: tuple[str, Any] | None = None
        sync_collectors = False
        refresh_schedulers = False
        resolve_auth = False

        with self._lock:
            if cat == "auth":
                store_map = self.auth_plugins
            elif cat == "schedulers":
                store_map = self.schedulers if pid in self.schedulers else self.preemption_hooks
            elif cat == "providers":
                store_map = self.providers
            elif cat == "collectors":
                store_map = self.collectors
            elif cat == "modules":
                store_map = self.modules
            else:
                raise KeyError(f"Unknown plugin category: {category!r}")

            entry = store_map.get(pid)
            if entry is None:
                raise KeyError(f"Plugin not found: {category}/{plugin_id}")

            was_enabled = bool(entry["enabled"])
            entry["enabled"] = target_enabled

            if cat == "modules":
                if not target_enabled:
                    entry["status"] = "disabled"
                    module_to_stop = entry["plugin"]
                else:
                    if entry["status"] == "disabled":
                        entry["status"] = "running"
                    if not was_enabled and self._started:
                        module_to_start = (pid, entry["plugin"])
            elif cat == "providers":
                if was_enabled and not target_enabled:
                    entry["status"] = "disabled"
                    provider_to_stop = (pid, entry["plugin"])
                elif not was_enabled and target_enabled and self._started:
                    provider_to_start = (pid, entry["plugin"])
                elif not target_enabled:
                    entry["status"] = "disabled"
            elif cat == "collectors":
                if not target_enabled:
                    entry["status"] = "disabled"
                elif entry["status"] == "disabled":
                    entry["status"] = "running" if self.on_demand.monitoring_active else "standby"
                sync_collectors = True
            elif cat == "schedulers":
                if not target_enabled:
                    entry["status"] = "disabled"
                elif entry["status"] == "disabled":
                    entry["status"] = "running"
                refresh_schedulers = True
            else:
                entry["status"] = "standby" if target_enabled else "disabled"
                resolve_auth = True

        # Execute lifecycle hooks strictly outside self._lock
        if module_to_stop is not None and hasattr(module_to_stop, "stop"):
            try:
                module_to_stop.stop()
            except Exception:
                pass
        if module_to_start is not None:
            m_id, m_plugin = module_to_start
            if hasattr(m_plugin, "start"):
                try:
                    m_plugin.start(PluginContext(self, "modules", m_id))
                except Exception as exc:
                    _LOG.warning("Module '%s' start hook failed on set_enabled: %s", m_id, exc)
        if provider_to_stop is not None:
            p_id, plugin = provider_to_stop
            with self._get_provider_lock(p_id):
                try:
                    if hasattr(plugin, "stop"):
                        plugin.stop()
                except Exception:
                    pass
        if provider_to_start is not None:
            p_id, plugin = provider_to_start
            with self._get_provider_lock(p_id):
                try:
                    ctx = PluginContext(self, "providers", p_id)
                    plugin.start(ctx)
                    if hasattr(plugin, "on_monitoring_active"):
                        plugin.on_monitoring_active(self.on_demand.monitoring_active, ctx)
                    with self._lock:
                        if p_id in self.providers:
                            self.providers[p_id]["status"] = "running"
                            self.providers[p_id]["error"] = None
                            self.providers[p_id]["startedAt"] = _now_ms()
                except Exception as exc:
                    with self._lock:
                        if p_id in self.providers:
                            self.providers[p_id]["status"] = "error"
                            self.providers[p_id]["error"] = str(exc)
        if sync_collectors:
            self._sync_all_collectors(emit_status=False)
        if refresh_schedulers:
            self._refresh_schedulers()
        if resolve_auth:
            self._resolve_active_auth(self.registry.get_manifest())
        manifest_payload: dict[str, Any] | None = None
        if cat == "modules":
            manifest_payload = {
                "source": "set_enabled",
                "category": cat,
                "pluginId": pid,
                "enabled": target_enabled,
            }
        return target_enabled, manifest_payload, self.get_plugin_statuses()

    def stop_all(self) -> None:
        """Stop Hub plugins in strict producer-before-consumer order with a `_stopping` barrier."""
        with self._lock:
            self._stopping = True
        with self._reload_lock:
            # 1. Permanently disable on-demand callbacks and wait for any active wake/standby callback
            self.on_demand.shutdown()
            with self._lock:
                preemption_list = [(hid, entry["plugin"]) for hid, entry in self.preemption_hooks.items()]
                schedulers_list = [(sid, entry["plugin"]) for sid, entry in self.schedulers.items()]
                modules_list = [(mid, entry["plugin"]) for mid, entry in self.modules.items()]
                providers_list = [(pid, entry["plugin"]) for pid, entry in self.providers.items()]
                self._started = False
            stopped_ids: set[int] = set()
            # 2. Stop producers (providers & modules/schedulers/preemption) FIRST so no new nodes/collectors spawn
            for pid, plugin in providers_list:
                if id(plugin) in stopped_ids:
                    continue
                stopped_ids.add(id(plugin))
                with self._get_provider_lock(pid):
                    try:
                        if hasattr(plugin, "stop"):
                            plugin.stop()
                    except Exception:
                        pass
            for _group_id, plugin in (*preemption_list, *schedulers_list, *modules_list):
                if id(plugin) in stopped_ids:
                    continue
                stopped_ids.add(id(plugin))
                try:
                    if hasattr(plugin, "stop"):
                        plugin.stop()
                except Exception:
                    pass
            # 3. Detach all collectors & stop SSH subprocesses AFTER all producers have stopped
            self._detach_all_collectors()
            self.ssh_runner.stop_all()
            with self._lock:
                owned_hub_store = self._hub_store if self._owns_hub_store else None
                if self._owns_hub_store:
                    self._hub_store = None
                    self._owns_hub_store = False
            if owned_hub_store is not None:
                try:
                    owned_hub_store.close()
                except Exception:
                    pass
