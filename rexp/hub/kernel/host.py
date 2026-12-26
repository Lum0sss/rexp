"""Open Micro-Kernel PluginHost, OnDemandController, and lightweight HTTP Router.

Orchestrates 5 plugin protocols (`auth`, `schedulers`, `providers`, `collectors`, `modules`)
with per-plugin fault isolation, zero-viewer on-demand standby, declarative YAML manifest
overrides, and `importlib.metadata.entry_points(group="rexp.plugins")` auto-discovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Mapping

from rexp.hub.kernel.contracts import AuthContext, normalize_capabilities
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore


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


class Router:
    """Minimal parameter-matching HTTP router (`:param` segments)."""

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

    def add(self, method: str, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._routes.append(_RouteEntry(method.upper(), pattern, self._compile(pattern), handler))

    def get(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.add("GET", pattern, handler)

    def post(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.add("POST", pattern, handler)

    def put(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.add("PUT", pattern, handler)

    def delete(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.add("DELETE", pattern, handler)

    def patch(self, pattern: str, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.add("PATCH", pattern, handler)

    def match(self, method: str, pathname: str) -> tuple[Callable[[dict[str, Any]], Any], dict[str, str]] | None:
        clean = "/" + pathname.strip("/") if pathname.strip("/") else "/"
        m_upper = method.upper()
        for entry in self._routes:
            if entry.method != m_upper:
                continue
            m = entry.regex.match(clean)
            if m:
                return entry.handler, m.groupdict()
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


class OnDemandController:
    """Zero-viewer standby controller (`on-demand` | `always`).

    When `mode == "on-demand"`:
    - 0 viewers -> after `standby_grace_s`, calls `on_standby()` to release ALL SSH collectors.
    - >=1 viewer connects -> immediately cancels grace timer and calls `on_wake()`.
    """

    def __init__(
        self,
        *,
        mode: str = "on-demand",
        standby_grace_s: float = 15.0,
        on_wake: Callable[[], None],
        on_standby: Callable[[], None],
        on_state_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._callback_lock = threading.Lock()
        self.mode = "always" if mode == "always" else "on-demand"
        self.standby_grace_s = max(0.0, float(standby_grace_s))
        self._on_wake = on_wake
        self._on_standby = on_standby
        self._on_state_change = on_state_change

        self.active_viewers = 0
        self.monitoring_active = self.mode == "always"
        self._applied_active = self.monitoring_active
        self.standby_at_ms: int | None = None
        self._timer: threading.Timer | None = None

    def _apply_desired_state(self) -> None:
        """Serialize wake/standby callbacks so concurrent transitions never execute out of order."""
        with self._callback_lock:
            while True:
                with self._lock:
                    desired = self.monitoring_active
                    if desired == self._applied_active:
                        return
                    self._applied_active = desired
                if desired:
                    self._on_wake()
                else:
                    self._on_standby()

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

    def set_viewer_count(self, count: int) -> None:
        next_count = max(0, int(count))
        transition_needed = False

        with self._lock:
            prev = self.active_viewers
            self.active_viewers = next_count

            if self.mode == "always":
                changed = prev != next_count
                state = self.get_state() if changed else None
            elif next_count > 0:
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
                self.standby_at_ms = None
                if not self.monitoring_active:
                    self.monitoring_active = True
                    transition_needed = True
                state = self.get_state()
            else:
                if not self.monitoring_active:
                    state = self.get_state() if prev != next_count else None
                else:
                    if self._timer is not None:
                        self._timer.cancel()
                        self._timer = None
                    if self.standby_grace_s <= 0:
                        self.monitoring_active = False
                        self.standby_at_ms = None
                        transition_needed = True
                        state = self.get_state()
                    else:
                        self.standby_at_ms = _now_ms() + int(round(self.standby_grace_s * 1000))
                        timer = threading.Timer(self.standby_grace_s, self._timer_enter_standby)
                        timer.daemon = True
                        self._timer = timer
                        timer.start()
                        state = self.get_state()

        if transition_needed:
            self._apply_desired_state()
        if state is not None and self._on_state_change:
            self._on_state_change(state)

    def _timer_enter_standby(self) -> None:
        transition_needed = False
        with self._lock:
            self._timer = None
            if self.active_viewers == 0 and self.monitoring_active and self.mode == "on-demand":
                self.monitoring_active = False
                self.standby_at_ms = None
                transition_needed = True
                state = self.get_state()
            else:
                state = None
        if transition_needed:
            self._apply_desired_state()
        if state is not None and self._on_state_change:
            self._on_state_change(state)

    def cancel_timers(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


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

    def get_provider(self, provider_id: str) -> Any:
        entry = self.host.providers.get(provider_id)
        return entry["plugin"] if entry and entry["enabled"] else None

    def get_collector(self, collector_id: str) -> Any:
        entry = self.host.collectors.get(collector_id)
        return entry["plugin"] if entry and entry["enabled"] else None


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
    ) -> None:
        self._lock = threading.RLock()
        self.registry = registry
        self.event_bus = event_bus
        self.store = store
        self.ssh_runner = ssh_runner

        self.auth_plugins: dict[str, dict[str, Any]] = {}
        self.schedulers: dict[str, dict[str, Any]] = {}
        self.providers: dict[str, dict[str, Any]] = {}
        self.collectors: dict[str, dict[str, Any]] = {}
        self.modules: dict[str, dict[str, Any]] = {}

        self.active_auth_id: str = "none"
        self._auth_fail_closed_reason: str | None = None
        self.active_scheduler_id: str | None = None
        self._collector_handles: dict[str, Any] = {}
        self._entry_point_errors: list[dict[str, Any]] = []
        self._started = False

        manifest = registry.get_manifest()
        mon_cfg = manifest.get("monitoring") or {}
        eff_mode = monitoring_mode or str(mon_cfg.get("mode") or "on-demand")
        eff_grace = (
            standby_grace_s
            if standby_grace_s is not None
            else float(mon_cfg.get("standbyGraceSeconds", 15.0))
        )

        self.on_demand = OnDemandController(
            mode=eff_mode,
            standby_grace_s=eff_grace,
            on_wake=self._on_monitoring_wake,
            on_standby=self._on_monitoring_standby,
            on_state_change=self._publish_monitoring_state,
        )
        self._publish_monitoring_state(self.get_monitoring_state())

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

    def _on_monitoring_wake(self) -> None:
        self._sync_all_collectors()
        for pid, entry in list(self.providers.items()):
            if entry["enabled"] and hasattr(entry["plugin"], "on_monitoring_active"):
                try:
                    entry["plugin"].on_monitoring_active(True, PluginContext(self, "providers", pid))
                except Exception:
                    pass
        self.store.record_event(
            level="info",
            source="core:monitoring",
            message=f"Active viewer online ({self.on_demand.active_viewers}); woke on-demand collectors",
        )

    def _on_monitoring_standby(self) -> None:
        self._detach_all_collectors()
        self.ssh_runner.stop_all()
        for pid, entry in list(self.providers.items()):
            if entry["enabled"] and hasattr(entry["plugin"], "on_monitoring_active"):
                try:
                    entry["plugin"].on_monitoring_active(False, PluginContext(self, "providers", pid))
                except Exception:
                    pass
        self.store.record_event(
            level="info",
            source="core:monitoring",
            message="Zero active viewers; released all SSH collectors and entered standby",
        )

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
    # Lifecycle orchestration
    # ------------------------------------------------------------------

    def _resolve_active_auth_locked(self, manifest: Mapping[str, Any]) -> None:
        """Select active AuthPlugin with strict fail-closed semantics for non-`none` strategies."""
        desired_auth = str((manifest.get("auth") or {}).get("strategy") or "none").strip() or "none"
        entry = self.auth_plugins.get(desired_auth)
        if entry is not None and entry["enabled"]:
            self.active_auth_id = desired_auth
            self._auth_fail_closed_reason = None
        else:
            # FAIL CLOSED: NEVER silently fall back to `none` anonymous admin when a configured auth
            # strategy is missing or disabled!
            self.active_auth_id = desired_auth
            self._auth_fail_closed_reason = (
                f"Configured auth strategy {desired_auth!r} is missing or disabled; "
                "refusing fallback to anonymous access (fail-closed)."
            )
            self.store.record_event(
                level="error",
                source="core:auth",
                message=self._auth_fail_closed_reason,
            )

        for aid, aentry in self.auth_plugins.items():
            if self._auth_fail_closed_reason is None and aid == self.active_auth_id:
                aentry["status"] = "active"
                aentry["startedAt"] = aentry["startedAt"] or _now_ms()
            else:
                aentry["status"] = "standby" if aentry["enabled"] else "disabled"

    def start_all(self) -> None:
        manifest = self.registry.get_manifest()
        with self._lock:
            self._resolve_active_auth_locked(manifest)

            # Activate first enabled scheduler (preferring available ones)
            self.active_scheduler_id = None
            for sid, entry in self.schedulers.items():
                if not entry["enabled"]:
                    entry["status"] = "disabled"
                    continue
                try:
                    avail = bool(entry["plugin"].is_available())
                    entry["status"] = "running" if avail else "unavailable"
                    entry["startedAt"] = _now_ms()
                    if self.active_scheduler_id is None or (avail and not self.schedulers[self.active_scheduler_id]["plugin"].is_available()):
                        self.active_scheduler_id = sid
                except Exception as exc:
                    entry["status"] = "error"
                    entry["error"] = str(exc)

            for cid, entry in self.collectors.items():
                if entry["enabled"]:
                    entry["status"] = "running" if self.on_demand.monitoring_active else "standby"
                    entry["startedAt"] = _now_ms()
                else:
                    entry["status"] = "disabled"

            for pid, entry in self.providers.items():
                if not entry["enabled"]:
                    entry["status"] = "disabled"
                    continue
                try:
                    entry["plugin"].start(PluginContext(self, "providers", pid))
                    entry["status"] = "running"
                    entry["error"] = None
                    entry["startedAt"] = _now_ms()
                    if hasattr(entry["plugin"], "on_monitoring_active"):
                        entry["plugin"].on_monitoring_active(self.on_demand.monitoring_active, PluginContext(self, "providers", pid))
                except Exception as exc:
                    entry["status"] = "error"
                    entry["error"] = str(exc)
                    self.store.record_event(level="error", source=f"provider:{pid}", message=f"Provider start failed: {exc}")

            for mid, entry in self.modules.items():
                if entry["enabled"]:
                    entry["status"] = "running"
                    entry["startedAt"] = _now_ms()
                else:
                    entry["status"] = "disabled"

            self._started = True
            if self.on_demand.monitoring_active:
                self._sync_all_collectors()
        self.event_bus.emit("plugin:status", self.get_plugin_statuses())

    def reload_manifest(self) -> dict[str, Any]:
        """Hot-reload YAML plugin manifest and synchronize enabled states."""
        manifest_status = self.registry.reload()
        with self._lock:
            for category, store_map in (
                ("auth", self.auth_plugins),
                ("schedulers", self.schedulers),
                ("providers", self.providers),
                ("collectors", self.collectors),
                ("modules", self.modules),
            ):
                for pid, entry in store_map.items():
                    was_enabled = entry["enabled"]
                    now_enabled = self.registry.is_enabled(category, pid, default=was_enabled)
                    entry["enabled"] = now_enabled
                    if category == "providers":
                        if was_enabled and not now_enabled:
                            try:
                                entry["plugin"].stop()
                            except Exception:
                                pass
                            entry["status"] = "disabled"
                        elif not was_enabled and now_enabled and self._started:
                            try:
                                entry["plugin"].start(PluginContext(self, "providers", pid))
                                entry["status"] = "running"
                                entry["error"] = None
                            except Exception as exc:
                                entry["status"] = "error"
                                entry["error"] = str(exc)
                    else:
                        if not now_enabled:
                            entry["status"] = "disabled"
                        elif entry["status"] == "disabled":
                            entry["status"] = "running"

            self._resolve_active_auth_locked(self.registry.get_manifest())
            self._sync_all_collectors()
        self.event_bus.emit("plugin:status", self.get_plugin_statuses())
        return manifest_status

    def reload_provider(self, provider_id: str) -> dict[str, Any]:
        entry = self.providers.get(provider_id)
        if not entry:
            raise RouteError(404, f"Provider not found: {provider_id}")
        if not entry["enabled"]:
            raise RouteError(400, f"Provider is disabled: {provider_id}")
        try:
            ctx = PluginContext(self, "providers", provider_id)
            if hasattr(entry["plugin"], "refresh"):
                entry["plugin"].refresh(ctx)
            else:
                entry["plugin"].stop()
                entry["plugin"].start(ctx)
            entry["status"] = "running"
            entry["error"] = None
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = str(exc)
            raise RouteError(500, f"Failed to reload provider {provider_id}: {exc}") from exc
        self._sync_all_collectors()
        self.event_bus.emit("plugin:status", self.get_plugin_statuses())
        return self.get_plugin_statuses()

    def mount_module_routes(self, router: Router) -> None:
        for mid, entry in self.modules.items():
            if not entry["enabled"]:
                continue
            try:
                entry["plugin"].register_routes(router, PluginContext(self, "modules", mid))
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = str(exc)
                self.store.record_event(level="error", source=f"module:{mid}", message=f"Route registration failed: {exc}")

    def authenticate(self, headers: Mapping[str, str]) -> AuthContext | None:
        with self._lock:
            if self._auth_fail_closed_reason is not None:
                return None
            entry = self.auth_plugins.get(self.active_auth_id)
            if not entry or not entry["enabled"]:
                return None
            plugin = entry["plugin"]
        try:
            return plugin.authenticate({str(k).lower(): str(v) for k, v in headers.items()})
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

    # ------------------------------------------------------------------
    # Collector attachment (zero-agent & on-demand)
    # ------------------------------------------------------------------

    def upsert_node_and_sync(self, raw_node: Mapping[str, Any]) -> dict[str, Any]:
        node = self.store.upsert_node(raw_node)
        with self._lock:
            if self.on_demand.monitoring_active:
                self._sync_collectors_for_node(node)
        return node

    def remove_node_and_detach(self, node_id: str) -> None:
        with self._lock:
            self._detach_collectors_for_node(node_id)
        self.store.remove_node(node_id)

    def _sync_collectors_for_node(self, node: dict[str, Any]) -> None:
        with self._lock:
            node_id = node["id"]
            if not self.on_demand.monitoring_active:
                return
            for cid, entry in list(self.collectors.items()):
                key = f"{node_id}:{cid}"
                should_run = entry["enabled"] and node.get("status") == "running" and bool(entry["plugin"].supports(node))
                existing = self._collector_handles.get(key)
                if should_run and existing is None:
                    try:
                        handle = entry["plugin"].attach(node, PluginContext(self, "collectors", cid))
                        if handle is not None:
                            self._collector_handles[key] = handle
                    except Exception as exc:
                        entry["error"] = str(exc)
                        self.store.record_event(
                            level="error",
                            source=f"collector:{cid}",
                            node_id=node_id,
                            message=f"Collector attach failed: {exc}",
                        )
                elif not should_run and existing is not None:
                    try:
                        existing.stop()
                    except Exception:
                        pass
                    self._collector_handles.pop(key, None)

    def _sync_all_collectors(self) -> None:
        with self._lock:
            if not self.on_demand.monitoring_active:
                self._detach_all_collectors()
                return
            for cid, entry in self.collectors.items():
                if entry["enabled"]:
                    entry["status"] = "running"
            for node in self.store.list_nodes():
                self._sync_collectors_for_node(node)
        self._publish_monitoring_state(self.get_monitoring_state())

    def _detach_collectors_for_node(self, node_id: str) -> None:
        with self._lock:
            prefix = f"{node_id}:"
            for key in [k for k in self._collector_handles if k.startswith(prefix)]:
                handle = self._collector_handles.pop(key, None)
                if handle is not None:
                    try:
                        handle.stop()
                    except Exception:
                        pass

    def _detach_all_collectors(self) -> None:
        with self._lock:
            for key in list(self._collector_handles.keys()):
                handle = self._collector_handles.pop(key, None)
                if handle is not None:
                    try:
                        handle.stop()
                    except Exception:
                        pass
            for cid, entry in self.collectors.items():
                if entry["enabled"] and entry["status"] == "running":
                    entry["status"] = "standby"
        for node in self.store.list_nodes():
            node_id = node["id"]
            if node.get("ssh"):
                for ch in ("gpu", "cpu"):
                    self.store.set_channel_status(node_id, ch, {"state": "idle", "error": "", "at": _now_ms()})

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
                "providers": _serialize(self.providers),
                "collectors": _serialize(self.collectors),
                "modules": _serialize(self.modules),
                "manifest": self.registry.status(),
                "authFailClosed": self._auth_fail_closed_reason,
                "entryPointErrors": list(self._entry_point_errors),
            }

    def stop_all(self) -> None:
        self.on_demand.cancel_timers()
        with self._lock:
            self._detach_all_collectors()
            providers_list = list(self.providers.values())
            self._started = False
        for entry in providers_list:
            try:
                if hasattr(entry["plugin"], "stop"):
                    entry["plugin"].stop()
            except Exception:
                pass
        self.ssh_runner.stop_all()
