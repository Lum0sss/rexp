"""High-level assembly of the REXP Open Micro-Kernel (`HubKernel`)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping
import yaml

from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import PluginContext, PluginHost, RouteError, Router
from rexp.hub.kernel.registry import PluginRegistry
from rexp.hub.kernel.sse import SseHub
from rexp.hub.kernel.ssh_runner import SshRunner
from rexp.hub.kernel.store import TelemetryStore
from rexp.hub.plugins.auth import ForwardAuthPlugin, NoneAuthPlugin
from rexp.hub.plugins.collectors import (
    HealthProbeCollector,
    LinuxCpuCollector,
    NvidiaSmiCollector,
    WinCpuCollector,
)
from rexp.hub.plugins.modules import (
    AiMcpModulePlugin,
    CloudModulePlugin,
    HealthModulePlugin,
    JobsModulePlugin,
    MonitorModulePlugin,
    NodesAdminModulePlugin,
)
from rexp.hub.plugins.modules.jobs import run_drain_guard_reconcile
from rexp.hub.plugins.providers import (
    AutoDLProvider,
    MockProvider,
    MornAIProvider,
    SCNetProvider,
    SlurmNodesProvider,
    StaticSshProvider,
)
from rexp.hub.plugins.schedulers import MockSlurmSchedulerPlugin, SlurmSchedulerPlugin


def load_kernel_config_file(path: str | Path | None) -> dict[str, Any]:
    """Load an optional YAML or JSON Hub config file (compatible with monitor/config.json)."""
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Hub config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, Mapping):
        raise ValueError(f"Hub config root must be a mapping: {p}")
    return dict(data)


def _resolve_drain_guard_interval_s(
    explicit_arg: float | None,
    merged_inline: Mapping[str, Any],
    registry: PluginRegistry,
    *,
    mock_mode: bool,
) -> float:
    if explicit_arg is not None:
        return max(0.0, float(explicit_arg))
    if "drainGuardIntervalSec" in merged_inline and merged_inline["drainGuardIntervalSec"] is not None:
        return max(0.0, float(merged_inline["drainGuardIntervalSec"]))
    mon_inline = merged_inline.get("monitoring")
    if isinstance(mon_inline, Mapping) and mon_inline.get("drainGuardIntervalSec") is not None:
        return max(0.0, float(mon_inline["drainGuardIntervalSec"]))
    plugins_inline = merged_inline.get("plugins")
    if isinstance(plugins_inline, Mapping):
        mods_inline = plugins_inline.get("modules")
        if isinstance(mods_inline, Mapping):
            jobs_inline = mods_inline.get("jobs")
            if isinstance(jobs_inline, Mapping) and jobs_inline.get("drainGuardIntervalSec") is not None:
                return max(0.0, float(jobs_inline["drainGuardIntervalSec"]))
    if mock_mode:
        return 0.0
    manifest = registry.get_manifest()
    if manifest.get("drainGuardIntervalSec") is not None:
        return max(0.0, float(manifest["drainGuardIntervalSec"]))
    jobs_cfg = registry.get_plugin_config("modules", "jobs")
    if jobs_cfg.get("drainGuardIntervalSec") is not None:
        return max(0.0, float(jobs_cfg["drainGuardIntervalSec"]))
    return 30.0


class HubKernel:
    """Assembled Open Micro-Kernel runtime combining store, plugins, SSE, and router."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        event_bus: EventBus,
        ssh_runner: SshRunner,
        store: TelemetryStore,
        plugin_host: PluginHost,
        sse_hub: SseHub,
        router: Router,
        drain_guard_interval_s: float = 0.0,
    ) -> None:
        self.registry = registry
        self.event_bus = event_bus
        self.ssh_runner = ssh_runner
        self.store = store
        self.plugin_host = plugin_host
        self.sse_hub = sse_hub
        self.router = router
        self.started_at = time.monotonic()
        self.drain_guard_interval_s = max(0.0, float(drain_guard_interval_s))
        self._bg_stop = threading.Event()
        self._bg_thread: threading.Thread | None = None
        if self.drain_guard_interval_s > 0:
            self._bg_thread = threading.Thread(
                target=self._drain_guard_loop,
                name="rexp-drain-guard",
                daemon=True,
            )
            self._bg_thread.start()

    def run_drain_guard_tick(self, *, now_ms: int | None = None, max_stale_ms: int = 30_000) -> dict[str, Any]:
        """Run one periodic Slurm overlay refresh + fresh-node SingleGpuDrainGuard sweep."""
        slurm_entry = self.plugin_host.providers.get("slurm-nodes")
        if slurm_entry and slurm_entry.get("enabled") and hasattr(slurm_entry["plugin"], "refresh"):
            try:
                slurm_entry["plugin"].refresh(PluginContext(self.plugin_host, "providers", "slurm-nodes"))
            except Exception:
                pass

        jobs_entry = self.plugin_host.modules.get("jobs")
        sched = self.plugin_host.get_active_scheduler()
        if not (jobs_entry and jobs_entry.get("enabled")) or sched is None or not sched.is_available():
            return {"ok": False, "reason": "scheduler_unavailable", "results": []}

        res = run_drain_guard_reconcile(
            self.store,
            sched,
            require_fresh=True,
            max_stale_ms=max_stale_ms,
            now_ms=now_ms,
        )
        if any(r.get("actions") for r in (res.get("results") or [])):
            if slurm_entry and slurm_entry.get("enabled") and hasattr(slurm_entry["plugin"], "refresh"):
                try:
                    slurm_entry["plugin"].refresh(PluginContext(self.plugin_host, "providers", "slurm-nodes"))
                except Exception:
                    pass
        return res

    def _drain_guard_loop(self) -> None:
        while not self._bg_stop.wait(self.drain_guard_interval_s):
            try:
                self.run_drain_guard_tick()
            except Exception:
                pass

    def healthz(self) -> dict[str, Any]:
        return {
            "ok": True,
            "uptimeSec": round(time.monotonic() - self.started_at),
            "nodes": len(self.store.nodes),
            "sseClients": self.sse_hub.client_count,
            "activeSshProcesses": self.ssh_runner.active_process_count,
            "monitoring": self.plugin_host.get_monitoring_state(),
        }

    def stop(self) -> None:
        self._bg_stop.set()
        t = self._bg_thread
        if t and t.is_alive():
            t.join(timeout=2.0)
        self.sse_hub.close()
        self.plugin_host.stop_all()
        self.store.close()


def create_hub_kernel(
    *,
    config_path: str | Path | None = None,
    config_dict: Mapping[str, Any] | None = None,
    plugins_config_path: str | Path | None = None,
    mock_mode: bool = False,
    monitoring_mode: str | None = None,
    standby_grace_s: float | None = None,
    sqlite_path: str | Path = ":memory:",
    coalesce_ms: int = 1500,
    heartbeat_ms: int = 20000,
    stall_threshold_ms: int | None = None,
    drain_guard_interval_s: float | None = None,
    discover_entry_points: bool = True,
) -> HubKernel:
    """Instantiate, wire, and start the complete REXP Open Micro-Kernel."""
    file_cfg = load_kernel_config_file(config_path) if config_path else {}
    merged_inline: dict[str, Any] = {}
    if file_cfg:
        merged_inline.update(file_cfg)
    if config_dict:
        merged_inline.update(dict(config_dict))

    # Map monitor/config.json `standbyGraceMs` -> `standbyGraceSeconds` if provided
    mon_sec = merged_inline.get("monitoring") if isinstance(merged_inline.get("monitoring"), Mapping) else {}
    if standby_grace_s is None and "standbyGraceMs" in mon_sec:
        standby_grace_s = float(mon_sec["standbyGraceMs"]) / 1000.0

    if mock_mode:
        plugins_ovr = dict(merged_inline.get("plugins") or {})
        prov_ovr = dict(plugins_ovr.get("providers") or {})
        prov_ovr["static-ssh"] = {**dict(prov_ovr.get("static-ssh") or {}), "enabled": False}
        prov_ovr["mock"] = {**dict(prov_ovr.get("mock") or {}), "enabled": True}
        plugins_ovr["providers"] = prov_ovr
        merged_inline["plugins"] = plugins_ovr

    registry = PluginRegistry(
        config_path=plugins_config_path,
        inline_overrides=merged_inline,
    )
    event_bus = EventBus()

    ssh_cfg = merged_inline.get("ssh") if isinstance(merged_inline.get("ssh"), Mapping) else {}
    ssh_runner = SshRunner(
        binary=ssh_cfg.get("binary"),
        connect_timeout_s=int(ssh_cfg.get("connectTimeoutSec", 15)),
        server_alive_interval_s=int(ssh_cfg.get("serverAliveIntervalSec", 15)),
        server_alive_count_max=int(ssh_cfg.get("serverAliveCountMax", 3)),
        reconnect_base_s=float(ssh_cfg.get("reconnectBaseMs", 5000)) / 1000.0,
        reconnect_max_s=float(ssh_cfg.get("reconnectMaxMs", 60000)) / 1000.0,
    )

    storage_cfg = merged_inline.get("storage") if isinstance(merged_inline.get("storage"), Mapping) else {}
    eff_sqlite = storage_cfg.get("sqlitePath", sqlite_path)
    mon_mod_cfg = registry.get_plugin_config("modules", "monitor")
    eff_stall_ms = (
        stall_threshold_ms
        if stall_threshold_ms is not None
        else int(float(mon_mod_cfg.get("stallThresholdMinutes", 30)) * 60 * 1000)
    )
    store = TelemetryStore(
        sqlite_path=eff_sqlite,
        event_bus=event_bus,
        ring_limit=int(storage_cfg.get("ringBufferPoints", 1800)),
        rollup_interval_s=float(storage_cfg.get("rollupIntervalMs", 60000)) / 1000.0,
        retention_days=int(storage_cfg.get("retentionDays", 14)),
        stall_threshold_ms=eff_stall_ms,
    )
    store.start_rollup()

    plugin_host = PluginHost(
        registry=registry,
        event_bus=event_bus,
        store=store,
        ssh_runner=ssh_runner,
        monitoring_mode=monitoring_mode,
        standby_grace_s=standby_grace_s,
    )

    # 1. Built-in Auth plugins (v1 default: `none`)
    plugin_host.register_auth(NoneAuthPlugin())
    plugin_host.register_auth(
        ForwardAuthPlugin(config_getter=lambda: registry.get_plugin_config("auth", "forward-auth"))
    )

    # 2. Built-in Scheduler plugin (real Slurm 26.11 or in-memory mock in --mock mode)
    if mock_mode:
        plugin_host.register_scheduler(MockSlurmSchedulerPlugin(), enabled=True)
    else:
        plugin_host.register_scheduler(SlurmSchedulerPlugin())

    # 3. Built-in Provider plugins
    plugin_host.register_provider(StaticSshProvider())
    plugin_host.register_provider(SlurmNodesProvider())
    plugin_host.register_provider(MockProvider())
    plugin_host.register_provider(AutoDLProvider())
    plugin_host.register_provider(SCNetProvider())
    plugin_host.register_provider(MornAIProvider())

    # 4. Built-in Collector plugins
    plugin_host.register_collector(NvidiaSmiCollector())
    plugin_host.register_collector(LinuxCpuCollector())
    plugin_host.register_collector(WinCpuCollector())
    plugin_host.register_collector(HealthProbeCollector())

    # 5. Built-in Module plugins
    plugin_host.register_module(MonitorModulePlugin())
    plugin_host.register_module(HealthModulePlugin())
    plugin_host.register_module(JobsModulePlugin())
    plugin_host.register_module(NodesAdminModulePlugin())
    plugin_host.register_module(CloudModulePlugin())
    plugin_host.register_module(AiMcpModulePlugin())

    if discover_entry_points:
        plugin_host.load_external_entry_points()

    sse_hub = SseHub(
        event_bus=event_bus,
        store=store,
        plugin_host=plugin_host,
        coalesce_ms=coalesce_ms,
        heartbeat_ms=heartbeat_ms,
    )

    router = Router()

    # Core meta endpoints (100% compatible with web/src/lib/api.ts)
    router.get(
        "/api/me",
        lambda req: {
            "user": req["user"].to_client_dict() if req.get("user") else None,
            "authStrategy": plugin_host.active_auth_id,
        },
    )
    router.get("/api/plugins", lambda _req: plugin_host.get_plugin_statuses())

    def _reload_manifest(req: dict[str, Any]) -> dict[str, Any]:
        user = req.get("user")
        if user is None or getattr(user, "role", None) != "admin":
            raise RouteError(403, "Admin role required")
        status = plugin_host.reload_manifest()
        return {"ok": True, "manifest": status, "plugins": plugin_host.get_plugin_statuses()}

    router.post("/api/plugins/reload", _reload_manifest)

    plugin_host.mount_module_routes(router)
    plugin_host.start_all()

    eff_drain_guard_s = _resolve_drain_guard_interval_s(
        drain_guard_interval_s,
        merged_inline,
        registry,
        mock_mode=mock_mode,
    )

    return HubKernel(
        registry=registry,
        event_bus=event_bus,
        ssh_runner=ssh_runner,
        store=store,
        plugin_host=plugin_host,
        sse_hub=sse_hub,
        router=router,
        drain_guard_interval_s=eff_drain_guard_s,
    )
