"""High-level assembly of the REXP Open Micro-Kernel (`HubKernel`)."""
from __future__ import annotations

import ctypes
import gc
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping
import yaml

from rexp.hub.kernel.contracts import extract_external_threshold_overrides, parse_external_threshold_policy
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import HttpResponse, PluginContext, PluginHost, RouteError, Router
from rexp.hub.kernel.registry import PluginRegistry, _deep_merge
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
    AccountBindingsModulePlugin,
    AiMcpModulePlugin,
    CloudModulePlugin,
    HealthModulePlugin,
    JobsModulePlugin,
    MonitorModulePlugin,
    NodesAdminModulePlugin,
    PreemptionModulePlugin,
    ZonesModulePlugin,
)
from rexp.hub.store import HubStore
from rexp.hub.plugins.modules.jobs import run_drain_guard_reconcile
from rexp.hub.plugins.providers import (
    AutoDLProvider,
    MockProvider,
    MornAIProvider,
    SCNetProvider,
    SlurmNodesProvider,
    StaticSshProvider,
)
from rexp.hub.plugins.collectors.hygon_dcu import HygonDcuCollector
from rexp.hub.plugins.modules.colab import ColabModulePlugin
from rexp.hub.plugins.providers.colab import ColabProvider
from rexp.hub.plugins.schedulers import (
    CudaCheckpointPreemptionPlugin,
    MockPreemptionPlugin,
    MockSlurmSchedulerPlugin,
    SlurmSchedulerPlugin,
)

_LOG = logging.getLogger("rexp.hub.kernel.app")
_DEFAULT_MEM_RECLAIM_INTERVAL_S = 300.0
_LIBC_MALLOC_TRIM: Any = False  # False=uninitialized, None=unavailable, callable=loaded


def _load_glibc_malloc_trim() -> Any:
    global _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_TRIM is not False:
        return _LIBC_MALLOC_TRIM
    if sys.platform != "linux":
        _LIBC_MALLOC_TRIM = None
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        fn = getattr(libc, "malloc_trim", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_size_t]
            fn.restype = ctypes.c_int
            _LIBC_MALLOC_TRIM = fn
            return fn
    except Exception:
        pass
    _LIBC_MALLOC_TRIM = None
    return None


def reclaim_process_memory() -> dict[str, Any]:
    """Run lightweight Python GC and best-effort Linux glibc `malloc_trim(0)` to release fragmented arenas."""
    collected = 0
    trimmed = False
    try:
        collected = int(gc.collect())
    except Exception:
        pass
    try:
        trim_fn = _load_glibc_malloc_trim()
        if trim_fn is not None:
            trimmed = bool(trim_fn(0))
    except Exception:
        pass
    return {"collected": collected, "trimmed": trimmed}


def load_kernel_config_file(path: str | Path | None) -> dict[str, Any]:
    """Load an optional YAML or JSON Hub config file (compatible with monitor/config.json)."""
    if not path:
        return {}
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Hub config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text) if text.strip() else {}
    else:
        data = yaml.safe_load(text)
        if data is None:
            return {}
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
        mem_reclaim_interval_s: float = _DEFAULT_MEM_RECLAIM_INTERVAL_S,
    ) -> None:
        self.registry = registry
        self.event_bus = event_bus
        self.ssh_runner = ssh_runner
        self.store = store
        self.plugin_host = plugin_host
        self.sse_hub = sse_hub
        self.router = router
        self.started_at = time.monotonic()
        self._bind_lock = threading.Lock()
        self.runtime_scheme: str | None = None
        self.runtime_host: str | None = None
        self.runtime_port: int | None = None
        self.runtime_base_url: str | None = None
        self.runtime_insecure_tls: bool = False
        self._explicit_drain_guard_interval_s: float | None = None
        self._mock_mode: bool = False
        self.drain_guard_interval_s = max(0.0, float(drain_guard_interval_s))
        self._mem_reclaim_interval_s = max(0.05, float(mem_reclaim_interval_s))
        self._last_mem_reclaim_mono = time.monotonic()
        self._bg_stop = threading.Event()
        self._bg_thread: threading.Thread | None = None
        if self.drain_guard_interval_s > 0:
            self._bg_thread = threading.Thread(
                target=self._drain_guard_loop,
                name="rexp-drain-guard",
                daemon=True,
            )
            self._bg_thread.start()
        else:
            self._bg_thread = threading.Thread(
                target=self._housekeeping_loop,
                name="rexp-housekeeping",
                daemon=True,
            )
            self._bg_thread.start()

    def run_drain_guard_tick(self, *, now_ms: int | None = None, max_stale_ms: int = 30_000) -> dict[str, Any]:
        """Run one periodic Slurm overlay refresh + SingleGpuDrainGuard sweep (deduplicated scontrol)."""
        slurm_entry = self.plugin_host.providers.get("slurm-nodes")
        jobs_entry = self.plugin_host.modules.get("jobs")
        sched = self.plugin_host.get_active_scheduler()
        if not (jobs_entry and jobs_entry.get("enabled")) or sched is None or not sched.is_available():
            # Still keep Slurm overlay synced if enabled and scheduler available
            if slurm_entry and slurm_entry.get("enabled") and hasattr(slurm_entry["plugin"], "refresh"):
                try:
                    slurm_entry["plugin"].refresh(PluginContext(self.plugin_host, "providers", "slurm-nodes"))
                except Exception as exc:
                    _LOG.warning("slurm-nodes refresh failed: %s", exc)
            return {"ok": False, "reason": "scheduler_unavailable", "results": []}

        # Single scontrol + squeue pass inside run_drain_guard_reconcile updates store overlay too
        exempt_pids: dict[str, set[int]] | None = None
        preempt = self.plugin_host.get_active_preemption()
        if preempt is not None and hasattr(preempt, "get_active_borrower_pids_by_node"):
            try:
                exempt_pids = preempt.get_active_borrower_pids_by_node(
                    PluginContext(self.plugin_host, "schedulers", getattr(preempt, "id", "cuda-checkpoint"))
                )
            except Exception as exc:
                _LOG.warning("preemption borrower PID query failed: %s", exc)

        jobs_cfg = self.registry.get_plugin_config("modules", "jobs") or {}
        ext_policy = parse_external_threshold_policy(jobs_cfg)
        ext_overrides = extract_external_threshold_overrides(jobs_cfg)
        res = run_drain_guard_reconcile(
            self.store,
            sched,
            ssh_runner=self.ssh_runner,
            require_fresh=True,
            max_stale_ms=max_stale_ms,
            now_ms=now_ms,
            exempt_pids_by_node=exempt_pids,
            external_threshold=ext_policy,
            external_threshold_overrides=ext_overrides,
        )
        # Only re-sync slurm-nodes provider if actions mutated Slurm state or new nodes need discovery
        if slurm_entry and slurm_entry.get("enabled") and hasattr(slurm_entry["plugin"], "refresh"):
            if any(r.get("actions") for r in (res.get("results") or [])):
                try:
                    slurm_entry["plugin"].refresh(PluginContext(self.plugin_host, "providers", "slurm-nodes"))
                except Exception as exc:
                    _LOG.warning("slurm-nodes post-action refresh failed: %s", exc)
        return res

    def _maybe_reclaim_memory(self, *, now_mono: float | None = None) -> dict[str, Any] | None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_mem_reclaim_mono) < self._mem_reclaim_interval_s:
            return None
        self._last_mem_reclaim_mono = now
        try:
            if hasattr(self.store, "prune_orphaned_trackers"):
                self.store.prune_orphaned_trackers()
            if hasattr(self.store, "checkpoint_wal"):
                self.store.checkpoint_wal()
        except Exception:
            pass
        try:
            hs = self.plugin_host._hub_store
            if hs is not None:
                if hasattr(hs, "prune_retention"):
                    hs.prune_retention()
                if hasattr(hs, "checkpoint_wal"):
                    hs.checkpoint_wal()
        except Exception:
            pass
        return reclaim_process_memory()

    def _drain_guard_loop(self) -> None:
        while not self._bg_stop.wait(self.drain_guard_interval_s):
            try:
                self.run_drain_guard_tick()
            except Exception as exc:
                _LOG.warning("Periodic drain guard tick failed: %s", exc)
            try:
                self._maybe_reclaim_memory()
            except Exception as exc:
                _LOG.debug("Periodic memory reclaim failed: %s", exc)

    def _housekeeping_loop(self) -> None:
        while not self._bg_stop.wait(self._mem_reclaim_interval_s):
            try:
                self._maybe_reclaim_memory()
            except Exception as exc:
                _LOG.debug("Periodic housekeeping memory reclaim failed: %s", exc)

    @property
    def hub_store(self) -> HubStore:
        return self.plugin_host.get_hub_store()

    def set_runtime_bind(
        self,
        *,
        scheme: str,
        host: str,
        port: int,
        insecure_tls: bool = False,
    ) -> None:
        """Record the Hub server's bound scheme/host/port so modules (e.g. job staging) know loopback reachability."""
        clean_scheme = "https" if str(scheme or "").strip().lower() == "https" else "http"
        clean_host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        clean_port = int(port) if isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535 else None
        base_url = f"{clean_scheme}://127.0.0.1:{clean_port}" if clean_port else None
        with self._bind_lock:
            self.runtime_scheme = clean_scheme
            self.runtime_host = clean_host
            self.runtime_port = clean_port
            self.runtime_insecure_tls = bool(insecure_tls)
            self.runtime_base_url = base_url
            self.plugin_host.runtime_scheme = clean_scheme  # type: ignore[attr-defined]
            self.plugin_host.runtime_host = clean_host  # type: ignore[attr-defined]
            self.plugin_host.runtime_port = clean_port  # type: ignore[attr-defined]
            self.plugin_host.runtime_base_url = base_url  # type: ignore[attr-defined]
            self.plugin_host.runtime_insecure_tls = bool(insecure_tls)  # type: ignore[attr-defined]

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
    hub_store: HubStore | None = None,
    hub_dir: str | Path | None = None,
) -> HubKernel:
    """Instantiate, wire, and start the complete REXP Open Micro-Kernel."""
    file_cfg = load_kernel_config_file(config_path) if config_path else {}
    merged_inline: dict[str, Any] = {}
    if file_cfg:
        merged_inline = _deep_merge(merged_inline, file_cfg)
    if config_dict:
        merged_inline = _deep_merge(merged_inline, config_dict)

    # Keep `--mock` strictly ephemeral in cli_overrides so `registry.save()` NEVER persists mock mode!
    cli_overrides: dict[str, Any] = {}
    if mock_mode:
        cli_overrides["plugins"] = {
            "providers": {
                "static-ssh": {"enabled": False},
                "slurm-nodes": {"enabled": False},
                "autodl": {"enabled": False},
                "scnet": {"enabled": False},
                "mornai": {"enabled": False},
                "colab": {"enabled": False},
                "mock": {"enabled": True},
            }
        }

    runtime_overlay_path: Path | None = None
    if config_path and not plugins_config_path and hub_dir is not None:
        runtime_overlay_path = Path(hub_dir).expanduser() / "runtime-overrides.yaml"

    registry = PluginRegistry(
        config_path=plugins_config_path,
        base_config_path=config_path,
        runtime_overrides_path=runtime_overlay_path,
        inline_overrides=config_dict,
        cli_overrides=cli_overrides,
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
    eff_sqlite = storage_cfg.get("sqlitePath") or sqlite_path
    mon_mod_cfg = registry.get_plugin_config("modules", "monitor")
    eff_stall_ms = (
        stall_threshold_ms
        if stall_threshold_ms is not None
        else int(float(mon_mod_cfg.get("stallThresholdMinutes", 30)) * 60 * 1000)
    )
    jobs_mod_cfg = registry.get_plugin_config("modules", "jobs") or {}
    ext_policy = parse_external_threshold_policy(jobs_mod_cfg)
    ext_overrides = extract_external_threshold_overrides(jobs_mod_cfg)

    store: TelemetryStore | None = None
    plugin_host: PluginHost | None = None
    sse_hub: SseHub | None = None
    owned_eager_hub_store: HubStore | None = None
    try:
        store = TelemetryStore(
            sqlite_path=eff_sqlite,
            event_bus=event_bus,
            ring_limit=int(storage_cfg.get("ringBufferPoints", 1800)),
            rollup_interval_s=float(storage_cfg.get("rollupIntervalMs", 60000)) / 1000.0,
            retention_days=int(storage_cfg.get("retentionDays", 14)),
            stall_threshold_ms=eff_stall_ms,
            external_threshold=ext_policy,
            external_threshold_overrides=ext_overrides,
            zone_labels=mon_mod_cfg.get("zoneLabels") or registry.get_manifest().get("zoneLabels"),
        )
        store.start_rollup()

        eff_hub_store = hub_store
        hub_store_factory = None
        if eff_hub_store is None:
            bindings_mod_cfg = registry.get_plugin_config("modules", "account-bindings") or {}
            cfg_hub_dir = bindings_mod_cfg.get("hubDir")
            if hub_dir is not None:
                owned_eager_hub_store = HubStore(hub_dir)
                eff_hub_store = owned_eager_hub_store
            elif cfg_hub_dir:
                hub_store_factory = lambda d=cfg_hub_dir: HubStore(d)
            elif str(eff_sqlite) != ":memory:":
                hub_store_factory = lambda p=Path(eff_sqlite).parent: HubStore(p)
            else:
                hub_store_factory = lambda: HubStore(":memory:")

        plugin_host = PluginHost(
            registry=registry,
            event_bus=event_bus,
            store=store,
            ssh_runner=ssh_runner,
            monitoring_mode=monitoring_mode,
            standby_grace_s=standby_grace_s,
            hub_store=eff_hub_store,
            hub_store_factory=hub_store_factory,
        )
        if owned_eager_hub_store is not None:
            plugin_host._owns_hub_store = True

        # 1. Built-in Auth plugins (v1 default: `none`)
        plugin_host.register_auth(NoneAuthPlugin())
        plugin_host.register_auth(
            ForwardAuthPlugin(config_getter=lambda: registry.get_plugin_config("auth", "forward-auth"))
        )

        # 2. Built-in Scheduler & PreemptionHook plugins (real Slurm 26.11 or in-memory mock in --mock mode)
        preempt_plugin: Any
        if mock_mode:
            plugin_host.register_scheduler(MockSlurmSchedulerPlugin(), enabled=True)
            preempt_plugin = MockPreemptionPlugin()
            plugin_host.register_preemption(preempt_plugin, enabled=True)
        else:
            slurm_cfg = registry.get_plugin_config("schedulers", "slurm")
            manifest = registry.get_manifest()
            auth_strategy = str((manifest.get("auth") or {}).get("strategy") or "none").strip().lower()
            raw_submit_as_user = slurm_cfg.get("submitAsUser")
            submit_as_user = (
                bool(raw_submit_as_user) if raw_submit_as_user is not None else (auth_strategy != "none")
            )
            plugin_host.register_scheduler(
                SlurmSchedulerPlugin(
                    log_dir=slurm_cfg.get("logDir"),
                    history_days=int(slurm_cfg.get("historyDays", 7)),
                    extra_log_roots=slurm_cfg.get("extraLogRoots"),
                    submit_as_user=submit_as_user,
                    sudo_bin=str(slurm_cfg.get("sudoBin") or "sudo"),
                )
            )
            preempt_plugin = CudaCheckpointPreemptionPlugin(
                ctx_provider=lambda: PluginContext(plugin_host, "schedulers", "cuda-checkpoint")
            )
            plugin_host.register_preemption(preempt_plugin)

        # 3. Built-in Provider plugins
        plugin_host.register_provider(StaticSshProvider())
        plugin_host.register_provider(SlurmNodesProvider())
        plugin_host.register_provider(MockProvider())
        plugin_host.register_provider(AutoDLProvider())
        plugin_host.register_provider(SCNetProvider())
        plugin_host.register_provider(MornAIProvider())
        plugin_host.register_provider(ColabProvider())

        # 4. Built-in Collector plugins
        plugin_host.register_collector(NvidiaSmiCollector())
        plugin_host.register_collector(HygonDcuCollector())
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
        plugin_host.register_module(ColabModulePlugin())
        plugin_host.register_module(PreemptionModulePlugin())
        plugin_host.register_module(ZonesModulePlugin())
        plugin_host.register_module(AccountBindingsModulePlugin())

        if discover_entry_points:
            plugin_host.load_external_entry_points()

        sse_cfg = merged_inline.get("sse") if isinstance(merged_inline.get("sse"), Mapping) else {}
        eff_coalesce_ms = int(sse_cfg.get("coalesceMs", coalesce_ms))
        eff_heartbeat_ms = int(sse_cfg.get("heartbeatMs", heartbeat_ms))
        sse_hub = SseHub(
            event_bus=event_bus,
            store=store,
            plugin_host=plugin_host,
            coalesce_ms=eff_coalesce_ms,
            heartbeat_ms=eff_heartbeat_ms,
        )

        router = Router()

        # Core meta endpoints (100% compatible with web/src/lib/api.ts)
        router.get(
            "/api/me",
            lambda req: {
                "user": req["user"].to_client_dict() if req.get("user") else None,
                "authStrategy": plugin_host.get_auth_snapshot()[0],
            },
        )

        def _get_plugins(req: dict[str, Any]) -> dict[str, Any]:
            statuses = plugin_host.get_plugin_statuses()
            user = req.get("user")
            if user is not None and getattr(user, "role", None) != "admin":
                manifest_info = statuses.get("manifest")
                if isinstance(manifest_info, dict):
                    manifest_info = dict(manifest_info)
                    manifest_info.pop("configPath", None)
                    if manifest_info.get("errors"):
                        manifest_info["errors"] = [{"code": e.get("code", "MANIFEST_ERROR")} for e in manifest_info["errors"] if isinstance(e, Mapping)]
                    statuses["manifest"] = manifest_info
                statuses["entryPointErrors"] = []
            return statuses

        router.get("/api/plugins", _get_plugins)

        def _reload_manifest(req: dict[str, Any]) -> Any:
            user = req.get("user")
            if user is None or getattr(user, "role", None) != "admin":
                raise RouteError(403, "Admin role required")
            status = plugin_host.reload_manifest()
            is_valid = bool(status.get("valid", True))
            payload = {"ok": is_valid, "manifest": status, "plugins": plugin_host.get_plugin_statuses()}
            if not is_valid:
                return HttpResponse(status=422, body=payload)
            return payload

        router.post("/api/plugins/reload", _reload_manifest)

        plugin_host.mount_module_routes(router)
        plugin_host.start_all()
        if mock_mode and hasattr(preempt_plugin, "sync_store_overlay"):
            preempt_plugin.sync_store_overlay(store)

        eff_drain_guard_s = _resolve_drain_guard_interval_s(
            drain_guard_interval_s,
            merged_inline,
            registry,
            mock_mode=mock_mode,
        )

        kernel = HubKernel(
            registry=registry,
            event_bus=event_bus,
            ssh_runner=ssh_runner,
            store=store,
            plugin_host=plugin_host,
            sse_hub=sse_hub,
            router=router,
            drain_guard_interval_s=eff_drain_guard_s,
        )
        kernel._explicit_drain_guard_interval_s = drain_guard_interval_s
        kernel._mock_mode = bool(mock_mode)

        def _sync_kernel_on_reload(new_manifest: Mapping[str, Any]) -> None:
            if kernel._explicit_drain_guard_interval_s is None and not kernel._mock_mode:
                kernel.drain_guard_interval_s = _resolve_drain_guard_interval_s(
                    None,
                    new_manifest,
                    registry,
                    mock_mode=False,
                )

        plugin_host._on_manifest_reloaded_hook = _sync_kernel_on_reload
        return kernel
    except Exception:
        if sse_hub is not None:
            try:
                sse_hub.close()
            except Exception:
                pass
        if plugin_host is not None:
            try:
                plugin_host.stop_all()
            except Exception:
                pass
        else:
            try:
                ssh_runner.stop_all()
            except Exception:
                pass
            if owned_eager_hub_store is not None:
                try:
                    owned_eager_hub_store.close()
                except Exception:
                    pass
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        raise
