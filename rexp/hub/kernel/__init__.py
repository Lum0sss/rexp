"""REXP Open Micro-Kernel for unified GPU monitoring, Slurm scheduling, and cloud providers."""
from __future__ import annotations

from rexp.hub.kernel.contracts import (
    AuthContext,
    DEFAULT_CAPABILITIES,
    JOB_STATES,
    SubmitJobSpec,
    TERMINAL_JOB_STATES,
    allowed_transitions,
    assert_valid_transition,
    compute_physical_to_slurm_index,
    err_envelope,
    is_terminal_state,
    is_valid_transition,
    map_slurm_state,
    normalize_capabilities,
    normalize_node,
    ok_envelope,
    sanitize_node_for_client,
)
from rexp.hub.kernel.event_bus import EventBus
from rexp.hub.kernel.host import OnDemandController, PluginHost, RouteError, Router
from rexp.hub.kernel.protocols import (
    AuthPlugin,
    CollectorPlugin,
    ModulePlugin,
    PreemptionHook,
    ProviderPlugin,
    SchedulerPlugin,
)
from rexp.hub.kernel.registry import DEFAULT_PLUGIN_MANIFEST, PluginRegistry
from rexp.hub.kernel.sse import SseHub
from rexp.hub.kernel.ssh_runner import SshRunner, detect_ssh_binary
from rexp.hub.kernel.store import TelemetryStore

__all__ = [
    "AuthContext",
    "AuthPlugin",
    "CollectorPlugin",
    "DEFAULT_CAPABILITIES",
    "DEFAULT_PLUGIN_MANIFEST",
    "EventBus",
    "JOB_STATES",
    "ModulePlugin",
    "OnDemandController",
    "PluginHost",
    "PluginRegistry",
    "PreemptionHook",
    "ProviderPlugin",
    "RouteError",
    "Router",
    "SchedulerPlugin",
    "SseHub",
    "SshRunner",
    "SubmitJobSpec",
    "TERMINAL_JOB_STATES",
    "TelemetryStore",
    "allowed_transitions",
    "assert_valid_transition",
    "compute_physical_to_slurm_index",
    "detect_ssh_binary",
    "err_envelope",
    "is_terminal_state",
    "is_valid_transition",
    "map_slurm_state",
    "normalize_capabilities",
    "normalize_node",
    "ok_envelope",
    "sanitize_node_for_client",
]
