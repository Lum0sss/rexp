"""Built-in ModulePlugin implementations mounting REST/SSE/MCP APIs."""
from rexp.hub.plugins.modules.account_bindings import AccountBindingsModulePlugin
from rexp.hub.plugins.modules.ai_mcp import AiMcpModulePlugin
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.health import HealthModulePlugin
from rexp.hub.plugins.modules.jobs import JobsModulePlugin
from rexp.hub.plugins.modules.monitor import MonitorModulePlugin
from rexp.hub.plugins.modules.nodes_admin import NodesAdminModulePlugin
from rexp.hub.plugins.modules.preemption import PreemptionModulePlugin
from rexp.hub.plugins.modules.zones import ZonesModulePlugin

__all__ = [
    "AccountBindingsModulePlugin",
    "AiMcpModulePlugin",
    "CloudModulePlugin",
    "HealthModulePlugin",
    "JobsModulePlugin",
    "MonitorModulePlugin",
    "NodesAdminModulePlugin",
    "PreemptionModulePlugin",
    "ZonesModulePlugin",
]
