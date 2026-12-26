"""Built-in ModulePlugin implementations mounting REST/SSE APIs."""
from rexp.hub.plugins.modules.cloud import CloudModulePlugin
from rexp.hub.plugins.modules.health import HealthModulePlugin
from rexp.hub.plugins.modules.jobs import JobsModulePlugin
from rexp.hub.plugins.modules.monitor import MonitorModulePlugin
from rexp.hub.plugins.modules.nodes_admin import NodesAdminModulePlugin

__all__ = [
    "CloudModulePlugin",
    "HealthModulePlugin",
    "JobsModulePlugin",
    "MonitorModulePlugin",
    "NodesAdminModulePlugin",
]
