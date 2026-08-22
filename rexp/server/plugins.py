"""Plugin registry + discovery.

Plugins live in PLATFORM_ROOT/plugins/<name>/plugin.py and expose either
`register(registry)` or a `plugin` dict {"type": ..., "name": ..., "obj": ...}.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from rexp.core.paths import Paths

PLUGIN_TYPES = ("model", "dataset", "evaluation", "storage", "runner", "scheduler", "hook")


class PluginRegistry:
    def __init__(self):
        self._items: dict[str, dict[str, Any]] = {t: {} for t in PLUGIN_TYPES}

    def register(self, ptype: str, name: str, obj: Any) -> None:
        if ptype not in PLUGIN_TYPES:
            raise ValueError(f"unknown plugin type '{ptype}'; expected one of {PLUGIN_TYPES}")
        self._items[ptype][name] = obj

    def get(self, ptype: str, name: str) -> Any:
        return self._items[ptype].get(name)

    def all(self, ptype: str) -> list[Any]:
        return list(self._items[ptype].values())

    def trigger(self, hook: str, **kwargs) -> list[Any]:
        results = []
        for fn in self._items["hook"].values():
            results.append(fn(hook=hook, **kwargs))
        return results


def discover_plugins(paths: Paths) -> PluginRegistry:
    registry = PluginRegistry()
    plugins_dir = paths.plugins_dir()
    if not plugins_dir.exists():
        return registry
    for plugin_dir in sorted(p for p in plugins_dir.iterdir() if p.is_dir()):
        script = plugin_dir / "plugin.py"
        if not script.exists():
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"rexp_plugin_{plugin_dir.name}", script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "register"):
                module.register(registry)
            elif hasattr(module, "plugin"):
                p = module.plugin
                if isinstance(p, dict):
                    registry.register(p.get("type", "hook"), p.get("name", plugin_dir.name), p.get("obj"))
        except Exception:
            continue
    return registry

