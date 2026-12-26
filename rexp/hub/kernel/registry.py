"""Declarative YAML plugin manifest loader (`schemaVersion: 1`) + entry_points discovery.

Inspired by `handfree-ssh-mcp` (`docs/plugins.md`):
- Bundled default manifest works with zero user configuration.
- User override file (`REXP_PLUGINS_CONFIG` or `~/.config/rexp/plugins.yaml`) merges on top.
- `enabled: false` explicitly disables any bundled plugin.
- Invalid YAML or unsupported `schemaVersion` records structured errors without crashing core.
- `reload()` rereads the manifest on demand without restarting the Hub.
- External Python packages can register via `importlib.metadata.entry_points(group="rexp.plugins")`.
"""
from __future__ import annotations

import copy
from importlib import metadata as importlib_metadata
import os
from pathlib import Path
import threading
from typing import Any, Mapping
import yaml

PLUGIN_CATEGORIES = ("auth", "schedulers", "providers", "collectors", "modules")

DEFAULT_PLUGIN_MANIFEST: dict[str, Any] = {
    "schemaVersion": 1,
    "monitoring": {
        "mode": "on-demand",
        "standbyGraceSeconds": 15,
    },
    "auth": {
        "strategy": "none",
    },
    "plugins": {
        "auth": {
            "none": {"enabled": True},
            "forward-auth": {
                "enabled": False,
                "trustProxyHeaders": False,
                "userHeader": "x-auth-request-user",
                "fallbackUserHeader": "x-forwarded-user",
                "emailHeader": "x-auth-request-email",
                "groupsHeader": "x-auth-request-groups",
                "adminGroups": ["admin"],
            },
        },
        "schedulers": {
            "slurm": {"enabled": True},
        },
        "providers": {
            "static-ssh": {"enabled": True, "hosts": []},
            "slurm-nodes": {"enabled": True},
            "mock": {"enabled": False, "intervalMs": 2000},
            "autodl": {"enabled": True},
            "scnet": {"enabled": True},
            "mornai": {"enabled": True},
        },
        "collectors": {
            "nvidia-smi": {"enabled": True, "intervalMs": 2000, "processPollMs": 10000},
            "linux-cpu": {"enabled": True, "intervalMs": 2000},
            "win-cpu": {"enabled": True, "intervalMs": 2000},
            "health-probe": {"enabled": True},
        },
        "modules": {
            "monitor": {"enabled": True, "idleUtilThreshold": 5, "idleMemMiBThreshold": 500, "stallThresholdMinutes": 30},
            "health": {"enabled": True},
            "jobs": {"enabled": True, "drainGuardIntervalSec": 30},
            "nodes-admin": {"enabled": True},
            "cloud": {"enabled": True},
            "ai-mcp": {"enabled": True},
        },
    },
}


def resolve_plugins_config_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_path = os.environ.get("REXP_PLUGINS_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "rexp" / "plugins.yaml"
    return Path.home() / ".config" / "rexp" / "plugins.yaml"


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class PluginRegistry:
    """Loads, validates, merges, and hot-reloads declarative plugin manifests."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        inline_overrides: Mapping[str, Any] | None = None,
        entry_point_group: str = "rexp.plugins",
    ) -> None:
        self._lock = threading.RLock()
        self.config_path = resolve_plugins_config_path(config_path)
        self._explicit_path = config_path is not None or bool(os.environ.get("REXP_PLUGINS_CONFIG", "").strip())
        self._inline_overrides = copy.deepcopy(dict(inline_overrides)) if inline_overrides else {}
        self._runtime_patches: dict[str, Any] = {}
        self.entry_point_group = entry_point_group
        self._manifest: dict[str, Any] = copy.deepcopy(DEFAULT_PLUGIN_MANIFEST)
        self._errors: list[dict[str, Any]] = []
        self._loaded_from_file: bool = False
        self._has_valid_manifest: bool = False
        self.load()

    def _apply_load(self, *, is_reload: bool) -> dict[str, Any]:
        """Parse and validate manifest with fail-closed startup & non-downgrading hot-reload."""
        with self._lock:
            merged = copy.deepcopy(DEFAULT_PLUGIN_MANIFEST)
            errors: list[dict[str, Any]] = []
            loaded_file = False

            if self.config_path.is_file():
                try:
                    raw_text = self.config_path.read_text(encoding="utf-8")
                    parsed = yaml.safe_load(raw_text)
                    if parsed is None:
                        parsed = {}
                    if not isinstance(parsed, Mapping):
                        errors.append({
                            "code": "INVALID_MANIFEST_ROOT",
                            "path": str(self.config_path),
                            "message": "Plugin manifest root must be a YAML mapping",
                        })
                    else:
                        schema_ver = parsed.get("schemaVersion", 1)
                        if isinstance(schema_ver, bool) or schema_ver != 1:
                            errors.append({
                                "code": "UNSUPPORTED_SCHEMA_VERSION",
                                "path": str(self.config_path),
                                "message": f"Unsupported schemaVersion={schema_ver!r}; expected 1",
                            })
                        else:
                            plugins_sec = parsed.get("plugins")
                            auth_sec = parsed.get("auth")
                            monitoring_sec = parsed.get("monitoring")
                            if plugins_sec is not None and not isinstance(plugins_sec, Mapping):
                                errors.append({
                                    "code": "INVALID_PLUGINS_SECTION",
                                    "path": str(self.config_path),
                                    "message": "`plugins` section must be a mapping",
                                })
                            elif auth_sec is not None and not isinstance(auth_sec, Mapping):
                                errors.append({
                                    "code": "INVALID_AUTH_SECTION",
                                    "path": str(self.config_path),
                                    "message": "`auth` section must be a mapping",
                                })
                            elif monitoring_sec is not None and not isinstance(monitoring_sec, Mapping):
                                errors.append({
                                    "code": "INVALID_MONITORING_SECTION",
                                    "path": str(self.config_path),
                                    "message": "`monitoring` section must be a mapping",
                                })
                            else:
                                merged = _deep_merge(merged, parsed)
                                loaded_file = True
                except Exception as exc:
                    errors.append({
                        "code": "MANIFEST_PARSE_ERROR",
                        "path": str(self.config_path),
                        "message": str(exc),
                    })
            elif self._explicit_path:
                errors.append({
                    "code": "MANIFEST_NOT_FOUND",
                    "path": str(self.config_path),
                    "message": f"Explicit plugin manifest file not found: {self.config_path}",
                })

            if errors:
                # Hot-reload failure preserves last known valid manifest (never downgrades auth to `none`)
                if is_reload and self._has_valid_manifest:
                    self._errors = errors
                    return self.status()
                # Startup failure or missing explicit manifest enters strict fail-closed auth strategy
                if self._inline_overrides:
                    merged = _deep_merge(merged, self._inline_overrides)
                auth_map = dict(merged.get("auth")) if isinstance(merged.get("auth"), Mapping) else {}
                auth_map["strategy"] = "__invalid_manifest__"
                merged["auth"] = auth_map
                self._manifest = merged
                self._errors = errors
                self._loaded_from_file = False
                self._has_valid_manifest = False
                return self.status()

            if self._inline_overrides:
                merged = _deep_merge(merged, self._inline_overrides)
            if loaded_file:
                self._runtime_patches.clear()
            elif self._runtime_patches:
                merged = _deep_merge(merged, self._runtime_patches)

            self._manifest = merged
            self._errors = []
            self._loaded_from_file = loaded_file
            self._has_valid_manifest = True
            return self.status()

    def load(self) -> dict[str, Any]:
        """Initial startup load of user YAML manifest (fail-closed on error or missing explicit path)."""
        return self._apply_load(is_reload=False)

    def reload(self) -> dict[str, Any]:
        """Reread user YAML manifest on demand without downgrading a previously valid manifest."""
        return self._apply_load(is_reload=True)

    def get_manifest(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._manifest)

    def get_plugin_config(self, category: str, plugin_id: str) -> dict[str, Any]:
        with self._lock:
            cat = self._manifest.get("plugins", {}).get(category, {})
            if isinstance(cat, Mapping):
                cfg = cat.get(plugin_id, {})
                if isinstance(cfg, Mapping):
                    return copy.deepcopy(dict(cfg))
            return {}

    def is_enabled(self, category: str, plugin_id: str, default: bool = True) -> bool:
        cfg = self.get_plugin_config(category, plugin_id)
        if "enabled" in cfg:
            return bool(cfg["enabled"])
        return default

    def set_plugin_config(self, category: str, plugin_id: str, patch: Mapping[str, Any], *, persist: bool = False) -> dict[str, Any]:
        with self._lock:
            plugins = self._manifest.setdefault("plugins", {})
            cat = plugins.setdefault(category, {})
            existing = dict(cat.get(plugin_id, {})) if isinstance(cat.get(plugin_id), Mapping) else {}
            updated = _deep_merge(existing, patch)
            cat[plugin_id] = updated
            # Keep runtime patches separate from startup overrides so reload() from disk wins
            rt_plugins = self._runtime_patches.setdefault("plugins", {})
            rt_cat = rt_plugins.setdefault(category, {})
            rt_cat[plugin_id] = copy.deepcopy(updated)
            if persist:
                self.save()
            return copy.deepcopy(updated)

    def save(self) -> Path:
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
            tmp.write_text(
                yaml.safe_dump(self._manifest, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            tmp.replace(self.config_path)
            self._loaded_from_file = True
            return self.config_path

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schemaVersion": self._manifest.get("schemaVersion", 1),
                "configPath": str(self.config_path),
                "loadedFromFile": self._loaded_from_file,
                "valid": len(self._errors) == 0,
                "errors": list(self._errors),
            }

    def discover_entry_points(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Discover external plugins registered via `rexp.plugins` entry points.

        Each entry point may return either:
        - A dict `{"kind": "provider"|"collector"|"module"|"scheduler"|"auth", "plugin": obj}`
        - An object with a `.plugin_kind` attribute (e.g. `"module"`)
        - A zero-arg callable returning either of the above.
        """
        discovered: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        try:
            eps = importlib_metadata.entry_points()
            selected = eps.select(group=self.entry_point_group) if hasattr(eps, "select") else eps.get(self.entry_point_group, [])
        except Exception as exc:
            return [], [{"entryPoint": self.entry_point_group, "error": str(exc)}]

        for ep in selected:
            try:
                loaded = ep.load()
                if callable(loaded) and not hasattr(loaded, "id"):
                    loaded = loaded()
                if isinstance(loaded, Mapping) and "plugin" in loaded and "kind" in loaded:
                    discovered.append({"name": ep.name, "kind": str(loaded["kind"]), "plugin": loaded["plugin"]})
                elif hasattr(loaded, "plugin_kind") and hasattr(loaded, "id"):
                    discovered.append({"name": ep.name, "kind": str(getattr(loaded, "plugin_kind")), "plugin": loaded})
                else:
                    errors.append({
                        "entryPoint": ep.name,
                        "error": "Entry point must return a plugin with `.plugin_kind` and `.id` or `{'kind', 'plugin'}`",
                    })
            except Exception as exc:
                errors.append({"entryPoint": ep.name, "error": str(exc)})
        return discovered, errors
