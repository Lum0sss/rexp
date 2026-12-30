"""Declarative YAML/JSON plugin manifest loader (`schemaVersion: 1`) + entry_points discovery.

Merge order (lowest -> highest precedence):
1. Bundled `DEFAULT_PLUGIN_MANIFEST`
2. Startup `--config` file (`base_config_path`, reloadable from disk)
3. Programmatic `inline_overrides` (`config_dict`)
4. Explicit user override file (`--plugins-config` / `REXP_PLUGINS_CONFIG`), OR
   non-secret runtime overlay (`runtime_overrides_path` when `--config` is authoritative), OR
   default `~/.config/rexp/plugins.yaml` when neither `--config` nor `--plugins-config` is given
5. In-memory runtime patches (`set_plugin_config`, cleared on successful disk `reload()`)
6. Ephemeral CLI flags (`cli_overrides`, e.g. `--mock` — NEVER persisted by `save()`)
"""
from __future__ import annotations

import copy
from importlib import metadata as importlib_metadata
import ipaddress
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping
import yaml

from rexp.hub.kernel.contracts import _is_secret_key_name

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
                "trustedProxies": ["127.0.0.1", "::1"],
                "sharedSecretHeader": "",
                "sharedSecret": "",
                "userHeader": "x-auth-request-user",
                "fallbackUserHeader": "x-forwarded-user",
                "emailHeader": "x-auth-request-email",
                "groupsHeader": "x-auth-request-groups",
                "adminGroups": ["admin"],
                "writerGroups": [],
            },
        },
        "schedulers": {
            "slurm": {"enabled": True},
            "cuda-checkpoint": {"enabled": True},
        },
        "providers": {
            "static-ssh": {"enabled": True, "hosts": []},
            "slurm-nodes": {"enabled": True},
            "mock": {"enabled": False, "intervalMs": 2000},
            "autodl": {"enabled": True},
            "scnet": {"enabled": True},
            "mornai": {"enabled": True},
            "colab": {"enabled": True},
        },
        "collectors": {
            "nvidia-smi": {"enabled": True, "intervalMs": 2000, "processPollMs": 10000},
            "hygon-dcu": {"enabled": True, "intervalMs": 2000},
            "linux-cpu": {"enabled": True, "intervalMs": 2000},
            "win-cpu": {"enabled": True, "intervalMs": 2000},
            "health-probe": {"enabled": True},
        },
        "modules": {
            "monitor": {
                "enabled": True,
                "idleUtilThreshold": 5,
                "idleMemMiBThreshold": 500,
                "stallThresholdMinutes": 30,
                "zoneLabels": {},
            },
            "health": {"enabled": True},
            "jobs": {
                "enabled": True,
                "drainGuardIntervalSec": 30,
                "externalFreeMemMiB": 16384,
                "externalFreeMemPct": 75,
                "externalMaxSmPct": 5,
                "externalMaxMemPct": 5,
                "externalMaxUtil": 5,
                "externalThresholdOverrides": {},
                "stageDir": "",
                "stageListenHost": "127.0.0.1",
                "stageListenPort": 0,
                "maxStageBytes": 268435456,
                "stageTtlSeconds": 604800,
                "stageBaseUrl": "",
                "stageInsecureTls": False,
                "nodeEnvironments": {},
                "envProbeTtlSeconds": 300,
            },
            "nodes-admin": {"enabled": True},
            "cloud": {
                "enabled": True,
                "slurmCloud": {
                    "enabled": False,
                    "clusterName": "rexp",
                    "partition": "zone-cloud",
                    "controllerHost": "",
                    "controllerIp": "",
                    "slurmctldPort": 6817,
                    "slurmdPort": 6818,
                    "portRange": [16818, 16899],
                    "sshConfigPath": "",
                    "sshKey": "",
                    "jumpHost": "",
                    "forceJumpHost": False,
                    "grantContainerRoot": False,
                    "containerRootUsers": [],
                    "hubStageForwardPort": 16800,
                    "hubLocalHost": "127.0.0.1",
                    "hubLocalPort": 0,
                    "slurmConfPath": "/etc/slurm/slurm.conf",
                    "gresConfPath": "/etc/slurm/gres.conf",
                    "slurmKeyPath": "/etc/slurm/slurm.key",
                    "debBundlePath": "",
                    "syncUsers": [],
                    "autoAttachProviders": [],
                    "reconcileIntervalSeconds": 60,
                    "useSudo": True,
                    "sudoBin": "sudo",
                    "scontrolBin": "scontrol",
                    "sshBin": "ssh",
                    "scpBin": "scp",
                    "hubConfigPath": "",
                },
            },
            "ai-mcp": {"enabled": True},
            "colab": {"enabled": True},
            "preemption": {"enabled": True},
            "zones": {
                "enabled": True,
                "defaultMountPath": "/mnt/zone-shared",
                "cacheTtlSeconds": 30,
                "maxEntries": 100,
                "zones": {},
            },
            "account-bindings": {
                "enabled": True,
                "privilegedUsernames": [],
            },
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
        if v is None and isinstance(out.get(k), dict):
            # Coerce empty YAML mapping nodes (`foo:` -> None) into empty dict rather than wiping structure
            continue
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


_JOBS_SM_KEYS = ("externalMaxSmPct", "external_max_sm_pct", "maxSmPct", "max_sm_pct")
_JOBS_LEGACY_UTIL_KEYS = ("externalMaxUtil", "external_max_util", "maxUtil", "max_util")


def _sync_jobs_threshold_aliases_dict(dst_jobs: dict[str, Any], ov_jobs: Mapping[str, Any]) -> None:
    """Keep legacy `externalMaxUtil` and canonical `externalMaxSmPct` aligned across config layers."""
    ov_sm_key = next((k for k in _JOBS_SM_KEYS if k in ov_jobs), None)
    ov_util_key = next((k for k in _JOBS_LEGACY_UTIL_KEYS if k in ov_jobs), None)
    if ov_util_key is not None and ov_sm_key is None:
        dst_jobs["externalMaxSmPct"] = copy.deepcopy(ov_jobs[ov_util_key])
    elif ov_sm_key is not None and ov_util_key is None:
        dst_jobs["externalMaxUtil"] = copy.deepcopy(ov_jobs[ov_sm_key])


def resolve_secret_value(val: Any, *, key_name: str | None = None) -> Any:
    """Resolve `env:VAR` or `file:/path` secret references strictly for secret-shaped keys without mutating source layers."""
    if isinstance(val, str):
        if key_name is None or not _is_secret_key_name(key_name):
            return val
        if val.startswith("env:") and len(val) > 4:
            var_name = val[4:].strip()
            if var_name:
                return os.environ.get(var_name, "")
        elif val.startswith("file:") and len(val) > 5:
            file_path = val[5:].strip()
            if file_path:
                try:
                    return Path(file_path).expanduser().read_text(encoding="utf-8").strip()
                except OSError:
                    return ""
        return val
    if isinstance(val, Mapping):
        return {k: resolve_secret_value(v, key_name=str(k)) for k, v in val.items()}
    if isinstance(val, list):
        return [resolve_secret_value(item, key_name=key_name) for item in val]
    return val


def _strip_secret_keys(obj: Any) -> Any:
    """Return a deep copy with secret-shaped keys removed so secrets never leak across files."""
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if _is_secret_key_name(str(k)):
                continue
            out[k] = _strip_secret_keys(v)
        return out
    if isinstance(obj, list):
        return [_strip_secret_keys(item) for item in obj]
    return copy.deepcopy(obj)


def _strip_inherited_secrets(
    payload: Any,
    *owned_layers: Any,
) -> Any:
    """Strip secret keys from `payload` unless explicitly owned by at least one layer in `owned_layers`."""
    if isinstance(payload, Mapping):
        owned_maps = [layer for layer in owned_layers if isinstance(layer, Mapping)]
        out: dict[str, Any] = {}
        for k, v in payload.items():
            if _is_secret_key_name(str(k)) and not any(k in layer for layer in owned_maps):
                continue
            next_owned = [layer[k] for layer in owned_maps if k in layer]
            out[k] = _strip_inherited_secrets(v, *next_owned)
        return out
    if isinstance(payload, list):
        if any(isinstance(layer, list) for layer in owned_layers):
            return copy.deepcopy(payload)
        return [_strip_secret_keys(item) for item in payload]
    return copy.deepcopy(payload)


def _normalize_monitoring_aliases(manifest: dict[str, Any]) -> None:
    """Normalize `monitoring.standbyGraceMs` -> `monitoring.standbyGraceSeconds` when seconds omitted."""
    mon = manifest.get("monitoring")
    if isinstance(mon, dict) and mon.get("standbyGraceMs") is not None:
        try:
            mon["standbyGraceSeconds"] = max(0.0, float(mon["standbyGraceMs"]) / 1000.0)
        except (TypeError, ValueError):
            pass


def _merge_manifest_layer(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = _deep_merge(base, override)
    ov_mon = override.get("monitoring")
    if isinstance(ov_mon, Mapping) and ov_mon.get("standbyGraceMs") is not None and ov_mon.get("standbyGraceSeconds") is None:
        _normalize_monitoring_aliases(merged)
    ov_plugins = override.get("plugins")
    if isinstance(ov_plugins, Mapping):
        ov_modules = ov_plugins.get("modules")
        if isinstance(ov_modules, Mapping):
            ov_jobs = ov_modules.get("jobs")
            if isinstance(ov_jobs, Mapping):
                dst_jobs = merged.get("plugins", {}).get("modules", {}).get("jobs")
                if isinstance(dst_jobs, dict):
                    _sync_jobs_threshold_aliases_dict(dst_jobs, ov_jobs)
    return merged


def _extract_raw_allowed_hosts(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    entries: list[str] = []
    for container in (manifest, manifest.get("server")):
        if isinstance(container, Mapping):
            raw_cfg = container.get("allowedHosts")
            if isinstance(raw_cfg, str):
                entries.extend(p.strip() for p in raw_cfg.split(",") if p.strip())
            elif isinstance(raw_cfg, (list, tuple, set)):
                entries.extend(str(p).strip() for p in raw_cfg if str(p).strip())
    return tuple(entries)


def _validate_plugins_mapping(plugins_sec: Any, path_str: str) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if plugins_sec is None:
        return errors
    if not isinstance(plugins_sec, Mapping):
        errors.append({
            "code": "INVALID_PLUGINS_SECTION",
            "path": path_str,
            "message": "`plugins` section must be a mapping",
        })
        return errors
    for cat_name, cat_val in plugins_sec.items():
        if not isinstance(cat_val, Mapping):
            errors.append({
                "code": "INVALID_PLUGIN_CATEGORY",
                "path": path_str,
                "message": f"`plugins.{cat_name}` must be a mapping",
            })
            continue
        for pid, pcfg in cat_val.items():
            if pcfg is not None and not isinstance(pcfg, Mapping):
                errors.append({
                    "code": "INVALID_PLUGIN_CONFIG",
                    "path": path_str,
                    "message": f"`plugins.{cat_name}.{pid}` must be a mapping",
                })
    return errors


def _validate_trusted_proxies_entries(raw: Any, path_str: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(p).strip() for p in raw if str(p).strip()]
    else:
        return [{
            "code": "INVALID_TRUSTED_PROXIES",
            "path": path_str,
            "message": "`plugins.auth.forward-auth.trustedProxies` must be a list or comma-separated string",
        }]
    errs: list[dict[str, Any]] = []
    for item in items:
        if item.lower() == "testclient":
            continue
        try:
            ipaddress.ip_network(item, strict=False)
        except ValueError:
            errs.append({
                "code": "INVALID_TRUSTED_PROXY_CIDR",
                "path": path_str,
                "message": f"Invalid trustedProxies CIDR/IP entry: {item!r}",
            })
    return errs


def _validate_manifest_dict(parsed: Any, path_str: str) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not isinstance(parsed, Mapping):
        errors.append({
            "code": "INVALID_MANIFEST_ROOT",
            "path": path_str,
            "message": "Plugin manifest root must be a mapping",
        })
        return errors
    schema_ver = parsed.get("schemaVersion", 1)
    if isinstance(schema_ver, bool) or schema_ver != 1:
        errors.append({
            "code": "UNSUPPORTED_SCHEMA_VERSION",
            "path": path_str,
            "message": f"Unsupported schemaVersion={schema_ver!r}; expected 1",
        })
        return errors
    plugins_sec = parsed.get("plugins")
    auth_sec = parsed.get("auth")
    monitoring_sec = parsed.get("monitoring")
    plugin_errs = _validate_plugins_mapping(plugins_sec, path_str)
    if plugin_errs:
        errors.extend(plugin_errs)
    if auth_sec is not None and not isinstance(auth_sec, Mapping):
        errors.append({
            "code": "INVALID_AUTH_SECTION",
            "path": path_str,
            "message": "`auth` section must be a mapping",
        })
    if monitoring_sec is not None and not isinstance(monitoring_sec, Mapping):
        errors.append({
            "code": "INVALID_MONITORING_SECTION",
            "path": path_str,
            "message": "`monitoring` section must be a mapping",
        })
    if not errors and isinstance(plugins_sec, Mapping):
        auth_plugins = plugins_sec.get("auth")
        if isinstance(auth_plugins, Mapping):
            fa = auth_plugins.get("forward-auth")
            if isinstance(fa, Mapping) and "trustedProxies" in fa:
                errors.extend(_validate_trusted_proxies_entries(fa.get("trustedProxies"), path_str))
    return errors


def _read_manifest_file(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            parsed = json.loads(raw_text) if raw_text.strip() else {}
        else:
            parsed = yaml.safe_load(raw_text)
            if parsed is None:
                parsed = {}
    except Exception as exc:
        return None, [{
            "code": "MANIFEST_PARSE_ERROR",
            "path": str(path),
            "message": str(exc),
        }]
    errs = _validate_manifest_dict(parsed, str(path))
    if errs:
        return None, errs
    return copy.deepcopy(dict(parsed)), []


class PluginRegistry:
    """Loads, validates, merges, and hot-reloads declarative plugin manifests."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        base_config_path: str | Path | None = None,
        runtime_overrides_path: str | Path | None = None,
        inline_overrides: Mapping[str, Any] | None = None,
        cli_overrides: Mapping[str, Any] | None = None,
        entry_point_group: str = "rexp.plugins",
    ) -> None:
        self._lock = threading.RLock()
        self._base_config_path: Path | None = Path(base_config_path).expanduser() if base_config_path else None
        self._explicit_plugins_path = config_path is not None or bool(os.environ.get("REXP_PLUGINS_CONFIG", "").strip())
        if self._base_config_path is not None and not self._explicit_plugins_path:
            # `--config` is authoritative: NEVER auto-load or shadow with `~/.config/rexp/plugins.yaml`!
            self._plugins_config_path: Path | None = None
            self.config_path = self._base_config_path
            self._explicit_path = True
            self._runtime_overlay_path: Path | None = (
                Path(runtime_overrides_path).expanduser()
                if runtime_overrides_path is not None
                else (self._base_config_path.parent / f".{self._base_config_path.stem}.runtime-overrides.yaml")
            )
        else:
            self._plugins_config_path = resolve_plugins_config_path(config_path)
            self.config_path = self._plugins_config_path
            self._explicit_path = self._explicit_plugins_path or (self._base_config_path is not None)
            self._runtime_overlay_path = None
        self._inline_overrides = copy.deepcopy(dict(inline_overrides)) if inline_overrides else {}
        self._cli_overrides = copy.deepcopy(dict(cli_overrides)) if cli_overrides else {}
        self._base_file_manifest: dict[str, Any] = {}
        self._runtime_overlay_manifest: dict[str, Any] = {}
        self._runtime_patches: dict[str, Any] = {}
        self._runtime_replaced_plugins: set[tuple[str, str]] = set()
        self._file_manifest: dict[str, Any] = {}
        self._ever_loaded_paths: set[Path] = set()
        self.entry_point_group = entry_point_group
        self._manifest: dict[str, Any] = copy.deepcopy(DEFAULT_PLUGIN_MANIFEST)
        self._cached_allowed_hosts: tuple[str, ...] = ()
        self._errors: list[dict[str, Any]] = []
        self._loaded_from_file: bool = False
        self._has_valid_manifest: bool = False
        self.load()

    def _refresh_cached_fields_locked(self) -> None:
        self._cached_allowed_hosts = _extract_raw_allowed_hosts(self._manifest)

    def _apply_runtime_patches_locked(self, base: dict[str, Any]) -> dict[str, Any]:
        merged = _merge_manifest_layer(base, self._runtime_patches) if self._runtime_patches else copy.deepcopy(base)
        if self._runtime_replaced_plugins:
            rt_plugins = self._runtime_patches.get("plugins")
            if isinstance(rt_plugins, Mapping):
                dst_plugins = merged.setdefault("plugins", {})
                if isinstance(dst_plugins, dict):
                    for cat, pid in self._runtime_replaced_plugins:
                        rt_cat = rt_plugins.get(cat)
                        if isinstance(rt_cat, Mapping) and pid in rt_cat:
                            dst_cat = dst_plugins.setdefault(cat, {})
                            if isinstance(dst_cat, dict):
                                dst_cat[pid] = copy.deepcopy(rt_cat[pid])
        return merged

    def _build_runtime_overlay_payload_locked(self) -> dict[str, Any]:
        """Build strictly non-secret, non-auth delta overlay when running under `--config`."""
        overlay = copy.deepcopy(self._runtime_overlay_manifest) if self._runtime_overlay_manifest else {}
        if self._runtime_patches:
            overlay = self._apply_runtime_patches_locked(overlay)
        overlay.pop("auth", None)
        if isinstance(overlay.get("plugins"), dict):
            overlay["plugins"].pop("auth", None)
        cleaned = _strip_secret_keys(overlay)
        cleaned["schemaVersion"] = 1
        return cleaned

    def _build_persistable_manifest_locked(self) -> dict[str, Any]:
        """Build clean persistable manifest excluding ephemeral CLI flags, error sentinels, and inherited secrets."""
        merged = copy.deepcopy(DEFAULT_PLUGIN_MANIFEST)
        if self._base_file_manifest:
            merged = _merge_manifest_layer(merged, self._base_file_manifest)
        if self._inline_overrides:
            merged = _merge_manifest_layer(merged, self._inline_overrides)
        if self._runtime_overlay_manifest:
            merged = _merge_manifest_layer(merged, self._runtime_overlay_manifest)
        if self._file_manifest:
            merged = _merge_manifest_layer(merged, self._file_manifest)
        if self._runtime_patches:
            merged = self._apply_runtime_patches_locked(merged)
        auth_sec = merged.get("auth")
        if isinstance(auth_sec, Mapping) and auth_sec.get("strategy") == "__invalid_manifest__":
            raise RuntimeError("Refusing to persist fail-closed invalid manifest state")
        return merged

    def _apply_load(self, *, is_reload: bool) -> dict[str, Any]:
        """Parse and validate all configured manifest layers with fail-closed startup & non-downgrading hot-reload."""
        with self._lock:
            merged = copy.deepcopy(DEFAULT_PLUGIN_MANIFEST)
            errors: list[dict[str, Any]] = []
            loaded_any_file = False
            parsed_base: dict[str, Any] = {}
            parsed_overlay: dict[str, Any] = {}
            parsed_file: dict[str, Any] = {}
            newly_loaded_paths: set[Path] = set()

            # 1. Reloadable `--config` base file
            if self._base_config_path is not None:
                if self._base_config_path.is_file():
                    data, errs = _read_manifest_file(self._base_config_path)
                    if errs:
                        errors.extend(errs)
                    elif data is not None:
                        parsed_base = data
                        merged = _merge_manifest_layer(merged, parsed_base)
                        loaded_any_file = True
                        newly_loaded_paths.add(self._base_config_path)
                else:
                    errors.append({
                        "code": "MANIFEST_NOT_FOUND",
                        "path": str(self._base_config_path),
                        "message": f"Hub config file not found: {self._base_config_path}",
                    })

            # 2. Programmatic inline overrides (validate schema too!)
            if self._inline_overrides:
                inline_errs = _validate_manifest_dict(self._inline_overrides, "<inline_overrides>")
                if inline_errs:
                    errors.extend(inline_errs)
                else:
                    merged = _merge_manifest_layer(merged, self._inline_overrides)

            # 3a. Non-secret runtime overlay (when `--config` is authoritative without `--plugins-config`)
            if self._runtime_overlay_path is not None and self._runtime_overlay_path.is_file():
                ov_data, ov_errs = _read_manifest_file(self._runtime_overlay_path)
                if ov_errs:
                    errors.extend(ov_errs)
                elif ov_data is not None:
                    ov_clean = _strip_secret_keys(ov_data)
                    ov_clean.pop("auth", None)
                    if isinstance(ov_clean.get("plugins"), dict):
                        ov_clean["plugins"].pop("auth", None)
                    parsed_overlay = ov_clean
                    merged = _merge_manifest_layer(merged, parsed_overlay)

            # 3b. Explicit `--plugins-config` or default `~/.config/rexp/plugins.yaml` (when no `--config`)
            if self._plugins_config_path is not None:
                if self._plugins_config_path.is_file():
                    f_data, f_errs = _read_manifest_file(self._plugins_config_path)
                    if f_errs:
                        errors.extend(f_errs)
                    elif f_data is not None:
                        parsed_file = f_data
                        merged = _merge_manifest_layer(merged, parsed_file)
                        loaded_any_file = True
                        newly_loaded_paths.add(self._plugins_config_path)
                elif self._explicit_plugins_path or (self._plugins_config_path in self._ever_loaded_paths):
                    # Strict non-downgrading invariant: once a manifest file loaded (even default path),
                    # its disappearance on reload MUST fail cleanly instead of downgrading auth to `none`.
                    errors.append({
                        "code": "MANIFEST_NOT_FOUND",
                        "path": str(self._plugins_config_path),
                        "message": f"Plugin manifest file not found: {self._plugins_config_path}",
                    })

            if errors:
                if is_reload and self._has_valid_manifest:
                    self._errors = errors
                    return self.status()
                if self._cli_overrides:
                    merged = _merge_manifest_layer(merged, self._cli_overrides)
                auth_map = dict(merged.get("auth")) if isinstance(merged.get("auth"), Mapping) else {}
                auth_map["strategy"] = "__invalid_manifest__"
                merged["auth"] = auth_map
                self._manifest = resolve_secret_value(merged)
                self._refresh_cached_fields_locked()
                self._errors = errors
                self._loaded_from_file = False
                self._has_valid_manifest = False
                return self.status()

            self._base_file_manifest = parsed_base
            self._runtime_overlay_manifest = parsed_overlay
            self._file_manifest = parsed_file
            self._ever_loaded_paths.update(newly_loaded_paths)
            if loaded_any_file:
                self._runtime_patches.clear()
                self._runtime_replaced_plugins.clear()
            elif self._runtime_patches:
                merged = self._apply_runtime_patches_locked(merged)
            if self._cli_overrides:
                merged = _merge_manifest_layer(merged, self._cli_overrides)

            self._manifest = resolve_secret_value(merged)
            self._refresh_cached_fields_locked()
            self._errors = []
            self._loaded_from_file = loaded_any_file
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

    def get_allowed_hosts_raw(self) -> tuple[str, ...]:
        """Return cached allowedHosts entries without deep-copying the manifest."""
        with self._lock:
            return self._cached_allowed_hosts

    def get_plugin_config(self, category: str, plugin_id: str) -> dict[str, Any]:
        with self._lock:
            cat = self._manifest.get("plugins", {}).get(category, {})
            if isinstance(cat, Mapping):
                cfg = cat.get(plugin_id, {})
                if isinstance(cfg, Mapping):
                    return copy.deepcopy(dict(cfg))
            return {}

    def has_explicit_plugin_config(self, category: str, plugin_id: str, key: str) -> bool:
        """Return True if `plugins.<category>.<plugin_id>.<key>` was explicitly configured outside defaults."""
        with self._lock:
            for layer in (
                self._runtime_patches,
                self._file_manifest,
                self._runtime_overlay_manifest,
                self._inline_overrides,
                self._base_file_manifest,
            ):
                if not isinstance(layer, Mapping):
                    continue
                plugins_sec = layer.get("plugins")
                if not isinstance(plugins_sec, Mapping):
                    continue
                cat_sec = plugins_sec.get(category)
                if not isinstance(cat_sec, Mapping):
                    continue
                plug_sec = cat_sec.get(plugin_id)
                if isinstance(plug_sec, Mapping) and key in plug_sec:
                    return True
            return False

    def is_enabled(self, category: str, plugin_id: str, default: bool = True) -> bool:
        cfg = self.get_plugin_config(category, plugin_id)
        if "enabled" in cfg:
            return bool(cfg["enabled"])
        return default

    def set_plugin_config(
        self,
        category: str,
        plugin_id: str,
        patch: Mapping[str, Any],
        *,
        persist: bool = False,
        replace: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if persist and self._errors:
                raise RuntimeError("Refusing to save plugin manifest while validation errors exist")
            base_auth = self._manifest.get("auth")
            if isinstance(base_auth, Mapping) and base_auth.get("strategy") == "__invalid_manifest__":
                raise RuntimeError("Refusing to persist fail-closed invalid manifest state")

            # Keep `_runtime_patches` strictly as a pure sparse delta layer so unchanged
            # `--config` / default keys and inherited secrets are NEVER copied into it.
            rt_plugins = self._runtime_patches.setdefault("plugins", {})
            rt_cat = rt_plugins.setdefault(category, {})
            if replace:
                rt_cat[plugin_id] = copy.deepcopy(dict(patch))
                self._runtime_replaced_plugins.add((category, plugin_id))
            else:
                existing_delta = rt_cat.get(plugin_id)
                if isinstance(existing_delta, Mapping):
                    updated_delta = _deep_merge(dict(existing_delta), patch)
                else:
                    updated_delta = copy.deepcopy(dict(patch))
                if category == "modules" and plugin_id == "jobs":
                    _sync_jobs_threshold_aliases_dict(updated_delta, patch)
                rt_cat[plugin_id] = updated_delta

            # Recompute active manifest with cli_overrides re-layered strictly on top
            active_manifest = self._build_persistable_manifest_locked()
            if self._cli_overrides:
                active_manifest = _merge_manifest_layer(active_manifest, self._cli_overrides)
            self._manifest = resolve_secret_value(active_manifest)
            self._refresh_cached_fields_locked()
            if persist:
                self.save()
            return copy.deepcopy(self.get_plugin_config(category, plugin_id))

    def _atomic_write_yaml_locked(self, target_path: Path, payload: Mapping[str, Any]) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target_path.parent),
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_path = tf.name
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
                tf.write(serialized)
                tf.flush()
                try:
                    os.fsync(tf.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, target_path)
            tmp_path = None
            try:
                os.chmod(target_path, 0o600)
            except OSError:
                pass
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def save(self) -> Path:
        with self._lock:
            if self._errors:
                raise RuntimeError("Refusing to save plugin manifest while validation errors exist")
            if self._runtime_overlay_path is not None:
                # `--config` is authoritative: persist ONLY non-secret, non-auth delta overlay to runtime overlay path.
                overlay_payload = self._build_runtime_overlay_payload_locked()
                self._atomic_write_yaml_locked(self._runtime_overlay_path, overlay_payload)
                self._runtime_overlay_manifest = copy.deepcopy(overlay_payload)
                self._runtime_patches.clear()
                self._runtime_replaced_plugins.clear()
                return self._runtime_overlay_path

            target_path = self._plugins_config_path or self.config_path
            if self._base_file_manifest:
                # Both `--config` and explicit `--plugins-config` are active:
                # compute owned_layer strictly from (`_file_manifest` + `_runtime_patches`)
                # WITHOUT flattening `_base_file_manifest` or `_inline_overrides`, and strip any
                # secret key not explicitly provided in `_file_manifest` or `_runtime_patches`.
                owned_layer = (
                    self._apply_runtime_patches_locked(self._file_manifest)
                    if self._runtime_patches
                    else copy.deepcopy(self._file_manifest)
                )
                payload = _strip_inherited_secrets(owned_layer, self._file_manifest, self._runtime_patches)
                payload.setdefault("schemaVersion", 1)
            else:
                full_payload = self._build_persistable_manifest_locked()
                payload = _strip_inherited_secrets(full_payload, self._file_manifest, self._runtime_patches)
            self._atomic_write_yaml_locked(target_path, payload)
            self._file_manifest = copy.deepcopy(payload)
            self._loaded_from_file = True
            self._ever_loaded_paths.add(target_path)
            self._runtime_patches.clear()
            self._runtime_replaced_plugins.clear()
            return target_path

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
        """Discover external plugins registered via `rexp.plugins` entry points."""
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
