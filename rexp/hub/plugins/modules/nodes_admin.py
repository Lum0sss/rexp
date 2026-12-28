"""Module 4: Static SSH host management, provider hot-reload, and static GPU exclusion."""
from __future__ import annotations

import copy
import re
import threading
from typing import Any, Mapping

from rexp.hub.kernel.contracts import (
    parse_strict_bool,
    parse_strict_int,
    sanitize_event_payload,
    validate_gpu_index,
    validate_slurm_ident,
)
from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ssh_runner import validate_ssh_token

_HOST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_VALID_ACCELERATORS = frozenset({"nvidia", "amd", "rocm", "ascend", "musa", "dcu", "none"})
_MANAGED_HOST_KEYS = frozenset({
    "id", "name", "group", "region", "zone", "local", "alias", "host", "port", "user",
    "jumpHost", "os", "accelerator", "noGpu", "no_gpu", "gpuFilter", "slurmNode",
    "features", "excludedGpus", "excludedGpuReasons", "physicalToSlurmIndex",
    "tags", "note", "enabled", "commandHint",
})
_REDACTED_HOST_PATH_KEYS = frozenset({"keyfile", "key_file", "configfile", "config_file"})


def _strip_sensitive_host_paths(obj: Any) -> Any:
    """Recursively strip local SSH key/config filesystem path keys from HTTP responses."""
    if isinstance(obj, Mapping):
        return {
            k: _strip_sensitive_host_paths(v)
            for k, v in obj.items()
            if str(k).lower() not in _REDACTED_HOST_PATH_KEYS
        }
    if isinstance(obj, list):
        return [_strip_sensitive_host_paths(item) for item in obj]
    return obj

CLOUD_PROVIDER_BLUEPRINTS: list[dict[str, Any]] = []


def _require_admin(req: dict[str, Any]) -> None:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")


def _try_persist(ctx: Any) -> bool:
    try:
        ctx.registry.save()
        return True
    except Exception:
        return False


class NodesAdminModulePlugin:
    id = "nodes-admin"
    name = "Nodes & Plugins Admin"
    version = "0.2.0"
    description = "管理静态局域网/ET 主机列表、静态坏卡屏蔽、热重载算力源插件并查看插件能力矩阵。"

    def __init__(self) -> None:
        self._hosts_lock = threading.Lock()

    def register_routes(self, router: Any, ctx: Any) -> None:
        def list_hosts(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
            hosts = cfg.get("hosts") if isinstance(cfg.get("hosts"), list) else []
            out: list[dict[str, Any]] = []
            for h in hosts:
                if not isinstance(h, Mapping):
                    continue
                ssh_obj = h.get("ssh") if isinstance(h.get("ssh"), Mapping) else {}
                cmd_hint = str(h.get("commandHint") or ssh_obj.get("commandHint") or "")
                out.append(
                    {
                        "id": h.get("id", ""),
                        "name": h.get("name", h.get("id", "")),
                        "group": h.get("group", "局域网 / ET"),
                        "region": h.get("region", ""),
                        "zone": h.get("zone", "zone-a"),
                        "local": bool(h.get("local", False)),
                        "alias": h.get("alias", ""),
                        "host": h.get("host", ""),
                        "port": int(h.get("port") or 22),
                        "user": h.get("user", ""),
                        "jumpHost": h.get("jumpHost", ""),
                        "commandHint": cmd_hint,
                        "os": h.get("os", "linux"),
                        "accelerator": h.get("accelerator", "nvidia"),
                        "noGpu": bool(h.get("noGpu") or h.get("no_gpu") or h.get("accelerator") == "none"),
                        "gpuFilter": h.get("gpuFilter", ""),
                        "slurmNode": h.get("slurmNode", ""),
                        "features": list(h.get("features") or []),
                        "excludedGpus": list(h.get("excludedGpus") or []),
                        "excludedGpuReasons": dict(h.get("excludedGpuReasons") or h.get("excluded_gpu_reasons") or {}),
                        "physicalToSlurmIndex": dict(h.get("physicalToSlurmIndex") or {}),
                        "tags": list(h.get("tags") or []),
                        "note": h.get("note", ""),
                        "enabled": h.get("enabled", True) is not False,
                    }
                )
            return {
                "hosts": out,
                "futureProviders": CLOUD_PROVIDER_BLUEPRINTS,
            }

        def save_host(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            node_id = str(body.get("id") or "").strip()
            name = str(body.get("name") or node_id).strip()
            alias = str(body.get("alias") or "").strip()
            host = str(body.get("host") or "").strip()
            try:
                local = parse_strict_bool(body.get("local"), "local", default=False)
                no_gpu_flag = parse_strict_bool(
                    body.get("noGpu") if "noGpu" in body else body.get("no_gpu"),
                    "noGpu",
                    default=False,
                )
                enabled_flag = parse_strict_bool(body.get("enabled"), "enabled", default=True)
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc

            if not node_id or not _HOST_ID_RE.fullmatch(node_id):
                raise RouteError(400, "节点 ID 必填，必须以字母或数字开头，仅允许字母、数字、点、横线和下划线")
            if not local and not alias and not host:
                raise RouteError(400, "SSH alias、host 或 local 至少填写一项")

            accel = str(body.get("accelerator") or "nvidia").strip().lower()
            if accel not in _VALID_ACCELERATORS:
                raise RouteError(400, f"Unsupported accelerator {accel!r}; allowed: {sorted(_VALID_ACCELERATORS)}")

            raw_slurm_node = str(body.get("slurmNode") or node_id).strip()
            try:
                slurm_node = validate_slurm_ident(raw_slurm_node, label="slurmNode")
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc

            gpu_filter = str(body.get("gpuFilter") or "").strip()
            if gpu_filter:
                try:
                    re.compile(gpu_filter)
                except re.error as exc:
                    raise RouteError(400, f"gpuFilter 正则表达式非法: {exc}") from exc

            raw_excluded = body.get("excludedGpus") or []
            if not isinstance(raw_excluded, list):
                raise RouteError(400, "excludedGpus must be a list of GPU indices")
            raw_features = body.get("features")
            if raw_features is None:
                raw_features = []
            if not isinstance(raw_features, list):
                raise RouteError(400, "features must be a list of strings")
            raw_tags = body.get("tags")
            if raw_tags is None:
                raw_tags = []
            if not isinstance(raw_tags, list):
                raise RouteError(400, "tags must be a list of strings")
            excluded_gpus: list[int] = []
            seen_excl: set[int] = set()
            for item in raw_excluded:
                try:
                    gidx = validate_gpu_index(parse_strict_int(item, "excludedGpus item"))
                except ValueError as exc:
                    raise RouteError(400, str(exc)) from exc
                if gidx not in seen_excl:
                    seen_excl.add(gidx)
                    excluded_gpus.append(gidx)
            excluded_gpus.sort()

            raw_reasons = body.get("excludedGpuReasons") or body.get("excluded_gpu_reasons")
            raw_phys_map = body.get("physicalToSlurmIndex")
            phys_map: dict[str, int] = {}
            seen_slurm_targets: set[int] = set()
            if isinstance(raw_phys_map, dict):
                for pk, pv in raw_phys_map.items():
                    try:
                        p_int = validate_gpu_index(parse_strict_int(pk, "physicalToSlurmIndex key"))
                        s_int = validate_gpu_index(parse_strict_int(pv, "physicalToSlurmIndex value"))
                    except ValueError as exc:
                        raise RouteError(400, f"physicalToSlurmIndex 键值必须为非负整数: {exc}") from exc
                    if p_int not in seen_excl:
                        if s_int in seen_slurm_targets:
                            raise RouteError(400, f"physicalToSlurmIndex 存在重复 Slurm 目标索引 {s_int}")
                        seen_slurm_targets.add(s_int)
                        phys_map[str(p_int)] = s_int

            with self._hosts_lock:
                cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
                existing_hosts = list(cfg.get("hosts") or [])
                prev = next((h for h in existing_hosts if isinstance(h, Mapping) and h.get("id") == node_id), None)

                # Preserve unmanaged fields (keyFile, configFile, password, etc.) from existing host!
                preserved = {
                    k: copy.deepcopy(v)
                    for k, v in (prev or {}).items()
                    if k not in _MANAGED_HOST_KEYS
                }

                prev_reasons = dict((prev or {}).get("excludedGpuReasons") or {})
                merged_reasons = dict(prev_reasons)
                if isinstance(raw_reasons, Mapping):
                    for rk, rv in raw_reasons.items():
                        merged_reasons[str(rk)] = str(rv)
                pruned_reasons = {str(idx): merged_reasons.get(str(idx)) or "hardware_fault" for idx in excluded_gpus}

                entry: dict[str, Any] = {
                    **preserved,
                    "id": node_id,
                    "name": name or node_id,
                    "group": str(body.get("group") or "局域网 / ET").strip() or "局域网 / ET",
                    "region": str(body.get("region") if "region" in body else (prev or {}).get("region") or "").strip(),
                    "zone": str(body.get("zone") or "zone-a").strip() or "zone-a",
                    "os": "windows" if str(body.get("os") or "linux").lower() == "windows" else "linux",
                    "accelerator": accel,
                    "noGpu": bool(no_gpu_flag or accel == "none"),
                    "gpuFilter": gpu_filter,
                    "slurmNode": slurm_node,
                    "features": [str(f).strip() for f in raw_features if str(f).strip()],
                    "excludedGpus": excluded_gpus,
                    "excludedGpuReasons": pruned_reasons,
                    "physicalToSlurmIndex": phys_map,
                    "tags": [str(t).strip() for t in raw_tags if str(t).strip()],
                    "note": str(body.get("note") or ""),
                    "enabled": enabled_flag,
                }
                if "commandHint" in body:
                    hint = str(body.get("commandHint") or "").strip()
                    if hint:
                        entry["commandHint"] = hint
                    else:
                        entry.pop("commandHint", None)
                elif prev and prev.get("commandHint"):
                    entry["commandHint"] = str(prev["commandHint"])

                try:
                    if local:
                        entry["local"] = True
                    elif alias:
                        entry["alias"] = validate_ssh_token(alias, "alias")
                    else:
                        entry["host"] = validate_ssh_token(host, "host")
                        raw_port = body.get("port", 22)
                        port_int = parse_strict_int(raw_port if raw_port not in (None, "") else 22, "port")
                        if not 1 <= port_int <= 65535:
                            raise ValueError(f"SSH port out of range (1..65535): {port_int}")
                        entry["port"] = port_int
                        entry["user"] = validate_ssh_token(str(body.get("user") or "root").strip() or "root", "user")
                    if body.get("jumpHost"):
                        entry["jumpHost"] = validate_ssh_token(str(body["jumpHost"]).strip(), "jumpHost")
                except ValueError as exc:
                    raise RouteError(400, str(exc)) from exc

                hosts = [h for h in existing_hosts if not (isinstance(h, Mapping) and h.get("id") == node_id)]
                hosts.append(entry)
                ctx.registry.set_plugin_config("providers", "static-ssh", {"hosts": hosts}, persist=False)
                persisted = _try_persist(ctx)

            if "static-ssh" in ctx.host.providers and ctx.host.providers["static-ssh"]["enabled"]:
                ctx.host.reload_provider("static-ssh")

            actor = getattr(req.get("user"), "user_id", "admin")
            ctx.store.record_event(
                level="info",
                source="module:nodes-admin",
                node_id=node_id,
                message=f"Saved static host {node_id} (persisted={persisted}) by {actor}",
            )
            # Recursively sanitize unmanaged secret fields and local filesystem paths (including nested ssh.*)
            safe_host = _strip_sensitive_host_paths(sanitize_event_payload(entry))
            return {"ok": True, "host": safe_host, "persisted": persisted}

        def delete_host(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            node_id = req["params"]["id"]
            with self._hosts_lock:
                cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
                hosts = [h for h in (cfg.get("hosts") or []) if not (isinstance(h, Mapping) and h.get("id") == node_id)]
                ctx.registry.set_plugin_config("providers", "static-ssh", {"hosts": hosts}, persist=False)
                persisted = _try_persist(ctx)
            if "static-ssh" in ctx.host.providers and ctx.host.providers["static-ssh"]["enabled"]:
                ctx.host.reload_provider("static-ssh")
            actor = getattr(req.get("user"), "user_id", "admin")
            ctx.store.record_event(
                level="warn",
                source="module:nodes-admin",
                node_id=node_id,
                message=f"Deleted static host {node_id} (persisted={persisted}) by {actor}",
            )
            return {"ok": True, "id": node_id, "persisted": persisted}

        def reload_provider(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            provider_id = req["params"]["id"]
            plugins = ctx.host.reload_provider(provider_id)
            return {"ok": True, "plugins": plugins}

        def exclude_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            node_id = req["params"]["nodeId"]
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            raw_idxs = body.get("excludedGpus")
            if not isinstance(raw_idxs, list):
                raise RouteError(400, "excludedGpus must be a list of GPU indices")
            clean_idxs: list[int] = []
            for item in raw_idxs:
                try:
                    clean_idxs.append(validate_gpu_index(parse_strict_int(item, "excludedGpus item")))
                except ValueError as exc:
                    raise RouteError(400, str(exc)) from exc
            reasons = body.get("reasons") if isinstance(body.get("reasons"), dict) else {}

            with self._hosts_lock:
                updated = ctx.store.set_node_excluded_gpus(node_id, clean_idxs, reasons)
                if not updated:
                    raise RouteError(404, f"Node not found: {node_id}")

                # Sync excludedGpus & pruned reasons back into static-ssh host config atomically!
                cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
                hosts = list(cfg.get("hosts") or [])
                changed_static = False
                for i, h in enumerate(hosts):
                    if isinstance(h, Mapping) and (h.get("id") == node_id or h.get("slurmNode") == node_id):
                        h_copy = dict(h)
                        h_copy["excludedGpus"] = list(updated["excludedGpus"])
                        h_copy["excludedGpuReasons"] = dict(updated["excludedGpuReasons"])
                        h_copy["physicalToSlurmIndex"] = dict(updated.get("physicalToSlurmIndex") or {})
                        hosts[i] = h_copy
                        changed_static = True
                persisted = False
                if changed_static:
                    ctx.registry.set_plugin_config("providers", "static-ssh", {"hosts": hosts}, persist=False)
                    persisted = _try_persist(ctx)

            actor = getattr(req.get("user"), "user_id", "admin")
            ctx.store.record_event(
                level="warn",
                source="module:nodes-admin",
                node_id=node_id,
                message=f"Updated excludedGpus={updated['excludedGpus']} on {node_id} (persisted={persisted}) by {actor}",
            )
            return {
                "ok": True,
                "nodeId": node_id,
                "excludedGpus": updated["excludedGpus"],
                "excludedGpuReasons": updated["excludedGpuReasons"],
                "persisted": persisted,
            }

        router.get("/api/plugins/nodes-admin/hosts", list_hosts)
        router.post("/api/plugins/nodes-admin/hosts", save_host)
        router.delete("/api/plugins/nodes-admin/hosts/:id", delete_host)
        router.post("/api/plugins/nodes-admin/providers/:id/reload", reload_provider)
        router.post("/api/plugins/nodes-admin/nodes/:nodeId/exclude-gpu", exclude_gpu)
