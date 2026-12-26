"""Module 4: Static SSH host management, provider hot-reload, and static GPU exclusion."""
from __future__ import annotations

import re
from typing import Any

from rexp.hub.kernel.host import RouteError
from rexp.hub.kernel.ssh_runner import validate_ssh_token

_HOST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

CLOUD_PROVIDER_BLUEPRINTS = [
    {
        "id": "autodl",
        "name": "AutoDL (Pro & Standard)",
        "description": "云端弹性实例、余额/账单、开关机/无卡开机与释放。",
        "plannedCapabilities": {
            "listInstances": True,
            "market": True,
            "billing": True,
            "power": True,
            "release": True,
            "nonGpu": True,
        },
    },
    {
        "id": "scnet",
        "name": "SCNet (国家超算互联网 DCU/HPC)",
        "description": "国家超算互联网 AK/SK Notebook 实例查询与启停释放。",
        "plannedCapabilities": {
            "listInstances": True,
            "market": True,
            "power": True,
            "release": True,
        },
    },
    {
        "id": "mornai",
        "name": "MornAI (晨涧云)",
        "description": "按小时/按天双口径云实例列表、钱包与开关机。",
        "plannedCapabilities": {
            "listInstances": True,
            "market": True,
            "billing": True,
            "power": True,
            "release": True,
        },
    },
]


def _require_admin(req: dict[str, Any]) -> None:
    user = req.get("user")
    if user is None or getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required")


class NodesAdminModulePlugin:
    id = "nodes-admin"
    name = "Nodes & Plugins Admin"
    version = "0.2.0"
    description = "管理静态局域网/ET 主机列表、静态坏卡屏蔽、热重载算力源插件并查看插件能力矩阵。"

    def register_routes(self, router: Any, ctx: Any) -> None:
        def list_hosts(_req: dict[str, Any]) -> dict[str, Any]:
            cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
            hosts = cfg.get("hosts") if isinstance(cfg.get("hosts"), list) else []
            return {
                "hosts": [
                    {
                        "id": h.get("id", ""),
                        "name": h.get("name", h.get("id", "")),
                        "group": h.get("group", "局域网 / ET"),
                        "zone": h.get("zone", "zone-a"),
                        "local": bool(h.get("local", False)),
                        "alias": h.get("alias", ""),
                        "host": h.get("host", ""),
                        "port": int(h.get("port") or 22),
                        "user": h.get("user", ""),
                        "jumpHost": h.get("jumpHost", ""),
                        "os": h.get("os", "linux"),
                        "accelerator": h.get("accelerator", "nvidia"),
                        "gpuFilter": h.get("gpuFilter", ""),
                        "slurmNode": h.get("slurmNode", ""),
                        "features": list(h.get("features") or []),
                        "excludedGpus": list(h.get("excludedGpus") or []),
                        "physicalToSlurmIndex": dict(h.get("physicalToSlurmIndex") or {}),
                        "tags": list(h.get("tags") or []),
                        "note": h.get("note", ""),
                        "enabled": h.get("enabled", True) is not False,
                    }
                    for h in hosts
                ],
                "futureProviders": CLOUD_PROVIDER_BLUEPRINTS,
            }

        def save_host(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            node_id = str(body.get("id") or "").strip()
            name = str(body.get("name") or node_id).strip()
            alias = str(body.get("alias") or "").strip()
            host = str(body.get("host") or "").strip()
            local = bool(body.get("local", False))

            if not node_id or not _HOST_ID_RE.fullmatch(node_id):
                raise RouteError(400, "节点 ID 必填，必须以字母或数字开头，仅允许字母、数字、点、横线和下划线")
            if not local and not alias and not host:
                raise RouteError(400, "SSH alias、host 或 local 至少填写一项")

            gpu_filter = str(body.get("gpuFilter") or "").strip()
            if gpu_filter:
                try:
                    re.compile(gpu_filter)
                except re.error as exc:
                    raise RouteError(400, f"gpuFilter 正则表达式非法: {exc}") from exc

            raw_phys_map = body.get("physicalToSlurmIndex")
            phys_map: dict[str, int] = {}
            if isinstance(raw_phys_map, dict):
                for pk, pv in raw_phys_map.items():
                    try:
                        p_int, s_int = int(pk), int(pv)
                    except (TypeError, ValueError) as exc:
                        raise RouteError(400, f"physicalToSlurmIndex 键值必须为非负整数: {pk}={pv}") from exc
                    if p_int < 0 or s_int < 0:
                        raise RouteError(400, "physicalToSlurmIndex 键值必须为非负整数")
                    phys_map[str(p_int)] = s_int

            entry: dict[str, Any] = {
                "id": node_id,
                "name": name or node_id,
                "group": str(body.get("group") or "局域网 / ET").strip() or "局域网 / ET",
                "zone": str(body.get("zone") or "zone-a").strip() or "zone-a",
                "os": "windows" if str(body.get("os") or "linux").lower() == "windows" else "linux",
                "accelerator": str(body.get("accelerator") or "nvidia"),
                "gpuFilter": gpu_filter,
                "slurmNode": str(body.get("slurmNode") or node_id).strip(),
                "features": [str(f).strip() for f in (body.get("features") or []) if str(f).strip()],
                "excludedGpus": [int(i) for i in (body.get("excludedGpus") or []) if str(i).isdigit()],
                "physicalToSlurmIndex": phys_map,
                "tags": [str(t).strip() for t in (body.get("tags") or []) if str(t).strip()],
                "note": str(body.get("note") or ""),
                "enabled": body.get("enabled", True) is not False,
            }
            try:
                if local:
                    entry["local"] = True
                elif alias:
                    entry["alias"] = validate_ssh_token(alias, "alias")
                else:
                    entry["host"] = validate_ssh_token(host, "host")
                    raw_port = body.get("port", 22)
                    if isinstance(raw_port, bool):
                        raise ValueError("port must be an integer")
                    port_int = int(raw_port if raw_port not in (None, "") else 22)
                    if not 1 <= port_int <= 65535:
                        raise ValueError(f"SSH port out of range (1..65535): {port_int}")
                    entry["port"] = port_int
                    entry["user"] = validate_ssh_token(str(body.get("user") or "root").strip() or "root", "user")
                if body.get("jumpHost"):
                    entry["jumpHost"] = validate_ssh_token(str(body["jumpHost"]).strip(), "jumpHost")
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc

            cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
            hosts = [h for h in (cfg.get("hosts") or []) if h.get("id") != node_id]
            hosts.append(entry)
            ctx.registry.set_plugin_config("providers", "static-ssh", {"hosts": hosts}, persist=False)
            if "static-ssh" in ctx.host.providers and ctx.host.providers["static-ssh"]["enabled"]:
                ctx.host.reload_provider("static-ssh")
            return {"ok": True, "host": entry}

        def delete_host(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            node_id = req["params"]["id"]
            cfg = ctx.registry.get_plugin_config("providers", "static-ssh") or {}
            hosts = [h for h in (cfg.get("hosts") or []) if h.get("id") != node_id]
            ctx.registry.set_plugin_config("providers", "static-ssh", {"hosts": hosts}, persist=False)
            if "static-ssh" in ctx.host.providers and ctx.host.providers["static-ssh"]["enabled"]:
                ctx.host.reload_provider("static-ssh")
            return {"ok": True, "id": node_id}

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
            reasons = body.get("reasons") if isinstance(body.get("reasons"), dict) else {}
            updated = ctx.store.set_node_excluded_gpus(node_id, [int(x) for x in raw_idxs], reasons)
            if not updated:
                raise RouteError(404, f"Node not found: {node_id}")
            return {"ok": True, "nodeId": node_id, "excludedGpus": updated["excludedGpus"], "excludedGpuReasons": updated["excludedGpuReasons"]}

        router.get("/api/plugins/nodes-admin/hosts", list_hosts)
        router.post("/api/plugins/nodes-admin/hosts", save_host)
        router.delete("/api/plugins/nodes-admin/hosts/:id", delete_host)
        router.post("/api/plugins/nodes-admin/providers/:id/reload", reload_provider)
        router.post("/api/plugins/nodes-admin/nodes/:nodeId/exclude-gpu", exclude_gpu)
