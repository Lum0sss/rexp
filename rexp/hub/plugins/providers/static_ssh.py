"""Static SSH / Local LAN & Mesh host provider (hot-reloadable, supports excludedGpus & zone)."""
from __future__ import annotations

from typing import Any, Mapping

STATIC_SSH_CAPABILITIES: dict[str, bool] = {
    "listInstances": True,
    "telemetryGpu": True,
    "telemetryCpu": True,
    "healthCheck": True,
    "market": False,
    "billing": False,
    "create": False,
    "power": False,
    "release": False,
    "nonGpu": False,
}


class StaticSshProvider:
    id = "static-ssh"
    name = "Static SSH / Local Hosts"
    version = "0.2.0"
    description = "读取 YAML/JSON 主机清单（直接复用 ~/.ssh/config 别名或 local 直采，支持 zone/features/excludedGpus/slurmNode）。"
    capabilities = dict(STATIC_SSH_CAPABILITIES)

    def __init__(self) -> None:
        self._registered_ids: set[str] = set()
        self._ctx: Any = None

    def _build_ssh_descriptor(self, h: Mapping[str, Any]) -> dict[str, Any] | None:
        if isinstance(h.get("ssh"), Mapping):
            out = dict(h["ssh"])
            if h.get("commandHint") and not out.get("commandHint"):
                out["commandHint"] = str(h["commandHint"])
            return out
        if h.get("local"):
            return {
                "local": True,
                "commandHint": h.get("commandHint") or (f"ssh {h['alias']}" if h.get("alias") else "local"),
            }
        alias = str(h.get("alias") or "").strip()
        if alias:
            out: dict[str, Any] = {
                "alias": alias,
                "commandHint": str(h.get("commandHint") or f"ssh {alias}"),
            }
            if h.get("jumpHost"):
                out["jumpHost"] = str(h["jumpHost"])
            if h.get("configFile"):
                out["configFile"] = str(h["configFile"])
            if h.get("keyFile"):
                out["keyFile"] = str(h["keyFile"])
            if h.get("useControlMaster"):
                out["useControlMaster"] = True
            return out
        host = str(h.get("host") or "").strip()
        if not host:
            return None
        port = int(h.get("port") or 22)
        user = str(h.get("user") or "root").strip() or "root"
        out = {
            "host": host,
            "port": port,
            "user": user,
        }
        if h.get("commandHint"):
            out["commandHint"] = str(h["commandHint"])
        if h.get("keyFile"):
            out["keyFile"] = str(h["keyFile"])
        if h.get("jumpHost"):
            out["jumpHost"] = str(h["jumpHost"])
        if h.get("configFile"):
            out["configFile"] = str(h["configFile"])
        return out

    def _sync(self, ctx: Any) -> None:
        self._ctx = ctx
        cfg = ctx.get_plugin_config() or {}
        hosts = cfg.get("hosts") if isinstance(cfg.get("hosts"), list) else []
        next_ids: set[str] = set()

        for h in hosts:
            if not isinstance(h, Mapping):
                continue
            if h.get("enabled") is False:
                continue
            node_id = str(h.get("id") or h.get("alias") or h.get("host") or "").strip()
            if not node_id:
                continue
            next_ids.add(node_id)
            self._registered_ids.add(node_id)

            tags = list(h.get("tags") or [])
            region = str(h.get("region") or ("ET Mesh" if "ET" in tags else "LAN"))
            no_gpu = bool(h.get("noGpu") or h.get("no_gpu") or h.get("accelerator") == "none")
            ctx.upsert_node(
                {
                    "id": node_id,
                    "provider": self.id,
                    "name": str(h.get("name") or node_id),
                    "group": str(h.get("group") or "局域网 / ET"),
                    "region": region,
                    "zone": str(h.get("zone") or ""),
                    "status": "running",
                    "os": str(h.get("os") or "linux"),
                    "accelerator": str(h.get("accelerator") or "nvidia"),
                    "noGpu": no_gpu,
                    "protected": True,
                    "ssh": self._build_ssh_descriptor(h),
                    "gpuFilter": h.get("gpuFilter"),
                    "pricing": {"amount": 0, "unit": "free", "currency": "CNY"},
                    "tags": tags,
                    "features": list(h.get("features") or []),
                    "slurmNode": h.get("slurmNode") or h.get("slurm_node") or node_id,
                    "excludedGpus": list(h.get("excludedGpus") or h.get("excluded_gpus") or []),
                    "excludedGpuReasons": dict(h.get("excludedGpuReasons") or h.get("excluded_gpu_reasons") or {}),
                    "physicalToSlurmIndex": dict(h.get("physicalToSlurmIndex") or h.get("physical_to_slurm_index") or {}),
                    "capabilities": self.capabilities,
                    "preemption": dict(h["preemption"]) if isinstance(h.get("preemption"), Mapping) else None,
                    "meta": {"note": str(h.get("note") or "")},
                }
            )

        for old_id in list(self._registered_ids):
            if old_id not in next_ids:
                ctx.remove_node(old_id)
                self._registered_ids.discard(old_id)

    def start(self, ctx: Any) -> None:
        self._sync(ctx)

    def refresh(self, ctx: Any) -> None:
        self._sync(ctx)

    def stop(self) -> None:
        ctx = self._ctx
        for old_id in list(self._registered_ids):
            if ctx is not None:
                try:
                    ctx.remove_node(old_id)
                except Exception:
                    pass
        self._registered_ids.clear()
