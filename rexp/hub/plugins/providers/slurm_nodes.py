"""Slurm node overlay provider: projects Slurm 26.11 node state/features/drained_tres onto TelemetryStore."""
from __future__ import annotations

from typing import Any


class SlurmNodesProvider:
    id = "slurm-nodes"
    name = "Slurm Cluster Overlay Provider"
    version = "0.2.0"
    description = "将 Slurm 26.11 节点特征（fp16/bf16/fp8/nvlink）、分区与单卡 Drain 状态叠加到统一遥测视图。"
    capabilities = {
        "listInstances": True,
        "telemetryGpu": False,
        "telemetryCpu": False,
        "healthCheck": False,
        "market": False,
        "billing": False,
        "create": False,
        "power": False,
        "release": False,
        "nonGpu": False,
    }

    def __init__(self) -> None:
        self._added_ids: set[str] = set()

    def _sync(self, ctx: Any) -> None:
        scheduler = ctx.get_scheduler()
        if not scheduler or not scheduler.is_available():
            return
        try:
            slurm_nodes = scheduler.list_nodes()
        except Exception:
            return
        existing_by_slurm: dict[str, str] = {}
        for node in ctx.store.list_nodes():
            s_name = node.get("slurmNode") or node["id"]
            existing_by_slurm[str(s_name)] = str(node["id"])

        for snode in slurm_nodes:
            sname = str(snode.get("name") or "")
            if not sname:
                continue
            target_node_id = existing_by_slurm.get(sname)
            if target_node_id is None:
                # Register Slurm-discovered node even if not in static-ssh
                partitions = snode.get("partitions") or []
                zone = partitions[0] if partitions else "zone-a"
                ctx.upsert_node(
                    {
                        "id": sname,
                        "provider": self.id,
                        "name": sname,
                        "group": f"Slurm · {zone}",
                        "region": zone,
                        "zone": zone,
                        "status": "offline" if "DOWN" in (snode.get("state") or []) else "running",
                        "os": "linux",
                        "accelerator": "nvidia" if (snode.get("gpusTotal") or 0) > 0 else "none",
                        "ssh": None,
                        "features": list(snode.get("features") or []),
                        "slurmNode": sname,
                        "capabilities": self.capabilities,
                    }
                )
                target_node_id = sname
                self._added_ids.add(sname)

            ctx.store.update_slurm_node_state(
                target_node_id,
                slurm_state=snode.get("state") or [],
                features=snode.get("features") or [],
                drained_gpus=snode.get("drainedGpus") or [],
            )

    def start(self, ctx: Any) -> None:
        self._sync(ctx)

    def refresh(self, ctx: Any) -> None:
        self._sync(ctx)

    def stop(self) -> None:
        self._added_ids.clear()
