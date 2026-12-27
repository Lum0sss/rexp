"""Slurm node overlay provider: projects Slurm 26.11 node state/features/drained_tres onto TelemetryStore."""
from __future__ import annotations

import logging
import re
from typing import Any

from rexp.hub.plugins.schedulers.slurm import _UNAVAILABLE_NODE_STATES

_LOG = logging.getLogger("rexp.hub.providers.slurm_nodes")
_SLURM_ZONE_RE = re.compile(r"^zone-[a-z0-9][a-z0-9_-]{0,31}$")


def _node_status_from_slurm_states(states: list[str]) -> str:
    for s in states:
        base = str(s).strip().upper().rstrip("*+~#$@^!")
        if base in _UNAVAILABLE_NODE_STATES:
            return "offline"
    return "running"


def _resolve_slurm_zone(partitions: list[str] | tuple[str, ...], features: list[str] | tuple[str, ...]) -> str | None:
    """Derive authoritative `zone-*` from Slurm partitions first, then Slurm features."""
    for p in partitions:
        clean = str(p).strip().rstrip("*").lower()
        if _SLURM_ZONE_RE.fullmatch(clean):
            return clean
    for f in features:
        clean = str(f).strip().lower()
        if _SLURM_ZONE_RE.fullmatch(clean):
            return clean
    return None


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
        self._ctx: Any = None

    def _sync(self, ctx: Any) -> None:
        self._ctx = ctx
        scheduler = ctx.get_scheduler()
        if not scheduler or not scheduler.is_available():
            return
        try:
            slurm_nodes = scheduler.list_nodes()
        except Exception as exc:
            _LOG.warning("SlurmNodesProvider._sync failed: %s", exc)
            return

        existing_by_slurm: dict[str, dict[str, Any]] = {}
        for node in ctx.store.list_nodes():
            s_name = node.get("slurmNode") or node["id"]
            existing_by_slurm[str(s_name)] = node

        seen_slurm_names: set[str] = set()
        for snode in slurm_nodes:
            sname = str(snode.get("name") or "").strip()
            if not sname:
                continue
            seen_slurm_names.add(sname)
            states = [str(s) for s in (snode.get("state") or [])]
            derived_status = _node_status_from_slurm_states(states)

            partitions = [str(p) for p in (snode.get("partitions") or [])]
            sfeatures = [str(f) for f in (snode.get("features") or [])]
            auth_zone = _resolve_slurm_zone(partitions, sfeatures)

            existing = existing_by_slurm.get(sname)
            if existing is None or existing.get("provider") == self.id:
                zone = auth_zone or (partitions[0].rstrip("*") if partitions else "zone-a")
                ctx.upsert_node(
                    {
                        "id": sname,
                        "provider": self.id,
                        "name": sname,
                        "group": f"Slurm / {zone}",
                        "region": zone,
                        "zone": zone,
                        "status": derived_status,
                        "os": "linux",
                        "accelerator": "nvidia" if (snode.get("gpusTotal") or 0) > 0 else "none",
                        "noGpu": (snode.get("gpusTotal") or 0) <= 0,
                        "ssh": None,
                        "features": list(sfeatures),
                        "slurmNode": sname,
                        "capabilities": self.capabilities,
                    }
                )
                target_node_id = sname
                self._added_ids.add(sname)
            else:
                target_node_id = str(existing["id"])

            ctx.store.update_slurm_node_state(
                target_node_id,
                slurm_state=states,
                features=sfeatures,
                drained_gpus=snode.get("drainedGpus") or [],
                gpus_total=snode.get("gpusTotal"),
                slurm_zone=auth_zone,
            )

        # Prune Slurm-only nodes that disappeared from scontrol
        for old_id in list(self._added_ids):
            if old_id not in seen_slurm_names:
                ctx.remove_node(old_id)
                self._added_ids.discard(old_id)

    def start(self, ctx: Any) -> None:
        self._sync(ctx)

    def refresh(self, ctx: Any) -> None:
        self._sync(ctx)

    def stop(self) -> None:
        ctx = self._ctx
        for old_id in list(self._added_ids):
            if ctx is not None:
                try:
                    ctx.remove_node(old_id)
                except Exception:
                    pass
        self._added_ids.clear()
