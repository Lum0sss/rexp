"""Slurm node overlay provider: projects Slurm 26.11 node state/features/drained_tres onto TelemetryStore."""
from __future__ import annotations

import logging
import re
from typing import Any, Mapping, Sequence

from rexp.hub.plugins.schedulers.slurm import _UNAVAILABLE_NODE_STATES

_LOG = logging.getLogger("rexp.hub.providers.slurm_nodes")
_SLURM_ZONE_RE = re.compile(r"^zone-[a-z0-9][a-z0-9_-]{0,31}$")
_ACCEL_DCU_RE = re.compile(
    r"(?:dcu|bw[-_]?1000|rocm|(?:^|[^a-z0-9])(?:k100|z100|gfx9|mi[23]|amd(?:gpu)?(?:$|[^a-z0-9])))",
    re.IGNORECASE,
)
_ACCEL_ASCEND_RE = re.compile(
    r"(?:ascend|910[ab]|(?:^|[^a-z0-9])npu(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)
_ACCEL_MUSA_RE = re.compile(
    r"(?:musa|(?:^|[^a-z0-9])mtt(?:s?\d|$|[^a-z0-9]))",
    re.IGNORECASE,
)


def _infer_accelerator_from_slurm(
    features: Sequence[str] | None,
    gpu_types: Mapping[str, Any] | None,
    gpus_total: int | None,
) -> str:
    """Infer canonical accelerator family from Slurm features, gpuTypes keys, and GPU count."""
    tokens: list[str] = []
    if isinstance(gpu_types, Mapping):
        for k in gpu_types.keys():
            s = str(k or "").strip().lower()
            if s:
                tokens.append(s)
    if features:
        for f in features:
            s = str(f or "").strip().lower()
            if s:
                tokens.append(s)

    for tok in tokens:
        if _ACCEL_DCU_RE.search(tok):
            return "dcu"
    for tok in tokens:
        if _ACCEL_ASCEND_RE.search(tok):
            return "ascend"
    for tok in tokens:
        if _ACCEL_MUSA_RE.search(tok):
            return "musa"

    total = int(gpus_total or 0) if gpus_total is not None and not isinstance(gpus_total, bool) else 0
    if total > 0:
        return "nvidia"
    return "none"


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

        owner_by_slurm: dict[str, dict[str, Any]] = {}
        placeholders_by_slurm: dict[str, list[dict[str, Any]]] = {}
        for node in ctx.store.list_nodes():
            s_name = str(node.get("slurmNode") or node["id"]).strip()
            if not s_name:
                continue
            if node.get("provider") == self.id:
                placeholders_by_slurm.setdefault(s_name, []).append(node)
            else:
                prev_owner = owner_by_slurm.get(s_name)
                if prev_owner is None or (node.get("ssh") and not prev_owner.get("ssh")):
                    owner_by_slurm[s_name] = node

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
            gpu_types = snode.get("gpuTypes") if isinstance(snode.get("gpuTypes"), Mapping) else {}
            gpus_total = snode.get("gpusTotal")
            gpus_total_int = int(gpus_total or 0) if gpus_total is not None and not isinstance(gpus_total, bool) else 0

            owner = owner_by_slurm.get(sname)
            if owner is not None:
                target_node_id = str(owner["id"])
                # Yield ownership cleanly: prune any stale slurm-nodes placeholder(s) for this Slurm node
                for ph in placeholders_by_slurm.get(sname, ()):
                    ph_id = str(ph.get("id") or "")
                    if ph_id and ph_id != target_node_id:
                        ctx.remove_node(ph_id)
                        self._added_ids.discard(ph_id)
                self._added_ids.discard(sname)
                self._added_ids.discard(target_node_id)
            else:
                zone = auth_zone or (partitions[0].rstrip("*") if partitions else "zone-a")
                accel = _infer_accelerator_from_slurm(sfeatures, gpu_types, gpus_total_int)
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
                        "accelerator": accel,
                        "noGpu": gpus_total_int <= 0,
                        "ssh": None,
                        "features": list(sfeatures),
                        "slurmNode": sname,
                        "capabilities": self.capabilities,
                    }
                )
                target_node_id = sname
                self._added_ids.add(sname)

            ctx.store.update_slurm_node_state(
                target_node_id,
                slurm_state=states,
                features=sfeatures,
                drained_gpus=snode.get("drainedGpus") or [],
                gpus_total=snode.get("gpusTotal"),
                slurm_zone=auth_zone,
                gpu_types=gpu_types,
                cpus_total=snode.get("cpus"),
                cpus_alloc=snode.get("allocCpus"),
                mem_total_mib=snode.get("realMemoryMb"),
                mem_free_mib=snode.get("freeMemoryMb"),
                slurm_reason=snode.get("reason"),
            )

        # Prune Slurm-only nodes that disappeared from scontrol (never delete nodes taken over by another provider)
        for old_id in list(self._added_ids):
            cur = ctx.store.get_node(old_id) if hasattr(ctx.store, "get_node") else None
            if cur is not None and cur.get("provider") != self.id:
                self._added_ids.discard(old_id)
                continue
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
                    cur = ctx.store.get_node(old_id) if hasattr(ctx.store, "get_node") else None
                    if cur is not None and cur.get("provider") != self.id:
                        continue
                    ctx.remove_node(old_id)
                except Exception:
                    pass
        self._added_ids.clear()
