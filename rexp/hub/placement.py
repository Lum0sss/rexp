"""Cross-node smart placement engine for the Central Hub.

Evaluates registered compute nodes against an experiment's resource requirements
(accelerator_backend, gpu_count, gpu_model, min_vram_gb, environment) and picks
the best eligible node deterministically without coupling nodes to each other.
"""
from __future__ import annotations

from rexp.core.device_policy import device_matches_model
from rexp.core.schemas import ExperimentConfig
from rexp.server.resource_snapshot import vram_busy_threshold_mb

_QUEUED_KEYS = ("PENDING", "WAITING_FOR_RESOURCE", "WAITING_FOR_SCHEDULE")


def _gpu_is_free(gpu: dict, busy_indices: set[int], *, backend: str = "cuda") -> bool:
    if gpu.get("activeRun"):
        return False
    if gpu.get("index") in busy_indices:
        return False
    used = gpu.get("usedMemory")
    thresh_mb = vram_busy_threshold_mb(backend, gpu.get("totalMemory"))
    if used is not None and used * 1024.0 >= thresh_mb:
        return False
    return True


def evaluate_placement(
    overview: dict,
    *,
    config_yaml: str | None = None,
    gpu_count: int | None = None,
    gpu_model: str | None = None,
    min_vram_gb: float = 0.0,
    accelerator_backend: str = "auto",
    environment: str | None = None,
    target_node: str | None = None,
    requester_uid: int | None = None,
) -> dict:
    """Rank all nodes in `overview` and choose the best placement target."""
    if config_yaml:
        cfg = ExperimentConfig.from_yaml_text(config_yaml)
        res = cfg.resources
        gpu_count = res.gpu_count if gpu_count is None else gpu_count
        gpu_model = res.gpu_model if gpu_model is None else gpu_model
        min_vram_gb = res.min_vram_gb if not min_vram_gb else min_vram_gb
        accelerator_backend = res.accelerator_backend if accelerator_backend == "auto" else accelerator_backend
        environment = cfg.environment if environment is None else environment
        if not target_node and cfg.target.node and cfg.target.node != "auto":
            target_node = cfg.target.node

    need_gpus = int(gpu_count or 0)
    need_vram = float(min_vram_gb or 0.0)
    need_backend = accelerator_backend or "auto"
    need_env = environment or "default"
    explicit_node = target_node if target_node and target_node != "auto" else None

    eligible: list[dict] = []
    rejected: list[dict] = []

    for node in overview.get("nodes") or []:
        node_id = node.get("node_id") or ""
        if explicit_node and node_id != explicit_node:
            continue
        if node.get("status") != "active":
            rejected.append({"node_id": node_id, "reason": f"node status is {node.get('status')}"})
            continue
        if not node.get("online"):
            rejected.append({"node_id": node_id, "reason": node.get("error") or "node is offline"})
            continue

        info = node.get("info") or {}
        envs = info.get("environments")
        if need_env != "default" and isinstance(envs, list):
            match_env = next((e for e in envs if e.get("name") == need_env), None)
            if not match_env:
                rejected.append({"node_id": node_id, "reason": f"environment '{need_env}' not configured on node"})
                continue
            env_owner = match_env.get("owner_uid")
            if env_owner is not None and not info.get("cloud_container") and requester_uid is not None and env_owner != requester_uid:
                rejected.append({"node_id": node_id, "reason": f"environment '{need_env}' belongs to another user"})
                continue

        resources = node.get("resources") or {}
        backend = resources.get("acceleratorBackend") or "cpu"
        gpus = resources.get("gpus") or []
        procs = resources.get("processes") or []
        busy_indices = {p.get("gpuIndex") for p in procs if isinstance(p.get("gpuIndex"), int)}

        matching_gpus = gpus
        free_matching = 0
        if need_gpus > 0:
            if need_backend != "auto" and backend != need_backend:
                rejected.append({"node_id": node_id, "reason": f"backend is {backend}, need {need_backend}"})
                continue
            if gpu_model:
                matching_gpus = [g for g in matching_gpus if device_matches_model(g, gpu_model)]
            if need_vram > 0:
                matching_gpus = [g for g in matching_gpus if (g.get("totalMemory") or 0) >= need_vram]
            if len(matching_gpus) < need_gpus:
                detail = f" matching '{gpu_model}'" if gpu_model else ""
                vram_detail = f" with >= {need_vram} GiB VRAM" if need_vram > 0 else ""
                rejected.append({
                    "node_id": node_id,
                    "reason": f"need {need_gpus} GPU(s){detail}{vram_detail}, node has {len(matching_gpus)}",
                })
                continue
            free_matching = sum(1 for g in matching_gpus if _gpu_is_free(g, busy_indices, backend=backend))

        counts = node.get("runs_by_status") or {}
        queued_count = sum(int(counts.get(k) or 0) for k in _QUEUED_KEYS)
        sched = node.get("scheduler") or {}
        accepting = bool(sched.get("accepting_work"))
        can_run_now = (need_gpus == 0) or (free_matching >= need_gpus)

        eligible.append({
            "node_id": node_id,
            "backend": backend,
            "matching_gpus": len(matching_gpus),
            "free_matching_gpus": free_matching,
            "can_run_immediately": can_run_now,
            "scheduler_accepting": accepting,
            "queued_runs": queued_count,
            "reason": (
                f"{free_matching}/{len(matching_gpus)} matching GPU(s) free now"
                if need_gpus > 0 else f"CPU node (queued={queued_count})"
            ),
        })

    if explicit_node and not eligible and not rejected:
        rejected.append({"node_id": explicit_node, "reason": f"node '{explicit_node}' is not registered"})

    def _score(item: dict):
        # 1. Immediately runnable before queued
        # 2. Active scheduler before stopped scheduler
        # 3. If runnable now: best-fit (smallest leftover free cards) to keep big nodes intact, then shortest queue
        # 4. If all busy: shortest queue, then most matching GPUs
        if item["can_run_immediately"]:
            leftover = max(0, item["free_matching_gpus"] - need_gpus)
            return (0, 0 if item["scheduler_accepting"] else 1, leftover, item["queued_runs"], item["node_id"])
        return (1, 0 if item["scheduler_accepting"] else 1, item["queued_runs"], -item["matching_gpus"], item["node_id"])

    eligible.sort(key=_score)
    selected = eligible[0]["node_id"] if eligible else None

    return {
        "selected_node": selected,
        "requirements": {
            "gpu_count": need_gpus,
            "gpu_model": gpu_model,
            "min_vram_gb": need_vram,
            "accelerator_backend": need_backend,
            "environment": need_env,
            "target_node": explicit_node or "auto",
        },
        "candidates": eligible,
        "rejected": rejected,
    }
