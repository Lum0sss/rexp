"""Queue order, GPU reservations and confirmed priority runs for a lab node."""
from __future__ import annotations

import json
from subprocess import TimeoutExpired
import time
from uuid import uuid4

from rexp.core.config import load_nodes_config, load_platform_config
from rexp.core.device_policy import allocation_uuids, devices_from_node
from rexp.core.process import is_process_alive
from rexp.core.schemas import ExperimentConfig
from rexp.core.state_store import StateStore
from rexp.core.states import QUEUED_VALUES

_READY_TIMEOUT = 180


def rank(run, priority_target=None):
    targeted = priority_target and not run.get("lease_id") and run["run_id"] == priority_target
    return (not targeted, run.get("priority") or 0, run.get("queue_order") or 0)


def candidates(store, **owner):
    runs = store.list_runs(status=QUEUED_VALUES, **owner)
    leases = [lease for lease in store.trial_leases() if lease["status"] == "REQUESTED"]
    if not leases:
        return runs
    parents = {run["run_id"]: run for run in store.list_runs(status="RUNNING", kind="tune", **owner)}
    configurations = {}
    for lease in leases:
        run_id = lease["run_id"]
        parent = parents.get(run_id)
        if not parent:
            continue
        if run_id not in configurations:
            configurations[run_id] = ExperimentConfig.from_yaml_text(parent["config_snapshot"])
        config = configurations[run_id]
        resources = config.resources.model_copy(update=json.loads(lease["resources"]))
        trial_config = config.model_copy(update={"resources": resources, "tune": None})
        runs.append({**parent, **lease, "status": "WAITING_FOR_RESOURCE", "_trial_config": trial_config,
                     "submitted_at": lease["created_at"], "progress": None, "total_samples": None,
                     "priority": parent["priority"] + int(bool(parent["tune_yield"]))})
    return runs


def _holder_owner(holder):
    return holder["run_id"].split("/", 1)[0]


def _occupants(scheduler, node_cfg, node, holders):
    by_card = {}
    for holder in holders:
        indices = scheduler._holder_devices(holder, node_cfg, node)
        if indices is None:
            raise ValueError("GPU assignment is unknown; wait for the running experiments to finish")
        for index in indices:
            by_card[index] = _holder_owner(holder)
    return by_card


def _preview(scheduler, run, node_cfg, node, cfg, holders, *, external_busy=None):
    if run["status"] not in QUEUED_VALUES or run.get("run_kind") == "tune":
        raise ValueError("Select a queued GPU experiment")
    experiment = ExperimentConfig.from_yaml_text(run["config_snapshot"])
    needed = experiment.resources.gpu_count
    if not needed:
        raise ValueError("Priority run requires at least one GPU or NPU")
    devices = devices_from_node(node)
    if not devices:
        raise ValueError("Refresh the node device inventory before requesting a priority run")
    occupied = _occupants(scheduler, node_cfg, node, holders)
    if external_busy is None:
        external_busy = scheduler._external_occupancy(node)
    external_cards = {idx: info for idx, info in external_busy.items() if idx not in occupied}
    blockers, unavailable = {}, set()
    for owner_id in set(occupied.values()):
        holder = scheduler.store.get_run(owner_id)
        if holder and holder["status"] == "PAUSING":
            continue
        if holder and holder["status"] == "RUNNING" and is_process_alive(holder["pid"]):
            holder_config = ExperimentConfig.from_yaml_text(holder["config_snapshot"])
            if holder_config.tune or holder_config.checkpoint.enabled:
                blockers[owner_id] = holder["pid"]
                continue
        unavailable.add(owner_id)
    eligible = {
        d["index"] for d in devices
        if occupied.get(d["index"]) not in unavailable and d["index"] not in external_cards
    }
    preferred_node = {**node, "gpu_devices": sorted(devices, key=lambda d: d["index"] in occupied)}
    decision, selected = scheduler._check_can_start(run, node_cfg, preferred_node, cfg, [], only_devices=eligible)
    if decision:
        if external_cards:
            detail = ", ".join(f"GPU {idx} ({external_cards[idx]['summary']})" for idx in sorted(external_cards))
            raise ValueError(f"Some devices are occupied by external processes and cannot be preempted: {detail}")
        if unavailable:
            raise ValueError("Some occupied devices cannot be safely released; wait for their experiments to finish")
        raise ValueError(decision[1])
    affected = {occupied[index] for index in selected if index in occupied}
    remaining = [holder for holder in holders if _holder_owner(holder) not in affected]
    decision, _ = scheduler._check_can_start(run, node_cfg, node, cfg, remaining, only_devices=set(selected))
    if decision:
        raise ValueError(decision[1])
    pauses = [{"run_id": run_id, "pid": blockers[run_id]} for run_id in sorted(affected) if run_id in blockers]
    return {"target": run["run_id"], "gpu_ids": selected, "gpu_uuids": allocation_uuids(node, selected),
            "pause": pauses, "affected": sorted(affected)}


def priority_run(paths, run_id, confirmation=None):
    from rexp.server.scheduler import Scheduler

    store = StateStore(paths)
    try:
        plan, _ = store.lab_dispatch_state()
        if plan:
            raise ValueError("Another priority run is already active on this node")
        cfg, node_cfg = load_platform_config(paths), load_nodes_config(paths)
        node = store.get_node(node_cfg.node_id)
        run = store.get_run(run_id)
        if not run or not node:
            raise ValueError("Run or node hardware is unavailable")
        from rexp.server.services import scheduler_info
        if not scheduler_info(paths)["accepting_work"]:
            raise ValueError("The node scheduler must accept work before scheduling a priority run")
        preview = _preview(Scheduler(paths, store), run, node_cfg, node, cfg, store.resource_holders())
        if confirmation is None:
            return preview
        if preview != confirmation:
            raise ValueError("The GPU allocations changed. Review the updated plan before confirming")
        if not store.set_lab_plan({**preview, "id": str(uuid4()), "deadline": time.time() + _READY_TIMEOUT}):
            raise ValueError("Another priority run was confirmed first")
        return preview
    finally:
        store.close()


def prepare_priority(scheduler, node_cfg, node, cfg, holders, *, external_busy=None):
    from rexp.server.services import pause_run

    store = scheduler.store
    plan, _ = store.lab_dispatch_state()
    if not plan:
        return None
    target = store.get_run(plan["target"])
    if not target or target["status"] not in (*QUEUED_VALUES, "RUNNING"):
        store.clear_lab_plan(plan["id"])
        return None
    if target["status"] == "RUNNING":
        return {"target": plan["target"], "gpu_ids": []}
    reason = None
    selected = set(plan["gpu_ids"])
    try:
        if time.time() >= plan["deadline"]:
            raise ValueError("timed out waiting for checkpoints and devices")
        if allocation_uuids(node, plan["gpu_ids"]) != plan["gpu_uuids"]:
            raise ValueError("GPU assignments changed")
        occupied = _occupants(scheduler, node_cfg, node, holders)
        external = {
            idx: info for idx, info in (external_busy or {}).items()
            if idx not in occupied and idx in selected
        }
        if external:
            detail = ", ".join(f"GPU {idx} ({external[idx]['summary']})" for idx in sorted(external))
            raise ValueError(f"an external process claimed a required device: {detail}")
        blockers = {occupied[index] for index in selected if index in occupied}
        if not blockers <= set(plan["affected"]):
            raise ValueError("another experiment has claimed a required device")
        remaining = [holder for holder in holders if _holder_owner(holder) not in blockers]
        decision, _ = scheduler._check_can_start(target, node_cfg, node, cfg, remaining, only_devices=selected)
        if decision:
            raise ValueError(decision[1])
        for entry in plan["pause"]:
            if entry["run_id"] not in blockers:
                continue
            run = store.get_run(entry["run_id"])
            if run and run["status"] == "RUNNING":
                if run["pid"] != entry["pid"] or not is_process_alive(run["pid"]):
                    raise ValueError("a confirmed experiment has changed its runner")
                pause_run(scheduler.paths, run["run_id"], yield_target=target["run_id"], expected_pid=entry["pid"])
    except (OSError, ValueError, TimeoutExpired) as error:
        reason = str(error)
    if reason:
        store.clear_lab_plan(plan["id"])
        store.update_run_if_status(target["run_id"], QUEUED_VALUES, wait_reason=f"Priority request released: {reason}")
        return None
    return plan


def queue_page(store, *, page=1, page_size=30, owner_uid=None, owner_name=None):
    if not 1 <= page_size <= 100 or page < 1:
        raise ValueError("Invalid page or page_size")
    plan, reservations = store.lab_dispatch_state()
    target = plan["target"] if plan else None
    rows = candidates(store, owner_uid=owner_uid, owner_name=owner_name)
    rows.sort(key=lambda run: rank(run, target))
    total = len(rows)
    page = min(page, max(1, (total + page_size - 1) // page_size))
    start = (page - 1) * page_size
    output = []
    for position, run in enumerate(rows[start:start + page_size], start + 1):
        key = run.get("lease_id") or run["run_id"]
        resources = json.loads(run["resources"] or "{}") if run.get("run_kind") != "tune" or run.get("lease_id") else {}
        if owner_uid is not None or owner_name is not None:
            from rexp.server.lab import member_run
            run = member_run(run)
        record = {key: value for key, value in run.items() if key not in ("_trial_config", "config_snapshot")}
        output.append({**record, "queue_position": position, "priority_run": key == target,
                       "requested_gpu_count": resources.get("gpu_count", 0),
                       "requested_gpu_ids": resources.get("gpu_ids"),
                       "requested_gpu_model": resources.get("gpu_model"),
                       "reserved_gpu_ids": reservations.get(key, []),
                       "reserved_gpu_count": len(reservations.get(key, []))})
    return {"runs": output, "page": page, "page_size": page_size, "total": total}
