"""Module 3: Unified Slurm 26.11 Jobs, GPU/Precision Picker, and Single-GPU Drain/Resume API."""
from __future__ import annotations

from typing import Any

from rexp.hub.kernel.contracts import SubmitJobSpec, ok_envelope, validate_gpu_index, validate_job_id, validate_slurm_ident
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.schedulers.drain_guard import (
    HARDWARE_FAULT_PREFIX,
    MANUAL_EXCLUDE_PREFIX,
    SingleGpuDrainGuard,
)


def _require_scheduler(ctx: Any) -> Any:
    sched = ctx.get_scheduler()
    if sched is None:
        raise RouteError(503, "No scheduler plugin is enabled")
    return sched


def _require_admin(req: dict[str, Any]) -> None:
    user = req.get("user")
    if user is None or getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required")


def _sync_slurm_overlay(ctx: Any) -> None:
    prov = ctx.get_provider("slurm-nodes")
    if prov is not None and hasattr(prov, "refresh"):
        try:
            prov.refresh(ctx)
        except Exception:
            pass


class JobsModulePlugin:
    id = "jobs"
    name = "Slurm Jobs & Single-GPU Scheduling"
    version = "0.2.0"
    description = "统一 Slurm 26.11 作业提交、按机器/卡型/精度(fp16/bf16/fp8/nvlink)选卡、排除节点与单卡手动排除/恢复。"

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_status(_req: dict[str, Any]) -> dict[str, Any]:
            sched = ctx.get_scheduler()
            if sched is None:
                return {"available": False, "backend": None, "reason": "No scheduler plugin registered"}
            return sched.status()

        def get_nodes(_req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "nodes": [], "status": sched.status()}
            return {"available": True, "nodes": sched.list_nodes()}

        def get_capabilities(_req: dict[str, Any]) -> dict[str, Any]:
            """Aggregated machine / GPU model / precision / interconnect options for frontend picker."""
            sched = ctx.get_scheduler()
            nodes = sched.list_nodes() if (sched and sched.is_available()) else []
            partitions: set[str] = set()
            gpu_types: dict[str, int] = {}
            all_features: set[str] = set()
            for n in nodes:
                for p in n.get("partitions") or []:
                    partitions.add(p)
                for gtype, cnt in (n.get("gpuTypes") or {}).items():
                    gpu_types[gtype] = gpu_types.get(gtype, 0) + int(cnt)
                for feat in n.get("features") or []:
                    all_features.add(feat)

            precision = sorted(f for f in all_features if f in {"fp16", "bf16", "fp8", "fp4", "fp64"})
            interconnect = sorted(f for f in all_features if f in {"nvlink", "p2p", "pcie4", "pcie5"})
            vram = sorted(f for f in all_features if f.startswith("vram"))
            zones = sorted(f for f in all_features if f.startswith("zone-"))
            return {
                "available": bool(sched and sched.is_available()),
                "partitions": sorted(partitions),
                "gpuTypes": [{"name": k, "total": v} for k, v in sorted(gpu_types.items())],
                "features": {
                    "all": sorted(all_features),
                    "precision": precision,
                    "interconnect": interconnect,
                    "vram": vram,
                    "zones": zones,
                },
                "nodes": [
                    {
                        "name": n["name"],
                        "partitions": n.get("partitions") or [],
                        "state": n.get("state") or [],
                        "features": n.get("features") or [],
                        "gpuTypes": n.get("gpuTypes") or {},
                        "gpusTotal": n.get("gpusTotal", 0),
                        "availableGpus": n.get("availableGpus", 0),
                        "drainedGpus": n.get("drainedGpus") or [],
                    }
                    for n in nodes
                ],
            }

        def list_jobs(_req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "jobs": [], "status": sched.status()}
            return {"available": True, "jobs": sched.list_jobs()}

        def list_history(req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "jobs": [], "status": sched.status()}
            try:
                limit = max(1, min(200, int(req["query"].get("limit", "50"))))
            except ValueError:
                limit = 50
            return {"available": True, "jobs": sched.job_history(limit=limit)}

        def submit_job(req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if not body.get("user") and req.get("user"):
                body = {**body, "user": req["user"].user_id}
            try:
                spec = SubmitJobSpec.from_dict(body)
                result = sched.submit_job(spec)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_SPEC") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="SUBMIT_FAILED") from exc
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                message=f"Submitted {spec.job_kind} job {result.get('jobId')} ({spec.name})",
                meta={"spec": spec.to_dict()},
            )
            _sync_slurm_overlay(ctx)
            return result

        def create_interactive(req: dict[str, Any]) -> dict[str, Any]:
            body = dict(req.get("body") or {})
            body["job_kind"] = "interactive"
            req_copy = {**req, "body": body}
            return submit_job(req_copy)

        def cancel_job(req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            try:
                job_id = validate_job_id(req["params"]["jobId"])
                result = sched.cancel_job(job_id)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="JOB_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="CANCEL_FAILED") from exc
            ctx.store.record_event(level="info", source="module:jobs", message=f"Cancelled Slurm job {job_id}")
            _sync_slurm_overlay(ctx)
            return result

        def drain_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                node = validate_slurm_ident(req["params"]["node"], label="node")
                gpu_idx = validate_gpu_index(int(req["params"]["gpuIndex"]))
                raw_reason = str(body.get("reason") or "operator_excluded").strip()
                kind = str(body.get("kind") or "manual").strip().lower()
                if raw_reason.startswith((MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)):
                    reason = raw_reason
                elif kind == "hardware_fault":
                    reason = f"{HARDWARE_FAULT_PREFIX}{raw_reason}"
                else:
                    reason = f"{MANUAL_EXCLUDE_PREFIX}{raw_reason}"
                result = sched.drain_gpu(node, gpu_idx, reason)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_DRAIN_ARGS") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="DRAIN_FAILED") from exc
            ctx.store.record_event(
                level="warn",
                source="module:jobs",
                node_id=node,
                message=f"Manually drained {node} GPU {gpu_idx}: {reason}",
            )
            _sync_slurm_overlay(ctx)
            return result

        def resume_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            force = bool(body.get("force", False))
            try:
                node = validate_slurm_ident(req["params"]["node"], label="node")
                gpu_idx = validate_gpu_index(int(req["params"]["gpuIndex"]))
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESUME_ARGS") from exc

            # Refuse resuming hardware_fault GPUs unless explicitly forced
            nodes = sched.list_nodes()
            matched = next((n for n in nodes if n.get("name") == node), None)
            if matched:
                for d in matched.get("drainedGpus") or []:
                    if int(d.get("index", -1)) == gpu_idx and str(d.get("reason") or "").startswith(HARDWARE_FAULT_PREFIX):
                        if not force:
                            raise RouteError(
                                409,
                                f"GPU {gpu_idx} on {node} is marked hardware_fault; pass force=true to override",
                                code="HARDWARE_FAULT_PROTECTED",
                            )
            try:
                result = sched.resume_gpu(node, gpu_idx)
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="RESUME_FAILED") from exc
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                node_id=node,
                message=f"Resumed {node} GPU {gpu_idx}",
            )
            _sync_slurm_overlay(ctx)
            return result

        def reconcile_drain_guard(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            hw_faults: dict[str, list[int]] = {}
            for node in ctx.store.list_nodes():
                sname = node.get("slurmNode") or node["id"]
                excl = node.get("excludedGpus") or []
                if excl:
                    hw_faults[str(sname)] = list(excl)
            guard = SingleGpuDrainGuard(sched, hardware_fault_gpus=hw_faults)
            res = guard.reconcile_all(ctx.store)
            return ok_envelope(data=res, message="Drain guard reconciliation completed")

        router.get("/api/plugins/jobs/status", get_status)
        router.get("/api/plugins/jobs/nodes", get_nodes)
        router.get("/api/plugins/jobs/capabilities", get_capabilities)
        router.get("/api/plugins/jobs/list", list_jobs)
        router.get("/api/plugins/jobs/history", list_history)
        router.post("/api/plugins/jobs/submit", submit_job)
        router.post("/api/plugins/jobs/interactive", create_interactive)
        router.post("/api/plugins/jobs/:jobId/cancel", cancel_job)
        router.delete("/api/plugins/jobs/:jobId", cancel_job)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/drain", drain_gpu)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/resume", resume_gpu)
        router.post("/api/plugins/jobs/drain-guard/reconcile", reconcile_drain_guard)
