"""Module 3: Unified Slurm 26.11 Jobs, GPU/Precision Picker, and Single-GPU Drain/Resume API."""
from __future__ import annotations

from typing import Any

from rexp.hub.kernel.contracts import (
    SubmitJobSpec,
    ok_envelope,
    validate_gpu_index,
    validate_job_id,
    validate_slurm_ident,
)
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
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")


def _require_writer(req: dict[str, Any]) -> None:
    """Allow write actions for non-viewer authenticated callers (default `none` is admin)."""
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    if getattr(user, "role", None) == "viewer":
        raise RouteError(403, "Write access denied for viewer role", code="FORBIDDEN")


def _resolve_target_slurm_gpu(
    ctx: Any,
    node: str,
    requested_idx: int,
    *,
    index_space: str = "physical",
) -> tuple[int, int | None]:
    """Translate requested GPU index into `(slurm_idx, physical_idx)` using store mapping."""
    mapping = ctx.store.get_node_gpu_mapping(node)
    if index_space == "slurm":
        return requested_idx, mapping["slurmToPhysical"].get(requested_idx)
    if mapping["nodeId"] is not None:
        if requested_idx in mapping["excludedGpus"]:
            raise RouteError(
                409,
                f"Physical GPU {requested_idx} on {node} is statically excluded (hardware_fault) and not managed by Slurm",
                code="EXCLUDED_GPU",
            )
        if mapping["physicalToSlurm"]:
            if requested_idx not in mapping["physicalToSlurm"]:
                raise RouteError(
                    400,
                    f"Physical GPU {requested_idx} on {node} has no mapped Slurm GRES index",
                    code="UNMAPPED_GPU_INDEX",
                )
            return mapping["physicalToSlurm"][requested_idx], requested_idx
    return requested_idx, requested_idx


def _merge_job_reports(jobs: list[dict[str, Any]], reports: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if not reports:
        return jobs
    out: list[dict[str, Any]] = []
    for j in jobs:
        jid = str(j.get("jobId") or "")
        stored = reports.get(jid)
        if stored:
            base_rep = dict(j.get("report") or {}) if isinstance(j.get("report"), dict) else {}
            merged = {**base_rep, **stored}
            out.append({**j, "report": merged})
        else:
            out.append(j)
    return out


def _sync_slurm_overlay(ctx: Any) -> None:
    prov = ctx.get_provider("slurm-nodes")
    if prov is not None and hasattr(prov, "refresh"):
        try:
            prov.refresh(ctx)
        except Exception:
            pass


def run_drain_guard_reconcile(
    store: Any,
    sched: Any,
    *,
    require_fresh: bool = True,
    max_stale_ms: int = 30_000,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Run one SingleGpuDrainGuard sweep with store-derived excluded/mapping metadata."""
    hw_faults: dict[str, list[int]] = {}
    phys_maps: dict[str, dict[int, int]] = {}
    for node in store.list_nodes():
        sname = str(node.get("slurmNode") or node["id"])
        mapping = store.get_node_gpu_mapping(node["id"])
        if mapping["excludedGpus"]:
            hw_faults[sname] = list(mapping["excludedGpus"])
        if mapping["physicalToSlurm"]:
            phys_maps[sname] = dict(mapping["physicalToSlurm"])
    guard = SingleGpuDrainGuard(
        sched,
        hardware_fault_gpus=hw_faults,
        physical_to_slurm_index=phys_maps,
    )
    return guard.reconcile_all(
        store,
        require_fresh=require_fresh,
        max_stale_ms=max_stale_ms,
        now_ms=now_ms,
    )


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
            avail_gpu_types: dict[str, int] = {}
            all_features: set[str] = set()
            for n in nodes:
                for p in n.get("partitions") or []:
                    partitions.add(p)
                for gtype, cnt in (n.get("gpuTypes") or {}).items():
                    gpu_types[gtype] = gpu_types.get(gtype, 0) + int(cnt)
                for gtype, cnt in (n.get("availableGpuTypes") or {}).items():
                    avail_gpu_types[gtype] = avail_gpu_types.get(gtype, 0) + int(cnt)
                for feat in n.get("features") or []:
                    all_features.add(feat)

            precision = sorted(f for f in all_features if f in {"fp16", "bf16", "fp8", "fp4", "fp64"})
            interconnect = sorted(f for f in all_features if f in {"nvlink", "p2p", "pcie4", "pcie5"})
            vram = sorted(f for f in all_features if f.startswith("vram"))
            zones = sorted(f for f in all_features if f.startswith("zone-"))
            return {
                "available": bool(sched and sched.is_available()),
                "partitions": sorted(partitions),
                "gpuTypes": [
                    {"name": k, "total": v, "available": avail_gpu_types.get(k, 0)}
                    for k, v in sorted(gpu_types.items())
                ],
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
                        "availableGpuTypes": n.get("availableGpuTypes") or {},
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
            reports = ctx.store.get_job_reports()
            return {"available": True, "jobs": _merge_job_reports(sched.list_jobs(), reports)}

        def list_history(req: dict[str, Any]) -> dict[str, Any]:
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                return {"available": False, "historyAvailable": False, "jobs": [], "status": sched.status()}
            try:
                limit = max(1, min(200, int(req["query"].get("limit", "50"))))
            except ValueError:
                limit = 50
            reports = ctx.store.get_job_reports()
            try:
                raw_jobs = sched.job_history(limit=limit)
                warning = getattr(sched, "last_history_warning", None)
            except Exception as exc:
                raw_jobs = []
                warning = str(exc)
            if warning:
                return {
                    "available": True,
                    "historyAvailable": False,
                    "warning": str(warning),
                    "jobs": [],
                }
            return {
                "available": True,
                "historyAvailable": True,
                "jobs": _merge_job_reports(raw_jobs, reports),
            }

        def submit_job(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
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
            _require_writer(req)
            body = dict(req.get("body") or {})
            body["job_kind"] = "interactive"
            req_copy = {**req, "body": body}
            return submit_job(req_copy)

        def cancel_job(req: dict[str, Any]) -> dict[str, Any]:
            _require_writer(req)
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

        def report_job_progress(req: dict[str, Any]) -> dict[str, Any]:
            """Lightweight self-report endpoint for Slurm jobs (`progress`, `stage`, `metrics`)."""
            _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                job_id = validate_job_id(req["params"]["jobId"])
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_JOB_ID") from exc

            payload: dict[str, Any] = {}
            if "progress" in body and body["progress"] is not None:
                try:
                    prog = float(body["progress"])
                except (TypeError, ValueError) as exc:
                    raise RouteError(400, "progress must be numeric", code="INVALID_REPORT") from exc
                if not (0.0 <= prog <= 100.0):
                    raise RouteError(400, "progress must be between 0 and 100", code="INVALID_REPORT")
                payload["progress"] = prog
            if "stage" in body and body["stage"] is not None:
                payload["stage"] = str(body["stage"]).strip()[:80]
            if "message" in body and body["message"] is not None:
                payload["message"] = str(body["message"]).strip()[:300]
            if "metrics" in body and body["metrics"] is not None:
                if not isinstance(body["metrics"], dict):
                    raise RouteError(400, "metrics must be a JSON object", code="INVALID_REPORT")
                if len(body["metrics"]) > 64:
                    raise RouteError(400, "metrics cannot exceed 64 keys", code="INVALID_REPORT")
                payload["metrics"] = dict(body["metrics"])

            if not payload:
                raise RouteError(400, "Provide at least one of: progress, stage, message, metrics", code="INVALID_REPORT")

            saved = ctx.store.save_job_report(job_id, payload)
            return ok_envelope(job_id=job_id, message=f"Recorded progress report for job {job_id}", data=saved)

        def drain_gpu(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            if not sched.is_available():
                raise RouteError(503, "Scheduler backend is unavailable", code="SCHEDULER_UNAVAILABLE")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                node = validate_slurm_ident(req["params"]["node"], label="node")
                req_idx = validate_gpu_index(int(req["params"]["gpuIndex"]))
                index_space = str(body.get("indexSpace") or "physical").strip().lower()
                if index_space not in ("physical", "slurm"):
                    raise ValueError("indexSpace must be 'physical' or 'slurm'")
                slurm_idx, phys_idx = _resolve_target_slurm_gpu(ctx, node, req_idx, index_space=index_space)
                raw_reason = str(body.get("reason") or "operator_excluded").strip()
                kind = str(body.get("kind") or "manual").strip().lower()
                low_reason = raw_reason.lower()
                if low_reason.startswith((MANUAL_EXCLUDE_PREFIX, HARDWARE_FAULT_PREFIX)):
                    reason = raw_reason
                elif kind == "hardware_fault":
                    reason = f"{HARDWARE_FAULT_PREFIX}{raw_reason}"
                else:
                    reason = f"{MANUAL_EXCLUDE_PREFIX}{raw_reason}"
                result = sched.drain_gpu(node, slurm_idx, reason)
            except RouteError:
                raise
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_DRAIN_ARGS") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="DRAIN_FAILED") from exc
            if isinstance(result.get("details"), dict):
                result["details"]["slurmIndex"] = slurm_idx
                result["details"]["physicalIndex"] = phys_idx
            ctx.store.record_event(
                level="warn",
                source="module:jobs",
                node_id=node,
                message=f"Manually drained {node} Slurm GPU {slurm_idx} (physical={phys_idx}): {reason}",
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
                req_idx = validate_gpu_index(int(req["params"]["gpuIndex"]))
                index_space = str(body.get("indexSpace") or "physical").strip().lower()
                if index_space not in ("physical", "slurm"):
                    raise ValueError("indexSpace must be 'physical' or 'slurm'")
                slurm_idx, phys_idx = _resolve_target_slurm_gpu(ctx, node, req_idx, index_space=index_space)
            except RouteError:
                raise
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESUME_ARGS") from exc

            # Refuse resuming hardware_fault GPUs (case-insensitive) unless explicitly forced
            nodes = sched.list_nodes()
            matched = next((n for n in nodes if n.get("name") == node), None)
            if matched:
                for d in matched.get("drainedGpus") or []:
                    if int(d.get("index", -1)) == slurm_idx and str(d.get("reason") or "").strip().lower().startswith(HARDWARE_FAULT_PREFIX):
                        if not force:
                            raise RouteError(
                                409,
                                f"GPU {slurm_idx} on {node} is marked hardware_fault; pass force=true to override",
                                code="HARDWARE_FAULT_PROTECTED",
                            )
            try:
                result = sched.resume_gpu(node, slurm_idx)
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_RESUME_ARGS") from exc
            except KeyError as exc:
                raise RouteError(404, str(exc), code="NODE_NOT_FOUND") from exc
            except Exception as exc:
                raise RouteError(500, str(exc), code="RESUME_FAILED") from exc
            if isinstance(result.get("details"), dict):
                result["details"]["slurmIndex"] = slurm_idx
                result["details"]["physicalIndex"] = phys_idx
            ctx.store.record_event(
                level="info",
                source="module:jobs",
                node_id=node,
                message=f"Resumed {node} Slurm GPU {slurm_idx} (physical={phys_idx})",
            )
            _sync_slurm_overlay(ctx)
            return result

        def reconcile_drain_guard(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            sched = _require_scheduler(ctx)
            res = run_drain_guard_reconcile(ctx.store, sched, require_fresh=True, max_stale_ms=30_000)
            _sync_slurm_overlay(ctx)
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
        router.post("/api/plugins/jobs/:jobId/report", report_job_progress)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/drain", drain_gpu)
        router.post("/api/plugins/jobs/nodes/:node/gpus/:gpuIndex/resume", resume_gpu)
        router.post("/api/plugins/jobs/drain-guard/reconcile", reconcile_drain_guard)
