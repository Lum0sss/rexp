"""Module 5: Unified Cloud Compute API (AutoDL, SCNet + HPC/efile, MornAI + Mock fallback)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping

from rexp.hub.kernel.contracts import parse_strict_bool, parse_strict_int
from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.providers.scnet import _validate_efile_path, _validate_hpc_ident

CLOUD_PROVIDER_IDS = ("autodl", "scnet", "mornai")


def _require_authenticated(req: dict[str, Any]) -> Any:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    return user


def _require_writer(req: dict[str, Any]) -> Any:
    user = _require_authenticated(req)
    if getattr(user, "role", None) not in ("writer", "admin"):
        raise RouteError(403, "Writer or admin role required", code="FORBIDDEN")
    return user


def _require_admin(req: dict[str, Any]) -> None:
    user = _require_authenticated(req)
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")


def _translate_scnet_error(exc: Exception) -> RouteError:
    if isinstance(exc, RouteError):
        return exc
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "BW1000 HPC jobs require ppn >=" in msg or "Final GAP_PPN" in msg:
            return RouteError(400, msg, code="BW1000_LOW_PPN")
        return RouteError(400, msg, code="INVALID_PARAMETER")
    if isinstance(exc, KeyError):
        return RouteError(404, str(exc), code="NOT_FOUND")
    if isinstance(exc, RuntimeError):
        return RouteError(502, str(exc), code="SCNET_UPSTREAM_ERROR")
    return RouteError(502, str(exc), code="SCNET_UPSTREAM_ERROR")


def _parse_strict_json_bool(value: Any, label: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"{label} must be a boolean, got {value!r}")


class CloudModulePlugin:
    id = "cloud"
    name = "Cloud Compute Providers"
    version = "0.2.0"
    description = "统一云算力插件路由（AutoDL / SCNet 实例与 HPC/Slurm/efile 调度 / MornAI 实例列表、余额账单、SSH 信息与开关机控制）。"

    def _get_cloud_provider(self, ctx: Any, provider_id: str) -> Any:
        if provider_id not in CLOUD_PROVIDER_IDS:
            raise RouteError(404, f"Unknown cloud provider: {provider_id}")
        prov = ctx.get_provider(provider_id)
        if prov is None:
            raise RouteError(404, f"Cloud provider disabled or not registered: {provider_id}")
        return prov

    def _resolve_scnet_backend(self, ctx: Any) -> tuple[Any, bool]:
        scnet_prov = ctx.get_provider("scnet")
        if scnet_prov is not None and hasattr(scnet_prov, "is_configured") and scnet_prov.is_configured():
            return scnet_prov, False
        mock_prov = ctx.get_provider("mock")
        if mock_prov is not None and hasattr(mock_prov, "get_mock_scnet_hpc_clusters"):
            return mock_prov, True
        if scnet_prov is not None:
            return scnet_prov, False
        raise RouteError(503, "SCNet provider is disabled or not registered", code="SCNET_UNAVAILABLE")

    def _resolve_scnet_cluster_and_jm(
        self,
        prov: Any,
        *,
        cluster_id: str | None,
        job_manager_id: str | None,
        require_cluster: bool = False,
        resolve_jm: bool = True,
    ) -> tuple[str, str]:
        raw_cid = str(cluster_id or "").strip()
        raw_jm = str(job_manager_id or "").strip()
        cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""

        if not cid:
            if require_cluster:
                raise ValueError("clusterId is required")
            regions = prov.list_regions()
            if not regions:
                raise RouteError(404, "No authorized SCNet region found", code="SCNET_CLUSTER_NOT_FOUND")
            if not resolve_jm or jm_id:
                cid = str(regions[0]["clusterId"]).strip()
            else:
                last_err: Exception | None = None
                for reg in regions:
                    cand_cid = str(reg.get("clusterId") or "").strip()
                    if not cand_cid:
                        continue
                    try:
                        cl_res = prov.list_hpc_clusters(cand_cid)
                        clusters = list(cl_res.get("clusters") or [])
                        for item in clusters:
                            cand_jm = str(item.get("jobManagerId") or "").strip()
                            if cand_jm:
                                return cand_cid, _validate_hpc_ident(cand_jm, "jobManagerId")
                    except RuntimeError as exc:
                        last_err = exc
                if last_err is not None:
                    raise last_err
                raise RouteError(404, "No authorized SCNet HPC cluster found", code="SCNET_CLUSTER_NOT_FOUND")

        if resolve_jm and not jm_id:
            cl_res = prov.list_hpc_clusters(cid)
            clusters = list(cl_res.get("clusters") or [])
            for item in clusters:
                cand_jm = str(item.get("jobManagerId") or "").strip()
                if cand_jm:
                    jm_id = _validate_hpc_ident(cand_jm, "jobManagerId")
                    break
            if not jm_id:
                raise RouteError(
                    404,
                    f"No HPC job manager found for SCNet cluster {cid}",
                    code="SCNET_CLUSTER_NOT_FOUND",
                )

        return cid, jm_id

    @staticmethod
    def _record_scnet_event(
        ctx: Any,
        *,
        level: str,
        message: str,
        meta: Mapping[str, Any],
    ) -> None:
        store = getattr(ctx, "store", None)
        if store is not None and hasattr(store, "record_event"):
            try:
                store.record_event(
                    level=level,
                    source="module:cloud:scnet",
                    message=message,
                    meta=dict(meta),
                )
            except Exception:
                pass

    def register_routes(self, router: Any, ctx: Any) -> None:
        def list_providers(_req: dict[str, Any]) -> dict[str, Any]:
            statuses: list[dict[str, Any]] = []
            for pid in CLOUD_PROVIDER_IDS:
                prov = ctx.get_provider(pid)
                if prov is None:
                    statuses.append({"id": pid, "configured": False, "enabled": False, "message": "disabled"})
                else:
                    st = prov.provider_status()
                    st["enabled"] = True
                    statuses.append(st)
            return {"providers": statuses}

        def list_instances(_req: dict[str, Any]) -> dict[str, Any]:
            all_instances: list[dict[str, Any]] = []
            provider_states: dict[str, dict[str, Any]] = {}
            any_configured = False

            def _fetch_one(pid: str) -> tuple[str, dict[str, Any], list[dict[str, Any]], bool]:
                prov = ctx.get_provider(pid)
                if prov is None:
                    return pid, {"configured": False, "enabled": False}, [], False
                was_cfg = bool(prov.is_configured()) if hasattr(prov, "is_configured") else False
                try:
                    res = prov.list_instances()
                    is_cfg = bool(res.get("configured"))
                    state: dict[str, Any] = {
                        "configured": is_cfg,
                        "enabled": True,
                        "message": res.get("message", ""),
                    }
                    if res.get("error"):
                        state["error"] = str(res["error"])
                    if res.get("regionErrors"):
                        state["regionErrors"] = dict(res["regionErrors"])
                    return pid, state, list(res.get("instances") or []), is_cfg
                except Exception as exc:
                    return pid, {"configured": was_cfg, "enabled": True, "error": str(exc)}, [], was_cfg

            with ThreadPoolExecutor(max_workers=len(CLOUD_PROVIDER_IDS), thread_name_prefix="rexp-cloud") as pool:
                for pid, state, insts, is_cfg in pool.map(_fetch_one, CLOUD_PROVIDER_IDS):
                    provider_states[pid] = state
                    if is_cfg:
                        any_configured = True
                    all_instances.extend(insts)

            # In mock mode when no live cloud credentials are set, surface mock cloud instances
            mock_prov = ctx.get_provider("mock")
            if not any_configured and mock_prov is not None and hasattr(mock_prov, "get_mock_cloud_instances"):
                all_instances.extend(mock_prov.get_mock_cloud_instances())

            return {"instances": all_instances, "providers": provider_states}

        def get_wallet(req: dict[str, Any]) -> dict[str, Any]:
            pid = req["params"]["provider"]
            prov = self._get_cloud_provider(ctx, pid)
            if not hasattr(prov, "get_wallet"):
                return {"configured": prov.is_configured(), "provider": pid, "balance": None, "message": "Wallet API not supported by provider"}
            try:
                return prov.get_wallet()
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def get_bills(req: dict[str, Any]) -> dict[str, Any]:
            pid = req["params"]["provider"]
            prov = self._get_cloud_provider(ctx, pid)
            if not hasattr(prov, "list_bills"):
                return {"configured": prov.is_configured(), "provider": pid, "bills": [], "message": "Billing API not supported by provider"}
            q = req.get("query") or {}
            try:
                page_index = parse_strict_int(q.get("pageIndex") or 1, "pageIndex")
                page_size = parse_strict_int(q.get("pageSize") or 20, "pageSize")
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_PAGINATION") from exc
            if page_index < 1 or page_index > 10000:
                raise RouteError(400, "pageIndex must be between 1 and 10000", code="INVALID_PAGINATION")
            page_size = max(1, min(200, page_size))
            try:
                return prov.list_bills(
                    date_from=str(q.get("dateFrom") or q.get("date_from") or ""),
                    date_to=str(q.get("dateTo") or q.get("date_to") or ""),
                    page_index=page_index,
                    page_size=page_size,
                )
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def get_ssh(req: dict[str, Any]) -> dict[str, Any]:
            pid = req["params"]["provider"]
            inst_id = req["params"]["instanceId"]
            prov = self._get_cloud_provider(ctx, pid)
            q = req.get("query") or {}
            try:
                if pid == "scnet":
                    return prov.get_ssh_info(inst_id, cluster_id=q.get("clusterId") or q.get("cluster_id"))
                return prov.get_ssh_info(inst_id)
            except KeyError as exc:
                raise RouteError(404, str(exc)) from exc
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        def power_instance(req: dict[str, Any]) -> dict[str, Any]:
            _require_admin(req)
            pid = req["params"]["provider"]
            inst_id = req["params"]["instanceId"]
            prov = self._get_cloud_provider(ctx, pid)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            action = str(body.get("action") or "").strip().lower()
            if not action:
                raise RouteError(400, "action is required (on | off | non_gpu | release)")
            if action == "release":
                if body.get("confirm") is not True:
                    raise RouteError(
                        400,
                        "Releasing a cloud instance permanently destroys it; pass confirm=true explicitly",
                        code="CONFIRMATION_REQUIRED",
                    )
            try:
                if pid == "scnet":
                    save_env = parse_strict_bool(body.get("saveEnv"), "saveEnv", default=False)
                    result = prov.power_action(
                        inst_id,
                        action,
                        cluster_id=body.get("clusterId") or body.get("cluster_id"),
                        save_env=save_env,
                    )
                elif pid == "autodl":
                    result = prov.power_action(inst_id, action, tier=body.get("tier"))
                else:
                    result = prov.power_action(inst_id, action)
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

            actor = getattr(req.get("user"), "user_id", "admin")
            ctx.store.record_event(
                level="warn" if action == "release" else "info",
                source=f"module:cloud:{pid}",
                message=f"Cloud power action '{action}' on {pid}/{inst_id} by {actor}",
                meta={"provider": pid, "instanceId": inst_id, "action": action, "actor": actor},
            )
            return result

        # -------- SCNet BW1000 HPC / Slurm & efile routes --------

        def scnet_hpc_clusters(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            try:
                if is_mock:
                    return prov.get_mock_scnet_hpc_clusters(cluster_id=raw_cid)
                if raw_cid is not None:
                    cid = _validate_hpc_ident(raw_cid, "clusterId")
                    if not prov.is_configured():
                        return {
                            "configured": False,
                            "provider": "scnet",
                            "clusterId": cid,
                            "regions": [],
                            "clusters": [],
                            "message": "SCNet credentials not configured",
                        }
                    res = prov.list_hpc_clusters(cid)
                    regions = prov.list_regions()
                    res["regions"] = regions or [{"clusterId": cid, "clusterName": cid}]
                    return res

                if not prov.is_configured():
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "regions": [],
                        "clusters": [],
                        "message": "SCNet credentials not configured",
                    }
                regions = prov.list_regions()
                all_clusters: list[dict[str, Any]] = []
                region_errors: dict[str, str] = {}
                for reg in regions:
                    cid = str(reg.get("clusterId") or "").strip()
                    if not cid:
                        continue
                    try:
                        cl_res = prov.list_hpc_clusters(cid)
                        for cl in list(cl_res.get("clusters") or []):
                            entry = dict(cl)
                            entry.setdefault("clusterName", reg.get("clusterName") or cid)
                            all_clusters.append(entry)
                    except RuntimeError as exc:
                        region_errors[cid] = str(exc)
                out: dict[str, Any] = {
                    "configured": True,
                    "provider": "scnet",
                    "regions": regions,
                    "clusters": all_clusters,
                }
                if region_errors:
                    out["regionErrors"] = region_errors
                return out
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_queues(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_jm = str(q.get("jobManagerId") or q.get("job_manager_id") or "").strip() or None
            try:
                if is_mock:
                    return prov.get_mock_scnet_hpc_queues(cluster_id=raw_cid, job_manager_id=raw_jm)
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "jobManagerId": jm_id,
                        "queues": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, jm_id = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=raw_jm,
                    require_cluster=False,
                    resolve_jm=True,
                )
                return prov.list_hpc_queues(cid, jm_id)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_jobs(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_jm = str(q.get("jobManagerId") or q.get("job_manager_id") or "").strip() or None
            raw_limit = q.get("limit")
            raw_state = str(q.get("state") or "").strip() or None
            raw_job_id = str(q.get("jobId") or q.get("job_id") or "").strip() or None
            try:
                limit = parse_strict_int(raw_limit if raw_limit not in (None, "") else 50, "limit")
                if limit < 1:
                    raise ValueError("limit must be >= 1")
                limit = min(200, limit)

                if is_mock:
                    return prov.get_mock_scnet_hpc_jobs(
                        cluster_id=raw_cid,
                        job_manager_id=raw_jm,
                        limit=limit,
                        job_id=raw_job_id,
                        state=raw_state,
                    )
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "jobManagerId": jm_id,
                        "total": 0,
                        "jobs": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, jm_id = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=raw_jm,
                    require_cluster=False,
                    resolve_jm=True,
                )
                return prov.list_hpc_jobs(
                    cid,
                    jm_id,
                    limit=limit,
                    job_id=raw_job_id,
                    state=raw_state,
                )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_hpc_submit(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                raw_jm = body.get("jobManagerId") if "jobManagerId" in body else body.get("job_manager_id")
                raw_queue = body.get("queue")
                queue = _validate_hpc_ident(raw_queue, "queue")
                cmd = str(body.get("cmd") or "").strip()
                if not cmd:
                    raise ValueError("cmd is required for SCNet HPC job submission")
                raw_work_dir = body.get("workDir") if "workDir" in body else body.get("work_dir")
                work_dir = _validate_efile_path(raw_work_dir)
                raw_job_name = body.get("jobName") if "jobName" in body else body.get("job_name")
                job_name = str(raw_job_name or "rexp-hpc-job").strip() or "rexp-hpc-job"

                raw_nnodes = body.get("nnodes")
                nnodes = parse_strict_int(raw_nnodes, "nnodes", default=1)
                if nnodes < 1 or nnodes > 256:
                    raise ValueError("nnodes must be between 1 and 256")
                raw_ppn = body.get("ppn")
                ppn = parse_strict_int(raw_ppn, "ppn") if raw_ppn is not None else None
                if ppn is not None and (ppn < 1 or ppn > 256):
                    raise ValueError("ppn must be between 1 and 256")
                raw_dcu = body.get("dcu")
                dcu = parse_strict_int(raw_dcu, "dcu", default=1)
                if dcu < 0 or dcu > 16:
                    raise ValueError("dcu must be between 0 and 16")

                raw_wall = body.get("wallTime") if "wallTime" in body else body.get("wall_time")
                wall_time = str(raw_wall or "02:00:00").strip() or "02:00:00"
                raw_stdout = body.get("stdoutPath") if "stdoutPath" in body else body.get("stdout_path")
                stdout_path = str(raw_stdout).strip() if raw_stdout else None
                raw_stderr = body.get("stderrPath") if "stderrPath" in body else body.get("stderr_path")
                stderr_path = str(raw_stderr).strip() if raw_stderr else None
                raw_accel = body.get("acceleratorType") if "acceleratorType" in body else body.get("accelerator_type")
                accelerator_type = str(raw_accel).strip() if raw_accel else None

                raw_allow_low = body.get("allowLowPpn") if "allowLowPpn" in body else body.get("allow_low_ppn")
                allow_low_ppn = _parse_strict_json_bool(raw_allow_low, "allowLowPpn", default=False)

                if is_mock:
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else None
                    result = prov.mock_scnet_submit_hpc_job(
                        cid,
                        jm_id,
                        queue=queue,
                        cmd=cmd,
                        work_dir=work_dir,
                        job_name=job_name,
                        nnodes=nnodes,
                        ppn=ppn,
                        dcu=dcu,
                        wall_time=wall_time,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                        accelerator_type=accelerator_type,
                        allow_low_ppn=allow_low_ppn,
                    )
                else:
                    if prov.is_configured():
                        cid, jm_id = self._resolve_scnet_cluster_and_jm(
                            prov,
                            cluster_id=cid,
                            job_manager_id=str(raw_jm or "").strip() or None,
                            require_cluster=True,
                            resolve_jm=True,
                        )
                    else:
                        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else "unconfigured"
                    result = prov.submit_hpc_job(
                        cid,
                        jm_id,
                        queue=queue,
                        cmd=cmd,
                        work_dir=work_dir,
                        job_name=job_name,
                        nnodes=nnodes,
                        ppn=ppn,
                        dcu=dcu,
                        wall_time=wall_time,
                        stdout_path=stdout_path,
                        stderr_path=stderr_path,
                        accelerator_type=accelerator_type,
                        allow_low_ppn=allow_low_ppn,
                    )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="info",
                    message=(
                        f"SCNet HPC job '{result.get('jobName') or job_name}' "
                        f"({result.get('jobId') or '-'}) submitted on cluster {cid} queue {queue} by {actor}"
                    ),
                    meta={
                        "provider": "scnet",
                        "action": "hpc_submit",
                        "clusterId": cid,
                        "jobManagerId": result.get("jobManagerId") or "",
                        "jobId": result.get("jobId") or "",
                        "queue": queue,
                        "nnodes": result.get("nnodes"),
                        "ppn": result.get("ppn"),
                        "dcu": result.get("dcu"),
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        def scnet_hpc_cancel(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            if body.get("confirm") is not True:
                raise RouteError(
                    400,
                    "Cancelling an SCNet HPC job requires explicit confirm=true",
                    code="CONFIRMATION_REQUIRED",
                )
            prov, is_mock = self._resolve_scnet_backend(ctx)
            try:
                job_id = _validate_hpc_ident(req["params"]["jobId"], "jobId")
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                raw_jm = body.get("jobManagerId") if "jobManagerId" in body else body.get("job_manager_id")

                if is_mock:
                    jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else None
                    result = prov.mock_scnet_cancel_hpc_job(cid, jm_id, job_id)
                else:
                    if prov.is_configured():
                        cid, jm_id = self._resolve_scnet_cluster_and_jm(
                            prov,
                            cluster_id=cid,
                            job_manager_id=str(raw_jm or "").strip() or None,
                            require_cluster=True,
                            resolve_jm=True,
                        )
                    else:
                        jm_id = _validate_hpc_ident(raw_jm, "jobManagerId") if raw_jm else "unconfigured"
                    result = prov.cancel_hpc_job(cid, jm_id, job_id)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="warn",
                    message=f"SCNet HPC job {job_id} cancelled on cluster {cid} by {actor}",
                    meta={
                        "provider": "scnet",
                        "action": "hpc_cancel",
                        "clusterId": cid,
                        "jobManagerId": result.get("jobManagerId") or "",
                        "jobId": job_id,
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        def scnet_efile_ls(req: dict[str, Any]) -> dict[str, Any]:
            _require_authenticated(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            q = req.get("query") or {}
            raw_cid = str(q.get("clusterId") or q.get("cluster_id") or "").strip() or None
            raw_path = str(q.get("path") or "").strip() or None
            raw_start = q.get("start")
            raw_limit = q.get("limit")
            order_by = str(q.get("orderBy") or q.get("order_by") or "name").strip() or "name"
            order = str(q.get("order") or "asc").strip().lower() or "asc"
            try:
                start = parse_strict_int(raw_start if raw_start not in (None, "") else 0, "start")
                if start < 0:
                    raise ValueError("start must be >= 0")
                limit = parse_strict_int(raw_limit if raw_limit not in (None, "") else 100, "limit")
                if limit < 1:
                    raise ValueError("limit must be >= 1")
                limit = min(1000, limit)
                if raw_path is not None:
                    raw_path = _validate_efile_path(raw_path)

                if is_mock:
                    return prov.mock_scnet_efile_ls(
                        cluster_id=raw_cid,
                        path=raw_path,
                        start=start,
                        limit=limit,
                    )
                if not prov.is_configured():
                    cid = _validate_hpc_ident(raw_cid, "clusterId") if raw_cid else ""
                    return {
                        "configured": False,
                        "provider": "scnet",
                        "clusterId": cid,
                        "path": raw_path or "/",
                        "total": 0,
                        "entries": [],
                        "message": "SCNet credentials not configured",
                    }
                cid, _ = self._resolve_scnet_cluster_and_jm(
                    prov,
                    cluster_id=raw_cid,
                    job_manager_id=None,
                    require_cluster=False,
                    resolve_jm=False,
                )
                target_path = raw_path or prov.default_efile_home(cid)
                return prov.efile_ls(
                    cid,
                    target_path,
                    start=start,
                    limit=limit,
                    order_by=order_by,
                    order=order,
                )
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

        def scnet_efile_mkdir(req: dict[str, Any]) -> dict[str, Any]:
            user = _require_writer(req)
            prov, is_mock = self._resolve_scnet_backend(ctx)
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            try:
                raw_cid = body.get("clusterId") if "clusterId" in body else body.get("cluster_id")
                cid = _validate_hpc_ident(raw_cid, "clusterId")
                clean_path = _validate_efile_path(body.get("path"))
                raw_cp = body.get("createParents") if "createParents" in body else body.get("create_parents")
                create_parents = _parse_strict_json_bool(raw_cp, "createParents", default=True)

                if is_mock:
                    result = prov.mock_scnet_efile_mkdir(
                        cluster_id=cid,
                        path=clean_path,
                        create_parents=create_parents,
                    )
                else:
                    result = prov.efile_mkdir(cid, clean_path, create_parents=create_parents)
            except Exception as exc:
                raise _translate_scnet_error(exc) from exc

            if result.get("ok"):
                actor = getattr(user, "user_id", "unknown")
                self._record_scnet_event(
                    ctx,
                    level="info",
                    message=f"SCNet efile directory '{clean_path}' created on cluster {cid} by {actor}",
                    meta={
                        "provider": "scnet",
                        "action": "efile_mkdir",
                        "clusterId": cid,
                        "path": clean_path,
                        "createParents": create_parents,
                        "actor": actor,
                        "mock": is_mock,
                    },
                )
            return result

        router.get("/api/plugins/cloud/providers", list_providers)
        router.get("/api/plugins/cloud/instances", list_instances)
        router.get("/api/plugins/cloud/scnet/hpc/clusters", scnet_hpc_clusters)
        router.get("/api/plugins/cloud/scnet/hpc/queues", scnet_hpc_queues)
        router.get("/api/plugins/cloud/scnet/hpc/jobs", scnet_hpc_jobs)
        router.post("/api/plugins/cloud/scnet/hpc/jobs/submit", scnet_hpc_submit)
        router.post("/api/plugins/cloud/scnet/hpc/jobs/:jobId/cancel", scnet_hpc_cancel)
        router.get("/api/plugins/cloud/scnet/efile/ls", scnet_efile_ls)
        router.post("/api/plugins/cloud/scnet/efile/mkdir", scnet_efile_mkdir)
        router.get("/api/plugins/cloud/:provider/wallet", get_wallet)
        router.get("/api/plugins/cloud/:provider/bills", get_bills)
        router.get("/api/plugins/cloud/:provider/instances/:instanceId/ssh", get_ssh)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/power", power_instance)
