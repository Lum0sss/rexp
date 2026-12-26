"""Module 5: Unified Cloud Compute API (AutoDL, SCNet, MornAI + Mock fallback)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from rexp.hub.kernel.contracts import parse_strict_bool, parse_strict_int
from rexp.hub.kernel.host import RouteError

CLOUD_PROVIDER_IDS = ("autodl", "scnet", "mornai")


def _require_admin(req: dict[str, Any]) -> None:
    user = req.get("user")
    if user is None:
        raise RouteError(401, "Unauthorized", code="UNAUTHORIZED")
    if getattr(user, "role", None) != "admin":
        raise RouteError(403, "Admin role required", code="FORBIDDEN")


class CloudModulePlugin:
    id = "cloud"
    name = "Cloud Compute Providers"
    version = "0.2.0"
    description = "统一云算力插件路由（AutoDL / SCNet / MornAI 实例列表、余额账单、SSH 信息与开关机控制）。"

    def _get_cloud_provider(self, ctx: Any, provider_id: str) -> Any:
        if provider_id not in CLOUD_PROVIDER_IDS:
            raise RouteError(404, f"Unknown cloud provider: {provider_id}")
        prov = ctx.get_provider(provider_id)
        if prov is None:
            raise RouteError(404, f"Cloud provider disabled or not registered: {provider_id}")
        return prov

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

        router.get("/api/plugins/cloud/providers", list_providers)
        router.get("/api/plugins/cloud/instances", list_instances)
        router.get("/api/plugins/cloud/:provider/wallet", get_wallet)
        router.get("/api/plugins/cloud/:provider/bills", get_bills)
        router.get("/api/plugins/cloud/:provider/instances/:instanceId/ssh", get_ssh)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/power", power_instance)
