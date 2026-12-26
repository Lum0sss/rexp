"""Module 5: Unified Cloud Compute API (AutoDL, SCNet, MornAI + Mock fallback)."""
from __future__ import annotations

from typing import Any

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

            for pid in CLOUD_PROVIDER_IDS:
                prov = ctx.get_provider(pid)
                if prov is None:
                    provider_states[pid] = {"configured": False, "enabled": False}
                    continue
                try:
                    res = prov.list_instances()
                    is_cfg = bool(res.get("configured"))
                    if is_cfg:
                        any_configured = True
                    provider_states[pid] = {"configured": is_cfg, "enabled": True, "message": res.get("message", "")}
                    all_instances.extend(res.get("instances") or [])
                except Exception as exc:
                    provider_states[pid] = {"configured": True, "enabled": True, "error": str(exc)}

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
                return prov.list_bills(
                    date_from=str(q.get("dateFrom") or q.get("date_from") or ""),
                    date_to=str(q.get("dateTo") or q.get("date_to") or ""),
                    page_index=int(q.get("pageIndex") or 1),
                    page_size=int(q.get("pageSize") or 20),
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
            try:
                if pid == "scnet":
                    return prov.power_action(inst_id, action, cluster_id=body.get("clusterId") or body.get("cluster_id"))
                return prov.power_action(inst_id, action)
            except ValueError as exc:
                raise RouteError(400, str(exc)) from exc
            except Exception as exc:
                raise RouteError(502, str(exc)) from exc

        router.get("/api/plugins/cloud/providers", list_providers)
        router.get("/api/plugins/cloud/instances", list_instances)
        router.get("/api/plugins/cloud/:provider/wallet", get_wallet)
        router.get("/api/plugins/cloud/:provider/bills", get_bills)
        router.get("/api/plugins/cloud/:provider/instances/:instanceId/ssh", get_ssh)
        router.post("/api/plugins/cloud/:provider/instances/:instanceId/power", power_instance)
