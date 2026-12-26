"""Module 1: Real-time GPU/CPU Resource Monitor REST API (web/src/lib/api.ts compatible)."""
from __future__ import annotations

from typing import Any

from rexp.hub.kernel.host import RouteError

_RECENT_RANGES = {"15m": 450, "30m": 900, "1h": 1800}
_ROLLUP_RANGES = {"6h": 6.0, "24h": 24.0, "7d": 168.0}
_VALID_RANGES = (*_RECENT_RANGES.keys(), *_ROLLUP_RANGES.keys())


class MonitorModulePlugin:
    id = "monitor"
    name = "GPU Resource Monitor"
    version = "0.2.0"
    description = "实时 GPU/CPU 资源看板接口（全网快照、多时间窗历史趋势、按需待机状态与事件日志）。"

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_snapshot(_req: dict[str, Any]) -> dict[str, Any]:
            return ctx.store.build_snapshot()

        def get_status(_req: dict[str, Any]) -> dict[str, Any]:
            return ctx.host.get_monitoring_state()

        def get_history(req: dict[str, Any]) -> dict[str, Any]:
            node_id = req["params"]["id"]
            if not ctx.store.get_node(node_id):
                raise RouteError(404, f"Node not found: {node_id}")
            range_str = str(req["query"].get("range") or "30m").strip()
            if range_str in _RECENT_RANGES:
                return {
                    "nodeId": node_id,
                    "range": range_str,
                    "resolution": "2s",
                    "points": ctx.store.get_recent_history(node_id, _RECENT_RANGES[range_str]),
                }
            if range_str in _ROLLUP_RANGES:
                return {
                    "nodeId": node_id,
                    "range": range_str,
                    "resolution": "1m",
                    "points": ctx.store.get_rolled_up_history(node_id, _ROLLUP_RANGES[range_str]),
                }
            raise RouteError(
                400,
                f"Invalid history range {range_str!r}; expected one of {', '.join(_VALID_RANGES)}",
                code="INVALID_RANGE",
            )

        def get_events(req: dict[str, Any]) -> dict[str, Any]:
            raw_limit = req["query"].get("limit", "50")
            try:
                limit = max(1, min(500, int(raw_limit)))
            except ValueError:
                limit = 50
            return {"events": ctx.store.recent_events(limit)}

        router.get("/api/plugins/monitor/snapshot", get_snapshot)
        router.get("/api/plugins/monitor/status", get_status)
        router.get("/api/plugins/monitor/nodes/:id/history", get_history)
        router.get("/api/plugins/monitor/events", get_events)
