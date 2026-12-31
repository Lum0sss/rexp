"""Module 1: Real-time GPU/CPU Resource Monitor REST API (web/src/lib/api.ts compatible)."""
from __future__ import annotations

from typing import Any, Mapping

from rexp.hub.kernel.contracts import evaluate_node_free_vram, parse_min_free_vram_gb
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
        def get_snapshot(req: dict[str, Any]) -> dict[str, Any]:
            try:
                min_free_gb = parse_min_free_vram_gb(req.get("query"))
            except ValueError as exc:
                raise RouteError(400, str(exc), code="INVALID_MIN_FREE_VRAM") from exc

            snap = ctx.store.build_snapshot()
            if min_free_gb is None:
                return snap

            mon_state = snap.get("monitoring") if isinstance(snap.get("monitoring"), Mapping) else {}
            if not mon_state and hasattr(ctx, "host") and hasattr(ctx.host, "get_monitoring_state"):
                try:
                    mon_state = ctx.host.get_monitoring_state() or {}
                except Exception:
                    mon_state = {}
            monitoring_active = bool(mon_state.get("active", True))
            allow_standby_cache = not monitoring_active
            snap_ts = snap.get("ts")

            if (
                allow_standby_cache
                and min_free_gb > 0.0
                and hasattr(ctx, "host")
                and hasattr(ctx.host, "refresh_standby_telemetry")
            ):
                needs_refresh = False
                for n in snap.get("nodes") or []:
                    if not isinstance(n, Mapping):
                        continue
                    if str(n.get("status") or "").strip().lower() != "running" or n.get("noGpu"):
                        continue
                    n_channels = n.get("channels")
                    if isinstance(n_channels, Mapping):
                        gpu_ch = n_channels.get("gpu")
                        if isinstance(gpu_ch, Mapping):
                            g_state = str(gpu_ch.get("state") or "").strip().lower()
                            if g_state in ("error", "disconnected", "disabled"):
                                continue
                    if not evaluate_node_free_vram(
                        n,
                        min_free_mib=0.0,
                        allow_standby_cache=True,
                        now_ms=snap_ts,
                    )["telemetryAvailable"]:
                        needs_refresh = True
                        break
                if needs_refresh:
                    try:
                        ctx.host.refresh_standby_telemetry()
                        snap = ctx.store.build_snapshot()
                        snap_ts = snap.get("ts")
                    except Exception:
                        pass

            min_free_mib = min_free_gb * 1024.0
            filtered_nodes: list[dict[str, Any]] = []
            for node in snap.get("nodes") or []:
                ev = evaluate_node_free_vram(
                    node,
                    min_free_mib=min_free_mib,
                    allow_standby_cache=allow_standby_cache,
                    now_ms=snap_ts,
                )
                if min_free_gb > 0.0 and (not ev["telemetryAvailable"] or ev["matchingGpus"] <= 0):
                    continue
                enriched = dict(node)
                enriched["matchingFreeVramGpus"] = ev["matchingGpus"] if ev["telemetryAvailable"] else 0
                enriched["maxFreeVramMiB"] = ev["maxFreeVramMiB"]
                filtered_nodes.append(enriched)

            if min_free_gb > 0.0:
                filtered_nodes.sort(key=lambda n: (-(n.get("maxFreeVramMiB") or 0), str(n.get("id") or "")))

            snap["nodes"] = filtered_nodes
            snap["summary"] = ctx.store.compute_summary(filtered_nodes)
            snap["filter"] = {"minFreeVramGb": min_free_gb}
            return snap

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
