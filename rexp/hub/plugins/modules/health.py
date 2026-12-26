"""Module 2: Read-only GPU Health Inspection API (with 4080S P8 Gen1 power-saving fix)."""
from __future__ import annotations

import time
from typing import Any

from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.collectors.health_probe import HealthProbeCollector, parse_gpu_health_output


class HealthModulePlugin:
    id = "health"
    name = "GPU Health Inspector"
    version = "0.2.0"
    description = "按需只读显存/NVML/PCIe/P-state/ECC 健康体检接口，自动识别 P8 空载节能与静态坏卡屏蔽。"

    def register_routes(self, router: Any, ctx: Any) -> None:
        def get_report(req: dict[str, Any]) -> dict[str, Any]:
            node_id = req["params"]["nodeId"]
            snap = ctx.store.build_snapshot()
            node = next((n for n in snap["nodes"] if n["id"] == node_id), None)
            if not node:
                raise RouteError(404, f"Node not found: {node_id}")
            return {"nodeId": node_id, "report": node.get("health")}

        def run_check(req: dict[str, Any]) -> dict[str, Any]:
            node_id = req["params"]["nodeId"]
            node = ctx.store.get_node(node_id)
            if not node:
                raise RouteError(404, f"Node not found: {node_id}")

            if node.get("ssh"):
                probe = ctx.get_collector("health-probe") or HealthProbeCollector()
                try:
                    report = probe.probe_node(node, ctx.ssh_runner)
                except Exception as exc:
                    raise RouteError(502, f"Health probe failed on {node_id}: {exc}") from exc
            elif node.get("provider") == "mock":
                # Synthesize deterministic read-only health check from live mock GPU snapshot
                snap = ctx.store.build_snapshot()
                live_node = next((n for n in snap["nodes"] if n["id"] == node_id), None)
                lines: list[str] = []
                for g in (live_node.get("gpus") if live_node else []):
                    idx = g["index"]
                    pstate = g.get("pstate") or ("P8" if (g.get("util") or 0) <= 5 else "P2")
                    gen_max = 4
                    gen_cur = 1 if pstate == "P8" else 4
                    lines.append(
                        f"{idx}, {g.get('uuid', f'GPU-{idx}')}, {g.get('name', 'GPU')}, "
                        f"00000000:{80 + idx:02x}:00.0, {gen_cur}, {gen_max}, 16, 16, "
                        f"{g.get('tempC') or 35}, {g.get('powerW') or 20}, {g.get('util') or 0}, "
                        f"0x0000000000000001, {pstate}"
                    )
                report = parse_gpu_health_output(
                    "\n".join(lines),
                    "",
                    excluded_gpus=node.get("excludedGpus") or [],
                    excluded_gpu_reasons=node.get("excludedGpuReasons") or {},
                )
            else:
                raise RouteError(400, f"Node {node_id} does not support SSH/local health check")

            report.setdefault("checkedAt", int(time.time() * 1000))
            ctx.store.update_health(node_id, report)
            ctx.store.record_event(
                level="warn" if report["status"] != "healthy" else "info",
                source="module:health",
                node_id=node_id,
                message=f"GPU health check completed: {report['status']} ({len(report['findings'])} finding(s))",
            )
            return {"nodeId": node_id, "report": report}

        router.get("/api/plugins/health/report/:nodeId", get_report)
        router.post("/api/plugins/health/check/:nodeId", run_check)
