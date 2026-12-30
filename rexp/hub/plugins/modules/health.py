"""Module 2: Read-only GPU Health Inspection API (with 4080S P8 Gen1 power-saving fix)."""
from __future__ import annotations

import threading
import time
from typing import Any

from rexp.hub.kernel.host import RouteError
from rexp.hub.plugins.collectors.health_probe import parse_gpu_health_output


_MAX_NODE_CACHE_ENTRIES = 512


class HealthModulePlugin:
    id = "health"
    name = "GPU Health Inspector"
    version = "0.2.0"
    description = "按需只读显存/NVML/PCIe/P-state/ECC 健康体检接口，自动识别 P8 空载节能与静态坏卡屏蔽。"

    def __init__(self, *, cooldown_s: float = 2.0) -> None:
        self._lock = threading.Lock()
        self._node_locks: dict[str, threading.Lock] = {}
        self._last_checked: dict[str, float] = {}
        self._cooldown_s = max(0.0, float(cooldown_s))

    def _prune_stale_nodes_locked(self, *, keep_node_id: str, store: Any = None) -> None:
        if store is not None and hasattr(store, "list_nodes"):
            try:
                active_ids = {str(n.get("id")) for n in store.list_nodes() if isinstance(n, dict) and n.get("id")}
                for stale_id in list(self._node_locks.keys()):
                    if stale_id != keep_node_id and stale_id not in active_ids:
                        lk_old = self._node_locks.get(stale_id)
                        if lk_old is not None and not lk_old.locked():
                            self._node_locks.pop(stale_id, None)
                            self._last_checked.pop(stale_id, None)
                for stale_id in list(self._last_checked.keys()):
                    if stale_id != keep_node_id and stale_id not in active_ids and stale_id not in self._node_locks:
                        self._last_checked.pop(stale_id, None)
            except Exception:
                pass
        # Hard cap to prevent unbounded memory growth even when store is unavailable
        if len(self._node_locks) >= _MAX_NODE_CACHE_ENTRIES:
            for cand_id in list(self._node_locks.keys()):
                if len(self._node_locks) < _MAX_NODE_CACHE_ENTRIES:
                    break
                if cand_id == keep_node_id:
                    continue
                lk_old = self._node_locks.get(cand_id)
                if lk_old is not None and not lk_old.locked():
                    self._node_locks.pop(cand_id, None)
                    self._last_checked.pop(cand_id, None)
        while len(self._last_checked) > _MAX_NODE_CACHE_ENTRIES:
            evict_id = next((k for k in self._last_checked if k != keep_node_id), None)
            if evict_id is None:
                break
            self._last_checked.pop(evict_id, None)

    def _node_lock(self, node_id: str, store: Any = None) -> threading.Lock:
        with self._lock:
            if node_id not in self._node_locks or len(self._node_locks) >= 64:
                self._prune_stale_nodes_locked(keep_node_id=node_id, store=store)
            lk = self._node_locks.get(node_id)
            if lk is None:
                lk = threading.Lock()
                self._node_locks[node_id] = lk
            return lk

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

            with self._node_lock(node_id, store=ctx.store):
                now_mono = time.monotonic()
                if self._cooldown_s > 0:
                    with self._lock:
                        prev_at = self._last_checked.get(node_id, 0.0)
                    if prev_at > 0 and (now_mono - prev_at) < self._cooldown_s:
                        snap = ctx.store.build_snapshot()
                        cached = next((n.get("health") for n in snap["nodes"] if n["id"] == node_id), None)
                        if cached is not None:
                            return {"nodeId": node_id, "report": cached, "cached": True}

                if node.get("ssh"):
                    probe = ctx.get_collector("health-probe")
                    if probe is None:
                        raise RouteError(
                            503,
                            "health-probe collector is disabled; enable it in plugins.yaml to run GPU health checks",
                            code="COLLECTOR_DISABLED",
                        )
                    if not probe.supports(node):
                        raise RouteError(
                            400,
                            f"Node {node_id} does not support NVIDIA GPU health inspection (noGpu={node.get('noGpu')}, accelerator={node.get('accelerator')})",
                            code="UNSUPPORTED_NODE",
                        )
                    try:
                        report = probe.probe_node(node, ctx.ssh_runner)
                    except Exception as exc:
                        raise RouteError(502, f"Health probe failed on {node_id}: {exc}") from exc
                elif node.get("provider") == "mock":
                    if node.get("noGpu") or node.get("accelerator") != "nvidia":
                        raise RouteError(400, f"Node {node_id} does not have NVIDIA GPUs", code="UNSUPPORTED_NODE")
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
                with self._lock:
                    self._last_checked[node_id] = time.monotonic()
                ctx.store.record_event(
                    level="warn" if report["status"] != "healthy" else "info",
                    source="module:health",
                    node_id=node_id,
                    message=f"GPU health check completed: {report['status']} ({len(report['findings'])} finding(s))",
                )
                return {"nodeId": node_id, "report": report}

        router.get("/api/plugins/health/report/:nodeId", get_report)
        router.post("/api/plugins/health/check/:nodeId", run_check)
