"""Unified TelemetryStore: 2s ring buffer, 1m SQLite rollup, idle & 30m stalled GPU tracking.

Produces snapshots 100% backward-compatible with `web/src/types.ts` (`MonitorSnapshot`),
while adding Slurm 26.11 state (`slurmState`, `features`, `drainedGpus`, `excludedGpus`,
`gpuOwners`, `zone`, per-GPU `stalled`/`drained`/`excluded`/`owner`, `gpuUpdatedAt`,
`processesUpdatedAt`, and persisted `job_meta` for Slurm job logs & interactive info).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import (
    compute_physical_to_slurm_index,
    normalize_node,
    redact_bearer_tokens,
    sanitize_event_payload,
    sanitize_node_for_client,
)
from rexp.hub.kernel.event_bus import EventBus

DEFAULT_STALL_THRESHOLD_MS = 30 * 60 * 1000  # 30 minutes of occupied VRAM at ~0% util
_MAX_EVENTS_ROWS = 10_000
_MAX_JOB_META_ROWS = 5_000


def _now_ms() -> int:
    return int(time.time() * 1000)


class TelemetryStore:
    """Thread-safe in-memory + SQLite telemetry state store."""

    def __init__(
        self,
        *,
        sqlite_path: str | Path = ":memory:",
        event_bus: EventBus | None = None,
        ring_limit: int = 1800,
        rollup_interval_s: float = 60.0,
        retention_days: int = 14,
        stall_threshold_ms: int = DEFAULT_STALL_THRESHOLD_MS,
    ) -> None:
        self._lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._closed = False
        self.event_bus = event_bus
        self.ring_limit = max(10, int(ring_limit))
        self.rollup_interval_s = max(1.0, float(rollup_interval_s))
        self.retention_days = max(1, int(retention_days))
        self.stall_threshold_ms = max(1, int(stall_threshold_ms))

        self.nodes: dict[str, dict[str, Any]] = {}
        self.runtime: dict[str, dict[str, Any]] = {}
        self.history: dict[str, list[dict[str, Any]]] = {}
        # Trackers store `(wall_ms, monotonic_s)` so elapsed durations resist NTP jumps
        self.idle_tracker: dict[tuple[str, int], tuple[int, float]] = {}
        self.stall_tracker: dict[tuple[str, int], tuple[int, float]] = {}
        self.monitoring_state: dict[str, Any] = {
            "mode": "on-demand",
            "active": False,
            "viewers": 0,
            "standbyGraceMs": 15000,
            "standbyAt": None,
            "activeSshProcesses": 0,
        }

        path_str = str(sqlite_path)
        if path_str != ":memory:":
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path_str, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._rollup_stop = threading.Event()
        self._rollup_thread: threading.Thread | None = None

    def _init_schema(self) -> None:
        with self._db_lock:
            self._conn.execute("PRAGMA busy_timeout = 15000;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS rollup_1m (
                      ts INTEGER NOT NULL,
                      node_id TEXT NOT NULL,
                      cpu_pct REAL,
                      mem_pct REAL,
                      gpu_avg_util REAL,
                      gpu_avg_mem_pct REAL,
                      gpu_max_temp REAL,
                      gpu_total_power REAL,
                      gpus_json TEXT,
                      PRIMARY KEY (node_id, ts)
                    );
                    CREATE INDEX IF NOT EXISTS idx_rollup_ts ON rollup_1m (ts);
                    CREATE TABLE IF NOT EXISTS events (
                      id INTEGER PRIMARY KEY AUTOINCREMENT,
                      ts INTEGER NOT NULL,
                      level TEXT NOT NULL,
                      source TEXT NOT NULL,
                      node_id TEXT,
                      message TEXT NOT NULL,
                      meta_json TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
                    CREATE TABLE IF NOT EXISTS plugin_kv (
                      plugin_id TEXT NOT NULL,
                      key TEXT NOT NULL,
                      value_json TEXT,
                      updated_at INTEGER NOT NULL,
                      PRIMARY KEY (plugin_id, key)
                    );
                    CREATE TABLE IF NOT EXISTS job_meta (
                      job_id TEXT PRIMARY KEY,
                      stdout TEXT,
                      stderr TEXT,
                      node TEXT,
                      job_kind TEXT,
                      user_name TEXT,
                      workdir TEXT,
                      submitted_at INTEGER NOT NULL,
                      meta_json TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_job_meta_submitted ON job_meta (submitted_at);
                    """
                )

    def start_rollup(self) -> None:
        with self._lock:
            if self._rollup_thread and self._rollup_thread.is_alive():
                return
            self._rollup_stop.clear()
            self._rollup_thread = threading.Thread(
                target=self._rollup_loop,
                name="rexp-telemetry-rollup",
                daemon=True,
            )
            self._rollup_thread.start()

    def _rollup_loop(self) -> None:
        while not self._rollup_stop.wait(self.rollup_interval_s):
            try:
                self.persist_rollup()
            except Exception:
                continue

    def close(self) -> None:
        self._rollup_stop.set()
        t = self._rollup_thread
        if t and t.is_alive():
            t.join(timeout=2.0)
        with self._db_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Node lifecycle
    # ------------------------------------------------------------------

    def upsert_node(self, raw_node: Mapping[str, Any]) -> dict[str, Any]:
        node = normalize_node(raw_node)
        node_id = node["id"]
        base_features = list(node.get("features") or [])
        with self._lock:
            prev_rt = self.runtime.get(node_id)
            if prev_rt is None:
                self.runtime[node_id] = {
                    "gpus": [],
                    "processes": [],
                    "cpu": None,
                    "channels": {},
                    "health": None,
                    "slurmState": [],
                    "slurmFeatures": [],
                    "baseFeatures": base_features,
                    "slurmGpusTotal": None,
                    "drainedGpus": [],
                    "gpuOwners": {},
                    "gpuPreemption": {},
                    "updatedAt": 0,
                    "gpuUpdatedAt": 0,
                    "processesUpdatedAt": 0,
                }
            else:
                prev_rt["baseFeatures"] = base_features
                merged_feats = list(dict.fromkeys([*base_features, *(prev_rt.get("slurmFeatures") or [])]))
                node["features"] = merged_feats
            self.nodes[node_id] = node
            # Re-apply excluded flag & placeholders if GPUs already exist
            self._redecorate_gpus_locked(node_id)
            out_copy = copy.deepcopy(node)
        if self.event_bus:
            self.event_bus.emit("node:upsert", out_copy)
        return out_copy

    def remove_node(self, node_id: str) -> None:
        with self._lock:
            if node_id not in self.nodes:
                return
            del self.nodes[node_id]
            self.runtime.pop(node_id, None)
            self.history.pop(node_id, None)
            for key in [k for k in self.idle_tracker if k[0] == node_id]:
                self.idle_tracker.pop(key, None)
            for key in [k for k in self.stall_tracker if k[0] == node_id]:
                self.stall_tracker.pop(key, None)
        if self.event_bus:
            self.event_bus.emit("node:remove", {"nodeId": node_id})

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            node = self.nodes.get(node_id)
            return copy.deepcopy(node) if node else None

    def list_nodes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(n) for n in self.nodes.values()]

    def set_node_excluded_gpus(
        self,
        node_id: str,
        excluded_gpus: Sequence[int],
        reasons: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            node = self.nodes.get(node_id)
            if not node:
                return None
            clean_ids = sorted({int(i) for i in excluded_gpus if not isinstance(i, bool) and int(i) >= 0})
            clean_set = set(clean_ids)
            prev_reasons = dict(node.get("excludedGpuReasons") or {})
            if reasons:
                for k, v in reasons.items():
                    prev_reasons[str(k)] = str(v)
            # Prune stale reasons for GPUs no longer excluded
            pruned_reasons: dict[str, str] = {}
            for idx in clean_ids:
                pruned_reasons[str(idx)] = prev_reasons.get(str(idx)) or "manual_exclude"
            node["excludedGpus"] = clean_ids
            node["excludedGpuReasons"] = pruned_reasons

            # Drop any explicit mapping entries pointing from excluded physical GPUs
            raw_map = dict(node.get("physicalToSlurmIndex") or {})
            node["physicalToSlurmIndex"] = {
                str(k): v for k, v in raw_map.items() if str(k).isdigit() and int(k) not in clean_set
            }
            for idx in clean_ids:
                self.idle_tracker.pop((node_id, idx), None)
                self.stall_tracker.pop((node_id, idx), None)
            self._redecorate_gpus_locked(node_id)
            updated = copy.deepcopy(node)
        if self.event_bus:
            self.event_bus.emit("node:upsert", updated)
        return updated

    # ------------------------------------------------------------------
    # Telemetry & Slurm updates
    # ------------------------------------------------------------------

    def set_channel_status(self, node_id: str, channel: str, patch: Mapping[str, Any]) -> None:
        with self._lock:
            rt = self.runtime.get(node_id)
            if rt is None:
                return
            prev = dict(rt["channels"].get(channel) or {"state": "idle", "error": "", "at": 0})
            prev.update(patch)
            if not prev.get("at"):
                prev["at"] = _now_ms()
            rt["channels"][channel] = prev
            status_copy = dict(prev)
        if self.event_bus:
            self.event_bus.emit("telemetry:channel", {"nodeId": node_id, "channel": channel, "status": status_copy})

    def get_node_gpu_mapping(
        self,
        node_or_slurm_name: str,
        *,
        slurm_total_gpus: int | None = None,
    ) -> dict[str, Any]:
        """Return `{nodeId, slurmNode, excludedGpus, physicalToSlurm, slurmToPhysical}` for a node."""
        with self._lock:
            node = self.nodes.get(node_or_slurm_name)
            if node is None:
                node = next(
                    (n for n in self.nodes.values() if n.get("slurmNode") == node_or_slurm_name),
                    None,
                )
            if node is None:
                return {
                    "nodeId": None,
                    "slurmNode": None,
                    "excludedGpus": [],
                    "physicalToSlurm": {},
                    "slurmToPhysical": {},
                }
            node_id = node["id"]
            rt = self.runtime.get(node_id) or {}
            phys_indices = [int(g["index"]) for g in (rt.get("gpus") or []) if "index" in g]
            excluded = list(node.get("excludedGpus") or [])
            explicit = node.get("physicalToSlurmIndex") or {}
            eff_slurm_total = slurm_total_gpus if slurm_total_gpus is not None else rt.get("slurmGpusTotal")
            phys_to_slurm = compute_physical_to_slurm_index(
                phys_indices,
                excluded,
                explicit,
                slurm_total_gpus=eff_slurm_total,
            )
            slurm_to_phys = {s: p for p, s in phys_to_slurm.items()}
            return {
                "nodeId": node_id,
                "slurmNode": node.get("slurmNode") or node_id,
                "excludedGpus": excluded,
                "physicalToSlurm": phys_to_slurm,
                "slurmToPhysical": slurm_to_phys,
            }

    def _elapsed_ms(self, tracker_entry: tuple[int, float], *, explicit_now_ms: int | None, now_wall_ms: int, now_mono_s: float) -> int:
        wall_since, mono_since = tracker_entry
        if explicit_now_ms is not None:
            return max(0, int(explicit_now_ms - wall_since))
        return max(0, int(round((now_mono_s - mono_since) * 1000.0)))

    def _redecorate_gpus_locked(self, node_id: str, *, now_ms: int | None = None) -> None:
        node = self.nodes.get(node_id)
        rt = self.runtime.get(node_id)
        if not node or not rt:
            return
        now = now_ms if now_ms is not None else _now_ms()
        now_mono = time.monotonic()
        excluded_set = set(node.get("excludedGpus") or [])
        excluded_reasons = node.get("excludedGpuReasons") or {}
        raw_gpus = list(rt.get("gpus") or [])

        # Synthesize shielded placeholders for configured excludedGpus missing from live telemetry
        present_indices = {int(g["index"]) for g in raw_gpus if "index" in g}
        for excl_idx in sorted(excluded_set):
            if excl_idx not in present_indices:
                raw_gpus.append(
                    {
                        "index": excl_idx,
                        "uuid": f"excluded-{node_id}-{excl_idx}",
                        "name": "Excluded GPU",
                        "util": 0,
                        "memUsedMiB": 0,
                        "memTotalMiB": 0,
                        "powerW": None,
                        "powerLimitW": None,
                        "tempC": None,
                        "fanPct": None,
                        "clockGrMHz": None,
                        "pstate": None,
                        "processes": [],
                        "idleSince": None,
                        "_syntheticExcluded": True,
                    }
                )
        raw_gpus.sort(key=lambda g: int(g["index"]))

        # Drop synthetic placeholders that are no longer excluded
        raw_gpus = [
            g for g in raw_gpus
            if not (g.get("_syntheticExcluded") and int(g["index"]) not in excluded_set)
        ]

        phys_indices = [int(g["index"]) for g in raw_gpus if "index" in g]
        phys_to_slurm = compute_physical_to_slurm_index(
            phys_indices,
            excluded_set,
            node.get("physicalToSlurmIndex") or {},
            slurm_total_gpus=rt.get("slurmGpusTotal"),
        )

        drained_by_uuid: dict[str, dict[str, Any]] = {}
        drained_by_slurm_idx: dict[int, dict[str, Any]] = {}
        for item in rt.get("drainedGpus") or []:
            item_uuid = str(item.get("uuid") or "").strip()
            if item_uuid:
                drained_by_uuid[item_uuid] = dict(item)
            try:
                drained_by_slurm_idx[int(item["index"])] = dict(item)
            except (KeyError, TypeError, ValueError):
                continue
        owners_by_idx = rt.get("gpuOwners") or {}
        preempt_by_idx = rt.get("gpuPreemption") or {}

        decorated: list[dict[str, Any]] = []
        for g in raw_gpus:
            idx = int(g["index"])
            is_excluded = idx in excluded_set
            excl_reason = excluded_reasons.get(str(idx), "hardware_fault") if is_excluded else None
            slurm_idx: int | None = None if is_excluded else phys_to_slurm.get(idx)

            # Match drained_tres strictly by GPU UUID first; index fallback refuses mismatched non-empty UUIDs!
            drain_info = None
            if not is_excluded:
                gpu_uuid = str(g.get("uuid") or "").strip()
                if gpu_uuid and gpu_uuid in drained_by_uuid:
                    drain_info = drained_by_uuid[gpu_uuid]
                elif slurm_idx is not None and slurm_idx in drained_by_slurm_idx:
                    cand = drained_by_slurm_idx[slurm_idx]
                    cand_uuid = str(cand.get("uuid") or "").strip()
                    if not cand_uuid or not gpu_uuid or cand_uuid == gpu_uuid:
                        drain_info = cand

            owner_info = owners_by_idx.get(str(idx))
            preempt_info = preempt_by_idx.get(str(idx))
            stall_entry = None if is_excluded else self.stall_tracker.get((node_id, idx))
            if stall_entry is not None:
                elapsed = self._elapsed_ms(stall_entry, explicit_now_ms=now_ms, now_wall_ms=now, now_mono_s=now_mono)
                is_stalled = elapsed >= self.stall_threshold_ms
                stalled_since = stall_entry[0] if is_stalled else None
                stalled_minutes = int(elapsed // 60000) if is_stalled else 0
            else:
                is_stalled = False
                stalled_since = None
                stalled_minutes = 0

            idle_entry = None if is_excluded else self.idle_tracker.get((node_id, idx))
            idle_since = idle_entry[0] if idle_entry is not None else None

            gpu_doc: dict[str, Any] = {
                **g,
                "slurmIndex": slurm_idx,
                "excluded": is_excluded,
                "excludedReason": excl_reason,
                "drained": bool(drain_info),
                "drainReason": drain_info.get("reason") if drain_info else None,
                "owner": copy.deepcopy(owner_info) if owner_info else None,
                "idleSince": idle_since,
                "stalled": is_stalled,
                "stalledSince": stalled_since,
                "stalledMinutes": stalled_minutes,
            }
            if preempt_info is not None:
                gpu_doc["preemption"] = copy.deepcopy(preempt_info)
            decorated.append(gpu_doc)
        rt["gpus"] = decorated

    def update_gpus(
        self,
        node_id: str,
        gpus: Sequence[Mapping[str, Any]],
        *,
        idle_util_threshold: float = 5.0,
        idle_mem_mib_threshold: float = 500.0,
        now_ms: int | None = None,
    ) -> None:
        now = now_ms if now_ms is not None else _now_ms()
        now_mono = time.monotonic()
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            excluded_set = set(node.get("excludedGpus") or [])
            procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
            for p in rt.get("processes") or []:
                uuid = str(p.get("gpuUuid") or "").strip()
                if uuid:
                    procs_by_uuid.setdefault(uuid, []).append(dict(p))

            out_gpus: list[dict[str, Any]] = []
            for raw_g in gpus:
                g = dict(raw_g)
                g.pop("_syntheticExcluded", None)
                idx = int(g["index"])
                uuid = str(g.get("uuid") or "").strip()
                if isinstance(g.get("processes"), list):
                    procs = [dict(p) for p in g["processes"]]
                else:
                    procs = [dict(p) for p in procs_by_uuid.get(uuid, [])] if uuid else []
                util = float(g.get("util") or 0)
                mem_used = float(g.get("memUsedMiB") or 0)

                key = (node_id, idx)
                is_excluded = idx in excluded_set or bool(g.get("excluded"))
                is_occupied = (mem_used > idle_mem_mib_threshold) or (len(procs) > 0)
                is_idle = (not is_excluded) and (util <= idle_util_threshold) and (not is_occupied)

                if is_idle:
                    self.idle_tracker.setdefault(key, (now, now_mono))
                else:
                    self.idle_tracker.pop(key, None)

                # Zombie/stalled GPU detection: occupied VRAM/process, but 0%/<=threshold compute util
                is_stalling_now = (not is_excluded) and is_occupied and (util <= idle_util_threshold)
                if is_stalling_now:
                    explicit_since = g.get("stalledSince")
                    if isinstance(explicit_since, (int, float)) and explicit_since > 0:
                        delta_s = max(0.0, (now - int(explicit_since)) / 1000.0)
                        self.stall_tracker[key] = (int(explicit_since), now_mono - delta_s)
                    else:
                        self.stall_tracker.setdefault(key, (now, now_mono))
                else:
                    self.stall_tracker.pop(key, None)

                g["processes"] = procs
                idle_entry = self.idle_tracker.get(key)
                g["idleSince"] = idle_entry[0] if idle_entry is not None else None
                out_gpus.append(g)

            rt["gpus"] = out_gpus
            self._redecorate_gpus_locked(node_id, now_ms=now)
            rt["gpuUpdatedAt"] = now
            rt["updatedAt"] = max(int(rt.get("updatedAt") or 0), now)
            self._append_history_point_locked(node_id, now)
            gpus_copy = copy.deepcopy(rt["gpus"])

        if self.event_bus:
            self.event_bus.emit("telemetry:gpu", {"nodeId": node_id, "gpus": gpus_copy, "ts": now})

    def update_processes(
        self,
        node_id: str,
        processes: Sequence[Mapping[str, Any]],
        *,
        idle_util_threshold: float = 5.0,
        idle_mem_mib_threshold: float = 500.0,
        now_ms: int | None = None,
    ) -> None:
        now = now_ms if now_ms is not None else _now_ms()
        now_mono = time.monotonic()
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            excluded_set = set(node.get("excludedGpus") or [])
            proc_list = [dict(p) for p in processes]
            rt["processes"] = proc_list
            rt["processesUpdatedAt"] = now
            if rt["gpus"]:
                procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
                for p in proc_list:
                    uuid = str(p.get("gpuUuid") or "").strip()
                    if uuid:
                        procs_by_uuid.setdefault(uuid, []).append(dict(p))
                for g in rt["gpus"]:
                    idx = int(g["index"])
                    if idx in excluded_set or g.get("excluded"):
                        g["processes"] = []
                        self.idle_tracker.pop((node_id, idx), None)
                        self.stall_tracker.pop((node_id, idx), None)
                        continue
                    uuid = str(g.get("uuid") or "").strip()
                    procs = [dict(p) for p in procs_by_uuid.get(uuid, [])] if uuid else []
                    g["processes"] = procs
                    key = (node_id, idx)
                    util = float(g.get("util") or 0)
                    mem_used = float(g.get("memUsedMiB") or 0)
                    is_occupied = (mem_used > idle_mem_mib_threshold) or (len(procs) > 0)
                    if is_occupied:
                        self.idle_tracker.pop(key, None)
                        g["idleSince"] = None
                        if util <= idle_util_threshold:
                            self.stall_tracker.setdefault(key, (now, now_mono))
                    else:
                        self.stall_tracker.pop(key, None)
                self._redecorate_gpus_locked(node_id, now_ms=now)
            out_procs = copy.deepcopy(proc_list)
        if self.event_bus:
            self.event_bus.emit("telemetry:processes", {"nodeId": node_id, "processes": out_procs, "ts": now})

    def update_cpu(self, node_id: str, cpu: Mapping[str, Any], *, now_ms: int | None = None) -> None:
        now = now_ms if now_ms is not None else _now_ms()
        with self._lock:
            rt = self.runtime.get(node_id)
            if rt is None:
                return
            cpu_dict = dict(cpu)
            rt["cpu"] = cpu_dict
            rt["updatedAt"] = max(int(rt.get("updatedAt") or 0), now)
            self._append_history_point_locked(node_id, now)
        if self.event_bus:
            self.event_bus.emit("telemetry:cpu", {"nodeId": node_id, "cpu": dict(cpu_dict), "ts": now})

    def update_health(self, node_id: str, report: Mapping[str, Any]) -> None:
        with self._lock:
            rt = self.runtime.get(node_id)
            if rt is None:
                return
            rt["health"] = copy.deepcopy(dict(report))
            rep_copy = copy.deepcopy(rt["health"])
        if self.event_bus:
            self.event_bus.emit("health:update", {"nodeId": node_id, "report": rep_copy})

    def update_slurm_node_state(
        self,
        node_id: str,
        *,
        slurm_state: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        drained_gpus: Sequence[Mapping[str, Any]] | None = None,
        gpu_owners: Mapping[str, Mapping[str, Any]] | None = None,
        gpus_total: int | None = None,
    ) -> None:
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            if slurm_state is not None:
                rt["slurmState"] = [str(s) for s in slurm_state]
            if features is not None:
                rt["slurmFeatures"] = [str(f) for f in features]
                base = list(rt.get("baseFeatures") or [])
                node["features"] = list(dict.fromkeys([*base, *rt["slurmFeatures"]]))
            if drained_gpus is not None:
                rt["drainedGpus"] = [dict(d) for d in drained_gpus]
            if gpu_owners is not None:
                rt["gpuOwners"] = {str(k): dict(v) for k, v in gpu_owners.items()}
            if gpus_total is not None and not isinstance(gpus_total, bool):
                rt["slurmGpusTotal"] = int(gpus_total)
            self._redecorate_gpus_locked(node_id)
        if self.event_bus:
            self.event_bus.emit("slurm:update", {"nodeId": node_id})

    def update_preemption_state(
        self,
        node_id: str,
        gpu_preemption: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Attach additive per-GPU preemption overlays (`GpuMetric.preemption`) to a node."""
        changed = False
        with self._lock:
            rt = self.runtime.get(node_id)
            if rt is None:
                return
            normalized = {str(k): dict(v) for k, v in (gpu_preemption or {}).items()}
            if rt.get("gpuPreemption") != normalized:
                rt["gpuPreemption"] = normalized
                self._redecorate_gpus_locked(node_id)
                changed = True
        if changed and self.event_bus:
            self.event_bus.emit("preemption:update", {"nodeId": node_id})

    # ------------------------------------------------------------------
    # History & SQLite Rollup
    # ------------------------------------------------------------------

    def _append_history_point_locked(self, node_id: str, now: int) -> None:
        rt = self.runtime.get(node_id)
        if not rt:
            return
        buf = self.history.setdefault(node_id, [])
        cpu = rt.get("cpu")
        cpu_pct = round((cpu["usedCores"] / cpu["cores"]) * 100.0, 1) if cpu and cpu.get("cores") else None
        mem_pct = round((cpu["memUsedBytes"] / cpu["memTotalBytes"]) * 100.0, 1) if cpu and cpu.get("memTotalBytes") else None

        point = {
            "ts": now,
            "cpuPct": cpu_pct,
            "memPct": mem_pct,
            "gpus": [
                {
                    "index": g["index"],
                    "util": g.get("util", 0),
                    "memPct": round((g["memUsedMiB"] / g["memTotalMiB"]) * 100.0, 1) if g.get("memTotalMiB") else 0,
                    "temp": g.get("tempC"),
                    "power": g.get("powerW"),
                }
                for g in rt.get("gpus") or []
                if not g.get("excluded")
            ],
        }
        if buf and (now - buf[-1]["ts"]) < 800:
            buf[-1] = point
        else:
            buf.append(point)
            if len(buf) > self.ring_limit:
                del buf[: len(buf) - self.ring_limit]

    def get_recent_history(self, node_id: str, limit: int = 60) -> list[dict[str, Any]]:
        with self._lock:
            buf = self.history.get(node_id, [])
            return [copy.deepcopy(p) for p in buf[-max(1, int(limit)):]]

    def persist_rollup(self, *, now_ms: int | None = None) -> int:
        now = now_ms if now_ms is not None else _now_ms()
        bucket_ts = (now // 60000) * 60000
        cutoff_ts = now - self.retention_days * 86400 * 1000

        rows_to_write: list[tuple[Any, ...]] = []
        with self._lock:
            for node_id, rt in self.runtime.items():
                if not rt.get("updatedAt") or (now - rt["updatedAt"]) > 120000:
                    continue
                cpu = rt.get("cpu")
                cpu_pct = round((cpu["usedCores"] / cpu["cores"]) * 100.0, 1) if cpu and cpu.get("cores") else None
                mem_pct = round((cpu["memUsedBytes"] / cpu["memTotalBytes"]) * 100.0, 1) if cpu and cpu.get("memTotalBytes") else None
                active_gpus = [g for g in (rt.get("gpus") or []) if not g.get("excluded")]
                gpu_avg_util = (
                    round(sum(g.get("util", 0) for g in active_gpus) / len(active_gpus), 1)
                    if active_gpus
                    else None
                )
                gpu_avg_mem = (
                    round(
                        sum(
                            (g["memUsedMiB"] / g["memTotalMiB"]) * 100.0 if g.get("memTotalMiB") else 0.0
                            for g in active_gpus
                        )
                        / len(active_gpus),
                        1,
                    )
                    if active_gpus
                    else None
                )
                temps = [g["tempC"] for g in active_gpus if g.get("tempC") is not None]
                gpu_max_temp = max(temps) if temps else None
                gpu_total_power = (
                    round(sum(g.get("powerW") or 0 for g in active_gpus), 1) if active_gpus else None
                )
                gpus_json = json.dumps(
                    [
                        {
                            "index": g["index"],
                            "util": g.get("util", 0),
                            "memPct": round((g["memUsedMiB"] / g["memTotalMiB"]) * 100.0, 1) if g.get("memTotalMiB") else 0,
                            "temp": g.get("tempC"),
                            "power": g.get("powerW"),
                        }
                        for g in active_gpus
                    ]
                )
                rows_to_write.append(
                    (
                        bucket_ts,
                        node_id,
                        cpu_pct,
                        mem_pct,
                        gpu_avg_util,
                        gpu_avg_mem,
                        gpu_max_temp,
                        gpu_total_power,
                        gpus_json,
                    )
                )

        with self._db_lock:
            if self._closed:
                return 0
            with self._conn:
                if rows_to_write:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO rollup_1m
                          (ts, node_id, cpu_pct, mem_pct, gpu_avg_util, gpu_avg_mem_pct, gpu_max_temp, gpu_total_power, gpus_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows_to_write,
                    )
                self._conn.execute("DELETE FROM rollup_1m WHERE ts < ?", (cutoff_ts,))
                self._conn.execute("DELETE FROM events WHERE ts < ?", (cutoff_ts,))
                self._conn.execute(
                    "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT ?)",
                    (_MAX_EVENTS_ROWS,),
                )
                self._conn.execute("DELETE FROM job_meta WHERE submitted_at < ?", (cutoff_ts,))
                self._conn.execute(
                    "DELETE FROM job_meta WHERE job_id NOT IN (SELECT job_id FROM job_meta ORDER BY submitted_at DESC LIMIT ?)",
                    (_MAX_JOB_META_ROWS,),
                )
        return len(rows_to_write)

    def get_rolled_up_history(self, node_id: str, hours: float = 24.0) -> list[dict[str, Any]]:
        since = _now_ms() - int(hours * 3600 * 1000)
        with self._db_lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                """
                SELECT ts, cpu_pct, mem_pct, gpu_avg_util, gpu_avg_mem_pct, gpu_max_temp, gpu_total_power, gpus_json
                FROM rollup_1m
                WHERE node_id = ? AND ts >= ?
                ORDER BY ts ASC
                """,
                (node_id, since),
            ).fetchall()
        return [
            {
                "ts": row["ts"],
                "cpuPct": row["cpu_pct"],
                "memPct": row["mem_pct"],
                "gpuAvgUtil": row["gpu_avg_util"],
                "gpuAvgMemPct": row["gpu_avg_mem_pct"],
                "gpuMaxTemp": row["gpu_max_temp"],
                "gpuTotalPower": row["gpu_total_power"],
                "gpus": json.loads(row["gpus_json"]) if row["gpus_json"] else [],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Events, Job Metadata & Plugin KV
    # ------------------------------------------------------------------

    def record_event(
        self,
        *,
        message: str,
        level: str = "info",
        source: str = "core",
        node_id: str | None = None,
        meta: Any = None,
    ) -> dict[str, Any]:
        ts = _now_ms()
        safe_message = redact_bearer_tokens(str(message))
        safe_meta = sanitize_event_payload(meta) if meta is not None else None
        with self._db_lock:
            if not self._closed:
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO events (ts, level, source, node_id, message, meta_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (ts, str(level), str(source), node_id, safe_message, json.dumps(safe_meta) if safe_meta is not None else None),
                    )
        entry = {"ts": ts, "level": level, "source": source, "nodeId": node_id, "message": safe_message, "meta": safe_meta}
        if self.event_bus:
            self.event_bus.emit("event:logged", entry)
        return entry

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._db_lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT id, ts, level, source, node_id, message, meta_json FROM events ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "level": r["level"],
                "source": r["source"],
                "nodeId": r["node_id"],
                "message": r["message"],
                "meta": json.loads(r["meta_json"]) if r["meta_json"] else None,
            }
            for r in rows
        ]

    def get_plugin_kv(self, plugin_id: str, key: str) -> Any:
        with self._db_lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT value_json FROM plugin_kv WHERE plugin_id = ? AND key = ?",
                (plugin_id, key),
            ).fetchone()
        return json.loads(row["value_json"]) if row and row["value_json"] is not None else None

    def set_plugin_kv(self, plugin_id: str, key: str, value: Any) -> None:
        with self._db_lock:
            if self._closed:
                return
            with self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO plugin_kv (plugin_id, key, value_json, updated_at) VALUES (?, ?, ?, ?)",
                    (plugin_id, key, json.dumps(value), _now_ms()),
                )

    def prune_plugin_kv(self, plugin_id: str, *, max_rows: int = 2000) -> None:
        with self._db_lock:
            if self._closed:
                return
            with self._conn:
                self._conn.execute(
                    """
                    DELETE FROM plugin_kv
                    WHERE plugin_id = ? AND key NOT IN (
                      SELECT key FROM plugin_kv WHERE plugin_id = ? ORDER BY updated_at DESC LIMIT ?
                    )
                    """,
                    (plugin_id, plugin_id, max(1, int(max_rows))),
                )

    def get_node_gpus(self, node_id: str, *, now_ms: int | None = None) -> list[dict[str, Any]]:
        """Lightweight single-node GPU snapshot without cloning the full fleet."""
        with self._lock:
            if node_id not in self.nodes or node_id not in self.runtime:
                return []
            self._redecorate_gpus_locked(node_id, now_ms=now_ms)
            out: list[dict[str, Any]] = []
            for g in self.runtime[node_id].get("gpus") or []:
                g_copy = copy.deepcopy(g)
                g_copy.pop("_syntheticExcluded", None)
                out.append(g_copy)
            return out

    def save_job_meta(
        self,
        job_id: str,
        *,
        stdout: str | None = None,
        stderr: str | None = None,
        node: str | None = None,
        job_kind: str | None = None,
        user: str | None = None,
        workdir: str | None = None,
        submitted_at: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        jid = str(job_id).strip()
        ts = int(submitted_at if submitted_at is not None else _now_ms())
        with self._db_lock:
            existing = self.get_job_meta(jid) or {}
            record = {
                "jobId": jid,
                "stdout": stdout if stdout is not None else existing.get("stdout"),
                "stderr": stderr if stderr is not None else existing.get("stderr"),
                "node": node if node is not None else existing.get("node"),
                "jobKind": job_kind if job_kind is not None else existing.get("jobKind"),
                "user": user if user is not None else existing.get("user"),
                "workdir": workdir if workdir is not None else existing.get("workdir"),
                "submittedAt": existing.get("submittedAt") or ts,
                "meta": {**(existing.get("meta") or {}), **(dict(meta) if meta else {})},
            }
            if not self._closed:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO job_meta
                          (job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            jid,
                            record["stdout"],
                            record["stderr"],
                            record["node"],
                            record["jobKind"],
                            record["user"],
                            record["workdir"],
                            int(record["submittedAt"]),
                            json.dumps(record["meta"]) if record["meta"] else None,
                        ),
                    )
        return record

    def get_job_meta(self, job_id: str) -> dict[str, Any] | None:
        jid = str(job_id).strip()
        with self._db_lock:
            if self._closed:
                return None
            row = self._conn.execute(
                """
                SELECT job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json
                FROM job_meta WHERE job_id = ?
                """,
                (jid,),
            ).fetchone()
        if not row:
            return None
        return {
            "jobId": str(row["job_id"]),
            "stdout": row["stdout"],
            "stderr": row["stderr"],
            "node": row["node"],
            "jobKind": row["job_kind"],
            "user": row["user_name"],
            "workdir": row["workdir"],
            "submittedAt": int(row["submitted_at"]),
            "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
        }

    def list_job_meta(self, limit: int = 200) -> dict[str, dict[str, Any]]:
        with self._db_lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                """
                SELECT job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json
                FROM job_meta ORDER BY submitted_at DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            out[str(row["job_id"])] = {
                "jobId": str(row["job_id"]),
                "stdout": row["stdout"],
                "stderr": row["stderr"],
                "node": row["node"],
                "jobKind": row["job_kind"],
                "user": row["user_name"],
                "workdir": row["workdir"],
                "submittedAt": int(row["submitted_at"]),
                "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
            }
        return out

    def save_job_report(self, job_id: str, report: Mapping[str, Any]) -> dict[str, Any]:
        with self._db_lock:
            existing = self.get_plugin_kv("job_reports", str(job_id))
            merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
            if "metrics" in report and isinstance(report["metrics"], Mapping) and isinstance(merged.get("metrics"), dict):
                merged_metrics = {**merged["metrics"], **dict(report["metrics"])}
                payload = {**merged, **dict(report), "metrics": merged_metrics, "updatedAt": _now_ms()}
            else:
                payload = {**merged, **dict(report), "updatedAt": _now_ms()}
            self.set_plugin_kv("job_reports", str(job_id), payload)
            self.prune_plugin_kv("job_reports", max_rows=2000)
        if self.event_bus:
            self.event_bus.emit("slurm:update", {"jobId": str(job_id), "report": payload})
        return payload

    def get_job_reports(self) -> dict[str, dict[str, Any]]:
        with self._db_lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                "SELECT key, value_json FROM plugin_kv WHERE plugin_id = ?",
                ("job_reports",),
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            try:
                val = json.loads(r["value_json"]) if r["value_json"] else None
                if isinstance(val, dict):
                    out[str(r["key"])] = val
            except Exception:
                continue
        return out

    def set_monitoring_state(self, state: Mapping[str, Any]) -> None:
        with self._lock:
            self.monitoring_state = {**self.monitoring_state, **dict(state)}
            snap = dict(self.monitoring_state)
        if self.event_bus:
            self.event_bus.emit("monitoring:changed", snap)

    # ------------------------------------------------------------------
    # Snapshot building (web/src/types.ts compatible + Slurm extensions)
    # ------------------------------------------------------------------

    def build_snapshot(self, *, sparkline_points: int = 40, now_ms: int | None = None) -> dict[str, Any]:
        snap_now = now_ms if now_ms is not None else _now_ms()
        with self._lock:
            nodes_out: list[dict[str, Any]] = []
            for node_id, desc in self.nodes.items():
                rt = self.runtime.get(node_id) or {
                    "gpus": [],
                    "processes": [],
                    "cpu": None,
                    "channels": {},
                    "health": None,
                    "slurmState": [],
                    "slurmFeatures": [],
                    "drainedGpus": [],
                    "gpuOwners": {},
                    "gpuPreemption": {},
                    "updatedAt": 0,
                    "gpuUpdatedAt": 0,
                    "processesUpdatedAt": 0,
                }
                self._redecorate_gpus_locked(node_id, now_ms=snap_now)
                client_node = sanitize_node_for_client(desc)
                gpus_clean = []
                for g in rt.get("gpus") or []:
                    g_copy = copy.deepcopy(g)
                    g_copy.pop("_syntheticExcluded", None)
                    gpus_clean.append(g_copy)
                client_node.update(
                    {
                        "gpus": gpus_clean,
                        "cpu": copy.deepcopy(rt["cpu"]) if rt.get("cpu") else None,
                        "channels": copy.deepcopy(rt.get("channels") or {}),
                        "health": copy.deepcopy(rt["health"]) if rt.get("health") else None,
                        "slurmState": list(rt.get("slurmState") or []),
                        "drainedGpus": copy.deepcopy(rt.get("drainedGpus") or []),
                        "gpuOwners": copy.deepcopy(rt.get("gpuOwners") or {}),
                        "updatedAt": rt.get("updatedAt", 0),
                        "gpuUpdatedAt": rt.get("gpuUpdatedAt", 0),
                        "processesUpdatedAt": rt.get("processesUpdatedAt", 0),
                        "sparkline": [copy.deepcopy(p) for p in self.history.get(node_id, [])[-sparkline_points:]],
                    }
                )
                nodes_out.append(client_node)

            summary = self.compute_summary(nodes_out)
            monitoring = dict(self.monitoring_state)

        return {
            "ts": snap_now,
            "nodes": nodes_out,
            "summary": summary,
            "monitoring": monitoring,
        }

    @staticmethod
    def compute_summary(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        all_gpus = [g for n in nodes for g in (n.get("gpus") or [])]

        def _is_fault_excluded(g: Mapping[str, Any]) -> bool:
            if g.get("excluded"):
                return True
            if g.get("drained") and str(g.get("drainReason") or "").strip().lower().startswith("hardware_fault:"):
                return True
            return False

        excluded_gpus = [g for g in all_gpus if _is_fault_excluded(g)]
        usable_gpus = [g for g in all_gpus if not _is_fault_excluded(g)]

        active_gpus = [
            g for g in usable_gpus
            if (g.get("util") or 0) >= 30 or len(g.get("processes") or []) > 0
        ]
        idle_gpus = [
            g for g in usable_gpus
            if g.get("idleSince") is not None and not g.get("drained")
        ]
        stalled_gpus = [g for g in usable_gpus if g.get("stalled")]
        drained_gpus = [g for g in usable_gpus if g.get("drained")]

        total_vram = sum(int(g.get("memTotalMiB") or 0) for g in usable_gpus)
        used_vram = sum(int(g.get("memUsedMiB") or 0) for g in usable_gpus)
        total_power = sum(float(g.get("powerW") or 0) for g in usable_gpus)
        total_power_limit = sum(float(g.get("powerLimitW") or 0) for g in usable_gpus)
        temps = [g["tempC"] for g in usable_gpus if g.get("tempC") is not None]
        max_temp = max(temps) if temps else None

        total_cores = sum(float((n.get("cpu") or {}).get("cores") or 0) for n in nodes)
        used_cores = sum(float((n.get("cpu") or {}).get("usedCores") or 0) for n in nodes)
        total_mem = sum(int((n.get("cpu") or {}).get("memTotalBytes") or 0) for n in nodes)
        used_mem = sum(int((n.get("cpu") or {}).get("memUsedBytes") or 0) for n in nodes)

        online_nodes = sum(
            1
            for n in nodes
            if n.get("status") == "running"
            and (
                any((ch or {}).get("state") == "connected" for ch in (n.get("channels") or {}).values())
                or len(n.get("gpus") or []) > 0
                or n.get("cpu") is not None
            )
        )

        hourly_cost = 0.0
        for n in nodes:
            if n.get("status") != "running":
                continue
            pricing = n.get("pricing") or {}
            amt = float(pricing.get("amount") or 0)
            unit = pricing.get("unit")
            if unit == "hour":
                hourly_cost += amt
            elif unit == "day":
                hourly_cost += amt / 24.0

        return {
            "totalNodes": len(nodes),
            "onlineNodes": online_nodes,
            "totalGpus": len(usable_gpus),
            "activeGpus": len(active_gpus),
            "idleGpus": len(idle_gpus),
            "excludedGpus": len(excluded_gpus),
            "drainedGpus": len(drained_gpus),
            "stalledGpus": len(stalled_gpus),
            "usedVramMiB": used_vram,
            "totalVramMiB": total_vram,
            "totalPowerW": round(total_power),
            "totalPowerLimitW": round(total_power_limit),
            "maxTempC": max_temp,
            "usedCores": round(used_cores, 1),
            "totalCores": round(total_cores, 1),
            "usedMemBytes": used_mem,
            "totalMemBytes": total_mem,
            "hourlyCost": round(hourly_cost, 2),
        }
