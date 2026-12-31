"""Unified TelemetryStore: 2s ring buffer, 1m SQLite rollup, idle & 30m stalled GPU tracking.

Produces snapshots 100% backward-compatible with `web/src/types.ts` (`MonitorSnapshot`),
while adding Slurm 26.11 state (`slurmState`, `features`, `drainedGpus`, `excludedGpus`,
`gpuOwners`, `zone`, per-GPU `stalled`/`drained`/`excluded`/`owner`, `gpuUpdatedAt`,
`processesUpdatedAt`, and persisted `job_meta` for Slurm job logs & interactive info).
"""
from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import (
    ExternalThresholdPolicy,
    aggregate_process_compute_activity,
    compute_physical_to_slurm_index,
    evaluate_external_gpu_threshold,
    normalize_node,
    parse_external_threshold_policy,
    parse_finite_float,
    redact_bearer_tokens,
    sanitize_event_payload,
    sanitize_node_for_client,
)
from rexp.hub.kernel.event_bus import EventBus

DEFAULT_STALL_THRESHOLD_MS = 30 * 60 * 1000  # 30 minutes of occupied VRAM at ~0% util
_MAX_EVENTS_ROWS = 10_000
_MAX_JOB_META_ROWS = 5_000
_LOG = logging.getLogger("rexp.hub.kernel.store")
_SLURM_ZONE_RE = re.compile(r"^zone-[a-z0-9][a-z0-9_-]{0,31}$")


def _has_control_or_bidi(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            cp < 0x20
            or cp == 0x7F
            or (0x80 <= cp <= 0x9F)
            or cp in (0x200E, 0x200F, 0x061C)
            or (0x202A <= cp <= 0x202E)
            or (0x2066 <= cp <= 0x2069)
        ):
            return True
    return False


def sanitize_zone_labels(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        if _has_control_or_bidi(k) or _has_control_or_bidi(v):
            continue
        ck = k.strip()
        cv = v.strip()
        if not ck or not cv or len(ck) > 64 or len(cv) > 64:
            continue
        out[ck] = cv
    return out


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_pct(used: Any, total: Any) -> float | None:
    u_f = parse_finite_float(used)
    t_f = parse_finite_float(total)
    if u_f is None or t_f is None or t_f <= 0.0:
        return None
    return round((max(0.0, u_f) / t_f) * 100.0, 1)


def _gpu_pmon_fields(
    procs: Sequence[Mapping[str, Any]],
    pmon_available_hint: bool,
) -> tuple[bool, float | None, float | None]:
    """Compute `(pmonAvailable, pmonSmPct, pmonMemPct)` for a GPU's process list (always JSON-safe finite or None)."""
    has_proc_pmon = any(
        isinstance(p, Mapping)
        and (
            (p.get("smPct") is not None)
            or (p.get("memPct") is not None)
            or (p.get("sm_pct") is not None)
            or (p.get("mem_pct") is not None)
        )
        for p in procs
    )
    pmon_avail = bool(pmon_available_hint or has_proc_pmon)
    if not procs:
        if pmon_avail:
            return True, 0.0, 0.0
        return False, None, None
    sm_raw, dram_raw = aggregate_process_compute_activity(procs, pmon_available=pmon_avail)
    return pmon_avail, parse_finite_float(sm_raw), parse_finite_float(dram_raw)


def _effective_gpu_compute_pct(
    g: Mapping[str, Any],
    *,
    pmon_available: bool | None = None,
    pmon_sm: float | None = None,
    pmon_mem: float | None = None,
) -> float | None:
    """Single authoritative effective compute-activity percentage for a GPU.

    When `pmonAvailable` is True, derives compute activity strictly from per-process
    `pmon` (`max(pmonSmPct or 0.0, pmonMemPct or 0.0)` — `0.0` when idle or when `pmon`
    emits `-` in the 1s window; NEVER reads device-level NVML `util`).
    Falls back to `g.get("util")` ONLY when `pmonAvailable` is False.
    """
    eff_avail = bool(g.get("pmonAvailable")) if pmon_available is None else bool(pmon_available)
    if eff_avail:
        sm_f = parse_finite_float(g.get("pmonSmPct") if pmon_sm is None else pmon_sm)
        mem_f = parse_finite_float(g.get("pmonMemPct") if pmon_mem is None else pmon_mem)
        return max(sm_f if sm_f is not None else 0.0, mem_f if mem_f is not None else 0.0)
    return parse_finite_float(g.get("util"))


def _is_gpu_stalling_now(
    *,
    is_excluded: bool,
    is_occupied: bool,
    is_light_occ: bool,
    pmon_available: bool,
    pmon_sm: float | None,
    pmon_mem: float | None,
    sm_invalid: bool,
    dram_invalid: bool,
    raw_util: Any,
    idle_util_threshold: float,
) -> bool:
    """Return True when an occupied non-light GPU holds VRAM with near-zero compute.

    Uses `_effective_gpu_compute_pct`: when `pmon_available=True`, a `-` reading (`None`)
    means `0.0%` compute (never falls back to potentially bogus device-level `raw_util=100`).
    Falls back to `raw_util` ONLY when `pmon_available=False`.
    """
    if is_excluded or (not is_occupied) or is_light_occ or sm_invalid or dram_invalid:
        return False
    eff_pct = _effective_gpu_compute_pct(
        {"util": raw_util},
        pmon_available=pmon_available,
        pmon_sm=pmon_sm,
        pmon_mem=pmon_mem,
    )
    if eff_pct is None:
        return False
    return eff_pct <= idle_util_threshold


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
        idle_util_threshold: float = 5.0,
        idle_mem_mib_threshold: float = 500.0,
        external_threshold: ExternalThresholdPolicy | None = None,
        external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        zone_labels: Mapping[str, Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._closed = False
        self.event_bus = event_bus
        self.ring_limit = max(10, int(ring_limit))
        self.rollup_interval_s = max(1.0, float(rollup_interval_s))
        self.retention_days = max(1, int(retention_days))
        self.stall_threshold_ms = max(1, int(stall_threshold_ms))
        self.default_idle_util_threshold = max(0.0, float(idle_util_threshold))
        self.default_idle_mem_mib_threshold = max(0.0, float(idle_mem_mib_threshold))
        self.external_threshold: ExternalThresholdPolicy = (
            external_threshold if external_threshold is not None else ExternalThresholdPolicy()
        )
        self.external_threshold_overrides: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (external_threshold_overrides or {}).items()
            if isinstance(v, Mapping)
        }
        self.zone_labels: dict[str, str] = sanitize_zone_labels(zone_labels)
        self._empty_gpu_poll_warn_mono: dict[str, float] = {}
        self._seen_real_gpu_indices: dict[str, set[int]] = {}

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
        if path_str != ":memory:":
            try:
                os.chmod(path_str, 0o600)
            except OSError:
                pass
        self._init_schema()
        self._load_seen_real_gpu_indices()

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
                      meta_json TEXT,
                      project TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_job_meta_submitted ON job_meta (submitted_at);
                    """
                )
                job_meta_cols = {
                    str(r["name"]).lower()
                    for r in self._conn.execute("PRAGMA table_info(job_meta)").fetchall()
                }
                if "project" not in job_meta_cols:
                    self._conn.execute("ALTER TABLE job_meta ADD COLUMN project TEXT")

    def _load_seen_real_gpu_indices(self) -> None:
        prefix = "seen_real_gpu_indices:"
        with self._db_lock:
            if self._closed:
                return
            try:
                rows = self._conn.execute(
                    "SELECT key, value_json FROM plugin_kv WHERE plugin_id = 'telemetry' AND key LIKE ?",
                    (f"{prefix}%",),
                ).fetchall()
            except sqlite3.Error:
                return
        loaded: dict[str, set[int]] = {}
        for row in rows:
            k = str(row["key"] or "")
            if not k.startswith(prefix):
                continue
            nid = k[len(prefix):]
            if not nid:
                continue
            try:
                parsed = json.loads(row["value_json"] or "[]")
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, list):
                idxs = {
                    int(v)
                    for v in parsed
                    if isinstance(v, int) and not isinstance(v, bool) and int(v) >= 0
                }
                if idxs:
                    loaded[nid] = idxs
        if loaded:
            with self._lock:
                for nid, idxs in loaded.items():
                    self._seen_real_gpu_indices.setdefault(nid, set()).update(idxs)

    def _persist_seen_real_gpu_indices(self, node_id: str, sorted_indices: list[int]) -> None:
        with self._db_lock:
            if self._closed:
                return
            try:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT INTO plugin_kv (plugin_id, key, value_json, updated_at)
                        VALUES ('telemetry', ?, ?, ?)
                        ON CONFLICT(plugin_id, key) DO UPDATE SET
                            value_json = excluded.value_json,
                            updated_at = excluded.updated_at
                        """,
                        (f"seen_real_gpu_indices:{node_id}", json.dumps(sorted_indices), _now_ms()),
                    )
            except sqlite3.Error:
                pass

    def _delete_seen_real_gpu_indices(self, node_id: str) -> None:
        with self._db_lock:
            if self._closed:
                return
            try:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM plugin_kv WHERE plugin_id = 'telemetry' AND key = ?",
                        (f"seen_real_gpu_indices:{node_id}",),
                    )
            except sqlite3.Error:
                pass

    def _load_health_report(self, node_id: str) -> dict[str, Any] | None:
        with self._db_lock:
            if self._closed:
                return None
            try:
                row = self._conn.execute(
                    "SELECT value_json FROM plugin_kv WHERE plugin_id = 'health' AND key = ?",
                    (f"health:report:{node_id}",),
                ).fetchone()
            except sqlite3.Error:
                return None
        if not row or row["value_json"] is None:
            return None
        try:
            parsed = json.loads(row["value_json"])
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _persist_health_report(self, node_id: str, report: Mapping[str, Any]) -> None:
        with self._db_lock:
            if self._closed:
                return
            try:
                payload = json.dumps(dict(report))
            except (TypeError, ValueError):
                return
            try:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT INTO plugin_kv (plugin_id, key, value_json, updated_at)
                        VALUES ('health', ?, ?, ?)
                        ON CONFLICT(plugin_id, key) DO UPDATE SET
                            value_json = excluded.value_json,
                            updated_at = excluded.updated_at
                        """,
                        (f"health:report:{node_id}", payload, _now_ms()),
                    )
            except sqlite3.Error:
                pass

    def _delete_health_report(self, node_id: str) -> None:
        with self._db_lock:
            if self._closed:
                return
            try:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM plugin_kv WHERE plugin_id = 'health' AND key = ?",
                        (f"health:report:{node_id}",),
                    )
            except sqlite3.Error:
                pass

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
        replaced_identity = False
        should_hydrate_health = False
        with self._lock:
            prev_node = self.nodes.get(node_id)
            prev_rt = self.runtime.get(node_id)
            if prev_node is not None:
                prev_ssh = prev_node.get("ssh") if isinstance(prev_node.get("ssh"), Mapping) else {}
                new_ssh = node.get("ssh") if isinstance(node.get("ssh"), Mapping) else {}
                if (
                    bool(prev_node.get("noGpu")) != bool(node.get("noGpu"))
                    or str(prev_node.get("provider") or "") != str(node.get("provider") or "")
                    or str(prev_ssh.get("host") or "") != str(new_ssh.get("host") or "")
                    or prev_ssh.get("port") != new_ssh.get("port")
                ):
                    replaced_identity = True
                    self._clear_node_trackers_locked(node_id)
            if prev_rt is None or replaced_identity:
                should_hydrate_health = prev_rt is None and not replaced_identity
                self.runtime[node_id] = {
                    "gpus": [],
                    "processes": [],
                    "cpu": None,
                    "channels": {},
                    "health": None,
                    "slurmState": [],
                    "slurmFeatures": [],
                    "slurmZone": None,
                    "baseZone": str(node.get("zone") or ""),
                    "baseFeatures": base_features,
                    "slurmGpusTotal": None,
                    "slurmGpuTypes": {},
                    "slurmCpusTotal": None,
                    "slurmCpusAlloc": None,
                    "slurmMemTotalMiB": None,
                    "slurmMemFreeMiB": None,
                    "slurmReason": "",
                    "drainedGpus": [],
                    "gpuOwners": {},
                    "gpuPreemption": {},
                    "pmonAvailable": False,
                    "updatedAt": 0,
                    "gpuUpdatedAt": 0,
                    "processesUpdatedAt": 0,
                }
            else:
                prev_rt["baseZone"] = str(node.get("zone") or "")
                prev_rt["baseFeatures"] = base_features
                auth_zone = prev_rt.get("slurmZone")
                if auth_zone:
                    node["zone"] = auth_zone
                    filtered_base = [f for f in base_features if not str(f).lower().startswith("zone-")]
                else:
                    filtered_base = base_features
                merged_feats = list(dict.fromkeys([*filtered_base, *(prev_rt.get("slurmFeatures") or [])]))
                node["features"] = merged_feats
                if prev_rt.get("slurmGpuTypes"):
                    node["slurmGpuTypes"] = dict(prev_rt["slurmGpuTypes"])
            self.nodes[node_id] = node
            # Re-apply excluded flag & placeholders if GPUs already exist
            self._redecorate_gpus_locked(node_id)
            out_copy = copy.deepcopy(node)
        if replaced_identity:
            self._delete_seen_real_gpu_indices(node_id)
            self._delete_health_report(node_id)
        elif should_hydrate_health:
            persisted_health = self._load_health_report(node_id)
            if persisted_health is not None:
                with self._lock:
                    rt = self.runtime.get(node_id)
                    if rt is not None and rt.get("health") is None:
                        rt["health"] = persisted_health
        if self.event_bus:
            self.event_bus.emit("node:upsert", out_copy)
        return out_copy

    def _clear_node_trackers_locked(self, node_id: str) -> None:
        for key in [k for k in self.idle_tracker if k[0] == node_id]:
            self.idle_tracker.pop(key, None)
        for key in [k for k in self.stall_tracker if k[0] == node_id]:
            self.stall_tracker.pop(key, None)
        self._empty_gpu_poll_warn_mono.pop(node_id, None)
        self._seen_real_gpu_indices.pop(node_id, None)

    def prune_orphaned_trackers(self) -> int:
        """Remove tracker/history entries for node IDs no longer present in `self.nodes`."""
        removed = 0
        with self._lock:
            active_ids = set(self.nodes.keys())
            for nid in [k for k in self.runtime if k not in active_ids]:
                self.runtime.pop(nid, None)
                removed += 1
            for nid in [k for k in self.history if k not in active_ids]:
                self.history.pop(nid, None)
                removed += 1
            for nid in [k for k in self._empty_gpu_poll_warn_mono if k not in active_ids]:
                self._empty_gpu_poll_warn_mono.pop(nid, None)
                removed += 1
            for nid in [k for k in self._seen_real_gpu_indices if k not in active_ids]:
                self._seen_real_gpu_indices.pop(nid, None)
                removed += 1
            for key in [k for k in self.idle_tracker if k[0] not in active_ids]:
                self.idle_tracker.pop(key, None)
                removed += 1
            for key in [k for k in self.stall_tracker if k[0] not in active_ids]:
                self.stall_tracker.pop(key, None)
                removed += 1
        return removed

    def remove_node(self, node_id: str) -> None:
        with self._lock:
            was_present = node_id in self.nodes
            if was_present:
                del self.nodes[node_id]
            self.runtime.pop(node_id, None)
            self.history.pop(node_id, None)
            self._clear_node_trackers_locked(node_id)
        self._delete_seen_real_gpu_indices(node_id)
        self._delete_health_report(node_id)
        if was_present and self.event_bus:
            self.event_bus.emit("node:remove", {"nodeId": node_id})

    def set_zone_labels(self, zone_labels: Mapping[str, Any] | None) -> None:
        with self._lock:
            self.zone_labels = sanitize_zone_labels(zone_labels)

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            node = self.nodes.get(node_id)
            return copy.deepcopy(node) if node else None

    def get_known_real_gpu_indices(self, node_id: str) -> list[int]:
        """Return sorted non-negative real GPU indices known for `node_id` (monotonic, excluding synthetic excluded placeholders)."""
        with self._lock:
            known: set[int] = set(self._seen_real_gpu_indices.get(node_id, ()))
            rt = self.runtime.get(node_id)
            if isinstance(rt, Mapping):
                for g in rt.get("gpus") or ():
                    if not isinstance(g, Mapping) or g.get("_syntheticExcluded"):
                        continue
                    raw_idx = g.get("index")
                    if raw_idx is None or isinstance(raw_idx, bool):
                        continue
                    try:
                        idx = int(raw_idx)
                    except (TypeError, ValueError):
                        continue
                    if idx >= 0:
                        known.add(idx)
            node = self.nodes.get(node_id)
            if isinstance(node, Mapping):
                pmap = node.get("physicalToSlurmIndex") or node.get("physical_to_slurm_index")
                if isinstance(pmap, Mapping):
                    for k in pmap.keys():
                        if isinstance(k, bool):
                            continue
                        try:
                            ki = int(k)
                        except (TypeError, ValueError):
                            continue
                        if ki >= 0:
                            known.add(ki)
                raw_cnt = node.get("gpuCount")
                if raw_cnt is None:
                    raw_cnt = node.get("gpu_count")
                if raw_cnt is None and isinstance(node.get("meta"), Mapping):
                    raw_cnt = node["meta"].get("gpuCount")
                    if raw_cnt is None:
                        raw_cnt = node["meta"].get("gpu_count")
                if raw_cnt is not None and not isinstance(raw_cnt, bool):
                    try:
                        cnt = int(raw_cnt)
                    except (TypeError, ValueError):
                        cnt = 0
                    if cnt > 0:
                        known.update(range(cnt))
            return sorted(known)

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

    @staticmethod
    def _build_drain_lookup(
        drained_gpus: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]]]:
        by_uuid: dict[str, dict[str, Any]] = {}
        by_slurm_idx: dict[int, dict[str, Any]] = {}
        for item in drained_gpus:
            if not isinstance(item, Mapping):
                continue
            item_uuid = str(item.get("uuid") or "").strip()
            if item_uuid:
                by_uuid[item_uuid] = dict(item)
            raw_idx = item.get("index")
            if raw_idx is not None and not isinstance(raw_idx, bool):
                try:
                    by_slurm_idx[int(raw_idx)] = dict(item)
                except (TypeError, ValueError):
                    continue
        return by_uuid, by_slurm_idx

    @staticmethod
    def _match_drained_gpu(
        gpu_uuid: str,
        slurm_idx: int | None,
        drained_by_uuid: Mapping[str, dict[str, Any]],
        drained_by_slurm_idx: Mapping[int, dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Match drained_tres strictly by GPU UUID first; index fallback refuses mismatched non-empty UUIDs."""
        if gpu_uuid and gpu_uuid in drained_by_uuid:
            return drained_by_uuid[gpu_uuid]
        if slurm_idx is not None and slurm_idx in drained_by_slurm_idx:
            cand = drained_by_slurm_idx[slurm_idx]
            cand_uuid = str(cand.get("uuid") or "").strip()
            if not cand_uuid or not gpu_uuid or cand_uuid == gpu_uuid:
                return cand
        return None

    def get_external_threshold(self) -> tuple[ExternalThresholdPolicy, dict[str, dict[str, Any]]]:
        """Atomically read the external-process availability threshold and per-node overrides."""
        with self._lock:
            return self.external_threshold, copy.deepcopy(self.external_threshold_overrides)

    def get_idle_thresholds(self, node_id: str | None = None) -> tuple[float, float]:
        """Return effective `(idle_util_threshold, idle_mem_mib_threshold)` for a node (or store default)."""
        with self._lock:
            if node_id is not None:
                rt = self.runtime.get(node_id)
                if rt is not None:
                    eff_util = (
                        float(rt["idleUtilThreshold"])
                        if rt.get("idleUtilThreshold") is not None
                        else self.default_idle_util_threshold
                    )
                    eff_mem = (
                        float(rt["idleMemMiBThreshold"])
                        if rt.get("idleMemMiBThreshold") is not None
                        else self.default_idle_mem_mib_threshold
                    )
                    return eff_util, eff_mem
            return self.default_idle_util_threshold, self.default_idle_mem_mib_threshold

    def set_idle_thresholds(
        self,
        *,
        idle_util_threshold: float | None = None,
        idle_mem_mib_threshold: float | None = None,
    ) -> None:
        """Update default `(idle_util_threshold, idle_mem_mib_threshold)` for future telemetry updates."""
        with self._lock:
            if idle_util_threshold is not None:
                self.default_idle_util_threshold = max(0.0, float(idle_util_threshold))
            if idle_mem_mib_threshold is not None:
                self.default_idle_mem_mib_threshold = max(0.0, float(idle_mem_mib_threshold))

    def _reconcile_stall_trackers_locked(self, node_id: str, *, now: int, now_mono: float) -> None:
        node = self.nodes.get(node_id)
        rt = self.runtime.get(node_id)
        if not node or not rt:
            return
        raw_gpus = list(rt.get("gpus") or [])
        if not raw_gpus:
            return
        excluded_set = set(node.get("excludedGpus") or [])
        phys_indices = [int(g["index"]) for g in raw_gpus if "index" in g]
        phys_to_slurm = compute_physical_to_slurm_index(
            phys_indices,
            excluded_set,
            node.get("physicalToSlurmIndex") or {},
            slurm_total_gpus=rt.get("slurmGpusTotal"),
        )
        drained_by_uuid, drained_by_slurm_idx = self._build_drain_lookup(rt.get("drainedGpus") or [])
        owners_by_idx = rt.get("gpuOwners") or {}
        node_policy = self._policy_for_node_locked(node_id)
        eff_idle_util, eff_idle_mem = self.get_idle_thresholds(node_id)
        for g in raw_gpus:
            if "index" not in g:
                continue
            idx = int(g["index"])
            key = (node_id, idx)
            is_excluded = idx in excluded_set or bool(g.get("excluded"))
            if is_excluded:
                self.stall_tracker.pop(key, None)
                continue
            gpu_uuid = str(g.get("uuid") or "").strip()
            slurm_idx = phys_to_slurm.get(idx)
            drain_info = self._match_drained_gpu(gpu_uuid, slurm_idx, drained_by_uuid, drained_by_slurm_idx)
            procs = g.get("processes") or []
            raw_util = g.get("util")
            raw_mem_used = g.get("memUsedMiB")
            mem_used_f = parse_finite_float(raw_mem_used)
            mem_used_invalid = (raw_mem_used is not None) and (mem_used_f is None)
            pmon_avail, pmon_sm, pmon_mem = _gpu_pmon_fields(
                procs,
                bool(rt.get("pmonAvailable") or g.get("pmonAvailable")),
            )
            sm_raw, dram_raw = aggregate_process_compute_activity(procs, pmon_available=pmon_avail)
            sm_f = parse_finite_float(sm_raw)
            dram_f = parse_finite_float(dram_raw)
            sm_invalid = (sm_raw is not None) and (sm_f is None)
            dram_invalid = (dram_raw is not None) and (dram_f is None)
            is_occupied = (
                mem_used_invalid
                or (mem_used_f is not None and mem_used_f > eff_idle_mem)
                or (len(procs) > 0)
                or sm_invalid
                or (sm_f is not None and sm_f > eff_idle_util)
                or dram_invalid
                or (dram_f is not None and dram_f > eff_idle_util)
            )
            owner_src = str((owners_by_idx.get(str(idx)) or {}).get("source") or "").strip().lower()
            if bool(drain_info) or owner_src in ("slurm", "preempt_borrower", "external"):
                is_light_occ = False
            else:
                eval_res = evaluate_external_gpu_threshold(
                    raw_mem_used,
                    g.get("memTotalMiB"),
                    None,
                    len(procs) > 0,
                    node_policy,
                    busy_mem_mib=eff_idle_mem,
                    sm_active=sm_raw,
                    dram_active=dram_raw,
                    busy_sm_pct=eff_idle_util,
                    busy_mem_pct=eff_idle_util,
                    pmon_available=pmon_avail,
                )
                is_light_occ = eval_res["status"] == "light_occupied"
            is_stalling_now = _is_gpu_stalling_now(
                is_excluded=False,
                is_occupied=is_occupied,
                is_light_occ=is_light_occ,
                pmon_available=pmon_avail,
                pmon_sm=pmon_sm,
                pmon_mem=pmon_mem,
                sm_invalid=sm_invalid,
                dram_invalid=dram_invalid,
                raw_util=raw_util,
                idle_util_threshold=eff_idle_util,
            )
            if is_stalling_now:
                self.stall_tracker.setdefault(key, (now, now_mono))
            else:
                self.stall_tracker.pop(key, None)

    def set_external_threshold(
        self,
        external_threshold: ExternalThresholdPolicy | None = None,
        external_threshold_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Update the external-process free-VRAM availability threshold, reconcile stall trackers, and redecorate."""
        now = _now_ms()
        now_mono = time.monotonic()
        with self._lock:
            if external_threshold is not None:
                self.external_threshold = external_threshold
            if external_threshold_overrides is not None:
                self.external_threshold_overrides = {
                    str(k): dict(v)
                    for k, v in external_threshold_overrides.items()
                    if isinstance(v, Mapping)
                }
            for node_id in list(self.nodes.keys()):
                self._reconcile_stall_trackers_locked(node_id, now=now, now_mono=now_mono)
                self._redecorate_gpus_locked(node_id, now_ms=now)
            policy_dict = self.external_threshold.to_dict()
        if self.event_bus:
            self.event_bus.emit("slurm:update", {"externalThreshold": policy_dict})

    def _policy_for_node_locked(self, node_id: str) -> ExternalThresholdPolicy:
        if not self.external_threshold_overrides:
            return self.external_threshold
        node = self.nodes.get(node_id) or {}
        slurm_name = str(node.get("slurmNode") or "").strip()
        override_key = None
        if slurm_name and slurm_name in self.external_threshold_overrides:
            override_key = slurm_name
        elif node_id in self.external_threshold_overrides:
            override_key = node_id
        if override_key is None:
            return self.external_threshold
        base_cfg: dict[str, Any] = {
            "externalFreeMemMiB": self.external_threshold.free_mem_mib,
            "externalFreeMemPct": self.external_threshold.free_mem_pct,
            "externalMaxSmPct": self.external_threshold.max_sm_pct,
            "externalMaxMemPct": self.external_threshold.max_mem_pct,
            "externalThresholdOverrides": self.external_threshold_overrides,
        }
        return parse_external_threshold_policy(base_cfg, node_name=override_key)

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

        drained_by_uuid, drained_by_slurm_idx = self._build_drain_lookup(rt.get("drainedGpus") or [])
        owners_by_idx = rt.get("gpuOwners") or {}
        preempt_by_idx = rt.get("gpuPreemption") or {}
        node_policy = self._policy_for_node_locked(node_id)
        eff_idle_util, eff_idle_mem = self.get_idle_thresholds(node_id)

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
                drain_info = self._match_drained_gpu(gpu_uuid, slurm_idx, drained_by_uuid, drained_by_slurm_idx)

            owner_info = owners_by_idx.get(str(idx))
            preempt_info = preempt_by_idx.get(str(idx))
            total_f = parse_finite_float(g.get("memTotalMiB"))
            used_f = parse_finite_float(g.get("memUsedMiB"))
            if total_f is not None and total_f > 0.0 and used_f is not None:
                mem_free_mib: int | None = max(0, int(round(total_f - max(0.0, used_f))))
            else:
                mem_free_mib = None

            procs = list(g.get("processes") or [])
            if is_excluded:
                pmon_avail, pmon_sm, pmon_mem = False, None, None
                is_light_occupied = False
            else:
                pmon_avail, pmon_sm, pmon_mem = _gpu_pmon_fields(
                    procs,
                    bool(rt.get("pmonAvailable") or g.get("pmonAvailable")),
                )
                sm_raw, dram_raw = aggregate_process_compute_activity(procs, pmon_available=pmon_avail)
                owner_source = str((owner_info or {}).get("source") or "").strip().lower()
                if bool(drain_info) or owner_source in ("slurm", "preempt_borrower", "external"):
                    is_light_occupied = False
                else:
                    eval_res = evaluate_external_gpu_threshold(
                        g.get("memUsedMiB"),
                        g.get("memTotalMiB"),
                        None,
                        bool(procs),
                        node_policy,
                        busy_mem_mib=eff_idle_mem,
                        sm_active=sm_raw,
                        dram_active=dram_raw,
                        busy_sm_pct=eff_idle_util,
                        busy_mem_pct=eff_idle_util,
                        pmon_available=pmon_avail,
                    )
                    is_light_occupied = eval_res["status"] == "light_occupied"

            stall_entry = None if (is_excluded or is_light_occupied) else self.stall_tracker.get((node_id, idx))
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
                "memFreeMiB": mem_free_mib,
                "pmonAvailable": pmon_avail,
                "pmonSmPct": pmon_sm,
                "pmonMemPct": pmon_mem,
                "lightOccupied": is_light_occupied,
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
        idle_util_threshold: float | None = None,
        idle_mem_mib_threshold: float | None = None,
        now_ms: int | None = None,
    ) -> None:
        now = now_ms if now_ms is not None else _now_ms()
        now_mono = time.monotonic()
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            has_real_gpus = any(not g.get("_syntheticExcluded") for g in (rt.get("gpus") or []))
            if not gpus and not node.get("noGpu") and has_real_gpus:
                # Never overwrite a known non-empty real GPU list with a transient empty collector poll;
                # keep the previous readings and gpuUpdatedAt so prolonged dropouts age into stale naturally.
                last_warn = self._empty_gpu_poll_warn_mono.get(node_id)
                if last_warn is None or (now_mono - last_warn) >= 60.0:
                    self._empty_gpu_poll_warn_mono[node_id] = now_mono
                    _LOG.warning(
                        "Ignoring transient empty GPU poll for node %s (preserving %d real GPU readings)",
                        node_id,
                        sum(1 for g in (rt.get("gpus") or []) if not g.get("_syntheticExcluded")),
                    )
                return
            excluded_set = set(node.get("excludedGpus") or [])
            prev_idle_util, prev_idle_mem = self.get_idle_thresholds(node_id)
            eff_idle_util = float(idle_util_threshold) if idle_util_threshold is not None else prev_idle_util
            eff_idle_mem = float(idle_mem_mib_threshold) if idle_mem_mib_threshold is not None else prev_idle_mem
            rt["idleUtilThreshold"] = eff_idle_util
            rt["idleMemMiBThreshold"] = eff_idle_mem
            node_policy = self._policy_for_node_locked(node_id)
            owners_by_idx = rt.get("gpuOwners") or {}
            drained_by_uuid, drained_by_slurm_idx = self._build_drain_lookup(rt.get("drainedGpus") or [])
            phys_to_slurm = compute_physical_to_slurm_index(
                [int(raw_g["index"]) for raw_g in gpus if "index" in raw_g],
                excluded_set,
                node.get("physicalToSlurmIndex") or {},
                slurm_total_gpus=rt.get("slurmGpusTotal"),
            )
            procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
            procs_by_idx: dict[int, list[dict[str, Any]]] = {}
            for p in rt.get("processes") or []:
                uuid = str(p.get("gpuUuid") or "").strip()
                if uuid:
                    procs_by_uuid.setdefault(uuid, []).append(dict(p))
                else:
                    raw_gi = p.get("gpuIndex")
                    if raw_gi is not None and not isinstance(raw_gi, bool):
                        try:
                            gi = int(raw_gi)
                        except (TypeError, ValueError):
                            gi = -1
                        if gi >= 0:
                            procs_by_idx.setdefault(gi, []).append(dict(p))

            out_gpus: list[dict[str, Any]] = []
            seen_set = self._seen_real_gpu_indices.setdefault(node_id, set())
            seen_before = len(seen_set)
            for raw_g in gpus:
                g = dict(raw_g)
                is_synthetic_excl = bool(g.pop("_syntheticExcluded", False))
                idx = int(g["index"])
                if is_synthetic_excl and idx in excluded_set:
                    g["_syntheticExcluded"] = True
                elif not is_synthetic_excl and idx >= 0:
                    seen_set.add(idx)
                uuid = str(g.get("uuid") or "").strip()
                if isinstance(g.get("processes"), list):
                    procs = [dict(p) for p in g["processes"]]
                else:
                    procs = [dict(p) for p in procs_by_uuid.get(uuid, [])] if uuid else []
                    if idx in procs_by_idx:
                        procs.extend(dict(p) for p in procs_by_idx[idx])
                raw_util = g.get("util")
                raw_mem_used = g.get("memUsedMiB")
                mem_used_f = parse_finite_float(raw_mem_used)
                mem_used_invalid = (raw_mem_used is not None) and (mem_used_f is None)
                pmon_avail, pmon_sm, pmon_mem = _gpu_pmon_fields(
                    procs,
                    bool(rt.get("pmonAvailable") or g.get("pmonAvailable")),
                )
                sm_raw, dram_raw = aggregate_process_compute_activity(procs, pmon_available=pmon_avail)
                sm_f = parse_finite_float(sm_raw)
                dram_f = parse_finite_float(dram_raw)
                sm_invalid = (sm_raw is not None) and (sm_f is None)
                dram_invalid = (dram_raw is not None) and (dram_f is None)

                key = (node_id, idx)
                is_excluded = idx in excluded_set or bool(g.get("excluded"))
                is_occupied = (
                    mem_used_invalid
                    or (mem_used_f is not None and mem_used_f > eff_idle_mem)
                    or (len(procs) > 0)
                    or sm_invalid
                    or (sm_f is not None and sm_f > eff_idle_util)
                    or dram_invalid
                    or (dram_f is not None and dram_f > eff_idle_util)
                )
                is_idle = (
                    (not is_excluded)
                    and (mem_used_f is not None)
                    and (not is_occupied)
                )

                slurm_idx = None if is_excluded else phys_to_slurm.get(idx)
                is_drained = (
                    False
                    if is_excluded
                    else (self._match_drained_gpu(uuid, slurm_idx, drained_by_uuid, drained_by_slurm_idx) is not None)
                )
                owner_src = str((owners_by_idx.get(str(idx)) or {}).get("source") or "").strip().lower()
                if is_excluded or is_drained or owner_src in ("slurm", "preempt_borrower", "external"):
                    is_light_occ = False
                else:
                    eval_res = evaluate_external_gpu_threshold(
                        raw_mem_used,
                        g.get("memTotalMiB"),
                        None,
                        len(procs) > 0,
                        node_policy,
                        busy_mem_mib=eff_idle_mem,
                        sm_active=sm_raw,
                        dram_active=dram_raw,
                        busy_sm_pct=eff_idle_util,
                        busy_mem_pct=eff_idle_util,
                        pmon_available=pmon_avail,
                    )
                    is_light_occ = eval_res["status"] == "light_occupied"

                if is_idle:
                    self.idle_tracker.setdefault(key, (now, now_mono))
                else:
                    self.idle_tracker.pop(key, None)

                # Zombie/stalled GPU detection via authoritative effective compute pct.
                # Light-occupied external GPUs meeting the free-VRAM availability threshold are NOT flagged stalled.
                is_stalling_now = _is_gpu_stalling_now(
                    is_excluded=is_excluded,
                    is_occupied=is_occupied,
                    is_light_occ=is_light_occ,
                    pmon_available=pmon_avail,
                    pmon_sm=pmon_sm,
                    pmon_mem=pmon_mem,
                    sm_invalid=sm_invalid,
                    dram_invalid=dram_invalid,
                    raw_util=raw_util,
                    idle_util_threshold=eff_idle_util,
                )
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
            persist_seen = sorted(seen_set) if len(seen_set) > seen_before else None

        if persist_seen is not None:
            self._persist_seen_real_gpu_indices(node_id, persist_seen)
        if self.event_bus:
            self.event_bus.emit("telemetry:gpu", {"nodeId": node_id, "gpus": gpus_copy, "ts": now})

    def update_processes(
        self,
        node_id: str,
        processes: Sequence[Mapping[str, Any]],
        *,
        idle_util_threshold: float | None = None,
        idle_mem_mib_threshold: float | None = None,
        now_ms: int | None = None,
        pmon_available: bool | None = None,
    ) -> None:
        now = now_ms if now_ms is not None else _now_ms()
        now_mono = time.monotonic()
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            excluded_set = set(node.get("excludedGpus") or [])
            prev_idle_util, prev_idle_mem = self.get_idle_thresholds(node_id)
            eff_idle_util = float(idle_util_threshold) if idle_util_threshold is not None else prev_idle_util
            eff_idle_mem = float(idle_mem_mib_threshold) if idle_mem_mib_threshold is not None else prev_idle_mem
            rt["idleUtilThreshold"] = eff_idle_util
            rt["idleMemMiBThreshold"] = eff_idle_mem
            node_policy = self._policy_for_node_locked(node_id)
            owners_by_idx = rt.get("gpuOwners") or {}
            proc_list = [dict(p) for p in processes]
            rt["processes"] = proc_list
            rt["processesUpdatedAt"] = now
            if pmon_available is not None:
                rt["pmonAvailable"] = bool(pmon_available)
            elif any(
                (p.get("smPct") is not None)
                or (p.get("memPct") is not None)
                or (p.get("sm_pct") is not None)
                or (p.get("mem_pct") is not None)
                for p in proc_list
            ):
                rt["pmonAvailable"] = True
            if rt["gpus"]:
                drained_by_uuid, drained_by_slurm_idx = self._build_drain_lookup(rt.get("drainedGpus") or [])
                phys_to_slurm = compute_physical_to_slurm_index(
                    [int(g["index"]) for g in rt["gpus"] if "index" in g],
                    excluded_set,
                    node.get("physicalToSlurmIndex") or {},
                    slurm_total_gpus=rt.get("slurmGpusTotal"),
                )
                procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
                procs_by_idx: dict[int, list[dict[str, Any]]] = {}
                for p in proc_list:
                    uuid = str(p.get("gpuUuid") or "").strip()
                    if uuid:
                        procs_by_uuid.setdefault(uuid, []).append(dict(p))
                    else:
                        raw_gi = p.get("gpuIndex")
                        if raw_gi is not None and not isinstance(raw_gi, bool):
                            try:
                                gi = int(raw_gi)
                            except (TypeError, ValueError):
                                gi = -1
                            if gi >= 0:
                                procs_by_idx.setdefault(gi, []).append(dict(p))
                for g in rt["gpus"]:
                    idx = int(g["index"])
                    if idx in excluded_set or g.get("excluded"):
                        g["processes"] = []
                        self.idle_tracker.pop((node_id, idx), None)
                        self.stall_tracker.pop((node_id, idx), None)
                        continue
                    uuid = str(g.get("uuid") or "").strip()
                    procs = [dict(p) for p in procs_by_uuid.get(uuid, [])] if uuid else []
                    if idx in procs_by_idx:
                        procs.extend(dict(p) for p in procs_by_idx[idx])
                    g["processes"] = procs
                    key = (node_id, idx)
                    raw_util = g.get("util")
                    raw_mem_used = g.get("memUsedMiB")
                    mem_used_f = parse_finite_float(raw_mem_used)
                    mem_used_invalid = (raw_mem_used is not None) and (mem_used_f is None)
                    pmon_avail, pmon_sm, pmon_mem = _gpu_pmon_fields(
                        procs,
                        bool(rt.get("pmonAvailable") or g.get("pmonAvailable")),
                    )
                    sm_raw, dram_raw = aggregate_process_compute_activity(procs, pmon_available=pmon_avail)
                    sm_f = parse_finite_float(sm_raw)
                    dram_f = parse_finite_float(dram_raw)
                    sm_invalid = (sm_raw is not None) and (sm_f is None)
                    dram_invalid = (dram_raw is not None) and (dram_f is None)
                    is_occupied = (
                        mem_used_invalid
                        or (mem_used_f is not None and mem_used_f > eff_idle_mem)
                        or (len(procs) > 0)
                        or sm_invalid
                        or (sm_f is not None and sm_f > eff_idle_util)
                        or dram_invalid
                        or (dram_f is not None and dram_f > eff_idle_util)
                    )
                    slurm_idx = phys_to_slurm.get(idx)
                    is_drained = self._match_drained_gpu(uuid, slurm_idx, drained_by_uuid, drained_by_slurm_idx) is not None
                    owner_src = str((owners_by_idx.get(str(idx)) or {}).get("source") or "").strip().lower()
                    if is_drained or owner_src in ("slurm", "preempt_borrower", "external"):
                        is_light_occ = False
                    else:
                        eval_res = evaluate_external_gpu_threshold(
                            raw_mem_used,
                            g.get("memTotalMiB"),
                            None,
                            len(procs) > 0,
                            node_policy,
                            busy_mem_mib=eff_idle_mem,
                            sm_active=sm_raw,
                            dram_active=dram_raw,
                            busy_sm_pct=eff_idle_util,
                            busy_mem_pct=eff_idle_util,
                            pmon_available=pmon_avail,
                        )
                        is_light_occ = eval_res["status"] == "light_occupied"
                    if is_occupied:
                        self.idle_tracker.pop(key, None)
                        g["idleSince"] = None
                        if _is_gpu_stalling_now(
                            is_excluded=False,
                            is_occupied=True,
                            is_light_occ=is_light_occ,
                            pmon_available=pmon_avail,
                            pmon_sm=pmon_sm,
                            pmon_mem=pmon_mem,
                            sm_invalid=sm_invalid,
                            dram_invalid=dram_invalid,
                            raw_util=raw_util,
                            idle_util_threshold=eff_idle_util,
                        ):
                            self.stall_tracker.setdefault(key, (now, now_mono))
                        else:
                            self.stall_tracker.pop(key, None)
                    else:
                        self.stall_tracker.pop(key, None)
                        if mem_used_f is not None:
                            idle_entry = self.idle_tracker.setdefault(key, (now, now_mono))
                            g["idleSince"] = idle_entry[0]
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
        self._persist_health_report(node_id, rep_copy)
        if self.event_bus:
            self.event_bus.emit("health:update", {"nodeId": node_id, "report": rep_copy})

    _UNSET: Any = object()

    def update_slurm_node_state(
        self,
        node_id: str,
        *,
        slurm_state: Sequence[str] | None = None,
        features: Sequence[str] | None = None,
        drained_gpus: Sequence[Mapping[str, Any]] | None = None,
        gpu_owners: Mapping[str, Mapping[str, Any]] | None = None,
        gpus_total: int | None = None,
        slurm_zone: Any = _UNSET,
        gpu_types: Mapping[str, Any] | None = None,
        cpus_total: int | None = None,
        cpus_alloc: int | None = None,
        mem_total_mib: int | None = None,
        mem_free_mib: int | None = None,
        slurm_reason: str | None = None,
    ) -> None:
        with self._lock:
            rt = self.runtime.get(node_id)
            node = self.nodes.get(node_id)
            if rt is None or node is None:
                return
            if slurm_state is not None:
                rt["slurmState"] = [str(s) for s in slurm_state]
            if slurm_zone is not self._UNSET:
                clean_zone = str(slurm_zone or "").strip().rstrip("*").lower()
                if _SLURM_ZONE_RE.fullmatch(clean_zone):
                    rt["slurmZone"] = clean_zone
                    node["zone"] = clean_zone
                else:
                    # Slurm node no longer carries a valid zone-* partition/feature: fall back to static baseZone
                    rt["slurmZone"] = None
                    node["zone"] = str(rt.get("baseZone") or "")
            if features is not None:
                rt["slurmFeatures"] = [str(f) for f in features]
                base = list(rt.get("baseFeatures") or [])
                if rt.get("slurmZone"):
                    base = [f for f in base if not str(f).lower().startswith("zone-")]
                node["features"] = list(dict.fromkeys([*base, *rt["slurmFeatures"]]))
            elif slurm_zone is not self._UNSET:
                base = list(rt.get("baseFeatures") or [])
                if rt.get("slurmZone"):
                    base = [f for f in base if not str(f).lower().startswith("zone-")]
                node["features"] = list(dict.fromkeys([*base, *(rt.get("slurmFeatures") or [])]))
            if drained_gpus is not None:
                rt["drainedGpus"] = [dict(d) for d in drained_gpus]
            if gpu_owners is not None:
                rt["gpuOwners"] = {str(k): dict(v) for k, v in gpu_owners.items()}
            if gpus_total is not None and not isinstance(gpus_total, bool):
                rt["slurmGpusTotal"] = int(gpus_total)
            if gpu_types is not None:
                clean_gpu_types: dict[str, int] = {}
                for k, v in gpu_types.items():
                    key = str(k or "").strip()
                    if not key or isinstance(v, bool):
                        continue
                    try:
                        cnt = int(v)
                    except (TypeError, ValueError):
                        continue
                    if cnt >= 0:
                        clean_gpu_types[key] = cnt
                rt["slurmGpuTypes"] = clean_gpu_types
                node["slurmGpuTypes"] = dict(clean_gpu_types)
            if cpus_total is not None and not isinstance(cpus_total, bool):
                rt["slurmCpusTotal"] = int(cpus_total)
            if cpus_alloc is not None and not isinstance(cpus_alloc, bool):
                rt["slurmCpusAlloc"] = int(cpus_alloc)
            if mem_total_mib is not None and not isinstance(mem_total_mib, bool):
                rt["slurmMemTotalMiB"] = int(mem_total_mib)
            if mem_free_mib is not None and not isinstance(mem_free_mib, bool):
                rt["slurmMemFreeMiB"] = int(mem_free_mib)
            if slurm_reason is not None:
                rt["slurmReason"] = str(slurm_reason).strip()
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
        cpu_pct = _safe_pct(cpu.get("usedCores"), cpu.get("cores")) if isinstance(cpu, Mapping) else None
        mem_pct = _safe_pct(cpu.get("memUsedBytes"), cpu.get("memTotalBytes")) if isinstance(cpu, Mapping) else None

        gpu_points: list[dict[str, Any]] = []
        for g in rt.get("gpus") or []:
            if g.get("excluded"):
                continue
            eff_util = _effective_gpu_compute_pct(g)
            gpu_mem_pct = _safe_pct(g.get("memUsedMiB"), g.get("memTotalMiB"))
            gpu_points.append(
                {
                    "index": g["index"],
                    "util": eff_util if eff_util is not None else 0,
                    "memPct": gpu_mem_pct if gpu_mem_pct is not None else 0,
                    "temp": parse_finite_float(g.get("tempC")),
                    "power": parse_finite_float(g.get("powerW")),
                }
            )
        point = {
            "ts": now,
            "cpuPct": cpu_pct,
            "memPct": mem_pct,
            "gpus": gpu_points,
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
                cpu_pct = _safe_pct(cpu.get("usedCores"), cpu.get("cores")) if isinstance(cpu, Mapping) else None
                mem_pct = _safe_pct(cpu.get("memUsedBytes"), cpu.get("memTotalBytes")) if isinstance(cpu, Mapping) else None
                active_gpus = [g for g in (rt.get("gpus") or []) if not g.get("excluded")]
                util_vals = [u for g in active_gpus if (u := _effective_gpu_compute_pct(g)) is not None]
                gpu_avg_util = round(sum(util_vals) / len(util_vals), 1) if util_vals else None
                mem_pct_vals = [
                    pct for g in active_gpus if (pct := _safe_pct(g.get("memUsedMiB"), g.get("memTotalMiB"))) is not None
                ]
                gpu_avg_mem = round(sum(mem_pct_vals) / len(mem_pct_vals), 1) if mem_pct_vals else None
                temps = [t for g in active_gpus if (t := parse_finite_float(g.get("tempC"))) is not None]
                gpu_max_temp = max(temps) if temps else None
                powers = [p for g in active_gpus if (p := parse_finite_float(g.get("powerW"))) is not None]
                gpu_total_power = round(sum(powers), 1) if powers else None
                gpus_json = json.dumps(
                    [
                        {
                            "index": g["index"],
                            "util": _effective_gpu_compute_pct(g),
                            "memPct": _safe_pct(g.get("memUsedMiB"), g.get("memTotalMiB")),
                            "temp": parse_finite_float(g.get("tempC")),
                            "power": parse_finite_float(g.get("powerW")),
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
                    "DELETE FROM events WHERE id < COALESCE((SELECT id FROM events ORDER BY id DESC LIMIT 1 OFFSET ?), 0)",
                    (_MAX_EVENTS_ROWS - 1,),
                )
                self._conn.execute("DELETE FROM job_meta WHERE submitted_at < ?", (cutoff_ts,))
                self._conn.execute(
                    """
                    DELETE FROM job_meta
                    WHERE submitted_at < COALESCE(
                        (SELECT submitted_at FROM job_meta ORDER BY submitted_at DESC LIMIT 1 OFFSET ?),
                        0
                    )
                    """,
                    (_MAX_JOB_META_ROWS - 1,),
                )
        return len(rows_to_write)

    def checkpoint_wal(self) -> None:
        with self._db_lock:
            if self._closed:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except sqlite3.Error:
                pass

    def set_monitor_thresholds(
        self,
        *,
        stall_threshold_ms: int | None = None,
        idle_util_threshold: float | None = None,
        idle_mem_mib_threshold: float | None = None,
    ) -> None:
        with self._lock:
            if stall_threshold_ms is not None:
                self.stall_threshold_ms = max(60_000, int(stall_threshold_ms))
            if idle_util_threshold is not None or idle_mem_mib_threshold is not None:
                self.set_idle_thresholds(
                    idle_util_threshold=idle_util_threshold,
                    idle_mem_mib_threshold=idle_mem_mib_threshold,
                )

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

    def get_node_runtime_map(self, *, now_ms: int | None = None) -> dict[str, dict[str, Any]]:
        """Lightweight per-node live GPU & ownership map keyed by both `id` and `slurmNode`."""
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for node_id, desc in self.nodes.items():
                rt = self.runtime.get(node_id)
                if rt is None:
                    continue
                self._redecorate_gpus_locked(node_id, now_ms=now_ms)
                gpus_clean: list[dict[str, Any]] = []
                for g in rt.get("gpus") or []:
                    g_copy = copy.deepcopy(g)
                    g_copy.pop("_syntheticExcluded", None)
                    gpus_clean.append(g_copy)
                slurm_node = str(desc.get("slurmNode") or "").strip() or node_id
                explicit_mapping = desc.get("physicalToSlurmIndex") or desc.get("physical_to_slurm_index") or {}
                raw_slurm_total = rt.get("slurmGpusTotal")
                slurm_gpus_total = (
                    int(raw_slurm_total)
                    if isinstance(raw_slurm_total, int) and not isinstance(raw_slurm_total, bool)
                    else None
                )
                entry = {
                    "id": node_id,
                    "slurmNode": slurm_node,
                    "gpus": gpus_clean,
                    "gpuOwners": copy.deepcopy(rt.get("gpuOwners") or {}),
                    "gpuUpdatedAt": int(rt.get("gpuUpdatedAt") or 0),
                    "pmonAvailable": bool(rt.get("pmonAvailable")),
                    "excludedGpus": list(desc.get("excludedGpus") or []),
                    "hasExplicitMapping": bool(explicit_mapping),
                    "slurmGpusTotal": slurm_gpus_total,
                }
                existing_by_id = out.get(node_id)
                if existing_by_id is None or (gpus_clean and not existing_by_id.get("gpus")):
                    out[node_id] = entry
                if slurm_node != node_id:
                    existing_by_slurm = out.get(slurm_node)
                    if existing_by_slurm is None or (gpus_clean and not existing_by_slurm.get("gpus")):
                        out[slurm_node] = entry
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
        project: str | None = None,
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
                "project": project if project is not None else existing.get("project"),
                "submittedAt": existing.get("submittedAt") or ts,
                "meta": {**(existing.get("meta") or {}), **(dict(meta) if meta else {})},
            }
            if not self._closed:
                with self._conn:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO job_meta
                          (job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json, project)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                            record["project"],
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
                SELECT job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json, project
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
            "project": row["project"],
            "submittedAt": int(row["submitted_at"]),
            "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
        }

    def list_job_meta(self, limit: int = 200) -> dict[str, dict[str, Any]]:
        with self._db_lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                """
                SELECT job_id, stdout, stderr, node, job_kind, user_name, workdir, submitted_at, meta_json, project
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
                "project": row["project"],
                "submittedAt": int(row["submitted_at"]),
                "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
            }
        return out

    get_all_job_meta = list_job_meta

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
                    "slurmGpusTotal": None,
                    "slurmGpuTypes": {},
                    "slurmCpusTotal": None,
                    "slurmCpusAlloc": None,
                    "slurmMemTotalMiB": None,
                    "slurmMemFreeMiB": None,
                    "slurmReason": "",
                    "drainedGpus": [],
                    "gpuOwners": {},
                    "gpuPreemption": {},
                    "pmonAvailable": False,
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
                        "slurmGpuTypes": dict(rt.get("slurmGpuTypes") or {}),
                        "slurmGpusTotal": rt.get("slurmGpusTotal"),
                        "slurmCpusTotal": rt.get("slurmCpusTotal"),
                        "slurmCpusAlloc": rt.get("slurmCpusAlloc"),
                        "slurmMemTotalMiB": rt.get("slurmMemTotalMiB"),
                        "slurmMemFreeMiB": rt.get("slurmMemFreeMiB"),
                        "slurmReason": str(rt.get("slurmReason") or ""),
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
            ext_threshold = self.external_threshold.to_dict()
            zone_labels = dict(self.zone_labels)

        return {
            "ts": snap_now,
            "nodes": nodes_out,
            "summary": summary,
            "monitoring": monitoring,
            "externalThreshold": ext_threshold,
            "zoneLabels": zone_labels,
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
            if len(g.get("processes") or []) > 0
            or (
                (g.get("idleSince") is None)
                and (eff_u := _effective_gpu_compute_pct(g)) is not None
                and eff_u >= 30.0
            )
        ]
        idle_gpus = [
            g for g in usable_gpus
            if g.get("idleSince") is not None and not g.get("drained")
        ]
        stalled_gpus = [g for g in usable_gpus if g.get("stalled")]
        drained_gpus = [g for g in usable_gpus if g.get("drained")]
        light_occupied_gpus = [g for g in usable_gpus if g.get("lightOccupied")]

        total_vram = 0
        used_vram = 0
        free_vram = 0
        total_power = 0.0
        total_power_limit = 0.0
        temps: list[float] = []
        for g in usable_gpus:
            t_v = parse_finite_float(g.get("memTotalMiB"))
            u_v = parse_finite_float(g.get("memUsedMiB"))
            f_v = parse_finite_float(g.get("memFreeMiB"))
            if t_v is not None and t_v > 0.0:
                total_vram += int(round(t_v))
            if u_v is not None:
                used_vram += max(0, int(round(u_v)))
            if f_v is not None:
                free_vram += max(0, int(round(f_v)))
            elif t_v is not None and t_v > 0.0 and u_v is not None:
                free_vram += max(0, int(round(t_v - max(0.0, u_v))))
            p_v = parse_finite_float(g.get("powerW"))
            if p_v is not None:
                total_power += p_v
            pl_v = parse_finite_float(g.get("powerLimitW"))
            if pl_v is not None:
                total_power_limit += pl_v
            tmp_v = parse_finite_float(g.get("tempC"))
            if tmp_v is not None:
                temps.append(tmp_v)
        max_temp = max(temps) if temps else None

        total_cores = sum(
            val for n in nodes if (val := parse_finite_float((n.get("cpu") or {}).get("cores"))) is not None
        )
        used_cores = sum(
            val for n in nodes if (val := parse_finite_float((n.get("cpu") or {}).get("usedCores"))) is not None
        )
        total_mem = sum(
            int(round(val)) for n in nodes if (val := parse_finite_float((n.get("cpu") or {}).get("memTotalBytes"))) is not None
        )
        used_mem = sum(
            int(round(val)) for n in nodes if (val := parse_finite_float((n.get("cpu") or {}).get("memUsedBytes"))) is not None
        )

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
            "lightOccupiedGpus": len(light_occupied_gpus),
            "usedVramMiB": used_vram,
            "totalVramMiB": total_vram,
            "freeVramMiB": free_vram,
            "totalPowerW": round(total_power),
            "totalPowerLimitW": round(total_power_limit),
            "maxTempC": max_temp,
            "usedCores": round(used_cores, 1),
            "totalCores": round(total_cores, 1),
            "usedMemBytes": used_mem,
            "totalMemBytes": total_mem,
            "hourlyCost": round(hourly_cost, 2),
        }
