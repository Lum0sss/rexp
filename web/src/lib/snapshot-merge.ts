import type { ClusterSummary, GpuMetric, MonitorSnapshot, NodeSnapshot } from "../types";
import { isGpuBusy } from "./fleet";

/**
 * Snapshot merge for the shell (GET refreshes + SSE frames).
 *
 * 1. Never roll back in time: a slow GET or a stale SSE frame that lands after a fresher one is
 *    dropped, and so is a frame whose `ts` is not a finite number while the current one's is.
 * 2. Keep the last GPU readings across a transient empty poll. The hub stores whatever the GPU
 *    collector returned, so one empty nvidia-smi answer (`gpus: []`) without a channel error would
 *    blank every matrix to "等待 GPU 遥测数据接入…" until the next poll. A node keeps its previous
 *    non-empty `gpus` when it is still `running`, the new frame has none, the node is not `noGpu`
 *    and the GPU channel reports no explicit error (`reconnecting` is not an error). Nodes that
 *    left the new frame stay gone. `gpuUpdatedAt` stays at the last real reading, so a collector
 *    that keeps answering empty turns into "GPU 读数过期" (node-state `GPU_STALE_MS`) instead of
 *    showing old numbers as current. The hub's `summary` (GPU counters and `onlineNodes`) is
 *    corrected by the same carried cards, with the hub's own rules.
 */
export function mergeSnapshot(prev: MonitorSnapshot | null, next: MonitorSnapshot): MonitorSnapshot {
  if (!prev) return next;
  if (Number.isFinite(prev.ts) && (!Number.isFinite(next.ts) || next.ts < prev.ts)) return prev;
  const carried = carryGpuReadings(prev, next);
  return reuseSnapshotStructure(prev, carried);
}

/** Structural equality for JSON-compatible telemetry objects (primitives, arrays, plain objects). */
function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (!deepEqual(a[i], b[i])) return false;
    }
    return true;
  }
  if (Array.isArray(b)) return false;
  const recA = a as Record<string, unknown>;
  const recB = b as Record<string, unknown>;
  const keysA = Object.keys(recA);
  const keysB = Object.keys(recB);
  if (keysA.length !== keysB.length) return false;
  for (let i = 0; i < keysA.length; i += 1) {
    const k = keysA[i];
    if (!Object.prototype.hasOwnProperty.call(recB, k)) return false;
    if (!deepEqual(recA[k], recB[k])) return false;
  }
  return true;
}

/**
 * Reuse unchanged node references (and unchanged GPU / CPU / health subtrees when only heartbeat
 * timestamps advanced) so `React.memo` on `NodeCard`, `NodeRow`, and `FleetSummary` skips
 * re-rendering unchanged cards across 1.5s SSE frames without losing fresh staleness timestamps.
 */
function reuseNodeStructure(prev: NodeSnapshot, next: NodeSnapshot): NodeSnapshot {
  if (prev === next || deepEqual(prev, next)) return prev;
  let reused = false;
  let gpus = next.gpus;
  if (Array.isArray(prev.gpus) && Array.isArray(next.gpus) && prev.gpus.length > 0 && deepEqual(prev.gpus, next.gpus)) {
    gpus = prev.gpus;
    reused = true;
  }
  let cpu = next.cpu;
  if (prev.cpu !== null && prev.cpu !== undefined && deepEqual(prev.cpu, next.cpu)) {
    cpu = prev.cpu;
    reused = true;
  }
  let health = next.health;
  if (prev.health !== null && prev.health !== undefined && deepEqual(prev.health, next.health)) {
    health = prev.health;
    reused = true;
  }
  if (!reused) return next;
  return { ...next, gpus, cpu, health };
}

export function reuseSnapshotStructure(prev: MonitorSnapshot, next: MonitorSnapshot): MonitorSnapshot {
  if (prev === next) return prev;
  const prevNodes = Array.isArray(prev.nodes) ? prev.nodes : [];
  const nextNodes = Array.isArray(next.nodes) ? next.nodes : [];
  const prevById = new Map<string, NodeSnapshot>();
  for (const n of prevNodes) prevById.set(n.id, n);

  let nodesChangedRef = false;
  let allSameAsPrev = nextNodes.length === prevNodes.length;
  const mergedNodes = nextNodes.map((n, idx) => {
    const old = prevById.get(n.id);
    const out = old ? reuseNodeStructure(old, n) : n;
    if (out !== n) nodesChangedRef = true;
    if (allSameAsPrev && out !== prevNodes[idx]) allSameAsPrev = false;
    return out;
  });

  const nodes = allSameAsPrev ? prevNodes : nodesChangedRef ? mergedNodes : next.nodes;
  const summary =
    prev.summary && next.summary && deepEqual(prev.summary, next.summary) ? prev.summary : next.summary;
  const monitoring =
    prev.monitoring && next.monitoring && deepEqual(prev.monitoring, next.monitoring) ? prev.monitoring : next.monitoring;
  const zoneLabels =
    prev.zoneLabels && next.zoneLabels && deepEqual(prev.zoneLabels, next.zoneLabels) ? prev.zoneLabels : next.zoneLabels;
  const externalThreshold =
    prev.externalThreshold && next.externalThreshold && deepEqual(prev.externalThreshold, next.externalThreshold)
      ? prev.externalThreshold
      : next.externalThreshold;

  if (
    nodes === next.nodes &&
    summary === next.summary &&
    monitoring === next.monitoring &&
    zoneLabels === next.zoneLabels &&
    externalThreshold === next.externalThreshold
  ) {
    return next;
  }

  const out: MonitorSnapshot = { ...next, nodes, summary };
  if (monitoring !== undefined) out.monitoring = monitoring;
  if (zoneLabels !== undefined) out.zoneLabels = zoneLabels;
  if (externalThreshold !== undefined) out.externalThreshold = externalThreshold;
  return out;
}

/** The GPU channel says why there are no readings: show that instead of old numbers. */
export function gpuChannelFailed(node: Pick<NodeSnapshot, "channels">): boolean {
  const ch = node.channels?.gpu;
  return Boolean(ch && (ch.error || ch.state === "error" || ch.state === "nvml-error"));
}

/** The hub's `compute_summary` online rule: running, and any connected channel, GPU reading or CPU reading. */
function countsOnline(n: Pick<NodeSnapshot, "status" | "channels" | "gpus" | "cpu">): boolean {
  if (n.status !== "running") return false;
  const connected = Object.values(n.channels ?? {}).some((ch) => ch?.state === "connected");
  return connected || (n.gpus?.length ?? 0) > 0 || (n.cpu !== null && n.cpu !== undefined);
}

const finitePositive = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null);

export function carryGpuReadings(prev: MonitorSnapshot, next: MonitorSnapshot): MonitorSnapshot {
  const before = new Map<string, NodeSnapshot>();
  for (const n of prev.nodes ?? []) {
    if (!n.noGpu && (n.gpus?.length ?? 0) > 0) before.set(n.id, n);
  }
  if (before.size === 0 || !Array.isArray(next.nodes)) return next;

  const carried: GpuMetric[] = [];
  let newlyOnline = 0;
  const nodes = next.nodes.map((n) => {
    // A stopped / released instance has no GPUs to show; neither does a node that says why.
    if (n.status !== "running" || n.noGpu || (n.gpus?.length ?? 0) > 0 || gpuChannelFailed(n)) return n;
    const old = before.get(n.id);
    if (!old) return n;
    // First carry: the previous frame held the last real reading, so its `ts` (else that node's
    // `updatedAt`) stands in for a missing / malformed `gpuUpdatedAt`. Later carries already have
    // it set. Never the new frame's stamp: that would present old numbers as current.
    const stamp = finitePositive(old.gpuUpdatedAt) ?? finitePositive(prev.ts) ?? finitePositive(old.updatedAt);
    const out: NodeSnapshot = { ...n, gpus: old.gpus };
    if (stamp !== null) out.gpuUpdatedAt = stamp;
    else delete out.gpuUpdatedAt;
    // The hub did not count this node online (no connected channel, no GPUs, no CPU reading);
    // with the carried GPUs the same rule now does.
    if (!countsOnline(n) && countsOnline(out)) newlyOnline += 1;
    carried.push(...old.gpus);
    return out;
  });
  if (carried.length === 0) return next;
  let summary = next.summary ? addGpusToSummary(next.summary, carried) : next.summary;
  if (summary && newlyOnline > 0 && typeof summary.onlineNodes === "number" && Number.isFinite(summary.onlineNodes)) {
    const total = typeof summary.totalNodes === "number" && Number.isFinite(summary.totalNodes) ? summary.totalNodes : Infinity;
    summary = { ...summary, onlineNodes: Math.min(total, summary.onlineNodes + newlyOnline) };
  }
  return { ...next, nodes, summary };
}

const finite = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Same per-card rules as the hub's `TelemetryStore.compute_summary`. */
function isFaultMasked(g: GpuMetric): boolean {
  if (g.excluded) return true;
  return Boolean(g.drained && String(g.drainReason ?? "").trim().toLowerCase().startsWith("hardware_fault:"));
}

export function addGpusToSummary(summary: ClusterSummary, gpus: readonly GpuMetric[]): ClusterSummary {
  const s: ClusterSummary = { ...summary };
  let excluded = 0;
  let stalled = 0;
  let drained = 0;
  let light = 0;
  let free = 0;
  for (const g of gpus) {
    if (isFaultMasked(g)) {
      excluded += 1;
      continue;
    }
    s.totalGpus += 1;
    // pmon-aware: an idle card whose driver reports device util 100 % is not active.
    if (isGpuBusy(g)) s.activeGpus += 1;
    if (g.idleSince !== null && g.idleSince !== undefined && !g.drained) s.idleGpus += 1;
    if (g.stalled) stalled += 1;
    if (g.drained) drained += 1;
    if (g.lightOccupied) light += 1;
    const total = finite(g.memTotalMiB);
    const used = finite(g.memUsedMiB);
    const freeMiB = finite(g.memFreeMiB);
    if (total !== null && total > 0) s.totalVramMiB += Math.round(total);
    if (used !== null) s.usedVramMiB += Math.max(0, Math.round(used));
    if (freeMiB !== null) free += Math.max(0, Math.round(freeMiB));
    else if (total !== null && total > 0 && used !== null) free += Math.max(0, Math.round(total - Math.max(0, used)));
    const power = finite(g.powerW);
    if (power !== null) s.totalPowerW += power;
    const limit = finite(g.powerLimitW);
    if (limit !== null) s.totalPowerLimitW += limit;
    const temp = finite(g.tempC);
    if (temp !== null) s.maxTempC = s.maxTempC === null || s.maxTempC === undefined ? temp : Math.max(s.maxTempC, temp);
  }
  // The hub reports whole watts.
  s.totalPowerW = Math.round(s.totalPowerW);
  s.totalPowerLimitW = Math.round(s.totalPowerLimitW);
  // Optional counters: only touched when the hub reports them (older hubs omit them).
  if (s.excludedGpus !== undefined) s.excludedGpus += excluded;
  if (s.stalledGpus !== undefined) s.stalledGpus += stalled;
  if (s.drainedGpus !== undefined) s.drainedGpus += drained;
  if (s.lightOccupiedGpus !== undefined) s.lightOccupiedGpus += light;
  if (s.freeVramMiB !== undefined) s.freeVramMiB += free;
  return s;
}
