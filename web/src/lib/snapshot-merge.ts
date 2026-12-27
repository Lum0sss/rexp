import type { ClusterSummary, GpuMetric, MonitorSnapshot, NodeSnapshot } from "../types";

/**
 * Snapshot merge for the shell (GET refreshes + SSE frames).
 *
 * 1. Never roll back in time: a slow GET or a stale SSE frame that lands after a fresher one is dropped.
 * 2. Keep the last GPU readings across a transient empty poll. The hub stores whatever the GPU
 *    collector returned, so one empty nvidia-smi answer (`gpus: []`) without a channel error would
 *    blank every matrix to "等待 GPU 遥测数据接入…" until the next poll. A node keeps its previous
 *    non-empty `gpus` when the new frame has none, the node is not `noGpu`, and the GPU channel
 *    reports no explicit error. `gpuUpdatedAt` stays at the last real reading, so a collector that
 *    keeps answering empty turns into "GPU 读数过期" (node-state `GPU_STALE_MS`) instead of
 *    showing old numbers as current. The hub's `summary` is corrected by the same carried cards.
 */
export function mergeSnapshot(prev: MonitorSnapshot | null, next: MonitorSnapshot): MonitorSnapshot {
  if (!prev) return next;
  if (Number.isFinite(prev.ts) && Number.isFinite(next.ts) && next.ts < prev.ts) return prev;
  return carryGpuReadings(prev, next);
}

/** The GPU channel says why there are no readings: show that instead of old numbers. */
export function gpuChannelFailed(node: Pick<NodeSnapshot, "channels">): boolean {
  const ch = node.channels?.gpu;
  return Boolean(ch && (ch.error || ch.state === "error" || ch.state === "nvml-error"));
}

export function carryGpuReadings(prev: MonitorSnapshot, next: MonitorSnapshot): MonitorSnapshot {
  const before = new Map<string, NodeSnapshot>();
  for (const n of prev.nodes ?? []) {
    if (!n.noGpu && (n.gpus?.length ?? 0) > 0) before.set(n.id, n);
  }
  if (before.size === 0 || !Array.isArray(next.nodes)) return next;

  const carried: GpuMetric[] = [];
  const nodes = next.nodes.map((n) => {
    if (n.noGpu || (n.gpus?.length ?? 0) > 0 || gpuChannelFailed(n)) return n;
    const old = before.get(n.id);
    if (!old) return n;
    carried.push(...old.gpus);
    // First carry: the previous frame held the last real reading, so its `ts` stands in for a
    // missing `gpuUpdatedAt`. Later carries already have it set.
    const stamp = typeof old.gpuUpdatedAt === "number" && old.gpuUpdatedAt > 0 ? old.gpuUpdatedAt : prev.ts;
    return { ...n, gpus: old.gpus, gpuUpdatedAt: stamp };
  });
  if (carried.length === 0) return next;
  return { ...next, nodes, summary: next.summary ? addGpusToSummary(next.summary, carried) : next.summary };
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
    const util = finite(g.util);
    if ((util !== null && util >= 30) || (g.processes?.length ?? 0) > 0) s.activeGpus += 1;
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
