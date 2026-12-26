import type { HistoryPoint } from "../types";

export const HISTORY_RANGES = ["15m", "30m", "1h", "6h", "24h", "7d"] as const;
export type HistoryRange = (typeof HISTORY_RANGES)[number];

export const RANGE_MS: Record<HistoryRange, number> = {
  "15m": 15 * 60_000,
  "30m": 30 * 60_000,
  "1h": 60 * 60_000,
  "6h": 6 * 3600_000,
  "24h": 24 * 3600_000,
  "7d": 7 * 86400_000,
};

export const RANGE_LABEL: Record<HistoryRange, string> = {
  "15m": "最近 15 分钟",
  "30m": "最近 30 分钟",
  "1h": "最近 1 小时",
  "6h": "最近 6 小时",
  "24h": "最近 24 小时",
  "7d": "最近 7 天",
};

/** Live-follow window. */
export const LIVE_WINDOW_MS = 15 * 60_000;

/**
 * Merge point lists by timestamp, keep them sorted, drop samples the backend replaced within
 * 800 ms (GPU + CPU arriving together), and trim to `windowMs` behind the newest sample.
 */
export function mergeHistory(base: HistoryPoint[], incoming: HistoryPoint[], windowMs: number): HistoryPoint[] {
  if (!incoming.length) return base;
  const byTs = new Map<number, HistoryPoint>();
  for (const p of base) byTs.set(p.ts, p);
  for (const p of incoming) byTs.set(p.ts, p);
  const sorted = [...byTs.values()].sort((a, b) => a.ts - b.ts);

  const deduped: HistoryPoint[] = [];
  for (let i = 0; i < sorted.length; i++) {
    const next = sorted[i + 1];
    if (next && next.ts - sorted[i].ts < 800) continue;
    deduped.push(sorted[i]);
  }

  const newest = deduped[deduped.length - 1]?.ts ?? 0;
  const cutoff = newest - windowMs;
  const firstKept = deduped.findIndex((p) => p.ts >= cutoff);
  return firstKept > 0 ? deduped.slice(firstKept) : deduped;
}

function avg(values: Array<number | null | undefined>): number | null {
  let sum = 0;
  let n = 0;
  for (const v of values) {
    if (v !== null && v !== undefined && Number.isFinite(v)) {
      sum += v;
      n += 1;
    }
  }
  return n ? Number((sum / n).toFixed(2)) : null;
}

/** Bucket-average down to at most `maxPoints` samples (keeps long windows light to render). */
export function downsample(points: HistoryPoint[], maxPoints: number): HistoryPoint[] {
  if (points.length <= maxPoints) return points;
  const size = Math.ceil(points.length / maxPoints);
  const out: HistoryPoint[] = [];
  for (let i = 0; i < points.length; i += size) {
    const chunk = points.slice(i, i + size);
    const indices = new Set<number>();
    for (const p of chunk) for (const g of p.gpus) indices.add(g.index);
    out.push({
      ts: chunk[chunk.length - 1].ts,
      cpuPct: avg(chunk.map((p) => p.cpuPct)),
      memPct: avg(chunk.map((p) => p.memPct)),
      gpus: [...indices].map((index) => {
        const rows = chunk.map((p) => p.gpus.find((g) => g.index === index));
        return {
          index,
          util: avg(rows.map((r) => r?.util)) ?? 0,
          memPct: avg(rows.map((r) => r?.memPct)) ?? 0,
          temp: avg(rows.map((r) => r?.temp)),
          power: avg(rows.map((r) => r?.power)),
        };
      }),
    });
  }
  return out;
}
