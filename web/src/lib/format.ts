export function formatMiB(mib: number, decimals = 1): string {
  if (!Number.isFinite(mib)) return "0";
  const gib = mib / 1024;
  return gib >= 100 ? gib.toFixed(0) : gib.toFixed(decimals);
}

export function formatBytesGiB(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0";
  const gib = bytes / 2 ** 30;
  return gib >= 100 ? gib.toFixed(0) : gib.toFixed(1);
}

/** Adaptive binary byte size: B / KiB (< 1 MiB) / MiB (< 1 GiB) / GiB (>= 1 GiB). */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const KiB = 1024;
  const MiB = 1024 ** 2;
  const GiB = 1024 ** 3;
  if (bytes < KiB) return `${Math.round(bytes)} B`;
  if (bytes < MiB) {
    const kib = bytes / KiB;
    return `${kib >= 10 ? Math.round(kib) : kib.toFixed(1)} KiB`;
  }
  if (bytes < GiB) {
    const mib = bytes / MiB;
    return `${mib >= 10 ? Math.round(mib) : mib.toFixed(1)} MiB`;
  }
  const gib = bytes / GiB;
  return `${gib >= 100 ? gib.toFixed(0) : gib.toFixed(1)} GiB`;
}

/** "1h 5m"; non-finite input (NaN / ±Infinity from a missing timestamp) renders as "-". */
export function formatDuration(ms: number): string {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "-";
  if (ms < 0) return "0s";
  const sec = Math.floor(ms / 1000);
  if (sec < 60) return `${sec}s`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m`;
  const hr = Math.floor(min / 60);
  const remMin = min % 60;
  if (hr < 24) return remMin ? `${hr}h ${remMin}m` : `${hr}h`;
  const days = Math.floor(hr / 24);
  return `${days}d ${hr % 24}h`;
}

export function formatTime(ts: number): string {
  if (!ts || !Number.isFinite(ts)) return "-";
  return new Date(ts).toLocaleTimeString("zh-CN", { hour12: false });
}

/** Axis tick label: HH:mm within a day, MM-DD HH:mm for longer spans ("" for a non-finite stamp). */
export function formatTick(ts: number, spanMs: number): string {
  if (!Number.isFinite(ts)) return "";
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  if (spanMs <= 36 * 3600_000) return `${hh}:${mm}`;
  const mo = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  return `${mo}-${dd} ${hh}:${mm}`;
}

/** Full timestamp for tooltips: HH:mm:ss within a day, MM-DD HH:mm otherwise. */
export function formatStamp(ts: number, spanMs: number): string {
  if (spanMs <= 36 * 3600_000) return formatTime(ts);
  return formatTick(ts, spanMs);
}

/** Relative age, e.g. "8s 前". */
export function formatAgo(ms: number): string {
  if (!Number.isFinite(ms)) return "-";
  return `${formatDuration(Math.max(0, ms))} 前`;
}

export function formatInt(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "-";
  return Math.round(n).toLocaleString("en-US");
}

/** Power with an adaptive unit: "462 W" / "2.32 kW". */
export function formatWatts(w: number | null | undefined): string {
  if (w === null || w === undefined || !Number.isFinite(w)) return "-";
  if (Math.abs(w) < 1000) return `${Math.round(w)} W`;
  return `${(w / 1000).toFixed(w >= 10_000 ? 1 : 2)} kW`;
}

export function percentOf(used: number | null | undefined, total: number | null | undefined): number {
  if (!used || !total || !Number.isFinite(used) || !Number.isFinite(total) || total <= 0) return 0;
  return Math.max(0, Math.min(100, (used / total) * 100));
}

export function utilTone(pct: number): "high" | "mid" | "low" {
  if (pct >= 75) return "high";
  if (pct >= 25) return "mid";
  return "low";
}

export type TempLevel = "na" | "normal" | "warm" | "hot";

/** Core temperature thresholds: ≥70 °C warm, ≥82 °C hot (throttling territory). */
export const TEMP_WARM_C = 70;
export const TEMP_HOT_C = 82;

export function tempLevel(tempC: number | null | undefined): TempLevel {
  if (tempC === null || tempC === undefined || !Number.isFinite(tempC)) return "na";
  if (tempC >= TEMP_HOT_C) return "hot";
  if (tempC >= TEMP_WARM_C) return "warm";
  return "normal";
}

export function tempClass(tempC: number | null): string {
  const level = tempLevel(tempC);
  if (level === "na") return "text-ink-4";
  if (level === "hot") return "text-crit font-semibold";
  if (level === "warm") return "text-warn";
  return "text-ink-2";
}

/**
 * `now` must be on the SERVER clock (see `serverNow`): every `updatedAt` / `idleSince` is a hub
 * timestamp, and a browser clock a minute off would otherwise flag every node stale (or none).
 */
export function isNodeStale(updatedAt: number, now: number, staleMs = 12000): boolean {
  return Number.isFinite(updatedAt) && Number.isFinite(now) && updatedAt > 0 && now - updatedAt > staleMs;
}

/**
 * Browser time mapped onto the hub clock. `offsetMs` = `snapshot.ts − Date.now()` measured when a
 * snapshot arrived; a non-finite offset (no snapshot yet) falls back to the browser clock.
 */
export function serverNow(offsetMs: number | null | undefined, browserNow: number = Date.now()): number {
  return browserNow + (typeof offsetMs === "number" && Number.isFinite(offsetMs) ? offsetMs : 0);
}
