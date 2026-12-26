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

export function formatDuration(ms: number): string {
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
  if (!ts) return "-";
  return new Date(ts).toLocaleTimeString("zh-CN", { hour12: false });
}

/** Axis tick label: HH:mm within a day, MM-DD HH:mm for longer spans. */
export function formatTick(ts: number, spanMs: number): string {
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

export function isNodeStale(updatedAt: number, now: number, staleMs = 12000): boolean {
  return updatedAt > 0 && now - updatedAt > staleMs;
}
