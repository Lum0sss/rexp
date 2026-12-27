// Pure model of the Zone shared folder report (`GET /api/plugins/zones/storage`): normalisation of
// the Hub payload, health wording, the offline-loading env line and node → Zone matching. No DOM,
// no fetch — unit-tested under web/test/zone-storage.test.ts.

import type {
  NodeSnapshot,
  ZoneDiskUsage,
  ZoneStorageConfig,
  ZoneStorageDirEntry,
  ZoneStorageEntry,
  ZoneStorageResponse,
} from "../types";
import { zoneDisplayTier, ZONES, type ZoneLabels } from "./fleet";

export const DEFAULT_ZONE_MOUNT_PATH = "/mnt/zone-shared";

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function str(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : typeof v === "number" && Number.isFinite(v) ? String(v) : fallback;
}

function num(v: unknown, fallback = 0): number {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fallback;
}

function normalizeEntry(raw: unknown): ZoneStorageDirEntry | null {
  if (typeof raw === "string") return raw && !raw.includes("/") ? { name: raw, kind: "other" } : null;
  if (!isObj(raw)) return null;
  const name = str(raw.name).trim();
  if (!name || name.includes("/")) return null;
  return { name, kind: str(raw.kind, "other") || "other" };
}

/** `df` numbers; null unless the total is a positive byte count. */
function normalizeDiskUsage(raw: unknown): ZoneDiskUsage | null {
  if (!isObj(raw)) return null;
  const total = num(raw.totalBytes, 0);
  if (!(total > 0)) return null;
  const used = Math.max(0, num(raw.usedBytes, 0));
  const avail = Math.max(0, num(raw.availBytes, Math.max(0, total - used)));
  return { totalBytes: total, usedBytes: used, availBytes: avail };
}

function normalizeConfig(raw: unknown, mountPath: string): ZoneStorageConfig | null {
  if (!isObj(raw)) return null;
  return {
    mountPath: str(raw.mountPath).trim() || mountPath,
    probeNode: str(raw.probeNode).trim() || null,
    note: str(raw.note).trim(),
    custom: raw.custom === true,
  };
}

function normalizeZone(raw: unknown, defaultMount: string): ZoneStorageEntry | null {
  if (!isObj(raw)) return null;
  const zone = str(raw.zone).trim();
  if (!zone) return null;
  const mountPath = str(raw.mountPath).trim() || defaultMount;
  const envHints: Record<string, string> = {};
  if (isObj(raw.envHints)) {
    for (const [k, v] of Object.entries(raw.envHints)) {
      if (typeof v === "string" || typeof v === "number") envHints[k] = String(v);
    }
  }
  const entries = (Array.isArray(raw.entries) ? raw.entries : []).map(normalizeEntry).filter((e): e is ZoneStorageDirEntry => e !== null);
  const healthRaw = str(raw.health).trim();
  return {
    zone,
    label: str(raw.label).trim() || zone,
    mountPath,
    autoMounted: raw.autoMounted !== false,
    hfOffline: raw.hfOffline !== false,
    envHints,
    nodes: (Array.isArray(raw.nodes) ? raw.nodes : []).map((n) => str(n)).filter(Boolean),
    probeNode: str(raw.probeNode) || null,
    probeMode: str(raw.probeMode, "local") || "local",
    mountCheckMethod: str(raw.mountCheckMethod),
    exists: raw.exists === true,
    mounted: raw.mounted === true,
    health: healthRaw || (raw.mounted === true ? "healthy" : "unmounted"),
    subpath: str(raw.subpath).trim().replace(/^\/+|\/+$/g, ""),
    entries,
    entryCount: Math.max(entries.length, Math.round(num(raw.entryCount, entries.length))),
    diskUsage: normalizeDiskUsage(raw.diskUsage),
    config: normalizeConfig(raw.config, mountPath),
    truncated: raw.truncated === true,
    checkedAt: num(raw.checkedAt),
    cached: raw.cached === true,
    error: str(raw.error),
  };
}

/** Tolerant reader: missing fields get safe defaults; `{ data }` / `{ details }` envelopes unwrap. */
export function normalizeZoneStorage(raw: unknown): ZoneStorageResponse {
  let body: unknown = raw;
  if (isObj(body) && !Array.isArray(body.zones)) {
    if (isObj(body.data)) body = body.data;
    else if (isObj(body.details)) body = body.details;
  }
  const obj: Record<string, unknown> = isObj(body) ? body : {};
  const defaultMountPath = str(obj.defaultMountPath).trim() || DEFAULT_ZONE_MOUNT_PATH;
  const zones = (Array.isArray(obj.zones) ? obj.zones : [])
    .map((z) => normalizeZone(z, defaultMountPath))
    .filter((z): z is ZoneStorageEntry => z !== null);
  const single = normalizeZone(obj.zone, defaultMountPath);
  if (single && !zones.some((z) => z.zone === single.zone)) zones.push(single);
  const out: ZoneStorageResponse = {
    zones,
    defaultMountPath,
    hfOfflineRecommended: obj.hfOfflineRecommended !== false,
    checkedAt: num(obj.checkedAt),
  };
  if (single) out.zone = single;
  if (isObj(obj.filter) && str(obj.filter.zone)) {
    const filter: { zone: string; subpath?: string } = { zone: str(obj.filter.zone) };
    if (str(obj.filter.subpath)) filter.subpath = str(obj.filter.subpath);
    out.filter = filter;
  }
  return out;
}

/** An empty report (e.g. the Hub answered `ZONE_NOT_FOUND`). */
export function emptyZoneStorage(): ZoneStorageResponse {
  return { zones: [], defaultMountPath: DEFAULT_ZONE_MOUNT_PATH, hfOfflineRecommended: true, checkedAt: 0 };
}

export type ZoneHealthTone = "ok" | "neutral" | "warn" | "crit";

/** Badge wording for a Zone folder's health (colour is never the only cue: label + title). */
export function zoneHealthMeta(health: string): { label: string; tone: ZoneHealthTone; title: string } {
  switch (health) {
    case "healthy":
      return { label: "已挂载", tone: "ok", title: "共享目录是独立挂载点，作业可直接离线读取" };
    case "directory_only":
      return { label: "本地目录", tone: "neutral", title: "目录存在但不是独立挂载点（单机 Hub / 本地磁盘），仅该节点可见" };
    case "error":
      return { label: "探测失败", tone: "crit", title: "Hub 无法探测该目录（见错误信息）" };
    case "no_probe_node":
      return { label: "无探测节点", tone: "warn", title: "该 Zone 没有 Hub 可以探测的节点：请在共享存储页为它指定探测节点" };
    case "unmounted":
    default:
      return { label: "未挂载", tone: "warn", title: "探测节点上不存在该共享目录：请先挂载，作业才能离线加载" };
  }
}

/** POSIX shell quoting: bare when safe, otherwise single-quoted. */
export function shellQuote(value: string): string {
  if (value !== "" && /^[A-Za-z0-9_@%+=:,./-]+$/.test(value)) return value;
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

const ENV_ORDER = ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"];
const ENV_KEY_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

/**
 * `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR=/mnt/zone-shared` — the env prefix a
 * job uses to load models / datasets from the Zone folder instead of downloading at runtime.
 * Built from the Hub's `envHints`; an older payload without hints falls back to the mount path.
 */
export function offlineEnvLine(entry: Pick<ZoneStorageEntry, "envHints" | "mountPath" | "hfOffline">): string {
  return offlineEnvPairs(entry)
    .map(([k, v]) => `${k}=${shellQuote(v)}`)
    .join(" ");
}

/** The same variables as ordered `[name, value]` pairs (HF flags first), unquoted. */
export function offlineEnvPairs(entry: Pick<ZoneStorageEntry, "envHints" | "mountPath" | "hfOffline">): Array<[string, string]> {
  const hints: Record<string, string> = { ...entry.envHints };
  if (Object.keys(hints).length === 0) {
    const flag = entry.hfOffline ? "1" : "0";
    hints.HF_HUB_OFFLINE = flag;
    hints.TRANSFORMERS_OFFLINE = flag;
    hints.REXP_ZONE_SHARED_DIR = entry.mountPath;
  }
  return Object.keys(hints)
    .filter((k) => ENV_KEY_RE.test(k))
    .sort((a, b) => {
      const ia = ENV_ORDER.indexOf(a);
      const ib = ENV_ORDER.indexOf(b);
      if (ia !== ib) return (ia < 0 ? ENV_ORDER.length : ia) - (ib < 0 ? ENV_ORDER.length : ib);
      return a.localeCompare(b);
    })
    .map((k): [string, string] => [k, hints[k]]);
}

/** `/mnt/zone-shared` + `Qwen2.5-7B` → `/mnt/zone-shared/Qwen2.5-7B`. */
export function entryPath(mountPath: string, name: string): string {
  const base = mountPath.replace(/\/+$/, "");
  return `${base || ""}/${name.replace(/^\/+/, "")}`;
}

const ZONE_ORDER = new Map<string, number>(ZONES.map((z, i) => [z.id, i]));

/**
 * Display label: the Hub's own label unless it is just the id (`zone-a` → `Zone A`). A deployment
 * zone name from `snapshot.zoneLabels` is appended to the generic label (`Zone B（<name>）`).
 */
export function zoneStorageLabel(entry: Pick<ZoneStorageEntry, "zone" | "label">, zoneLabels?: ZoneLabels | null): string {
  if (entry.label && entry.label !== entry.zone) return entry.label;
  const base = ZONES.find((z) => z.id === entry.zone)?.label ?? entry.zone;
  // Only a configured name is appended here: the storage strip never showed the built-in tiers.
  const custom = zoneLabels ? zoneDisplayTier(entry.zone, zoneLabels) : "";
  const builtin = ZONES.find((z) => z.id === entry.zone)?.tier ?? "";
  return custom && custom !== builtin ? `${base}（${custom}）` : base;
}

/** Known Zones in fleet order (A, B, C, cloud), then any configured extra ids alphabetically. */
export function sortZoneStorage(zones: ReadonlyArray<ZoneStorageEntry>): ZoneStorageEntry[] {
  return [...zones].sort((a, b) => {
    const ia = ZONE_ORDER.get(a.zone) ?? ZONE_ORDER.size;
    const ib = ZONE_ORDER.get(b.zone) ?? ZONE_ORDER.size;
    return ia !== ib ? ia - ib : a.zone.localeCompare(b.zone);
  });
}

/** The Zone folder serving `node`: listed by the Hub for that node, else its zone id / zone-* tag. */
export function zoneStorageForNode(
  resp: Pick<ZoneStorageResponse, "zones"> | null | undefined,
  node: Pick<NodeSnapshot, "id"> & { zone?: string | null; features?: ReadonlyArray<string> | null }
): ZoneStorageEntry | null {
  if (!resp) return null;
  const byNode = resp.zones.find((z) => z.nodes.includes(node.id));
  if (byNode) return byNode;
  const zoneId = String(node.zone ?? "").trim() || (node.features ?? []).find((f) => f.startsWith("zone-")) || "";
  if (!zoneId) return null;
  return resp.zones.find((z) => z.zone === zoneId) ?? resp.zones.find((z) => z.zone.toLowerCase() === zoneId.toLowerCase()) ?? null;
}

/** First `limit` entries plus how many more the folder holds (listed or beyond `maxEntries`). */
export function visibleEntries(
  entry: Pick<ZoneStorageEntry, "entries" | "entryCount" | "truncated">,
  limit: number
): { shown: ZoneStorageDirEntry[]; more: number } {
  const shown = entry.entries.slice(0, Math.max(0, limit));
  const total = Math.max(entry.entries.length, entry.entryCount);
  return { shown, more: Math.max(0, total - shown.length) };
}
