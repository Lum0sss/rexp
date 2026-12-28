// Shared fleet vocabulary: zones, hardware capability tags and the per-GPU scheduling role.
// One source of truth for the dashboard matrix, hover peek, node drawer and the jobs picker,
// so every surface classifies a card (idle / Slurm job / rogue / light-occupied / zombie /
// excluded / fault) the same way the backend does (rexp/hub/kernel/store.py +
// schedulers/drain_guard.py + contracts.evaluate_external_gpu_threshold).
import type { GpuMetric, NodeSnapshot, ZoneId } from "../types";

// ─────────────────────────────────────────────────────────────────────────────
// Zones
// ─────────────────────────────────────────────────────────────────────────────

export interface ZoneMeta {
  id: ZoneId;
  label: string;
  tier: string;
  title: string;
  /** Only offered as a Monitor filter once a node actually sits in it (most labs have no such segment). */
  optional?: boolean;
}

/**
 * Generic zone vocabulary. Physical locations (room names / numbers) are deployment data, never
 * part of the public repo: a Hub injects them through `snapshot.zoneLabels` (see `zoneDisplayTier`).
 */
export const ZONES: ReadonlyArray<ZoneMeta> = [
  { id: "zone-a", label: "Zone A", tier: "", title: "Zone A 节点" },
  { id: "zone-b", label: "Zone B", tier: "", title: "Zone B 节点" },
  { id: "zone-c", label: "Zone C", tier: "独立网", title: "独立隔离网络区域", optional: true },
  { id: "cloud", label: "云端", tier: "按量计费", title: "AutoDL / SCNet / MornAI 等云算力实例" },
];

/** Deployment-specific zone names keyed by zone id (`snapshot.zoneLabels`). */
export type ZoneLabels = Readonly<Record<string, string>>;

/** Same cap as the Hub's `sanitize_zone_labels` (longer names are dropped there, cut here). */
const ZONE_LABEL_MAX = 64;

/** One configured zone name: control characters dropped, whitespace collapsed, trimmed, capped. */
function cleanZoneText(v: unknown): string {
  if (typeof v !== "string") return "";
  return v.replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/\s+/g, " ").trim().slice(0, ZONE_LABEL_MAX).trim();
}

/** The static metadata of a zone id, or undefined for an id outside `ZONES`. */
export function zoneMeta(zoneId: string): ZoneMeta | undefined {
  return ZONES.find((m) => m.id === zoneId);
}

/**
 * The suffix shown after a zone's generic label: the Hub-configured name (`zoneLabels[zoneId]`,
 * trimmed) when there is one, else the built-in tier (`""` for Zone A / B in the public build).
 * Configured names are looked up by the id as given, then its canonical zone (`zoneOfTag`); the cloud
 * zone also answers to its Slurm partition spelling, so a Hub configured with
 * `zoneLabels: { "zone-cloud": … }` names `cloud` too (`cloud` wins when both are set). The built-in
 * tier belongs to the id as given only (`zoneLabel` canonicalises first; the storage strip compares
 * against the raw id's tier).
 */
export function zoneDisplayTier(zoneId: ZoneId | string, zoneLabels?: ZoneLabels | null): string {
  const canonical = zoneOfTag(zoneId);
  if (zoneLabels && typeof zoneLabels === "object") {
    const keys = new Set<string>([zoneId]);
    if (canonical === "cloud") for (const k of CLOUD_LABEL_KEYS) keys.add(k);
    else if (canonical) keys.add(canonical);
    for (const key of keys) {
      if (!Object.prototype.hasOwnProperty.call(zoneLabels, key)) continue;
      const custom = cleanZoneText(zoneLabels[key]);
      if (custom) return custom;
    }
  }
  return zoneMeta(zoneId)?.tier ?? "";
}

/**
 * Sanitised copy of a Hub's `zoneLabels` (own string entries with a non-empty name), or undefined
 * when there is nothing usable — malformed payloads never reach the UI.
 */
export function normalizeZoneLabels(raw: unknown): ZoneLabels | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    const id = k.trim();
    const name = cleanZoneText(v);
    if (id && name) out[id] = name;
  }
  return Object.keys(out).length ? Object.freeze(out) : undefined;
}

/**
 * Stable identity of a `zoneLabels` payload (sorted JSON, `""` when empty). Every SSE frame parses
 * a fresh object; memoise on this key so memoised filter chips do not re-render on each tick.
 */
export function zoneLabelsKey(raw: unknown): string {
  const labels = normalizeZoneLabels(raw);
  if (!labels) return "";
  return JSON.stringify(Object.entries(labels).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
}

const ZONE_IDS: ReadonlySet<string> = new Set(ZONES.map((z) => z.id));

/** A known zone id (`zone-a` / `zone-b` / `zone-c` / `cloud`). */
export function isZoneId(z: unknown): z is ZoneId {
  return typeof z === "string" && ZONE_IDS.has(z);
}

/** `zoneLabels` keys that name the cloud zone, in lookup order (see `zoneDisplayTier`). */
const CLOUD_LABEL_KEYS = ["cloud", "zone-cloud"] as const;

/**
 * Cloud zone taxonomy, same as the Hub's `zones.is_cloud_zone_id`: the bare `cloud` feature every
 * attached node carries, the `zone-cloud` partition a Hub attaches cloud instances to
 * (`rexp/hub/slurm_cloud.py` DEFAULT_CLOUD_PARTITION), and any `cloud-*` / `zone-cloud-*`
 * variant (`zone-cloud-v2`, `cloud-autodl`).
 */
function isCloudZoneTag(t: string): boolean {
  return t === "cloud" || t === "zone-cloud" || t.startsWith("cloud-") || t.startsWith("zone-cloud-");
}

/**
 * The zone a Slurm partition / feature tag (or a node's `zone` field) names: `zone-a` / `zone-b` /
 * `zone-c` verbatim, the cloud spellings (`isCloudZoneTag`) → `cloud`; anything else (`gpu`,
 * `zone-x`, `zone-cloudy`) → null. Case-insensitive and trimmed; trailing `*` (sinfo's default
 * partition marker, `zone-a*`) is ignored.
 */
export function zoneOfTag(tag: unknown): ZoneId | null {
  if (typeof tag !== "string") return null;
  const t = tag.trim().replace(/\*+$/, "").toLowerCase();
  if (isCloudZoneTag(t)) return "cloud";
  return t.startsWith("zone-") && isZoneId(t) ? t : null;
}

/** First tag of the list that names a zone (`zoneOfTag`), else null. */
function firstZoneOf(tags: ReadonlyArray<string> | null | undefined): ZoneId | null {
  for (const t of tags ?? []) {
    const z = zoneOfTag(t);
    if (z) return z;
  }
  return null;
}

const CLOUD_PROVIDERS = new Set(["autodl", "scnet", "mornai"]);

/**
 * A node's zone: its `zone` field (an id, or a partition spelling such as `zone-cloud`), else a
 * provider-native cloud node, else its first zone feature tag (a cloud instance attached to Slurm
 * registers as a `static-ssh` / `mock` node tagged `zone-cloud` + `cloud`), else Zone A.
 */
export function nodeZone(node: Pick<NodeSnapshot, "zone" | "provider" | "features">): ZoneId {
  const fromField = zoneOfTag(node.zone);
  if (fromField) return fromField;
  if (CLOUD_PROVIDERS.has(node.provider)) return "cloud";
  return firstZoneOf(node.features) ?? "zone-a";
}

/** First zone partition of a Slurm node (zones double as partitions; `zone-cloud` → cloud), else Zone A. */
export function partitionZone(partitions: ReadonlyArray<string>): ZoneId {
  return firstZoneOf(partitions) ?? "zone-a";
}

/**
 * "Zone C（独立网）", "Zone A" (no tier configured), "Zone B（<configured name>）"; a partition spelling
 * reads as its zone (`zone-cloud` → 云端); unknown ids verbatim.
 */
export function zoneLabel(z: string, zoneLabels?: ZoneLabels | null): string {
  const id = zoneOfTag(z) ?? z;
  const base = zoneMeta(id)?.label ?? id;
  const tier = zoneDisplayTier(id, zoneLabels);
  return tier ? `${base}（${tier}）` : base;
}

// ─────────────────────────────────────────────────────────────────────────────
// Capability tags (Slurm `--constraint` features)
// ─────────────────────────────────────────────────────────────────────────────

/** Precision / interconnect tags the picker always offers, even when no machine has them yet. */
export const CAPABILITY_FEATURES = ["fp16", "bf16", "fp8", "fp4", "nvlink", "p2p"] as const;

const FEATURE_TITLES: Record<string, string> = {
  fp16: "半精度 FP16 计算",
  bf16: "BF16 训练（Ampere 及更新架构）",
  fp8: "FP8 Tensor Core（Ada / Hopper / Blackwell）",
  fp4: "FP4 推理（Blackwell）",
  fp64: "双精度 FP64",
  nvlink: "卡间 NVLink 高速互联",
  p2p: "PCIe 点对点直连（P2P）",
  pcie4: "PCIe 4.0",
  pcie5: "PCIe 5.0",
};

/** "rtx4080s" → "RTX 4080S", "v100" → "V100", "a100_80g" → "A100 80G". */
export function gpuTypeLabel(t: string): string {
  const s = t.trim().replace(/_+/g, " ");
  const m = /^(rtx|gtx|tesla)?\s*([a-z]*\d+[a-z]*)$/i.exec(s);
  if (!m) return s.toUpperCase();
  const prefix = m[1] ? `${m[1].toUpperCase()} ` : "";
  return `${prefix}${m[2].toUpperCase()}`;
}

/**
 * Slurm GRES type key for an nvidia-smi name (or a GRES type), matching the lab's convention:
 * "NVIDIA GeForce RTX 4080 SUPER" → "rtx4080s", "Tesla V100-SXM2-16GB" → "v100",
 * "NVIDIA H100 80GB HBM3" → "h100", "a100_80g" → "a100", "NVIDIA RTX PRO 6000 Blackwell Server
 * Edition" / "rtx_pro_6000" → "rtxpro6000". Memory size, packaging (SXM / PCIe / NVL / HBM) and
 * edition words (Blackwell / Max-Q / Server / Workstation Edition) are dropped; a model whose name
 * ends in "G" without a separator ("A10G") is kept.
 */
export function gpuTypeKey(name: string): string {
  return ` ${name} `
    .replace(/\b(?:NVIDIA|GeForce|Tesla|Quadro)\b/gi, " ")
    .replace(/\b(?:Server|Workstation)\s+Edition\b|\bBlackwell\b|\bMax-Q\b/gi, " ")
    .replace(/[-_\s](?:SXM\d*|PCIe|NVL|NVLink)(?![A-Za-z0-9])/gi, " ")
    .replace(/[-_\s]\d{1,3}\s*G(?:i?B)?(?![A-Za-z0-9])/gi, " ")
    .replace(/\bHBM\d*e?\b/gi, " ")
    .replace(/\bSUPER\b/gi, "s")
    .replace(/[^A-Za-z0-9]/g, "")
    .toLowerCase();
}

/**
 * A GRES type that names broken hardware (`v100_faulty`, `a100-broken`, `gpu_disabled`, `bad`):
 * kept in gres.conf only so the physical numbering lines up — never offered, never counted.
 */
export function isFaultyGpuType(t: string): boolean {
  return /(?:^|[_-])(faulty?|broken|disabled|bad)$/i.test(t.trim());
}

/** Slurm state flag suffixes (`*` not responding, `~` powered off, `#` powering up, `$` maintenance, …). */
const SLURM_FLAG_SUFFIX = /[*+~#$@^!%-]+$/;

/**
 * Normalise Slurm node states from any source (scontrol JSON arrays, sinfo `idle*`, `MIXED+DRAIN`):
 * upper-case base tokens with flag suffixes stripped; a trailing `*` adds `NOT_RESPONDING`.
 */
export function normalizeSlurmStates(states: ReadonlyArray<string> | string | null | undefined): string[] {
  const raw = Array.isArray(states) ? states : typeof states === "string" ? [states] : [];
  const out: string[] = [];
  for (const entry of raw) {
    const s = String(entry ?? "").trim();
    if (!s) continue;
    const suffix = SLURM_FLAG_SUFFIX.exec(s)?.[0] ?? "";
    if (suffix.includes("*")) out.push("NOT_RESPONDING");
    for (const tok of s.slice(0, s.length - suffix.length).split("+")) {
      const t = tok.trim().toUpperCase();
      if (t) out.push(t === "NOT RESPONDING" ? "NOT_RESPONDING" : t);
    }
  }
  return [...new Set(out)];
}

/** Node states that need a human (whole-node drain, down, failing, not responding). */
export const SLURM_ALERT_STATES = new Set([
  "DOWN",
  "FAIL",
  "FAILING",
  "NOT_RESPONDING",
  "INVALID",
  "DRAIN",
  "DRAINING",
  "DRAINED",
]);
/** Hard failures (crit tone) as opposed to an operator drain (warn tone). */
export const SLURM_DOWN_STATES = new Set(["DOWN", "FAIL", "FAILING", "NOT_RESPONDING", "INVALID"]);

// ─────────────────────────────────────────────────────────────────────────────
// Per-GPU-type capabilities (heterogeneous nodes)
// ─────────────────────────────────────────────────────────────────────────────

/** Tags that belong to a card model rather than to the machine (precision + VRAM tier). */
export function isPerTypeFeature(f: string): boolean {
  const k = f.toLowerCase();
  return k === "fp16" || k === "bf16" || k === "fp8" || k === "fp4" || k === "fp64" || /^vram\d+g$/.test(k);
}

/**
 * Same table the hub ships as `capabilities.gpuTypeFeatures` (used when an older hub omits it),
 * keyed by GRES type as the Hub spells it (`rtx_pro_6000`, see `rexp/hub/slurm_cloud.py`).
 */
const KNOWN_TYPE_FEATURES: Record<string, string[]> = {
  v100: ["fp16", "vram32g"],
  rtx2080ti: ["fp16", "vram22g"],
  rtx3090: ["fp16", "bf16", "vram24g"],
  rtx4070s: ["fp16", "bf16", "fp8", "vram12g"],
  rtx4080s: ["fp16", "bf16", "fp8", "vram32g"],
  rtx4090: ["fp16", "bf16", "fp8", "vram24g"],
  rtx5090: ["fp16", "bf16", "fp8", "fp4", "vram32g"],
  rtx_pro_6000: ["fp16", "bf16", "fp8", "fp4", "vram96g"],
  a100: ["fp16", "bf16", "vram80g"],
  h100: ["fp16", "bf16", "fp8", "vram80g"],
  bw1000: ["fp16", "bf16", "vram64g"],
};

/** `KNOWN_TYPE_FEATURES` by model key (`gpuTypeKey`): `rtx_pro_6000` also answers nvidia-smi's long name. */
const KNOWN_BY_KEY: ReadonlyMap<string, { name: string; features: string[] }> = new Map(
  Object.entries(KNOWN_TYPE_FEATURES).map(([name, features]) => [gpuTypeKey(name), { name, features }])
);

/** Precision by architecture when a model is not in the table (no VRAM claim: it varies by SKU). */
function archFeatures(key: string): string[] | null {
  const k = key.replace(/^(rtx|gtx)/, "");
  if (/^(50\d\d|b\d00|gb\d00)/.test(k)) return ["fp16", "bf16", "fp8", "fp4"]; // Blackwell
  if (/^(40\d\d|l40|l4$|l4[a-z]|h\d00|h800|h20$)/.test(k)) return ["fp16", "bf16", "fp8"]; // Ada / Hopper
  if (/^(30\d\d|a\d{1,4}$|a\d{1,4}[a-z])/.test(k)) return ["fp16", "bf16"]; // Ampere (A100, A10G, A6000, 3090…)
  if (/^(20\d\d|t4$|v100|titanv|titanrtx)/.test(k)) return ["fp16"]; // Turing / Volta
  return null;
}

/** Same separator-delimited memory token `gpuTypeKey` drops: "a100_40g" / "V100-SXM2-16GB" / "H100 80GB". */
const MEM_SUFFIX_RE = /[-_\s](\d{1,3})\s*G(?:i?B)?(?![A-Za-z0-9])/i;
const VRAM_TAG_RE = /^vram(\d+)g$/;

/** Card memory in GB named by a GRES type / model name, or null when it names none ("a100", "A10G"). */
function memSuffixOf(name: string): number | null {
  const m = MEM_SUFFIX_RE.exec(` ${name} `);
  return m ? Number(m[1]) : null;
}

/**
 * Whether a table entry may describe a card with `mem` GB: an entry that names (or, via its
 * `vramNNg` tag, implies) a different memory size is another SKU — `a100` (80G) is not `a100_40g`.
 */
function memCompatible(mem: number | null, entryName: string, feats: readonly string[]): boolean {
  if (mem === null) return true;
  const tag = feats.map((f) => VRAM_TAG_RE.exec(f)).find(Boolean);
  const other = memSuffixOf(entryName) ?? (tag ? Number(tag[1]) : null);
  return other === null || other === mem;
}

/**
 * Capability tags of one GRES type: the hub's table first (exact name, then the normalised
 * lower-case / `_` spelling, then the same model key with a compatible memory size), then the
 * built-in table, then an architecture guess. A memory suffix on `type` always wins over a
 * mismatching table entry's VRAM tag. `null` = unknown model — callers must then trust the
 * node-level features.
 */
export function gpuTypeFeatures(type: string, table?: Record<string, string[]> | null): string[] | null {
  const lower = type.trim().toLowerCase().replace(/-/g, "_");
  const direct = table?.[type] ?? table?.[lower];
  if (Array.isArray(direct)) return direct.map((f) => f.toLowerCase());
  const key = gpuTypeKey(type);
  const mem = memSuffixOf(type);
  if (table) {
    for (const [t, feats] of Object.entries(table)) {
      if (!Array.isArray(feats) || gpuTypeKey(t) !== key) continue;
      const lowered = feats.map((f) => f.toLowerCase());
      if (memCompatible(mem, t, lowered)) return lowered;
    }
  }
  const known = KNOWN_BY_KEY.get(key);
  if (known && memCompatible(mem, known.name, known.features)) return known.features;
  // Same model, other memory SKU: keep the precision tags, take the VRAM tier from the suffix.
  const precision = known ? known.features.filter((f) => !VRAM_TAG_RE.test(f)) : archFeatures(key);
  if (!precision) return null;
  return mem !== null ? [...precision, `vram${mem}g`] : precision;
}

/** A GPU model tag (`rtx4090`, `a100`, `rtx_pro_6000`). */
const MODEL_TAG_RE = /^(?:rtx|gtx|tesla|[avhlb])(?:_?pro_?)?\d/;

export function featureLabel(f: string): string {
  const k = f.toLowerCase();
  if (k === "nvlink") return "NVLink";
  if (k === "p2p") return "P2P";
  if (/^fp\d+$/.test(k) || k === "bf16") return k.toUpperCase();
  if (/^pcie\d$/.test(k)) return `PCIe ${k.slice(4)}.0`;
  const vram = /^vram(\d+)g$/.exec(k);
  if (vram) return `${vram[1]}G 显存`;
  const zone = zoneOfTag(k);
  if (zone) return zoneMeta(zone)?.label ?? k;
  if (MODEL_TAG_RE.test(k)) return gpuTypeLabel(k);
  return f;
}

export function featureTitle(f: string): string | undefined {
  return FEATURE_TITLES[f.toLowerCase()];
}

export type FeatureKind = "capability" | "vram" | "zone" | "model" | "other";

export function featureKind(f: string): FeatureKind {
  const k = f.toLowerCase();
  if ((CAPABILITY_FEATURES as readonly string[]).includes(k) || k === "fp64" || /^pcie\d$/.test(k)) return "capability";
  if (/^vram\d+g$/.test(k)) return "vram";
  // `zone-*` partitions plus the bare `cloud` feature: the zone is shown on its own, never as a tag pill.
  if (k.startsWith("zone-") || zoneOfTag(k) !== null) return "zone";
  if (MODEL_TAG_RE.test(k)) return "model";
  return "other";
}

/** Capability tags first (FP16 → NVLink order), then VRAM, models and the rest. */
export function sortFeatures(features: string[]): string[] {
  const order = (f: string) => {
    const k = f.toLowerCase();
    const cap = (CAPABILITY_FEATURES as readonly string[]).indexOf(k);
    if (cap >= 0) return cap;
    return { capability: 10, vram: 20, model: 30, zone: 40, other: 50 }[featureKind(k)];
  };
  return [...new Set(features)].sort((a, b) => order(a) - order(b) || a.localeCompare(b));
}

// ─────────────────────────────────────────────────────────────────────────────
// Accelerator kinds (same set the hub accepts: nodes_admin._VALID_ACCELERATORS)
// ─────────────────────────────────────────────────────────────────────────────

export type AcceleratorKind = NodeSnapshot["accelerator"];

/**
 * Kinds offered in the host editor. `rocm` (legacy spelling of `amd`) and `dcu` (Hygon) are
 * accepted by the hub too, but only offered when a host is already configured with them.
 */
export const ACCELERATOR_CHOICES: ReadonlyArray<AcceleratorKind> = ["nvidia", "none", "amd", "ascend", "musa"];

const ACCELERATOR_LABELS: Record<string, string> = {
  nvidia: "NVIDIA",
  none: "无卡",
  amd: "AMD / ROCm",
  rocm: "ROCm",
  ascend: "华为昇腾 Ascend",
  musa: "摩尔线程 MUSA",
  dcu: "海光 DCU",
};

/** Display label of an accelerator kind; the hub reads an empty value as its default, NVIDIA. */
export function acceleratorLabel(a: string | null | undefined): string {
  const k = String(a ?? "").trim().toLowerCase() || "nvidia";
  return ACCELERATOR_LABELS[k] ?? `未知（${k}）`;
}

/** Only NVIDIA GPUs are collected today; the other GPU kinds are accepted but report CPU / memory only. */
export function acceleratorCollected(a: string | null | undefined): boolean {
  const k = String(a ?? "").trim().toLowerCase() || "nvidia";
  return k === "nvidia" || k === "none";
}

export function slurmNodeName(node: Pick<NodeSnapshot, "slurmNode" | "id">): string {
  return node.slurmNode || node.id;
}

/**
 * Slurm GRES index → physical (nvidia-smi) index for one node. Evidence in order: the hub's
 * per-GPU `slurmIndex` (telemetry), the configured `physicalToSlurmIndex`, then — standby, no
 * telemetry — the static mask: a masked card has no GRES entry, so Slurm #k is the k-th unmasked
 * physical card. Without any evidence the numbering is the identity.
 */
export function slurmToPhysical(
  node: Pick<NodeSnapshot, "gpus" | "physicalToSlurmIndex" | "excludedGpus">
): (slurm: number) => number {
  const inv = new Map<number, number>();
  for (const g of node.gpus ?? []) {
    if (typeof g.slurmIndex === "number") inv.set(g.slurmIndex, g.index);
  }
  if (inv.size === 0) {
    for (const [phys, s] of Object.entries(node.physicalToSlurmIndex ?? {})) {
      const p = Number(phys);
      const si = Number(s);
      if (Number.isInteger(p) && Number.isInteger(si)) inv.set(si, p);
    }
  }
  if (inv.size > 0) return (s) => inv.get(s) ?? s;
  const masked = new Set((node.excludedGpus ?? []).filter((i) => Number.isInteger(i) && i >= 0));
  if (masked.size === 0) return (s) => s;
  return (s) => {
    let k = -1;
    for (let p = 0; p < 256; p++) {
      if (masked.has(p)) continue;
      k += 1;
      if (k === s) return p;
    }
    return s;
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Compute activity: one rule for the matrix, node / fleet aggregates and the summary carry
// ─────────────────────────────────────────────────────────────────────────────

/** The Hub's `compute_summary` busy bound (percent). */
export const GPU_BUSY_PCT = 30;

const finiteNum = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

type GpuActivity = Pick<GpuMetric, "util" | "pmonAvailable" | "pmonSmPct" | "pmonMemPct" | "processes">;

/**
 * Compute utilisation a card is drawn and averaged with (0..100), with the precedence of the Hub's
 * `store._is_gpu_stalling_now`: process-level pmon first, device-level `util` only without it.
 * - pmon SM / memory-controller readings → the higher of the two;
 * - pmon collected, nothing numeric and no process on the card → 0. Device `util` is never trusted
 *   there: R595 reports 100 % on an idle RTX PRO 6000 Blackwell;
 * - otherwise (older Hub, collector without pmon, an occupied card pmon did not sample) → `util`.
 */
export function effectiveGpuUtil(g: GpuActivity): number {
  const sm = finiteNum(g.pmonSmPct);
  const mem = finiteNum(g.pmonMemPct);
  let pct: number;
  if (sm !== null || mem !== null) pct = Math.max(sm ?? 0, mem ?? 0);
  else if (g.pmonAvailable === true && (g.processes?.length ?? 0) === 0) pct = 0;
  else pct = finiteNum(g.util) ?? 0;
  return Math.max(0, Math.min(100, pct));
}

/**
 * Busy, exactly as the Hub's `compute_summary` counts `activeGpus`: a compute process on the card,
 * pmon SM or memory-controller activity ≥ 30 %, or (only without pmon, and only while the Hub does
 * not call the card idle) device `util` ≥ 30 %.
 */
export function isGpuBusy(g: GpuActivity & Pick<GpuMetric, "idleSince">): boolean {
  if ((g.processes?.length ?? 0) > 0) return true;
  const sm = finiteNum(g.pmonSmPct);
  const mem = finiteNum(g.pmonMemPct);
  if ((sm !== null && sm >= GPU_BUSY_PCT) || (mem !== null && mem >= GPU_BUSY_PCT)) return true;
  const util = finiteNum(g.util);
  return !g.pmonAvailable && (g.idleSince === null || g.idleSince === undefined) && util !== null && util >= GPU_BUSY_PCT;
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-GPU scheduling role
// ─────────────────────────────────────────────────────────────────────────────

export const DRAIN_PREFIX = {
  manual: "manual_exclude:",
  fault: "hardware_fault:",
  external: "external_process:",
} as const;

/**
 * `fault`  — broken card (static host mask or `hardware_fault:` drain): never scheduled,
 *            never auto-resumed. Must never look like an idle card.
 * `manual` — an operator excluded it (`manual_exclude:`): stays out until someone resumes it.
 */
export type GpuMask = "fault" | "manual" | null;

export interface GpuRole {
  mask: GpuMask;
  /** Static host-config mask: Slurm does not manage the card at all (no GRES index). */
  staticMask: boolean;
  /** Held by a process started outside Slurm (野进程). */
  rogue: boolean;
  rogueUser: string | null;
  roguePids: number[];
  rogueProcess: string | null;
  /**
   * 轻占用: an external process holds the card but free VRAM / compute stay within the hub's
   * external-process availability threshold (`external_light` / `lightOccupied`). Not drained,
   * Slurm may still schedule here, `rexp-preemptd` never borrows it. Neutral — never a warning.
   */
  lightOccupied: boolean;
  lightUser: string | null;
  lightPids: number[];
  lightProcess: string | null;
  /** VRAM held, ~0 % compute for ≥ 30 min (僵尸卡). Never set on a light-occupied card. */
  zombie: boolean;
  stalledMinutes: number;
  job: { id: string; name: string; user: string } | null;
  /** Drain reason with the machine prefix stripped (for display). */
  reasonText: string;
  drainKind: "manual" | "fault" | "external" | "other" | null;
  /** Free for new work: idle, not drained, not masked. */
  idle: boolean;
  /** Real-time free VRAM in MiB (`memFreeMiB`, else total − used); null without a reported total. */
  freeMiB: number | null;
}

/** Upper bound of a free-VRAM filter, same as the hub's `min_free_vram_gb` validation (GiB). */
export const FREE_VRAM_MAX_GIB = 1024;

/** Real-time free VRAM of one card in MiB; null when the card reports no total (no claim). */
export function gpuFreeMiB(g: Pick<GpuMetric, "memFreeMiB" | "memTotalMiB" | "memUsedMiB">): number | null {
  if (typeof g.memFreeMiB === "number" && Number.isFinite(g.memFreeMiB)) return Math.max(0, g.memFreeMiB);
  const total = Number(g.memTotalMiB);
  if (!Number.isFinite(total) || total <= 0) return null;
  const used = Number(g.memUsedMiB);
  return Math.max(0, total - (Number.isFinite(used) ? Math.max(0, used) : 0));
}

/**
 * A free-VRAM threshold typed by hand (GiB, "16" / "12.5" / "24G"). Empty → null; 0 → 0 (filter
 * off); anything that is not a finite number in [0, 1024] → NaN (invalid: keep the previous
 * filter). One decimal is kept; a trailing "." while typing is accepted.
 */
export function parseFreeVramGiB(raw: string): number | null {
  const s = raw.trim().replace(/\s*(?:g|gb|gib)$/i, "");
  if (!s) return null;
  if (!/^\d+(?:\.\d*)?$/.test(s)) return Number.NaN;
  const v = Number(s);
  if (!Number.isFinite(v) || v < 0 || v > FREE_VRAM_MAX_GIB) return Number.NaN;
  return Math.round(v * 10) / 10;
}

/** "16" / "12.5" — a GiB threshold without trailing zeros. */
export function gibText(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
}

function parseExternal(reason: string): { user: string | null; pid: number | null } {
  const body = reason.slice(DRAIN_PREFIX.external.length);
  const m = /^(.*?)_pid(\d+)$/.exec(body);
  return m ? { user: m[1] || null, pid: Number(m[2]) } : { user: body || null, pid: null };
}

export function gpuRole(g: GpuMetric): GpuRole {
  const drainReason = String(g.drainReason ?? "");
  const low = drainReason.toLowerCase();
  let drainKind: GpuRole["drainKind"] = null;
  if (g.drained) {
    if (low.startsWith(DRAIN_PREFIX.fault)) drainKind = "fault";
    else if (low.startsWith(DRAIN_PREFIX.manual)) drainKind = "manual";
    else if (low.startsWith(DRAIN_PREFIX.external)) drainKind = "external";
    else drainKind = "other";
  }

  const staticMask = Boolean(g.excluded);
  const excludedReason = String(g.excludedReason ?? "");
  let mask: GpuMask = null;
  if (staticMask) mask = excludedReason.toLowerCase().startsWith("manual") ? "manual" : "fault";
  else if (drainKind === "fault") mask = "fault";
  else if (drainKind === "manual" || drainKind === "other") mask = "manual";

  const owner = g.owner ?? null;
  const external = drainKind === "external" ? parseExternal(drainReason) : { user: null, pid: null };
  const rogue = !staticMask && (owner?.source === "external" || drainKind === "external");
  const roguePids = owner?.source === "external" && owner.pids?.length ? owner.pids : external.pid !== null ? [external.pid] : [];
  const job =
    owner?.source === "slurm" ? { id: String(owner.jobId ?? ""), name: owner.jobName ?? "", user: owner.user ?? "" } : null;
  // The hub's verdict (`lightOccupied` / `external_light` owner) — a drained, masked, rogue or
  // Slurm-held card is never "light", whatever a stale flag says.
  const lightOccupied =
    !staticMask && !g.drained && !rogue && !job && (Boolean(g.lightOccupied) || owner?.source === "external_light");
  const lightOwner = owner?.source === "external_light" ? owner : null;
  const firstProc = g.processes?.[0];

  const reasonText = staticMask
    ? excludedReason || "hardware_fault"
    : drainReason
      ? drainReason.replace(/^(manual_exclude|hardware_fault|external_process):/i, "")
      : "";

  return {
    mask,
    staticMask,
    rogue,
    rogueUser: rogue ? (owner?.source === "external" ? owner.user ?? external.user : external.user) ?? null : null,
    roguePids: rogue ? roguePids : [],
    rogueProcess: rogue ? (owner?.processName ?? firstProc?.name ?? null) : null,
    lightOccupied,
    lightUser: lightOccupied ? (lightOwner?.user ?? firstProc?.user ?? null) : null,
    lightPids: lightOccupied
      ? lightOwner?.pids?.length
        ? lightOwner.pids
        : (g.processes ?? []).map((p) => p.pid).filter((p) => Number.isInteger(p))
      : [],
    lightProcess: lightOccupied ? (lightOwner?.processName ?? firstProc?.name ?? null) : null,
    zombie: Boolean(g.stalled) && !staticMask && !lightOccupied,
    stalledMinutes: g.stalledMinutes ?? 0,
    job,
    reasonText,
    drainKind,
    idle: g.idleSince !== null && g.idleSince !== undefined && !mask && !g.drained && !staticMask,
    freeMiB: gpuFreeMiB(g),
  };
}

/** Physical → Slurm index text, e.g. "Slurm #0" or "未纳管". */
export function slurmIndexText(g: Pick<GpuMetric, "slurmIndex" | "excluded">): string {
  if (g.slurmIndex === null || g.slurmIndex === undefined) return g.excluded ? "未纳管" : "—";
  return `#${g.slurmIndex}`;
}
