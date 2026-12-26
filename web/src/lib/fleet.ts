// Shared fleet vocabulary: zones, hardware capability tags and the per-GPU scheduling role.
// One source of truth for the dashboard matrix, hover peek, node drawer and the jobs picker,
// so every surface classifies a card (idle / Slurm job / rogue / zombie / excluded / fault)
// the same way the backend does (rexp/hub/kernel/store.py + schedulers/drain_guard.py).
import type { GpuMetric, NodeSnapshot, ZoneId } from "../types";

// ─────────────────────────────────────────────────────────────────────────────
// Zones
// ─────────────────────────────────────────────────────────────────────────────

export const ZONES: ReadonlyArray<{ id: ZoneId; label: string; tier: string; title: string }> = [
  { id: "zone-a", label: "Zone A", tier: "万兆主力", title: "万兆内网主力算力，适合多卡训练与大数据集" },
  { id: "zone-b", label: "Zone B", tier: "边缘", title: "边缘 / 工作站节点，网络与存储带宽较低" },
  { id: "cloud", label: "云端", tier: "按量计费", title: "AutoDL / SCNet / MornAI 等云算力实例" },
];

const CLOUD_PROVIDERS = new Set(["autodl", "scnet", "mornai"]);

export function nodeZone(node: Pick<NodeSnapshot, "zone" | "provider" | "features">): ZoneId {
  const z = String(node.zone ?? "").toLowerCase();
  if (z === "zone-a" || z === "zone-b" || z === "cloud") return z;
  if (CLOUD_PROVIDERS.has(node.provider)) return "cloud";
  const feat = (node.features ?? []).find((f) => f === "zone-a" || f === "zone-b");
  return (feat as ZoneId | undefined) ?? "zone-a";
}

export function zoneLabel(z: string): string {
  const meta = ZONES.find((m) => m.id === z);
  return meta ? `${meta.label} · ${meta.tier}` : z;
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

/** "rtx4080s" → "RTX 4080S", "v100" → "V100", "a100" → "A100". */
export function gpuTypeLabel(t: string): string {
  const s = t.trim();
  const m = /^(rtx|gtx|tesla)?\s*([a-z]*\d+[a-z]*)$/i.exec(s);
  if (!m) return s.toUpperCase();
  const prefix = m[1] ? `${m[1].toUpperCase()} ` : "";
  return `${prefix}${m[2].toUpperCase()}`;
}

/**
 * Slurm GRES type key for an nvidia-smi name, matching the lab's naming convention:
 * "NVIDIA GeForce RTX 4080 SUPER" → "rtx4080s", "Tesla V100-SXM2-16GB" → "v100".
 */
export function gpuTypeKey(name: string): string {
  return name
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^GeForce\s+/i, "")
    .replace(/^Tesla\s+/i, "")
    .replace(/-(SXM\d?|PCIE)(-\d+GB)?/i, "")
    .replace(/\s+\d+\s*GB$/i, "")
    .replace(/\bSUPER\b/i, "s")
    .replace(/[^A-Za-z0-9]/g, "")
    .toLowerCase();
}

export function featureLabel(f: string): string {
  const k = f.toLowerCase();
  if (k === "nvlink") return "NVLink";
  if (k === "p2p") return "P2P";
  if (/^fp\d+$/.test(k) || k === "bf16") return k.toUpperCase();
  if (/^pcie\d$/.test(k)) return `PCIe ${k.slice(4)}.0`;
  const vram = /^vram(\d+)g$/.exec(k);
  if (vram) return `${vram[1]}G 显存`;
  if (k === "zone-a" || k === "zone-b") return k === "zone-a" ? "Zone A" : "Zone B";
  if (/^(rtx|gtx|tesla|[avhlb])\d/.test(k)) return gpuTypeLabel(k);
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
  if (k.startsWith("zone-")) return "zone";
  if (/^(rtx|gtx|tesla|[avhlb])\d/.test(k)) return "model";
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

export function slurmNodeName(node: Pick<NodeSnapshot, "slurmNode" | "id">): string {
  return node.slurmNode || node.id;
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
  /** VRAM held, ~0 % compute for ≥ 30 min (僵尸卡). */
  zombie: boolean;
  stalledMinutes: number;
  job: { id: string; name: string; user: string } | null;
  /** Drain reason with the machine prefix stripped (for display). */
  reasonText: string;
  drainKind: "manual" | "fault" | "external" | "other" | null;
  /** Free for new work: idle, not drained, not masked. */
  idle: boolean;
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
    rogueProcess: rogue ? (owner?.processName ?? g.processes?.[0]?.name ?? null) : null,
    zombie: Boolean(g.stalled) && !staticMask,
    stalledMinutes: g.stalledMinutes ?? 0,
    job:
      owner?.source === "slurm"
        ? { id: String(owner.jobId ?? ""), name: owner.jobName ?? "", user: owner.user ?? "" }
        : null,
    reasonText,
    drainKind,
    idle: g.idleSince !== null && g.idleSince !== undefined && !mask && !g.drained && !staticMask,
  };
}

/** Physical → Slurm index text, e.g. "Slurm #0" or "未纳管". */
export function slurmIndexText(g: Pick<GpuMetric, "slurmIndex" | "excluded">): string {
  if (g.slurmIndex === null || g.slurmIndex === undefined) return g.excluded ? "未纳管" : "—";
  return `#${g.slurmIndex}`;
}
