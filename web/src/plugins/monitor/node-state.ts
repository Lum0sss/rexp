// Node live state + GPU view model. Pure logic (no React / icon imports): unit-tested under plain
// Node (web/test/node-state.test.ts). Icons for each state live in ./node-status-icons.ts.
import type { DotTone } from "../../components/ui/StatusDot";
import {
  effectiveGpuUtil,
  gpuRole,
  isGpuBusy,
  normalizeSlurmStates,
  SLURM_ALERT_STATES,
  SLURM_DOWN_STATES,
  type GpuMask,
} from "../../lib/fleet";
import { formatDuration, isNodeStale, percentOf, TEMP_HOT_C, TEMP_WARM_C } from "../../lib/format";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import type { ExternalThreshold, GpuMetric, NodeSnapshot } from "../../types";
import { gpuPreemptionBadge, type GpuBorrowKind } from "../jobs/preemption-model";

/** True while this browser is not receiving live pushes (manual pause or auto-standby). */
export function isStreamFrozen(ctx: Pick<AppRuntimeContext, "stream">): boolean {
  const s = ctx.stream?.status;
  return s === "paused" || s === "standby";
}

export type NodeState =
  | "live"
  | "standby" // backend released collectors (channel state "idle") — calm, expected
  | "frozen" // this browser paused / auto-standby: readings are the last ones received
  | "stale"
  | "connecting"
  | "reconnecting"
  | "error"
  | "slurm"; // Slurm-only host (no SSH collector configured): state comes from scontrol alone

export interface NodeStatus {
  state: NodeState;
  label: string;
  /** Optional detail line (error text, stale age). */
  detail: string;
  tone: DotTone;
  /** Node-level problem (collector error, reconnecting, stale, Slurm DOWN / DRAIN). */
  alert: boolean;
}

/** Node readings older than this (server clock) are stale. */
export const NODE_STALE_MS = 12_000;
/** A CPU poll can keep `updatedAt` fresh while nvidia-smi hangs: GPU readings age separately. */
export const GPU_STALE_MS = 20_000;

export interface SlurmAlert {
  level: "down" | "drain";
  /** Normalised states that need a human (e.g. ["IDLE", "NOT_RESPONDING"] → ["NOT_RESPONDING"]). */
  states: string[];
}

/** Whole-node Slurm trouble: DOWN / FAIL / NOT_RESPONDING (`idle*`) → down; DRAIN* → drain. */
export function slurmAlert(node: Pick<NodeSnapshot, "slurmState">): SlurmAlert | null {
  const states = normalizeSlurmStates(node.slurmState);
  const bad = states.filter((s) => SLURM_ALERT_STATES.has(s));
  if (!bad.length) return null;
  return { level: bad.some((s) => SLURM_DOWN_STATES.has(s)) ? "down" : "drain", states: bad };
}

/** Normalised Slurm node reason (`""` when absent or Slurm's literal `"none"`). */
export function cleanSlurmReason(reason: string | null | undefined): string {
  const s = String(reason ?? "").trim();
  if (!s || s.toLowerCase() === "none") return "";
  return s;
}

function withSlurm(status: NodeStatus, s: SlurmAlert | null, slurmReason?: string): NodeStatus {
  if (!s) return status;
  const reason = cleanSlurmReason(slurmReason);
  const baseDetail =
    s.level === "down" ? "Slurm 判定节点不可用（DOWN / FAIL / 无响应），不会调度新作业" : "Slurm 已将整机撤出调度（DRAIN）";
  return {
    ...status,
    label: `Slurm ${s.states.join("+")}`,
    detail: reason ? `${baseDetail}：${reason}` : baseDetail,
    tone: s.level === "down" ? "crit" : "warn",
    alert: true,
  };
}

/**
 * Single source of truth for a node's live state, shared by cards, list rows, filters, the
 * summary band and the drawer — so every surface tells the same story.
 *
 * `now` MUST be on the hub clock (`serverNow(ctx.serverOffsetMs)`): `updatedAt` is a hub stamp.
 */
export function deriveNodeStatus(node: NodeSnapshot, now: number, streamFrozen: boolean): NodeStatus {
  const channels = Object.values(node.channels ?? {});
  const errored = channels.find((c) => c.state === "error" || c.state === "nvml-error");
  const slurm = slurmAlert(node);

  if (streamFrozen) {
    return { state: "frozen", label: "读数冻结", detail: "采集已暂停，显示最后一次读数", tone: "standby", alert: false };
  }

  // No collector at all and no SSH target: a host Slurm knows about but nobody polls. Never
  // "连接中" forever — say where the state comes from, and surface Slurm's own verdict.
  if (channels.length === 0 && !node.ssh) {
    const reason = cleanSlurmReason(node.slurmReason);
    const base: NodeStatus = {
      state: "slurm",
      label: "仅 Slurm",
      detail: reason
        ? `未配置 SSH 采集：状态取自 Slurm（scontrol），无逐卡遥测（${reason}）`
        : "未配置 SSH 采集：状态取自 Slurm（scontrol），无逐卡遥测",
      tone: "standby",
      alert: false,
    };
    return slurm ? { ...withSlurm(base, slurm, node.slurmReason), state: "slurm" } : base;
  }

  if (errored) {
    return {
      state: "error",
      label: errored.state === "nvml-error" ? "NVML 异常" : "采集异常",
      detail: errored.error || "采集通道报告错误",
      tone: "crit",
      alert: true,
    };
  }

  if (channels.some((c) => c.state === "reconnecting")) {
    const err = channels.find((c) => c.state === "reconnecting" && c.error)?.error ?? "";
    return { state: "reconnecting", label: "重连中", detail: err || "SSH 连接中断，正在自动重连", tone: "warn", alert: true };
  }

  const connected = channels.some((c) => c.state === "connected");
  if (!connected && channels.length > 0 && channels.every((c) => c.state === "idle")) {
    return {
      state: "standby",
      label: "待机节能",
      detail: "无人查看时已释放 SSH 采集，有人打开看板即自动唤醒",
      tone: "standby",
      alert: false,
    };
  }

  if (!connected) {
    return { state: "connecting", label: "连接中", detail: "正在建立采集通道…", tone: "off", alert: false };
  }

  if (isNodeStale(node.updatedAt, now, NODE_STALE_MS)) {
    return {
      state: "stale",
      label: "数据过期",
      detail: `已 ${formatDuration(now - node.updatedAt)} 未收到新读数`,
      tone: "warn",
      alert: true,
    };
  }

  const gpuStamp = node.gpuUpdatedAt;
  if (!node.noGpu && (node.gpus?.length ?? 0) > 0 && typeof gpuStamp === "number" && gpuStamp > 0 && isNodeStale(gpuStamp, now, GPU_STALE_MS)) {
    return {
      state: "stale",
      label: "GPU 读数过期",
      detail: `nvidia-smi 已 ${formatDuration(now - gpuStamp)} 未返回新读数（主机指标仍在更新）`,
      tone: "warn",
      alert: true,
    };
  }

  return withSlurm({ state: "live", label: "在线", detail: "", tone: "ok", alert: false }, slurm, node.slurmReason);
}

/** Readings shown but not current (render muted). */
export function isMuted(status: NodeStatus): boolean {
  return status.state === "frozen" || status.state === "standby" || status.state === "stale" || status.state === "slurm";
}

/** Two statuses render identically (lets memoised cards skip a clock tick that changed nothing). */
export function sameStatus(a: NodeStatus, b: NodeStatus): boolean {
  return a.state === b.state && a.label === b.label && a.detail === b.detail && a.tone === b.tone && a.alert === b.alert;
}

/**
 * Why a node belongs under "需关注": collector trouble, Slurm DOWN / DRAIN / FAIL / NOT_RESPONDING,
 * a critical hardware check, hot cards, rogue processes or zombie cards. Empty = nothing to do.
 */
export function attentionReasons(
  node: Pick<NodeSnapshot, "health" | "slurmState">,
  status: NodeStatus,
  agg: Pick<NodeAgg, "hot" | "rogue" | "zombie">
): string[] {
  const out: string[] = [];
  if (status.alert) out.push(status.label);
  const s = slurmAlert(node);
  if (s && !out.some((r) => r.startsWith("Slurm"))) out.push(`Slurm ${s.states.join("+")}`);
  if (node.health?.status === "critical") out.push("硬件体检异常");
  if (agg.hot > 0) out.push(`${agg.hot} 张过热`);
  if (agg.rogue > 0) out.push(`${agg.rogue} 张野进程`);
  if (agg.zombie > 0) out.push(`${agg.zombie} 张僵尸卡`);
  return out;
}

/** No trustworthy reading at all (render hatched). */
export function isOffline(status: NodeStatus): boolean {
  return status.state === "error" || status.state === "reconnecting" || status.state === "connecting";
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU view model — the matrix encoding
//   fill height  = VRAM occupancy (memUsed / memTotal; a nearly full card is nearly fully filled)
//   fill colour  = compute utilisation (`effectiveGpuUtil`: process-level pmon SM / memory-controller,
//                  device util only without pmon), 5 steps (step 0 = VRAM held but compute idle)
//   dashed green = idle (backend rule: no compute process, pmon activity ≤ 5 %, VRAM ≤ 500 MiB)
//   dashed grey  = light-occupied (external process within the availability threshold, schedulable)
//   amber edge   = VRAM ≥ 90 %           flame = core ≥ 82 °C
// ─────────────────────────────────────────────────────────────────────────────

export const VRAM_FULL_PCT = 90;
export const VRAM_CRIT_PCT = 97;

/** Compute-utilisation step of a card (selects the fill colour `bg-util-0` … `bg-util-4`). */
export type LoadLevel = 0 | 1 | 2 | 3 | 4;

export function utilLevel(util: number): LoadLevel {
  if (util >= 90) return 4;
  if (util >= 70) return 3;
  if (util >= 40) return 2;
  if (util >= 10) return 1;
  return 0;
}

export const LEVEL_LABEL: Record<LoadLevel, string> = {
  0: "算力空转",
  1: "低负载",
  2: "中负载",
  3: "高负载",
  4: "满载",
};

export interface GpuView {
  index: number;
  model: string;
  /** Rounded, 0–100. */
  util: number;
  /** One decimal, 0–100. */
  memPct: number;
  memUsedMiB: number;
  memTotalMiB: number;
  tempC: number | null;
  level: LoadLevel;
  idle: boolean;
  busy: boolean;
  vramFull: boolean;
  hot: boolean;
  warm: boolean;
  /** Scheduling overlay (see lib/fleet.ts): fault / manual exclusion, rogue process, zombie. */
  mask: GpuMask;
  rogue: boolean;
  /** External process within the availability threshold: neutral, still schedulable. */
  light: boolean;
  /** Real-time free VRAM, MiB (null when the card reports no total). */
  freeMiB: number | null;
  zombie: boolean;
  stalledMinutes: number;
  /** Event-driven borrowing mark (`GpuMetric.preemption`): borrowed by a low-priority job / being returned. */
  borrow: GpuBorrowKind | null;
  /** `BORROWED_FROM_OWNER` / `BORROWED_FROM_FREE` / `RECLAIMING` while `borrow` is set, else null. */
  preemptState: string | null;
}

export function gpuView(g: GpuMetric): GpuView {
  const util = Math.round(effectiveGpuUtil(g));
  const memPct = Math.round(percentOf(g.memUsedMiB, g.memTotalMiB) * 10) / 10;
  const tempC = g.tempC === null || g.tempC === undefined ? null : Math.round(g.tempC);
  const role = gpuRole(g);
  const faulty = role.mask === "fault";
  // A broken card is never "borrowed", whatever a stale overlay says.
  const borrow = faulty ? null : gpuPreemptionBadge(g.preemption);
  return {
    index: g.index,
    model: shortGpuName(g.name) || (g.excluded ? "已屏蔽 GPU" : `GPU ${g.index}`),
    util,
    memPct,
    memUsedMiB: g.memUsedMiB,
    memTotalMiB: g.memTotalMiB,
    tempC,
    level: utilLevel(util),
    idle: role.idle,
    busy: !faulty && isGpuBusy(g),
    vramFull: !faulty && memPct >= VRAM_FULL_PCT,
    hot: !faulty && tempC !== null && tempC >= TEMP_HOT_C,
    warm: !faulty && tempC !== null && tempC >= TEMP_WARM_C && tempC < TEMP_HOT_C,
    mask: role.mask,
    rogue: role.rogue,
    light: role.lightOccupied,
    freeMiB: role.freeMiB,
    zombie: role.zombie,
    stalledMinutes: role.stalledMinutes,
    borrow: borrow?.kind ?? null,
    preemptState: borrow?.state ?? null,
  };
}

// The busy / utilisation rules live in lib/fleet.ts (shared with the summary carry in
// lib/snapshot-merge.ts); re-exported here for the monitor views.
export { effectiveGpuUtil, isGpuBusy };

/** Short state word for a GPU, used by the peek header and the drawer sub-line. */
export function gpuStateWord(v: GpuView): string {
  if (v.mask === "fault") return "故障屏蔽";
  if (v.mask === "manual") return "已排除";
  if (v.zombie) return "僵尸卡";
  if (v.rogue) return "野进程";
  if (v.borrow === "reclaiming") return "归还中";
  if (v.borrow === "borrowed") return "借卡";
  if (v.light) return "轻占用";
  if (v.idle) return "空闲";
  return LEVEL_LABEL[v.level];
}

/** Hub default compute bound (`contracts.DEFAULT_EXTERNAL_MAX_SM_PCT` / `_MAX_MEM_PCT`), percent. */
const DEFAULT_EXTERNAL_MAX_PCT = 5;

/** Hub defaults (`contracts.DEFAULT_EXTERNAL_*`), used when an older hub sends no threshold. */
export const DEFAULT_EXTERNAL_THRESHOLD: ExternalThreshold = {
  freeMemMiB: 16384,
  freeMemPct: 75,
  maxUtil: DEFAULT_EXTERNAL_MAX_PCT,
  maxSmPct: DEFAULT_EXTERNAL_MAX_PCT,
  maxMemPct: DEFAULT_EXTERNAL_MAX_PCT,
};

const pctBound = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? Math.max(0, v) : null);

/**
 * The compute half of the threshold. Current Hubs judge per-process pmon SM (`maxSmPct`) and
 * memory-controller activity (`maxMemPct`); a Hub that sends only `maxUtil` predates pmon and
 * judged device-level utilisation, so its bound reads as 算力.
 */
function computeBoundText(th: ExternalThreshold): string {
  const legacy = pctBound(th.maxUtil);
  const smSent = pctBound(th.maxSmPct);
  const memSent = pctBound(th.maxMemPct);
  if (smSent === null && memSent === null) return `算力 ≤ ${legacy ?? DEFAULT_EXTERNAL_MAX_PCT}%`;
  const sm = smSent ?? legacy ?? DEFAULT_EXTERNAL_MAX_PCT;
  const mem = memSent ?? DEFAULT_EXTERNAL_MAX_PCT;
  return sm === mem ? `进程 SM/显存带宽 ≤ ${sm}%` : `进程 SM ≤ ${sm}% 且显存带宽 ≤ ${mem}%`;
}

/**
 * The external-process availability threshold in words, same branches as the hub's
 * `evaluate_external_gpu_threshold`: absolute free VRAM, with a percentage fallback for cards whose
 * total VRAM does not exceed the absolute bound; either bound alone; or switched off.
 */
export function externalThresholdText(t: ExternalThreshold | null | undefined): string {
  const th = t ?? DEFAULT_EXTERNAL_THRESHOLD;
  const mib = typeof th.freeMemMiB === "number" && th.freeMemMiB > 0 ? th.freeMemMiB : null;
  const pct = typeof th.freeMemPct === "number" && th.freeMemPct > 0 ? th.freeMemPct : null;
  const compute = computeBoundText(th);
  const gib = mib !== null ? `${Math.round((mib / 1024) * 10) / 10} GiB` : "";
  if (mib !== null && pct !== null) return `剩余显存 ≥ ${gib}（总显存 ≤ ${gib} 的卡按剩余 ≥ ${pct}%）且${compute}`;
  if (mib !== null) return `剩余显存 ≥ ${gib} 且${compute}`;
  if (pct !== null) return `剩余显存 ≥ ${pct}% 且${compute}`;
  return "已关闭（任何外部进程都会触发单卡 Drain）";
}

/**
 * Whether a node's GPU readings are live enough for a real-time free-VRAM filter — the hub's
 * `evaluate_node_free_vram` rule: no collector trouble, not standby / Slurm-only / stale, the GPU
 * channel connected, and at least one card reporting a VRAM total. Anything else is excluded
 * conservatively (a standby host's last readings are not "real time").
 */
export function hasLiveVramTelemetry(node: Pick<NodeSnapshot, "gpus" | "noGpu" | "channels">, status: NodeStatus): boolean {
  if (node.noGpu) return false;
  if (isOffline(status) || status.state === "standby" || status.state === "slurm" || status.state === "stale") return false;
  const gpuChannel = node.channels?.gpu?.state;
  if (gpuChannel && gpuChannel !== "connected") return false;
  return (node.gpus ?? []).some((g) => Number(g.memTotalMiB) > 0);
}

/**
 * Shielded placeholder for a statically masked card the hub did not report (older hubs drop the
 * nvidia-smi line of an excluded GPU). Keeps the physical numbering and the fault count honest.
 */
export function excludedPlaceholder(index: number, reason?: string | null): GpuMetric {
  return {
    index,
    uuid: "",
    name: "",
    util: 0,
    memUsedMiB: 0,
    memTotalMiB: 0,
    powerW: null,
    powerLimitW: null,
    tempC: null,
    fanPct: null,
    clockGrMHz: null,
    processes: [],
    idleSince: null,
    slurmIndex: null,
    excluded: true,
    excludedReason: reason || "hardware_fault",
  };
}

/**
 * GPUs sorted by index; identity colour slot = position in this list. Masked indices from
 * `excludedGpus` that the hub left out are filled in as shielded placeholders (only once the host
 * reports telemetry at all — a standby host with no readings stays an empty matrix).
 */
export function sortedGpus(node: Pick<NodeSnapshot, "gpus" | "excludedGpus" | "excludedGpuReasons">): GpuMetric[] {
  const gpus = [...(node.gpus ?? [])];
  if (gpus.length > 0 && node.excludedGpus?.length) {
    const have = new Set(gpus.map((g) => g.index));
    for (const i of node.excludedGpus) {
      if (!Number.isInteger(i) || i < 0 || have.has(i)) continue;
      have.add(i);
      gpus.push(excludedPlaceholder(i, node.excludedGpuReasons?.[String(i)]));
    }
  }
  return gpus.sort((a, b) => a.index - b.index);
}

/** "NVIDIA GeForce RTX 4090" → "RTX 4090"; "Tesla V100-SXM2-16GB" → "V100 16GB". */
export function shortGpuName(name: string): string {
  const raw = String(name ?? "");
  const s = raw
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^GeForce\s+/i, "")
    .replace(/^Tesla\s+/i, "")
    .replace(/-(SXM\d?|PCIE)-/i, " ")
    .replace(/\s+/g, " ")
    .trim();
  return s || raw;
}

/** Model summary in index order: "8× RTX 3090", "2× RTX 4090 + 2× RTX 5090" (nameless placeholders skipped). */
export function modelSummary(gpus: GpuMetric[]): string {
  const counts = new Map<string, number>();
  for (const g of gpus) {
    const m = shortGpuName(g.name);
    if (!m) continue;
    counts.set(m, (counts.get(m) ?? 0) + 1);
  }
  return [...counts.entries()].map(([m, n]) => (n > 1 ? `${n}× ${m}` : m)).join(" + ");
}

const SLURM_GPU_LABELS: Readonly<Record<string, string>> = {
  bw1000: "Hygon BW1000",
  k100: "Hygon K100",
  z100: "Hygon Z100",
  rtx4090: "RTX 4090",
  rtx4080s: "RTX 4080 SUPER",
  rtx4070s: "RTX 4070 SUPER",
  rtx3090: "RTX 3090",
  rtx_pro_6000: "RTX PRO 6000",
  v100: "V100",
  a100: "A100",
  h100: "H100",
  t4: "T4",
};

function formatSlurmGpuType(rawKey: string): string {
  const base = rawKey.trim().toLowerCase().replace(/_faulty$/, "");
  if (!base) return "";
  if (SLURM_GPU_LABELS[base]) return SLURM_GPU_LABELS[base];
  const rtx = /^rtx[_-]?(\d+[a-z]*)$/.exec(base);
  if (rtx) return `RTX ${rtx[1].toUpperCase()}`;
  return base.replace(/[_-]+/g, " ").toUpperCase();
}

function vramFeatureSuffix(features: readonly string[] | undefined): string {
  if (!Array.isArray(features)) return "";
  for (const raw of features) {
    const m = /^vram(\d+)g$/i.exec(String(raw ?? "").trim());
    if (m) return ` ${m[1]}G`;
  }
  return "";
}

/**
 * Human-readable GPU / DCU summary derived from Slurm metadata (`slurmGpuTypes`, `features`,
 * `slurmGpusTotal`) when per-card telemetry (`node.gpus`) is empty. Skips `*_faulty` entries
 * unless all entries are faulty; appends VRAM size from `vram<N>g` when only 1 model entry exists.
 */
export function slurmModelSummary(
  node: Pick<NodeSnapshot, "slurmGpuTypes" | "slurmGpusTotal" | "features"> & { gpus?: GpuMetric[] }
): string {
  const vram = vramFeatureSuffix(node.features);
  const rawTypes = node.slurmGpuTypes;
  if (rawTypes && typeof rawTypes === "object") {
    const healthy: Array<[string, number]> = [];
    const faulty: Array<[string, number]> = [];
    for (const [k, v] of Object.entries(rawTypes)) {
      const count = typeof v === "number" && Number.isFinite(v) ? Math.floor(v) : 0;
      if (count <= 0) continue;
      const lower = k.trim().toLowerCase();
      if (!lower) continue;
      if (lower.endsWith("_faulty")) faulty.push([k, count]);
      else healthy.push([k, count]);
    }
    const selected = healthy.length > 0 ? healthy : faulty;
    if (selected.length > 0) {
      const merged = new Map<string, number>();
      for (const [k, count] of selected) {
        const label = formatSlurmGpuType(k);
        if (!label) continue;
        merged.set(label, (merged.get(label) ?? 0) + count);
      }
      const entries = [...merged.entries()];
      if (entries.length === 1) {
        const [label, count] = entries[0];
        const suffix = vram && !/\b\d+GB?$/i.test(label) ? vram : "";
        return `${count}× ${label}${suffix}`;
      }
      if (entries.length > 1) {
        return entries.map(([label, count]) => `${count}× ${label}`).join(" + ");
      }
    }
  }

  const featSet = new Set((node.features ?? []).map((f) => String(f ?? "").trim().toLowerCase()));
  let fallbackModel = "";
  if (featSet.has("bw1000") || featSet.has("gfx936")) fallbackModel = "Hygon BW1000";
  else if (featSet.has("k100")) fallbackModel = "Hygon K100";
  else if (featSet.has("z100")) fallbackModel = "Hygon Z100";
  else if (featSet.has("dcu")) fallbackModel = "Hygon DCU";

  if (!fallbackModel) return "";
  const suffix = vram && !/\b\d+GB?$/i.test(fallbackModel) ? vram : "";
  const total =
    typeof node.slurmGpusTotal === "number" && Number.isFinite(node.slurmGpusTotal) && node.slurmGpusTotal > 0
      ? Math.floor(node.slurmGpusTotal)
      : 0;
  return total > 0 ? `${total}× ${fallbackModel}${suffix}` : `${fallbackModel}${suffix}`;
}

/** True when SSH CPU telemetry is configured (so `cpu == null` means waiting for a reading). */
export function hasSshCpuTelemetry(node: Pick<NodeSnapshot, "ssh" | "capabilities">): boolean {
  return Boolean(node.ssh) && node.capabilities?.telemetryCpu !== false;
}

/** Static host CPU / RAM capacity advertised by Slurm (`scontrol`), e.g. `"Slurm 64 核 / 256 GiB"`. */
export function slurmHostCapacityText(node: Pick<NodeSnapshot, "slurmCpusTotal" | "slurmMemTotalMiB">): string {
  const cpus =
    typeof node.slurmCpusTotal === "number" && Number.isFinite(node.slurmCpusTotal) && node.slurmCpusTotal > 0
      ? Math.round(node.slurmCpusTotal)
      : null;
  const memMiB =
    typeof node.slurmMemTotalMiB === "number" && Number.isFinite(node.slurmMemTotalMiB) && node.slurmMemTotalMiB > 0
      ? node.slurmMemTotalMiB
      : null;
  const memText =
    memMiB !== null ? (memMiB >= 1024 ? `${Math.round(memMiB / 1024)} GiB` : `${Math.round(memMiB)} MiB`) : null;
  if (cpus !== null && memText !== null) return `Slurm ${cpus} 核 / ${memText}`;
  if (cpus !== null) return `Slurm ${cpus} 核`;
  if (memText !== null) return `Slurm ${memText} 内存`;
  return "";
}

/** Card footer fallback when `node.cpu` is null: never "主机指标等待中" without SSH CPU telemetry. */
export function hostMetricsFallback(
  node: Pick<NodeSnapshot, "ssh" | "capabilities" | "channels" | "slurmCpusTotal" | "slurmMemTotalMiB">
): { text: string; title?: string } {
  if (node.channels?.cpu?.error) {
    return { text: "主机指标异常", title: node.channels.cpu.error };
  }
  if (!hasSshCpuTelemetry(node)) {
    const cap = slurmHostCapacityText(node);
    if (cap) return { text: cap, title: "未配置 SSH 主机遥测，显示 Slurm 上报的静态容量" };
    return { text: "无 SSH 主机遥测", title: "未配置 SSH 主机采集通道" };
  }
  return { text: "主机指标等待中" };
}

/** Empty GPU strip copy for a Slurm-only node (`status.state === "slurm"`). */
export function slurmEmptyGpuText(
  node: Pick<NodeSnapshot, "slurmReason">,
  status: Pick<NodeStatus, "alert" | "label">
): string {
  if (status.alert) {
    const reason = cleanSlurmReason(node.slurmReason);
    return reason ? `${status.label}（${reason}），未配置 SSH 遥测` : `${status.label}，未配置 SSH 遥测`;
  }
  return "仅 Slurm 调度（未配置 SSH 逐卡遥测）";
}

export interface NodeAgg {
  total: number;
  /**
   * GPUs that are neither fault-masked nor statically masked in the host config — the same
   * population as the hub's `summary.totalGpus` and the jobs picker (what "N/M 空闲" counts against).
   */
  usable: number;
  idle: number;
  /** Light-occupied cards (external process within the availability threshold) — schedulable, neutral. */
  light: number;
  /**
   * Largest real-time free VRAM among usable cards that Slurm can still be handed (not masked, not
   * excluded, not drained) and that report a total. Null = no such reading (standby, no telemetry).
   */
  maxFreeMiB: number | null;
  busy: number;
  hot: number;
  /** Masked cards: any static host-config mask (fault or manual reason) or a hardware_fault drain. */
  faulty: number;
  /** Operator-excluded cards (manual_exclude drain). */
  excluded: number;
  rogue: number;
  zombie: number;
  avgUtil: number;
  maxTempC: number | null;
  hottestIndex: number | null;
  powerW: number;
  powerLimitW: number;
  hasPower: boolean;
}

export function nodeAgg(gpus: GpuMetric[]): NodeAgg {
  let idle = 0;
  let light = 0;
  let maxFreeMiB: number | null = null;
  let busy = 0;
  let hot = 0;
  let faulty = 0;
  let excluded = 0;
  let rogue = 0;
  let zombie = 0;
  let utilSum = 0;
  let utilCount = 0;
  let maxTempC: number | null = null;
  let hottestIndex: number | null = null;
  let powerW = 0;
  let powerLimitW = 0;
  let hasPower = false;
  for (const g of gpus) {
    const role = gpuRole(g);
    if (role.mask === "fault" || role.staticMask) {
      faulty += 1;
      continue; // a masked card never counts as capacity, idle, busy or hot
    }
    if (role.mask === "manual") excluded += 1;
    if (role.rogue) rogue += 1;
    if (role.zombie) zombie += 1;
    if (role.lightOccupied) light += 1;
    else if (role.idle) idle += 1;
    if (!role.mask && !g.drained && role.freeMiB !== null && (maxFreeMiB === null || role.freeMiB > maxFreeMiB)) {
      maxFreeMiB = role.freeMiB;
    }
    if (isGpuBusy(g)) busy += 1;
    utilSum += effectiveGpuUtil(g);
    utilCount += 1;
    if (g.tempC !== null && g.tempC !== undefined) {
      if (g.tempC >= TEMP_HOT_C) hot += 1;
      if (maxTempC === null || g.tempC > maxTempC) {
        maxTempC = g.tempC;
        hottestIndex = g.index;
      }
    }
    if (g.powerW !== null && g.powerW !== undefined) {
      hasPower = true;
      powerW += g.powerW;
      powerLimitW += g.powerLimitW ?? 0;
    }
  }
  return {
    total: gpus.length,
    usable: gpus.length - faulty,
    idle,
    light,
    maxFreeMiB,
    busy,
    hot,
    faulty,
    excluded,
    rogue,
    zombie,
    avgUtil: utilCount ? utilSum / utilCount : 0,
    maxTempC,
    hottestIndex,
    powerW,
    powerLimitW,
    hasPower,
  };
}

/** Where the node is collected from: local runner, SSH alias, or user@host. */
export function nodeTarget(node: NodeSnapshot): { label: string; local: boolean } {
  if (node.ssh?.local) return { label: "本机直采", local: true };
  if (node.ssh?.alias) return { label: node.ssh.alias, local: false };
  if (node.ssh?.host) {
    return { label: `${node.ssh.user ? `${node.ssh.user}@` : ""}${node.ssh.host}`, local: false };
  }
  return { label: node.provider, local: false };
}

export function canCopySsh(node: NodeSnapshot): boolean {
  const hint = node.ssh?.commandHint;
  return Boolean(hint) && !node.ssh?.local && hint !== "local";
}
