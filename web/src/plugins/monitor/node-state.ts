import {
  CircleDashed,
  Moon,
  Radio,
  Snowflake,
  TimerOff,
  TriangleAlert,
  Unplug,
  type LucideIcon,
} from "lucide-react";
import type { DotTone } from "../../components/ui/StatusDot";
import { gpuRole, type GpuMask } from "../../lib/fleet";
import { formatDuration, isNodeStale, percentOf, TEMP_HOT_C, TEMP_WARM_C } from "../../lib/format";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import type { GpuMetric, NodeSnapshot } from "../../types";

/** True while this browser is not receiving live pushes (manual pause or auto-standby). */
export function isStreamFrozen(ctx: AppRuntimeContext): boolean {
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
  | "error";

export interface NodeStatus {
  state: NodeState;
  label: string;
  /** Optional detail line (error text, stale age). */
  detail: string;
  tone: DotTone;
  icon: LucideIcon;
  /** Node-level problem (collector error, reconnecting, stale). */
  alert: boolean;
}

/**
 * Single source of truth for a node's live state, shared by cards, list rows, filters, the
 * summary band and the drawer — so every surface tells the same story.
 */
export function deriveNodeStatus(node: NodeSnapshot, now: number, streamFrozen: boolean): NodeStatus {
  const channels = Object.values(node.channels ?? {});
  const errored = channels.find((c) => c.state === "error" || c.state === "nvml-error");

  if (streamFrozen) {
    return {
      state: "frozen",
      label: "读数冻结",
      detail: "采集已暂停，显示最后一次读数",
      tone: "standby",
      icon: Snowflake,
      alert: false,
    };
  }

  if (errored) {
    return {
      state: "error",
      label: errored.state === "nvml-error" ? "NVML 异常" : "采集异常",
      detail: errored.error || "采集通道报告错误",
      tone: "crit",
      icon: TriangleAlert,
      alert: true,
    };
  }

  if (channels.some((c) => c.state === "reconnecting")) {
    const err = channels.find((c) => c.state === "reconnecting" && c.error)?.error ?? "";
    return {
      state: "reconnecting",
      label: "重连中",
      detail: err || "SSH 连接中断，正在自动重连",
      tone: "warn",
      icon: Unplug,
      alert: true,
    };
  }

  const connected = channels.some((c) => c.state === "connected");
  if (!connected && channels.length > 0 && channels.every((c) => c.state === "idle")) {
    return {
      state: "standby",
      label: "待机节能",
      detail: "无人查看时已释放 SSH 采集，有人打开看板即自动唤醒",
      tone: "standby",
      icon: Moon,
      alert: false,
    };
  }

  if (!connected) {
    return {
      state: "connecting",
      label: "连接中",
      detail: "正在建立采集通道…",
      tone: "off",
      icon: CircleDashed,
      alert: false,
    };
  }

  if (isNodeStale(node.updatedAt, now)) {
    return {
      state: "stale",
      label: "数据过期",
      detail: `已 ${formatDuration(now - node.updatedAt)} 未收到新读数`,
      tone: "warn",
      icon: TimerOff,
      alert: true,
    };
  }

  return { state: "live", label: "在线", detail: "", tone: "ok", icon: Radio, alert: false };
}

/** Readings shown but not current (render muted). */
export function isMuted(status: NodeStatus): boolean {
  return status.state === "frozen" || status.state === "standby" || status.state === "stale";
}

/** No trustworthy reading at all (render hatched). */
export function isOffline(status: NodeStatus): boolean {
  return status.state === "error" || status.state === "reconnecting" || status.state === "connecting";
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU view model — the matrix encoding
//   water level  = VRAM occupancy        (stable, "nearly full" reads as a full tank)
//   water colour = compute load, 5 steps (level 0 = memory held but compute idle)
//   dashed green = idle (backend rule: no process, util ≤ 5 %, VRAM ≤ 500 MiB)
//   amber edge   = VRAM ≥ 90 %           flame = core ≥ 82 °C
// ─────────────────────────────────────────────────────────────────────────────

export const VRAM_FULL_PCT = 90;
export const VRAM_CRIT_PCT = 97;

export type WaterLevel = 0 | 1 | 2 | 3 | 4;

export function utilLevel(util: number): WaterLevel {
  if (util >= 90) return 4;
  if (util >= 70) return 3;
  if (util >= 40) return 2;
  if (util >= 10) return 1;
  return 0;
}

export const LEVEL_LABEL: Record<WaterLevel, string> = {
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
  level: WaterLevel;
  idle: boolean;
  busy: boolean;
  vramFull: boolean;
  hot: boolean;
  warm: boolean;
  /** Scheduling overlay (see lib/fleet.ts): fault / manual exclusion, rogue process, zombie. */
  mask: GpuMask;
  rogue: boolean;
  zombie: boolean;
  stalledMinutes: number;
}

export function gpuView(g: GpuMetric): GpuView {
  const util = Math.max(0, Math.min(100, Math.round(g.util ?? 0)));
  const memPct = Math.round(percentOf(g.memUsedMiB, g.memTotalMiB) * 10) / 10;
  const tempC = g.tempC === null || g.tempC === undefined ? null : Math.round(g.tempC);
  const role = gpuRole(g);
  const faulty = role.mask === "fault";
  return {
    index: g.index,
    model: shortGpuName(g.name),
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
    zombie: role.zombie,
    stalledMinutes: role.stalledMinutes,
  };
}

/** Same rule as the backend summary: busy = util ≥ 30 % or has compute processes. */
export function isGpuBusy(g: GpuMetric): boolean {
  return (g.util ?? 0) >= 30 || (g.processes?.length ?? 0) > 0;
}

/** Short state word for a GPU, used by the peek header and the drawer sub-line. */
export function gpuStateWord(v: GpuView): string {
  if (v.mask === "fault") return "故障屏蔽";
  if (v.mask === "manual") return "已排除";
  if (v.zombie) return "僵尸卡";
  if (v.rogue) return "野进程";
  if (v.idle) return "空闲";
  return LEVEL_LABEL[v.level];
}

/** GPUs sorted by index; identity colour slot = position in this list. */
export function sortedGpus(node: NodeSnapshot): GpuMetric[] {
  return [...node.gpus].sort((a, b) => a.index - b.index);
}

/** "NVIDIA GeForce RTX 4090" → "RTX 4090"; "Tesla V100-SXM2-16GB" → "V100 16GB". */
export function shortGpuName(name: string): string {
  const s = name
    .replace(/^NVIDIA\s+/i, "")
    .replace(/^GeForce\s+/i, "")
    .replace(/^Tesla\s+/i, "")
    .replace(/-(SXM\d?|PCIE)-/i, " ")
    .replace(/\s+/g, " ")
    .trim();
  return s || name;
}

/** Model summary in index order: "8× RTX 3090", "2× RTX 4090 · 2× RTX 5090". */
export function modelSummary(gpus: GpuMetric[]): string {
  const counts = new Map<string, number>();
  for (const g of gpus) {
    const m = shortGpuName(g.name);
    counts.set(m, (counts.get(m) ?? 0) + 1);
  }
  return [...counts.entries()].map(([m, n]) => (n > 1 ? `${n}× ${m}` : m)).join(" · ");
}

export interface NodeAgg {
  total: number;
  /**
   * GPUs that are neither fault-masked nor statically masked in the host config — the same
   * population as the hub's `summary.totalGpus` and the jobs picker (what "N/M 空闲" counts against).
   */
  usable: number;
  idle: number;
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
    if (role.idle) idle += 1;
    if (isGpuBusy(g)) busy += 1;
    utilSum += g.util ?? 0;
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
