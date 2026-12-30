// Visual GPU picker — pure logic shared by the candidate chart, the stash and the launch panel.
// Mirrors the backend contract (rexp/hub/kernel/contracts.py SubmitJobSpec + schedulers/slurm.py
// build_sbatch_argv / build_constraint_expr) so the live flag preview is exactly what gets sent.
// No React / DOM imports: this module is unit-tested under plain Node (web/test/picker.test.ts).
import {
  CAPABILITY_FEATURES,
  DRAIN_PREFIX,
  featureLabel,
  gibText,
  gpuRole,
  gpuTypeFeatures,
  gpuTypeKey,
  gpuTypeLabel,
  isFaultyGpuType,
  isPerTypeFeature,
  nodeZone,
  normalizeSlurmStates,
  partitionZone,
  slurmNodeName,
} from "../../lib/fleet";
import { formatMiB } from "../../lib/format";
import type { GpuMetric, JobCapabilities, NodeSnapshot, SlurmCapNode, SlurmDrainedGpu, ZoneId } from "../../types";
import { isBorrowedFromFree } from "./preemption-model";

export const MAX_PICK_GPUS = 8;

export interface PickerState {
  /** Required capability features (`--constraint=a&b`). */
  features: string[];
  /** Forbidden features (`--constraint=…&!c`). */
  excludeFeatures: string[];
  gpuType: string | null;
  gpuCount: number;
  partition: string | null;
  /** Pinned node (`--nodelist`). Single pin: a single-node job runs on exactly one machine. */
  pin: string | null;
  excludeNodes: string[];
  /**
   * Real-time free VRAM a card must have (GiB); null / ≤ 0 = no filter. Slurm has no such flag:
   * submit turns it into `--exclude` of the machines it rules out (`freeVramExcludes`).
   */
  minFreeVramGiB: number | null;
}

export const EMPTY_PICK: PickerState = {
  features: [],
  excludeFeatures: [],
  gpuType: null,
  gpuCount: 1,
  partition: null,
  pin: null,
  excludeNodes: [],
  minFreeVramGiB: null,
};

/** Presets of the 实时显存 row (GiB); anything else is typed in the custom box. */
export const FREE_VRAM_PRESETS: readonly number[] = [8, 12, 16, 24, 30];

/** The active free-VRAM threshold in MiB (0 = no filter). */
export function minFreeMiB(pick: Pick<PickerState, "minFreeVramGiB">): number {
  const g = Number(pick.minFreeVramGiB);
  return Number.isFinite(g) && g > 0 ? g * 1024 : 0;
}

/**
 * `light` = 轻占用: an external process sits on the card but within the hub's availability
 * threshold — not drained, Slurm may allocate it, so it counts as schedulable capacity.
 */
export type CellState = "idle" | "light" | "busy" | "rogue" | "drained";

export interface CandidateCell {
  /** Physical index, or a negative placeholder key for cells synthesised from Slurm counts. */
  physical: number;
  slurm: number | null;
  type: string;
  state: CellState;
  /** Owner / reason line for the cell tooltip. */
  note: string;
  /**
   * VRAM a new job would find (MiB): total − used for idle / light / busy cards, the full card for a
   * free-card borrower (`BORROWED_FROM_FREE` — it is frozen out as soon as a Slurm job lands),
   * null for cells synthesised from Slurm counters (no reading).
   */
  freeMiB: number | null;
  /** Card VRAM total (MiB); null when unknown (synthetic cell, no reported total). */
  totalMiB: number | null;
  /** No per-card telemetry: drawn from Slurm's own counters (standby / Slurm-only host). */
  synthetic?: boolean;
}

export type StashKind =
  | "excludedNode"
  | "notPinned"
  | "partition"
  | "missingFeature"
  | "forbiddenFeature"
  | "gpuType"
  | "typeFeature"
  | "capacity"
  | "down"
  /** Free-VRAM filter on, but no live per-card readings (standby / Slurm-only / collector down). */
  | "noTelemetry"
  /** Free-VRAM filter on, and no card in scope even has that much VRAM in total. */
  | "freeVram";

export interface StashReason {
  kind: StashKind;
  text: string;
  /** `typeFeature`: the required-feature list that lifts this block (drops what no card type here has). */
  relaxFeatures?: string[];
}

export interface Candidate {
  name: string;
  nodeId: string | null;
  displayName: string;
  zone: ZoneId;
  partitions: string[];
  features: string[];
  state: string[];
  /** Usable GRES types only: faulty-named types dropped, hardware_fault drains subtracted. */
  gpuTypes: Record<string, number>;
  /** Slurm-managed cards of the requested type (all types when none is chosen). */
  total: number;
  /** Free right now — idle in telemetry AND schedulable in Slurm. */
  available: number;
  /** Slurm's own count (can over-state when a rogue process sits on an "unallocated" card). */
  slurmAvailable: number;
  /** Cards of the requested type held by a process started outside Slurm (野进程). */
  rogue: number;
  /** Light-occupied cards in scope (external process within the availability threshold; schedulable). */
  light: number;
  /**
   * Free-VRAM filter on: light-occupied cards in scope whose free VRAM is below the threshold.
   * Slurm may still hand one of them to the job — the launch panel says so.
   */
  lightBelow: number;
  /** Largest free VRAM among schedulable (idle / light) cards in scope, MiB; null without readings. */
  maxFreeMiB: number | null;
  /** Fault-masked cards on this host (never offered). */
  masked: number;
  /** Per-card telemetry took part; false = Slurm counters only (no GPUs reported / standby / type names differ). */
  telemetry: boolean;
  /**
   * No card type was chosen, and only these models on this heterogeneous host satisfy the
   * precision / VRAM tags. Slurm's `--constraint` is node-level, so the job may still land on
   * another model unless a type is picked — the UI says so.
   */
  typeHint: string[] | null;
  cells: CandidateCell[];
  pinned: boolean;
  fits: boolean;
  reasons: StashReason[];
  /** Per-project reservation of this machine (`slurm_reserve_node`); null = open to every project. */
  reservation: NodeReservationTag | null;
  /** Enroot + Pyxis container jobs: true / false once probed, null = unknown or an older Hub. */
  container?: boolean | null;
}

export interface NodeReservationTag {
  project: string;
  /** Tooltip: who reserved it, when, and the note. */
  title: string;
}

/**
 * The project a capabilities node is reserved for: `reservedProject` wins, the full `reservation`
 * record fills in the rest. Older hubs send neither → null.
 */
export function nodeReservation(cn: Pick<SlurmCapNode, "reservedProject" | "reservation">): NodeReservationTag | null {
  const clean = (v: unknown) => (typeof v === "string" ? v.replace(/\s+/g, " ").trim() : "");
  const rec = cn.reservation && typeof cn.reservation === "object" ? cn.reservation : null;
  const project = clean(cn.reservedProject) || clean(rec?.project);
  if (!project) return null;
  const by = clean(rec?.reservedBy);
  const at = clean(rec?.reservedAt);
  const note = clean(rec?.note);
  const title = [
    `已预留给项目 ${project}：其他项目按分区提交时自动避开，显式固定到这台机器会被拒绝`,
    by || at ? `预留人 ${by || "未知"}${at ? `，${at}` : ""}` : "",
    note ? `备注：${note}` : "",
  ]
    .filter(Boolean)
    .join("\n");
  return { project, title };
}

/**
 * Whole-node states that can never start a job right now. A node-level DRAIN / DRAINING /
 * DRAINED takes the entire machine out of the pool; a single-GPU drain only marks the node
 * DEGRADED, which stays schedulable (its drained card is simply not offered). States are
 * normalised first (`idle*` → IDLE + NOT_RESPONDING, `MIXED+DRAIN` → MIXED, DRAIN).
 * Kept in sync with the hub's `_UNAVAILABLE_NODE_STATES` (rexp/hub/plugins/schedulers/slurm.py),
 * plus `INVALID` (the long spelling of `INVAL`).
 */
export const BAD_NODE_STATES: ReadonlySet<string> = new Set([
  "DOWN",
  "DRAIN",
  "DRAINING",
  "DRAINED",
  "FAIL",
  "FAILING",
  "NOT_RESPONDING",
  "POWERED_DOWN",
  "POWERING_DOWN",
  "POWER_DOWN",
  "FUTURE",
  "UNKNOWN",
  "OFFLINE",
  "REBOOT_REQUESTED",
  "REBOOT_ISSUED",
  "MAINTENANCE",
  "INVAL",
  "INVALID",
  "ERROR",
]);
const DRAIN_NODE_STATES = new Set(["DRAIN", "DRAINING", "DRAINED"]);

/**
 * Canonical GPU model key: lower-case alphanumerics, vendor / series prefix, memory size and
 * packaging dropped, a trailing "super" folded to "s" — so "RTX 4090", "rtx4090" and "4090"
 * agree, "NVIDIA H100 80GB HBM3" equals "h100", while "rtx4090d" stays a different model.
 */
export function normalizeGpuType(t: string): string {
  return gpuTypeKey(t)
    .replace(/^(nvidia|geforce|tesla)+/, "")
    .replace(/^(rtx|gtx)/, "")
    .replace(/super$/, "s");
}

/** Memory size spelled in a type / model name ("a100_80g", "A100-SXM4-80GB") in GB, if any. */
function memTag(t: string): number | null {
  const m = /[-_\s](\d{1,3})\s*g(?:i?b)?(?![a-z0-9])/i.exec(` ${t} `);
  return m ? Number(m[1]) : null;
}

/** Exact model match after normalisation (never a prefix match); differing memory sizes never match. */
export function typeMatches(key: string, type: string): boolean {
  const a = normalizeGpuType(key);
  if (a === "" || a !== normalizeGpuType(type)) return false;
  const ma = memTag(key);
  const mb = memTag(type);
  return ma === null || mb === null || ma === mb;
}

function isFaultDrain(d: SlurmDrainedGpu): boolean {
  return String(d.reason ?? "")
    .toLowerCase()
    .startsWith(DRAIN_PREFIX.fault);
}

function drainOfType(d: SlurmDrainedGpu, type: string, single: boolean): boolean {
  return d.gpuType ? d.gpuType === type || typeMatches(d.gpuType, type) : single;
}

/**
 * GRES types that can actually run work on a node: types named as broken hardware are dropped,
 * `hardware_fault:` drains are subtracted, and a type left with zero cards vanishes.
 */
export function usableGpuTypes(cn: Pick<SlurmCapNode, "gpuTypes" | "drainedGpus">): Record<string, number> {
  const entries = Object.entries(cn.gpuTypes ?? {}).filter(([, n]) => typeof n === "number" && n > 0);
  const single = entries.length <= 1;
  const drained = cn.drainedGpus ?? [];
  const out: Record<string, number> = {};
  for (const [t, n] of entries) {
    if (isFaultyGpuType(t)) continue;
    const fault = drained.filter((d) => isFaultDrain(d) && drainOfType(d, t, single)).length;
    const usable = Math.max(0, n - fault);
    if (usable > 0) out[t] = usable;
  }
  return out;
}

/** GPU type chips the picker offers: Slurm types with cards, never a faulty-named type. */
export function offeredGpuTypes(caps: JobCapabilities | null): JobCapabilities["gpuTypes"] {
  return (caps?.gpuTypes ?? []).filter((t) => t.total > 0 && !isFaultyGpuType(t.name));
}

/**
 * Cells drawn from Slurm counters when there is no per-card telemetry to look at: free cards
 * first, then drained, then allocated — the same packing the telemetry bar uses.
 */
function syntheticCells(total: number, available: number, drained: number, type: string): CandidateCell[] {
  const free = Math.max(0, Math.min(available, total));
  const out = Math.max(0, Math.min(drained, total - free));
  return Array.from({ length: Math.max(0, total) }, (_, i) => {
    const state: CellState = i < free ? "idle" : i < free + out ? "drained" : "busy";
    const note = state === "idle" ? "Slurm 未分配（无逐卡遥测）" : state === "drained" ? "Slurm 已撤下" : "Slurm 已分配";
    return { physical: -(i + 1), slurm: null, type, state, note, freeMiB: null, totalMiB: null, synthetic: true };
  });
}

function cellFor(g: GpuMetric): CandidateCell | null {
  const role = gpuRole(g);
  if (role.mask === "fault" || role.staticMask) return null; // not a Slurm card at all
  const type = gpuTypeKey(g.name);
  const totalMiB = Number(g.memTotalMiB) > 0 ? Number(g.memTotalMiB) : null;
  const base = { physical: g.index, slurm: g.slurmIndex ?? null, type, freeMiB: role.freeMiB, totalMiB };
  if (g.drained || role.mask === "manual") {
    return { ...base, state: "drained", note: role.drainKind === "external" ? `野进程占用后已撤下${role.rogueUser ? `（${role.rogueUser}）` : ""}` : "已手动排除" };
  }
  if (role.job) return { ...base, state: "busy", note: `#${role.job.id} ${role.job.name}${role.job.user ? `（${role.job.user}）` : ""}` };
  if (role.rogue) return { ...base, state: "rogue", note: `野进程（${role.rogueUser ?? "未知用户"}）` };
  if (role.lightOccupied) {
    const who = [role.lightProcess, role.lightUser].filter(Boolean).join(" / ");
    const free = role.freeMiB !== null ? `，剩 ${formatMiB(role.freeMiB)} GiB` : "";
    return { ...base, state: "light", note: `轻占用${free}${who ? `，${who}` : ""}，Slurm 可调度` };
  }
  if (role.idle) return { ...base, state: "idle", note: "空闲" };
  // A managed borrower on a card Slurm never allocated (BORROWED_FROM_FREE / `preempt_borrower`)
  // does not block Slurm: the Prolog freezes it and hands the card over as soon as a job lands —
  // with its whole VRAM, so the free figure is the card's total.
  if (isBorrowedFromFree(g)) {
    return { ...base, freeMiB: totalMiB, state: "idle", note: "空闲：借卡任务临时占用，Slurm 作业到达即归还" };
  }
  return { ...base, state: "busy", note: (g.processes ?? [])[0]?.name ?? "使用中" };
}

/** A cell a new job can land on now: idle or light-occupied, with enough free VRAM when filtered. */
export function cellQualifies(cell: CandidateCell, minMiB: number): boolean {
  if (cell.state !== "idle" && cell.state !== "light") return false;
  return minMiB <= 0 || (cell.freeMiB !== null && cell.freeMiB >= minMiB);
}

/** Machines with each feature (for the chip counters). */
export function featureMachineCounts(caps: JobCapabilities | null): Record<string, number> {
  const out: Record<string, number> = {};
  for (const n of caps?.nodes ?? []) for (const f of new Set(n.features)) out[f] = (out[f] ?? 0) + 1;
  return out;
}

const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);

export function evaluate(
  caps: JobCapabilities | null,
  nodes: NodeSnapshot[],
  pick: PickerState
): { hits: Candidate[]; waiting: Candidate[]; stash: Candidate[] } {
  const bySlurm = new Map<string, NodeSnapshot>();
  for (const n of nodes) bySlurm.set(slurmNodeName(n), n);
  const need = effectiveGpuCount(pick);
  const minMiB = minFreeMiB(pick);
  const perTypeReq = pick.features.filter(isPerTypeFeature).map((f) => f.toLowerCase());
  const typeTable = caps?.gpuTypeFeatures ?? null;
  const featuresOf = (t: string) => gpuTypeFeatures(t, typeTable);
  // Unknown model (no table entry, no architecture guess): trust the node-level features.
  const satisfies = (t: string) => {
    const tf = featuresOf(t);
    return tf === null || perTypeReq.every((f) => tf.includes(f));
  };

  const all: Candidate[] = (caps?.nodes ?? []).map((cn: SlurmCapNode) => {
    const snap = bySlurm.get(cn.name) ?? null;
    const gpus = snap ? [...snap.gpus].sort((a, b) => a.index - b.index) : [];
    const rawTypes = Object.entries(cn.gpuTypes ?? {}).filter(([, n]) => typeof n === "number" && n > 0);
    const typed = rawTypes.length > 0;
    const usable = usableGpuTypes(cn);
    const usableNames = Object.keys(usable);
    const single = rawTypes.length <= 1;
    const drained = cn.drainedGpus ?? [];

    // Which card types of this node the request can land on (null = untyped node, count everything).
    const scope: string[] | null = !typed
      ? pick.gpuType
        ? []
        : null
      : pick.gpuType
        ? usable[pick.gpuType] > 0
          ? [pick.gpuType]
          : []
        : usableNames;
    const fitting: string[] | null = scope === null ? null : perTypeReq.length ? scope.filter(satisfies) : scope;
    const narrowed = scope !== null && fitting !== null && fitting.length < scope.length && fitting.length > 0;
    // Any per-type narrowing filters the cells — including "no model fits", so a blocked node never
    // shows its unrelated cards as capacity.
    const filtered = Boolean(pick.gpuType) || (scope !== null && fitting !== null && fitting.length < scope.length);

    const faultDrainsAll = drained.filter(isFaultDrain).length;
    const typeTotal = Math.max(0, fitting === null ? cn.gpusTotal - faultDrainsAll : sum(fitting.map((t) => usable[t] ?? 0)));

    // Slurm's free count for the scope: the hub's exact per-type figure when present, otherwise the
    // node figure minus whatever Slurm may still count as free on faulty-named types, clamped.
    const perType = cn.availableGpuTypes;
    let faultyFree = 0;
    for (const [t, n] of rawTypes) {
      if (!isFaultyGpuType(t)) continue;
      faultyFree +=
        typeof perType?.[t] === "number" ? perType[t] : Math.max(0, n - drained.filter((d) => drainOfType(d, t, single)).length);
    }
    let rawSlurmAvailable: number;
    if (fitting === null) rawSlurmAvailable = cn.availableGpus - faultyFree;
    else if (fitting.length === 0) rawSlurmAvailable = 0;
    else if (perType && fitting.every((t) => typeof perType[t] === "number")) rawSlurmAvailable = sum(fitting.map((t) => perType[t]));
    else if (fitting.length === usableNames.length) rawSlurmAvailable = cn.availableGpus - faultyFree;
    else rawSlurmAvailable = Math.min(cn.availableGpus - faultyFree, typeTotal);
    const slurmAvailable = Math.max(0, Math.min(rawSlurmAvailable, typeTotal));

    const maskedGpus = gpus.filter((g) => {
      const r = gpuRole(g);
      return r.mask === "fault" || r.staticMask;
    });
    const inFitting = (type: string) => fitting === null || fitting.some((t) => typeMatches(type, t));
    let cells = gpus.map(cellFor).filter((c): c is CandidateCell => c !== null);
    if (filtered) cells = cells.filter((c) => inFitting(c.type));
    // A requested model whose only cards here are fault-masked must stay at zero — it may never be
    // "resurrected" through the Slurm-counter fallback below.
    const maskedOfType = filtered ? maskedGpus.filter((g) => inFitting(gpuTypeKey(g.name))).length : maskedGpus.length;

    // Telemetry only narrows Slurm's figure when this host really reports cards of the requested
    // type. No GPUs at all (standby, Slurm-only host), a model name that does not line up with the
    // GRES type, or a host collecting only a `gpuFilter` subset fall back to Slurm's counters.
    const hasTelemetry = Boolean(snap && gpus.length > 0);
    const typeNamesDiffer = filtered && typeTotal > 0 && cells.length === 0 && maskedOfType === 0;
    const partialTelemetry = Boolean(snap?.gpuFilter) && cells.length < typeTotal;
    const telemetry = hasTelemetry && !typeNamesDiffer && !partialTelemetry;
    if (!telemetry) {
      const drainedInScope = drained.filter(
        (d) => !isFaultDrain(d) && (fitting === null || fitting.some((t) => drainOfType(d, t, single)))
      ).length;
      const label = pick.gpuType ?? (fitting && fitting.length === 1 ? fitting[0] : "gpu");
      cells = syntheticCells(typeTotal, slurmAvailable, drainedInScope, label);
    }

    const total = telemetry ? cells.length : typeTotal;
    // Schedulable now = idle or light-occupied (and, with the free-VRAM filter on, enough free VRAM).
    const telemetryIdle = cells.filter((c) => cellQualifies(c, minMiB)).length;
    const rogue = telemetry ? cells.filter((c) => c.state === "rogue").length : 0;
    const lightCells = telemetry ? cells.filter((c) => c.state === "light") : [];
    const lightBelow = minMiB > 0 ? lightCells.filter((c) => c.freeMiB === null || c.freeMiB < minMiB).length : 0;
    const freeReadings = telemetry
      ? cells.filter((c) => (c.state === "idle" || c.state === "light") && c.freeMiB !== null).map((c) => c.freeMiB as number)
      : [];
    const maxFreeMiB = freeReadings.length ? Math.max(...freeReadings) : null;
    // Both must agree: Slurm thinks it is unallocated AND telemetry sees it idle (no rogue process).
    const available = telemetry ? Math.min(telemetryIdle, slurmAvailable) : slurmAvailable;
    // Live readings for the free-VRAM filter: a standby host may keep its last GPU list, but its
    // GPU channel is no longer connected — that is not "real time" (hub: evaluate_node_free_vram).
    const gpuChannel = snap?.channels?.gpu?.state;
    const liveVram = telemetry && !snap?.noGpu && (!gpuChannel || gpuChannel === "connected");
    const masked = hasTelemetry
      ? maskedGpus.length
      : faultDrainsAll + sum(rawTypes.filter(([t]) => isFaultyGpuType(t)).map(([, n]) => n));

    const reasons: StashReason[] = [];
    const state = normalizeSlurmStates(cn.state);
    if (state.some((s) => BAD_NODE_STATES.has(s))) {
      const drainedNode =
        state.some((s) => DRAIN_NODE_STATES.has(s)) && !state.some((s) => s === "DOWN" || s.startsWith("FAIL") || s === "NOT_RESPONDING");
      reasons.push({ kind: "down", text: drainedNode ? `整机排空 ${state.join("+")}` : `节点 ${state.join("+")}` });
    }
    if (pick.excludeNodes.includes(cn.name)) reasons.push({ kind: "excludedNode", text: "已手动排除这台机器" });
    if (pick.pin && pick.pin !== cn.name) reasons.push({ kind: "notPinned", text: `已固定到 ${pick.pin}` });
    if (pick.partition && !cn.partitions.includes(pick.partition)) {
      reasons.push({ kind: "partition", text: `不在分区 ${pick.partition}` });
    }
    const missing = pick.features.filter((f) => !cn.features.includes(f));
    if (missing.length) reasons.push({ kind: "missingFeature", text: `缺少 ${missing.map(featureLabel).join(" / ")}` });
    const forbidden = pick.excludeFeatures.filter((f) => cn.features.includes(f));
    if (forbidden.length) reasons.push({ kind: "forbiddenFeature", text: `带有已排除的 ${forbidden.map(featureLabel).join(" / ")}` });
    if (pick.gpuType && !(usable[pick.gpuType] > 0)) {
      const label = gpuTypeLabel(pick.gpuType);
      reasons.push({ kind: "gpuType", text: (cn.gpuTypes?.[pick.gpuType] ?? 0) > 0 ? `${label} 均为故障卡` : `没有 ${label}` });
    } else if (typed && fitting !== null && fitting.length === 0 && perTypeReq.length > 0 && missing.length === 0) {
      // The node carries every tag, but no single card model has all of them (e.g. FP4 + 24G).
      const candidatesForRelax = pick.gpuType ? [pick.gpuType] : usableNames;
      let best: string[] = [];
      for (const t of candidatesForRelax) {
        const tf = featuresOf(t) ?? perTypeReq;
        const ok = perTypeReq.filter((f) => tf.includes(f));
        if (ok.length > best.length) best = ok;
      }
      const lacking = perTypeReq.filter((f) => !best.includes(f));
      reasons.push({
        kind: "typeFeature",
        text: pick.gpuType
          ? `${gpuTypeLabel(pick.gpuType)} 不具备 ${lacking.map(featureLabel).join(" / ")}`
          : `没有同时具备 ${perTypeReq.map(featureLabel).join(" + ")} 的卡型`,
        relaxFeatures: pick.features.filter((f) => !isPerTypeFeature(f) || best.includes(f.toLowerCase())),
      });
    } else if (need > 0 && total < need) {
      reasons.push({ kind: "capacity", text: `最多 ${total} 张${pick.gpuType ? ` ${gpuTypeLabel(pick.gpuType)}` : ""}` });
    }
    // Free-VRAM filter: conservative. No live readings → out; no card in scope even has that much
    // VRAM in total → out (it can never qualify). A machine whose big-enough cards are merely busy
    // right now stays a candidate and waits in the queue like any other.
    if (minMiB > 0 && need > 0) {
      const gib = gibText(Number(pick.minFreeVramGiB));
      if (!liveVram) {
        reasons.push({ kind: "noTelemetry", text: "无实时显存遥测（待机/仅 Slurm 计数）" });
      } else {
        const totals = cells.map((c) => c.totalMiB).filter((t): t is number => t !== null);
        if (totals.length > 0 && totals.length === cells.length && Math.max(...totals) < minMiB) {
          reasons.push({ kind: "freeVram", text: `单卡显存最多 ${formatMiB(Math.max(...totals), 0)} GiB < ${gib} GiB` });
        }
      }
    }

    return {
      name: cn.name,
      nodeId: snap?.id ?? null,
      displayName: snap?.name ?? cn.name,
      zone: snap ? nodeZone(snap) : partitionZone(cn.partitions),
      partitions: cn.partitions,
      features: cn.features,
      state,
      gpuTypes: usable,
      total,
      available,
      slurmAvailable,
      rogue,
      light: lightCells.length,
      lightBelow,
      maxFreeMiB,
      masked,
      telemetry,
      typeHint: !pick.gpuType && narrowed && fitting ? fitting : null,
      cells,
      pinned: pick.pin === cn.name,
      fits: reasons.length === 0 && available >= need,
      reasons,
      reservation: nodeReservation(cn),
      container: typeof cn.containerSupported === "boolean" ? cn.containerSupported : null,
    };
  });

  // With the free-VRAM filter on, ties on availability go to the machine with the most free VRAM
  // on one schedulable card (nvitop's "most free memory first").
  const freeRank = (c: Candidate) => (minMiB > 0 ? (c.maxFreeMiB ?? -1) : 0);
  const order = (a: Candidate, b: Candidate) =>
    Number(b.pinned) - Number(a.pinned) ||
    b.available - a.available ||
    freeRank(b) - freeRank(a) ||
    b.total - a.total ||
    a.name.localeCompare(b.name);
  const eligible = all.filter((c) => c.reasons.length === 0);
  return {
    hits: eligible.filter((c) => c.fits).sort(order),
    waiting: eligible.filter((c) => !c.fits).sort(order),
    stash: all.filter((c) => c.reasons.length > 0).sort((a, b) => a.name.localeCompare(b.name)),
  };
}

/** Backend rule: a GPU type with count 0 means one card. The count is clamped to `0..MAX_PICK_GPUS`. */
export function effectiveGpuCount(pick: PickerState): number {
  const raw = Math.floor(Number(pick.gpuCount));
  const n = Number.isFinite(raw) ? Math.max(0, Math.min(MAX_PICK_GPUS, raw)) : 0;
  return pick.gpuType && n === 0 ? 1 : n;
}

/**
 * Machines the free-VRAM filter rules out (no live readings / cards too small), as Slurm
 * `--exclude` entries: Slurm itself knows nothing about free VRAM. A pinned machine is never
 * excluded (`--nodelist` and `--exclude` naming the same host would be rejected), nor one the user
 * already excluded.
 */
export function freeVramExcludes(pick: PickerState, stash: readonly Candidate[]): string[] {
  if (minFreeMiB(pick) <= 0) return [];
  return stash
    .filter((c) => !c.pinned && c.name !== pick.pin && !pick.excludeNodes.includes(c.name))
    .filter((c) => c.reasons.some((r) => r.kind === "noTelemetry" || r.kind === "freeVram"))
    .map((c) => c.name)
    .sort((a, b) => a.localeCompare(b));
}

/** `--exclude` list actually sent: the user's own exclusions, then the free-VRAM ones. */
export function effectiveExcludeNodes(pick: PickerState, extra: readonly string[] = []): string[] {
  return [...new Set([...pick.excludeNodes, ...extra])];
}

/**
 * The scheduling half of `build_sbatch_argv`, in the same order. `extraExclude` = machines the
 * free-VRAM filter rules out (`freeVramExcludes`), merged into `--exclude`.
 */
export function slurmFlags(pick: PickerState, extraExclude: readonly string[] = []): string[] {
  const flags: string[] = [];
  const exclude = effectiveExcludeNodes(pick, extraExclude);
  if (pick.partition) flags.push(`--partition=${pick.partition}`);
  if (pick.pin) flags.push(`--nodelist=${pick.pin}`);
  if (exclude.length) flags.push(`--exclude=${exclude.join(",")}`);
  const n = effectiveGpuCount(pick);
  if (n > 0) flags.push(pick.gpuType ? `--gres=gpu:${pick.gpuType}:${n}` : `--gres=gpu:${n}`);
  const constraint = [...pick.features, ...pick.excludeFeatures.map((f) => `!${f}`)].join("&");
  if (constraint) flags.push(`--constraint=${constraint}`);
  return flags;
}

// ─────────────────────────────────────────────────────────────────────────────
// Constraints that no longer exist (caps reloaded, a node left Slurm, a tag was removed)
// ─────────────────────────────────────────────────────────────────────────────

export type VanishedKind = "feature" | "excludeFeature" | "gpuType" | "partition" | "pin" | "excludeNode";

export interface VanishedConstraint {
  kind: VanishedKind;
  value: string;
}

/** Feature chips the condition panel renders (always-on capability tags + what the cluster reports). */
export function offeredFeatures(caps: JobCapabilities | null): string[] {
  const extra = [...(caps?.features.precision ?? []), ...(caps?.features.interconnect ?? [])];
  return [...new Set([...CAPABILITY_FEATURES, ...extra, ...(caps?.features.vram ?? [])])];
}

/**
 * Active conditions that the current capabilities no longer offer. They still shape the request
 * (and the flags), so the panel must show them as removable chips instead of hiding them.
 */
export function vanishedConstraints(caps: JobCapabilities | null, pick: PickerState): VanishedConstraint[] {
  if (!caps) return [];
  const out: VanishedConstraint[] = [];
  const chips = new Set(offeredFeatures(caps));
  for (const f of pick.features) if (!chips.has(f)) out.push({ kind: "feature", value: f });
  for (const f of pick.excludeFeatures) if (!chips.has(f)) out.push({ kind: "excludeFeature", value: f });
  if (pick.gpuType && !offeredGpuTypes(caps).some((t) => t.name === pick.gpuType)) out.push({ kind: "gpuType", value: pick.gpuType });
  if (pick.partition && !caps.partitions.includes(pick.partition)) out.push({ kind: "partition", value: pick.partition });
  const nodeNames = new Set(caps.nodes.map((n) => n.name));
  if (pick.pin && !nodeNames.has(pick.pin)) out.push({ kind: "pin", value: pick.pin });
  for (const n of pick.excludeNodes) if (!nodeNames.has(n)) out.push({ kind: "excludeNode", value: n });
  return out;
}

/** The pick with one vanished constraint removed. */
export function dropConstraint(pick: PickerState, c: VanishedConstraint): PickerState {
  switch (c.kind) {
    case "feature":
      return { ...pick, features: pick.features.filter((f) => f !== c.value) };
    case "excludeFeature":
      return { ...pick, excludeFeatures: pick.excludeFeatures.filter((f) => f !== c.value) };
    case "gpuType":
      return { ...pick, gpuType: null };
    case "partition":
      return { ...pick, partition: null };
    case "pin":
      return { ...pick, pin: null };
    case "excludeNode":
      return { ...pick, excludeNodes: pick.excludeNodes.filter((n) => n !== c.value) };
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Client-side validation — the same regexes as rexp/hub/kernel/contracts.py
// ─────────────────────────────────────────────────────────────────────────────

export const JOB_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$/;
/**
 * Slurm `--time`, mirroring the hub's `_SLURM_TIME_RE`: `D-H[H][:MM[:SS]]`, `M[MMM]:SS` /
 * `H[HHH]:MM:SS` (minutes / seconds 00–59) or plain minutes.
 */
export const TIME_RE = /^(?:\d{1,3}-\d{1,2}(?::[0-5]\d){0,2}|\d{1,4}:[0-5]\d(?::[0-5]\d)?|\d{1,6})$/;
export const SIGNAL_RE = /^(?:[BR]:)?(?:SIG)?[A-Z0-9]{1,12}@\d{1,6}$/;
export const WORKDIR_RE = /^\/[A-Za-z0-9_./+-]{1,256}$/;
export const IDENT_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
export const CONFIG_PATH_RE = /^[A-Za-z0-9_./+-]{1,256}$/;

export function validateWorkdir(v: string): string | null {
  const s = v.trim();
  if (!s) return null;
  if (s.split("/").includes("..") || !WORKDIR_RE.test(s)) return "工作目录必须是干净的绝对路径（/ 开头，不含 ..）";
  return null;
}

/**
 * Experiment config path (`rexp exec … --config <path>`): relative or absolute, no `..`, and never
 * starting with `-` — it lands in an argv where `-x…` would be parsed as an option.
 */
export function validateConfigPath(v: string): string | null {
  const c = v.trim();
  if (!c || c.startsWith("-") || c.split("/").includes("..") || !CONFIG_PATH_RE.test(c)) {
    return "配置路径只含字母数字和 _ . / + -，不能以 - 开头，不含 ..";
  }
  return null;
}

export function validateName(v: string): string | null {
  const s = v.trim();
  if (!s) return "请填写作业名";
  if (!JOB_NAME_RE.test(s)) return "作业名只能用字母、数字、空格和 _ . -，且以字母或数字开头";
  return null;
}
