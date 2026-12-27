// Event-driven transparent GPU borrowing ("无感借卡") — the view model shared by the API client,
// the launch panel, the borrow lane, the GPU matrix and the hover peek. Pure logic (no React, no
// icons): unit-tested under plain Node (web/test/preemption.test.mjs).
//
// Every reader tolerates an older Hub / daemon that omits a field or sends null — the `/api/v1`
// rule is "only add, never remove, default on absence" — so components never touch raw wire data.
import type { PillTone } from "../../components/ui/Pill";
import { formatDuration } from "../../lib/format";
import type {
  BorrowJobState,
  CancelBorrowResult,
  GpuMetric,
  GpuPreemptionOverlay,
  JobLogResponse,
  PreemptionBorrowJob,
  PreemptionClusterStatus,
  PreemptionEvent,
  PreemptionGpuStatus,
  PreemptionNodeStatus,
  ReclaimGpuResult,
  SlurmJob,
  SubmitBorrowPayload,
  SubmitBorrowResult,
} from "../../types";
import type { GpuPlacement } from "./job-lanes";

type Obj = Record<string, unknown>;

function isObj(v: unknown): v is Obj {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function notNull<T>(v: T | null): v is T {
  return v !== null;
}

function arr(v: unknown): unknown[] {
  return Array.isArray(v) ? v : [];
}

function str(v: unknown): string {
  if (typeof v === "string") return v;
  if (typeof v === "number" && Number.isFinite(v)) return String(v);
  return "";
}

function optStr(v: unknown): string | null {
  const s = str(v).trim();
  return s ? s : null;
}

function upper(v: unknown): string {
  return str(v).trim().toUpperCase();
}

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Non-negative finite number (durations, sizes); anything else → null. */
function nonNeg(v: unknown): number | null {
  const n = num(v);
  return n !== null && n >= 0 ? n : null;
}

/** Non-negative integer (GPU index, PID); a numeric string from a loose serializer is accepted. */
function idx(v: unknown): number | null {
  if (typeof v === "string" && /^\d+$/.test(v.trim())) return Number(v.trim());
  const n = num(v);
  return n !== null && Number.isInteger(n) && n >= 0 ? n : null;
}

/**
 * The Hub's `ok_envelope` may carry a payload flat, under `data` or under `details` (route and
 * hub version dependent): merge all three, payload keys winning over envelope keys.
 */
export function unwrapEnvelope(raw: unknown): Obj {
  if (!isObj(raw)) return {};
  return { ...raw, ...(isObj(raw.details) ? raw.details : {}), ...(isObj(raw.data) ? raw.data : {}) };
}

// ─────────────────────────────────────────────────────────────────────────────
// Wire normalisation (backward-compatible defaults)
// ─────────────────────────────────────────────────────────────────────────────

export function emptyPreemptionStatus(): PreemptionClusterStatus {
  return { enabled: false, nodes: [], borrowJobs: [], recentEvents: [] };
}

export function normalizePreemptionGpu(raw: unknown): PreemptionGpuStatus | null {
  if (!isObj(raw)) return null;
  const index = idx(raw.index);
  if (index === null) return null;
  return {
    index,
    state: upper(raw.state),
    // Conservative: a card is only borrowable when the daemon says so explicitly.
    eligible: raw.eligible === true,
    disabledReason: optStr(raw.disabledReason),
    ownerJobId: optStr(raw.ownerJobId),
    ownerPid: idx(raw.ownerPid),
    ownerVramMiB: nonNeg(raw.ownerVramMiB),
    ownerIdleStreakSec: nonNeg(raw.ownerIdleStreakSec),
    effectiveMinIdleSec: nonNeg(raw.effectiveMinIdleSec),
    predictedIdleSec: nonNeg(raw.predictedIdleSec),
    borrowerJobId: optStr(raw.borrowerJobId),
    borrowerName: optStr(raw.borrowerName),
    borrowerPid: idx(raw.borrowerPid),
    borrowerState: optStr(raw.borrowerState)?.toUpperCase() ?? null,
    lastReclaimMs: nonNeg(raw.lastReclaimMs),
    lastReclaimTrigger: optStr(raw.lastReclaimTrigger),
  };
}

export function normalizePreemptionNode(raw: unknown): PreemptionNodeStatus | null {
  if (!isObj(raw)) return null;
  const nodeId = str(raw.nodeId).trim() || str(raw.slurmNode).trim();
  if (!nodeId) return null;
  const error = optStr(raw.error);
  return {
    nodeId,
    slurmNode: optStr(raw.slurmNode),
    available: typeof raw.available === "boolean" ? raw.available : !error,
    isolationMode: optStr(raw.isolationMode),
    memAvailableMiB: nonNeg(raw.memAvailableMiB),
    memReserveMiB: nonNeg(raw.memReserveMiB),
    cudaCheckpointAvailable: raw.cudaCheckpointAvailable === true,
    gateLibAvailable: raw.gateLibAvailable === true,
    error,
    gpus: arr(raw.gpus)
      .map(normalizePreemptionGpu)
      .filter(notNull)
      .sort((a, b) => a.index - b.index),
  };
}

export function normalizeBorrowJob(raw: unknown): PreemptionBorrowJob | null {
  if (!isObj(raw)) return null;
  const borrowId = str(raw.borrowId).trim();
  if (!borrowId) return null;
  return {
    borrowId,
    name: str(raw.name).trim() || borrowId,
    node: str(raw.node).trim(),
    gpuIndex: idx(raw.gpuIndex),
    state: upper(raw.state),
    command: str(raw.command),
    workdir: optStr(raw.workdir),
    logPath: optStr(raw.logPath),
    user: optStr(raw.user),
    // The daemon defaults to re-queueing a frozen borrower; only an explicit false turns it off.
    autoRequeue: raw.autoRequeue !== false,
    pid: idx(raw.pid),
    freezeCount: Math.round(nonNeg(raw.freezeCount) ?? 0),
    everRestored: raw.everRestored === true,
    lastReclaimMs: nonNeg(raw.lastReclaimMs),
    lastError: optStr(raw.lastError),
    createdAt: nonNeg(raw.createdAt) ?? 0,
    startedAt: nonNeg(raw.startedAt),
    updatedAt: nonNeg(raw.updatedAt),
    finishedAt: nonNeg(raw.finishedAt),
  };
}

export function normalizePreemptionEvent(raw: unknown): PreemptionEvent | null {
  if (!isObj(raw)) return null;
  const event = upper(raw.event);
  const ts = nonNeg(raw.ts);
  if (!event || ts === null) return null;
  return {
    ts,
    node: str(raw.node).trim(),
    gpuIndex: idx(raw.gpuIndex),
    event,
    trigger: optStr(raw.trigger),
    durationMs: nonNeg(raw.durationMs),
    borrowId: optStr(raw.borrowId),
    ownerJobId: optStr(raw.ownerJobId),
    detail: optStr(raw.detail),
  };
}

/** `GET /api/preemption/status` in any envelope shape → a fully populated status (never throws). */
export function normalizePreemptionStatus(raw: unknown): PreemptionClusterStatus {
  const body = unwrapEnvelope(raw);
  return {
    enabled: body.enabled === true,
    nodes: arr(body.nodes).map(normalizePreemptionNode).filter(notNull),
    borrowJobs: arr(body.borrowJobs).map(normalizeBorrowJob).filter(notNull),
    recentEvents: arr(body.recentEvents)
      .map(normalizePreemptionEvent)
      .filter(notNull)
      .sort((a, b) => b.ts - a.ts),
  };
}

export function normalizeSubmitBorrow(raw: unknown): SubmitBorrowResult {
  const b = unwrapEnvelope(raw);
  const job = normalizeBorrowJob(b.job);
  const borrowId = str(b.borrowId).trim() || job?.borrowId || "";
  return {
    borrowId,
    name: str(b.name).trim() || job?.name || borrowId,
    node: str(b.node).trim() || job?.node || "",
    gpuIndex: idx(b.gpuIndex) ?? job?.gpuIndex ?? null,
    state: upper(b.state) || upper(job?.state),
    logPath: optStr(b.logPath) ?? job?.logPath ?? null,
    job,
  };
}

export function normalizeCancelBorrow(raw: unknown, borrowId: string): CancelBorrowResult {
  const b = unwrapEnvelope(raw);
  return {
    borrowId: str(b.borrowId).trim() || borrowId,
    node: str(b.node).trim(),
    state: upper(b.state) || "CANCELLED",
    suspendBeforeKill: b.suspendBeforeKill === true,
  };
}

export function normalizeReclaim(raw: unknown, node: string, gpuIndex: number): ReclaimGpuResult {
  const b = unwrapEnvelope(raw);
  return {
    node: str(b.node).trim() || node,
    gpuIndex: idx(b.gpuIndex) ?? gpuIndex,
    reclaimed: b.reclaimed === true,
    durationMs: nonNeg(b.durationMs),
    state: optStr(b.state)?.toUpperCase() ?? null,
    // A failed return (e.g. `owner_restore_failed`) must reach the UI, never read as "nothing to return".
    error: optStr(b.error),
  };
}

/** A borrow job's single log file, in the shape the shared `JobLogsDialog` renders. */
export function normalizeBorrowLog(raw: unknown, borrowId: string, node?: string | null): JobLogResponse {
  const b = unwrapEnvelope(raw);
  const content = typeof b.content === "string" ? b.content : "";
  const counted = content ? content.replace(/\n$/, "").split("\n").length : 0;
  return {
    ok: true,
    jobId: str(b.borrowId).trim() || borrowId,
    stream: "stdout",
    path: optStr(b.path) ?? optStr(b.logPath),
    node: optStr(b.node) ?? optStr(node),
    lines: idx(b.lines) ?? counted,
    truncated: b.truncated === true,
    content,
    warning: optStr(b.warning),
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Borrow job vocabulary
// ─────────────────────────────────────────────────────────────────────────────

export interface BorrowStateMeta {
  /** Canonical upper-case state ("" when the daemon sent none). */
  state: string;
  label: string;
  tone: PillTone;
  /** Still holds or waits for a card — can be cancelled. */
  active: boolean;
}

export const BORROW_STATE_META: Record<BorrowJobState, Omit<BorrowStateMeta, "state">> = {
  RUNNING: { label: "借卡运行", tone: "ok", active: true },
  FROZEN: { label: "显存已冻结", tone: "accent", active: true },
  QUEUED: { label: "排队等空闲", tone: "standby", active: true },
  COMPLETED: { label: "已完成", tone: "ok", active: false },
  CANCELLED: { label: "已取消", tone: "standby", active: false },
  FAILED: { label: "失败", tone: "crit", active: false },
};

function isBorrowState(s: string): s is BorrowJobState {
  return Object.prototype.hasOwnProperty.call(BORROW_STATE_META, s);
}

/** Label / tone of a borrow state; an unknown state from a newer daemon shows verbatim and is not cancellable. */
export function borrowStateMeta(state: unknown): BorrowStateMeta {
  const s = upper(state);
  if (isBorrowState(s)) return { state: s, ...BORROW_STATE_META[s] };
  return { state: s, label: s || "未知", tone: "neutral", active: false };
}

export function canCancelBorrow(job: Pick<PreemptionBorrowJob, "state">): boolean {
  return borrowStateMeta(job.state).active;
}

const ACTIVE_ORDER: Record<string, number> = { RUNNING: 0, FROZEN: 1, QUEUED: 2 };

/** Running → frozen → queued (oldest first, FIFO) → finished (newest first). */
export function sortBorrowJobs(jobs: readonly PreemptionBorrowJob[]): PreemptionBorrowJob[] {
  const rank = (j: PreemptionBorrowJob) => ACTIVE_ORDER[upper(j.state)] ?? 3;
  const last = (j: PreemptionBorrowJob) => j.finishedAt ?? j.updatedAt ?? j.startedAt ?? j.createdAt ?? 0;
  return [...jobs].sort((a, b) => {
    const ra = rank(a);
    const rb = rank(b);
    if (ra !== rb) return ra - rb;
    if (ra === 2) return (a.createdAt || 0) - (b.createdAt || 0);
    if (ra < 2) return (b.startedAt ?? b.createdAt ?? 0) - (a.startedAt ?? a.createdAt ?? 0);
    return last(b) - last(a);
  });
}

/**
 * Reclaim latency for humans: `850ms`, `4.2s`, `1m05s`. Missing / negative / non-finite → null
 * (the card then omits the "归还" chip instead of printing a fake number).
 */
export function formatReclaimMs(ms: number | null | undefined): string | null {
  if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) return null;
  const whole = Math.round(ms);
  if (whole < 1000) return `${whole}ms`;
  const tenths = Math.round(ms / 100);
  if (tenths < 600) return `${(tenths / 10).toFixed(1)}s`;
  const sec = Math.round(ms / 1000);
  return `${Math.floor(sec / 60)}m${String(sec % 60).padStart(2, "0")}s`;
}

function clock(ms: number): string {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

/** Footer time line of a borrow card. `nowMs` must be on the hub clock (timestamps are hub ms). */
export function borrowTimeText(job: PreemptionBorrowJob, nowMs: number): string {
  const s = upper(job.state);
  const age = (t: number | null | undefined) =>
    typeof t === "number" && Number.isFinite(t) && t > 0 ? formatDuration(Math.max(0, nowMs - t)) : null;
  if (s === "RUNNING") {
    const a = age(job.startedAt);
    return a ? `已运行 ${a}` : "启动中";
  }
  if (s === "FROZEN") return "卡空出后自动恢复";
  if (s === "QUEUED") {
    const a = age(job.createdAt);
    return a ? `已排队 ${a}` : "排队中";
  }
  const end = typeof job.finishedAt === "number" && job.finishedAt > 0 ? job.finishedAt : null;
  const start = typeof job.startedAt === "number" && job.startedAt > 0 ? job.startedAt : null;
  const dur = end !== null && start !== null && end >= start ? formatDuration(end - start) : null;
  return `${end !== null ? `${clock(end)} 结束` : "已结束"}${dur ? ` · 用时 ${dur}` : ""}`;
}

/** `node · GPU 3`, or the waiting state when the daemon has not picked a card yet. */
export function borrowPlacementText(job: Pick<PreemptionBorrowJob, "node" | "gpuIndex">): string {
  const gpu = typeof job.gpuIndex === "number" ? `GPU ${job.gpuIndex}` : "待分配 GPU";
  return job.node ? `${job.node} · ${gpu}` : gpu;
}

// ─────────────────────────────────────────────────────────────────────────────
// Launch panel
// ─────────────────────────────────────────────────────────────────────────────

/** Show the borrow lane: the feature is on, or older borrow jobs still exist. */
export function shouldShowBorrowLane(status: PreemptionClusterStatus | null | undefined): boolean {
  return Boolean(status && (status.enabled || status.borrowJobs.length > 0));
}

/** The borrow node a picker pin refers to (the picker pins Slurm node names; the hub keys by node id). */
export function findPreemptNode(
  status: PreemptionClusterStatus | null | undefined,
  name: string | null | undefined
): PreemptionNodeStatus | null {
  const key = String(name ?? "").trim();
  if (!status || !key) return null;
  return status.nodes.find((n) => n.nodeId === key || n.slurmNode === key) ?? null;
}

/** Cards a new borrow job could start on right now (eligible and completely free) on online nodes. */
export function borrowableGpuCount(status: PreemptionClusterStatus | null | undefined, nodeId?: string | null): number {
  if (!status?.enabled) return 0;
  let n = 0;
  for (const node of status.nodes) {
    if (!node.available || (nodeId && node.nodeId !== nodeId)) continue;
    for (const g of node.gpus) if (g.eligible && upper(g.state) === "IDLE_FREE") n += 1;
  }
  return n;
}

export interface BorrowFormInput {
  name: string;
  command: string;
  workdir?: string | null;
  /** Hub node id (already resolved from the picker pin); empty = let the hub choose. */
  node?: string | null;
  gpuIndex?: number | null;
  autoRequeue?: boolean;
}

/** `POST /api/preemption/borrow` body: trimmed, empty optionals omitted, re-queue on by default. */
export function buildBorrowPayload(input: BorrowFormInput): SubmitBorrowPayload {
  const out: SubmitBorrowPayload = {
    name: String(input.name ?? "").trim(),
    command: String(input.command ?? "").trim(),
    autoRequeue: input.autoRequeue ?? true,
  };
  const node = String(input.node ?? "").trim();
  if (node) out.node = node;
  const workdir = String(input.workdir ?? "").trim();
  if (workdir) out.workdir = workdir;
  if (typeof input.gpuIndex === "number" && Number.isInteger(input.gpuIndex) && input.gpuIndex >= 0) out.gpuIndex = input.gpuIndex;
  return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU matrix / peek overlay
// ─────────────────────────────────────────────────────────────────────────────

export type GpuBorrowKind = "borrowed" | "reclaiming";

export interface GpuBorrowBadge {
  kind: GpuBorrowKind;
  label: "借卡" | "归还中";
  /** Canonical GPU state, also written to `data-preemption-state`. */
  state: "BORROWED_FROM_OWNER" | "BORROWED_FROM_FREE" | "RECLAIMING";
  /** Borrowed from a Slurm job's idle phase (vs. a completely free card). */
  fromOwner: boolean;
}

/** Only borrowed / returning cards get a mark; every other state (or none) draws nothing. */
export function gpuPreemptionBadge(p: GpuPreemptionOverlay | null | undefined): GpuBorrowBadge | null {
  if (!isObj(p)) return null;
  const state = upper(p.state);
  if (state === "RECLAIMING") return { kind: "reclaiming", label: "归还中", state, fromOwner: Boolean(optStr(p.ownerJobId)) };
  if (state === "BORROWED_FROM_OWNER" || state === "BORROWED_FROM_FREE") {
    return { kind: "borrowed", label: "借卡", state, fromOwner: state === "BORROWED_FROM_OWNER" };
  }
  return null;
}

export interface GpuBorrowDetail {
  badge: GpuBorrowBadge;
  borrower: string;
  borrowerId: string | null;
  ownerJobId: string | null;
  /** Owner's current idle streak ("3m"), null when unknown. */
  idle: string | null;
  /** Last return latency ("4.2s"), null when never returned. */
  lastReclaim: string | null;
}

/** Everything the hover peek says about a borrowed / returning card. */
export function describeGpuBorrow(p: GpuPreemptionOverlay | null | undefined): GpuBorrowDetail | null {
  const badge = gpuPreemptionBadge(p);
  if (!badge || !p) return null;
  const borrowerId = optStr(p.borrowerJobId);
  const idleSec = nonNeg(p.idleStreakSec);
  return {
    badge,
    borrower: optStr(p.borrowerName) ?? borrowerId ?? "借卡任务",
    borrowerId,
    ownerJobId: optStr(p.ownerJobId),
    idle: idleSec !== null ? formatDuration(idleSec * 1000) : null,
    lastReclaim: formatReclaimMs(p.lastReclaimMs),
  };
}

/** Daemon / hub reclaim trigger tokens (`rexp/preempt/daemon.py`, `schedulers/preemption.py`). */
const RECLAIM_TRIGGER_LABEL: Record<string, string> = {
  cuda_gate: "原任务调用 CUDA",
  slurm_prolog: "Slurm 作业抢占",
  slurm_epilog: "Slurm 作业结束",
  internal: "守护进程调度",
  reaper: "进程退出回收",
  manual: "手动归还",
  control_api: "手动归还",
  admin_api: "管理员手动归还",
};

/**
 * What triggered a return, in the user's words (the return is always event-driven, never
 * predictive). Exact tokens first, then a loose match for spelling variants; an unknown token
 * from a newer daemon renders nothing rather than leaking a raw English code into the UI.
 */
export function reclaimTriggerLabel(trigger: string | null | undefined): string {
  const t = String(trigger ?? "").trim().toLowerCase();
  if (!t) return "";
  const exact = RECLAIM_TRIGGER_LABEL[t];
  if (exact) return exact;
  if (t.includes("cuda") || t.includes("gate")) return RECLAIM_TRIGGER_LABEL.cuda_gate;
  if (t.includes("prolog")) return RECLAIM_TRIGGER_LABEL.slurm_prolog;
  if (t.includes("epilog")) return RECLAIM_TRIGGER_LABEL.slurm_epilog;
  if (t.includes("admin")) return RECLAIM_TRIGGER_LABEL.admin_api;
  if (t.includes("manual") || t.includes("control")) return RECLAIM_TRIGGER_LABEL.manual;
  if (t.includes("reap") || t.includes("exit")) return RECLAIM_TRIGGER_LABEL.reaper;
  if (t.includes("internal")) return RECLAIM_TRIGGER_LABEL.internal;
  return "";
}

/**
 * The card is held only by a borrower on a GPU Slurm has NOT allocated: the drain guard's
 * `owner.source === "preempt_borrower"`, or the `BORROWED_FROM_FREE` overlay. Slurm still counts
 * it free and its Prolog freezes the borrower the moment a job lands, so for scheduling it is a
 * free card — never a busy or rogue one. A Slurm owner or a real rogue process always wins.
 */
export function isBorrowedFromFree(g: Pick<GpuMetric, "owner" | "preemption">): boolean {
  const source = g.owner?.source;
  if (source === "preempt_borrower") return true;
  // An external process (heavy or light) disables borrowing on that card (rexp-preemptd DISABLED).
  if (source === "slurm" || source === "external" || source === "external_light") return false;
  return upper(g.preemption?.state) === "BORROWED_FROM_FREE";
}

/** Borrowed / returning cards an admin may hand back by hand (`POST /api/preemption/reclaim`). */
export function canManualReclaim(p: GpuPreemptionOverlay | null | undefined): boolean {
  const badge = gpuPreemptionBadge(p);
  return badge !== null && badge.kind === "borrowed";
}

export interface CancelOutcome {
  tone: "ok" | "info";
  text: string;
  detail: string;
}

/** Toast for a cancel answer: says what the daemon actually reports, never assumes the cancel took. */
export function describeCancelOutcome(
  name: string,
  res: Pick<CancelBorrowResult, "state" | "suspendBeforeKill">,
  wasQueued: boolean
): CancelOutcome {
  const meta = borrowStateMeta(res.state);
  if (meta.state === "CANCELLED") {
    return {
      tone: "ok",
      text: `已取消借卡任务 ${name}`,
      detail: wasQueued
        ? "已从借卡队列移除"
        : res.suspendBeforeKill
          ? "守护进程先冻结 CUDA 上下文再结束进程，借用的 GPU 已释放"
          : "借用的 GPU 已释放",
    };
  }
  if (meta.state === "COMPLETED" || meta.state === "FAILED") {
    return { tone: "info", text: `借卡任务 ${name} 已结束（${meta.label}）`, detail: "任务在取消前已经结束，无需再取消" };
  }
  if (meta.active) {
    return {
      tone: "info",
      text: `已请求取消借卡任务 ${name}`,
      detail: `守护进程当前报告「${meta.label}」，取消完成后列表会自动更新`,
    };
  }
  return {
    tone: "info",
    text: `已提交取消借卡任务 ${name}`,
    detail: `守护进程返回「${meta.label}」，请以列表中的最新状态为准`,
  };
}

/** Newest completed return across the cluster (status events are already newest-first). */
export function latestReclaimEvent(status: PreemptionClusterStatus | null | undefined): PreemptionEvent | null {
  return status?.recentEvents.find((e) => e.event === "RECLAIM") ?? null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared logs dialog adapter
// ─────────────────────────────────────────────────────────────────────────────

const JOB_STATE_OF: Record<string, string> = {
  QUEUED: "queued",
  RUNNING: "running",
  // Frozen still owns its process and host-RAM snapshot: it is alive, not over.
  FROZEN: "running",
  COMPLETED: "completed",
  FAILED: "failed",
  CANCELLED: "cancelled",
};

function epochSec(ms: number | null | undefined): number | null {
  return typeof ms === "number" && Number.isFinite(ms) && ms > 0 ? Math.floor(ms / 1000) : null;
}

/**
 * A borrow job in the `SlurmJob` shape the shared `JobLogsDialog` reads (id, node, command,
 * workdir, log path, failure reason) — so the dialog is reused as-is, never duplicated.
 */
export function borrowJobAsSlurmJob(job: PreemptionBorrowJob): SlurmJob {
  const s = upper(job.state);
  return {
    jobId: job.borrowId,
    name: job.name || job.borrowId,
    user: job.user ?? "",
    state: JOB_STATE_OF[s] ?? s.toLowerCase(),
    nodes: job.node || undefined,
    batchHost: job.node || null,
    gpuCount: 1,
    command: job.command || undefined,
    workdir: job.workdir || undefined,
    stdout: job.logPath || null,
    stderr: null,
    stateReason: job.lastError || (s === "FAILED" ? "守护进程未记录失败原因，见下方日志" : undefined),
    submitTime: epochSec(job.createdAt),
    startTime: epochSec(job.startedAt),
    endTime: epochSec(job.finishedAt),
  };
}

/** Physical placement line for the logs dialog (`node · GPU 3`). */
export function borrowPlacement(job: Pick<PreemptionBorrowJob, "node" | "gpuIndex">): GpuPlacement[] {
  const g = job.gpuIndex;
  return typeof g === "number" && Number.isInteger(g) && g >= 0 ? [{ node: job.node, slurm: [], physical: [g], remapped: false }] : [];
}
