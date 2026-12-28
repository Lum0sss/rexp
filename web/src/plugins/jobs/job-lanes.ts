// Job queue vocabulary shared by the scheduler band (JobsPage KPIs), the kanban board and the
// logs dialog: which lane a state belongs to, which GPUs a job really holds (physical numbering)
// and how self-reported metrics are rendered. Pure logic — unit-tested under plain Node.
import { slurmNodeName, slurmToPhysical } from "../../lib/fleet";
import type { InteractiveSessionInfo, NodeSnapshot, SlurmJob } from "../../types";

export type Lane = "running" | "queued" | "ended";

/** Canonical job state → kanban lane (the generic 10-state FSM of `map_slurm_state`). */
export const LANE_OF: Record<string, Lane> = {
  running: "running",
  preparing: "running",
  verifying: "running",
  cancelling: "running",
  recovering: "running",
  queued: "queued",
  completed: "ended",
  cancelled: "ended",
  failed: "ended",
  orphaned: "ended",
};

/**
 * Lane of one job. An unknown state of a live (squeue) job still occupies resources, so it counts
 * as running; an unknown state reported only by sacct history is over.
 */
export function laneOf(state: string | null | undefined, live = true): Lane {
  const lane = LANE_OF[String(state ?? "").trim().toLowerCase()];
  if (lane) return lane;
  return live ? "running" : "ended";
}

/** squeue jobs first (they are the truth for anything still alive), then sacct history, deduplicated. */
export function splitLanes(active: SlurmJob[], history: SlurmJob[]): Record<Lane, SlurmJob[]> {
  const out: Record<Lane, SlurmJob[]> = { running: [], queued: [], ended: [] };
  const seen = new Set<string>();
  for (const j of active) {
    if (!j || seen.has(j.jobId)) continue;
    seen.add(j.jobId);
    out[laneOf(j.state, true)].push(j);
  }
  for (const j of history) {
    if (!j || seen.has(j.jobId)) continue;
    seen.add(j.jobId);
    out[laneOf(j.state, false)].push(j);
  }
  out.running.sort((a, b) => (b.startTime ?? 0) - (a.startTime ?? 0));
  out.queued.sort((a, b) => (a.submitTime ?? 0) - (b.submitTime ?? 0));
  out.ended.sort((a, b) => (b.endTime ?? b.submitTime ?? 0) - (a.endTime ?? a.submitTime ?? 0));
  return out;
}

export interface QueueCounts {
  running: number;
  queued: number;
  /** GPUs held by jobs in the running lane (preparing / cancelling jobs still hold their cards). */
  gpusInUse: number;
}

/** Scheduler band KPIs — the same lane rule as the board, so the numbers always agree. */
export function queueCounts(active: SlurmJob[]): QueueCounts {
  let running = 0;
  let queued = 0;
  let gpusInUse = 0;
  for (const j of active) {
    const lane = laneOf(j.state, true);
    if (lane === "running") {
      running += 1;
      gpusInUse += Number.isFinite(j.gpuCount) ? Math.max(0, j.gpuCount ?? 0) : 0;
    } else if (lane === "queued") queued += 1;
  }
  return { running, queued, gpusInUse };
}

/**
 * A job started as a `gpu-dev` interactive allocation. The hub's `format_rexp_comment` writes
 * `rexp:interactive`, or `rexp:interactive:proj=<project>` for a project-tagged job.
 */
export function isInteractiveJob(j: Pick<SlurmJob, "interactive" | "comment">): boolean {
  return Boolean(j.interactive) || /^rexp:interactive(?::|$)/i.test(String(j.comment ?? "").trim());
}

/** `srun` line that opens a shell inside an existing allocation (works before SSH is reachable). */
export function srunAttachCommand(jobId: string): string {
  return `srun --jobid=${jobId} --overlap --pty bash -l`;
}

/**
 * Only a real `vscode://` deep link may become an href (never `javascript:` or a web URL), and
 * never one carrying whitespace or ASCII control characters (CR/LF/TAB/NUL/DEL…) that could
 * split or smuggle extra arguments into the remote authority / path.
 */
export function safeVscodeUri(uri: string | null | undefined): string | null {
  const s = String(uri ?? "").trim();
  // eslint-disable-next-line no-control-regex -- matching control characters is the point
  if (/[\s\x00-\x1f\x7f]/.test(s)) return null;
  return /^vscode(?:-insiders)?:\/\/vscode-remote\//i.test(s) ? s : null;
}

export interface LiveInteractiveSession {
  jobId: string;
  node: string | null;
  sshCommand: string | null;
  srunAttachCommand: string;
  vscodeUri: string | null;
  workdir: string;
  /** Slurm has not placed the allocation yet (VS Code / SSH are not usable). */
  pending: boolean;
}

const SAFE_SSH_TOKEN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/**
 * Interactive connect info, refreshed from the live queue: the submit answer may say
 * `pending_allocation`; once squeue shows the job running on a node, the node (and, when the hub
 * did not send them, SSH / VS Code lines built from that node) take over.
 */
export function resolveInteractiveSession(
  base: InteractiveSessionInfo,
  job: SlurmJob | undefined
): LiveInteractiveSession {
  const info = job?.interactive ?? null;
  const placed = job && laneOf(job.state, true) === "running" ? job.batchHost || soleNode(job) : null;
  const node = info?.node || base.node || placed || null;
  const aliasRaw = info?.sshAlias || base.sshAlias || node || "";
  const userRaw = info?.user || base.user || "";
  const alias = SAFE_SSH_TOKEN.test(aliasRaw) ? aliasRaw : "";
  const user = SAFE_SSH_TOKEN.test(userRaw) ? userRaw : "";
  const workdir = info?.workdir || base.workdir || "";
  const target = alias ? `${user ? `${user}@` : ""}${alias}` : "";
  const sshCommand = info?.sshCommand || base.sshCommand || (node && target ? `ssh ${target}` : null);
  const cleanDir = /^\/[A-Za-z0-9_./+-]{0,256}$/.test(workdir) && !workdir.split("/").includes("..") ? workdir : "";
  const vscodeUri =
    safeVscodeUri(info?.vscodeUri) ??
    safeVscodeUri(base.vscodeUri) ??
    (node && target ? `vscode://vscode-remote/ssh-remote+${target}${cleanDir}` : null);
  return {
    jobId: base.jobId,
    node,
    sshCommand: node ? sshCommand : null,
    srunAttachCommand: info?.srunAttachCommand || base.srunAttachCommand || srunAttachCommand(base.jobId),
    vscodeUri: node ? vscodeUri : null,
    workdir,
    pending: !node,
  };
}

/**
 * Connect info of an interactive job as listed in the queue. Always resolved against the job
 * itself, so a job whose `interactive` block is missing (`null`, older hub / sacct) or still says
 * `pending_allocation` picks up the node Slurm actually placed it on (`batchHost` / `nodeList`)
 * instead of staying on "等待分配节点…".
 */
export function jobInteractiveSession(job: SlurmJob): LiveInteractiveSession {
  const base: InteractiveSessionInfo = job.interactive ?? {
    jobId: job.jobId,
    node: null,
    workdir: job.workdir ?? "",
    sshCommand: null,
    srunAttachCommand: srunAttachCommand(job.jobId),
    vscodeUri: null,
  };
  return resolveInteractiveSession(base, job);
}

/** Slurm's `Reason` with its "None" placeholder dropped. */
export function cleanReason(reason: string | null | undefined): string {
  const s = String(reason ?? "").trim();
  return s && s.toLowerCase() !== "none" && s !== "(null)" ? s : "";
}

/** Slurm states that end a job badly (anything but COMPLETED, or a non-zero exit code). */
export function jobFailed(j: Pick<SlurmJob, "state" | "slurmStates" | "exitCode">): boolean {
  const st = String(j.state ?? "").toLowerCase();
  if (st === "failed" || st === "orphaned") return true;
  if (typeof j.exitCode === "number" && j.exitCode !== 0) return true;
  return (j.slurmStates ?? []).some((s) =>
    /^(FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED)$/i.test(String(s).trim())
  );
}

/**
 * One self-reported metric value as a short chip text. Numbers get 4 significant digits, nested
 * objects / arrays are shown as compact JSON (never "[object Object]"), everything is clipped.
 */
export function metricText(v: unknown, max = 18): string {
  const clip = (s: string) => (s.length > max ? `${s.slice(0, Math.max(1, max - 1))}…` : s);
  if (typeof v === "number") {
    if (Number.isNaN(v)) return "NaN";
    if (!Number.isFinite(v)) return v > 0 ? "∞" : "-∞";
    if (v !== 0 && Math.abs(v) < 0.01) return v.toExponential(1);
    return clip(String(Number(v.toPrecision(4))));
  }
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return clip(v.replace(/\s+/g, " ").trim() || "—");
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "bigint") return clip(v.toString());
  try {
    const json = JSON.stringify(v);
    return clip(json === undefined ? String(v) : json);
  } catch {
    return "…";
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Project tag & live GPU readout (optional hub fields: older hubs send neither)
// ─────────────────────────────────────────────────────────────────────────────

/** The job's project tag with whitespace collapsed; "" when untagged. */
export function jobProject(j: Pick<SlurmJob, "project">): string {
  return typeof j.project === "string" ? j.project.replace(/\s+/g, " ").trim() : "";
}

const finiteOrNull = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const pct = (v: number) => `${Math.round(Math.max(0, Math.min(100, v)))}%`;
const watts = (v: number) => `${Math.round(Math.max(0, v))}W`;
const gib = (mib: number) => (Math.max(0, mib) / 1024).toFixed(1);

/**
 * Compact always-on readout of a running job's GPUs, e.g. "SM 92% 380W". Each figure appears only
 * when the hub sent it; "" when neither is known (older hub, no telemetry, CPU-only job).
 */
export function jobGpuLive(j: Pick<SlurmJob, "gpuSmPct" | "gpuPowerW">): string {
  const sm = finiteOrNull(j.gpuSmPct);
  const w = finiteOrNull(j.gpuPowerW);
  return [sm !== null ? `SM ${pct(sm)}` : "", w !== null ? watts(w) : ""].filter(Boolean).join(" ");
}

/** Tooltip of the readout: the aggregate line, then one line per card (physical numbering). */
export function jobGpuLiveTitle(j: Pick<SlurmJob, "gpuSmPct" | "gpuPowerW" | "gpuMemUsedMiB" | "gpuMetrics">): string {
  const sm = finiteOrNull(j.gpuSmPct);
  const w = finiteOrNull(j.gpuPowerW);
  const mem = finiteOrNull(j.gpuMemUsedMiB);
  const head = [sm !== null ? `SM ${pct(sm)}` : "", w !== null ? `功耗 ${watts(w)}` : "", mem !== null ? `显存 ${gib(mem)} GiB` : ""]
    .filter(Boolean)
    .join("，");
  const lines = head ? [`作业 GPU 实时：${head}`] : [];
  for (const g of Array.isArray(j.gpuMetrics) ? j.gpuMetrics : []) {
    if (!g || typeof g !== "object") continue;
    const idx = finiteOrNull(g.physicalIndex) ?? finiteOrNull(g.index);
    const cSm = finiteOrNull(g.smPct);
    const cUtil = finiteOrNull(g.utilPct);
    const used = finiteOrNull(g.memUsedMiB);
    const total = finiteOrNull(g.memTotalMiB);
    const cW = finiteOrNull(g.powerW);
    const cap = finiteOrNull(g.powerLimitW);
    const temp = finiteOrNull(g.tempC);
    const parts = [
      cSm !== null ? `SM ${pct(cSm)}` : cUtil !== null ? `利用率 ${pct(cUtil)}` : "",
      used !== null ? `显存 ${gib(used)}${total !== null && total > 0 ? `/${gib(total)}` : ""} GiB` : "",
      cW !== null ? `${watts(cW)}${cap !== null && cap > 0 ? `/${watts(cap)}` : ""}` : "",
      temp !== null ? `${Math.round(temp)}°C` : "",
    ].filter(Boolean);
    if (!parts.length) continue;
    lines.push(`GPU ${idx ?? "?"}${g.name ? ` ${String(g.name).trim()}` : ""}：${parts.join("，")}`);
  }
  return lines.join("\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Physical GPU placement
// ─────────────────────────────────────────────────────────────────────────────

export type SlurmToPhysical = (slurm: number) => number;

/** Slurm GRES index → physical index, per Slurm node name (telemetry, configured map or static mask). */
export function buildGpuMappers(nodes: NodeSnapshot[]): Map<string, SlurmToPhysical> {
  const m = new Map<string, SlurmToPhysical>();
  for (const n of nodes) m.set(slurmNodeName(n), slurmToPhysical(n));
  return m;
}

/**
 * Cheap fingerprint of everything the mappers depend on, so the board rebuilds them only when a
 * mapping really changes — not on every SSE tick that merely moves utilisation numbers.
 */
export function gpuMappingSignature(nodes: NodeSnapshot[]): string {
  return nodes
    .map((n) => {
      const live = (n.gpus ?? []).map((g) => `${g.index}>${g.slurmIndex ?? ""}`).join(",");
      const conf = Object.entries(n.physicalToSlurmIndex ?? {})
        .map(([p, s]) => `${p}>${s}`)
        .join(",");
      return `${slurmNodeName(n)}|${live}|${conf}|${(n.excludedGpus ?? []).join(",")}`;
    })
    .join(";");
}

export interface GpuPlacement {
  /** Slurm node name ("" when the job spans several nodes and Slurm did not say which held which). */
  node: string;
  slurm: number[];
  physical: number[];
  remapped: boolean;
}

/** The single host of a one-node job, if the job record says so unambiguously. */
function soleNode(job: SlurmJob): string | null {
  const list = (job.nodeList ?? []).filter(Boolean);
  if (list.length === 1) return list[0];
  if (list.length > 1) return null;
  const s = String(job.nodes ?? "").trim();
  if (s && !/[[\],\s]/.test(s)) return s;
  const b = String(job.batchHost ?? "").trim();
  return b && !s ? b : null;
}

/**
 * Which physical cards a job holds, node by node. `allocatedGpuIndicesByNode` (multi-node jobs)
 * wins; the flat `allocatedGpuIndices` is only trusted for a single-node job. Each node's own
 * mapping translates its Slurm indices — a fault-masked card shifts the numbering, standby hosts
 * (no telemetry) fall back to the configured map or the static mask.
 */
export function jobGpuPlacement(job: SlurmJob, mappers: Map<string, SlurmToPhysical>): GpuPlacement[] {
  const byNode = job.allocatedGpuIndicesByNode;
  let entries: Array<[string, number[]]> = [];
  if (byNode && typeof byNode === "object" && Object.keys(byNode).length > 0) {
    entries = Object.entries(byNode).sort(([a], [b]) => a.localeCompare(b));
  } else if (job.allocatedGpuIndices?.length) {
    entries = [[soleNode(job) ?? "", job.allocatedGpuIndices]];
  }
  const out: GpuPlacement[] = [];
  for (const [node, raw] of entries) {
    const slurm = (Array.isArray(raw) ? raw : []).filter((i) => Number.isInteger(i) && i >= 0);
    if (!slurm.length) continue;
    const map = node ? mappers.get(node) : undefined;
    const physical = slurm.map((i) => (map ? map(i) : i));
    out.push({ node, slurm, physical, remapped: slurm.some((i, k) => physical[k] !== i) });
  }
  return out;
}
