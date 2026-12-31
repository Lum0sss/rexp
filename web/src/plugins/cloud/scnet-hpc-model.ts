// Pure helpers for the SCNet BW1000 HPC / Slurm panel (`/api/plugins/cloud/scnet/*`): no React /
// lucide imports, so they run under `node --test`. Every Hub answer goes through a normaliser here:
// missing / null fields get safe defaults, never `undefined` surprises in the UI.

export interface HpcRegion {
  clusterId: string;
  clusterName: string;
}

/** One HPC job manager (a Slurm cluster) inside an authorised SCNet region. */
export interface HpcCluster {
  clusterId: string;
  clusterName: string;
  jobManagerId: string;
  name: string;
  schedulerType: string;
}

export interface HpcClustersResponse {
  configured: boolean;
  mock: boolean;
  message: string | null;
  regions: HpcRegion[];
  clusters: HpcCluster[];
  /** "clusterId：reason" lines for regions whose HPC list failed. */
  regionErrors: string[];
}

export interface HpcQueue {
  name: string;
  freeNodes: number | null;
  totalNodes: number | null;
  /** Per-node CPU core limit (`queMaxNcpus`). */
  maxCpus: number | null;
  /** Per-node DCU limit (`queMaxDcu`); 0 = CPU-only queue. */
  maxDcu: number | null;
  maxWallTime: string | null;
}

export interface HpcQueuesResponse {
  configured: boolean;
  mock: boolean;
  message: string | null;
  clusterId: string;
  jobManagerId: string;
  username: string | null;
  queues: HpcQueue[];
}

export interface HpcJob {
  jobId: string;
  name: string;
  queue: string;
  state: string;
  user: string;
  nodes: number | null;
  ppn: number | null;
  dcu: number | null;
  workDir: string | null;
  submitTime: string | null;
  startTime: string | null;
  endTime: string | null;
}

export interface HpcJobsResponse {
  configured: boolean;
  mock: boolean;
  message: string | null;
  clusterId: string;
  jobManagerId: string;
  total: number;
  jobs: HpcJob[];
}

export interface EfileEntry {
  name: string;
  path: string;
  isDir: boolean;
  size: number | null;
  lastModifiedTime: string | null;
}

export interface EfileListing {
  configured: boolean;
  mock: boolean;
  message: string | null;
  clusterId: string;
  path: string;
  total: number;
  entries: EfileEntry[];
}

// ── Normalisers ──────────────────────────────────────────────────────────────

type Raw = Record<string, unknown>;

function obj(v: unknown): Raw {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Raw) : {};
}

function list(v: unknown): Raw[] {
  return Array.isArray(v) ? v.filter((x): x is Raw => Boolean(x) && typeof x === "object" && !Array.isArray(x)) : [];
}

function str(v: unknown): string {
  return typeof v === "string" ? v.trim() : typeof v === "number" && Number.isFinite(v) ? String(v) : "";
}

function strOrNull(v: unknown): string | null {
  return str(v) || null;
}

function num(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) return Number(v);
  return null;
}

/** SCNet uses negative sentinels (e.g. `-1`) when a numeric queue/resource limit is unspecified or unlimited. */
function nonNegNum(v: unknown): number | null {
  const n = num(v);
  return n !== null && n >= 0 ? n : null;
}

function wallTimeOrNull(v: unknown): string | null {
  const s = str(v);
  if (!s || /^-\d+(\.\d+)?$/.test(s)) return null;
  return s;
}

function head(r: Raw) {
  return { configured: r.configured !== false, mock: r.mock === true, message: strOrNull(r.message) };
}

function regionErrorLines(v: unknown): string[] {
  if (Array.isArray(v)) return v.map((x) => str(x)).filter(Boolean);
  return Object.entries(obj(v))
    .map(([k, m]) => `${k}：${str(m) || "读取失败"}`)
    .filter(Boolean);
}

export function normalizeHpcClusters(raw: unknown): HpcClustersResponse {
  const r = obj(raw);
  const regions = list(r.regions)
    .map((x) => ({ clusterId: str(x.clusterId), clusterName: str(x.clusterName) || str(x.clusterId) }))
    .filter((x) => x.clusterId);
  const nameOf = (cid: string) => regions.find((x) => x.clusterId === cid)?.clusterName ?? cid;
  const clusters = list(r.clusters)
    .map((x) => {
      const clusterId = str(x.clusterId) || str(r.clusterId);
      return {
        clusterId,
        clusterName: str(x.clusterName) || nameOf(clusterId),
        jobManagerId: str(x.jobManagerId),
        name: str(x.name),
        schedulerType: str(x.schedulerType) || "SLURM",
      };
    })
    .filter((x) => x.clusterId);
  return { ...head(r), regions, clusters, regionErrors: regionErrorLines(r.regionErrors) };
}

export function normalizeHpcQueues(raw: unknown): HpcQueuesResponse {
  const r = obj(raw);
  const queues = list(r.queues)
    .map((q) => ({
      name: str(q.name),
      freeNodes: nonNegNum(q.freeNodes),
      totalNodes: nonNegNum(q.totalNodes),
      maxCpus: nonNegNum(q.maxCpus),
      maxDcu: nonNegNum(q.maxDcu),
      maxWallTime: wallTimeOrNull(q.maxWallTime),
    }))
    .filter((q) => q.name);
  return {
    ...head(r),
    clusterId: str(r.clusterId),
    jobManagerId: str(r.jobManagerId),
    username: strOrNull(r.username),
    queues,
  };
}

export function normalizeHpcJobs(raw: unknown): HpcJobsResponse {
  const r = obj(raw);
  const jobs = list(r.jobs)
    .map((j) => ({
      jobId: str(j.jobId),
      name: str(j.name) || str(j.jobId),
      queue: str(j.queue),
      state: str(j.state),
      user: str(j.user),
      nodes: num(j.nodes),
      ppn: num(j.ppn),
      dcu: num(j.dcu),
      workDir: strOrNull(j.workDir),
      submitTime: strOrNull(j.submitTime),
      startTime: strOrNull(j.startTime),
      endTime: strOrNull(j.endTime),
    }))
    .filter((j) => j.jobId);
  const total = num(r.total);
  return {
    ...head(r),
    clusterId: str(r.clusterId),
    jobManagerId: str(r.jobManagerId),
    total: total !== null && total >= jobs.length ? total : jobs.length,
    jobs,
  };
}

export function normalizeEfileListing(raw: unknown): EfileListing {
  const r = obj(raw);
  const path = cleanEfilePath(str(r.path)) ?? "/";
  const entries = list(r.entries)
    .map((e) => {
      const name = str(e.name);
      return {
        name,
        path: cleanEfilePath(str(e.path)) ?? efileJoin(path, name),
        isDir: e.isDir === true,
        size: num(e.size),
        lastModifiedTime: strOrNull(e.lastModifiedTime),
      };
    })
    .filter((e) => e.name && e.name !== "." && e.name !== "..")
    // Folders first, then by name: the order a file browser is expected to have.
    .sort((a, b) => (a.isDir === b.isDir ? a.name.localeCompare(b.name) : a.isDir ? -1 : 1));
  const total = num(r.total);
  return {
    ...head(r),
    clusterId: str(r.clusterId),
    path,
    total: total !== null && total >= entries.length ? total : entries.length,
    entries,
  };
}

// ── Cluster selector ─────────────────────────────────────────────────────────

export interface HpcClusterOption {
  key: string;
  clusterId: string;
  /** "" when the region lists no job manager yet (the Hub resolves one itself). */
  jobManagerId: string;
  label: string;
  schedulerType: string;
}

/** One option per HPC job manager; a region without any falls back to a region-only option. */
export function hpcClusterOptions(res: HpcClustersResponse | null | undefined): HpcClusterOption[] {
  if (!res) return [];
  const out: HpcClusterOption[] = res.clusters.map((c) => ({
    key: `${c.clusterId}|${c.jobManagerId}`,
    clusterId: c.clusterId,
    jobManagerId: c.jobManagerId,
    label: c.name && c.name !== c.clusterName ? `${c.clusterName} / ${c.name}` : c.clusterName,
    schedulerType: c.schedulerType,
  }));
  for (const r of res.regions) {
    if (out.some((o) => o.clusterId === r.clusterId)) continue;
    out.push({ key: `${r.clusterId}|`, clusterId: r.clusterId, jobManagerId: "", label: r.clusterName, schedulerType: "SLURM" });
  }
  return out;
}

// ── Queues ───────────────────────────────────────────────────────────────────

/** Free share of the queue's nodes in [0, 1], or null when the Hub did not report both numbers. */
export function queueFreeRatio(q: Pick<HpcQueue, "freeNodes" | "totalNodes">): number | null {
  if (q.freeNodes === null || q.totalNodes === null || q.totalNodes <= 0) return null;
  return Math.max(0, Math.min(1, q.freeNodes / q.totalNodes));
}

export type QueueLoad = "free" | "tight" | "full" | "unknown";

/** full = no free node (jobs will wait), tight = under 15 % free. */
export function queueLoad(q: Pick<HpcQueue, "freeNodes" | "totalNodes">): QueueLoad {
  const ratio = queueFreeRatio(q);
  if (ratio === null) return "unknown";
  if (q.freeNodes === 0) return "full";
  return ratio < 0.15 ? "tight" : "free";
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

export type HpcJobPhase = "running" | "pending" | "completed" | "cancelled" | "failed" | "other";

export const HPC_PHASE_LABEL: Record<HpcJobPhase, string> = {
  running: "运行中",
  pending: "排队中",
  completed: "已完成",
  cancelled: "已取消",
  failed: "失败",
  other: "未知状态",
};

/** Slurm long / short codes and SCNet `statX` codes onto one small set of phases. */
export function hpcJobPhase(state: string | null | undefined): HpcJobPhase {
  const s = String(state ?? "")
    .trim()
    .toLowerCase();
  if (!s) return "other";
  if (/cancel|^ca$|kill/.test(s)) return "cancelled";
  if (/fail|error|timeout|^to$|^f$|^nf$|^oom|out_of_memory|boot_fail|deadline/.test(s)) return "failed";
  if (/complet|finish|done|succe|^cd$|^c$|statc|exit/.test(s)) return "completed";
  if (/run|^r$|statr|^cg$|configur/.test(s)) return "running";
  if (/pend|queu|wait|hold|susp|^pd$|^q$|^h$|^s$|statq|stath|stats/.test(s)) return "pending";
  return "other";
}

/** Only queued / running jobs can still be cancelled. */
export function hpcJobActive(phase: HpcJobPhase): boolean {
  return phase === "running" || phase === "pending";
}

/** "1 节点 / 16 核 / 4 DCU" (DCU omitted for CPU-only jobs). */
export function hpcResourceText(j: Pick<HpcJob, "nodes" | "ppn" | "dcu">): string {
  const parts: string[] = [];
  if (j.nodes !== null) parts.push(`${j.nodes} 节点`);
  if (j.ppn !== null) parts.push(`${j.ppn} 核`);
  if (j.dcu !== null && j.dcu > 0) parts.push(`${j.dcu} DCU`);
  return parts.join(" / ") || "资源未上报";
}

/** "2026-04-01 09:01:12" → "04-01 09:01"; anything else passes through. */
export function compactTime(t: string | null | undefined): string {
  const s = String(t ?? "").trim();
  const m = /^\d{4}-(\d{2}-\d{2})[ T](\d{2}:\d{2})/.exec(s);
  return m ? `${m[1]} ${m[2]}` : s;
}

/** The one timestamp that matters for the phase: start for running, submit for queued, end otherwise. */
export function hpcJobTimeText(j: Pick<HpcJob, "submitTime" | "startTime" | "endTime">, phase: HpcJobPhase): string {
  if (phase === "running" && j.startTime) return `开始 ${compactTime(j.startTime)}`;
  if (phase === "pending" && j.submitTime) return `提交 ${compactTime(j.submitTime)}`;
  if (j.endTime) return `结束 ${compactTime(j.endTime)}`;
  if (j.startTime) return `开始 ${compactTime(j.startTime)}`;
  if (j.submitTime) return `提交 ${compactTime(j.submitTime)}`;
  return "";
}

/** Mirrors the Hub's `_require_writer`: submit / cancel / mkdir need exactly `writer` or `admin`. */
export function hpcCanWrite(user: { role?: string | null } | null | undefined): boolean {
  return user?.role === "writer" || user?.role === "admin";
}

// ── BW1000 ppn guard (mirrors rexp/hub/plugins/providers/scnet.py) ───────────

export const BW1000_MIN_PPN = 15;
const BW1000_TOKENS = ["bw1000", "bw-1", "bw1", "kshd", "dcu", "gfx936"] as const;

/**
 * Same rule as the Hub's `_is_bw1000_target`: any DCU requested, or a BW1000 / DCU queue name
 * (or accelerator type), makes the job subject to the `ppn >= 15` cgroup-memory guard.
 */
export function isBw1000Target(queue: string, dcu: number, acceleratorType?: string | null): boolean {
  if (Number.isFinite(dcu) && dcu > 0) return true;
  const q = String(queue ?? "").trim().toLowerCase();
  if (BW1000_TOKENS.some((t) => q.includes(t))) return true;
  const a = String(acceleratorType ?? "").trim().toLowerCase();
  return BW1000_TOKENS.some((t) => a.includes(t));
}

// ── Submit form ──────────────────────────────────────────────────────────────

export const HPC_IDENT_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
export const HPC_WALLTIME_RE = /^(?:\d{1,3}-)?\d{1,3}:\d{2}(?::\d{2})?$/;

export interface HpcSubmitForm {
  queue: string;
  jobName: string;
  cmd: string;
  workDir: string;
  nnodes: string;
  ppn: string;
  dcu: string;
  wallTime: string;
  allowLowPpn: boolean;
}

export function defaultHpcSubmitForm(queue: string, workDir: string): HpcSubmitForm {
  return {
    queue,
    jobName: "rexp-hpc-job",
    cmd: "",
    workDir,
    nnodes: "1",
    ppn: String(BW1000_MIN_PPN),
    dcu: "1",
    wallTime: "02:00:00",
    allowLowPpn: false,
  };
}

function intOf(s: string): number | null {
  const t = String(s ?? "").trim();
  return /^\d{1,6}$/.test(t) ? Number(t) : null;
}

export interface HpcGuard {
  /** The job is subject to the BW1000 `ppn >= 15` rule. */
  target: boolean;
  /** ppn is below the minimum for a BW1000 target (the Hub answers 400 `BW1000_LOW_PPN` unless overridden). */
  low: boolean;
  ppn: number | null;
}

export function hpcGuardOf(form: Pick<HpcSubmitForm, "queue" | "dcu" | "ppn">): HpcGuard {
  const dcu = intOf(form.dcu) ?? 0;
  const ppn = intOf(form.ppn);
  const target = isBw1000Target(form.queue, dcu);
  return { target, low: target && ppn !== null && ppn < BW1000_MIN_PPN, ppn };
}

export type HpcSubmitErrors = Partial<Record<keyof HpcSubmitForm, string>>;

/** Client-side copy of the Hub's validation, so a bad field is flagged before any request. */
export function validateHpcSubmit(form: HpcSubmitForm): HpcSubmitErrors {
  const e: HpcSubmitErrors = {};
  if (!HPC_IDENT_RE.test(form.queue.trim())) e.queue = "请选择队列";
  if (!HPC_IDENT_RE.test(form.jobName.trim())) e.jobName = "字母或数字开头，只含字母、数字和 . _ : -，最多 64 个字符";
  if (!form.cmd.trim()) e.cmd = "请填写要执行的命令";
  if (!cleanEfilePath(form.workDir)) e.workDir = "以 / 开头的绝对路径，不能含 ..";
  const nnodes = intOf(form.nnodes);
  if (nnodes === null || nnodes < 1) e.nnodes = "至少 1 个节点";
  const ppn = intOf(form.ppn);
  if (ppn === null || ppn < 1) e.ppn = "至少 1 核";
  const dcu = intOf(form.dcu);
  if (dcu === null) e.dcu = "0 或正整数";
  if (!HPC_WALLTIME_RE.test(form.wallTime.trim())) e.wallTime = "格式 HH:MM:SS，例如 02:00:00";
  const guard = hpcGuardOf(form);
  if (guard.low && !form.allowLowPpn) e.ppn = `BW1000 / DCU 作业每节点至少 ${BW1000_MIN_PPN} 核`;
  return e;
}

export interface HpcSubmitPayload {
  clusterId: string;
  jobManagerId?: string;
  queue: string;
  jobName: string;
  cmd: string;
  workDir: string;
  nnodes: number;
  ppn: number;
  dcu: number;
  wallTime: string;
  allowLowPpn?: true;
}

/** The exact JSON body for `POST …/hpc/jobs/submit`; call only after `validateHpcSubmit` is empty. */
export function buildHpcSubmit(form: HpcSubmitForm, target: { clusterId: string; jobManagerId?: string }): HpcSubmitPayload {
  const guard = hpcGuardOf(form);
  return {
    clusterId: target.clusterId,
    ...(target.jobManagerId ? { jobManagerId: target.jobManagerId } : {}),
    queue: form.queue.trim(),
    jobName: form.jobName.trim(),
    cmd: form.cmd.trim(),
    workDir: cleanEfilePath(form.workDir) ?? form.workDir.trim(),
    nnodes: intOf(form.nnodes) ?? 1,
    ppn: intOf(form.ppn) ?? BW1000_MIN_PPN,
    dcu: intOf(form.dcu) ?? 0,
    wallTime: form.wallTime.trim(),
    // Only an explicit, visible override ever lowers the guard.
    ...(guard.low && form.allowLowPpn ? { allowLowPpn: true as const } : {}),
  };
}

// ── efile paths ──────────────────────────────────────────────────────────────

/** Same rule as the Hub's `_validate_efile_path`: absolute, no `..`, no control characters. */
export function cleanEfilePath(p: string | null | undefined): string | null {
  const s = String(p ?? "").trim();
  if (!s.startsWith("/") || /[\r\n\0]/.test(s)) return null;
  const parts = s.split("/").filter(Boolean);
  if (parts.includes("..")) return null;
  return parts.length ? `/${parts.join("/")}` : "/";
}

export function efileJoin(dir: string, name: string): string {
  const base = cleanEfilePath(dir) ?? "/";
  const leaf = String(name ?? "").replace(/^\/+|\/+$/g, "");
  return leaf ? (base === "/" ? `/${leaf}` : `${base}/${leaf}`) : base;
}

export function efileParent(path: string): string | null {
  const clean = cleanEfilePath(path);
  if (!clean || clean === "/") return null;
  const parts = clean.split("/").filter(Boolean);
  return parts.length > 1 ? `/${parts.slice(0, -1).join("/")}` : "/";
}

/** Breadcrumbs from the root: [{ label: "/", path: "/" }, { label: "public", path: "/public" }, …]. */
export function efileCrumbs(path: string): Array<{ label: string; path: string }> {
  const clean = cleanEfilePath(path) ?? "/";
  const parts = clean.split("/").filter(Boolean);
  return [{ label: "/", path: "/" }, ...parts.map((p, i) => ({ label: p, path: `/${parts.slice(0, i + 1).join("/")}` }))];
}

/** A new folder name, or the reason it is refused. */
export function folderNameError(name: string): string | null {
  const n = String(name ?? "").trim();
  if (!n) return "请输入文件夹名";
  if (n.includes("/") || n === "." || n === ".." || /[\r\n\0]/.test(n)) return "只能是单级文件夹名，不能含 / 或 ..";
  if (n.length > 255) return "文件夹名过长";
  return null;
}

export function formatBytes(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n) || n < 0) return "";
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v >= 100 ? Math.round(v) : v.toFixed(1)} ${units[i]}`;
}

// ── Errors ───────────────────────────────────────────────────────────────────

const CODE_TEXT: Record<string, string> = {
  BW1000_LOW_PPN: `BW1000 / DCU 作业每节点至少 ${BW1000_MIN_PPN} 核，防止 cgroup 内存 OOM`,
  FORBIDDEN: "需要 writer 或 admin 角色",
  UNAUTHORIZED: "未登录或登录已过期",
  CONFIRMATION_REQUIRED: "需要二次确认",
  INVALID_PARAMETER: "参数不合法",
  NOT_FOUND: "目标不存在",
  SCNET_CLUSTER_NOT_FOUND: "没有可用的 SCNet HPC 集群",
  SCNET_UNAVAILABLE: "SCNet 插件已停用或未注册",
  SCNET_UPSTREAM_ERROR: "SCNet 接口返回错误",
};

export function hpcErrorText(err: unknown): string {
  const code = err && typeof err === "object" && "code" in err ? String((err as { code?: unknown }).code ?? "") : "";
  const msg = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  const known = CODE_TEXT[code];
  if (!known) return msg || "请求失败";
  return msg && !msg.includes(known) ? `${known}：${msg}` : known;
}
