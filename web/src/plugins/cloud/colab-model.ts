// Pure helpers for the Google Colab section of the cloud page: normalisers for every
// `/api/plugins/colab/*` answer (rexp/hub/plugins/modules/colab.py over the google-colab-cli
// provider) plus the display logic. No React / lucide imports, so they run under `node --test`.
import { formatDuration } from "../../lib/format";
import type {
  AuthUser,
  ColabAccount,
  ColabJob,
  ColabJobMode,
  ColabLiveSession,
  ColabPooledSession,
  ColabSchedulerSummary,
  ColabSessionsResponse,
  ColabStartSessionPayload,
  ColabStatus,
  ColabSubmitPayload,
  ColabUsage,
} from "../../types";

// ── Primitive coercion ───────────────────────────────────────────────────────

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => Boolean(v) && typeof v === "object" && !Array.isArray(v);
const str = (v: unknown): string => (typeof v === "string" ? v.trim() : "");
const strOrNull = (v: unknown): string | null => str(v) || null;

function num(v: unknown): number | null {
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string" && v.trim() !== "") {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

const nonNeg = (v: unknown): number | null => {
  const n = num(v);
  return n !== null && n >= 0 ? n : null;
};
const positive = (v: unknown): number | null => {
  const n = num(v);
  return n !== null && n > 0 ? n : null;
};
const posInt = (v: unknown): number | null => {
  const n = num(v);
  return n !== null && n >= 1 ? Math.floor(n) : null;
};

/** Epoch ms from ms, seconds (the CLI may print either) or an ISO string; null when unknown. */
function stamp(v: unknown): number | null {
  const n = num(v);
  if (n !== null) return n > 0 ? (n < 1e11 ? Math.round(n * 1000) : Math.round(n)) : null;
  const s = str(v);
  if (!s) return null;
  const t = Date.parse(s);
  return Number.isFinite(t) && t > 0 ? t : null;
}

function counts(v: unknown): Record<string, number> {
  if (!isObj(v)) return {};
  const out: Record<string, number> = {};
  for (const [k, x] of Object.entries(v)) {
    const n = nonNeg(x);
    if (n !== null) out[k] = Math.floor(n);
  }
  return out;
}

function clip(s: string, max: number): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

/** Never let `user:password@` reach the DOM, even from an older Hub that forgot to redact. */
export function stripProxyCredentials(url: unknown): string | null {
  const s = str(url);
  if (!s || /[\r\n\0]/.test(s)) return null;
  return s.replace(/^([A-Za-z][A-Za-z0-9+.-]*:\/\/)[^/@\s]*@/, "$1");
}

// ── Normalisers ──────────────────────────────────────────────────────────────

export const COLAB_IDENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
export const COLAB_ACCEL_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;

function normalizeAccount(raw: unknown): ColabAccount | null {
  if (!isObj(raw)) return null;
  const name = str(raw.name);
  if (!name) return null;
  // `configDir` (a Hub filesystem path) is deliberately dropped: the UI never shows it.
  return {
    name,
    proxyUrl: stripProxyCredentials(raw.proxyUrl),
    // No invented default: an account without a reported limit inherits the provider's setting.
    maxConcurrency: posInt(raw.maxConcurrency),
    minCcuBalance: nonNeg(raw.minCcuBalance) ?? 0,
    hasToken: raw.hasToken === true,
    configured: raw.configured === true,
  };
}

function normalizeUsage(raw: Obj): ColabUsage {
  const balance = nonNeg(raw.ccuBalance);
  const burn = nonNeg(raw.burnRatePerHour);
  const est = nonNeg(raw.estimatedHoursRemaining);
  return {
    account: str(raw.account),
    configured: raw.configured === true,
    ccuBalance: balance,
    burnRatePerHour: burn,
    estimatedHoursRemaining: est ?? (balance !== null && burn !== null && burn > 0 ? balance / burn : null),
    tier: strOrNull(raw.tier),
    checkedAt: stamp(raw.checkedAt),
    message: clip(str(raw.message), 200),
  };
}

function normalizeScheduler(raw: Obj): ColabSchedulerSummary {
  // `dbPath` (a Hub filesystem path) is deliberately dropped.
  return {
    maxConcurrencyPerAccount: posInt(raw.maxConcurrencyPerAccount),
    minCcuBalance: nonNeg(raw.minCcuBalance) ?? 0,
    maxBurnRate: positive(raw.maxBurnRate),
    defaultIdleTimeoutSeconds: nonNeg(raw.defaultIdleTimeoutSeconds),
    jobsByStatus: counts(raw.jobsByStatus),
    runningByAccount: counts(raw.runningByAccount),
    pooledSessions: counts(raw.pooledSessions),
  };
}

/** `GET /status` from any Hub version. Anything but `enabled: true` is a disabled provider. */
export function normalizeColabStatus(raw: unknown): ColabStatus {
  const r = isObj(raw) ? raw : {};
  const accounts = Array.isArray(r.accounts) ? r.accounts.map(normalizeAccount).filter((a): a is ColabAccount => a !== null) : [];
  return {
    enabled: r.enabled === true,
    configured: r.configured === true,
    cliAvailable: r.cliAvailable === true,
    proxyConfigured: r.proxyConfigured === true,
    proxyUrl: stripProxyCredentials(r.proxyUrl),
    defaultAccount: strOrNull(r.defaultAccount),
    accounts,
    minCcuBalance: nonNeg(r.minCcuBalance) ?? 0,
    maxBurnRate: positive(r.maxBurnRate),
    maxConcurrencyPerAccount: posInt(r.maxConcurrencyPerAccount),
    message: clip(str(r.message), 300),
    scheduler: isObj(r.scheduler) ? normalizeScheduler(r.scheduler) : null,
    usage: isObj(r.usage) ? normalizeUsage(r.usage) : null,
    usageError: strOrNull(r.usageError) ? clip(str(r.usageError), 300) : null,
  };
}

/** A command we hand to the clipboard: one line, no control characters, bounded. */
function safeCommand(v: unknown): string | null {
  const s = str(v);
  if (!s || s.length > 2000 || /[\0-\x1f\x7f]/.test(s)) return null;
  return s;
}

export function normalizeLiveSession(raw: unknown): ColabLiveSession | null {
  if (!isObj(raw)) return null;
  const name = str(raw.name);
  if (!name) return null;
  return {
    name,
    account: str(raw.account),
    status: str(raw.status).toLowerCase() || "running",
    gpu: strOrNull(raw.gpu),
    tpu: strOrNull(raw.tpu),
    highMem: raw.highMem === true,
    runtimeId: strOrNull(raw.runtimeId),
    createdAt: stamp(raw.createdAt),
    sshProxyCommand: safeCommand(raw.sshProxyCommand),
    createdBy: strOrNull(raw.createdBy),
  };
}

function normalizePooledSession(raw: unknown): ColabPooledSession | null {
  if (!isObj(raw)) return null;
  const name = str(raw.name);
  if (!name) return null;
  return {
    name,
    account: str(raw.account),
    gpu: strOrNull(raw.gpu),
    tpu: strOrNull(raw.tpu),
    highMem: raw.highMem === true,
    status: str(raw.status).toLowerCase() || "ready",
    activeJobId: strOrNull(raw.activeJobId),
    idleTimeoutSeconds: nonNeg(raw.idleTimeoutSeconds),
    createdAt: stamp(raw.createdAt),
    lastUsedAt: stamp(raw.lastUsedAt),
    stoppedAt: stamp(raw.stoppedAt),
    createdBy: strOrNull(raw.createdBy),
  };
}

export function normalizeColabSessions(raw: unknown): ColabSessionsResponse {
  const r = isObj(raw) ? raw : {};
  const accountErrors: Record<string, string> = {};
  if (isObj(r.accountErrors)) {
    for (const [k, v] of Object.entries(r.accountErrors)) {
      const msg = clip(typeof v === "string" ? v : JSON.stringify(v), 200);
      if (msg) accountErrors[k] = msg;
    }
  }
  return {
    configured: r.configured === true,
    cliAvailable: r.cliAvailable === true,
    sessions: Array.isArray(r.sessions) ? r.sessions.map(normalizeLiveSession).filter((s): s is ColabLiveSession => s !== null) : [],
    pooledSessions: Array.isArray(r.pooledSessions)
      ? r.pooledSessions.map(normalizePooledSession).filter((s): s is ColabPooledSession => s !== null)
      : [],
    accountErrors,
    message: clip(str(r.message), 300),
  };
}

export function normalizeColabJob(raw: unknown): ColabJob | null {
  if (!isObj(raw)) return null;
  const jobId = str(raw.jobId);
  if (!jobId) return null;
  const exit = num(raw.exitCode);
  return {
    jobId,
    name: str(raw.name) || jobId,
    mode: raw.mode === "pooled" ? "pooled" : "ephemeral",
    account: str(raw.account),
    gpu: strOrNull(raw.gpu),
    tpu: strOrNull(raw.tpu),
    highMem: raw.highMem === true,
    sessionName: strOrNull(raw.sessionName),
    command: clip(str(raw.command), 2000),
    status: str(raw.status).toLowerCase() || "queued",
    exitCode: exit !== null && Number.isInteger(exit) ? exit : null,
    error: strOrNull(raw.error) ? clip(str(raw.error), 400) : null,
    createdAt: stamp(raw.createdAt),
    startedAt: stamp(raw.startedAt),
    finishedAt: stamp(raw.finishedAt),
    updatedAt: stamp(raw.updatedAt),
    submittedBy: strOrNull(raw.submittedBy),
  };
}

export function normalizeColabJobs(raw: unknown): ColabJob[] {
  const list = isObj(raw) && Array.isArray(raw.jobs) ? raw.jobs : Array.isArray(raw) ? raw : [];
  return list.map(normalizeColabJob).filter((j): j is ColabJob => j !== null);
}

// ── Readiness + standby guidance ─────────────────────────────────────────────

/** disabled: provider off / not registered (always under `--mock`); no-cli / no-oauth: quiet standby. */
export type ColabReadiness = "disabled" | "no-cli" | "no-oauth" | "ready";

export function colabReadiness(s: Pick<ColabStatus, "enabled" | "cliAvailable" | "configured">): ColabReadiness {
  if (!s.enabled) return "disabled";
  if (!s.cliAvailable) return "no-cli";
  if (!s.configured) return "no-oauth";
  return "ready";
}

export const READINESS_LABEL: Record<ColabReadiness, string> = {
  disabled: "未启用",
  "no-cli": "待机，缺 CLI",
  "no-oauth": "待机，未授权",
  ready: "已接入",
};

/**
 * What to do next, per standby reason. Back-ticked spans render as inline code. Calm wording on
 * purpose: an unconfigured Colab is a normal state of a Hub, not an error.
 */
export const STANDBY_GUIDE: Record<Exclude<ColabReadiness, "ready">, { title: string; detail: string; steps: string[] }> = {
  disabled: {
    title: "Google Colab Provider 未启用",
    detail: "Hub 未注册或已停用 colab Provider，不会调用任何 Colab 接口（`--mock` 演示模式下始终停用）。",
    steps: [
      "在 `plugins.yaml` 中设置 `plugins.providers.colab.enabled: true`",
      "在插件与节点页点「热重载插件」，或重启 Hub",
    ],
  },
  "no-cli": {
    title: "未检测到 colab CLI",
    detail: "Hub 主机上找不到 google-colab-cli 可执行文件，插件已静默待机。",
    steps: [
      "在 Hub 主机安装 google-colab-cli，确认 `colab` 在 PATH 中",
      "或用 `plugins.providers.colab.binary`（环境变量 `COLAB_CLI_BIN`）指定可执行文件路径",
    ],
  },
  "no-oauth": {
    title: "colab CLI 尚未授权",
    detail: "已找到 colab CLI，但没有任何账号的 OAuth 凭据，插件已静默待机。",
    steps: [
      "在 Hub 主机用 google-colab-cli 完成 Google 账号 OAuth 授权，凭据写入该账号的配置目录（`accounts[].configDir`）",
      "或为 Hub 进程设置环境变量 `COLAB_OAUTH_TOKEN`",
    ],
  },
};

/** Splits a guide line on back-ticks: odd segments are inline code. */
export function splitCode(text: string): Array<{ code: boolean; text: string }> {
  return text
    .split("`")
    .map((t, i) => ({ code: i % 2 === 1, text: t }))
    .filter((p) => p.text !== "");
}

// ── Per-account concurrency (configured on the Hub, never assumed here) ──────

/** A usable limit (integer >= 1) or null. */
function limitOf(v: number | null | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) && v >= 1 ? Math.floor(v) : null;
}

/**
 * Configured live-runtime limit for an account, exactly as the Hub reports it: the account's own
 * `maxConcurrency`, else the provider's `maxConcurrencyPerAccount`, tightened by the scheduler
 * module's `maxConcurrencyPerAccount` when set (same rule as `_account_limit`). `null` when the
 * Hub reports no limit at all (provider disabled / older Hub): callers say so, never guess a number.
 */
export function effectiveMaxConcurrent(
  s: Pick<ColabStatus, "accounts" | "defaultAccount" | "maxConcurrencyPerAccount" | "scheduler">,
  account?: string | null
): number | null {
  const want = account || s.defaultAccount;
  const acct = s.accounts.find((a) => a.name === want) ?? (account ? undefined : s.accounts[0]);
  const prov = limitOf(acct?.maxConcurrency) ?? limitOf(s.maxConcurrencyPerAccount);
  const mod = limitOf(s.scheduler?.maxConcurrencyPerAccount);
  if (prov === null) return mod;
  return mod === null ? prov : Math.min(mod, prov);
}

/** `每账号并发上限 2`, or that the Hub reported none. */
export function concurrencyLabel(limit: number | null | undefined): string {
  const k = limitOf(limit);
  return k === null ? "每账号并发上限未上报" : `每账号并发上限 ${k}`;
}

export function concurrencyExplain(limit: number | null | undefined): string {
  const k = limitOf(limit);
  return k === null
    ? "Hub 未上报每账号并发上限（Provider 未启用或 Hub 版本较旧），实际上限以 Hub 的 maxConcurrencyPerAccount 配置为准：超出上限的 pooled 任务排队等待，同账号任务共用同一出口 IP。"
    : `同一 Google 账号最多同时保持 ${k} 个活动运行时：超出上限的 pooled 任务排队复用已有运行时，同账号任务共用同一出口 IP；配置（GPU / High-RAM）不同的任务会先停掉空闲运行时再新建。`;
}

export interface AccountOccupancy {
  name: string;
  hasToken: boolean;
  active: number;
  /** Configured limit for this account; null = the Hub reported none. */
  limit: number | null;
  queued: number;
}

/** `已占 1/2`, or `已占 1` when no limit is reported. */
export function occupancyText(o: Pick<AccountOccupancy, "active" | "limit">): string {
  return o.limit === null ? `已占 ${o.active}` : `已占 ${o.active}/${o.limit}`;
}

/** At (or over) its configured limit: a new session is refused, pooled jobs queue. */
export function accountFull(o: Pick<AccountOccupancy, "active" | "limit"> | null | undefined): boolean {
  if (!o || o.limit === null) return false;
  return o.active >= o.limit;
}

/** Per account: live runtimes (non-stopped sessions) against the cap, plus queued jobs. */
export function accountOccupancy(
  s: Pick<ColabStatus, "accounts" | "defaultAccount" | "maxConcurrencyPerAccount" | "scheduler">,
  sessions: readonly Pick<ColabSessionView, "account" | "status">[],
  jobs: readonly Pick<ColabJob, "account" | "status">[]
): AccountOccupancy[] {
  return s.accounts.map((a) => ({
    name: a.name,
    hasToken: a.hasToken,
    active: sessions.filter((x) => x.account === a.name && !sessionPhase(x.status).stopped).length,
    limit: effectiveMaxConcurrent(s, a.name),
    queued: jobs.filter((j) => j.account === a.name && j.status === "queued").length,
  }));
}

// ── Sessions ─────────────────────────────────────────────────────────────────

export type ColabTone = "ok" | "warn" | "crit" | "standby" | "accent" | "off";

export function sessionPhase(status: string): { tone: ColabTone; label: string; busy: boolean; stopped: boolean } {
  const s = String(status || "").trim().toLowerCase();
  if (s === "busy") return { tone: "accent", label: "执行任务中", busy: true, stopped: false };
  if (s === "ready") return { tone: "ok", label: "空闲可复用", busy: false, stopped: false };
  if (s === "idle") return { tone: "ok", label: "空闲", busy: false, stopped: false };
  if (s === "running" || s === "connected" || s === "active") return { tone: "ok", label: "运行中", busy: false, stopped: false };
  if (s === "stopping") return { tone: "warn", label: "停止中", busy: false, stopped: false };
  if (/^(starting|pending|creating|provisioning)$/.test(s)) return { tone: "warn", label: "启动中", busy: false, stopped: false };
  if (/^(stopped|terminated|deleted)$/.test(s)) return { tone: "off", label: "已停止", busy: false, stopped: true };
  if (/(error|fail)/.test(s)) return { tone: "crit", label: "异常", busy: false, stopped: false };
  return { tone: "standby", label: s || "未知", busy: false, stopped: false };
}

export interface ColabSessionView {
  name: string;
  account: string;
  gpu: string | null;
  tpu: string | null;
  highMem: boolean;
  /** Pooled state (`ready` / `busy` / `stopping`) when tracked by the scheduler, else the CLI state. */
  status: string;
  pooled: boolean;
  live: boolean;
  activeJobId: string | null;
  /** Creator when the Hub reports it, else the submitter of the job running on it right now. */
  owner: string | null;
  ownerKind: "creator" | "job" | null;
  sshProxyCommand: string | null;
  createdAt: number | null;
  lastUsedAt: number | null;
  idleTimeoutSeconds: number | null;
}

const SESSION_RANK = (status: string): number => {
  const p = sessionPhase(status);
  return p.busy ? 0 : p.tone === "ok" ? 1 : p.tone === "warn" ? 2 : 3;
};

/**
 * One row per runtime name: the CLI's live list merged with the scheduler's pooled sessions
 * (`include_stopped`). Stopped pooled rows without a live runtime are only counted.
 */
export function mergeColabSessions(
  live: readonly ColabLiveSession[],
  pooled: readonly ColabPooledSession[],
  jobs: readonly Pick<ColabJob, "jobId" | "submittedBy">[] = []
): { active: ColabSessionView[]; stoppedCount: number } {
  const byName = new Map<string, ColabSessionView>();
  let stoppedCount = 0;
  const liveByName = new Map(live.map((l) => [l.name, l]));
  for (const p of pooled) {
    const l = liveByName.get(p.name);
    const pStopped = sessionPhase(p.status).stopped;
    if (pStopped && (!l || sessionPhase(l.status).stopped)) {
      stoppedCount += 1;
      continue;
    }
    byName.set(p.name, {
      name: p.name,
      account: p.account || l?.account || "",
      gpu: p.gpu ?? l?.gpu ?? null,
      tpu: p.tpu ?? l?.tpu ?? null,
      highMem: p.highMem || Boolean(l?.highMem),
      status: pStopped && l ? l.status : p.status,
      pooled: !pStopped,
      live: Boolean(l),
      activeJobId: p.activeJobId,
      owner: p.createdBy ?? l?.createdBy ?? null,
      ownerKind: p.createdBy || l?.createdBy ? "creator" : null,
      sshProxyCommand: l?.sshProxyCommand ?? null,
      createdAt: p.createdAt ?? l?.createdAt ?? null,
      lastUsedAt: p.lastUsedAt,
      idleTimeoutSeconds: p.idleTimeoutSeconds,
    });
  }
  for (const l of live) {
    if (byName.has(l.name)) continue;
    if (sessionPhase(l.status).stopped) {
      stoppedCount += 1;
      continue;
    }
    byName.set(l.name, {
      name: l.name,
      account: l.account,
      gpu: l.gpu,
      tpu: l.tpu,
      highMem: l.highMem,
      status: l.status,
      pooled: false,
      live: true,
      activeJobId: null,
      owner: l.createdBy,
      ownerKind: l.createdBy ? "creator" : null,
      sshProxyCommand: l.sshProxyCommand,
      createdAt: l.createdAt,
      lastUsedAt: null,
      idleTimeoutSeconds: null,
    });
  }
  const submitter = new Map(jobs.map((j) => [j.jobId, j.submittedBy]));
  const active = [...byName.values()].map((v) => {
    if (v.owner || !v.activeJobId) return v;
    const who = submitter.get(v.activeJobId) ?? null;
    return who ? { ...v, owner: who, ownerKind: "job" as const } : v;
  });
  active.sort((a, b) => SESSION_RANK(a.status) - SESSION_RANK(b.status) || a.name.localeCompare(b.name));
  return { active, stoppedCount };
}

/** "T4", "A100 High-RAM", "TPU v5e", or "CPU". */
export function acceleratorText(x: Pick<ColabSessionView, "gpu" | "tpu" | "highMem">): string {
  const base = x.gpu ? x.gpu : x.tpu ? `TPU ${x.tpu}` : "CPU";
  return x.highMem ? `${base} High-RAM` : base;
}

/**
 * Display form of the Hub's `sshProxyCommand`: environment assignments (proxy, config dirs) and
 * the absolute CLI path are hidden; only `colab ssh ...` stays readable. Copy uses the full value.
 */
export function maskSshCommand(cmd: string | null | undefined): string {
  const s = String(cmd ?? "")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/(:\/\/)[^/@\s'"]*@/g, "$1***@")
    .trim();
  if (!s) return "";
  const tokens = s.split(/\s+/);
  const i = tokens.indexOf("ssh");
  if (i < 1) return s;
  const bin = tokens[i - 1].replace(/^['"]|['"]$/g, "");
  const base = bin.split(/[\\/]/).pop() || "colab";
  const shown = /\.py$/i.test(base) ? "colab" : base;
  return `${i > 1 ? "… " : ""}${shown} ${tokens.slice(i).join(" ")}`;
}

/** Proxy endpoint with the host partly masked (`socks5://203.*.*.7:1080`, `http://proxy.***.com:3128`). */
export function maskProxyUrl(url: string | null | undefined): string | null {
  const clean = stripProxyCredentials(url);
  if (!clean) return null;
  const m = /^([A-Za-z][A-Za-z0-9+.-]*):\/\/(\[[^\]]*\]|[^:/\s?#]+)(?::(\d{1,5}))?/.exec(clean);
  if (!m) return "已配置";
  const [, scheme, host, port] = m;
  let masked: string;
  if (host.startsWith("[")) masked = "[…]";
  else if (/^\d{1,3}(\.\d{1,3}){3}$/.test(host)) {
    const p = host.split(".");
    masked = `${p[0]}.*.*.${p[3]}`;
  } else {
    const labels = host.split(".");
    masked =
      labels.length >= 3
        ? `${labels[0]}.***.${labels[labels.length - 1]}`
        : labels.length === 2
          ? `${labels[0].slice(0, 1)}***.${labels[1]}`
          : host;
  }
  return `${scheme.toLowerCase()}://${masked}${port ? `:${port}` : ""}`;
}

// ── Permissions ──────────────────────────────────────────────────────────────

/** Writers = any signed-in non-viewer (the Hub's `_require_writer`). */
export function colabCanWrite(user: Pick<AuthUser, "role"> | null | undefined): boolean {
  return Boolean(user) && user?.role !== "viewer";
}

/** Why "停止" is unavailable, or null. The Hub still has the final say (owner check, SESSION_BUSY). */
export function stopBlockReason(
  v: Pick<ColabSessionView, "status" | "activeJobId" | "owner" | "ownerKind">,
  user: Pick<AuthUser, "id" | "role"> | null | undefined
): string | null {
  if (!colabCanWrite(user)) return "只读账号不能停止会话";
  const p = sessionPhase(v.status);
  if (p.stopped || String(v.status).toLowerCase() === "stopping") return "会话已在停止";
  if (p.busy || v.activeJobId) return "会话正在执行任务，先取消该任务";
  if (user?.role !== "admin" && v.ownerKind === "creator" && v.owner && v.owner !== user?.id) {
    return "只有管理员或会话创建者可以停止";
  }
  return null;
}

export function cancelBlockReason(job: Pick<ColabJob, "status">, user: Pick<AuthUser, "role"> | null | undefined): string | null {
  if (!colabCanWrite(user)) return "只读账号不能取消任务";
  if (job.status !== "queued" && job.status !== "running") return "任务已结束";
  return null;
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

export const JOB_PHASE: Record<string, { tone: ColabTone; label: string }> = {
  queued: { tone: "standby", label: "排队中" },
  running: { tone: "accent", label: "运行中" },
  completed: { tone: "ok", label: "已完成" },
  failed: { tone: "crit", label: "失败" },
  cancelled: { tone: "off", label: "已取消" },
};

export function jobPhase(status: string): { tone: ColabTone; label: string } {
  return JOB_PHASE[String(status || "").toLowerCase()] ?? { tone: "standby", label: status || "未知" };
}

export const MODE_LABEL: Record<ColabJobMode, string> = { pooled: "复用会话", ephemeral: "一次性" };

export interface ColabJobLanes {
  running: ColabJob[];
  queued: ColabJob[];
  recent: ColabJob[];
  /** 1-based FIFO position inside the job's own account queue (the scheduler dispatches per account). */
  queuePosition: Record<string, number>;
}

export function colabJobLanes(jobs: readonly ColabJob[], recentLimit = 6): ColabJobLanes {
  const t = (x: number | null) => x ?? 0;
  const running = jobs.filter((j) => j.status === "running").sort((a, b) => t(b.startedAt) - t(a.startedAt));
  const queued = jobs.filter((j) => j.status === "queued").sort((a, b) => t(a.createdAt) - t(b.createdAt));
  const recent = jobs
    .filter((j) => j.status !== "running" && j.status !== "queued")
    .sort((a, b) => t(b.finishedAt ?? b.updatedAt) - t(a.finishedAt ?? a.updatedAt))
    .slice(0, Math.max(0, recentLimit));
  const queuePosition: Record<string, number> = {};
  const seen = new Map<string, number>();
  for (const j of queued) {
    const k = (seen.get(j.account) ?? 0) + 1;
    seen.set(j.account, k);
    queuePosition[j.jobId] = k;
  }
  return { running, queued, recent, queuePosition };
}

/** "已排队 3m" / "已运行 1h 5m" / "5m 前结束，用时 12m". `now` must be on the Hub clock. */
export function jobTimeText(job: Pick<ColabJob, "status" | "createdAt" | "startedAt" | "finishedAt" | "updatedAt">, now: number): string {
  if (job.status === "queued") return job.createdAt ? `已排队 ${formatDuration(now - job.createdAt)}` : "排队中";
  if (job.status === "running") return job.startedAt ? `已运行 ${formatDuration(now - job.startedAt)}` : "启动中";
  const end = job.finishedAt ?? job.updatedAt;
  const took = job.finishedAt && job.startedAt && job.finishedAt >= job.startedAt ? `，用时 ${formatDuration(job.finishedAt - job.startedAt)}` : "";
  return `${end ? `${formatDuration(now - end)} 前结束` : "已结束"}${took}`;
}

// ── CCU ──────────────────────────────────────────────────────────────────────

export interface CcuReadout {
  balance: number | null;
  burn: number | null;
  hours: number | null;
  /** Strictest configured ceiling (provider vs module), CCU / h. */
  maxBurn: number | null;
  /** burn / maxBurn (> 1 = over the guard); null without a ceiling or a reading. */
  burnRatio: number | null;
  minBalance: number;
  low: boolean;
  over: boolean;
  tier: string | null;
}

export function ccuReadout(s: Pick<ColabStatus, "usage" | "maxBurnRate" | "minCcuBalance" | "scheduler" | "accounts" | "defaultAccount">): CcuReadout {
  const u = s.usage;
  const balance = u?.ccuBalance ?? null;
  const burn = u?.burnRatePerHour ?? null;
  const ceilings = [s.maxBurnRate, s.scheduler?.maxBurnRate ?? null].filter((x): x is number => typeof x === "number" && x > 0);
  const maxBurn = ceilings.length ? Math.min(...ceilings) : null;
  const acct = s.accounts.find((a) => a.name === (u?.account || s.defaultAccount));
  const minBalance = Math.max(0, s.minCcuBalance, s.scheduler?.minCcuBalance ?? 0, acct?.minCcuBalance ?? 0);
  const burnRatio = burn !== null && maxBurn !== null ? burn / maxBurn : null;
  return {
    balance,
    burn,
    hours: u?.estimatedHoursRemaining ?? null,
    maxBurn,
    burnRatio,
    minBalance,
    low: balance !== null && minBalance > 0 && balance < minBalance,
    over: burnRatio !== null && burnRatio > 1,
    tier: u?.tier ?? null,
  };
}

export function formatCcu(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return v >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(v >= 100 ? 0 : 1);
}

export function formatHours(h: number | null | undefined): string {
  if (h === null || h === undefined || !Number.isFinite(h) || h < 0) return "—";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} 分钟`;
  if (h < 48) return `${h.toFixed(1)} 小时`;
  return `${(h / 24).toFixed(1)} 天`;
}

// ── Forms ────────────────────────────────────────────────────────────────────

export const COLAB_GPU_CHOICES = ["T4", "L4", "A100", "H100"] as const;
export const COLAB_COMMAND_MAX = 8000;

export interface ColabSubmitForm {
  mode: ColabJobMode;
  command: string;
  gpu: string;
  account: string;
}

export type ColabFormErrors = Partial<Record<"command" | "gpu" | "account", string>>;

function identError(v: string, re: RegExp, what: string): string | undefined {
  const t = v.trim();
  return t && !re.test(t) ? `${what}只能以字母或数字开头，含字母、数字、点、横线、下划线` : undefined;
}

export function validateColabSubmit(f: ColabSubmitForm): ColabFormErrors {
  const errors: ColabFormErrors = {};
  const cmd = f.command.trim();
  if (!cmd) errors.command = f.mode === "pooled" ? "请输入要执行的 Shell 命令" : "请输入要运行的 Python 代码";
  else if (cmd.length > COLAB_COMMAND_MAX) errors.command = `不超过 ${COLAB_COMMAND_MAX} 字符`;
  else if (cmd.includes("\0")) errors.command = "包含非法控制字符";
  const gpu = identError(f.gpu, COLAB_ACCEL_RE, "GPU 型号");
  if (gpu) errors.gpu = gpu;
  const acct = identError(f.account, COLAB_IDENT_RE, "账号名");
  if (acct) errors.account = acct;
  return errors;
}

/** Empty GPU / account are omitted, so the Hub applies CPU / the default account. */
export function buildColabSubmit(f: ColabSubmitForm): ColabSubmitPayload {
  const gpu = f.gpu.trim();
  const account = f.account.trim();
  return { mode: f.mode, command: f.command.trim(), ...(gpu ? { gpu } : {}), ...(account ? { account } : {}) };
}

export function buildColabStart(f: { gpu: string; account: string; highMem: boolean; pooled: boolean }): ColabStartSessionPayload {
  const gpu = f.gpu.trim();
  const account = f.account.trim();
  return { ...(gpu ? { gpu } : {}), ...(account ? { account } : {}), ...(f.highMem ? { highMem: true } : {}), pooled: f.pooled };
}

// ── Errors ───────────────────────────────────────────────────────────────────

const CODE_TEXT: Record<string, string> = {
  CCU_GUARD_REJECTED: "CCU 守卫拒绝",
  CONCURRENCY_LIMIT_EXCEEDED: "账号并发已满",
  COLAB_UNAVAILABLE: "Colab 不可用",
  SESSION_BUSY: "会话正在执行任务，先取消该任务再停止",
  FORBIDDEN: "无权限",
  FORBIDDEN_SCRIPT_PATH: "脚本路径不在白名单内",
  INVALID_REQUEST: "参数无效",
  NOT_FOUND: "目标不存在",
  COLAB_CLI_ERROR: "colab CLI 执行失败",
  CONFIRMATION_REQUIRED: "需要二次确认",
  UNAUTHORIZED: "未登录",
};

/** "账号并发已满：Account 'default' already has 1/1 ..." from an ApiError's `code` + message. */
export function colabErrorText(err: unknown): string {
  const code = err && typeof err === "object" && "code" in err ? String((err as { code?: unknown }).code ?? "") : "";
  const msg = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  const head = CODE_TEXT[code];
  if (!head) return msg || "请求失败";
  return msg && !msg.includes(head) ? `${head}：${msg}` : head;
}
