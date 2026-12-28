// Pure helpers for the cloud page: no React / lucide imports, so they run under `node --test`.
import type {
  Capabilities,
  CloudInstance,
  CloudPowerAction,
  CloudProviderStatus,
  CloudRegionErrors,
  CloudSlurmAttachment,
  CloudSlurmAttachmentsResponse,
  CloudSlurmAttachPayload,
  CloudSshInfo,
} from "../../types";

export const PROVIDER_SHORT: Record<string, string> = { autodl: "AutoDL", scnet: "SCNet", mornai: "MornAI" };

/** disabled: switched off in Hub plugin config; ready: credentials present; standby: no credentials, silent. */
export type ProviderState = "disabled" | "ready" | "standby";

const PROVIDER_STATE_TEXT: Record<ProviderState, { label: string; detail: string }> = {
  disabled: { label: "已停用", detail: "该供应商已在 Hub 插件配置中停用，不会发起任何请求" },
  ready: { label: "已接入", detail: "已接入" },
  standby: { label: "未配置，待机", detail: "未配置访问凭据，插件静默待机，不会发起任何请求" },
};

/**
 * Card status of a provider. `label` / `detail` are always the fixed Chinese copy of the state;
 * the Hub's raw (English) `message` is only returned as `title`, for a tooltip, never as body text.
 */
export function providerStatusMeta(p: Pick<CloudProviderStatus, "enabled" | "configured" | "message">): {
  state: ProviderState;
  label: string;
  detail: string;
  title: string | undefined;
} {
  const state: ProviderState = !p.enabled ? "disabled" : p.configured ? "ready" : "standby";
  const raw = typeof p.message === "string" ? clip(p.message, 300) : "";
  return { state, ...PROVIDER_STATE_TEXT[state], title: raw || undefined };
}

/**
 * billing    full GPU instance running (GPU price applies)
 * nogpu      running in no-GPU mode (AutoDL `non_gpu`): billed at a different, small rate
 * transition starting / stopping / creating …: treat as billing until it settles
 * failed     provider reports an error state
 * off        shut down
 */
export type Phase = "billing" | "nogpu" | "transition" | "failed" | "off";

const RUNNING = new Set(["running", "run", "active", "started", "on", "online"]);
const NON_GPU_RE = /(non_?gpu|no_?gpu|without_?gpu|cpu_?only)/;
// Only the *-ing forms: "stopped" / "released" / "terminated" are settled states, not transitions.
const TRANSITION_RE =
  /(start|boot|creat|pending|init|restart|stopping|shutting|releasing|terminating|suspending|deleting|queu|waiting|deploy|resum|upgrad|scheduling)/;

function norm(v: string | null | undefined): string {
  return String(v ?? "")
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, "_");
}

/** The Hub flags no-GPU mode on the instance (`nonGpuMode` / AutoDL `startMode: "non_gpu"`), whatever its status. */
function flaggedNonGpu(startMode: string | null | undefined, nonGpuMode: boolean | null | undefined): boolean {
  return nonGpuMode === true || NON_GPU_RE.test(norm(startMode));
}

/**
 * AutoDL reports a no-GPU instance as plain `status: "running"` plus `startMode: "non_gpu"` /
 * `nonGpuMode: true`: only a *running* status turns that into `nogpu`. A shut-down instance keeps its
 * last `startMode`, so `shutdown` + `non_gpu` is still `off`.
 */
export function phaseOf(
  status: string | null | undefined,
  startMode?: string | null,
  nonGpuMode?: boolean | null
): Phase {
  const s = norm(status);
  if (!s) return "off";
  if (NON_GPU_RE.test(s)) return "nogpu";
  if (RUNNING.has(s)) return flaggedNonGpu(startMode, nonGpuMode) ? "nogpu" : "billing";
  if (/(fail|error|abnormal|exception)/.test(s)) return "failed";
  if (TRANSITION_RE.test(s)) return "transition";
  return "off";
}

export function phaseOfInstance(inst: Pick<CloudInstance, "status" | "startMode" | "nonGpuMode">): Phase {
  return phaseOf(inst.status, inst.startMode, inst.nonGpuMode);
}

/**
 * Real hourly cost of a no-GPU instance. Only trusted when the Hub flags the mode itself: it then
 * puts the no-GPU rate in `hourlyPrice` (the GPU rate moves to `gpuHourlyPrice`). Null otherwise.
 */
export function noGpuHourlyOf(
  inst: Pick<CloudInstance, "startMode" | "nonGpuMode" | "hourlyPrice">
): number | null {
  const p = inst.hourlyPrice;
  return flaggedNonGpu(inst.startMode, inst.nonGpuMode) && typeof p === "number" && Number.isFinite(p) && p > 0 ? p : null;
}

/** The "运行中" lane: anything that is (or may soon be) billing. */
export function inBillingLane(p: Phase): boolean {
  return p === "billing" || p === "nogpu" || p === "transition";
}

/** GPU hourly price applies only to full-GPU and transitional instances, never to no-GPU mode. */
export function countsTowardBurn(p: Phase): boolean {
  return p === "billing" || p === "transition";
}

/**
 * Whether "无卡开机" may be offered for this instance: the provider must advertise `nonGpu`, and
 * AutoDL Pro instances reject `non_gpu` outright (HTTP 400), so they never get the button.
 */
export function canNonGpuOf(
  caps: Partial<Pick<Capabilities, "nonGpu">> | null | undefined,
  inst: Pick<CloudInstance, "provider" | "tier">
): boolean {
  return caps?.nonGpu === true && !(String(inst.provider) === "autodl" && inst.tier === "pro");
}

/**
 * The action that reverts `action`, judged from the phase the instance was in *before* it ran.
 * Undoing a shutdown of a no-GPU instance must go back to no-GPU mode — never `on`, which would
 * start full GPU billing — and offers no undo at all when no-GPU mode is unavailable.
 */
export function undoActionOf(action: CloudPowerAction, prevPhase: Phase, canNonGpu: boolean): CloudPowerAction | null {
  switch (action) {
    case "on":
    case "non_gpu":
      return "off";
    case "off":
      if (prevPhase === "nogpu") return canNonGpu ? "non_gpu" : null;
      return "on";
    default:
      return null;
  }
}

/** Instance ids are only unique per provider: every busy flag / list key uses provider + id. */
export function instKey(inst: Pick<CloudInstance, "provider" | "id">): string {
  return `${inst.provider}:${inst.id}`;
}

export function money(v: number | null | undefined, currency = "CNY"): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const c = (currency || "CNY").toUpperCase();
  const sym = c === "CNY" || c === "RMB" ? "¥" : c === "USD" ? "$" : `${c} `;
  return `${sym}${v.toFixed(2)}`;
}

export type CurrencyTotals = Array<[currency: string, amount: number]>;

function sumByCurrency(
  instances: readonly CloudInstance[],
  priceOf: (inst: CloudInstance) => number | null | undefined
): CurrencyTotals {
  const sums = new Map<string, number>();
  for (const inst of instances) {
    const price = priceOf(inst);
    if (typeof price !== "number" || !Number.isFinite(price) || price <= 0) continue;
    const c = (inst.currency || "CNY").toUpperCase();
    sums.set(c, (sums.get(c) ?? 0) + price);
  }
  return [...sums.entries()].sort(([a], [b]) => (a === "CNY" ? -1 : b === "CNY" ? 1 : a.localeCompare(b)));
}

/** Hourly GPU burn per currency — mixing ¥ and $ into one number would be a lie. CNY first. */
export function burnByCurrency(instances: readonly CloudInstance[]): CurrencyTotals {
  return sumByCurrency(instances, (i) => (countsTowardBurn(phaseOfInstance(i)) ? i.hourlyPrice : null));
}

/** Hourly cost of the instances running in no-GPU mode (Hub-priced ones only), per currency. */
export function noGpuBurnByCurrency(instances: readonly CloudInstance[]): CurrencyTotals {
  return sumByCurrency(instances, (i) => (phaseOfInstance(i) === "nogpu" ? noGpuHourlyOf(i) : null));
}

export function scaleTotals(totals: CurrencyTotals, k: number): CurrencyTotals {
  return totals.map(([c, v]): [string, number] => [c, v * k]);
}

/** "¥12.30 + $1.20", or "—" when nothing is billing. */
export function moneyList(totals: CurrencyTotals): string {
  const parts = totals.filter(([, v]) => Number.isFinite(v) && v > 0).map(([c, v]) => money(v, c));
  return parts.length ? parts.join(" + ") : "—";
}

function clip(s: string, max = 160): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}

/** Per-region failures as display lines; accepts both the map and the list shapes. */
export function regionErrorList(re: CloudRegionErrors | null | undefined): string[] {
  if (!re) return [];
  if (Array.isArray(re)) {
    return re
      .map((e) => {
        if (typeof e === "string") return clip(e);
        if (!e || typeof e !== "object") return "";
        const where = e.region || e.clusterId || "";
        const what = e.error || e.message || "读取失败";
        return clip(where ? `${where}：${what}` : what);
      })
      .filter(Boolean);
  }
  if (typeof re === "object") {
    return Object.entries(re)
      .map(([region, msg]) => clip(`${region}：${typeof msg === "string" ? msg : JSON.stringify(msg)}`))
      .filter(Boolean);
  }
  return [];
}

// ── SSH normalisation ────────────────────────────────────────────────────────
// Whatever a provider returns ends up pasted into someone's shell: only plain `ssh` argv tokens
// survive — no quotes, `$`, backticks, `;`, `|`, `&`, redirects or newlines.

const SAFE_SSH_RE = /^ssh(?: +[A-Za-z0-9._@:=/[\]-]+)+$/;
const HOST_RE = /^(?:[A-Za-z0-9](?:[A-Za-z0-9.-]{0,252})|\[[0-9A-Fa-f:.]+\])$/;
const USER_RE = /^[A-Za-z_][A-Za-z0-9._-]{0,31}$/;
const ENDPOINT_RE = /^(?:ssh:\/\/)?(?:([^@\s/]+)@)?(\[[0-9A-Fa-f:.]+\]|[^:/\s]+)(?::(\d{1,5}))?\/?$/;

/** A provider-supplied `ssh …` line, whitespace-collapsed, if it contains nothing but safe tokens. */
export function safeSshCommand(cmd: string | null | undefined): string | null {
  const c = String(cmd ?? "")
    .replace(/[\t ]+/g, " ")
    .trim();
  return SAFE_SSH_RE.test(c) && c.length <= 300 ? c : null;
}

function buildSsh(host: string, port: number | null | undefined, user: string | null | undefined): string | null {
  if (!HOST_RE.test(host)) return null;
  const u = user && USER_RE.test(user) ? user : "root";
  const p = typeof port === "number" && Number.isInteger(port) && port >= 1 && port <= 65535 ? port : 22;
  return p === 22 ? `ssh ${u}@${host}` : `ssh -p ${p} ${u}@${host}`;
}

function fromEndpoint(raw: string | null | undefined, user: string | null | undefined): string | null {
  const m = ENDPOINT_RE.exec(String(raw ?? "").trim());
  if (!m) return null;
  const port = m[3] ? Number(m[3]) : null;
  return buildSsh(m[2], port, m[1] || user);
}

/**
 * One copyable ssh command from any provider shape: a ready `commandHint`, explicit
 * host/port/user, SCNet `sshUrl` (command line, `ssh://` URL or `user@host:port`) or `serviceIp`
 * (`host[:port]`). Returns null when nothing safe can be built.
 */
export function sshCommandOf(info: Partial<CloudSshInfo> | null | undefined): string | null {
  if (!info) return null;
  const direct = safeSshCommand(info.commandHint);
  if (direct) return direct;
  if (info.host) {
    const built = buildSsh(String(info.host).trim(), info.port ?? null, info.user ?? null);
    if (built) return built;
  }
  const url = String(info.sshUrl ?? "").trim();
  if (url) {
    const asCmd = safeSshCommand(url);
    if (asCmd) return asCmd;
    const asEndpoint = fromEndpoint(url, info.user ?? null);
    if (asEndpoint) return asEndpoint;
  }
  return fromEndpoint(info.serviceIp, info.user ?? null);
}

/** Non-ssh hint such as "jupyter-terminal": the instance is reachable only through a web console. */
export function webTerminalHint(info: Partial<CloudSshInfo> | null | undefined): string | null {
  const hint = String(info?.commandHint ?? "").trim();
  if (!hint || /^ssh\b/.test(hint)) return null;
  return clip(hint.replace(/[^\w .:/@-]/g, ""), 40) || null;
}

// ── Cloud instance → Slurm node ──────────────────────────────────────────────
// `GET /api/plugins/cloud/slurm-attachments` + admin `…/slurm-attach` / `…/slurm-detach`
// (rexp/hub/slurm_cloud.py). Whatever shape a Hub answers, the page only ever sees the normalised
// records below: missing / partial fields can never crash a card.

/** Partition a Hub attaches cloud instances to unless configured otherwise. */
export const DEFAULT_SLURM_CLOUD_PARTITION = "zone-cloud";

/** Statuses that still own a Slurm node, an SSH tunnel or both (`detached` owns nothing). */
const SLURM_ACTIVE: ReadonlySet<string> = new Set(["attached", "attaching", "error"]);

function text(v: unknown): string {
  if (typeof v === "string") return v.trim();
  if (typeof v === "number" && Number.isFinite(v)) return String(v);
  return "";
}

function intIn(v: unknown, min: number, max: number): number | null {
  const n = typeof v === "number" ? v : typeof v === "string" && /^\d+$/.test(v.trim()) ? Number(v.trim()) : Number.NaN;
  return Number.isInteger(n) && n >= min && n <= max ? n : null;
}

function record(v: unknown): Record<string, unknown> {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

/**
 * One attachment from any Hub version (camelCase, or the snake_case of a raw DB row), or null
 * without a provider + instance id. A missing status means "attached": the Hub lists only
 * non-detached rows unless `includeDetached` is asked for.
 */
export function normalizeSlurmAttachment(raw: unknown): CloudSlurmAttachment | null {
  const r = record(raw);
  const provider = text(r.provider).toLowerCase();
  const instanceId = text(r.instanceId ?? r.instance_id);
  if (!provider || !instanceId) return null;
  return {
    provider,
    instanceId,
    nodeName: text(r.nodeName ?? r.node_name),
    partition: text(r.partition),
    localPort: intIn(r.localPort ?? r.local_port, 1, 65535),
    sshHost: text(r.sshHost ?? r.ssh_host),
    sshPort: intIn(r.sshPort ?? r.ssh_port, 1, 65535),
    sshUser: text(r.sshUser ?? r.ssh_user),
    jumpHost: text(r.jumpHost ?? r.jump_host),
    gpuType: text(r.gpuType ?? r.gpu_type),
    gpuCount: intIn(r.gpuCount ?? r.gpu_count, 0, 1024) ?? 0,
    status: text(r.status).toLowerCase() || "attached",
    tunnelPid: intIn(r.tunnelPid ?? r.tunnel_pid, 1, 2 ** 31),
    attachedAtMs: intIn(r.attachedAtMs ?? r.attached_at_ms, 1, Number.MAX_SAFE_INTEGER),
    updatedAtMs: intIn(r.updatedAtMs ?? r.updated_at_ms, 1, Number.MAX_SAFE_INTEGER),
    lastError: clip(text(r.lastError ?? r.last_error), 240),
    createdBy: text(r.createdBy ?? r.created_by),
    mock: r.mock === true,
  };
}

/** The list answer with safe defaults; `enabled` is fail-closed (anything but `true` hides 接入 Slurm). */
export function normalizeSlurmAttachments(raw: unknown): CloudSlurmAttachmentsResponse {
  const r = record(raw);
  const rows = Array.isArray(r.attachments) ? r.attachments : [];
  return {
    enabled: r.enabled === true,
    mock: r.mock === true,
    autoAttachProviders: Array.isArray(r.autoAttachProviders) ? r.autoAttachProviders.map(text).filter(Boolean) : [],
    partition: text(r.partition) || DEFAULT_SLURM_CLOUD_PARTITION,
    attachments: rows.map(normalizeSlurmAttachment).filter((a): a is CloudSlurmAttachment => a !== null),
  };
}

/** Same `provider:id` identity as `instKey`, case-folded on the provider (the Hub lower-cases it). */
export function slurmKey(provider: string, instanceId: string): string {
  return `${String(provider ?? "").trim().toLowerCase()}:${String(instanceId ?? "").trim()}`;
}

/** Still owns a Slurm node / tunnel: attached, attaching, or failed half-way (`error`). */
export function isSlurmActive(att: Pick<CloudSlurmAttachment, "status"> | null | undefined): boolean {
  return Boolean(att) && SLURM_ACTIVE.has(String(att?.status ?? ""));
}

/** Active attachments by `slurmKey`; a duplicate keeps the most recently updated row. */
export function indexSlurmAttachments(
  list: ReadonlyArray<CloudSlurmAttachment> | null | undefined
): ReadonlyMap<string, CloudSlurmAttachment> {
  const out = new Map<string, CloudSlurmAttachment>();
  for (const att of list ?? []) {
    if (!isSlurmActive(att)) continue;
    const key = slurmKey(att.provider, att.instanceId);
    const prev = out.get(key);
    if (!prev || (att.updatedAtMs ?? 0) > (prev.updatedAtMs ?? 0)) out.set(key, att);
  }
  return out;
}

/** The active attachment of one instance, or null. */
export function slurmAttachmentOf(
  index: ReadonlyMap<string, CloudSlurmAttachment>,
  inst: Pick<CloudInstance, "provider" | "id">
): CloudSlurmAttachment | null {
  return index.get(slurmKey(String(inst.provider), inst.id)) ?? null;
}

/**
 * Whether 接入 Slurm may be offered: the Hub has cloud-to-Slurm enabled, the instance runs with its
 * GPUs (`billing`: never no-GPU mode, a transition, a failure or shut down), and it is not already
 * attached / attaching (a failed `error` attachment may be retried). A `--mock` demo instance is
 * attachable only on a mock Hub, whose Slurm side is simulated too.
 */
export function canAttachToSlurm(
  inst: Pick<CloudInstance, "status" | "startMode" | "nonGpuMode" | "mock">,
  att: Pick<CloudSlurmAttachment, "status"> | null | undefined,
  slurm: Pick<CloudSlurmAttachmentsResponse, "enabled" | "mock"> | null | undefined
): boolean {
  if (!slurm || slurm.enabled !== true) return false;
  if (phaseOfInstance(inst) !== "billing") return false;
  if (inst.mock === true && slurm.mock !== true) return false;
  const s = String(att?.status ?? "");
  return s !== "attached" && s !== "attaching";
}

/**
 * Whether 移出 Slurm may be offered: any active attachment. Not gated on `enabled` — the Hub still
 * detaches a node attached before cloud-to-Slurm was switched off, and nothing else could clean it up.
 */
export function canDetachFromSlurm(att: Pick<CloudSlurmAttachment, "status"> | null | undefined): boolean {
  return isSlurmActive(att);
}

export type SlurmTone = "accent" | "warn" | "crit" | "standby";

const SLURM_STATUS_META: Record<string, { label: string; tone: SlurmTone }> = {
  attached: { label: "Slurm 已接入", tone: "accent" },
  attaching: { label: "Slurm 接入中", tone: "warn" },
  error: { label: "Slurm 接入异常", tone: "crit" },
  detached: { label: "Slurm 已移出", tone: "standby" },
};

/** Badge label + tone of an attachment status (unknown statuses stay readable, neutral). */
export function slurmStatusMeta(status: string | null | undefined): { label: string; tone: SlurmTone } {
  const s = String(status ?? "").trim().toLowerCase();
  return SLURM_STATUS_META[s] ?? { label: s ? `Slurm ${clip(s, 24)}` : "Slurm 状态未知", tone: "standby" };
}

/** The partition the node sits in: its own, else the Hub default, else `zone-cloud`. */
export function slurmPartitionOf(att: Pick<CloudSlurmAttachment, "partition"> | null | undefined, fallback?: string | null): string {
  return text(att?.partition) || text(fallback) || DEFAULT_SLURM_CLOUD_PARTITION;
}

/** Hub-side tunnel port as text ("16818"), or null when the Hub did not report a valid one. */
export function slurmPortText(att: Pick<CloudSlurmAttachment, "localPort"> | null | undefined): string | null {
  const p = att?.localPort;
  return typeof p === "number" && Number.isInteger(p) && p >= 1 && p <= 65535 ? String(p) : null;
}

/** One-line summary for tooltips / toasts: "node / zone-cloud / 端口 16818" (never a middle dot). */
export function slurmSummary(att: Pick<CloudSlurmAttachment, "nodeName" | "partition" | "localPort">, fallbackPartition?: string | null): string {
  const port = slurmPortText(att);
  return [att.nodeName || "—", slurmPartitionOf(att, fallbackPartition), port ? `端口 ${port}` : null].filter(Boolean).join(" / ");
}

/** 接入 Slurm, or 重新接入 after a failed attempt. */
export function slurmAttachLabel(att: Pick<CloudSlurmAttachment, "status"> | null | undefined): string {
  return String(att?.status ?? "") === "error" ? "重新接入" : "接入 Slurm";
}

/**
 * The attach body actually sent: only meaningful fields (non-empty trimmed strings, a GPU count in
 * 0..64); everything else is left for the Hub to derive from the instance.
 */
export function slurmAttachBody(payload: CloudSlurmAttachPayload | null | undefined): CloudSlurmAttachPayload {
  const p = payload ?? {};
  const out: CloudSlurmAttachPayload = {};
  for (const k of ["nodeName", "partition", "gpuType", "jumpHost", "sshKey"] as const) {
    const v = typeof p[k] === "string" ? (p[k] as string).trim() : "";
    if (v) out[k] = v;
  }
  if (typeof p.gpuCount === "number" && Number.isInteger(p.gpuCount) && p.gpuCount >= 0 && p.gpuCount <= 64) out.gpuCount = p.gpuCount;
  return out;
}

/**
 * The list with `att` put in place of the same instance's row (or appended) — the attach / detach
 * answer shown at once, before the next poll. `null` (a Hub without the routes) stays `null`.
 */
export function withSlurmAttachment(
  resp: CloudSlurmAttachmentsResponse | null,
  att: CloudSlurmAttachment | null | undefined
): CloudSlurmAttachmentsResponse | null {
  if (!resp || !att) return resp;
  const key = slurmKey(att.provider, att.instanceId);
  const rest = resp.attachments.filter((a) => slurmKey(a.provider, a.instanceId) !== key);
  return { ...resp, attachments: [att, ...rest] };
}
