// Pure helpers for the cloud page: no React / lucide imports, so they run under `node --test`.
import type { Capabilities, CloudInstance, CloudPowerAction, CloudRegionErrors, CloudSshInfo } from "../../types";

export const PROVIDER_SHORT: Record<string, string> = { autodl: "AutoDL", scnet: "SCNet", mornai: "MornAI" };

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
