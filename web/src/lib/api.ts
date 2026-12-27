import type {
  AiConfig,
  AiSkill,
  ApiKeyInfo,
  AuthUser,
  CloudInstancesResponse,
  CloudPowerAction,
  CloudPowerResult,
  CloudProviderStatus,
  CloudSshInfo,
  CloudWallet,
  CreatedApiKey,
  FutureProviderBlueprint,
  GpuActionDetails,
  HealthReport,
  HistoryPoint,
  JobCapabilities,
  JobLogResponse,
  JobReport,
  MonitoringState,
  MonitorSnapshot,
  OkEnvelope,
  CancelBorrowResult,
  PluginManifestStatus,
  PluginStatuses,
  PreemptionClusterStatus,
  ReclaimGpuResult,
  SchedulerStatus,
  SlurmCapNode,
  SlurmJob,
  StaticHostConfig,
  SubmitBorrowPayload,
  SubmitBorrowResult,
  SubmitJobDetails,
  SubmitJobPayload,
  ZoneStorageResponse,
} from "../types";
import {
  normalizeBorrowLog,
  normalizeCancelBorrow,
  normalizePreemptionStatus,
  normalizeReclaim,
  normalizeSubmitBorrow,
} from "../plugins/jobs/preemption-model";
import { emptyZoneStorage, normalizeZoneStorage } from "./zone-storage-model";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/+$/, "") ?? "";

/** Error carrying the HTTP status and the Hub's machine-readable code (`errorDetail.code`). */
export class ApiError extends Error {
  status: number;
  code: string | undefined;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

const GATEWAY_HINT: Record<number, string> = {
  502: "网关无法连接 Hub（Bad Gateway）",
  503: "服务暂不可用",
  504: "网关等待 Hub 超时（Gateway Timeout）",
};

const MAX_ERROR_CHARS = 180;

function clip(s: string, n = MAX_ERROR_CHARS): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

/**
 * A reverse proxy in front of the Hub (nginx / Caddy / a corporate gateway) answers 502 / 504 with
 * a whole HTML page. Never paste that markup into the UI: keep `<title>` / `<h1>` as a short line.
 */
export function sanitizeErrorBody(text: string, status: number): string {
  const raw = text.trim();
  if (!raw) return GATEWAY_HINT[status] ?? `HTTP ${status}`;
  const looksHtml = /^<(?:!doctype|html|head|body|\?xml)/i.test(raw) || /<\/(?:html|body|head|title|h1)>/i.test(raw);
  if (!looksHtml) return clip(raw);
  const pick = (re: RegExp) => {
    const m = re.exec(raw);
    return m ? m[1].replace(/<[^>]*>/g, " ").replace(/&nbsp;/gi, " ").replace(/&amp;/gi, "&").trim() : "";
  };
  const heading = pick(/<title[^>]*>([\s\S]*?)<\/title>/i) || pick(/<h1[^>]*>([\s\S]*?)<\/h1>/i);
  const hint = GATEWAY_HINT[status];
  const base = heading ? clip(heading, 80) : `HTTP ${status}`;
  return hint && !base.includes(hint) ? `${base} · ${hint}` : base;
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });
  const text = await res.text();
  let data: unknown = {};
  let parsed = true;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    parsed = false;
  }
  if (!res.ok) {
    if (!parsed) throw new ApiError(sanitizeErrorBody(text, res.status), res.status);
    const body = data as { error?: unknown; errorDetail?: { code?: string; message?: string } };
    const raw = body?.error;
    const msg =
      typeof raw === "string" && raw
        ? raw
        : body?.errorDetail?.message || (raw && typeof raw === "object" && "message" in raw ? String((raw as { message: unknown }).message) : "") || `HTTP ${res.status}`;
    throw new ApiError(clip(msg, 400), res.status, body?.errorDetail?.code);
  }
  // A 200 that is not JSON (an SPA fallback page, a captive portal) is a failure, not data.
  if (!parsed) throw new ApiError(`接口返回了非 JSON 内容：${sanitizeErrorBody(text, res.status)}`, res.status, "NON_JSON");
  return data as T;
}

const enc = encodeURIComponent;
const post = (body?: unknown): RequestInit => ({ method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  streamUrl: `${API_BASE}/api/stream`,

  // ── Core ──────────────────────────────────────────────────────────────────
  getMe: () => apiJson<{ user: AuthUser; authStrategy: string }>("/api/me"),
  getPlugins: () => apiJson<PluginStatuses>("/api/plugins"),
  /** Re-read the declarative `plugins.yaml` manifest and apply enabled states (admin). */
  reloadPlugins: () =>
    apiJson<{ ok: boolean; manifest: PluginManifestStatus; plugins: PluginStatuses }>("/api/plugins/reload", post()),

  // ── Monitor ───────────────────────────────────────────────────────────────
  getSnapshot: () => apiJson<MonitorSnapshot>("/api/plugins/monitor/snapshot"),
  getMonitorStatus: () => apiJson<MonitoringState>("/api/plugins/monitor/status"),
  getNodeHistory: (nodeId: string, range: string) =>
    apiJson<{ nodeId: string; range: string; resolution: string; points: HistoryPoint[] }>(
      `/api/plugins/monitor/nodes/${enc(nodeId)}/history?range=${enc(range)}`
    ),

  // ── Health ────────────────────────────────────────────────────────────────
  runHealthCheck: (nodeId: string) =>
    apiJson<{ nodeId: string; report: HealthReport }>(`/api/plugins/health/check/${enc(nodeId)}`, post()),

  // ── Jobs (Slurm) ──────────────────────────────────────────────────────────
  getJobsStatus: () => apiJson<SchedulerStatus>("/api/plugins/jobs/status"),
  getJobNodes: () =>
    apiJson<{ available: boolean; nodes: Array<SlurmCapNode & { allocatedGpuIndices?: number[] }> }>("/api/plugins/jobs/nodes"),
  /** Partitions, GPU types, feature tags and per-node availability for the visual GPU picker. */
  getJobCapabilities: () => apiJson<JobCapabilities>("/api/plugins/jobs/capabilities"),
  listJobs: () => apiJson<{ available: boolean; jobs: SlurmJob[] }>("/api/plugins/jobs/list"),
  /** `historyAvailable: false` + `warning` when sacct is down (the hub degrades instead of failing). */
  getJobHistory: (limit = 50) =>
    apiJson<{ available: boolean; historyAvailable?: boolean; warning?: string; jobs: SlurmJob[] }>(
      `/api/plugins/jobs/history?limit=${limit}`
    ),
  submitJob: (payload: SubmitJobPayload) => apiJson<OkEnvelope<SubmitJobDetails>>("/api/plugins/jobs/submit", post(payload)),
  /** One-click `gpu-dev` interactive allocation; details.interactive carries SSH / VS Code commands. */
  createInteractive: (payload: Omit<SubmitJobPayload, "jobKind">) =>
    apiJson<OkEnvelope<SubmitJobDetails>>("/api/plugins/jobs/interactive", post({ ...payload, jobKind: "interactive" })),
  cancelJob: (jobId: string) => apiJson<OkEnvelope>(`/api/plugins/jobs/${enc(jobId)}/cancel`, post()),
  /** Bounded tail of a job's stdout / stderr (`lines` clamped 1..2000 by the hub, default 200). */
  getJobLogs: (jobId: string, opts: { lines?: number; stream?: "stdout" | "stderr" } = {}) => {
    const qs = new URLSearchParams();
    if (opts.lines !== undefined) qs.set("lines", String(Math.max(1, Math.min(2000, Math.round(opts.lines)))));
    if (opts.stream) qs.set("stream", opts.stream);
    const q = qs.toString();
    return apiJson<JobLogResponse>(`/api/plugins/jobs/${enc(jobId)}/logs${q ? `?${q}` : ""}`);
  },
  reportJob: (jobId: string, report: JobReport) => apiJson<OkEnvelope>(`/api/plugins/jobs/${enc(jobId)}/report`, post(report)),
  /** Single-GPU Drain. `node` is the Slurm node name; index space defaults to physical. */
  drainGpu: (
    node: string,
    gpuIndex: number,
    body: { reason: string; kind: "manual" | "hardware_fault"; indexSpace?: "physical" | "slurm" }
  ) => apiJson<OkEnvelope<GpuActionDetails>>(`/api/plugins/jobs/nodes/${enc(node)}/gpus/${gpuIndex}/drain`, post(body)),
  resumeGpu: (node: string, gpuIndex: number, body: { force?: boolean; indexSpace?: "physical" | "slurm" } = {}) =>
    apiJson<OkEnvelope<GpuActionDetails>>(`/api/plugins/jobs/nodes/${enc(node)}/gpus/${gpuIndex}/resume`, post(body)),
  reconcileDrainGuard: () => apiJson<OkEnvelope>("/api/plugins/jobs/drain-guard/reconcile", post()),

  // ── Event-driven GPU borrowing (`/api/preemption/*`, see the named exports below) ──
  fetchPreemptionStatus,
  submitBorrowJob,
  cancelBorrowJob,
  fetchBorrowLogs,
  reclaimPreemptGpu,

  // ── Cloud ─────────────────────────────────────────────────────────────────
  getCloudProviders: () => apiJson<{ providers: CloudProviderStatus[] }>("/api/plugins/cloud/providers"),
  getCloudInstances: () => apiJson<CloudInstancesResponse>("/api/plugins/cloud/instances"),
  getCloudWallet: (provider: string) => apiJson<CloudWallet>(`/api/plugins/cloud/${enc(provider)}/wallet`),
  getCloudBills: (provider: string, query: { dateFrom?: string; dateTo?: string; pageIndex?: number; pageSize?: number } = {}) => {
    const qs = new URLSearchParams(
      Object.entries(query)
        .filter(([, v]) => v !== undefined && v !== "")
        .map(([k, v]) => [k, String(v)])
    ).toString();
    return apiJson<{ configured: boolean; provider: string; bills: Array<Record<string, unknown>>; message?: string }>(
      `/api/plugins/cloud/${enc(provider)}/bills${qs ? `?${qs}` : ""}`
    );
  },
  getCloudSsh: (provider: string, instanceId: string, clusterId?: string) =>
    apiJson<{ configured: boolean; provider: string; instanceId: string; clusterId?: string; message?: string; ssh: CloudSshInfo | null }>(
      `/api/plugins/cloud/${enc(provider)}/instances/${enc(instanceId)}/ssh${clusterId ? `?clusterId=${enc(clusterId)}` : ""}`
    ),
  /** `release` is irreversible: the hub refuses it unless `confirm: true` is sent explicitly. */
  cloudPower: (
    provider: string,
    instanceId: string,
    action: CloudPowerAction,
    opts: { clusterId?: string; tier?: string; confirm?: boolean } = {}
  ) =>
    apiJson<CloudPowerResult>(
      `/api/plugins/cloud/${enc(provider)}/instances/${enc(instanceId)}/power`,
      post({
        action,
        ...(opts.clusterId ? { clusterId: opts.clusterId } : {}),
        // AutoDL routes Standard vs Pro instances by tier.
        ...(opts.tier ? { tier: opts.tier } : {}),
        ...(opts.confirm ? { confirm: true } : {}),
      })
    ),

  // ── AI integration (Streamable HTTP MCP at /mcp) ──────────────────────────
  /** MCP endpoint, tool permission tiers and ready-to-paste client snippets for this Hub's origin. */
  getAiConfig: () => apiJson<AiConfig>("/api/ai/config"),
  /** Live, sanitised `rexp-cluster` SKILL.md rendered from the current Slurm capabilities. */
  getAiSkill: () => apiJson<AiSkill>("/api/ai/skill?format=json"),

  // ── Personal API keys (MCP / CLI `Authorization: Bearer rexp_…`) ──────────
  listApiKeys,
  createApiKey,
  revokeApiKey,

  // ── Zone shared folders (`/api/plugins/zones/storage`, viewer+) ───────────
  /** Mount health + 1-level listing per Zone; `null` on a Hub without the zones module. */
  getZoneStorage: fetchZoneStorage,

  // ── Nodes admin ───────────────────────────────────────────────────────────
  getStaticHosts: () =>
    apiJson<{ hosts: StaticHostConfig[]; futureProviders: FutureProviderBlueprint[] }>("/api/plugins/nodes-admin/hosts"),
  saveStaticHost: (host: Partial<StaticHostConfig>) =>
    apiJson<{ ok: boolean; host: StaticHostConfig }>("/api/plugins/nodes-admin/hosts", post(host)),
  deleteStaticHost: (id: string) =>
    apiJson<{ ok: boolean; id: string }>(`/api/plugins/nodes-admin/hosts/${enc(id)}`, { method: "DELETE" }),
  reloadProvider: (id: string) =>
    apiJson<{ ok: boolean; plugins: PluginStatuses }>(`/api/plugins/nodes-admin/providers/${enc(id)}/reload`, post()),
  /** Runtime static mask of broken GPUs (physical indices). */
  setExcludedGpus: (nodeId: string, excludedGpus: number[], reasons: Record<string, string> = {}) =>
    apiJson<{ ok: boolean; nodeId: string; excludedGpus: number[]; excludedGpuReasons: Record<string, string> }>(
      `/api/plugins/nodes-admin/nodes/${enc(nodeId)}/exclude-gpu`,
      post({ excludedGpus, reasons })
    ),
};

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// ─────────────────────────────────────────────────────────────────────────────
// Event-driven transparent GPU borrowing (additive `/api/preemption/*`). Function declarations
// (hoisted) so the `api` object above can expose them too. Every answer goes through the
// normalisers in plugins/jobs/preemption-model.ts: missing / null fields get safe defaults.
// ─────────────────────────────────────────────────────────────────────────────

/** HTTP statuses meaning "this Hub predates the route", not "something broke". */
const PREEMPTION_ABSENT = new Set([404, 405, 501]);

/**
 * `GET /api/plugins/zones/storage[?zone=&refresh=1]` (viewer+): each Zone's shared folder, its
 * live mount health and a 1-level listing. Resolves `null` when the Hub has no zones module
 * (older Hub / module disabled: 404 / 405 / 501) so the UI simply hides the strip; an unknown
 * `zone` (`ZONE_NOT_FOUND`) is an empty report. Any other failure rejects.
 */
export async function fetchZoneStorage(zone?: string, refresh = false): Promise<ZoneStorageResponse | null> {
  const qs = new URLSearchParams();
  if (zone) qs.set("zone", zone);
  if (refresh) qs.set("refresh", "1");
  const q = qs.toString();
  try {
    return normalizeZoneStorage(await apiJson<unknown>(`/api/plugins/zones/storage${q ? `?${q}` : ""}`));
  } catch (err) {
    if (err instanceof ApiError) {
      if (err.code === "ZONE_NOT_FOUND") return emptyZoneStorage();
      if (PREEMPTION_ABSENT.has(err.status)) return null;
    }
    throw err;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Personal API keys (`/api/plugins/account-bindings/api-keys`, any signed-in user, own keys only).
// MCP clients and the CLI authenticate with `Authorization: Bearer rexp_…`.
// ─────────────────────────────────────────────────────────────────────────────

const API_KEYS = "/api/plugins/account-bindings/api-keys";

function normalizeApiKey(raw: unknown): ApiKeyInfo | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const text = (v: unknown) => (typeof v === "string" ? v : "");
  const id = text(r.id).trim();
  if (!id) return null;
  return {
    id,
    name: text(r.name).trim() || id,
    keyPrefix: text(r.keyPrefix),
    role: text(r.role) || "writer",
    createdAt: text(r.createdAt),
    lastUsedAt: text(r.lastUsedAt) || null,
    revokedAt: text(r.revokedAt) || null,
  };
}

/** `GET` — the caller's own keys, newest first; revoked ones included (`revokedAt` set). */
export async function listApiKeys(): Promise<ApiKeyInfo[]> {
  const raw = await apiJson<{ ok?: boolean; apiKeys?: unknown }>(API_KEYS);
  assertOk(raw, "API Key 列表读取失败");
  if (!Array.isArray(raw.apiKeys)) return [];
  return raw.apiKeys.map(normalizeApiKey).filter((k): k is ApiKeyInfo => k !== null);
}

/** `POST { name }` — the answer is the only time the plaintext `apiKey` is ever returned. */
export async function createApiKey(name: string): Promise<CreatedApiKey> {
  const raw = await apiJson<{ ok?: boolean; apiKey?: unknown }>(API_KEYS, post({ name }));
  assertOk(raw, "API Key 生成失败");
  const info = normalizeApiKey(raw.apiKey);
  const secret = info ? (raw.apiKey as { apiKey?: unknown }).apiKey : undefined;
  if (!info || typeof secret !== "string" || !secret) throw new ApiError("Hub 没有返回新 Key 的明文", 200, "NO_SECRET");
  return { ...info, apiKey: secret };
}

/** `DELETE /{id}` — effective immediately: the next request with this key gets 401. */
export async function revokeApiKey(id: string): Promise<boolean> {
  const raw = await apiJson<{ ok?: boolean; revoked?: boolean }>(`${API_KEYS}/${enc(id)}`, { method: "DELETE" });
  assertOk(raw, "吊销 API Key 失败");
  return raw.revoked !== false;
}

/** A 200 envelope that still says `ok: false` is a refusal, not data. */
function assertOk(raw: unknown, fallback: string): void {
  if (raw && typeof raw === "object" && (raw as { ok?: unknown }).ok === false) {
    const msg = (raw as { message?: unknown; error?: unknown }).message ?? (raw as { error?: unknown }).error;
    throw new ApiError(typeof msg === "string" && msg ? clip(msg, 400) : fallback, 200);
  }
}

/**
 * `GET /api/preemption/status`. Resolves `null` when the Hub has no preemption routes at all
 * (older Hub: 404 / 405 / 501) so callers can hide the feature and stop polling; any other
 * failure still rejects (keep the last good status, the network may be blipping).
 */
export async function fetchPreemptionStatus(): Promise<PreemptionClusterStatus | null> {
  try {
    const raw = await apiJson<unknown>("/api/preemption/status");
    assertOk(raw, "借卡状态读取失败");
    return normalizePreemptionStatus(raw);
  } catch (err) {
    if (err instanceof ApiError && PREEMPTION_ABSENT.has(err.status)) return null;
    throw err;
  }
}

/** `POST /api/preemption/borrow` — single-GPU, low-priority, freezable job (writer). */
export async function submitBorrowJob(payload: SubmitBorrowPayload): Promise<SubmitBorrowResult> {
  const raw = await apiJson<unknown>("/api/preemption/borrow", post(payload));
  assertOk(raw, "借卡提交失败");
  return normalizeSubmitBorrow(raw);
}

/** `POST /api/preemption/borrow/{id}/cancel` (writer). The daemon freezes before killing a CUDA borrower. */
export async function cancelBorrowJob(borrowId: string, opts: { node?: string | null } = {}): Promise<CancelBorrowResult> {
  const raw = await apiJson<unknown>(
    `/api/preemption/borrow/${enc(borrowId)}/cancel`,
    post(opts.node ? { node: opts.node } : {})
  );
  assertOk(raw, "取消借卡任务失败");
  return normalizeCancelBorrow(raw, borrowId);
}

/** `GET /api/preemption/borrow/{id}/logs` — bounded tail (1..2000 lines) in the shared `JobLogResponse` shape. */
export async function fetchBorrowLogs(
  borrowId: string,
  opts: { lines?: number; node?: string | null } = {}
): Promise<JobLogResponse> {
  const qs = new URLSearchParams();
  if (opts.lines !== undefined) qs.set("lines", String(Math.max(1, Math.min(2000, Math.round(opts.lines)))));
  if (opts.node) qs.set("node", opts.node);
  const q = qs.toString();
  const raw = await apiJson<unknown>(`/api/preemption/borrow/${enc(borrowId)}/logs${q ? `?${q}` : ""}`);
  assertOk(raw, "借卡日志读取失败");
  return normalizeBorrowLog(raw, borrowId, opts.node);
}

/** `POST /api/preemption/reclaim` (admin) — return a borrowed card to its owner now. */
export async function reclaimPreemptGpu(node: string, gpuIndex: number, reason?: string): Promise<ReclaimGpuResult> {
  const raw = await apiJson<unknown>("/api/preemption/reclaim", post({ node, gpuIndex, ...(reason ? { reason } : {}) }));
  assertOk(raw, "归还 GPU 失败");
  return normalizeReclaim(raw, node, gpuIndex);
}
