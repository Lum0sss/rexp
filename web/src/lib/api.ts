import type {
  AiConfig,
  AiSkill,
  AuthUser,
  CloudInstancesResponse,
  CloudPowerAction,
  CloudPowerResult,
  CloudProviderStatus,
  CloudSshInfo,
  CloudWallet,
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
  PluginManifestStatus,
  PluginStatuses,
  SchedulerStatus,
  SlurmCapNode,
  SlurmJob,
  StaticHostConfig,
  SubmitJobDetails,
  SubmitJobPayload,
} from "../types";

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
