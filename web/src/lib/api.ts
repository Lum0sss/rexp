import type {
  AiConfig,
  AiSkill,
  AuthUser,
  CloudInstance,
  CloudInstancesResponse,
  CloudPowerAction,
  CloudPowerResult,
  CloudProviderStatus,
  CloudWallet,
  FutureProviderBlueprint,
  GpuActionDetails,
  HealthReport,
  HistoryPoint,
  JobCapabilities,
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
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { error: text };
  }
  if (!res.ok) {
    const body = data as { error?: unknown; errorDetail?: { code?: string; message?: string } };
    const raw = body?.error;
    const msg =
      typeof raw === "string" && raw
        ? raw
        : body?.errorDetail?.message || (raw && typeof raw === "object" && "message" in raw ? String((raw as { message: unknown }).message) : "") || `HTTP ${res.status}`;
    throw new ApiError(msg, res.status, body?.errorDetail?.code);
  }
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
    apiJson<{ configured: boolean; provider: string; instanceId: string; ssh: CloudInstanceSsh | null }>(
      `/api/plugins/cloud/${enc(provider)}/instances/${enc(instanceId)}/ssh${clusterId ? `?clusterId=${enc(clusterId)}` : ""}`
    ),
  cloudPower: (provider: string, instanceId: string, action: CloudPowerAction, clusterId?: string) =>
    apiJson<CloudPowerResult>(
      `/api/plugins/cloud/${enc(provider)}/instances/${enc(instanceId)}/power`,
      post(clusterId ? { action, clusterId } : { action })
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

type CloudInstanceSsh = NonNullable<CloudInstance["ssh"]>;

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
