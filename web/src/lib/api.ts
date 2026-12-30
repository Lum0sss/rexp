import type {
  AiConfig,
  AiSkill,
  AllBindingsResponse,
  ApiKeyInfo,
  AuthUser,
  CloudInstancesResponse,
  CloudPowerAction,
  CloudPowerResult,
  CloudProviderStatus,
  CloudSlurmAttachmentsResponse,
  CloudSlurmAttachPayload,
  CloudSlurmAttachResult,
  CloudSlurmDetachResult,
  CloudSshInfo,
  CloudWallet,
  ColabCancelResult,
  ColabJob,
  ColabLiveSession,
  ColabSessionsResponse,
  ColabStartSessionPayload,
  ColabStatus,
  ColabSubmitPayload,
  CreatedApiKey,
  DeleteContainerImageResponse,
  FutureProviderBlueprint,
  GpuActionDetails,
  HealthReport,
  HistoryPoint,
  ImportContainerRequest,
  ImportContainerResponse,
  JobCapabilities,
  JobLogResponse,
  JobReport,
  JobsContainersResponse,
  MonitoringState,
  MonitorSnapshot,
  MyBindingsResponse,
  OkEnvelope,
  CancelBorrowResult,
  PluginManifestStatus,
  PluginStatuses,
  ProbeNodeUidResult,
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
  ZoneStorageConfigPayload,
  ZoneStorageEntry,
  ZoneStorageResponse,
} from "../types";
import {
  normalizeBorrowLog,
  normalizeCancelBorrow,
  normalizePreemptionStatus,
  normalizeReclaim,
  normalizeSubmitBorrow,
} from "../plugins/jobs/preemption-model";
import { importBody, normalizeContainers, normalizeImportResult } from "../plugins/jobs/container-model";
import {
  normalizeColabJob,
  normalizeColabJobs,
  normalizeColabSessions,
  normalizeColabStatus,
  normalizeLiveSession,
} from "../plugins/cloud/colab-model";
import { normalizeSlurmAttachment, normalizeSlurmAttachments, slurmAttachBody } from "../plugins/cloud/cloud-model";
import {
  normalizeEfileListing,
  normalizeHpcClusters,
  normalizeHpcJobs,
  normalizeHpcQueues,
  type EfileListing,
  type HpcClustersResponse,
  type HpcJobsResponse,
  type HpcQueuesResponse,
  type HpcSubmitPayload,
} from "../plugins/cloud/scnet-hpc-model";
import { emptyZoneStorage, normalizeZoneStorage } from "./zone-storage-model";

// `?.`: Vite defines `import.meta.env`; plain Node (web/test unit tests) does not.
const API_BASE = (import.meta.env?.VITE_API_BASE as string | undefined)?.replace(/\/+$/, "") ?? "";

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
  return hint && !base.includes(hint) ? `${base} — ${hint}` : base;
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
  /** Enroot + Pyxis node support, cached `.sqsh` images and presets; `null` on a Hub without the route. */
  fetchJobsContainers,
  /** Writer: pull an OCI image into a shared `.sqsh` through a CPU Slurm job (`enroot import`). */
  importContainerImage,
  /** Admin: safely delete a cached `.sqsh` image inside the Hub's configured imageDirs. */
  deleteContainerImage,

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
  /** Cloud instance → Slurm node: `null` on a Hub without the routes (the page then hides 接入 / 移出 Slurm). */
  listCloudSlurmAttachments,
  /** Admin: register a running GPU instance as a Slurm node (SSH tunnel + slurm.conf + dashboard card). */
  attachCloudSlurm,
  /** Admin: stop the tunnel and remove the node from Slurm and the dashboard; always sends `confirm: true`. */
  detachCloudSlurm,

  // ── Google Colab (`/api/plugins/colab/*`, see the named exports below) ─────
  getColabStatus: fetchColabStatus,
  getColabSessions: fetchColabSessions,
  getColabJobs: fetchColabJobs,
  startColabSession,
  stopColabSession,
  submitColabJob,
  cancelColabJob,

  // ── SCNet BW1000 HPC / Slurm + efile (`/api/plugins/cloud/scnet/*`, see the named exports below) ──
  getScnetHpcClusters: fetchScnetHpcClusters,
  getScnetHpcQueues: fetchScnetHpcQueues,
  getScnetHpcJobs: fetchScnetHpcJobs,
  submitScnetHpcJob,
  cancelScnetHpcJob,
  getScnetEfileList: fetchScnetEfileList,
  scnetEfileMkdir,

  // ── AI integration (Streamable HTTP MCP at /mcp) ──────────────────────────
  /** MCP endpoint, tool permission tiers and ready-to-paste client snippets for this Hub's origin. */
  getAiConfig: () => apiJson<AiConfig>("/api/ai/config"),
  /** Live, sanitised `rexp-cluster` SKILL.md rendered from the current Slurm capabilities. */
  getAiSkill: () => apiJson<AiSkill>("/api/ai/skill?format=json"),

  // ── Personal API keys (MCP / REST API `Authorization: Bearer rexp_…`) ─────
  listApiKeys,
  createApiKey,
  revokeApiKey,

  // ── Account bindings & per-node UID probe (`/api/plugins/auth/bindings*`) ─
  getMyBindings: () => apiJson<MyBindingsResponse>("/api/plugins/auth/bindings/me"),
  listAccountBindings: () => apiJson<AllBindingsResponse>("/api/plugins/auth/bindings"),
  upsertAccountBinding: (payload: {
    username: string;
    nodeId: string;
    serverUsername: string;
    uid?: number | null;
    authProvider?: string;
  }) =>
    apiJson<{ ok: boolean; binding: AllBindingsResponse["bindings"][number] }>("/api/plugins/auth/bindings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteAccountBinding: (payload: { username: string; nodeId: string; serverUsername?: string }) =>
    apiJson<{ ok: boolean; deleted: boolean }>("/api/plugins/auth/bindings", {
      method: "DELETE",
      body: JSON.stringify(payload),
    }),
  probeBindingUid: (payload: { nodeId: string; serverUsername: string }) =>
    apiJson<ProbeNodeUidResult>("/api/plugins/auth/bindings/probe-uid", post(payload)),

  // ── Zone shared folders (`/api/plugins/zones/storage`, viewer+) ───────────
  /** Mount health + 1-level listing per Zone; `null` on a Hub without the zones module. */
  getZoneStorage: fetchZoneStorage,
  /** One folder of a Zone (`?zone=&subpath=`), read-only. */
  browseZoneStorage,
  /** Admin: write a Zone's mount path / probe node / note and re-probe. */
  updateZoneStorage: updateZoneStorageConfig,
  /** Admin: drop a Zone's config override (back to the Hub defaults). */
  resetZoneStorage: resetZoneStorageConfig,
  /** viewer+: clear the Hub probe cache of one Zone (or `all`) and re-probe. */
  refreshZoneStorageProbe,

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
 * `GET /api/plugins/jobs/containers[?refresh=1]` (any signed-in user): which nodes run Enroot +
 * Pyxis, the cached `.sqsh` images and the Hub's image presets. `refresh` re-probes the nodes live
 * (SSH), so only an explicit user action passes it. Resolves `null` on a Hub without the route
 * (404 / 405 / 501); any other failure rejects.
 */
export async function fetchJobsContainers(refresh = false): Promise<JobsContainersResponse | null> {
  try {
    const raw = await apiJson<unknown>(`/api/plugins/jobs/containers${refresh ? "?refresh=1" : ""}`);
    assertOk(raw, "镜像目录读取失败");
    return normalizeContainers(raw);
  } catch (err) {
    if (err instanceof ApiError && PREEMPTION_ABSENT.has(err.status)) return null;
    throw err;
  }
}

/**
 * `POST /api/plugins/jobs/containers/import` (writer): submits a CPU-only Slurm job that runs
 * `enroot import` on an Enroot + Pyxis node into the configured image directory. Only the non-empty
 * fields are sent; failures keep the Hub code (`INVALID_CONTAINER_IMAGE`, `FORBIDDEN_TARGET_DIR`,
 * `CONTAINER_UNSUPPORTED_ON_NODE`, `NO_CONTAINER_CAPABLE_NODE`).
 */
export async function importContainerImage(payload: ImportContainerRequest): Promise<ImportContainerResponse> {
  const raw = await apiJson<unknown>("/api/plugins/jobs/containers/import", post(importBody(payload)));
  assertOk(raw, "镜像导入提交失败");
  return normalizeImportResult(raw, payload.image);
}

/**
 * `DELETE /api/plugins/jobs/containers/images?path=<sqsh>[&node=<node>]` (admin): deletes a cached `.sqsh`
 * image inside the Hub's configured `imageDirs`. Failures preserve the Hub code
 * (`INVALID_IMAGE_PATH`, `FORBIDDEN_IMAGE_PATH`, `SYMLINK_REFUSED`, `IMAGE_NOT_FOUND`, `INVALID_NODE`, `FORBIDDEN`).
 */
export async function deleteContainerImage(path: string, node?: string): Promise<DeleteContainerImageResponse> {
  const trimmed = String(path ?? "").trim();
  if (!trimmed) throw new ApiError("缺少要删除的镜像路径", 400, "INVALID_IMAGE_PATH");
  const params = new URLSearchParams({ path: trimmed });
  const trimmedNode = String(node ?? "").trim();
  if (trimmedNode) params.set("node", trimmedNode);
  const raw = await apiJson<{ ok?: unknown; path?: unknown; deleted?: unknown }>(
    `/api/plugins/jobs/containers/images?${params.toString()}`,
    { method: "DELETE" }
  );
  assertOk(raw, "删除容器镜像失败");
  return {
    ok: true,
    path: typeof raw.path === "string" && raw.path ? raw.path : trimmed,
    deleted: raw.deleted !== false,
  };
}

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

const ZONE_STORAGE = "/api/plugins/zones/storage";

/** The single Zone of a `?zone=` / refresh answer, or a typed failure. */
function singleZone(res: ZoneStorageResponse, zone: string): ZoneStorageEntry {
  const entry = res.zone ?? res.zones.find((z) => z.zone === zone) ?? null;
  if (!entry) throw new ApiError(`Hub 没有返回 Zone ${zone}`, 200, "NO_ZONE");
  return entry;
}

/**
 * `GET /api/plugins/zones/storage?zone=<id>[&subpath=<rel>][&refresh=1]` (viewer+): one folder of a
 * Zone, read-only. `subpath` is relative to the mount (no leading `/`, no `..`, no dot segments);
 * failures keep the Hub code (`INVALID_SUBPATH` 400, `ZONE_NOT_FOUND` 404). A missing folder is a
 * normal answer with `health: "error"` and the reason in `error`.
 */
export async function browseZoneStorage(zone: string, subpath = "", opts: { refresh?: boolean } = {}): Promise<ZoneStorageEntry> {
  const qs = new URLSearchParams({ zone });
  const sub = subpath.replace(/^\/+|\/+$/g, "");
  if (sub) qs.set("subpath", sub);
  if (opts.refresh) qs.set("refresh", "1");
  return singleZone(normalizeZoneStorage(await apiJson<unknown>(`${ZONE_STORAGE}?${qs.toString()}`)), zone);
}

/**
 * `PUT /api/plugins/zones/storage/:zone` (admin): store the Zone's mount path, probe node
 * (`null` = automatic) and note, then re-probe. Answers the fresh root listing and whether the Hub
 * could also write its config file (`persisted: false` = in effect until the Hub restarts).
 */
export async function updateZoneStorageConfig(
  zone: string,
  payload: ZoneStorageConfigPayload
): Promise<{ zone: ZoneStorageEntry; persisted: boolean }> {
  const body: ZoneStorageConfigPayload = { mountPath: payload.mountPath, probeNode: payload.probeNode ?? null, note: payload.note ?? "" };
  const raw = await apiJson<{ ok?: boolean; zone?: unknown; persisted?: unknown }>(`${ZONE_STORAGE}/${enc(zone)}`, {
    method: "PUT",
    body: JSON.stringify(body),
  });
  assertOk(raw, "保存共享存储配置失败");
  return { zone: singleZone(normalizeZoneStorage({ zone: raw.zone }), zone), persisted: raw.persisted !== false };
}

/** `DELETE /api/plugins/zones/storage/:zone` (admin): remove the override; the Zone falls back to the defaults. */
export async function resetZoneStorageConfig(zone: string): Promise<{ zone: string; persisted: boolean }> {
  const raw = await apiJson<{ ok?: boolean; zone?: unknown; persisted?: unknown }>(`${ZONE_STORAGE}/${enc(zone)}`, { method: "DELETE" });
  assertOk(raw, "恢复默认配置失败");
  return { zone: typeof raw.zone === "string" && raw.zone ? raw.zone : zone, persisted: raw.persisted !== false };
}

/** `POST /api/plugins/zones/storage/:zone/refresh` (viewer+; `"all"` = every Zone): bypass the probe cache. */
export async function refreshZoneStorageProbe(zone: string): Promise<ZoneStorageResponse> {
  const raw = await apiJson<unknown>(`${ZONE_STORAGE}/${enc(zone)}/refresh`, post());
  assertOk(raw, "重新探测失败");
  return normalizeZoneStorage(raw);
}

// ─────────────────────────────────────────────────────────────────────────────
// Google Colab (`/api/plugins/colab/*`, rexp/hub/plugins/modules/colab.py). Reads are open to any
// caller; start / stop / submit / cancel need a writer (403 `FORBIDDEN` for a viewer). Stop and
// cancel always send `confirm: true` (the Hub answers 400 `CONFIRMATION_REQUIRED` otherwise).
// Error codes arrive on `ApiError.code`: `COLAB_UNAVAILABLE` (503), `CCU_GUARD_REJECTED` (409),
// `CONCURRENCY_LIMIT_EXCEEDED` (409 / 429), `SESSION_BUSY` (409), `NOT_FOUND`, `INVALID_REQUEST`,
// `COLAB_CLI_ERROR` (502). Every answer goes through plugins/cloud/colab-model.ts normalisers.
// ─────────────────────────────────────────────────────────────────────────────

const COLAB = "/api/plugins/colab";

/**
 * `GET /status[?includeUsage=true]`. Resolves `null` when the Hub has no colab module mounted
 * (older Hub / module disabled: 404 / 405 / 501). A disabled provider is a normal 200 with
 * `enabled: false`: never call `/sessions` / `/jobs` then (the job routes answer 503).
 * `includeUsage` runs `colab usage` on the Hub, so poll it sparingly.
 */
export async function fetchColabStatus(opts: { includeUsage?: boolean } = {}): Promise<ColabStatus | null> {
  try {
    return normalizeColabStatus(await apiJson<unknown>(`${COLAB}/status${opts.includeUsage ? "?includeUsage=true" : ""}`));
  } catch (err) {
    if (err instanceof ApiError && PREEMPTION_ABSENT.has(err.status)) return null;
    throw err;
  }
}

/** `GET /sessions` — live CLI runtimes (`sessions`) plus the scheduler's `pooledSessions` (stopped included). */
export async function fetchColabSessions(): Promise<ColabSessionsResponse> {
  return normalizeColabSessions(await apiJson<unknown>(`${COLAB}/sessions`));
}

/** `GET /jobs?limit=` (1..500, newest first). */
export async function fetchColabJobs(opts: { limit?: number } = {}): Promise<ColabJob[]> {
  const limit = Math.max(1, Math.min(500, Math.round(Number.isFinite(opts.limit) ? (opts.limit as number) : 50)));
  return normalizeColabJobs(await apiJson<unknown>(`${COLAB}/jobs?limit=${limit}`));
}

/** `POST /sessions` (writer) — `colab new` under the CCU guard and the per-account runtime cap. */
export async function startColabSession(payload: ColabStartSessionPayload): Promise<ColabLiveSession> {
  const raw = await apiJson<unknown>(`${COLAB}/sessions`, post(payload));
  assertOk(raw, "启动 Colab 会话失败");
  const session = normalizeLiveSession(raw);
  if (!session) throw new ApiError("Hub 没有返回会话名", 200, "NO_SESSION");
  return session;
}

/** `POST /sessions/{name}/stop` (admin or the session's creator; refused while `busy`). */
export async function stopColabSession(
  name: string,
  opts: { account?: string | null } = {}
): Promise<{ name: string; account: string; status: string }> {
  const raw = await apiJson<{ ok?: boolean; name?: unknown; account?: unknown; status?: unknown }>(
    `${COLAB}/sessions/${enc(name)}/stop`,
    post({ confirm: true, ...(opts.account ? { account: opts.account } : {}) })
  );
  assertOk(raw, "停止 Colab 会话失败");
  const text = (v: unknown, d: string) => (typeof v === "string" && v ? v : d);
  return { name: text(raw.name, name), account: text(raw.account, opts.account ?? ""), status: text(raw.status, "stopped") };
}

/** `POST /jobs/submit` (writer) — the answer is the queued (or already running) job. */
export async function submitColabJob(payload: ColabSubmitPayload): Promise<ColabJob> {
  const raw = await apiJson<{ ok?: boolean; job?: unknown }>(`${COLAB}/jobs/submit`, post(payload));
  assertOk(raw, "提交 Colab 任务失败");
  const job = normalizeColabJob(raw.job);
  if (!job) throw new ApiError("Hub 没有返回任务", 200, "NO_JOB");
  return job;
}

/** `POST /jobs/{id}/cancel` (writer). `stopSession` also stops the pooled runtime the job ran on. */
export async function cancelColabJob(jobId: string, opts: { stopSession?: boolean } = {}): Promise<ColabCancelResult> {
  const raw = await apiJson<{ ok?: boolean; alreadyTerminal?: unknown; job?: unknown }>(
    `${COLAB}/jobs/${enc(jobId)}/cancel`,
    post({ confirm: true, ...(opts.stopSession ? { stopSession: true } : {}) })
  );
  assertOk(raw, "取消 Colab 任务失败");
  return { alreadyTerminal: raw.alreadyTerminal === true, job: normalizeColabJob(raw.job) };
}

// ─────────────────────────────────────────────────────────────────────────────
// SCNet BW1000 HPC / Slurm + efile shared storage (`/api/plugins/cloud/scnet/*`,
// rexp/hub/plugins/modules/cloud.py). Reads need any signed-in user; submit / cancel / mkdir need
// `writer` or `admin` (403 `FORBIDDEN`). Cancel always sends `confirm: true` (400
// `CONFIRMATION_REQUIRED` otherwise); submit enforces the BW1000 `ppn >= 15` guard (400
// `BW1000_LOW_PPN`). Unconfigured SCNet answers 200 `configured: false`; the Hub's --mock serves
// synthetic data with `mock: true`. Every answer goes through plugins/cloud/scnet-hpc-model.ts.
// ─────────────────────────────────────────────────────────────────────────────

const SCNET = "/api/plugins/cloud/scnet";

function scnetQs(params: Record<string, string | number | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  const s = qs.toString();
  return s ? `?${s}` : "";
}

/** Which HPC cluster a call targets; an empty `jobManagerId` lets the Hub resolve the first one. */
export interface ScnetHpcTarget {
  clusterId: string;
  jobManagerId?: string;
}

/**
 * `GET /hpc/clusters` — authorised regions and their HPC job managers. Resolves `null` on a Hub
 * without these routes (older Hub / cloud module off: 404 / 405 / 501) so the panel stays hidden.
 */
export async function fetchScnetHpcClusters(): Promise<HpcClustersResponse | null> {
  try {
    return normalizeHpcClusters(await apiJson<unknown>(`${SCNET}/hpc/clusters`));
  } catch (err) {
    if (err instanceof ApiError && PREEMPTION_ABSENT.has(err.status)) return null;
    throw err;
  }
}

/** `GET /hpc/queues?clusterId=&jobManagerId=` — free / total nodes, per-node CPU / DCU, max walltime. */
export async function fetchScnetHpcQueues(target: ScnetHpcTarget): Promise<HpcQueuesResponse> {
  return normalizeHpcQueues(await apiJson<unknown>(`${SCNET}/hpc/queues${scnetQs({ ...target })}`));
}

/** `GET /hpc/jobs?clusterId=&jobManagerId=&limit=` (limit 1..200). */
export async function fetchScnetHpcJobs(target: ScnetHpcTarget & { limit?: number }): Promise<HpcJobsResponse> {
  const limit = Math.max(1, Math.min(200, Math.round(Number.isFinite(target.limit) ? (target.limit as number) : 50)));
  return normalizeHpcJobs(await apiJson<unknown>(`${SCNET}/hpc/jobs${scnetQs({ ...target, limit })}`));
}

/** `POST /hpc/jobs/submit` (writer+) — the Hub answers the new job id and the effective ppn / dcu. */
export async function submitScnetHpcJob(
  payload: HpcSubmitPayload
): Promise<{ jobId: string; jobName: string; queue: string; ppn: number | null; ppnGuardOverridden: boolean }> {
  const raw = await apiJson<{ ok?: boolean; message?: unknown; jobId?: unknown; jobName?: unknown; queue?: unknown; ppn?: unknown; ppnGuardOverridden?: unknown }>(
    `${SCNET}/hpc/jobs/submit`,
    post(payload)
  );
  assertOk(raw, "提交 SCNet HPC 作业失败");
  const text = (v: unknown, d: string) => (typeof v === "string" && v ? v : typeof v === "number" ? String(v) : d);
  return {
    jobId: text(raw.jobId, ""),
    jobName: text(raw.jobName, payload.jobName),
    queue: text(raw.queue, payload.queue),
    ppn: typeof raw.ppn === "number" ? raw.ppn : null,
    ppnGuardOverridden: raw.ppnGuardOverridden === true,
  };
}

/** `POST /hpc/jobs/{id}/cancel` (writer+) — always with the explicit `confirm: true`. */
export async function cancelScnetHpcJob(jobId: string, target: ScnetHpcTarget): Promise<{ jobId: string }> {
  const raw = await apiJson<{ ok?: boolean; message?: unknown; jobId?: unknown }>(
    `${SCNET}/hpc/jobs/${enc(jobId)}/cancel`,
    post({ confirm: true, clusterId: target.clusterId, ...(target.jobManagerId ? { jobManagerId: target.jobManagerId } : {}) })
  );
  assertOk(raw, "取消 SCNet HPC 作业失败");
  return { jobId: typeof raw.jobId === "string" && raw.jobId ? raw.jobId : jobId };
}

/** `GET /efile/ls?clusterId=&path=` — omit `path` for the account's home directory. */
export async function fetchScnetEfileList(opts: { clusterId: string; path?: string | null; limit?: number }): Promise<EfileListing> {
  return normalizeEfileListing(
    await apiJson<unknown>(`${SCNET}/efile/ls${scnetQs({ clusterId: opts.clusterId, path: opts.path ?? null, limit: opts.limit ?? 200 })}`)
  );
}

/** `POST /efile/mkdir` (writer+) — absolute path, parents created by default. */
export async function scnetEfileMkdir(opts: { clusterId: string; path: string; createParents?: boolean }): Promise<{ path: string }> {
  const raw = await apiJson<{ ok?: boolean; message?: unknown; path?: unknown }>(
    `${SCNET}/efile/mkdir`,
    post({ clusterId: opts.clusterId, path: opts.path, createParents: opts.createParents !== false })
  );
  assertOk(raw, "新建 efile 文件夹失败");
  return { path: typeof raw.path === "string" && raw.path ? raw.path : opts.path };
}

// ─────────────────────────────────────────────────────────────────────────────
// Cloud instance → Slurm node (`/api/plugins/cloud/slurm-attachments`, `…/slurm-attach`,
// `…/slurm-detach`; rexp/hub/plugins/modules/cloud.py over rexp/hub/slurm_cloud.py). The list needs
// any signed-in user; attach / detach are admin only (403 `FORBIDDEN`), detach always sends the
// strict `confirm: true` (400 `CONFIRMATION_REQUIRED` otherwise), attach on a Hub with the feature
// off answers 503 `CLOUD_SLURM_DISABLED`. Every answer goes through plugins/cloud/cloud-model.ts.
// ─────────────────────────────────────────────────────────────────────────────

const CLOUD = "/api/plugins/cloud";

/**
 * `GET /slurm-attachments[?includeDetached=1]`. Resolves `null` on a Hub without the route (older
 * Hub: 404 / 405 / 501) so the page hides every Slurm control; any other failure rejects.
 */
export async function listCloudSlurmAttachments(
  opts: { includeDetached?: boolean } = {}
): Promise<CloudSlurmAttachmentsResponse | null> {
  try {
    return normalizeSlurmAttachments(await apiJson<unknown>(`${CLOUD}/slurm-attachments${opts.includeDetached ? "?includeDetached=1" : ""}`));
  } catch (err) {
    if (err instanceof ApiError && PREEMPTION_ABSENT.has(err.status)) return null;
    throw err;
  }
}

/** `POST /:provider/instances/:id/slurm-attach` (admin); only the non-empty payload fields are sent. */
export async function attachCloudSlurm(
  provider: string,
  instanceId: string,
  payload: CloudSlurmAttachPayload = {}
): Promise<CloudSlurmAttachResult> {
  const raw = await apiJson<{ ok?: boolean; attachment?: unknown }>(
    `${CLOUD}/${enc(provider)}/instances/${enc(instanceId)}/slurm-attach`,
    post(slurmAttachBody(payload))
  );
  assertOk(raw, "接入 Slurm 失败");
  return { ok: true, attachment: normalizeSlurmAttachment(raw?.attachment) };
}

/** `POST /:provider/instances/:id/slurm-detach` (admin) with the explicit `{ confirm: true }`. */
export async function detachCloudSlurm(provider: string, instanceId: string): Promise<CloudSlurmDetachResult> {
  const raw = await apiJson<{ ok?: boolean; provider?: unknown; instanceId?: unknown; nodeName?: unknown; attachment?: unknown }>(
    `${CLOUD}/${enc(provider)}/instances/${enc(instanceId)}/slurm-detach`,
    post({ confirm: true })
  );
  assertOk(raw, "移出 Slurm 失败");
  const attachment = normalizeSlurmAttachment(raw?.attachment);
  const str = (v: unknown, d: string) => (typeof v === "string" && v.trim() ? v.trim() : d);
  return {
    ok: true,
    provider: str(raw?.provider, provider),
    instanceId: str(raw?.instanceId, instanceId),
    nodeName: str(raw?.nodeName, attachment?.nodeName ?? ""),
    attachment,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Personal API keys (`/api/plugins/account-bindings/api-keys`, any signed-in user, own keys only;
// `?all=1` lists everyone's for an admin). MCP clients and REST API callers authenticate with
// `Authorization: Bearer rexp_…` (the CLI login uses session tokens, not these keys).
// ─────────────────────────────────────────────────────────────────────────────

const API_KEYS = "/api/plugins/account-bindings/api-keys";

/** Same bounds as the Hub's `expiresInDays` validation (integer days). */
export const API_KEY_EXPIRY_MAX_DAYS = 365;

/**
 * One key's metadata from any Hub version, or null without an id. Missing fields get safe
 * defaults; an absent / empty role is `viewer` (fail-closed: never shown as more powerful than it
 * is). Never carries the plaintext even if a buggy Hub echoed it.
 */
export function normalizeApiKey(raw: unknown): ApiKeyInfo | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  const text = (v: unknown) => (typeof v === "string" ? v : "");
  const id = text(r.id).trim();
  if (!id) return null;
  const subject = text(r.authSubject).trim();
  return {
    id,
    name: text(r.name).trim() || id,
    keyPrefix: text(r.keyPrefix),
    role: text(r.role).trim().toLowerCase() || "viewer",
    createdAt: text(r.createdAt),
    lastUsedAt: text(r.lastUsedAt) || null,
    revokedAt: text(r.revokedAt) || null,
    expiresAt: text(r.expiresAt) || null,
    ...(subject ? { authSubject: subject } : {}),
  };
}

/**
 * `GET [?all=1]` — the caller's own keys (or, `all` for an admin, every user's keys with their
 * `authSubject`), newest first; revoked ones included (`revokedAt` set).
 */
export async function listApiKeys(opts: { all?: boolean } = {}): Promise<ApiKeyInfo[]> {
  const raw = await apiJson<{ ok?: boolean; apiKeys?: unknown }>(opts.all ? `${API_KEYS}?all=1` : API_KEYS);
  assertOk(raw, "API Key 列表读取失败");
  if (!Array.isArray(raw.apiKeys)) return [];
  return raw.apiKeys.map(normalizeApiKey).filter((k): k is ApiKeyInfo => k !== null);
}

/**
 * `POST { name[, expiresInDays] }` — the answer is the only time the plaintext `apiKey` is ever
 * returned. `expiresInDays` null / absent = never expires (the field is then not sent, so older
 * Hubs accept the request; they also ignore it — check `expiresAt` on the answer).
 */
export async function createApiKey(name: string, opts: { expiresInDays?: number | null } = {}): Promise<CreatedApiKey> {
  const days = opts.expiresInDays;
  if (days !== null && days !== undefined && !(Number.isInteger(days) && days >= 1 && days <= API_KEY_EXPIRY_MAX_DAYS)) {
    throw new ApiError(`有效期必须是 1–${API_KEY_EXPIRY_MAX_DAYS} 天的整数`, 0, "INVALID_EXPIRES");
  }
  const body = typeof days === "number" ? { name, expiresInDays: days } : { name };
  const raw = await apiJson<{ ok?: boolean; apiKey?: unknown }>(API_KEYS, post(body));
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
