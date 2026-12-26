import type {
  AuthUser,
  FutureProviderBlueprint,
  HealthReport,
  HistoryPoint,
  MonitorSnapshot,
  PluginStatuses,
  StaticHostConfig,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/+$/, "") ?? "";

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
    const errMsg = (data as { error?: string })?.error || `HTTP ${res.status}`;
    throw new Error(errMsg);
  }
  return data as T;
}

export const api = {
  streamUrl: `${API_BASE}/api/stream`,

  getMe: () => apiJson<{ user: AuthUser; authStrategy: string }>("/api/me"),
  getPlugins: () => apiJson<PluginStatuses>("/api/plugins"),
  getSnapshot: () => apiJson<MonitorSnapshot>("/api/plugins/monitor/snapshot"),
  getNodeHistory: (nodeId: string, range: string) =>
    apiJson<{ nodeId: string; range: string; resolution: string; points: HistoryPoint[] }>(
      `/api/plugins/monitor/nodes/${encodeURIComponent(nodeId)}/history?range=${encodeURIComponent(range)}`
    ),
  runHealthCheck: (nodeId: string) =>
    apiJson<{ nodeId: string; report: HealthReport }>(
      `/api/plugins/health/check/${encodeURIComponent(nodeId)}`,
      { method: "POST" }
    ),
  getStaticHosts: () =>
    apiJson<{ hosts: StaticHostConfig[]; futureProviders: FutureProviderBlueprint[] }>(
      "/api/plugins/nodes-admin/hosts"
    ),
  saveStaticHost: (host: Partial<StaticHostConfig>) =>
    apiJson<{ ok: boolean; host: StaticHostConfig }>("/api/plugins/nodes-admin/hosts", {
      method: "POST",
      body: JSON.stringify(host),
    }),
  deleteStaticHost: (id: string) =>
    apiJson<{ ok: boolean; id: string }>(`/api/plugins/nodes-admin/hosts/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  reloadProvider: (id: string) =>
    apiJson<{ ok: boolean; plugins: PluginStatuses }>(
      `/api/plugins/nodes-admin/providers/${encodeURIComponent(id)}/reload`,
      { method: "POST" }
    ),
};
