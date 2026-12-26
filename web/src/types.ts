export interface Capabilities {
  listInstances: boolean;
  telemetryGpu: boolean;
  telemetryCpu: boolean;
  healthCheck: boolean;
  market: boolean;
  billing: boolean;
  create: boolean;
  power: boolean;
  release: boolean;
  nonGpu: boolean;
}

export interface GpuProcess {
  gpuUuid: string;
  pid: number;
  name: string;
  fullName?: string;
  usedMiB: number;
}

export interface GpuMetric {
  index: number;
  uuid: string;
  name: string;
  util: number;
  memUsedMiB: number;
  memTotalMiB: number;
  powerW: number | null;
  powerLimitW: number | null;
  tempC: number | null;
  fanPct: number | null;
  clockGrMHz: number | null;
  processes?: GpuProcess[];
  idleSince: number | null;
}

export interface CpuMetric {
  usedCores: number;
  cores: number;
  memUsedBytes: number;
  memTotalBytes: number;
  load1: string;
  isContainer: boolean;
}

export interface ChannelStatus {
  state: "idle" | "connecting" | "connected" | "reconnecting" | "error" | "nvml-error";
  error: string;
  at: number;
}

export interface HealthFinding {
  severity: "critical" | "warn" | "info";
  gpu: string;
  message: string;
}

export interface HealthGpuInfo {
  index: number;
  uuid: string;
  name: string;
  pciBusId: string;
  pcieGenCur: number | null;
  pcieGenMax: number | null;
  pcieWidthCur: number | null;
  pcieWidthMax: number | null;
  tempC: number | null;
  powerW: number | null;
  util: number | null;
  throttleHex: string;
  eccMode: string;
}

export interface HealthReport {
  checkedAt: number;
  status: "healthy" | "warn" | "critical";
  gpus: HealthGpuInfo[];
  findings: HealthFinding[];
}

export interface HistoryPoint {
  ts: number;
  cpuPct: number | null;
  memPct: number | null;
  gpuAvgUtil?: number | null;
  gpuAvgMemPct?: number | null;
  gpuMaxTemp?: number | null;
  gpuTotalPower?: number | null;
  gpus: Array<{
    index: number;
    util: number;
    memPct: number;
    temp: number | null;
    power: number | null;
  }>;
}

export interface NodeSnapshot {
  id: string;
  provider: string;
  name: string;
  group: string;
  region: string;
  status: string;
  os: "linux" | "windows";
  accelerator: "nvidia" | "dcu" | "rocm" | "none";
  noGpu: boolean;
  protected: boolean;
  ssh: {
    local?: boolean;
    alias?: string;
    host?: string;
    port?: number;
    user?: string;
    jumpHost?: string;
    commandHint?: string;
  } | null;
  gpuFilter: string | null;
  pricing: { amount: number; unit: "hour" | "day" | "free"; currency: string };
  tags: string[];
  capabilities: Capabilities;
  meta: Record<string, unknown>;
  gpus: GpuMetric[];
  cpu: CpuMetric | null;
  channels: Record<string, ChannelStatus>;
  health: HealthReport | null;
  updatedAt: number;
  sparkline: HistoryPoint[];
}

export interface ClusterSummary {
  totalNodes: number;
  onlineNodes: number;
  totalGpus: number;
  activeGpus: number;
  idleGpus: number;
  usedVramMiB: number;
  totalVramMiB: number;
  totalPowerW: number;
  totalPowerLimitW: number;
  maxTempC: number | null;
  usedCores: number;
  totalCores: number;
  usedMemBytes: number;
  totalMemBytes: number;
  hourlyCost: number;
}

export interface MonitoringState {
  mode: "on-demand" | "always";
  active: boolean;
  viewers: number;
  standbyGraceMs: number;
  standbyAt: number | null;
}

export interface MonitorSnapshot {
  ts: number;
  nodes: NodeSnapshot[];
  summary: ClusterSummary;
  monitoring?: MonitoringState;
}

export interface PluginEntry {
  id: string;
  kind: "auth" | "provider" | "collector" | "module";
  name: string;
  version: string;
  description: string;
  enabled: boolean;
  status: string;
  error: string | null;
  startedAt: number | null;
  capabilities: Capabilities;
}

export interface PluginStatuses {
  auth: PluginEntry[];
  providers: PluginEntry[];
  collectors: PluginEntry[];
  modules: PluginEntry[];
}

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  groups: string[];
  role: "admin" | "viewer";
  strategy: string;
}

export interface StaticHostConfig {
  id: string;
  name: string;
  group: string;
  local?: boolean;
  alias: string;
  host: string;
  port: number;
  user: string;
  jumpHost: string;
  os: "linux" | "windows";
  accelerator: "nvidia" | "dcu" | "rocm" | "none";
  gpuFilter: string;
  tags: string[];
  note: string;
  enabled: boolean;
}

export interface FutureProviderBlueprint {
  id: string;
  name: string;
  description: string;
  plannedCapabilities: Partial<Capabilities>;
}
