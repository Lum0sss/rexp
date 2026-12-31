// Wire types for the unified Python Hub `/api/*` contract (rexp/hub/plugins/modules/*.py).
// Every field added after v2 is optional: the `/api/v1` rule is "only add, never remove, default
// on absence", so an older Hub that does not send a field must still render.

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

// ─────────────────────────────────────────────────────────────────────────────
// Monitor snapshot
// ─────────────────────────────────────────────────────────────────────────────

/** Physical location / network tier of a node (`zone-c` = isolated network segment). */
export type ZoneId = "zone-a" | "zone-b" | "zone-c" | "cloud";

export interface GpuProcess {
  gpuUuid: string;
  pid: number;
  name: string;
  fullName?: string;
  user?: string;
  usedMiB: number;
  /**
   * Per-process `nvidia-smi pmon` readings (percent): SM activity and memory-controller (DRAM
   * bandwidth) activity. Null = pmon listed the process without a numeric sample; absent on Hubs
   * / collectors without pmon.
   */
  smPct?: number | null;
  memPct?: number | null;
  /** pmon process type: `C` (compute), `G` (graphics) or `C+G`. */
  pmonType?: string;
}

/**
 * Who holds a GPU: a Slurm job, a process started outside Slurm ("野进程"), a managed
 * `rexp-preemptd` borrower on a card Slurm has not allocated (`preempt_borrower`, drain guard —
 * Slurm still sees that card as free and its Prolog takes it back the moment a job lands), or an
 * external process that still leaves the card above the external-process availability threshold
 * (`external_light`: not drained, Slurm may schedule onto it, `rexp-preemptd` never borrows it).
 */
export interface GpuOwner {
  source: "slurm" | "external" | "external_light" | "preempt_borrower";
  jobId?: string;
  jobName?: string;
  user?: string;
  pids?: number[];
  processName?: string;
  /** `external_light`: VRAM held by the external process(es) and VRAM left on the card. */
  memUsedMiB?: number;
  memFreeMiB?: number;
}

export interface GpuMetric {
  /** Physical index as reported by nvidia-smi. */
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
  /**
   * The Hub collects per-process `nvidia-smi pmon` for this card. When true, compute activity
   * comes from `pmonSmPct` / `pmonMemPct`, never from device-level `util` (some drivers, e.g.
   * R595 on RTX PRO 6000 Blackwell, report `util` 100 % on an idle card). Absent on older Hubs.
   */
  pmonAvailable?: boolean;
  /** Highest per-process pmon SM % on the card (0 when pmon runs and no process is active). */
  pmonSmPct?: number | null;
  /** Highest per-process pmon memory-controller (DRAM bandwidth) % on the card. */
  pmonMemPct?: number | null;
  /** NVIDIA performance state, e.g. "P0" / "P8". */
  pstate?: string | null;
  /** Slurm GRES index (null for statically masked GPUs that Slurm does not manage). */
  slurmIndex?: number | null;
  /** Statically masked in the host config (broken card). */
  excluded?: boolean;
  excludedReason?: string | null;
  /** Drained in Slurm: `manual_exclude:` / `hardware_fault:` / `external_process:` prefixes. */
  drained?: boolean;
  drainReason?: string | null;
  owner?: GpuOwner | null;
  /** Real-time free VRAM (`memTotalMiB − memUsedMiB`, ≥ 0); null when the card reports no total. */
  memFreeMiB?: number | null;
  /**
   * An external process holds the card, but free VRAM and compute stay within the external-process
   * availability threshold (`MonitorSnapshot.externalThreshold`): not drained, Slurm may schedule here.
   */
  lightOccupied?: boolean;
  /** Zombie: VRAM / process held but ~0 % compute for ≥ 30 min. */
  stalled?: boolean;
  stalledSince?: number | null;
  stalledMinutes?: number;
  /** Event-driven GPU borrowing overlay (`rexp-preemptd`); absent on hubs / nodes without it. */
  preemption?: GpuPreemptionOverlay | null;
}

/** Additive `GpuMetric.preemption` block: who borrows this card right now and how the last return went. */
export interface GpuPreemptionOverlay {
  state: PreemptionGpuState | (string & {});
  borrowerJobId?: string;
  borrowerName?: string;
  borrowerState?: string;
  ownerJobId?: string;
  /** Owner job's current continuous idle streak (seconds). */
  idleStreakSec?: number;
  /** Duration of the last event-driven return (freeze borrower + restore owner), ms. */
  lastReclaimMs?: number;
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
  pstate?: string | null;
  /** Link trained down because the card idles in P8 — expected, not a fault. */
  pciePowerSaving?: boolean;
  pcieStatus?: "optimal" | "idle_power_saving" | "degraded" | "excluded";
  excluded?: boolean;
  excludedReason?: string | null;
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

/**
 * Accelerator kind, same set the hub accepts (`nodes_admin._VALID_ACCELERATORS`). `amd` is the
 * current spelling for AMD / ROCm (`rocm` is legacy); `dcu` is Hygon.
 */
export type AcceleratorType = "nvidia" | "amd" | "rocm" | "ascend" | "musa" | "dcu" | "none";

/** One drained GRES entry, indexed in Slurm index space. */
export interface SlurmDrainedGpu {
  index: number;
  tresName?: string;
  gpuType?: string;
  reason?: string;
  uuid?: string;
}

export interface NodeSnapshot {
  id: string;
  provider: string;
  name: string;
  group: string;
  region: string;
  status: string;
  os: "linux" | "windows";
  accelerator: AcceleratorType;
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
  zone?: ZoneId | string;
  /** Hardware capability tags shared with Slurm `--constraint` (fp16, bf16, fp8, nvlink, vram32g…). */
  features?: string[];
  /** Slurm node name; null / absent = the node is not managed by Slurm. */
  slurmNode?: string | null;
  slurmState?: string[];
  /** Static Slurm GRES GPU/DCU counts by canonical GRES name (e.g. `{ bw1000: 1 }`). */
  slurmGpuTypes?: Record<string, number>;
  /** Total GPUs/DCUs advertised by Slurm GRES. */
  slurmGpusTotal?: number | null;
  /** Total CPU cores reported by Slurm (`scontrol`). */
  slurmCpusTotal?: number | null;
  /** Allocated CPU cores reported by Slurm (`scontrol`). */
  slurmCpusAlloc?: number | null;
  /** Total physical memory in MiB reported by Slurm (`RealMemory`). */
  slurmMemTotalMiB?: number | null;
  /** Free physical memory in MiB reported by Slurm (`FreeMem`). */
  slurmMemFreeMiB?: number | null;
  /** Slurm node reason string (e.g. `"Not responding"`, drain reason). */
  slurmReason?: string;
  drainedGpus?: SlurmDrainedGpu[];
  excludedGpus?: number[];
  excludedGpuReasons?: Record<string, string>;
  physicalToSlurmIndex?: Record<string, number>;
  gpuOwners?: Record<string, GpuOwner>;
  /** Server ms of the last nvidia-smi reading (a CPU poll must not mask a hung GPU collector). */
  gpuUpdatedAt?: number;
  /** Server ms of the last GPU process poll. */
  processesUpdatedAt?: number;
}

/** Alias used by the remediation contracts (`MonitorNode` == one snapshot node). */
export type MonitorNode = NodeSnapshot;

export interface ClusterSummary {
  totalNodes: number;
  onlineNodes: number;
  /** Usable GPUs (statically masked cards are not counted). */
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
  excludedGpus?: number;
  drainedGpus?: number;
  stalledGpus?: number;
  /** Usable GPUs held by an external process below the availability threshold (`lightOccupied`). */
  lightOccupiedGpus?: number;
  /** Sum of real-time free VRAM over usable GPUs that report a total. */
  freeVramMiB?: number;
}

/**
 * External-process availability threshold (`plugins.modules.jobs.externalFreeMemMiB` /
 * `externalFreeMemPct` / `externalMaxSmPct` / `externalMaxMemPct`). A card held only by external
 * processes stays schedulable when their pmon SM ≤ `maxSmPct` %, their memory-controller activity
 * ≤ `maxMemPct` % and its free VRAM ≥ `freeMemMiB` (cards whose total VRAM ≤ `freeMemMiB` use
 * free ≥ `freeMemPct` % instead). A null / 0 VRAM bound is switched off.
 */
export interface ExternalThreshold {
  freeMemMiB: number | null;
  freeMemPct: number | null;
  /** Legacy alias of `maxSmPct` (older Hubs send only this one). */
  maxUtil: number;
  maxSmPct?: number;
  maxMemPct?: number;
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
  /** Availability threshold the hub applies to external processes (absent on older hubs). */
  externalThreshold?: ExternalThreshold;
  /** Present when the snapshot was requested with `?min_free_vram_gb=` (REST / MCP callers). */
  filter?: { minFreeVramGb: number };
  /**
   * Deployment-specific zone names from the Hub config (`{ "zone-a": "<room>" }`), shown after the
   * generic `Zone A` label. Absent on older Hubs / unconfigured deployments: the generic labels stay.
   */
  zoneLabels?: Record<string, string>;
}

// ─────────────────────────────────────────────────────────────────────────────
// Plugins & identity
// ─────────────────────────────────────────────────────────────────────────────

export interface PluginEntry {
  id: string;
  kind: "auth" | "provider" | "collector" | "module" | "scheduler";
  name: string;
  version: string;
  description: string;
  enabled: boolean;
  status: string;
  error: string | null;
  startedAt: number | null;
  capabilities: Capabilities;
}

export interface PluginManifestStatus {
  schemaVersion: number;
  configPath: string;
  loadedFromFile: boolean;
  valid: boolean;
  errors: Array<{ code?: string; path?: string; message?: string }>;
}

export interface PluginStatuses {
  auth: PluginEntry[];
  providers: PluginEntry[];
  collectors: PluginEntry[];
  modules: PluginEntry[];
  schedulers?: PluginEntry[];
  manifest?: PluginManifestStatus;
  authFailClosed?: string | null;
  entryPointErrors?: Array<{ entryPoint?: string; error?: string }>;
}

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  groups: string[];
  /** `admin` / `viewer` plus any writer role the auth plugin maps (write = any non-viewer role). */
  role: "admin" | "viewer" | "writer" | "user" | (string & {});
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
  accelerator: AcceleratorType;
  gpuFilter: string;
  tags: string[];
  note: string;
  enabled: boolean;
  zone?: ZoneId | string;
  features?: string[];
  /** Physical GPU indices masked as broken (never scheduled, never auto-resumed). */
  excludedGpus?: number[];
  /** Why each masked card is out (`{"0": "hardware_fault:ecc"}`), keyed by physical index. */
  excludedGpuReasons?: Record<string, string>;
  slurmNode?: string;
  physicalToSlurmIndex?: Record<string, number>;
  region?: string;
  noGpu?: boolean;
  commandHint?: string;
}

export interface FutureProviderBlueprint {
  id: string;
  name: string;
  description: string;
  plannedCapabilities: Partial<Capabilities>;
}

/** Standard success envelope (`ok_envelope`). */
export interface OkEnvelope<D = Record<string, unknown>> {
  ok: boolean;
  message: string;
  jobId?: string;
  state?: string;
  /** Suggested follow-up (`ok_envelope(next_action=…)` serialises it as `next`). */
  next?: string;
  details?: D;
  data?: unknown;
}

// ─────────────────────────────────────────────────────────────────────────────
// Jobs (Slurm 26.11)
// ─────────────────────────────────────────────────────────────────────────────

export interface SchedulerStatus {
  available: boolean;
  backend: string | null;
  release?: string;
  cluster?: string;
  nodeCount?: number;
  activeJobs?: number;
  reason?: string;
}

/** Node as exposed by `/api/plugins/jobs/capabilities` (Slurm index space). */
export interface SlurmCapNode {
  name: string;
  partitions: string[];
  state: string[];
  features: string[];
  gpuTypes: Record<string, number>;
  /**
   * Free cards per GRES type (`total − allocated ∪ drained`, Slurm index space). Exact on
   * heterogeneous hosts (e.g. 2× rtx4090 + 2× rtx5090); absent on hubs older than stage 2c.
   */
  availableGpuTypes?: Record<string, number>;
  gpusTotal: number;
  availableGpus: number;
  drainedGpus: SlurmDrainedGpu[];
  /** Live per-card telemetry backs the free-VRAM figures below (false = standby / Slurm-only). */
  telemetryAvailable?: boolean;
  /** Largest real-time free VRAM among this node's schedulable cards, MiB. */
  maxFreeVramMiB?: number | null;
  /** Schedulable cards meeting `?min_free_vram_gb=` (0 when no filter was asked). */
  freeVramGpus?: number;
  /** Project this node is reserved for (`slurm_reserve_node`); absent / null = open to every project. */
  reservedProject?: string | null;
  /** Full reservation record behind `reservedProject` (older hubs: absent). */
  reservation?: SlurmNodeReservation | null;
  /** Python / venv / model inventory (`?includeEnv=1`); absent on older hubs or without the flag. */
  envProfile?: SlurmNodeEnvProfile | null;
  /**
   * Enroot + Pyxis container execution on this node: true / false once probed, null = not probed
   * yet. Absent on hubs without container support (the launch panel then hides the section).
   */
  containerSupported?: boolean | null;
  /** The probed container runtime behind `containerSupported` (null = not probed). */
  containerRuntime?: ContainerRuntimeInfo | null;
}

/** Enroot + Pyxis runtime of one Slurm node (`containerRuntime` on `/api/plugins/jobs/capabilities`). */
export interface ContainerRuntimeInfo {
  supported: boolean;
  engine: "enroot+pyxis" | (string & {}) | null;
  pyxis: boolean;
  enroot: boolean;
  enrootVersion: string | null;
  imageDirs: string[];
  localImages: ContainerImageItem[];
}

/** One cached `.sqsh` image in a configured image directory. */
export interface ContainerImageItem {
  name: string;
  /** Absolute path, usable as `containerImage`. */
  path: string;
  sizeBytes: number;
  /** Unix seconds. */
  mtime: number;
  /** Nodes that see this file (`GET /api/plugins/jobs/containers` only). */
  nodes?: string[];
}

/** A curated OCI image preset offered by the Hub. */
export interface ContainerPresetItem {
  id: string;
  label: string;
  image: string;
  category: string;
  tags: string[];
}

/** `GET /api/plugins/jobs/containers[?refresh=1]`. */
export interface JobsContainersResponse {
  ok: boolean;
  /** At least one node supports Enroot + Pyxis. */
  available: boolean;
  engine: string;
  supportedNodes: string[];
  unsupportedNodes: string[];
  unknownNodes: string[];
  imageDirs: string[];
  localImages: ContainerImageItem[];
  presets: ContainerPresetItem[];
}

/** `POST /api/plugins/jobs/containers/import` (writer): a CPU Slurm job running `enroot import`. */
export interface ImportContainerRequest {
  image: string;
  /** Output `.sqsh` filename (derived from the image when absent). */
  name?: string;
  /** Must sit inside the configured image directories (first one when absent). */
  targetDir?: string;
  node?: string;
  partition?: string;
}

export interface ImportContainerResponse {
  ok: true;
  jobId: string;
  node: string;
  image: string;
  enrootUri: string;
  outputPath: string;
  state: string;
  nextAction: string;
}

/** `DELETE /api/plugins/jobs/containers/images` (admin): delete a cached `.sqsh` inside configured imageDirs. */
export interface DeleteContainerImageResponse {
  ok: true;
  path: string;
  deleted: boolean;
}

/** Container options a job was submitted with (`container` on list / history; null = host job). */
export interface JobContainerSpec {
  image: string;
  mounts: string[];
  workdir: string | null;
  writable: boolean;
  remapRoot: boolean;
  name: string | null;
  save: string | null;
  mountHome: boolean;
}

/** Per-project node reservation (`GET /api/plugins/jobs/reservations`). */
export interface SlurmNodeReservation {
  node: string;
  project: string;
  reservedBy?: string;
  reservedAt?: string;
  note?: string;
}

/** What a node offers to run a job with: recommended interpreter, venvs, model directories. */
export interface SlurmNodeEnvProfile {
  recommendedPython?: string | null;
  pythonCandidates?: string[];
  venvs?: string[];
  modelDirs?: string[];
  models?: string[];
  notes?: string;
  source?: string;
}

export interface JobCapabilities {
  available: boolean;
  partitions: string[];
  gpuTypes: Array<{ name: string; total: number; available?: number }>;
  features: {
    all: string[];
    precision: string[];
    interconnect: string[];
    vram: string[];
    zones: string[];
  };
  nodes: SlurmCapNode[];
  /**
   * Known per-GRES-type capabilities (`rtx5090 → ["fp16","bf16","fp8","fp4","vram32g"]`), so a
   * heterogeneous node only offers the cards that really satisfy a precision / VRAM constraint.
   */
  gpuTypeFeatures?: Record<string, string[]>;
  /** `?min_free_vram_gb=` only: nodes left out, `reason` = `no_live_telemetry` / `insufficient_free_vram`. */
  excludedByFreeVram?: Array<{ name: string; reason: string; maxFreeVramMiB: number | null }>;
  filter?: { minFreeVramGb: number };
}

/** Alias used by the remediation contracts. */
export type SlurmCapabilities = JobCapabilities;

export interface JobReport {
  progress?: number | null;
  stage?: string | null;
  message?: string | null;
  metrics?: Record<string, unknown> | null;
  updatedAt?: number | null;
}

/** Canonical job state (generic 10-state FSM, see `map_slurm_state`). */
export type JobState =
  | "queued"
  | "preparing"
  | "running"
  | "verifying"
  | "completed"
  | "cancelling"
  | "cancelled"
  | "failed"
  | "recovering"
  | "orphaned";

export interface SlurmJob {
  jobId: string;
  name: string;
  user: string;
  account?: string;
  partition?: string;
  qos?: string;
  state: JobState | string;
  slurmStates?: string[];
  stateReason?: string;
  stateDescription?: string;
  /** Compressed Slurm hostlist, e.g. "node-[1-3]". */
  nodes?: string;
  nodeList?: string[];
  requiredNodes?: string;
  excludedNodes?: string;
  features?: string;
  featureList?: string[];
  cpus?: number;
  memoryMb?: number | null;
  timeLimitMin?: number | null;
  gpuCount?: number;
  gpuType?: string | null;
  allocatedGpuIndices?: number[];
  allocatedGpuIndicesByNode?: Record<string, number[]>;
  /** Unix seconds. */
  submitTime?: number | null;
  startTime?: number | null;
  endTime?: number | null;
  elapsedSec?: number;
  command?: string;
  submitLine?: string;
  workdir?: string;
  exitCode?: number | null;
  report?: JobReport | null;
  /** Absolute log paths as Slurm recorded them (`StdOut` / `StdErr`). */
  stdout?: string | null;
  stderr?: string | null;
  /** Node running the batch step (where the log file lives). */
  batchHost?: string | null;
  /** `--constraint` split into required / forbidden (`!feature`) tags. */
  requiredFeatures?: string[];
  excludedFeatures?: string[];
  comment?: string;
  /** Live connect info for an active interactive dev-card job. */
  interactive?: InteractiveSessionInfo | null;
  /** Project tag of the job (reservation matching, filtering); absent / null = untagged. */
  project?: string | null;
  /** Live GPU figures of a running job, aggregated over its cards (absent on older hubs). */
  gpuSmPct?: number | null;
  gpuPowerW?: number | null;
  gpuMemUsedMiB?: number | null;
  /** The same live figures card by card. */
  gpuMetrics?: SlurmJobGpuMetric[];
  /** Enroot + Pyxis container the job runs in; null / absent = runs on the host (older hubs: absent). */
  container?: JobContainerSpec | null;
}

/** One allocated card of a running job, live (`GET /api/plugins/jobs/list`). */
export interface SlurmJobGpuMetric {
  /** Slurm GRES index. */
  index: number;
  physicalIndex?: number | null;
  name?: string | null;
  smPct?: number | null;
  memPct?: number | null;
  utilPct?: number | null;
  memUsedMiB?: number | null;
  memTotalMiB?: number | null;
  powerW?: number | null;
  powerLimitW?: number | null;
  tempC?: number | null;
  pmonAvailable?: boolean;
}

/** `GET /api/plugins/jobs/:jobId/logs` — a bounded tail of one job's stdout / stderr. */
export interface JobLogResponse {
  ok: boolean;
  jobId: string;
  stream: "stdout" | "stderr";
  path: string | null;
  node: string | null;
  lines: number;
  truncated: boolean;
  content: string;
  warning: string | null;
}

export type JobKind = "command" | "interactive" | "experiment";

export interface SubmitJobPayload {
  jobKind: JobKind;
  name: string;
  command?: string;
  partition?: string | null;
  nodelist?: string[];
  excludeNodes?: string[];
  gpuType?: string | null;
  gpuCount?: number;
  features?: string[];
  excludeFeatures?: string[];
  cpus?: number;
  memMb?: number;
  timeLimit?: string | null;
  enforceNvlink?: boolean;
  workdir?: string | null;
  signalBeforeEnd?: string | null;
  /** Structured experiment fields (`jobKind: "experiment"`), recorded alongside the foreground command. */
  project?: string;
  version?: string;
  config?: string;
  /**
   * Enroot + Pyxis container (`srun --container-image=…`). Every other container field needs an
   * image; only non-default values are sent (see `containerPayload` in plugins/jobs/container-model.ts).
   */
  containerImage?: string;
  /** `host_src:ctr_dst` or `host_src:ctr_dst:ro|rw`, absolute paths. */
  containerMounts?: string[];
  containerWorkdir?: string;
  containerWritable?: boolean;
  containerRemapRoot?: boolean;
  containerName?: string;
  /** Absolute `.sqsh` path to save the container to on exit. */
  containerSave?: string;
  /** Default true on the Hub; only `false` is ever sent. */
  containerMountHome?: boolean;
}

/**
 * Interactive dev-card connect info. `pending_allocation` = Slurm has not placed the job yet:
 * `node`, `sshCommand` and `vscodeUri` are null until it does (only the srun attach line works).
 */
export interface InteractiveSessionInfo {
  jobId: string;
  state?: string;
  status?: "ready" | "pending_allocation";
  node: string | null;
  sshAlias?: string | null;
  user?: string | null;
  workdir: string;
  timeLimit?: string;
  sshCommand: string | null;
  srunAttachCommand: string;
  vscodeUri: string | null;
}

/** Backwards-compatible name. */
export type InteractiveSession = InteractiveSessionInfo;

export interface SubmitJobDetails {
  argv?: string[];
  assignedNode?: string | null;
  interactive?: InteractiveSessionInfo;
}

export interface GpuActionDetails {
  node?: string;
  gpuIndex?: number;
  reason?: string;
  slurmIndex?: number;
  physicalIndex?: number | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Event-driven transparent GPU borrowing (`/api/preemption/*`, per-node rexp-preemptd)
// Every field may be missing or null on an older Hub / daemon: read through
// `normalizePreemptionStatus` (plugins/jobs/preemption-model.ts), never directly.
// ─────────────────────────────────────────────────────────────────────────────

export type PreemptionGpuState =
  | "IDLE_FREE"
  | "OWNER_ACTIVE"
  | "BORROWED_FROM_FREE"
  | "BORROWED_FROM_OWNER"
  | "RECLAIMING"
  | "DISABLED";

export type BorrowJobState = "QUEUED" | "RUNNING" | "FROZEN" | "COMPLETED" | "FAILED" | "CANCELLED";

export interface PreemptionGpuStatus {
  index: number;
  state: PreemptionGpuState | (string & {});
  eligible: boolean;
  disabledReason?: string | null;
  ownerJobId?: string | null;
  ownerPid?: number | null;
  ownerVramMiB?: number | null;
  ownerIdleStreakSec?: number | null;
  effectiveMinIdleSec?: number | null;
  predictedIdleSec?: number | null;
  borrowerJobId?: string | null;
  borrowerName?: string | null;
  borrowerPid?: number | null;
  borrowerState?: BorrowJobState | (string & {}) | null;
  lastReclaimMs?: number | null;
  lastReclaimTrigger?: string | null;
}

export interface PreemptionNodeStatus {
  nodeId: string;
  slurmNode?: string | null;
  available: boolean;
  isolationMode?: "systemd-cgroup" | "env-pgid" | (string & {}) | null;
  memAvailableMiB?: number | null;
  memReserveMiB?: number | null;
  cudaCheckpointAvailable?: boolean;
  gateLibAvailable?: boolean;
  error?: string | null;
  gpus: PreemptionGpuStatus[];
}

export interface PreemptionBorrowJob {
  borrowId: string;
  name: string;
  node: string;
  /** null while queued without a target card. */
  gpuIndex?: number | null;
  state: BorrowJobState | (string & {});
  command: string;
  workdir?: string | null;
  logPath?: string | null;
  user?: string | null;
  autoRequeue: boolean;
  pid?: number | null;
  freezeCount: number;
  everRestored: boolean;
  /** Duration of the last return of this job's card to its owner, ms. */
  lastReclaimMs?: number | null;
  lastError?: string | null;
  /** Hub-clock epoch milliseconds. */
  createdAt: number;
  startedAt?: number | null;
  updatedAt?: number | null;
  finishedAt?: number | null;
}

export interface PreemptionEvent {
  ts: number;
  node: string;
  gpuIndex?: number | null;
  event: string;
  trigger?: string | null;
  durationMs?: number | null;
  borrowId?: string | null;
  ownerJobId?: string | null;
  detail?: string | null;
}

/** `GET /api/preemption/status`. */
export interface PreemptionClusterStatus {
  enabled: boolean;
  nodes: PreemptionNodeStatus[];
  borrowJobs: PreemptionBorrowJob[];
  recentEvents: PreemptionEvent[];
}

/** `POST /api/preemption/borrow` body. */
export interface SubmitBorrowPayload {
  name: string;
  command: string;
  node?: string;
  gpuIndex?: number;
  workdir?: string;
  logPath?: string;
  autoRequeue?: boolean;
  env?: Record<string, string>;
}

export interface SubmitBorrowResult {
  borrowId: string;
  name: string;
  node: string;
  gpuIndex?: number | null;
  state: BorrowJobState | (string & {});
  logPath?: string | null;
  job?: PreemptionBorrowJob | null;
}

export interface CancelBorrowResult {
  borrowId: string;
  node: string;
  state: BorrowJobState | (string & {});
  /** The daemon froze the CUDA context before SIGKILL (NVIDIA #53 invariant). */
  suspendBeforeKill?: boolean;
}

export interface ReclaimGpuResult {
  node: string;
  gpuIndex: number;
  reclaimed: boolean;
  durationMs?: number | null;
  state?: PreemptionGpuState | (string & {}) | null;
  /** Daemon failure token when `reclaimed` is false, e.g. `owner_restore_failed` (card stays guarded). */
  error?: string | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Zone shared storage (`GET /api/plugins/zones/storage`, rexp/hub/plugins/modules/zones.py)
// Read through `normalizeZoneStorage` (lib/zone-storage-model.ts): every field may be missing on
// an older Hub, and a Hub without the zones module answers 404 (feature hidden).
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Live state of a Zone's shared folder: `healthy` = a real mount point; `directory_only` = the
 * folder exists but is not a separate mount (e.g. a local disk on a single-host Hub); `unmounted` =
 * the folder is missing on the probe node; `error` = the probe itself failed (see `error`);
 * `no_probe_node` = the Zone has no node the Hub can probe from.
 */
export type ZoneStorageHealth = "healthy" | "directory_only" | "unmounted" | "error" | "no_probe_node";

/** `df`-style capacity of the filesystem holding the Zone folder (bytes); absent when not probed. */
export interface ZoneDiskUsage {
  totalBytes: number;
  usedBytes: number;
  availBytes: number;
}

/** The Zone's stored storage config (what the admin edits); `custom` = an override exists in the Hub config. */
export interface ZoneStorageConfig {
  mountPath: string;
  probeNode: string | null;
  note: string;
  custom: boolean;
}

/** `PUT /api/plugins/zones/storage/:zone` body (admin). `probeNode: null` = automatic choice. */
export interface ZoneStorageConfigPayload {
  mountPath: string;
  probeNode?: string | null;
  note?: string;
}

/** One top-level item of a Zone's shared folder (1-level, read-only listing; dotfiles hidden). */
export interface ZoneStorageDirEntry {
  name: string;
  kind: "dir" | "symlink" | "file" | "other" | (string & {});
}

/** One Zone's shared folder as probed by the Hub (`zones[]` of the storage response). */
export interface ZoneStorageEntry {
  /** Zone id (`zone-a`, `zone-b`, `zone-c`, or any configured id). */
  zone: string;
  label: string;
  /** Absolute POSIX mount path on every node of the Zone (default `/mnt/zone-shared`). */
  mountPath: string;
  autoMounted: boolean;
  /** Jobs should load models / datasets offline from the mount (`HF_HUB_OFFLINE=1`). */
  hfOffline: boolean;
  /** `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` / `REXP_ZONE_SHARED_DIR` → value. */
  envHints: Record<string, string>;
  /** Node ids the Hub places in this Zone. */
  nodes: string[];
  /** Node the probe ran on (health is measured there and shared by the whole Zone). */
  probeNode: string | null;
  /** `local` / `ssh`; `missing_node` / `unprobed` = the configured `probeNode` cannot be probed. */
  probeMode: "local" | "ssh" | "missing_node" | "unprobed" | (string & {});
  mountCheckMethod: string;
  exists: boolean;
  mounted: boolean;
  health: ZoneStorageHealth | (string & {});
  /** Folder listed in `entries`, relative to `mountPath` (`""` = the mount root; `?subpath=` browsing). */
  subpath: string;
  entries: ZoneStorageDirEntry[];
  /** Total non-hidden items of the listed folder; `entries` holds at most `maxEntries` of them. */
  entryCount: number;
  /** Filesystem capacity at the mount; null when the folder is missing or the probe failed. */
  diskUsage: ZoneDiskUsage | null;
  /** Stored config (older Hubs send none). */
  config: ZoneStorageConfig | null;
  /** More items exist than the Hub listed (`maxEntries`). */
  truncated: boolean;
  /** Hub-clock epoch ms of the probe. */
  checkedAt: number;
  /** Served from the Hub's probe cache (`cacheTtlSeconds`, `?refresh=1` bypasses it). */
  cached: boolean;
  error: string;
}

/** `GET /api/plugins/zones/storage[?zone=&refresh=1]`. */
export interface ZoneStorageResponse {
  zones: ZoneStorageEntry[];
  defaultMountPath: string;
  hfOfflineRecommended: boolean;
  checkedAt: number;
  /** Present with `?zone=`: the single matching Zone. */
  zone?: ZoneStorageEntry;
  filter?: { zone: string; subpath?: string };
}

// ─────────────────────────────────────────────────────────────────────────────
// Cloud compute providers
// ─────────────────────────────────────────────────────────────────────────────

export type CloudProviderId = "autodl" | "scnet" | "mornai";

export interface CloudProviderStatus {
  id: CloudProviderId | string;
  name?: string;
  configured: boolean;
  enabled: boolean;
  message?: string;
  capabilities?: Partial<Capabilities>;
}

export interface CloudInstance {
  id: string;
  provider: CloudProviderId | string;
  name: string;
  region?: string;
  status: string;
  gpuName?: string;
  gpuCount?: number;
  /** Effective rate: for a no-GPU AutoDL instance this is already the no-GPU price. */
  hourlyPrice?: number | null;
  /** Full-GPU rate, reported separately by AutoDL Standard (kept even in no-GPU mode). */
  gpuHourlyPrice?: number | null;
  /** AutoDL `start_mode` of the last start (`gpu` / `non_gpu`); survives shutdown. */
  startMode?: string;
  /** Hub-derived `startMode === "non_gpu"`; only meaningful while the status is running. */
  nonGpuMode?: boolean;
  currency?: string;
  tier?: string;
  clusterId?: string;
  ssh?: { host?: string; port?: number; user?: string; commandHint?: string } | null;
  mock?: boolean;
}

/** Per-region failures inside one provider (shape varies by hub version: map or list). */
export type CloudRegionErrors =
  | Record<string, string>
  | Array<string | { region?: string; clusterId?: string; error?: string; message?: string }>;

export interface CloudProviderState {
  configured: boolean;
  enabled: boolean;
  message?: string;
  error?: string;
  regionErrors?: CloudRegionErrors;
}

export interface CloudInstancesResponse {
  instances: CloudInstance[];
  providers: Record<string, CloudProviderState>;
}

export interface CloudWallet {
  configured: boolean;
  provider: string;
  balance: number | null;
  currency?: string;
  message?: string;
  error?: string;
}

/** `GET /api/plugins/cloud/:provider/instances/:id/ssh` → `ssh` (SCNet fills sshUrl / serviceIp). */
export interface CloudSshInfo {
  host?: string;
  port?: number;
  user?: string;
  commandHint?: string;
  sshUrl?: string | null;
  serviceIp?: string | null;
  node?: string | null;
  hasPassword?: boolean;
}

export type CloudPowerAction = "on" | "off" | "non_gpu" | "release";

// ── Cloud instance → Slurm node (`/api/plugins/cloud/slurm-attachments`, `…/slurm-attach`,
// `…/slurm-detach`; rexp/hub/slurm_cloud.py). Every field is filled with a safe default by
// `normalizeSlurmAttachment` in plugins/cloud/cloud-model.ts, whatever the Hub sent.

/** Lifecycle of one attachment; a newer Hub's unknown status is kept verbatim. */
export type CloudSlurmStatus = "attaching" | "attached" | "error" | "detached";

/** A cloud instance registered as a Slurm node through a Hub-side SSH tunnel. */
export interface CloudSlurmAttachment {
  provider: string;
  instanceId: string;
  /** Effective Slurm node name (also the node id on the dashboard). */
  nodeName: string;
  partition: string;
  /** Hub-side end of the SSH tunnel to the instance's slurmd; null when not reported. */
  localPort: number | null;
  sshHost: string;
  sshPort: number | null;
  sshUser: string;
  jumpHost: string;
  gpuType: string;
  gpuCount: number;
  status: CloudSlurmStatus | string;
  tunnelPid: number | null;
  attachedAtMs: number | null;
  updatedAtMs: number | null;
  lastError: string;
  createdBy: string;
  mock: boolean;
}

/** `GET /api/plugins/cloud/slurm-attachments[?includeDetached=1]` (viewer+). */
export interface CloudSlurmAttachmentsResponse {
  /** `plugins.modules.cloud.slurmCloud.enabled` (always true on a `--mock` Hub). */
  enabled: boolean;
  mock: boolean;
  autoAttachProviders: string[];
  /** Default partition a new attachment joins (`zone-cloud`). */
  partition: string;
  attachments: CloudSlurmAttachment[];
}

/** `POST …/instances/:id/slurm-attach` body (admin); every field optional, the Hub fills the rest. */
export interface CloudSlurmAttachPayload {
  nodeName?: string;
  partition?: string;
  gpuType?: string;
  gpuCount?: number;
  jumpHost?: string;
  sshKey?: string;
}

export interface CloudSlurmAttachResult {
  ok: boolean;
  attachment: CloudSlurmAttachment | null;
}

/** `POST …/instances/:id/slurm-detach` with `{ confirm: true }` (admin). */
export interface CloudSlurmDetachResult {
  ok: boolean;
  provider: string;
  instanceId: string;
  nodeName: string;
  attachment: CloudSlurmAttachment | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Google Colab (`/api/plugins/colab/*`: rexp/hub/plugins/modules/colab.py over the
// google-colab-cli provider in rexp/hub/plugins/providers/colab.py). Every field below is filled
// with a safe default by the normalisers in plugins/cloud/colab-model.ts, whatever the Hub sent.
// ─────────────────────────────────────────────────────────────────────────────

/** One configured Google account (`status.accounts[]`); `proxyUrl` is credential-redacted by the Hub. */
export interface ColabAccount {
  name: string;
  proxyUrl: string | null;
  /** Live runtimes this account may hold at once, as configured; null = not reported (provider setting applies). */
  maxConcurrency: number | null;
  minCcuBalance: number;
  hasToken: boolean;
  configured: boolean;
}

/** `colab usage` for the default account (`status.usage`, only with `?includeUsage=true`). */
export interface ColabUsage {
  account: string;
  configured: boolean;
  ccuBalance: number | null;
  burnRatePerHour: number | null;
  estimatedHoursRemaining: number | null;
  tier: string | null;
  checkedAt: number | null;
  message: string;
}

/** `status.scheduler`: the SQLite-backed job / pooled-session scheduler. */
export interface ColabSchedulerSummary {
  /** Module-level cap (`plugins.modules.colab.maxConcurrencyPerAccount`); null = provider limit only. */
  maxConcurrencyPerAccount: number | null;
  minCcuBalance: number;
  maxBurnRate: number | null;
  defaultIdleTimeoutSeconds: number | null;
  jobsByStatus: Record<string, number>;
  runningByAccount: Record<string, number>;
  pooledSessions: Record<string, number>;
}

/** `GET /api/plugins/colab/status[?includeUsage=true]`. `enabled: false` = provider disabled / not registered. */
export interface ColabStatus {
  enabled: boolean;
  configured: boolean;
  cliAvailable: boolean;
  proxyConfigured: boolean;
  proxyUrl: string | null;
  defaultAccount: string | null;
  accounts: ColabAccount[];
  minCcuBalance: number;
  maxBurnRate: number | null;
  maxConcurrencyPerAccount: number | null;
  message: string;
  scheduler: ColabSchedulerSummary | null;
  usage: ColabUsage | null;
  usageError: string | null;
}

/** A runtime the CLI reports (`colab sessions`). `sshProxyCommand` carries a redacted proxy. */
export interface ColabLiveSession {
  name: string;
  account: string;
  status: string;
  gpu: string | null;
  tpu: string | null;
  highMem: boolean;
  runtimeId: string | null;
  createdAt: number | null;
  sshProxyCommand: string | null;
  /** Optional on newer Hubs: the user who started the runtime. */
  createdBy: string | null;
}

/** A shared runtime tracked by the scheduler: `ready` (idle, reusable) / `busy` / `stopping` / `stopped`. */
export interface ColabPooledSession {
  name: string;
  account: string;
  gpu: string | null;
  tpu: string | null;
  highMem: boolean;
  status: string;
  activeJobId: string | null;
  idleTimeoutSeconds: number | null;
  createdAt: number | null;
  lastUsedAt: number | null;
  stoppedAt: number | null;
  createdBy: string | null;
}

/** `GET /api/plugins/colab/sessions`: live CLI runtimes plus the scheduler's pooled sessions. */
export interface ColabSessionsResponse {
  configured: boolean;
  cliAvailable: boolean;
  sessions: ColabLiveSession[];
  pooledSessions: ColabPooledSession[];
  /** Per-account `colab sessions` failures (other accounts still listed). */
  accountErrors: Record<string, string>;
  message: string;
}

export type ColabJobMode = "ephemeral" | "pooled";
export type ColabJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

/** One scheduler job (`GET /api/plugins/colab/jobs` → `jobs[]`). Times are Hub epoch ms. */
export interface ColabJob {
  jobId: string;
  name: string;
  mode: ColabJobMode;
  account: string;
  gpu: string | null;
  tpu: string | null;
  highMem: boolean;
  sessionName: string | null;
  command: string;
  status: ColabJobStatus | (string & {});
  exitCode: number | null;
  error: string | null;
  createdAt: number | null;
  startedAt: number | null;
  finishedAt: number | null;
  updatedAt: number | null;
  submittedBy: string | null;
}

/**
 * `POST /api/plugins/colab/jobs/submit` (writer). `pooled` runs `command` as a shell command on the
 * account's shared runtime (`colab ssh`); `ephemeral` writes `command` to a `.py` file for `colab run`.
 */
export interface ColabSubmitPayload {
  mode: ColabJobMode;
  command: string;
  gpu?: string;
  account?: string;
  name?: string;
}

/** `POST /api/plugins/colab/sessions` (writer). `pooled: true` registers the runtime for job reuse. */
export interface ColabStartSessionPayload {
  gpu?: string;
  account?: string;
  highMem?: boolean;
  pooled?: boolean;
  name?: string;
}

/** `POST /api/plugins/colab/jobs/:jobId/cancel` answer. */
export interface ColabCancelResult {
  alreadyTerminal: boolean;
  job: ColabJob | null;
}

// ─────────────────────────────────────────────────────────────────────────────
// AI integration (rexp/hub/plugins/modules/ai_mcp.py)
// ─────────────────────────────────────────────────────────────────────────────

/** `read` = viewer+, `write` = any non-viewer role, `admin` = admin only. */
export type AiToolAccess = "read" | "write" | "admin";

export interface AiToolInfo {
  name: string;
  access: AiToolAccess | string;
  requiredRole?: string;
  /** Short Chinese summary of what the tool does. */
  description: string;
}

export interface AiClientSnippets {
  /** `claude mcp add --transport http rexp <mcpUrl>` */
  claude: string;
  /** `codex mcp add rexp --url <mcpUrl>` */
  codex: string;
  /** Antigravity `mcpServers` JSON fragment (pretty-printed). */
  agy: string;
  /** Shell one-liner that installs the live `rexp-cluster` SKILL.md for Claude Code. */
  skillInstall: string;
}

export interface AiConfig {
  protocolVersion: string;
  serverName?: string;
  serverVersion?: string;
  baseUrl?: string;
  mcpUrl: string;
  skillUrl: string;
  toolsCount: number;
  tools: AiToolInfo[];
  clients: AiClientSnippets;
}

export interface AiSkill {
  markdown: string;
  version: string;
  generatedAt: string;
  capabilitiesSummary?: {
    schedulerAvailable?: boolean;
    partitions?: string[];
    nodeCount?: number;
    totalGpus?: number;
    availableGpus?: number;
    toolsCount?: number;
  };
}

/**
 * Personal API key (`/api/plugins/account-bindings/api-keys`) for non-browser clients — MCP clients
 * and REST API callers send `Authorization: Bearer rexp_…` (the CLI login uses session tokens, not
 * these keys). The hub stores only a SHA-256 hash; `keyPrefix` is the first 12 characters. `role`
 * is the owner's role when the key was created (unknown → treated as `viewer`). Timestamps are ISO 8601.
 */
export interface ApiKeyInfo {
  id: string;
  name: string;
  keyPrefix: string;
  role: string;
  createdAt: string;
  lastUsedAt?: string | null;
  revokedAt?: string | null;
  /** Owner identity (`auth_subject`); shown on the admin 全员 view so departed users' keys can be audited. */
  authSubject?: string;
  /** Expiry; null / absent = never expires (older Hubs never set it). */
  expiresAt?: string | null;
}

/** `POST …/api-keys` answer: the only response that ever carries the plaintext `apiKey`. */
export interface CreatedApiKey extends ApiKeyInfo {
  apiKey: string;
}

export interface CloudPowerResult {
  ok?: boolean;
  configured?: boolean;
  provider?: string;
  instanceId?: string;
  action?: string;
  message?: string;
}

export type HubPlaceholderStatus = "ok" | "missing" | "conflict" | "unknown";

export interface AccountBinding {
  username: string;
  nodeId: string;
  serverUsername: string;
  uid: number | null;
  authProvider: string;
  linkedLegacyUser?: string | null;
  verifiedAt?: string;
  updatedAt?: string;
  hubStatus?: HubPlaceholderStatus;
  hubLocalUser?: string | null;
  suggestedPlaceholder?: string | null;
  createCommand?: string | null;
}

export interface MyBindingsResponse {
  ok: boolean;
  username: string;
  role: string;
  authStrategy: string;
  defaultServerUsername: string;
  linkedLegacyUser?: string | null;
  bindings: AccountBinding[];
  nodeUsernames: Record<string, string>;
}

export interface AllBindingsResponse {
  ok: boolean;
  bindings: AccountBinding[];
  total: number;
}

export interface ProbeNodeUidResult {
  ok: boolean;
  nodeId: string;
  serverUsername: string;
  uid: number;
  source: string;
  hubStatus: HubPlaceholderStatus;
  hubLocalUser?: string | null;
  suggestedPlaceholder?: string | null;
  createCommand?: string | null;
}
