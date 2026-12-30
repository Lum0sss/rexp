import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Ban,
  ChevronDown,
  CircleCheck,
  CircleDashed,
  CircleX,
  CornerLeftUp,
  File,
  FlaskConical,
  Folder,
  FolderPlus,
  HardDrive,
  Hourglass,
  RefreshCw,
  Rocket,
  ShieldCheck,
  TriangleAlert,
  Unplug,
  X,
  Zap,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { ConfirmDialog, Dialog, DialogTitle } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api } from "../../lib/api";
import { usePolling } from "../../lib/use-polling";
import { cn } from "../../lib/utils";
import type { AuthUser } from "../../types";
import {
  BW1000_MIN_PPN,
  buildHpcSubmit,
  cleanEfilePath,
  defaultHpcSubmitForm,
  efileCrumbs,
  efileJoin,
  efileParent,
  folderNameError,
  formatBytes,
  HPC_PHASE_LABEL,
  hpcCanWrite,
  hpcClusterOptions,
  hpcErrorText,
  hpcGuardOf,
  hpcJobActive,
  hpcJobPhase,
  hpcJobTimeText,
  hpcResourceText,
  isBw1000Target,
  queueFreeRatio,
  queueLoad,
  validateHpcSubmit,
  type EfileListing,
  type HpcClusterOption,
  type HpcClustersResponse,
  type HpcJob,
  type HpcJobPhase,
  type HpcJobsResponse,
  type HpcQueue,
  type HpcQueuesResponse,
  type HpcSubmitForm,
} from "./scnet-hpc-model";

const POLL_MS = 30_000;
const JOB_LIMIT = 50;

type Icon = React.ComponentType<{ className?: string }>;

const INPUT =
  "h-9 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

const PHASE_META: Record<HpcJobPhase, { icon: Icon; text: string }> = {
  running: { icon: Zap, text: "text-ok" },
  pending: { icon: Hourglass, text: "text-ink-2" },
  completed: { icon: CircleCheck, text: "text-ink-3" },
  cancelled: { icon: Ban, text: "text-ink-4" },
  failed: { icon: CircleX, text: "text-crit" },
  other: { icon: CircleDashed, text: "text-ink-3" },
};

type PanelState = "loading" | "ready" | "unconfigured" | "error";

/**
 * SCNet BW1000 HPC / Slurm on the cloud page (`/api/plugins/cloud/scnet/*`): cluster picker, queue
 * capacity (free / total nodes as bars on one baseline), recent jobs with a confirmed 取消, a
 * submit dialog that shows the BW1000 `ppn >= 15` guard where it applies, and a collapsible efile
 * browser. A Hub without these routes renders nothing; unconfigured SCNet is a calm standby card.
 */
export function ScnetHpcPanel({
  user,
  visible,
  manualPaused = false,
}: {
  user: AuthUser | null;
  visible: boolean;
  manualPaused?: boolean;
}) {
  // undefined = first read pending; null = Hub without the SCNet HPC routes.
  const [clusters, setClusters] = useState<HpcClustersResponse | null | undefined>(undefined);
  const [selKey, setSelKey] = useState("");
  const [queues, setQueues] = useState<HpcQueuesResponse | null>(null);
  const [jobs, setJobs] = useState<HpcJobsResponse | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [queuesError, setQueuesError] = useState<string | null>(null);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [cancelTarget, setCancelTarget] = useState<HpcJob | null>(null);
  const [cancelBusy, setCancelBusy] = useState(false);
  const [submitWorkDir, setSubmitWorkDir] = useState<string | null>(null);
  const [efileOpen, setEfileOpen] = useState(false);
  const [efilePath, setEfilePath] = useState<string | null>(null);
  // Race guards: poll, manual refresh, cluster switch and post-action reloads overlap.
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const clustersRef = useRef<HpcClustersResponse | null | undefined>(undefined);
  const selRef = useRef("");

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async (withClusters: boolean): Promise<boolean> => {
    if (!mountedRef.current) return true;
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    setRefreshing(true);
    try {
      let cl = clustersRef.current;
      if (withClusters || cl === undefined) {
        try {
          cl = await api.getScnetHpcClusters();
        } catch (err) {
          if (current()) setStatusError(hpcErrorText(err));
          return false;
        }
        if (!current()) return true;
        clustersRef.current = cl;
        setClusters(cl);
        setStatusError(null);
      }
      if (!cl || !cl.configured) {
        setQueues(null);
        setJobs(null);
        return true;
      }
      const opts = hpcClusterOptions(cl);
      const pick = opts.find((o) => o.key === selRef.current) ?? opts[0];
      if (!pick) {
        setQueues(null);
        setJobs(null);
        return true;
      }
      if (pick.key !== selRef.current) {
        selRef.current = pick.key;
        setSelKey(pick.key);
      }
      const target = { clusterId: pick.clusterId, jobManagerId: pick.jobManagerId || undefined };
      const [q, j] = await Promise.allSettled([api.getScnetHpcQueues(target), api.getScnetHpcJobs({ ...target, limit: JOB_LIMIT })]);
      if (!current()) return true;
      if (q.status === "fulfilled") {
        setQueues(q.value);
        setQueuesError(null);
      } else setQueuesError(hpcErrorText(q.reason));
      if (j.status === "fulfilled") {
        setJobs(j.value);
        setJobsError(null);
      } else setJobsError(hpcErrorText(j.reason));
      return q.status === "fulfilled" && j.status === "fulfilled";
    } finally {
      if (current()) setRefreshing(false);
    }
  }, []);

  const pollHpc = useCallback(async (): Promise<boolean> => {
    const cl = clustersRef.current;
    if (cl === null || (cl && !cl.configured)) return true;
    return load(cl === undefined);
  }, [load]);

  // Shared polling honoring page visibility and manualPaused; stops when absent or unconfigured.
  usePolling(pollHpc, POLL_MS, {
    active: clusters === undefined || Boolean(clusters?.configured),
    visible,
    manualPaused,
    immediate: true,
  });

  const options = useMemo(() => hpcClusterOptions(clusters), [clusters]);
  const selected: HpcClusterOption | undefined = options.find((o) => o.key === selKey) ?? options[0];
  const canWrite = hpcCanWrite(user);

  if (clusters === null) return null;
  const state: PanelState = clusters === undefined ? (statusError ? "error" : "loading") : clusters.configured ? "ready" : "unconfigured";
  const ready = state === "ready";
  const mock = clusters?.mock === true;
  const target = selected ? { clusterId: selected.clusterId, jobManagerId: selected.jobManagerId || undefined } : null;

  const pickCluster = (key: string) => {
    if (key === selRef.current) return;
    selRef.current = key;
    setSelKey(key);
    setQueues(null);
    setJobs(null);
    setEfilePath(null);
    void load(false);
  };

  const openSubmit = (workDir?: string | null) => {
    const home = queues?.username ? `/public/home/${queues.username}` : "";
    setSubmitWorkDir(workDir || efilePath || home || "/");
  };

  const confirmCancel = async () => {
    const job = cancelTarget;
    if (!job || !target) return;
    setCancelBusy(true);
    try {
      await api.cancelScnetHpcJob(job.jobId, target);
      toast.push({ tone: "ok", text: `已取消作业 ${job.name}`, detail: `作业号 ${job.jobId}，Slurm 会结束它的全部进程` });
      if (!mountedRef.current) return;
      setCancelTarget(null);
      await load(false);
    } catch (err) {
      toast.push({ tone: "crit", text: `取消 ${job.name} 失败`, detail: hpcErrorText(err) });
    } finally {
      if (mountedRef.current) setCancelBusy(false);
    }
  };

  const headerTone: DotTone = state === "ready" ? "ok" : state === "error" ? "warn" : "standby";
  const activeJobs = jobs?.jobs.filter((j) => hpcJobActive(hpcJobPhase(j.state))).length ?? 0;

  return (
    <section
      aria-label="SCNet BW1000 HPC / Slurm"
      data-testid="scnet-hpc-panel"
      data-state={state}
      data-mock={mock ? "true" : "false"}
      className="overflow-hidden rounded-xl border border-line bg-surface shadow-card"
    >
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-2 border-b border-line px-4 py-2.5">
        <StatusDot tone={headerTone} />
        <h2 className="shrink-0 text-[13px] font-semibold text-ink">SCNet BW1000 HPC / Slurm</h2>
        {state === "loading" ? (
          <Pill tone="standby" icon={CircleDashed}>
            读取中…
          </Pill>
        ) : state === "ready" ? (
          <Pill tone="ok" icon={CircleCheck}>
            已接入
          </Pill>
        ) : state === "unconfigured" ? (
          <Pill tone="standby" icon={Unplug}>
            未配置，待机
          </Pill>
        ) : (
          <Pill tone="warn" icon={TriangleAlert}>
            读取失败
          </Pill>
        )}
        {mock && (
          <Pill tone="standby" icon={FlaskConical} title="--mock 模式注入的演示数据，不会调用 SCNet 接口">
            模拟数据
          </Pill>
        )}
        <span className="ml-auto flex shrink-0 flex-wrap items-center gap-1.5">
          {ready && canWrite && selected && (
            <Button size="xs" variant="primary" icon={Rocket} onClick={() => openSubmit()} data-testid="scnet-hpc-submit">
              提交 BW1000 作业
            </Button>
          )}
          <Button
            size="xs"
            variant="ghost"
            icon={RefreshCw}
            iconClassName={refreshing ? "opacity-40" : undefined}
            onClick={() => void load(true)}
            disabled={refreshing}
            data-testid="scnet-hpc-refresh"
            title="重新读取集群、队列与作业"
          >
            刷新
          </Button>
        </span>
      </header>

      {statusError && <Note tone="warn">SCNet HPC 状态读取失败：{statusError}</Note>}

      {state === "unconfigured" && <Standby message={clusters?.message ?? null} />}

      {ready && clusters && (
        <>
          {clusters.regionErrors.length > 0 && (
            <Note tone="warn" title={clusters.regionErrors.join("\n")}>
              {clusters.regionErrors.length === 1 ? `区域读取失败：${clusters.regionErrors[0]}` : `${clusters.regionErrors.length} 个区域读取失败：${clusters.regionErrors[0]} 等`}
            </Note>
          )}

          {options.length === 0 ? (
            <Empty>该账号没有已授权的 HPC 集群</Empty>
          ) : (
            <>
              <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-2.5">
                <label className="flex min-w-0 flex-1 items-center gap-2 sm:flex-none">
                  <span className="shrink-0 text-[11.5px] text-ink-3">集群</span>
                  <SelectBox value={selected?.key ?? ""} onChange={pickCluster} ariaLabel="SCNet HPC 集群" testId="scnet-hpc-cluster" className="sm:w-[22rem] sm:flex-none">
                    {options.map((o) => (
                      <option key={o.key} value={o.key}>
                        {o.label}
                      </option>
                    ))}
                  </SelectBox>
                </label>
                {selected && (
                  <Pill tone="neutral" mono title="调度器类型">
                    {selected.schedulerType}
                  </Pill>
                )}
                <span className="ml-auto text-[11px] text-ink-4">队列与作业每 30 秒刷新</span>
              </div>

              <QueueBlock queues={queues} error={queuesError} />
              <JobBlock
                jobs={jobs}
                activeCount={activeJobs}
                error={jobsError}
                canWrite={canWrite}
                busyJobId={cancelBusy ? (cancelTarget?.jobId ?? null) : null}
                onCancel={setCancelTarget}
              />

              <div className="border-t border-line">
                <button
                  type="button"
                  aria-expanded={efileOpen}
                  onClick={() => setEfileOpen((v) => !v)}
                  data-testid="scnet-efile-toggle"
                  className="flex w-full min-w-0 items-center gap-2 px-4 py-2.5 text-left transition-colors duration-150 hover:bg-surface-2/60"
                >
                  <HardDrive className="size-4 shrink-0 text-ink-3" />
                  <span className="shrink-0 text-[12.5px] font-semibold text-ink">efile 共享存储</span>
                  <span className="min-w-0 truncate text-[11px] text-ink-4">
                    {efileOpen && efilePath ? efilePath : "浏览集群共享目录，确认作业的工作目录与输出"}
                  </span>
                  <ChevronDown className={cn("ml-auto size-4 shrink-0 text-ink-3 transition-transform duration-150", efileOpen && "rotate-180")} />
                </button>
                {efileOpen && selected && (
                  <EfileBrowser
                    key={selected.clusterId}
                    clusterId={selected.clusterId}
                    canWrite={canWrite}
                    onPath={setEfilePath}
                    onSubmitHere={(p) => openSubmit(p)}
                  />
                )}
              </div>
            </>
          )}
        </>
      )}

      {ready && target && (
        <SubmitDialog
          open={submitWorkDir !== null}
          workDir={submitWorkDir ?? ""}
          queues={queues?.queues ?? []}
          target={target}
          clusterLabel={selected?.label ?? ""}
          onClose={() => setSubmitWorkDir(null)}
          onDone={() => void load(false)}
        />
      )}

      <ConfirmDialog
        open={cancelTarget !== null}
        title={cancelTarget ? `取消作业 ${cancelTarget.name}？` : ""}
        consequence={
          cancelTarget ? (
            <>
              SCNet 会通过 Slurm 结束作业 <code className="font-mono text-[11.5px] text-ink">{cancelTarget.jobId}</code>
              {cancelTarget.queue ? `（队列 ${cancelTarget.queue}）` : ""}：
              {hpcJobPhase(cancelTarget.state) === "running" ? "运行中的进程立即终止，已消耗的机时不退回。" : "作业移出排队队列。"}
              工作目录里已写出的文件保留。
            </>
          ) : null
        }
        confirmLabel="取消作业"
        busy={cancelBusy}
        onConfirm={() => void confirmCancel()}
        onClose={() => setCancelTarget(null)}
      />
    </section>
  );
}

// ── Pieces ───────────────────────────────────────────────────────────────────

function Note({ tone, title, children }: { tone: "warn" | "crit"; title?: string; children: React.ReactNode }) {
  return (
    <div data-tone={tone} title={title} className="flex min-w-0 items-start gap-1.5 border-b border-line px-4 py-2 text-[11.5px] text-ink-2">
      <TriangleAlert className={cn("mt-px size-3.5 shrink-0", tone === "crit" ? "text-crit" : "text-warn")} />
      <span className="min-w-0 break-words [overflow-wrap:anywhere]">{children}</span>
    </div>
  );
}

function Empty({ children }: { children: React.ReactNode }) {
  return <div className="m-3 rounded-lg border border-dashed border-line-strong py-5 text-center text-[12px] text-ink-4">{children}</div>;
}

function Standby({ message }: { message: string | null }) {
  return (
    <div data-testid="scnet-hpc-standby" className="flex min-w-0 items-start gap-3 px-4 py-3.5">
      <Unplug className="mt-0.5 size-4 shrink-0 text-ink-3" />
      <div className="min-w-0 text-[12px] leading-relaxed text-ink-2">
        <p>未配置 SCNet 访问凭据，HPC 面板静默待机，不会发起任何 SCNet 请求。</p>
        <p className="mt-1 text-[11.5px] text-ink-3">
          在 <code className="font-mono text-ink-2">plugins.yaml</code> 的{" "}
          <code className="font-mono text-ink-2">plugins.providers.scnet</code> 下填写 user / accessKey / secretKey（或设置环境变量
          SCNET_USER / SCNET_AK / SCNET_SK），重启 Hub 后生效。
        </p>
        {message && <p className="mt-1 text-[11px] text-ink-4">{message}</p>}
      </div>
    </div>
  );
}

function SectionHead({ title, count, aside }: { title: string; count?: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 px-4 pb-1.5 pt-3">
      <h3 className="shrink-0 text-[12px] font-semibold text-ink">{title}</h3>
      {count !== undefined && <span className="text-[11.5px] tabular-nums text-ink-3">{count}</span>}
      {aside && <span className="ml-auto min-w-0 text-[11px] text-ink-4">{aside}</span>}
    </div>
  );
}

function SelectBox({
  value,
  onChange,
  ariaLabel,
  testId,
  className,
  children,
}: {
  value: string;
  onChange: (v: string) => void;
  ariaLabel: string;
  testId?: string;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <span className={cn("relative block min-w-0 flex-1", className)}>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-label={ariaLabel}
        data-testid={testId}
        className={cn(INPUT, "cursor-pointer appearance-none truncate pr-8")}
      >
        {children}
      </select>
      <ChevronDown aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-3" />
    </span>
  );
}

// ── Queues: free / total nodes as bars on one baseline ──────────────────────

const QUEUE_GRID = "grid-cols-3 sm:grid-cols-[minmax(7rem,0.9fr)_minmax(10rem,1.7fr)_6.5rem_6.5rem_6.5rem]";

function QueueBlock({ queues, error }: { queues: HpcQueuesResponse | null; error: string | null }) {
  const list = queues?.queues ?? [];
  return (
    <div data-testid="scnet-hpc-queues">
      <SectionHead title="队列" count={queues ? list.length : undefined} aside="空闲节点越多，排队越短" />
      {error && <Note tone="warn">队列读取失败：{error}</Note>}
      {!queues && !error ? (
        <Empty>正在读取队列…</Empty>
      ) : list.length === 0 && !error ? (
        <Empty>该集群没有可用队列</Empty>
      ) : list.length > 0 ? (
        <div className="mx-3 mb-1 overflow-hidden rounded-lg ring-1 ring-inset ring-line">
          <div className={cn("hidden gap-x-3 bg-surface-2/60 px-3 py-1.5 text-[10.5px] text-ink-4 sm:grid", QUEUE_GRID)}>
            <span>队列</span>
            <span>空闲节点 / 总节点</span>
            <span className="text-right">CPU 核 / 节点</span>
            <span className="text-right">DCU / 节点</span>
            <span className="text-right">最长时限</span>
          </div>
          <ul className="divide-y divide-line">
            {list.map((q) => (
              <QueueRow key={q.name} q={q} />
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

const LOAD_FILL = { free: "bg-ok/60", tight: "bg-warn/70", full: "bg-crit/60", unknown: "bg-transparent" } as const;

const QueueRow = memo(function QueueRow({ q }: { q: HpcQueue }) {
  const ratio = queueFreeRatio(q);
  const load = queueLoad(q);
  const guarded = isBw1000Target(q.name, q.maxDcu ?? 0);
  return (
    <li data-testid="scnet-hpc-queue" data-queue={q.name} data-load={load} className={cn("grid items-center gap-x-3 gap-y-1.5 px-3 py-2", QUEUE_GRID)}>
      <div className="col-span-3 flex min-w-0 items-center gap-1.5 sm:col-span-1">
        <span className="min-w-0 truncate font-mono text-[12px] font-medium text-ink" title={q.name}>
          {q.name}
        </span>
        {guarded && (
          <span
            className="inline-flex h-[18px] shrink-0 items-center rounded px-1 text-[10px] text-ink-3 ring-1 ring-inset ring-line"
            title={`BW1000 / DCU 队列：每节点至少 ${BW1000_MIN_PPN} 核，防止 cgroup 内存 OOM`}
          >
            ≥{BW1000_MIN_PPN} 核
          </span>
        )}
      </div>
      <div className="col-span-3 flex min-w-0 items-center gap-2 sm:col-span-1">
        <span className="relative h-2 min-w-0 flex-1 overflow-hidden rounded-full bg-surface-2 ring-1 ring-inset ring-line" aria-hidden="true">
          <span
            className={cn("absolute inset-0 origin-left rounded-full transition-transform duration-300", LOAD_FILL[load])}
            style={{ transform: `scaleX(${ratio ?? 0})` }}
          />
        </span>
        <span className="shrink-0 text-[11.5px] tabular-nums text-ink-2">
          {ratio === null ? (
            <span className="text-ink-4">未上报</span>
          ) : (
            <>
              <span className={cn("font-semibold", load === "full" ? "text-crit" : load === "tight" ? "text-warn" : "text-ink")}>{q.freeNodes}</span>
              <span className="text-ink-4"> / {q.totalNodes}</span>
              {load === "full" && <span className="ml-1 text-crit">已满</span>}
            </>
          )}
        </span>
      </div>
      <Cell label="CPU 核 / 节点">{q.maxCpus ?? "—"}</Cell>
      <Cell label="DCU / 节点">{q.maxDcu === null ? "—" : q.maxDcu === 0 ? <span className="text-ink-4">0（纯 CPU）</span> : q.maxDcu}</Cell>
      <Cell label="最长时限">{q.maxWallTime ?? "—"}</Cell>
    </li>
  );
});

function Cell({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0 sm:text-right">
      <div className="text-[10px] text-ink-4 sm:hidden">{label}</div>
      <div className="truncate text-[12px] tabular-nums text-ink-2">{children}</div>
    </div>
  );
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

const JOB_GRID = "grid-cols-[minmax(0,1fr)_auto] lg:grid-cols-[minmax(11rem,1.3fr)_6rem_minmax(12rem,1.3fr)_8rem_5.5rem]";

function JobBlock({
  jobs,
  activeCount,
  error,
  canWrite,
  busyJobId,
  onCancel,
}: {
  jobs: HpcJobsResponse | null;
  activeCount: number;
  error: string | null;
  canWrite: boolean;
  busyJobId: string | null;
  onCancel: (job: HpcJob) => void;
}) {
  const list = jobs?.jobs ?? [];
  return (
    <div data-testid="scnet-hpc-jobs" className="pb-3">
      <SectionHead
        title="作业"
        count={jobs ? `${activeCount} 个进行中 / 共 ${jobs.total}` : undefined}
        aside={canWrite ? `最近 ${JOB_LIMIT} 条，取消需二次确认` : `最近 ${JOB_LIMIT} 条，只读`}
      />
      {error && <Note tone="warn">作业读取失败：{error}</Note>}
      {!jobs && !error ? (
        <Empty>正在读取作业…</Empty>
      ) : list.length === 0 && !error ? (
        <Empty>该集群暂无作业</Empty>
      ) : list.length > 0 ? (
        <ul className="mx-3 divide-y divide-line overflow-hidden rounded-lg ring-1 ring-inset ring-line">
          {list.map((j) => (
            <JobRow key={j.jobId} job={j} canWrite={canWrite} busy={busyJobId === j.jobId} onCancel={onCancel} />
          ))}
        </ul>
      ) : null}
    </div>
  );
}

const JobRow = memo(function JobRow({
  job,
  canWrite,
  busy,
  onCancel,
}: {
  job: HpcJob;
  canWrite: boolean;
  busy: boolean;
  onCancel: (job: HpcJob) => void;
}) {
  const phase = hpcJobPhase(job.state);
  const meta = PHASE_META[phase];
  const PhaseIcon = meta.icon;
  const active = hpcJobActive(phase);
  const time = hpcJobTimeText(job, phase);
  return (
    <li
      data-testid="scnet-hpc-job"
      data-job-id={job.jobId}
      data-phase={phase}
      className={cn("grid items-center gap-x-3 gap-y-1 px-3 py-2.5", JOB_GRID, !active && "bg-surface-2/30")}
    >
      <div className="min-w-0">
        <div className="truncate text-[12.5px] font-semibold text-ink" title={job.workDir ? `${job.name}\n工作目录 ${job.workDir}` : job.name}>
          {job.name}
        </div>
        <div className="truncate font-mono text-[10.5px] text-ink-4">{job.jobId}</div>
      </div>
      <div className={cn("flex items-center gap-1.5 justify-self-end text-[12px] lg:justify-self-start", meta.text)} title={job.state || undefined}>
        <PhaseIcon className="size-3.5 shrink-0" />
        <span className="whitespace-nowrap">{HPC_PHASE_LABEL[phase]}</span>
      </div>
      <div className="col-span-2 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[11.5px] lg:col-span-1">
        {job.queue && <span className="font-mono text-ink-2">{job.queue}</span>}
        <span className="tabular-nums text-ink-3">{hpcResourceText(job)}</span>
      </div>
      <div className="min-w-0 truncate text-[11px] tabular-nums text-ink-3">{time}</div>
      <div className="flex justify-end">
        {active && canWrite ? (
          <Button
            size="xs"
            variant="ghost"
            icon={Ban}
            iconClassName={busy ? "opacity-40" : undefined}
            disabled={busy}
            onClick={() => onCancel(job)}
            data-testid="scnet-hpc-cancel"
            className="ring-1 ring-inset ring-line"
            title="取消该作业（需二次确认）"
          >
            {busy ? "取消中…" : "取消"}
          </Button>
        ) : null}
      </div>
    </li>
  );
});

// ── efile shared storage ─────────────────────────────────────────────────────

const EFILE_LIMIT = 200;

function EfileBrowser({
  clusterId,
  canWrite,
  onPath,
  onSubmitHere,
}: {
  clusterId: string;
  canWrite: boolean;
  onPath: (path: string) => void;
  onSubmitHere: (path: string) => void;
}) {
  const [listing, setListing] = useState<EfileListing | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [draftTouched, setDraftTouched] = useState(false);
  const [creating, setCreating] = useState(false);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const open = useCallback(
    async (path: string | null) => {
      const seq = ++seqRef.current;
      const current = () => mountedRef.current && seq === seqRef.current;
      setLoading(true);
      try {
        const res = await api.getScnetEfileList({ clusterId, path, limit: EFILE_LIMIT });
        if (!current()) return;
        setListing(res);
        setError(null);
        onPath(res.path);
      } catch (err) {
        if (current()) setError(hpcErrorText(err));
      } finally {
        if (current()) setLoading(false);
      }
    },
    [clusterId, onPath]
  );

  useEffect(() => {
    // No path: the Hub opens the account's home directory.
    void open(null);
  }, [open]);

  const path = listing?.path ?? null;
  const parent = path ? efileParent(path) : null;
  const nameError = folderNameError(draft);

  const mkdir = async (e: React.FormEvent) => {
    e.preventDefault();
    setDraftTouched(true);
    if (!path || nameError || creating) return;
    const target = efileJoin(path, draft.trim());
    if (!cleanEfilePath(target)) return;
    setCreating(true);
    try {
      const res = await api.scnetEfileMkdir({ clusterId, path: target });
      toast.push({ tone: "ok", text: `已新建文件夹 ${draft.trim()}`, detail: res.path });
      if (!mountedRef.current) return;
      setDraft("");
      setDraftTouched(false);
      await open(path);
    } catch (err) {
      toast.push({ tone: "crit", text: "新建文件夹失败", detail: hpcErrorText(err) });
    } finally {
      if (mountedRef.current) setCreating(false);
    }
  };

  return (
    <div data-testid="scnet-efile" data-path={path ?? ""} className="border-t border-line px-4 pb-3 pt-2.5">
      <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-2">
        <Button
          size="icon-sm"
          variant="ghost"
          icon={CornerLeftUp}
          disabled={!parent || loading}
          onClick={() => parent && void open(parent)}
          aria-label="上一级文件夹"
          title="上一级文件夹"
          className="ring-1 ring-inset ring-line"
        />
        <nav aria-label="efile 路径" data-testid="scnet-efile-path" className="flex min-w-0 flex-1 flex-wrap items-center gap-0.5 font-mono text-[11.5px]">
          {(path ? efileCrumbs(path) : []).map((c, i, all) => (
            <React.Fragment key={c.path}>
              {i > 1 && <span className="text-ink-4">/</span>}
              {i === all.length - 1 ? (
                <span className="rounded px-1 py-0.5 font-medium text-ink" aria-current="page">
                  {c.label}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={() => void open(c.path)}
                  className="rounded px-1 py-0.5 text-ink-3 transition-colors duration-150 hover:bg-surface-2 hover:text-ink"
                >
                  {c.label}
                </button>
              )}
            </React.Fragment>
          ))}
          {!path && <span className="text-ink-4">{loading ? "读取中…" : "—"}</span>}
        </nav>
        <Button
          size="xs"
          variant="ghost"
          icon={RefreshCw}
          iconClassName={loading ? "opacity-40" : undefined}
          disabled={loading}
          onClick={() => void open(path)}
          title="重新读取当前文件夹"
        >
          刷新
        </Button>
      </div>

      {canWrite && path && (
        <div className="mt-2 flex min-w-0 flex-wrap items-start gap-2">
          <form onSubmit={(e) => void mkdir(e)} className="flex min-w-0 flex-1 items-start gap-2">
            <label className="min-w-0 flex-1">
              <span className="sr-only">新文件夹名</span>
              <input
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder="新文件夹名，建在当前目录下"
                spellCheck={false}
                autoComplete="off"
                data-testid="scnet-efile-mkdir-input"
                className={cn(INPUT, "h-8 font-mono")}
              />
              {draftTouched && nameError && <span className="mt-1 block text-[11px] text-crit">{nameError}</span>}
            </label>
            <Button type="submit" size="sm" variant="secondary" icon={FolderPlus} disabled={creating} data-testid="scnet-efile-mkdir">
              {creating ? "新建中…" : "新建文件夹"}
            </Button>
          </form>
          <Button size="sm" variant="ghost" icon={Rocket} onClick={() => onSubmitHere(path)} className="ring-1 ring-inset ring-line" data-testid="scnet-efile-submit-here">
            在此目录提交作业
          </Button>
        </div>
      )}

      {error && (
        <p className="mt-2 flex items-start gap-1.5 text-[11.5px] text-ink-2">
          <TriangleAlert className="mt-px size-3.5 shrink-0 text-warn" />
          <span className="min-w-0 break-words [overflow-wrap:anywhere]">efile 读取失败：{error}</span>
        </p>
      )}

      {listing && (
        <>
          {listing.entries.length === 0 ? (
            <div className="mt-2 rounded-lg border border-dashed border-line-strong py-4 text-center text-[12px] text-ink-4">空文件夹</div>
          ) : (
            <ul className="mt-2 max-h-72 divide-y divide-line overflow-y-auto rounded-lg ring-1 ring-inset ring-line" aria-busy={loading || undefined}>
              {listing.entries.map((e) => (
                <li key={e.path} data-testid="scnet-efile-entry" data-name={e.name} data-dir={e.isDir ? "true" : "false"}>
                  {e.isDir ? (
                    <button
                      type="button"
                      onClick={() => void open(e.path)}
                      className="flex w-full min-w-0 items-center gap-2 px-3 py-1.5 text-left transition-colors duration-150 hover:bg-surface-2/70"
                      title={`打开 ${e.path}`}
                    >
                      <Folder className="size-3.5 shrink-0 text-accent" />
                      <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink">{e.name}</span>
                      <span className="shrink-0 text-[11px] tabular-nums text-ink-4">{e.lastModifiedTime ?? ""}</span>
                    </button>
                  ) : (
                    <div className="flex min-w-0 items-center gap-2 px-3 py-1.5" title={e.path}>
                      <File className="size-3.5 shrink-0 text-ink-4" />
                      <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink-2">{e.name}</span>
                      <span className="shrink-0 text-[11px] tabular-nums text-ink-3">{formatBytes(e.size)}</span>
                      <span className="hidden shrink-0 text-[11px] tabular-nums text-ink-4 sm:inline">{e.lastModifiedTime ?? ""}</span>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
          {listing.total > listing.entries.length && (
            <p className="mt-1.5 text-[11px] text-ink-4">
              共 {listing.total} 项，显示前 {listing.entries.length} 项
            </p>
          )}
        </>
      )}
    </div>
  );
}

// ── Submit dialog ────────────────────────────────────────────────────────────

function Field({
  label,
  hint,
  error,
  className,
  children,
}: {
  label: string;
  hint?: React.ReactNode;
  error?: string;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <label className={cn("block min-w-0", className)}>
      <span className="mb-1 block text-[11.5px] font-medium text-ink-2">{label}</span>
      {children}
      {error ? (
        <span className="mt-1 block text-[11px] leading-snug text-crit">{error}</span>
      ) : hint ? (
        <span className="mt-1 block text-[11px] leading-snug text-ink-3">{hint}</span>
      ) : null}
    </label>
  );
}

function SubmitDialog({
  open,
  workDir,
  queues,
  target,
  clusterLabel,
  onClose,
  onDone,
}: {
  open: boolean;
  workDir: string;
  queues: HpcQueue[];
  target: { clusterId: string; jobManagerId?: string };
  clusterLabel: string;
  onClose: () => void;
  onDone: () => void;
}) {
  const firstQueue = queues[0]?.name ?? "";
  const [form, setForm] = useState<HpcSubmitForm>(() => defaultHpcSubmitForm(firstQueue, workDir));
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  // Defaults are read only when the dialog opens: a poll refreshing `queues` must not wipe a half-typed form.
  const initRef = useRef({ firstQueue, workDir });
  initRef.current = { firstQueue, workDir };

  useEffect(() => {
    if (!open) return;
    setForm(defaultHpcSubmitForm(initRef.current.firstQueue, initRef.current.workDir));
    setTouched(false);
    setBusy(false);
    setSubmitError(null);
  }, [open]);

  // Queues that arrive after the dialog opened fill a still-empty queue choice, nothing else.
  useEffect(() => {
    if (open && firstQueue) setForm((f) => (f.queue ? f : { ...f, queue: firstQueue }));
  }, [open, firstQueue]);

  const errors = validateHpcSubmit(form);
  const valid = Object.keys(errors).length === 0;
  const guard = hpcGuardOf(form);
  const set = (patch: Partial<HpcSubmitForm>) => setForm((f) => ({ ...f, ...patch }));
  const err = (k: keyof HpcSubmitForm) => (touched ? errors[k] : undefined);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setTouched(true);
    if (!valid || busy) return;
    setBusy(true);
    setSubmitError(null);
    try {
      const res = await api.submitScnetHpcJob(buildHpcSubmit(form, target));
      toast.push({
        tone: "ok",
        text: `已提交 ${res.jobName}`,
        detail: `${res.jobId ? `作业号 ${res.jobId}，` : ""}队列 ${res.queue}${res.ppn !== null ? `，每节点 ${res.ppn} 核` : ""}`,
      });
      onDone();
      onClose();
    } catch (error) {
      setSubmitError(hpcErrorText(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} className="max-w-[600px]" testId="scnet-hpc-submit-dialog">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <DialogTitle className="text-[15px] font-semibold tracking-[-0.01em] text-ink">提交 BW1000 HPC 作业</DialogTitle>
          <p className="mt-1 truncate text-[12px] leading-relaxed text-ink-3" title={clusterLabel}>
            {clusterLabel}
          </p>
        </div>
        <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} disabled={busy} aria-label="关闭（Esc）" />
      </div>
      <form onSubmit={(e) => void submit(e)} className="mt-4 space-y-3">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="队列" error={err("queue")}>
            {queues.length ? (
              <SelectBox value={form.queue} onChange={(queue) => set({ queue })} ariaLabel="队列" testId="scnet-hpc-field-queue">
                {queues.map((q) => (
                  <option key={q.name} value={q.name}>
                    {q.freeNodes !== null && q.totalNodes !== null ? `${q.name}（空闲 ${q.freeNodes} / ${q.totalNodes}）` : q.name}
                  </option>
                ))}
              </SelectBox>
            ) : (
              <input
                value={form.queue}
                onChange={(e) => set({ queue: e.target.value })}
                placeholder="队列名"
                spellCheck={false}
                autoComplete="off"
                data-testid="scnet-hpc-field-queue"
                className={cn(INPUT, "font-mono")}
              />
            )}
          </Field>
          <Field label="作业名" error={err("jobName")}>
            <input
              value={form.jobName}
              onChange={(e) => set({ jobName: e.target.value })}
              spellCheck={false}
              autoComplete="off"
              data-testid="scnet-hpc-field-name"
              className={cn(INPUT, "font-mono")}
            />
          </Field>
        </div>
        <Field label="命令" error={err("cmd")} hint="在工作目录下执行；标准输出与错误写到 作业名.out / 作业名.err">
          <textarea
            value={form.cmd}
            onChange={(e) => set({ cmd: e.target.value })}
            rows={3}
            spellCheck={false}
            autoComplete="off"
            placeholder="bash run.sh"
            data-testid="scnet-hpc-field-cmd"
            className={cn(INPUT, "h-auto min-h-[4.5rem] resize-y py-2 font-mono leading-relaxed")}
          />
        </Field>
        <Field label="工作目录（efile 绝对路径）" error={err("workDir")}>
          <input
            value={form.workDir}
            onChange={(e) => set({ workDir: e.target.value })}
            spellCheck={false}
            autoComplete="off"
            data-testid="scnet-hpc-field-workdir"
            className={cn(INPUT, "font-mono")}
          />
        </Field>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Field label="节点数" error={err("nnodes")}>
            <input
              value={form.nnodes}
              onChange={(e) => set({ nnodes: e.target.value })}
              inputMode="numeric"
              data-testid="scnet-hpc-field-nnodes"
              className={cn(INPUT, "tabular-nums")}
            />
          </Field>
          <Field label="每节点核数" error={err("ppn")}>
            <input
              value={form.ppn}
              onChange={(e) => set({ ppn: e.target.value, allowLowPpn: false })}
              inputMode="numeric"
              data-testid="scnet-hpc-field-ppn"
              className={cn(INPUT, "tabular-nums", guard.low && "border-warn/70")}
            />
          </Field>
          <Field label="DCU 数" error={err("dcu")}>
            <input
              value={form.dcu}
              onChange={(e) => set({ dcu: e.target.value, allowLowPpn: false })}
              inputMode="numeric"
              data-testid="scnet-hpc-field-dcu"
              className={cn(INPUT, "tabular-nums")}
            />
          </Field>
          <Field label="时限" error={err("wallTime")}>
            <input
              value={form.wallTime}
              onChange={(e) => set({ wallTime: e.target.value })}
              spellCheck={false}
              autoComplete="off"
              placeholder="02:00:00"
              data-testid="scnet-hpc-field-walltime"
              className={cn(INPUT, "font-mono tabular-nums")}
            />
          </Field>
        </div>

        <GuardNote
          target={guard.target}
          low={guard.low}
          ppn={guard.ppn}
          allowLowPpn={form.allowLowPpn}
          onAllowLowPpn={(allowLowPpn) => set({ allowLowPpn })}
        />

        {submitError && (
          <div
            data-testid="scnet-hpc-submit-error"
            className="flex items-start gap-1.5 rounded-lg bg-crit/[0.05] px-2.5 py-2 text-[11.5px] leading-snug text-ink-2 ring-1 ring-inset ring-crit/25"
          >
            <TriangleAlert className="mt-px size-3.5 shrink-0 text-crit" />
            <span className="min-w-0 break-words [overflow-wrap:anywhere]">{submitError}</span>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          <span className="mr-auto text-[11px] text-ink-3">提交后进入 SCNet 排队，作业列表立即刷新</span>
          <Button variant="ghost" size="md" onClick={onClose} disabled={busy}>
            取消
          </Button>
          <Button type="submit" variant="primary" size="md" icon={Rocket} disabled={busy || (touched && !valid)} data-testid="scnet-hpc-submit-confirm">
            {busy ? "提交中…" : "提交作业"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

/** The BW1000 `ppn >= 15` rule, shown where it applies: on the submit form, next to the core count. */
function GuardNote({
  target,
  low,
  ppn,
  allowLowPpn,
  onAllowLowPpn,
}: {
  target: boolean;
  low: boolean;
  ppn: number | null;
  allowLowPpn: boolean;
  onAllowLowPpn: (v: boolean) => void;
}) {
  if (!target) {
    return (
      <p data-testid="scnet-hpc-guard" data-target="false" data-low="false" className="text-[11px] leading-snug text-ink-3">
        未申请 DCU 且不是 BW1000 队列：不受每节点 {BW1000_MIN_PPN} 核下限约束。
      </p>
    );
  }
  return (
    <div
      data-testid="scnet-hpc-guard"
      data-target="true"
      data-low={low ? "true" : "false"}
      data-tone={low ? "warn" : undefined}
      className={cn(
        "rounded-lg px-2.5 py-2 text-[11.5px] leading-snug text-ink-2 ring-1 ring-inset",
        low ? "bg-warn/[0.06] ring-warn/30" : "bg-surface-2/60 ring-line"
      )}
    >
      <div className="flex items-start gap-1.5">
        {low ? <TriangleAlert className="mt-px size-3.5 shrink-0 text-warn" /> : <ShieldCheck className="mt-px size-3.5 shrink-0 text-ok" />}
        <span className="min-w-0">
          {low ? (
            <>
              每节点 <b className="font-medium text-ink">{ppn} 核</b>低于 BW1000 下限 {BW1000_MIN_PPN} 核：Hub 会拒绝提交（BW1000_LOW_PPN），
              强行运行也大概率因 cgroup 内存不足 OOM。
            </>
          ) : (
            <>
              BW1000 / DCU 作业每节点至少 <b className="font-medium text-ink">{BW1000_MIN_PPN} 核</b>：SCNet 按核数分配 cgroup 内存，4 核的内存上限装不下
              DCU 进程，会 OOM。
            </>
          )}
        </span>
      </div>
      {low && (
        <label className="mt-1.5 flex items-start gap-2 pl-5 text-[11.5px] text-ink-2">
          <input
            type="checkbox"
            checked={allowLowPpn}
            onChange={(e) => onAllowLowPpn(e.target.checked)}
            data-testid="scnet-hpc-allow-low"
            className="mt-0.5 size-3.5 accent-[var(--color-accent)]"
          />
          <span>仍按 {ppn} 核提交（allowLowPpn，自行承担 OOM 风险）</span>
        </label>
      )}
    </div>
  );
}
