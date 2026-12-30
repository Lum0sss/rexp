import React, { memo, useCallback, useMemo, useState } from "react";
import {
  Box,
  CircleCheck,
  CircleSlash,
  CircleX,
  FileText,
  Hourglass,
  LoaderCircle,
  Play,
  Server,
  TriangleAlert,
  Unplug,
  X,
} from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { Button } from "../../components/ui/Button";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { gpuTypeLabel } from "../../lib/fleet";
import { formatDuration, serverNow } from "../../lib/format";
import { useCoarseClock } from "../../lib/use-clock";
import { cn } from "../../lib/utils";
import type { NodeSnapshot, PreemptionClusterStatus, SlurmJob } from "../../types";
import { BorrowLane } from "./BorrowLane";
import { containerTitle, jobContainer, shortImageName } from "./container-model";
import { shouldShowBorrowLane } from "./preemption-model";
import {
  buildGpuMappers,
  cleanReason,
  gpuMappingSignature,
  isInteractiveJob,
  jobFailed,
  jobGpuLive,
  jobGpuLiveTitle,
  jobGpuPlacement,
  jobInteractiveSession,
  jobProject,
  laneOf,
  metricText,
  splitLanes,
  type GpuPlacement,
  type Lane,
  type SlurmToPhysical,
} from "./job-lanes";
import { InteractiveConnect, JobLogsDialog } from "./JobLogsDialog";

const STATE_META: Record<string, { label: string; icon: React.ComponentType<{ className?: string }>; tone: string }> = {
  running: { label: "运行中", icon: Play, tone: "text-ok" },
  preparing: { label: "准备中", icon: LoaderCircle, tone: "text-ink-2" },
  verifying: { label: "校验中", icon: LoaderCircle, tone: "text-ink-2" },
  cancelling: { label: "取消中", icon: CircleSlash, tone: "text-warn" },
  recovering: { label: "恢复中", icon: Unplug, tone: "text-warn" },
  queued: { label: "排队中", icon: Hourglass, tone: "text-ink-3" },
  completed: { label: "已完成", icon: CircleCheck, tone: "text-ok" },
  cancelled: { label: "已取消", icon: CircleSlash, tone: "text-ink-3" },
  failed: { label: "失败", icon: CircleX, tone: "text-crit" },
  orphaned: { label: "失联", icon: Unplug, tone: "text-warn" },
};

function stateMeta(state: string) {
  return STATE_META[String(state ?? "").toLowerCase()] ?? { label: state || "未知", icon: Hourglass, tone: "text-ink-3" };
}

const LANES: Array<{ id: Lane; title: string; hint: string }> = [
  { id: "running", title: "运行中", hint: "占用 GPU 的作业" },
  { id: "queued", title: "排队中", hint: "等待资源或依赖" },
  { id: "ended", title: "已结束", hint: "最近的历史作业" },
];

const ENDED_PREVIEW = 6;

interface JobBoardProps {
  active: SlurmJob[];
  history: SlurmJob[];
  nodes: NodeSnapshot[];
  /** Any non-viewer may cancel (the hub's `_require_writer`). */
  canWrite: boolean;
  /** `snapshot.ts − Date.now()`: Slurm times are hub-clock seconds. */
  clockOffsetMs?: number;
  /** Event-driven GPU borrowing; the borrow lane shows when enabled or borrow jobs exist (older Hub: absent). */
  preemption?: PreemptionClusterStatus | null;
  onChanged: () => void;
}

/** Kanban lanes for the queue — state is the column; each card carries allocation, progress and time. */
export function JobBoard({ active, history, nodes, canWrite, clockOffsetMs, preemption = null, onChanged }: JobBoardProps) {
  const browserNow = useCoarseClock(30_000);
  const nowSec = serverNow(clockOffsetMs, browserNow) / 1000;
  const [showAllEnded, setShowAllEnded] = useState(false);
  // Dialogs hold a job *id* (plus the last copy for the exit animation) and always render the live
  // record: a queued job that starts while its cancel dialog is open must switch to the running warning.
  const [cancelSnap, setCancelSnap] = useState<SlurmJob | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [logsSnap, setLogsSnap] = useState<SlurmJob | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);

  const lanes = useMemo(() => splitLanes(active, history), [active, history]);
  const byId = useMemo(() => {
    const m = new Map<string, SlurmJob>();
    for (const j of history) m.set(j.jobId, j);
    for (const j of active) m.set(j.jobId, j);
    return m;
  }, [active, history]);
  const activeIds = useMemo(() => new Set(active.map((j) => j.jobId)), [active]);

  // Slurm GRES index → physical index per node (a fault-masked card shifts the numbering). Rebuilt
  // only when a mapping changes, so SSE ticks never re-render every memoised card.
  const mapSig = gpuMappingSignature(nodes);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by the mapping fingerprint on purpose
  const mappers = useMemo(() => buildGpuMappers(nodes), [mapSig]);

  const cancelTarget = cancelSnap ? (byId.get(cancelSnap.jobId) ?? cancelSnap) : null;
  const cancelGone = cancelSnap !== null && !activeIds.has(cancelSnap.jobId);
  const cancelQueued = cancelTarget !== null && laneOf(cancelTarget.state, true) === "queued";
  const logsJob = logsSnap ? (byId.get(logsSnap.jobId) ?? logsSnap) : null;
  const logsPlacement = useMemo(() => (logsJob ? jobGpuPlacement(logsJob, mappers) : []), [logsJob, mappers]);

  const openCancel = useCallback((job: SlurmJob) => setCancelSnap(job), []);
  const openLogs = useCallback((job: SlurmJob) => {
    setLogsSnap(job);
    setLogsOpen(true);
  }, []);

  const confirmCancel = async () => {
    const job = cancelTarget;
    if (!job || cancelGone) return;
    setCancelling(true);
    try {
      const res = await api.cancelJob(job.jobId);
      if (res.ok === false) throw new Error(res.message || "取消失败");
      toast.push({ tone: "ok", text: `已取消作业 #${job.jobId} ${job.name}`, detail: "占用的 GPU 已释放回调度池" });
      setCancelSnap(null);
      onChanged();
    } catch (err) {
      toast.push({ tone: "crit", text: `取消作业 #${job.jobId} 失败`, detail: errorText(err) });
    } finally {
      setCancelling(false);
    }
  };

  return (
    <section aria-label="作业队列" data-testid="job-board" className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-[13px] font-semibold text-ink">作业队列</h2>
        <span className="min-w-0 text-[11px] text-ink-4">
          每 6 秒刷新；进度由作业自报：
          <code className="font-mono text-[10.5px]">scontrol update JobId=$SLURM_JOB_ID Extra=…</code> 或{" "}
          <code className="font-mono text-[10.5px]">POST /api/plugins/jobs/&lt;id&gt;/report</code>
        </span>
      </div>
      {preemption && shouldShowBorrowLane(preemption) && (
        <BorrowLane status={preemption} canWrite={canWrite} nowMs={nowSec * 1000} onChanged={onChanged} />
      )}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {LANES.map((lane) => {
          const jobs = lane.id === "ended" && !showAllEnded ? lanes.ended.slice(0, ENDED_PREVIEW) : lanes[lane.id];
          return (
            <div key={lane.id} data-lane={lane.id} className="flex min-w-0 flex-col rounded-xl border border-line bg-surface-2/50">
              <header className="flex items-center gap-2 border-b border-line px-3 py-2">
                <span className="text-[12.5px] font-semibold text-ink">{lane.title}</span>
                <span className="text-[11.5px] tabular-nums text-ink-3">{lanes[lane.id].length}</span>
                <span className="ml-auto text-[11px] text-ink-4">{lane.hint}</span>
              </header>
              <div className="flex flex-col gap-2 p-2">
                {jobs.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-line-strong px-3 py-6 text-center text-[11.5px] text-ink-4">
                    {lane.id === "running" ? "没有运行中的作业" : lane.id === "queued" ? "队列为空，提交即开始" : "暂无历史作业"}
                  </div>
                ) : (
                  jobs.map((j) => (
                    <JobCard
                      key={j.jobId}
                      job={j}
                      lane={lane.id}
                      nowSec={nowSec}
                      mappers={mappers}
                      canCancel={canWrite && lane.id !== "ended" && j.state !== "cancelling" && activeIds.has(j.jobId)}
                      onCancel={openCancel}
                      onLogs={openLogs}
                    />
                  ))
                )}
                {lane.id === "ended" && lanes.ended.length > ENDED_PREVIEW && (
                  <button
                    type="button"
                    onClick={() => setShowAllEnded((v) => !v)}
                    className="rounded-md py-1.5 text-[11.5px] text-ink-3 hover:bg-surface-3 hover:text-ink"
                  >
                    {showAllEnded ? "收起" : `显示全部 ${lanes.ended.length} 个`}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <ConfirmDialog
        open={cancelSnap !== null}
        title={cancelTarget ? `取消作业 #${cancelTarget.jobId} ${cancelTarget.name}？` : ""}
        consequence={
          !cancelTarget ? null : cancelGone ? (
            <>该作业已不在队列中（{stateMeta(cancelTarget.state).label}），无需再取消。</>
          ) : cancelQueued ? (
            <>作业将从队列移除，不会开始运行。</>
          ) : (
            <>
              scancel 会立即终止 <b className="font-medium text-ink">{cancelTarget.user}</b> 的作业
              {cancelTarget.gpuCount ? `，释放 ${cancelTarget.gpuCount} 张 GPU` : ""}；未保存的训练进度会丢失。
            </>
          )
        }
        confirmLabel="取消作业"
        requireText={cancelTarget && !cancelQueued && !cancelGone ? cancelTarget.jobId : undefined}
        confirmDisabled={cancelGone}
        busy={cancelling}
        onConfirm={() => void confirmCancel()}
        onClose={() => setCancelSnap(null)}
      />

      <JobLogsDialog
        job={logsJob}
        open={logsOpen}
        placement={logsPlacement}
        stateLabel={logsJob ? stateMeta(logsJob.state).label : ""}
        onClose={() => setLogsOpen(false)}
      />
    </section>
  );
}

function fmtSec(sec: number): string {
  return formatDuration(Math.max(0, sec) * 1000);
}

function clock(unixSec: number): string {
  if (!Number.isFinite(unixSec) || unixSec <= 0) return "-";
  const d = new Date(unixSec * 1000);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function placementTitle(p: GpuPlacement): string {
  const where = p.node ? `${p.node}：` : "";
  return p.remapped ? `${where}Slurm 序号 ${p.slurm.join(",")} → 物理序号 ${p.physical.join(",")}` : `${where}物理 GPU 序号`;
}

const JobCard = memo(function JobCard({
  job,
  lane,
  nowSec,
  mappers,
  canCancel,
  onCancel,
  onLogs,
}: {
  job: SlurmJob;
  lane: Lane;
  nowSec: number;
  mappers: Map<string, SlurmToPhysical>;
  canCancel: boolean;
  onCancel: (job: SlurmJob) => void;
  onLogs: (job: SlurmJob) => void;
}) {
  const meta = stateMeta(job.state);
  const Icon = meta.icon;
  const report = job.report ?? null;
  const progress =
    typeof report?.progress === "number" && Number.isFinite(report.progress) ? Math.max(0, Math.min(100, report.progress)) : null;
  const metrics =
    report?.metrics && typeof report.metrics === "object" && !Array.isArray(report.metrics) ? Object.entries(report.metrics).slice(0, 3) : [];
  const placement = jobGpuPlacement(job, mappers);
  const multiNode = placement.length > 1;
  const gpuText = job.gpuCount ? `${job.gpuType ? gpuTypeLabel(job.gpuType) : "GPU"} ×${job.gpuCount}` : "仅 CPU";
  const failed = lane === "ended" && jobFailed(job);
  const reason = cleanReason(job.stateReason);
  const description = cleanReason(job.stateDescription);
  const slurmStates = (job.slurmStates ?? []).filter(Boolean);
  // Resolved against the job itself: a null / pending `interactive` block still finds the placed node.
  const session = lane !== "ended" && isInteractiveJob(job) ? jobInteractiveSession(job) : null;
  const project = jobProject(job);
  const container = jobContainer(job);
  // Plain text that changes only on the 6 s list refresh: no bar, no transition, no animation.
  const gpuLive = lane === "running" ? jobGpuLive(job) : "";

  let timeText: string;
  if (lane === "running") {
    const started = job.startTime ?? null;
    timeText = started ? `已运行 ${fmtSec(nowSec - started)}` : "启动中";
    if (job.timeLimitMin) timeText += `，限时 ${fmtSec(job.timeLimitMin * 60)}`;
  } else if (lane === "queued") {
    timeText = job.submitTime ? `已排队 ${fmtSec(nowSec - job.submitTime)}` : "排队中";
  } else {
    const end = job.endTime ?? null;
    const dur = job.elapsedSec ?? (job.startTime && end ? end - job.startTime : null);
    timeText = `${end ? `${clock(end)} 结束` : "已结束"}${dur !== null && Number.isFinite(dur) ? `，用时 ${fmtSec(dur)}` : ""}${
      job.exitCode !== null && job.exitCode !== undefined ? `，退出码 ${job.exitCode}` : ""
    }`;
  }

  const diagnosis =
    lane === "ended" && (failed || reason || description || (slurmStates.length > 0 && !/^COMPLETED$/i.test(slurmStates.join("+"))))
      ? [slurmStates.join("+"), reason, description].filter(Boolean).join(" / ")
      : "";

  return (
    <article
      data-testid="job-card"
      data-job-id={job.jobId}
      data-state={job.state}
      className={cn(
        "rounded-lg border bg-surface p-2.5 shadow-card",
        job.state === "failed" || failed ? "border-crit/35" : job.state === "orphaned" ? "border-warn/40" : "border-line"
      )}
    >
      <header className="flex min-w-0 items-center gap-1.5">
        <Icon className={cn("size-3.5 shrink-0", meta.tone)} aria-label={meta.label} />
        <span className="min-w-0 truncate text-[12.5px] font-medium text-ink" title={job.command || job.name}>
          {job.name}
        </span>
        <span className="shrink-0 font-mono text-[11px] text-ink-4">#{job.jobId}</span>
        <span className="ml-auto min-w-0 shrink truncate text-[11px] text-ink-3">{job.user}</span>
        {canCancel && (
          <Button
            size="icon-sm"
            variant="ghost"
            icon={X}
            onClick={() => onCancel(job)}
            title={lane === "queued" ? "从队列移除" : "取消作业（scancel）"}
            aria-label={`取消作业 ${job.jobId}`}
            className="-my-1 -mr-1 hover:text-crit"
          />
        )}
      </header>

      <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-ink-3">
        {project && (
          <span
            data-testid="job-project"
            data-project={project}
            title={`项目 ${project}`}
            className="inline-block h-4 min-w-0 max-w-[14ch] truncate rounded bg-accent/10 px-1 text-[10.5px] leading-4 text-accent ring-1 ring-inset ring-accent/25"
          >
            {project}
          </span>
        )}
        {container && (
          <span
            data-testid="job-container"
            data-image={container.image}
            data-writable={container.writable ? "true" : "false"}
            title={containerTitle(container)}
            className="inline-flex h-4 min-w-0 max-w-full items-center gap-1 rounded bg-surface-2 px-1 font-mono text-[10.5px] leading-4 text-ink-2 ring-1 ring-inset ring-line"
          >
            <Box className="size-3 shrink-0 text-ink-4" aria-hidden="true" />
            <span className="min-w-0 max-w-[22ch] truncate">{shortImageName(container.image)}</span>
            {container.writable && <span className="shrink-0 font-sans text-[9.5px] font-semibold text-accent">RW</span>}
          </span>
        )}
        {job.nodes ? (
          <span className="inline-flex min-w-0 max-w-full flex-wrap items-center gap-x-1 text-ink-2">
            <Server className="size-3 shrink-0 text-ink-4" />
            <span className="min-w-0 truncate">{job.nodes}</span>
            {placement.map((p) => (
              <span key={p.node || "_"} className="shrink-0 font-mono text-ink-3" title={placementTitle(p)}>
                {multiNode && p.node ? `${p.node} ` : ""}GPU {p.physical.join(",")}
              </span>
            ))}
          </span>
        ) : lane === "queued" ? (
          <span className="inline-flex min-w-0 items-center gap-1" title={description || reason}>
            <Hourglass className="size-3 shrink-0 text-ink-4" />
            <span className="truncate">
              {reason || "等待中"}
              {description ? `：${description}` : ""}
            </span>
          </span>
        ) : null}
        <span className="shrink-0">{gpuText}</span>
        {gpuLive && (
          <span
            data-testid="job-gpu-live"
            title={jobGpuLiveTitle(job) || undefined}
            className="shrink-0 whitespace-nowrap font-mono text-[10.5px] tabular-nums text-ink-2"
          >
            {gpuLive}
          </span>
        )}
        {job.features && <span className="min-w-0 truncate font-mono text-[10.5px] text-ink-4">{job.features}</span>}
      </div>

      {diagnosis && (
        <div
          data-testid="job-diagnosis"
          title={diagnosis}
          className={cn(
            "mt-1.5 flex min-w-0 items-start gap-1 rounded-md px-1.5 py-1 text-[11px] ring-1 ring-inset",
            failed ? "bg-crit/[0.06] text-ink-2 ring-crit/20" : "bg-surface-2 text-ink-3 ring-line"
          )}
        >
          {failed && <TriangleAlert className="mt-px size-3 shrink-0 text-crit" />}
          <span className="line-clamp-2 min-w-0 break-words">{diagnosis}</span>
        </div>
      )}

      {session && <InteractiveConnect compact session={session} />}

      {progress !== null && (
        <div className="mt-2" title={report?.message ?? undefined}>
          <div className="mb-1 flex items-baseline gap-2 text-[11px]">
            <span className="tabular-nums font-medium text-ink">{Math.round(progress)}%</span>
            {report?.stage && <span className="truncate text-ink-3">{String(report.stage)}</span>}
          </div>
          <MetricBar percent={progress} tone="load" label={`作业 ${job.jobId} 进度`} />
        </div>
      )}
      {metrics.length > 0 && (
        <div className="mt-1.5 flex min-w-0 flex-wrap gap-1">
          {metrics.map(([k, v]) => (
            <span
              key={k}
              title={`${k}: ${metricText(v, 200)}`}
              className="inline-flex h-5 min-w-0 max-w-full items-center gap-1 rounded bg-surface-2 px-1.5 font-mono text-[10.5px] ring-1 ring-inset ring-line"
            >
              <span className="min-w-0 max-w-[12ch] truncate text-ink-4">{k}</span>
              <span className="min-w-0 truncate text-ink-2">{metricText(v)}</span>
            </span>
          ))}
        </div>
      )}

      <footer className="mt-1.5 flex min-w-0 items-center gap-2 text-[10.5px] tabular-nums text-ink-4">
        <span className="min-w-0 truncate">
          <span className={cn(meta.tone, "mr-1.5")}>{meta.label}</span>
          {timeText}
        </span>
        <Button
          size="xs"
          variant="ghost"
          icon={FileText}
          onClick={() => onLogs(job)}
          title="日志 / 详情"
          aria-label={`作业 ${job.jobId} 的日志与详情`}
          data-testid="job-logs-button"
          className="-my-1 -mr-1.5 ml-auto"
        >
          日志
        </Button>
      </footer>
    </article>
  );
});
