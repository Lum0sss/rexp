import React, { memo, useCallback, useMemo, useState } from "react";
import {
  ArrowRightLeft,
  CircleCheck,
  CircleSlash,
  CircleX,
  FileText,
  Hourglass,
  Play,
  Server,
  Snowflake,
  TriangleAlert,
  Undo2,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { formatAgo } from "../../lib/format";
import { cn } from "../../lib/utils";
import type { PreemptionBorrowJob, PreemptionClusterStatus } from "../../types";
import { JobLogsDialog, type JobLogFetcher } from "./JobLogsDialog";
import {
  borrowableGpuCount,
  borrowJobAsSlurmJob,
  borrowPlacement,
  borrowPlacementText,
  borrowStateMeta,
  borrowTimeText,
  canCancelBorrow,
  describeCancelOutcome,
  formatReclaimMs,
  latestReclaimEvent,
  reclaimTriggerLabel,
  sortBorrowJobs,
} from "./preemption-model";

/** Shape + colour per state (the Pill never relies on colour alone). */
const STATE_ICON: Record<string, React.ComponentType<{ className?: string }>> = {
  RUNNING: Play,
  FROZEN: Snowflake,
  QUEUED: Hourglass,
  COMPLETED: CircleCheck,
  CANCELLED: CircleSlash,
  FAILED: CircleX,
};

/** Finished borrow jobs shown before "显示全部". */
const FINISHED_PREVIEW = 3;
/** A borrow job writes one log file: the shared logs dialog hides its stdout / stderr switch. */
const BORROW_STREAMS = ["stdout"] as const;

interface BorrowLaneProps {
  status: PreemptionClusterStatus;
  /** Any non-viewer may cancel (the hub's writer check). */
  canWrite: boolean;
  /** Hub-clock epoch ms (borrow timestamps are hub ms). */
  nowMs: number;
  onChanged: () => void;
}

/**
 * Borrowed-GPU jobs ("无感借卡"): a compact lane beside the Slurm kanban. Each card says where it
 * runs, how often its card was taken back and how fast; cancel is confirmed, logs reuse the shared
 * job logs dialog. Refreshes with the queue poll — no animation, no timers of its own.
 */
export function BorrowLane({ status, canWrite, nowMs, onChanged }: BorrowLaneProps) {
  const [showAll, setShowAll] = useState(false);
  // Dialogs hold a snapshot (for the exit animation) and render the live record by id.
  const [cancelSnap, setCancelSnap] = useState<PreemptionBorrowJob | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [logsSnap, setLogsSnap] = useState<PreemptionBorrowJob | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);

  const jobs = useMemo(() => sortBorrowJobs(status.borrowJobs), [status.borrowJobs]);
  const byId = useMemo(() => new Map(status.borrowJobs.map((j) => [j.borrowId, j] as const)), [status.borrowJobs]);
  const active = jobs.filter((j) => borrowStateMeta(j.state).active);
  const finished = jobs.filter((j) => !borrowStateMeta(j.state).active);
  const shown = showAll ? jobs : [...active, ...finished.slice(0, FINISHED_PREVIEW)];
  const free = borrowableGpuCount(status);
  const lastReclaim = latestReclaimEvent(status);
  const lastReclaimText = lastReclaim ? formatReclaimMs(lastReclaim.durationMs) : null;

  const cancelLive = cancelSnap ? byId.get(cancelSnap.borrowId) : undefined;
  const cancelTarget = cancelLive ?? cancelSnap;
  const cancelGone = cancelSnap !== null && (!cancelLive || !canCancelBorrow(cancelLive));
  const cancelState = cancelTarget ? borrowStateMeta(cancelTarget.state) : null;
  const logsJob = logsSnap ? (byId.get(logsSnap.borrowId) ?? logsSnap) : null;
  const logsFetch: JobLogFetcher | undefined = logsJob
    ? ({ lines }) => api.fetchBorrowLogs(logsJob.borrowId, { lines, node: logsJob.node || null })
    : undefined;

  const openCancel = useCallback((job: PreemptionBorrowJob) => setCancelSnap(job), []);
  const openLogs = useCallback((job: PreemptionBorrowJob) => {
    setLogsSnap(job);
    setLogsOpen(true);
  }, []);

  const confirmCancel = async () => {
    const job = cancelTarget;
    if (!job || cancelGone) return;
    const wasQueued = borrowStateMeta(job.state).state === "QUEUED";
    setCancelling(true);
    try {
      const res = await api.cancelBorrowJob(job.borrowId, { node: job.node || null });
      // The toast reports the state the daemon answered with (it may have finished meanwhile).
      toast.push(describeCancelOutcome(job.name, res, wasQueued));
      setCancelSnap(null);
      onChanged();
    } catch (err) {
      toast.push({ tone: "crit", text: `取消借卡任务 ${job.name} 失败`, detail: errorText(err) });
    } finally {
      setCancelling(false);
    }
  };

  return (
    <section
      aria-label="无感借卡"
      data-testid="borrow-lane"
      className="flex min-w-0 flex-col rounded-xl border border-line bg-surface-2/50"
    >
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 border-b border-line px-3 py-2">
        <ArrowRightLeft className="size-3.5 shrink-0 text-accent" aria-hidden="true" />
        <span className="text-[12.5px] font-semibold text-ink">无感借卡</span>
        <span className="text-[11.5px] tabular-nums text-ink-3">{active.length}</span>
        <span className="hidden text-[11px] text-ink-4 sm:inline">空闲借用 · 原任务要用时冻结归还</span>
        <span data-testid="borrow-free" className="ml-auto shrink-0 text-[11px] tabular-nums text-ink-3">
          {status.enabled ? (
            <>
              空闲可借 <b className={cn("font-semibold", free ? "text-ok" : "text-ink-2")}>{free}</b> 张
            </>
          ) : (
            "借卡未启用"
          )}
        </span>
      </header>

      {lastReclaim && (
        <p
          data-testid="borrow-last-reclaim"
          className="flex min-w-0 items-start gap-1.5 border-b border-line px-3 py-1.5 text-[11px] text-ink-3"
        >
          <Undo2 className="mt-px size-3 shrink-0 text-ink-4" aria-hidden="true" />
          <span className="min-w-0 break-words">
            最近归还 · {borrowPlacementText({ node: lastReclaim.node, gpuIndex: lastReclaim.gpuIndex })}
            {lastReclaimText ? <span className="tabular-nums text-ink-2"> · 用时 {lastReclaimText}</span> : null}
            {reclaimTriggerLabel(lastReclaim.trigger) ? ` · ${reclaimTriggerLabel(lastReclaim.trigger)}` : ""}
            <span className="tabular-nums text-ink-4"> · {formatAgo(nowMs - lastReclaim.ts)}</span>
          </span>
        </p>
      )}

      <div className="grid grid-cols-1 gap-2 p-2 sm:grid-cols-2 xl:grid-cols-3">
        {shown.length === 0 ? (
          <div className="rounded-lg border border-dashed border-line-strong px-3 py-4 text-center text-[11.5px] text-ink-4 sm:col-span-2 xl:col-span-3">
            暂无借卡任务 · 在「发起」中打开「无感借卡」提交单卡命令
          </div>
        ) : (
          shown.map((j) => (
            <BorrowCard
              key={j.borrowId}
              job={j}
              nowMs={nowMs}
              canCancel={canWrite && canCancelBorrow(j)}
              onCancel={openCancel}
              onLogs={openLogs}
            />
          ))
        )}
      </div>
      {finished.length > FINISHED_PREVIEW && (
        <button
          type="button"
          onClick={() => setShowAll((v) => !v)}
          className="mx-2 mb-2 rounded-md py-1.5 text-[11.5px] text-ink-3 hover:bg-surface-3 hover:text-ink"
        >
          {showAll ? "收起已结束的借卡任务" : `显示全部 ${jobs.length} 个`}
        </button>
      )}

      <ConfirmDialog
        open={cancelSnap !== null}
        title={cancelTarget ? `取消借卡任务 ${cancelTarget.name}？` : ""}
        consequence={
          !cancelTarget || !cancelState ? null : cancelGone ? (
            <>
              该任务{cancelLive ? `当前为「${cancelState.label}」` : "已不在借卡列表中"}，无需再取消。
            </>
          ) : cancelState.state === "QUEUED" ? (
            <>任务将从借卡队列移除，不会开始运行。</>
          ) : cancelState.state === "FROZEN" ? (
            <>
              任务已冻结在 <b className="font-medium text-ink">{cancelTarget.node || "节点"}</b> 的主机内存中；取消后进程被结束、不再恢复运行，未保存的进度会丢失。
            </>
          ) : (
            <>
              结束在 <b className="font-medium text-ink">{borrowPlacementText(cancelTarget)}</b> 上借卡运行的进程（守护进程按安全顺序结束 CUDA 进程），未保存的进度会丢失。
            </>
          )
        }
        confirmLabel="取消借卡任务"
        requireText={cancelTarget && cancelState && !cancelGone && cancelState.state !== "QUEUED" ? cancelTarget.borrowId : undefined}
        confirmDisabled={cancelGone}
        busy={cancelling}
        onConfirm={() => void confirmCancel()}
        onClose={() => setCancelSnap(null)}
      />

      <JobLogsDialog
        job={logsJob ? borrowJobAsSlurmJob(logsJob) : null}
        open={logsOpen}
        placement={logsJob ? borrowPlacement(logsJob) : []}
        stateLabel={logsJob ? borrowStateMeta(logsJob.state).label : ""}
        onClose={() => setLogsOpen(false)}
        fetchLog={logsFetch}
        streams={BORROW_STREAMS}
      />
    </section>
  );
}

const BorrowCard = memo(function BorrowCard({
  job,
  nowMs,
  canCancel,
  onCancel,
  onLogs,
}: {
  job: PreemptionBorrowJob;
  nowMs: number;
  canCancel: boolean;
  onCancel: (job: PreemptionBorrowJob) => void;
  onLogs: (job: PreemptionBorrowJob) => void;
}) {
  const meta = borrowStateMeta(job.state);
  const Icon = STATE_ICON[meta.state] ?? Hourglass;
  const reclaim = formatReclaimMs(job.lastReclaimMs);
  const failed = meta.state === "FAILED";

  return (
    <article
      data-testid="borrow-job-card"
      data-borrow-id={job.borrowId}
      data-borrow-state={meta.state}
      className={cn(
        "min-w-0 rounded-lg border bg-surface p-2.5 shadow-card",
        failed ? "border-crit/35" : meta.state === "FROZEN" ? "border-accent/30" : "border-line"
      )}
    >
      <header className="flex min-w-0 items-center gap-1.5">
        <Pill tone={meta.tone} icon={Icon}>
          {meta.label}
        </Pill>
        <span className="min-w-0 truncate text-[12.5px] font-medium text-ink" title={job.command || job.name}>
          {job.name}
        </span>
        <span className="ml-auto min-w-0 shrink truncate text-[11px] text-ink-3">{job.user}</span>
        {canCancel && (
          <Button
            size="icon-sm"
            variant="ghost"
            icon={X}
            onClick={() => onCancel(job)}
            title={meta.state === "QUEUED" ? "从借卡队列移除" : "取消借卡任务"}
            aria-label={`取消借卡任务 ${job.borrowId}`}
            data-testid="borrow-cancel-button"
            className="-my-1 -mr-1 hover:text-crit"
          />
        )}
      </header>

      <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-ink-3">
        <span data-testid="borrow-placement" className="inline-flex min-w-0 max-w-full items-center gap-1 text-ink-2">
          <Server className="size-3 shrink-0 text-ink-4" aria-hidden="true" />
          <span className="min-w-0 truncate">{borrowPlacementText(job)}</span>
        </span>
        <span
          data-testid="borrow-freeze-count"
          className="inline-flex shrink-0 items-center gap-1 tabular-nums"
          title="原任务要用卡时，本任务的显存被冻结到主机内存的次数"
        >
          <Snowflake className="size-3 shrink-0 text-ink-4" aria-hidden="true" />
          冻结 {job.freezeCount} 次
        </span>
        {reclaim && (
          <span
            data-testid="borrow-reclaim"
            className="inline-flex shrink-0 items-center gap-1 tabular-nums"
            title="上一次冻结本任务、把 GPU 还给原任务所用的时间"
          >
            <Undo2 className="size-3 shrink-0 text-ink-4" aria-hidden="true" />
            归还 {reclaim}
          </span>
        )}
      </div>

      {failed && job.lastError && (
        <div
          title={job.lastError}
          className="mt-1.5 flex min-w-0 items-start gap-1 rounded-md bg-crit/[0.06] px-1.5 py-1 text-[11px] text-ink-2 ring-1 ring-inset ring-crit/20"
        >
          <TriangleAlert className="mt-px size-3 shrink-0 text-crit" aria-hidden="true" />
          <span className="line-clamp-2 min-w-0 break-words">{job.lastError}</span>
        </div>
      )}

      <footer className="mt-1.5 flex min-w-0 items-center gap-2 text-[10.5px] tabular-nums text-ink-4">
        <span className="min-w-0 truncate">
          <span className="mr-1.5 font-mono">{job.borrowId}</span>
          {borrowTimeText(job, nowMs)}
        </span>
        <Button
          size="xs"
          variant="ghost"
          icon={FileText}
          onClick={() => onLogs(job)}
          title="日志 / 详情"
          aria-label={`借卡任务 ${job.borrowId} 的日志与详情`}
          data-testid="borrow-logs-button"
          className="-my-1 -mr-1.5 ml-auto"
        >
          日志
        </Button>
      </footer>
    </article>
  );
});
