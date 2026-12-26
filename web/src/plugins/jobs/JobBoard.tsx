import React, { useEffect, useMemo, useState } from "react";
import {
  CircleCheck,
  CircleSlash,
  CircleX,
  Hourglass,
  LoaderCircle,
  Play,
  Server,
  Unplug,
  X,
} from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { Button } from "../../components/ui/Button";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { gpuTypeLabel, slurmNodeName } from "../../lib/fleet";
import { formatDuration } from "../../lib/format";
import { cn } from "../../lib/utils";
import type { NodeSnapshot, SlurmJob } from "../../types";

type Lane = "running" | "queued" | "ended";

const LANE_OF: Record<string, Lane> = {
  running: "running",
  preparing: "running",
  verifying: "running",
  cancelling: "running",
  recovering: "running",
  queued: "queued",
  completed: "ended",
  cancelled: "ended",
  failed: "ended",
  orphaned: "ended",
};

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
  isAdmin: boolean;
  onChanged: () => void;
}

/** Kanban lanes for the queue — state is the column; each card carries allocation, progress and time. */
export function JobBoard({ active, history, nodes, isAdmin, onChanged }: JobBoardProps) {
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [showAllEnded, setShowAllEnded] = useState(false);
  const [cancelTarget, setCancelTarget] = useState<SlurmJob | null>(null);
  const [cancelling, setCancelling] = useState(false);

  // Coarse clock for elapsed times — not a render loop.
  useEffect(() => {
    const t = window.setInterval(() => setNowSec(Date.now() / 1000), 30_000);
    return () => window.clearInterval(t);
  }, []);

  const lanes = useMemo(() => {
    const out: Record<Lane, SlurmJob[]> = { running: [], queued: [], ended: [] };
    const seen = new Set<string>();
    for (const j of active) {
      seen.add(j.jobId);
      out[LANE_OF[j.state] ?? "running"].push(j);
    }
    for (const j of history) {
      if (seen.has(j.jobId)) continue;
      seen.add(j.jobId);
      out[LANE_OF[j.state] === "queued" || LANE_OF[j.state] === "running" ? LANE_OF[j.state] : "ended"].push(j);
    }
    out.running.sort((a, b) => (b.startTime ?? 0) - (a.startTime ?? 0));
    out.queued.sort((a, b) => (a.submitTime ?? 0) - (b.submitTime ?? 0));
    out.ended.sort((a, b) => (b.endTime ?? b.submitTime ?? 0) - (a.endTime ?? a.submitTime ?? 0));
    return out;
  }, [active, history]);

  // Slurm GRES index → physical index, per node (a fault-masked card shifts the numbering).
  // The per-GPU `slurmIndex` is the hub's resolved mapping — it covers hosts that only set
  // `excludedGpus` (map auto-derived, `physicalToSlurmIndex` left empty). The configured map is
  // only a fallback for nodes without telemetry yet (or a hub too old to send `slurmIndex`).
  const physOf = useMemo(() => {
    const m = new Map<string, Map<number, number>>();
    for (const n of nodes) {
      const inv = new Map<number, number>();
      for (const g of n.gpus ?? []) {
        if (typeof g.slurmIndex === "number") inv.set(g.slurmIndex, g.index);
      }
      if (inv.size === 0) {
        for (const [phys, slurm] of Object.entries(n.physicalToSlurmIndex ?? {})) inv.set(Number(slurm), Number(phys));
      }
      m.set(slurmNodeName(n), inv);
    }
    return m;
  }, [nodes]);

  const confirmCancel = async () => {
    const job = cancelTarget;
    if (!job) return;
    setCancelling(true);
    try {
      const res = await api.cancelJob(job.jobId);
      if (res.ok === false) throw new Error(res.message || "取消失败");
      toast.push({ tone: "ok", text: `已取消作业 #${job.jobId} ${job.name}`, detail: "占用的 GPU 已释放回调度池" });
      setCancelTarget(null);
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
          每 6 秒刷新 · 进度由作业自报：
          <code className="font-mono text-[10.5px]">scontrol update JobId=$SLURM_JOB_ID Extra=…</code> 或{" "}
          <code className="font-mono text-[10.5px]">POST /api/plugins/jobs/&lt;id&gt;/report</code>
        </span>
      </div>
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
                      phys={physOf.get(j.nodes ?? "")}
                      canCancel={isAdmin && lane.id !== "ended" && j.state !== "cancelling"}
                      onCancel={() => setCancelTarget(j)}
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
        open={cancelTarget !== null}
        title={cancelTarget ? `取消作业 #${cancelTarget.jobId} ${cancelTarget.name}？` : ""}
        consequence={
          cancelTarget ? (
            LANE_OF[cancelTarget.state] === "queued" ? (
              <>作业将从队列移除，不会开始运行。</>
            ) : (
              <>
                scancel 会立即终止 <b className="font-medium text-ink">{cancelTarget.user}</b> 的作业
                {cancelTarget.gpuCount ? `，释放 ${cancelTarget.gpuCount} 张 GPU` : ""}；未保存的训练进度会丢失。
              </>
            )
          ) : null
        }
        confirmLabel="取消作业"
        requireText={cancelTarget && LANE_OF[cancelTarget.state] !== "queued" ? cancelTarget.jobId : undefined}
        busy={cancelling}
        onConfirm={() => void confirmCancel()}
        onClose={() => setCancelTarget(null)}
      />
    </section>
  );
}

function fmtSec(sec: number): string {
  return formatDuration(Math.max(0, sec) * 1000);
}

function clock(unixSec: number): string {
  const d = new Date(unixSec * 1000);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function metricText(v: unknown): string {
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (v !== 0 && Math.abs(v) < 0.01) return v.toExponential(1);
    return String(Number(v.toPrecision(4)));
  }
  return String(v).slice(0, 18);
}

function JobCard({
  job,
  lane,
  nowSec,
  phys,
  canCancel,
  onCancel,
}: {
  job: SlurmJob;
  lane: Lane;
  nowSec: number;
  phys: Map<number, number> | undefined;
  canCancel: boolean;
  onCancel: () => void;
}) {
  const meta = STATE_META[job.state] ?? { label: job.state, icon: Hourglass, tone: "text-ink-3" };
  const Icon = meta.icon;
  const report = job.report ?? null;
  const progress = typeof report?.progress === "number" ? Math.max(0, Math.min(100, report.progress)) : null;
  const metrics = report?.metrics ? Object.entries(report.metrics).slice(0, 3) : [];
  const indices = job.allocatedGpuIndices ?? [];
  const physIdx = indices.map((i) => phys?.get(i) ?? i);
  const remapped = indices.some((i, k) => physIdx[k] !== i);
  const gpuText = job.gpuCount
    ? `${job.gpuType ? gpuTypeLabel(job.gpuType) : "GPU"} ×${job.gpuCount}`
    : "仅 CPU";

  let timeText: string;
  if (lane === "running") {
    const started = job.startTime ?? null;
    timeText = started ? `已运行 ${fmtSec(nowSec - started)}` : "启动中";
    if (job.timeLimitMin) timeText += ` · 限时 ${fmtSec(job.timeLimitMin * 60)}`;
  } else if (lane === "queued") {
    timeText = job.submitTime ? `已排队 ${fmtSec(nowSec - job.submitTime)}` : "排队中";
  } else {
    const end = job.endTime ?? null;
    const dur = job.elapsedSec ?? (job.startTime && end ? end - job.startTime : null);
    timeText = `${end ? `${clock(end)} 结束` : "已结束"}${dur !== null ? ` · 用时 ${fmtSec(dur)}` : ""}${
      job.exitCode !== null && job.exitCode !== undefined ? ` · 退出码 ${job.exitCode}` : ""
    }`;
  }

  return (
    <article
      data-testid="job-card"
      data-job-id={job.jobId}
      data-state={job.state}
      className={cn(
        "rounded-lg border bg-surface p-2.5 shadow-card",
        job.state === "failed" ? "border-crit/35" : job.state === "orphaned" ? "border-warn/40" : "border-line"
      )}
    >
      <header className="flex min-w-0 items-center gap-1.5">
        <Icon className={cn("size-3.5 shrink-0", meta.tone)} aria-label={meta.label} />
        <span className="min-w-0 truncate text-[12.5px] font-medium text-ink" title={job.command || job.name}>
          {job.name}
        </span>
        <span className="shrink-0 font-mono text-[11px] text-ink-4">#{job.jobId}</span>
        <span className="ml-auto shrink-0 text-[11px] text-ink-3">{job.user}</span>
        {canCancel && (
          <Button
            size="icon-sm"
            variant="ghost"
            icon={X}
            onClick={onCancel}
            title={lane === "queued" ? "从队列移除" : "取消作业（scancel）"}
            aria-label={`取消作业 ${job.jobId}`}
            className="-my-1 -mr-1 hover:text-crit"
          />
        )}
      </header>

      <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-ink-3">
        {job.nodes ? (
          <span className="inline-flex min-w-0 items-center gap-1 text-ink-2">
            <Server className="size-3 shrink-0 text-ink-4" />
            <span className="truncate">{job.nodes}</span>
            {physIdx.length > 0 && (
              <span
                className="shrink-0 font-mono text-ink-3"
                title={remapped ? `Slurm 序号 ${indices.join(",")} → 物理序号 ${physIdx.join(",")}` : "物理 GPU 序号"}
              >
                · GPU {physIdx.join(",")}
              </span>
            )}
          </span>
        ) : lane === "queued" ? (
          <span className="inline-flex min-w-0 items-center gap-1" title={job.stateDescription || job.stateReason}>
            <Hourglass className="size-3 shrink-0 text-ink-4" />
            <span className="truncate">
              {job.stateReason || "等待中"}
              {job.stateDescription ? ` · ${job.stateDescription}` : ""}
            </span>
          </span>
        ) : null}
        <span className="shrink-0">{gpuText}</span>
        {job.features && <span className="shrink-0 font-mono text-[10.5px] text-ink-4">{job.features}</span>}
      </div>

      {progress !== null && (
        <div className="mt-2" title={report?.message ?? undefined}>
          <div className="mb-1 flex items-baseline gap-2 text-[11px]">
            <span className="tabular-nums font-medium text-ink">{Math.round(progress)}%</span>
            {report?.stage && <span className="truncate text-ink-3">{report.stage}</span>}
          </div>
          <MetricBar percent={progress} tone="load" label={`作业 ${job.jobId} 进度`} />
        </div>
      )}
      {metrics.length > 0 && (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {metrics.map(([k, v]) => (
            <span key={k} className="inline-flex h-5 items-center gap-1 rounded bg-surface-2 px-1.5 font-mono text-[10.5px] ring-1 ring-inset ring-line">
              <span className="text-ink-4">{k}</span>
              <span className="text-ink-2">{metricText(v)}</span>
            </span>
          ))}
        </div>
      )}

      <footer className="mt-1.5 text-[10.5px] tabular-nums text-ink-4">
        <span className={cn(meta.tone, "mr-1.5")}>{meta.label}</span>
        {timeText}
      </footer>
    </article>
  );
}
