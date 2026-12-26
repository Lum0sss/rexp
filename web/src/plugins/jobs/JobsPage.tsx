import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw, TriangleAlert, Workflow } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { StatusDot } from "../../components/ui/StatusDot";
import { api, errorText } from "../../lib/api";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { usePageVisible } from "../../lib/use-clock";
import { cn } from "../../lib/utils";
import type { JobCapabilities, SchedulerStatus, SlurmJob } from "../../types";
import { CandidateChart } from "./CandidateChart";
import { ConditionPanel } from "./ConditionPanel";
import { JobBoard } from "./JobBoard";
import { queueCounts } from "./job-lanes";
import { LaunchPanel } from "./LaunchPanel";
import { EMPTY_PICK, evaluate, featureMachineCounts, type PickerState } from "./picker";

const POLL_MS = 6000;
/** Capabilities (features / partitions / per-node availability) change slower than the queue. */
const CAPS_EVERY = 3;

export const JobsPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [status, setStatus] = useState<SchedulerStatus | null>(null);
  const [caps, setCaps] = useState<JobCapabilities | null>(null);
  const [active, setActive] = useState<SlurmJob[]>([]);
  const [history, setHistory] = useState<SlurmJob[]>([]);
  const [historyWarning, setHistoryWarning] = useState<string | null>(null);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [pick, setPick] = useState<PickerState>(EMPTY_PICK);
  const visible = usePageVisible();
  const availableRef = useRef(false);
  // Race guards: polling, manual refresh and post-write refreshes overlap. Every request takes a
  // ticket; only the newest one may write state, and nothing writes after unmount.
  const mountedRef = useRef(true);
  const reqSeqRef = useRef(0);
  const jobsSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /** Never throws: a failed squeue read is shown as a banner over the last good queue. */
  const loadJobs = useCallback(async () => {
    if (!availableRef.current) return;
    const seq = ++jobsSeqRef.current;
    // sacct history is best-effort: its failure must never hide the running / queued jobs.
    const [list, hist] = await Promise.allSettled([api.listJobs(), api.getJobHistory(30)]);
    if (!mountedRef.current || seq !== jobsSeqRef.current || !availableRef.current) return;
    if (list.status === "rejected") {
      setJobsError(errorText(list.reason));
    } else {
      setActive(list.value.jobs ?? []);
      setJobsError(null);
    }
    if (hist.status === "fulfilled") {
      setHistory(hist.value.jobs ?? []);
      setHistoryWarning(hist.value.historyAvailable === false ? hist.value.warning || "sacct 历史暂不可用" : null);
    } else {
      setHistoryWarning(errorText(hist.reason));
    }
  }, []);

  const reload = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    const current = () => mountedRef.current && seq === reqSeqRef.current;
    setRefreshing(true);
    try {
      // Status first: an unavailable scheduler must not trigger a burst of failing requests.
      const st = await api.getJobsStatus();
      if (!current()) return;
      setStatus(st);
      availableRef.current = Boolean(st.available);
      if (st.available) {
        const [cp] = await Promise.all([api.getJobCapabilities(), loadJobs()]);
        if (!current()) return;
        setCaps(cp);
      } else {
        // The scheduler went away: drop everything it told us, so the band never shows stale jobs.
        jobsSeqRef.current += 1;
        setCaps(null);
        setActive([]);
        setHistory([]);
        setHistoryWarning(null);
        setJobsError(null);
      }
      setError(null);
    } catch (err) {
      if (current()) setError(errorText(err));
    } finally {
      if (current()) {
        setLoaded(true);
        setRefreshing(false);
      }
    }
  }, [loadJobs]);

  // Poll only while the tab is visible; coming back refreshes at once.
  useEffect(() => {
    if (!visible) return;
    void reload();
    let tick = 0;
    const t = window.setInterval(() => {
      tick += 1;
      if (tick % CAPS_EVERY === 0) void reload();
      else void loadJobs();
    }, POLL_MS);
    return () => window.clearInterval(t);
  }, [reload, loadJobs, visible]);

  const nodes = useMemo(() => ctx.snapshot?.nodes ?? [], [ctx.snapshot]);
  const result = useMemo(() => evaluate(caps, nodes, pick), [caps, nodes, pick]);
  const featureCounts = useMemo(() => featureMachineCounts(caps), [caps]);
  // Writes (submit / interactive / cancel) need any non-viewer role — the hub's `_require_writer`.
  const canWrite = Boolean(ctx.user && ctx.user.role !== "viewer");
  const ready = Boolean(status?.available);
  const refreshSnapshot = ctx.refreshSnapshot;

  const afterChange = useCallback(() => {
    void reload();
    void refreshSnapshot();
  }, [reload, refreshSnapshot]);

  const counts = useMemo(() => queueCounts(active), [active]);
  const freeNow = [...result.hits, ...result.waiting].reduce((s, c) => s + c.available, 0);

  return (
    <div className="space-y-5" data-testid="jobs-page">
      {/* ── Scheduler band ───────────────────────────────────── */}
      <section
        aria-label="调度器"
        className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line shadow-card sm:grid-cols-4"
      >
        <BandCell label="调度器">
          <span className="flex min-w-0 items-center gap-2">
            <StatusDot tone={!loaded ? "off" : ready ? "ok" : "crit"} />
            <span className="truncate text-[14px] font-semibold text-ink">
              {status?.backend ? `Slurm ${status.release ?? ""}`.trim() : loaded ? "未接入" : "读取中…"}
            </span>
          </span>
          <span className="mt-1 block truncate text-[11.5px] text-ink-3">
            {ready ? `${status?.cluster ?? "cluster"} · ${status?.nodeCount ?? 0} 个节点` : (status?.reason ?? error ?? "等待调度器")}
          </span>
        </BandCell>
        <BandCell label="空闲可调度">
          <span className="text-[22px] font-semibold leading-none tabular-nums text-ok">{ready ? freeNow : "—"}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">张 · 按当前条件</span>
          <span className="mt-1 block truncate text-[11.5px] text-ink-3">已扣除野进程、故障与已撤下的卡</span>
        </BandCell>
        <BandCell label="运行中">
          <span className="text-[22px] font-semibold leading-none tabular-nums text-ink">{counts.running}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">个作业</span>
          <span className="mt-1 block truncate text-[11.5px] text-ink-3">{counts.gpusInUse} 张 GPU 被占用</span>
        </BandCell>
        <BandCell label="排队中">
          <span className={cn("text-[22px] font-semibold leading-none tabular-nums", counts.queued ? "text-warn" : "text-ink")}>
            {counts.queued}
          </span>
          <span className="ml-1 text-[11.5px] text-ink-3">个作业</span>
          <span className="mt-1 flex items-center justify-between gap-2">
            <span className="truncate text-[11.5px] text-ink-3">{counts.queued ? "等待资源释放" : "无人排队"}</span>
            <Button
              size="xs"
              variant="ghost"
              icon={RefreshCw}
              iconClassName={refreshing ? "opacity-40" : undefined}
              onClick={() => void reload()}
              disabled={refreshing}
              title="立即刷新调度器状态与队列"
              className="-my-1 -mr-1.5"
            >
              刷新
            </Button>
          </span>
        </BandCell>
      </section>

      {error && (
        <Banner tone="crit" testId="jobs-error">
          调度器接口读取失败：{error}
        </Banner>
      )}
      {jobsError && ready && (
        <Banner tone="crit" testId="jobs-list-error">
          作业队列读取失败（{jobsError}），下方显示的是上一次成功读取的队列。
        </Banner>
      )}

      {!ready ? (
        <div
          data-testid="scheduler-unavailable"
          className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-line-strong px-6 py-12 text-center"
        >
          <Workflow className="size-6 text-ink-4" />
          <div className="text-[13.5px] font-medium text-ink">{!loaded ? "正在连接调度器…" : error ? "调度器状态未知" : "调度器未接入"}</div>
          <p className="max-w-md text-[12px] text-ink-3">
            {!loaded
              ? "读取 Slurm 状态后显示选卡与作业队列。"
              : error
                ? "无法读取调度器状态，选卡与提交已暂停；稍后自动重试，或点右上角「刷新」。"
                : status?.reason || "在插件清单中启用 slurm 调度器，或用 rexp hub serve --mock 体验模拟集群。"}
          </p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
            <section aria-label="选卡" className="min-w-0 space-y-4 rounded-xl border border-line bg-surface p-4 shadow-card">
              <ConditionPanel caps={caps} pick={pick} onChange={setPick} featureCounts={featureCounts} />
              <div className="border-t border-line pt-4">
                <CandidateChart result={result} pick={pick} onChange={setPick} loading={!caps} />
              </div>
            </section>
            <LaunchPanel
              pick={pick}
              result={result}
              canWrite={canWrite}
              schedulerReady={ready}
              active={active}
              onSubmitted={afterChange}
            />
          </div>
          {historyWarning && (
            <Banner tone="warn" testId="history-warning">
              历史作业暂不可读（{historyWarning}），运行中与排队中作业不受影响。
            </Banner>
          )}
          <JobBoard
            active={active}
            history={history}
            nodes={nodes}
            canWrite={canWrite}
            clockOffsetMs={ctx.serverOffsetMs}
            onChanged={afterChange}
          />
        </>
      )}
    </div>
  );
};

function Banner({ tone, testId, children }: { tone: "crit" | "warn"; testId: string; children: React.ReactNode }) {
  return (
    <div
      data-testid={testId}
      className={cn(
        "flex items-start gap-2 rounded-lg border px-3.5 py-2.5 text-[12px] text-ink-2",
        tone === "crit" ? "border-crit/30 bg-crit/[0.05]" : "border-warn/30 bg-warn/[0.05]"
      )}
    >
      <TriangleAlert className={cn("mt-px size-4 shrink-0", tone === "crit" ? "text-crit" : "text-warn")} />
      <span className="min-w-0 break-words">{children}</span>
    </div>
  );
}

function BandCell({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0 bg-surface px-3 py-3 sm:px-4">
      <div className="mb-1.5 text-[11.5px] text-ink-3">{label}</div>
      {children}
    </div>
  );
}
