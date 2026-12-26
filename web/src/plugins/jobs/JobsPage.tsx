import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw, TriangleAlert, Workflow } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { StatusDot } from "../../components/ui/StatusDot";
import { api, errorText } from "../../lib/api";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import type { JobCapabilities, SchedulerStatus, SlurmJob } from "../../types";
import { CandidateChart } from "./CandidateChart";
import { ConditionPanel } from "./ConditionPanel";
import { JobBoard } from "./JobBoard";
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
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [pick, setPick] = useState<PickerState>(EMPTY_PICK);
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

  const loadJobs = useCallback(async () => {
    if (!availableRef.current) return;
    const seq = ++jobsSeqRef.current;
    // sacct history is best-effort: its failure must never hide the running / queued jobs.
    const [list, hist] = await Promise.allSettled([api.listJobs(), api.getJobHistory(30)]);
    if (!mountedRef.current || seq !== jobsSeqRef.current || !availableRef.current) return;
    if (list.status === "rejected") throw list.reason;
    setActive(list.value.jobs ?? []);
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

  useEffect(() => {
    void reload();
    let tick = 0;
    const t = window.setInterval(() => {
      if (document.visibilityState === "hidden") return;
      tick += 1;
      if (tick % CAPS_EVERY === 0) void reload();
      else loadJobs().catch(() => {});
    }, POLL_MS);
    return () => window.clearInterval(t);
  }, [reload, loadJobs]);

  const nodes = useMemo(() => ctx.snapshot?.nodes ?? [], [ctx.snapshot]);
  const result = useMemo(() => evaluate(caps, nodes, pick), [caps, nodes, pick]);
  const featureCounts = useMemo(() => featureMachineCounts(caps), [caps]);
  const isAdmin = ctx.user?.role === "admin";
  const ready = Boolean(status?.available);

  const afterChange = useCallback(() => {
    void reload();
    void ctx.refreshSnapshot();
  }, [reload, ctx]);

  const running = active.filter((j) => j.state === "running").length;
  const queued = active.filter((j) => j.state === "queued").length;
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
          <span className="text-[22px] font-semibold leading-none tabular-nums text-ok">{freeNow}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">张 · 按当前条件</span>
          <span className="mt-1 block truncate text-[11.5px] text-ink-3">已扣除野进程与已撤下的卡</span>
        </BandCell>
        <BandCell label="运行中">
          <span className="text-[22px] font-semibold leading-none tabular-nums text-ink">{running}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">个作业</span>
          <span className="mt-1 block truncate text-[11.5px] text-ink-3">
            {active.reduce((s, j) => s + (j.state === "running" ? (j.gpuCount ?? 0) : 0), 0)} 张 GPU 被占用
          </span>
        </BandCell>
        <BandCell label="排队中">
          <span className={cn("text-[22px] font-semibold leading-none tabular-nums", queued ? "text-warn" : "text-ink")}>{queued}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">个作业</span>
          <span className="mt-1 flex items-center justify-between gap-2">
            <span className="truncate text-[11.5px] text-ink-3">{queued ? "等待资源释放" : "无人排队"}</span>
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
        <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
          <span className="min-w-0 break-words">调度器接口读取失败：{error}</span>
        </div>
      )}

      {loaded && !ready && !error ? (
        <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-line-strong px-6 py-12 text-center">
          <Workflow className="size-6 text-ink-4" />
          <div className="text-[13.5px] font-medium text-ink">调度器未接入</div>
          <p className="max-w-md text-[12px] text-ink-3">
            {status?.reason || "在插件清单中启用 slurm 调度器，或用 rexp hub serve --mock 体验模拟集群。"}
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
            <LaunchPanel pick={pick} result={result} isAdmin={isAdmin} schedulerReady={ready} onSubmitted={afterChange} />
          </div>
          {historyWarning && (
            <div
              data-testid="history-warning"
              className="flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/[0.05] px-3.5 py-2 text-[12px] text-ink-2"
            >
              <TriangleAlert className="mt-px size-4 shrink-0 text-warn" />
              <span className="min-w-0 break-words">历史作业暂不可读（{historyWarning}），运行中与排队中作业不受影响。</span>
            </div>
          )}
          <JobBoard active={active} history={history} nodes={nodes} isAdmin={isAdmin} onChanged={afterChange} />
        </>
      )}
    </div>
  );
};

function BandCell({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0 bg-surface px-3 py-3 sm:px-4">
      <div className="mb-1.5 text-[11.5px] text-ink-3">{label}</div>
      {children}
    </div>
  );
}
