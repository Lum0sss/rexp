import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw, TriangleAlert, Workflow } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { StatusDot } from "../../components/ui/StatusDot";
import { ZoneStoragePanel } from "../../components/ZoneStorage";
import { api, errorText } from "../../lib/api";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { usePolling } from "../../lib/use-polling";
import { cn } from "../../lib/utils";
import { useZoneLabels } from "../../lib/zone-labels";
import type { JobCapabilities, PreemptionClusterStatus, SchedulerStatus, SlurmJob } from "../../types";
import { CandidateChart } from "./CandidateChart";
import { ConditionPanel } from "./ConditionPanel";
import { containerSupportFromCaps } from "./container-model";
import { JobBoard } from "./JobBoard";
import { queueCounts } from "./job-lanes";
import { LaunchPanel } from "./LaunchPanel";
import { EMPTY_PICK, evaluate, featureMachineCounts, type PickerState } from "./picker";

const POLL_MS = 6000;
/** Capabilities (features / partitions / per-node availability) change slower than the queue. */
const CAPS_EVERY = 3;
/**
 * Borrow status has its own poll: it fans out to every node's daemon (SSH), so it can be slow or
 * fail without ever touching the Slurm queue poll above.
 */
const PREEMPT_POLL_MS = 9000;
/** Older Hub without `/api/preemption/*`: probe again only this rarely (no 404 every poll). */
const PREEMPT_ABSENT_RETRY_MS = 5 * 60_000;
/** Preemption read failed (daemon / SSH hiccup): skip a few polls before asking again. */
const PREEMPT_ERROR_RETRY_MS = 30_000;
/** A borrow-status read still pending after this long no longer blocks the next poll. */
const PREEMPT_STUCK_MS = 60_000;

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
  /** Event-driven GPU borrowing; null = unknown or not offered by this Hub (feature hidden). */
  const [preemption, setPreemption] = useState<PreemptionClusterStatus | null>(null);
  const manualPaused = Boolean(ctx.stream?.manualPaused);
  const availableRef = useRef(false);
  const queueTickRef = useRef(0);
  /** Hub-independent client clock: earliest time the preemption status may be requested again. */
  const preemptRetryAtRef = useRef(0);
  // Race guards: polling, manual refresh and post-write refreshes overlap. Every request takes a
  // ticket; only the newest one may write state, and nothing writes after unmount.
  const mountedRef = useRef(true);
  const reqSeqRef = useRef(0);
  const jobsSeqRef = useRef(0);
  // The borrow status keeps its own ticket and in-flight marker: it never shares (and so can never
  // supersede or delay) the Slurm queue's ticket.
  const preemptSeqRef = useRef(0);
  const preemptPendingRef = useRef<{ seq: number; at: number } | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /** Never throws: a failed squeue read is shown as a banner over the last good queue. Returns false on error so polling backs off. */
  const loadJobs = useCallback(async (): Promise<boolean> => {
    if (!availableRef.current) return true;
    const seq = ++jobsSeqRef.current;
    // sacct history is best-effort: its failure must never hide the running / queued jobs.
    const [list, hist] = await Promise.allSettled([api.listJobs(), api.getJobHistory(30)]);
    if (!mountedRef.current || seq !== jobsSeqRef.current || !availableRef.current) return true;
    const listOk = list.status === "fulfilled";
    if (!listOk) {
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
    return listOk;
  }, []);

  /**
   * Borrow status, fully independent of the Slurm poll (own ticket, own interval). Never throws.
   * One read at a time (a slow daemon / SSH call must not stack requests); `force` — after a write
   * or a manual refresh — skips both the back-off and the in-flight wait.
   */
  const loadPreemption = useCallback(async (force = false) => {
    if (!availableRef.current) return;
    const now = Date.now();
    if (!force) {
      if (now < preemptRetryAtRef.current) return;
      const pending = preemptPendingRef.current;
      if (pending && now - pending.at < PREEMPT_STUCK_MS) return;
    }
    const seq = ++preemptSeqRef.current;
    preemptPendingRef.current = { seq, at: now };
    try {
      const pre = await api.fetchPreemptionStatus();
      // Back-off first, before any staleness check: even a superseded 404 must stop the probing.
      if (pre === null) preemptRetryAtRef.current = Date.now() + PREEMPT_ABSENT_RETRY_MS;
      if (!mountedRef.current || seq !== preemptSeqRef.current || !availableRef.current) return;
      // A good answer (e.g. a manual refresh) ends any old back-off: the periodic poll resumes at once.
      if (pre !== null) preemptRetryAtRef.current = 0;
      setPreemption(pre); // null = Hub without the routes → feature hidden
    } catch {
      // Keep the last good status (a daemon / SSH hiccup), but stop asking on every poll.
      preemptRetryAtRef.current = Date.now() + PREEMPT_ERROR_RETRY_MS;
    } finally {
      if (preemptPendingRef.current?.seq === seq) preemptPendingRef.current = null;
    }
  }, []);

  const reload = useCallback(async (): Promise<boolean> => {
    const seq = ++reqSeqRef.current;
    const current = () => mountedRef.current && seq === reqSeqRef.current;
    setRefreshing(true);
    try {
      // Status first: an unavailable scheduler must not trigger a burst of failing requests.
      const st = await api.getJobsStatus();
      if (!current()) return true;
      setStatus(st);
      availableRef.current = Boolean(st.available);
      let ok = true;
      if (st.available) {
        const [cp, jobsOk] = await Promise.all([api.getJobCapabilities(), loadJobs()]);
        if (!current()) return true;
        setCaps(cp);
        ok = jobsOk;
      } else {
        // The scheduler went away: drop everything it told us, so the band never shows stale jobs.
        jobsSeqRef.current += 1;
        preemptSeqRef.current += 1;
        preemptPendingRef.current = null;
        setCaps(null);
        setActive([]);
        setHistory([]);
        setHistoryWarning(null);
        setJobsError(null);
        setPreemption(null);
      }
      setError(null);
      return ok;
    } catch (err) {
      if (current()) setError(errorText(err));
      return false;
    } finally {
      if (current()) {
        setLoaded(true);
        setRefreshing(false);
      }
    }
  }, [loadJobs]);

  const ready = Boolean(status?.available);

  useEffect(() => {
    if (!manualPaused) queueTickRef.current = 0;
  }, [manualPaused]);

  const pollQueue = useCallback(async (): Promise<boolean> => {
    const tick = queueTickRef.current;
    queueTickRef.current = tick + 1;
    if (tick % CAPS_EVERY === 0) return reload();
    return loadJobs();
  }, [reload, loadJobs]);

  // Shared polling honoring page visibility and manualPaused (no overlapping requests).
  usePolling(pollQueue, POLL_MS, { manualPaused, immediate: true });

  // Borrow status: its own interval, only while the scheduler is up and not manually paused.
  usePolling(() => loadPreemption(), PREEMPT_POLL_MS, { active: ready, manualPaused, immediate: true });

  const nodes = useMemo(() => ctx.snapshot?.nodes ?? [], [ctx.snapshot]);
  const result = useMemo(() => evaluate(caps, nodes, pick), [caps, nodes, pick]);
  const featureCounts = useMemo(() => featureMachineCounts(caps), [caps]);
  // Enroot + Pyxis per node from the same capabilities poll (null = Hub without container execution).
  const containerSupport = useMemo(() => containerSupportFromCaps(caps), [caps]);
  // Stable across SSE frames: only changes when the Hub's configured zone names change.
  const zoneLabels = useZoneLabels(ctx.snapshot?.zoneLabels);
  // Writes (submit / interactive / cancel) need any non-viewer role — the hub's `_require_writer`.
  const canWrite = Boolean(ctx.user && ctx.user.role !== "viewer");
  const isAdmin = ctx.user?.role === "admin";
  const refreshSnapshot = ctx.refreshSnapshot;

  const refreshNow = useCallback(() => {
    void reload();
    void loadPreemption(true);
  }, [reload, loadPreemption]);

  // A live Enroot / Pyxis re-probe changed node support: re-read the capabilities now (support
  // badge, compat line / blocker, Enroot tags) instead of waiting for the next caps poll.
  const refreshCaps = useCallback(() => {
    void reload();
  }, [reload]);

  const afterChange = useCallback(() => {
    // A write (submit / cancel, borrow included) must show its effect at once, back-off or not.
    preemptRetryAtRef.current = 0;
    refreshNow();
    void refreshSnapshot();
  }, [refreshNow, refreshSnapshot]);

  const counts = useMemo(() => queueCounts(active), [active]);
  const freeNow = [...result.hits, ...result.waiting].reduce((s, c) => s + c.available, 0);
  const candidateZones = useMemo(() => new Set<string>([...result.hits, ...result.waiting].map((c) => c.zone)), [result]);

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
            {ready ? `${status?.cluster ?? "cluster"}（${status?.nodeCount ?? 0} 个节点）` : (status?.reason ?? error ?? "等待调度器")}
          </span>
        </BandCell>
        <BandCell label="空闲可调度">
          <span className="text-[22px] font-semibold leading-none tabular-nums text-ok">{ready ? freeNow : "—"}</span>
          <span className="ml-1 text-[11.5px] text-ink-3">张（按当前条件）</span>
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
              onClick={refreshNow}
              disabled={refreshing}
              title="立即刷新调度器状态与队列"
              data-testid="jobs-refresh"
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
              <ConditionPanel caps={caps} pick={pick} onChange={setPick} featureCounts={featureCounts} zoneLabels={zoneLabels} />
              <div className="border-t border-line pt-4">
                <CandidateChart result={result} pick={pick} onChange={setPick} loading={!caps} zoneLabels={zoneLabels} />
              </div>
              {/* Shared folders of each Zone: where the picked nodes load models / datasets offline. */}
              <ZoneStoragePanel candidateZones={candidateZones} zoneLabels={zoneLabels} className="border-t border-line pt-4" />
            </section>
            <LaunchPanel
              pick={pick}
              result={result}
              canWrite={canWrite}
              isAdmin={isAdmin}
              schedulerReady={ready}
              active={active}
              history={history}
              preemption={preemption}
              containerSupport={containerSupport}
              onSubmitted={afterChange}
              onRefreshCaps={refreshCaps}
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
            preemption={preemption}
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
