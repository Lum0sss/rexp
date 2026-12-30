import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Ban,
  ChevronDown,
  CircleCheck,
  CircleDashed,
  CircleX,
  Cpu,
  Flame,
  Gauge,
  Hourglass,
  KeyRound,
  Lock,
  Network,
  Play,
  Power,
  PowerOff,
  RefreshCw,
  Rocket,
  SquareTerminal,
  TriangleAlert,
  Unplug,
  User,
  Wallet,
  X,
  Zap,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog, Dialog, DialogTitle } from "../../components/ui/Dialog";
import { Pill, type PillTone } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api } from "../../lib/api";
import { serverNow } from "../../lib/format";
import { useCoarseClock } from "../../lib/use-clock";
import { usePolling } from "../../lib/use-polling";
import { cn } from "../../lib/utils";
import type { AuthUser, ColabJob, ColabJobMode, ColabSessionsResponse, ColabStatus } from "../../types";
import {
  accountFull,
  accountOccupancy,
  acceleratorText,
  buildColabStart,
  buildColabSubmit,
  cancelBlockReason,
  ccuReadout,
  COLAB_GPU_CHOICES,
  colabCanWrite,
  colabErrorText,
  colabJobLanes,
  colabReadiness,
  concurrencyExplain,
  concurrencyLabel,
  effectiveMaxConcurrent,
  formatCcu,
  formatHours,
  jobPhase,
  jobTimeText,
  maskProxyUrl,
  maskSshCommand,
  mergeColabSessions,
  MODE_LABEL,
  occupancyText,
  READINESS_LABEL,
  sessionPhase,
  splitCode,
  STANDBY_GUIDE,
  stopBlockReason,
  validateColabSubmit,
  type AccountOccupancy,
  type CcuReadout,
  type ColabReadiness,
  type ColabSessionView,
  type ColabSubmitForm,
  type ColabTone,
} from "./colab-model";

const POLL_MS = 30_000;
/** `includeUsage` spawns `colab usage` on the Hub: read it on every other poll (and on demand). */
const USAGE_EVERY = 2;
const JOB_LIMIT = 40;

type Icon = React.ComponentType<{ className?: string }>;

const TONE_TEXT: Record<ColabTone, string> = {
  ok: "text-ok",
  warn: "text-warn",
  crit: "text-crit",
  accent: "text-accent",
  standby: "text-ink-3",
  off: "text-ink-4",
};
const TONE_PILL: Record<ColabTone, PillTone> = { ok: "ok", warn: "warn", crit: "crit", accent: "accent", standby: "standby", off: "standby" };
const SESSION_ICON: Record<ColabTone, Icon> = {
  ok: CircleCheck,
  accent: Zap,
  warn: Hourglass,
  off: PowerOff,
  crit: CircleX,
  standby: CircleDashed,
};
const JOB_ICON: Record<string, Icon> = { queued: Hourglass, running: Zap, completed: CircleCheck, failed: CircleX, cancelled: Ban };

const INPUT =
  "h-9 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

const MODE_OPTIONS: SegmentedOption<ColabJobMode>[] = [
  { value: "pooled", label: "复用共享会话", title: "在账号的共享运行时上用 colab ssh 执行 Shell 命令" },
  { value: "ephemeral", label: "一次性运行", title: "代码写入临时 .py，由 colab run 执行后释放" },
];

/**
 * Google Colab on the cloud page (`/api/plugins/colab/*`). A Hub without the module renders
 * nothing; a disabled / unconfigured provider gets a calm standby card that says what to do;
 * a ready one shows CLI / proxy / CCU, the single-active-runtime pool, sessions and jobs.
 */
export function ColabPanel({
  user,
  serverOffsetMs,
  visible,
  manualPaused = false,
}: {
  user: AuthUser | null;
  serverOffsetMs?: number;
  visible: boolean;
  manualPaused?: boolean;
}) {
  // undefined = first read pending; null = Hub without the colab module.
  const [status, setStatus] = useState<ColabStatus | null | undefined>(undefined);
  const [sessions, setSessions] = useState<ColabSessionsResponse | null>(null);
  const [jobs, setJobs] = useState<ColabJob[]>([]);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [busyKeys, setBusyKeys] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [stopTarget, setStopTarget] = useState<ColabSessionView | null>(null);
  const [cancelTarget, setCancelTarget] = useState<ColabJob | null>(null);
  const [dialog, setDialog] = useState<"start" | "submit" | null>(null);
  const now = serverNow(serverOffsetMs, useCoarseClock(30_000));
  // Race guards: poll, manual refresh and post-action reloads overlap; only the newest writes.
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const pollRef = useRef(0);
  const absentRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const setBusy = useCallback((key: string, on: boolean) => {
    if (!mountedRef.current) return;
    setBusyKeys((prev) => {
      if (prev.has(key) === on) return prev;
      const next = new Set(prev);
      if (on) next.add(key);
      else next.delete(key);
      return next;
    });
  }, []);

  const load = useCallback(async (withUsage: boolean): Promise<boolean> => {
    if (!mountedRef.current) return true;
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    setRefreshing(true);
    try {
      const st = await api.getColabStatus({ includeUsage: withUsage });
      if (!current()) return true;
      absentRef.current = st === null;
      // A poll without `includeUsage` keeps the last CCU reading instead of blanking the band.
      setStatus((prev) =>
        st && !withUsage && st.configured && !st.usage && prev?.usage ? { ...st, usage: prev.usage, usageError: prev.usageError } : st
      );
      setStatusError(null);
      if (!st || !st.enabled) {
        // Disabled provider: the job routes would answer 503, so nothing else is read.
        setSessions(null);
        setJobs([]);
        setSessionsError(null);
        setJobsError(null);
        return true;
      }
      const [ss, js] = await Promise.allSettled([api.getColabSessions(), api.getColabJobs({ limit: JOB_LIMIT })]);
      if (!current()) return true;
      if (ss.status === "fulfilled") {
        setSessions(ss.value);
        setSessionsError(null);
      } else setSessionsError(colabErrorText(ss.reason));
      if (js.status === "fulfilled") {
        setJobs(js.value);
        setJobsError(null);
      } else setJobsError(colabErrorText(js.reason));
      return ss.status === "fulfilled" && js.status === "fulfilled";
    } catch (err) {
      if (current()) setStatusError(colabErrorText(err));
      return false;
    } finally {
      if (current()) setRefreshing(false);
    }
  }, []);

  const pollColab = useCallback(async (): Promise<boolean> => {
    if (absentRef.current) return true;
    const n = pollRef.current;
    pollRef.current = n + 1;
    return load(n % USAGE_EVERY === 0);
  }, [load]);

  // Shared polling honoring page visibility and manualPaused; stops when the colab module is absent.
  usePolling(pollColab, POLL_MS, { active: status !== null, visible, manualPaused, immediate: true });

  const canWrite = colabCanWrite(user);
  const merged = useMemo(
    () => mergeColabSessions(sessions?.sessions ?? [], sessions?.pooledSessions ?? [], jobs),
    [sessions, jobs]
  );
  const lanes = useMemo(() => colabJobLanes(jobs), [jobs]);
  const occupancy = useMemo(() => (status ? accountOccupancy(status, merged.active, jobs) : []), [status, merged.active, jobs]);
  const ccu = useMemo(() => (status ? ccuReadout(status) : null), [status]);

  if (status === null) return null;
  const state: ColabReadiness | "loading" = status ? colabReadiness(status) : "loading";
  // The Hub's configured limit; null while unknown (never a client-side default).
  const maxConc = status ? effectiveMaxConcurrent(status) : null;
  const ready = state === "ready";

  const confirmStop = async () => {
    const v = stopTarget;
    if (!v) return;
    const key = `s:${v.name}`;
    setBusy(key, true);
    try {
      await api.stopColabSession(v.name, { account: v.account || null });
      toast.push({ tone: "ok", text: `已停止会话 ${v.name}`, detail: "运行时已释放，该账号可以启动新的运行时" });
      if (!mountedRef.current) return;
      setStopTarget(null);
      await load(false);
    } catch (err) {
      toast.push({ tone: "crit", text: `停止 ${v.name} 失败`, detail: colabErrorText(err) });
    } finally {
      setBusy(key, false);
    }
  };

  const confirmCancel = async () => {
    const job = cancelTarget;
    if (!job) return;
    const key = `j:${job.jobId}`;
    setBusy(key, true);
    try {
      const res = await api.cancelColabJob(job.jobId);
      toast.push(
        res.alreadyTerminal
          ? { tone: "info", text: `${job.name} 已结束`, detail: "任务在确认前已经结束，无需取消" }
          : { tone: "ok", text: `已取消 ${job.name}`, detail: job.status === "running" ? "进程已终止，共享运行时保留供后续任务复用" : "已移出队列" }
      );
      if (!mountedRef.current) return;
      setCancelTarget(null);
      await load(false);
    } catch (err) {
      toast.push({ tone: "crit", text: `取消 ${job.name} 失败`, detail: colabErrorText(err) });
    } finally {
      setBusy(key, false);
    }
  };

  const headerTone: DotTone = state === "ready" ? "ok" : state === "disabled" ? "off" : "standby";

  return (
    <section
      aria-label="Google Colab"
      data-testid="colab-panel"
      data-state={state}
      className="overflow-hidden rounded-xl border border-line bg-surface shadow-card"
    >
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-2 border-b border-line px-4 py-2.5">
        <StatusDot tone={headerTone} />
        <h2 className="shrink-0 text-[13px] font-semibold text-ink">Google Colab</h2>
        {state === "loading" ? (
          <Pill tone="standby" icon={CircleDashed}>
            读取中…
          </Pill>
        ) : (
          <Pill tone={ready ? "ok" : "standby"} icon={ready ? CircleCheck : state === "disabled" ? Unplug : CircleDashed}>
            {READINESS_LABEL[state]}
          </Pill>
        )}
        <span className="ml-auto flex shrink-0 flex-wrap items-center gap-1.5">
          {ready && canWrite && (
            <>
              <Button size="xs" variant="secondary" icon={Play} onClick={() => setDialog("start")} data-testid="colab-start-session">
                启动会话
              </Button>
              <Button size="xs" variant="primary" icon={Rocket} onClick={() => setDialog("submit")} data-testid="colab-submit-job">
                提交任务
              </Button>
            </>
          )}
          <Button
            size="xs"
            variant="ghost"
            icon={RefreshCw}
            iconClassName={refreshing ? "opacity-40" : undefined}
            onClick={() => void load(true)}
            disabled={refreshing}
            data-testid="colab-refresh"
            title="重新读取 Colab 状态、会话与任务（含 CCU 用量）"
          >
            刷新
          </Button>
        </span>
      </header>

      {statusError && <Note tone="warn">Colab 状态读取失败：{statusError}</Note>}

      {status && state !== "ready" && state !== "loading" && <Standby status={status} readiness={state} maxConc={maxConc} />}

      {status && ready && ccu && (
        <>
          <StatusBand status={status} ccu={ccu} />
          <ConcurrencyNote maxConc={maxConc} occupancy={occupancy} />
          <SessionsBlock
            views={merged.active}
            stoppedCount={merged.stoppedCount}
            accountErrors={sessions?.accountErrors ?? {}}
            error={sessionsError}
            user={user}
            busyKeys={busyKeys}
            canStart={canWrite}
            onStop={setStopTarget}
          />
        </>
      )}

      {status && (ready || jobs.length > 0 || jobsError) && (
        <JobsBlock
          lanes={lanes}
          total={jobs.length}
          error={jobsError}
          user={user}
          busyKeys={busyKeys}
          now={now}
          onCancel={setCancelTarget}
        />
      )}

      {status && ready && (
        <>
          <StartDialog
            open={dialog === "start"}
            status={status}
            occupancy={occupancy}
            onClose={() => setDialog(null)}
            onDone={() => void load(false)}
          />
          <SubmitDialog
            open={dialog === "submit"}
            status={status}
            occupancy={occupancy}
            onClose={() => setDialog(null)}
            onDone={() => void load(false)}
          />
        </>
      )}

      <ConfirmDialog
        open={stopTarget !== null}
        title={stopTarget ? `停止会话 ${stopTarget.name}？` : ""}
        consequence={
          stopTarget ? (
            <>
              对账号 <b className="font-medium text-ink">{stopTarget.account || "默认账号"}</b> 执行 colab stop，释放该运行时：
              未写回 Drive 或 PLATFORM_ROOT 的文件全部丢失。之后的 pooled 任务会按需启动新的运行时。
            </>
          ) : null
        }
        confirmLabel="停止会话"
        busy={stopTarget !== null && busyKeys.has(`s:${stopTarget.name}`)}
        onConfirm={() => void confirmStop()}
        onClose={() => setStopTarget(null)}
      />
      <ConfirmDialog
        open={cancelTarget !== null}
        title={cancelTarget ? `取消任务 ${cancelTarget.name}？` : ""}
        consequence={
          cancelTarget ? (
            cancelTarget.status === "running" ? (
              <>终止正在运行的进程（先 SIGTERM，2 秒后 SIGKILL），已产生的输出保留在任务日志中；共享运行时继续保留，供队列中的下一个任务复用。</>
            ) : (
              <>任务从账号队列中移除，不会启动，也不会消耗 CCU。</>
            )
          ) : null
        }
        confirmLabel="取消任务"
        confirmDisabled={cancelTarget !== null && cancelTarget.status !== "queued" && cancelTarget.status !== "running"}
        busy={cancelTarget !== null && busyKeys.has(`j:${cancelTarget.jobId}`)}
        onConfirm={() => void confirmCancel()}
        onClose={() => setCancelTarget(null)}
      />
    </section>
  );
}

// ── Small pieces ─────────────────────────────────────────────────────────────

function Note({ tone, title, children }: { tone: "warn" | "crit"; title?: string; children: React.ReactNode }) {
  return (
    <div data-tone={tone} title={title} className="flex min-w-0 items-start gap-1.5 border-b border-line px-4 py-2 text-[11.5px] text-ink-2">
      <TriangleAlert className={cn("mt-px size-3.5 shrink-0", tone === "crit" ? "text-crit" : "text-warn")} />
      <span className="min-w-0 break-words [overflow-wrap:anywhere]">{children}</span>
    </div>
  );
}

function GuideText({ text }: { text: string }) {
  return (
    <>
      {splitCode(text).map((p, i) =>
        p.code ? (
          <code
            key={i}
            className="rounded bg-surface-2 px-1 py-px font-mono text-[10.5px] text-ink-2 ring-1 ring-inset ring-line [overflow-wrap:anywhere]"
          >
            {p.text}
          </code>
        ) : (
          <React.Fragment key={i}>{p.text}</React.Fragment>
        )
      )}
    </>
  );
}

function BlockHeader({ title, count, hint }: { title: string; count: number; hint?: string }) {
  return (
    <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 px-4 pb-1.5 pt-3">
      <h3 className="shrink-0 text-[12.5px] font-semibold text-ink">{title}</h3>
      <span className="text-[11.5px] tabular-nums text-ink-3">{count}</span>
      {hint && <span className="min-w-0 text-[11px] text-ink-4">{hint}</span>}
    </div>
  );
}

function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-4 mb-3 rounded-lg border border-dashed border-line-strong px-3 py-4 text-center text-[11.5px] leading-relaxed text-ink-4">
      {children}
    </div>
  );
}

function StateMark({ tone, icon: MarkIcon, label }: { tone: ColabTone; icon: Icon; label: string }) {
  return (
    <span className={cn("inline-flex min-w-0 items-center gap-1.5 text-[12px] font-medium", TONE_TEXT[tone])}>
      <MarkIcon className="size-3.5 shrink-0" />
      <span className="truncate">{label}</span>
    </span>
  );
}

// ── Standby ──────────────────────────────────────────────────────────────────

function Standby({
  status,
  readiness,
  maxConc,
}: {
  status: ColabStatus;
  readiness: Exclude<ColabReadiness, "ready">;
  maxConc: number | null;
}) {
  const guide = STANDBY_GUIDE[readiness];
  const GuideIcon: Icon = readiness === "disabled" ? Unplug : readiness === "no-cli" ? SquareTerminal : KeyRound;
  const authorized = status.accounts.filter((a) => a.hasToken).length;
  const checks = [
    { key: "provider", ok: status.enabled, label: "colab Provider", value: status.enabled ? "已启用" : "未启用" },
    { key: "cli", ok: status.cliAvailable, label: "colab CLI", value: status.cliAvailable ? "已找到" : status.enabled ? "未找到" : "未检测" },
    {
      key: "oauth",
      ok: authorized > 0,
      label: "OAuth 凭据",
      value: authorized > 0 ? `${authorized} 个账号已授权` : status.enabled && status.cliAvailable ? "未授权" : "未检测",
    },
    {
      key: "proxy",
      ok: status.proxyConfigured,
      label: "代理",
      value: status.proxyConfigured ? (maskProxyUrl(status.proxyUrl) ?? "已配置") : "直连",
    },
  ];
  return (
    <div data-testid="colab-standby" className="grid min-w-0 grid-cols-1 gap-4 p-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-2">
          <span className="grid size-7 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
            <GuideIcon className="size-3.5 text-ink-3" />
          </span>
          <h3 className="min-w-0 text-[13px] font-semibold text-ink">{guide.title}</h3>
        </div>
        <p className="mt-2 break-words text-[11.5px] leading-relaxed text-ink-3">
          <GuideText text={guide.detail} />
        </p>
        <ol className="mt-2.5 space-y-1.5" aria-label="接入步骤">
          {guide.steps.map((step, i) => (
            <li key={step} className="flex min-w-0 items-start gap-2 text-[11.5px] leading-relaxed text-ink-2">
              <span className="mt-0.5 grid size-4 shrink-0 place-items-center rounded-full bg-surface-2 text-[10px] font-semibold tabular-nums text-ink-3 ring-1 ring-inset ring-line">
                {i + 1}
              </span>
              <span className="min-w-0 break-words [overflow-wrap:anywhere]">
                <GuideText text={step} />
              </span>
            </li>
          ))}
        </ol>
      </div>
      <div className="min-w-0 space-y-3">
        <ul data-testid="colab-checklist" className="divide-y divide-line rounded-lg border border-line bg-surface-2/50">
          {checks.map((c) => (
            <li key={c.key} data-tone={c.ok ? "ok" : "standby"} className="flex min-w-0 items-center gap-2 px-3 py-1.5 text-[11.5px]">
              {c.ok ? <CircleCheck className="size-3.5 shrink-0 text-ok" /> : <CircleDashed className="size-3.5 shrink-0 text-ink-4" />}
              <span className="shrink-0 text-ink-3">{c.label}</span>
              <span className={cn("ml-auto min-w-0 truncate text-right", c.ok ? "text-ink-2" : "text-ink-4")}>{c.value}</span>
            </li>
          ))}
        </ul>
        <ConcurrencyNote maxConc={maxConc} compact />
      </div>
    </div>
  );
}

// ── Ready: status band ───────────────────────────────────────────────────────

function Cell({
  label,
  icon: CellIcon,
  testId,
  caption,
  captionTone,
  children,
}: {
  label: string;
  icon: Icon;
  testId?: string;
  caption?: React.ReactNode;
  captionTone?: "warn";
  children: React.ReactNode;
}) {
  return (
    <div data-testid={testId} className="min-w-0 bg-surface px-4 py-2.5">
      <div className="flex items-center gap-1 text-[10.5px] text-ink-4">
        <CellIcon className="size-3 shrink-0" />
        {label}
      </div>
      <div className="mt-1 flex min-w-0 items-baseline gap-1">{children}</div>
      {caption ? (
        <div className={cn("mt-0.5 truncate text-[11px]", captionTone === "warn" ? "text-warn" : "text-ink-3")}>{caption}</div>
      ) : null}
    </div>
  );
}

function StatusBand({ status, ccu }: { status: ColabStatus; ccu: CcuReadout }) {
  const authorized = status.accounts.filter((a) => a.hasToken).length;
  const proxy = status.proxyConfigured ? (maskProxyUrl(status.proxyUrl) ?? "已配置") : null;
  const usageError = status.usageError;
  return (
    <div data-testid="colab-status-band" className="grid grid-cols-2 gap-px border-b border-line bg-line lg:grid-cols-4">
      <Cell label="colab CLI" icon={SquareTerminal} caption={`${authorized} / ${status.accounts.length} 个账号已授权`}>
        <StateMark tone="ok" icon={CircleCheck} label="已就绪" />
      </Cell>
      <Cell label="代理" icon={Network} caption={proxy ? "CLI 经代理出站，凭据已隐藏" : "未配置 proxyUrl"}>
        {proxy ? (
          <span className="min-w-0 truncate font-mono text-[12px] font-medium text-ink-2">{proxy}</span>
        ) : (
          <span className="text-[13px] font-semibold text-ink-3">直连</span>
        )}
      </Cell>
      <Cell
        label="CCU 余额"
        icon={Wallet}
        testId="colab-ccu"
        captionTone={usageError || ccu.low ? "warn" : undefined}
        caption={
          usageError
            ? `读取失败：${usageError}`
            : ccu.low
              ? `低于守卫下限 ${formatCcu(ccu.minBalance)}，新任务会被拒绝`
              : ccu.hours !== null
                ? `按当前消耗约 ${formatHours(ccu.hours)}`
                : ccu.tier
                  ? `套餐 ${ccu.tier}`
                  : "等待 colab usage"
        }
      >
        <span className={cn("text-[17px] font-semibold leading-none tabular-nums", ccu.low ? "text-warn" : "text-ink")}>
          {formatCcu(ccu.balance)}
        </span>
        <span className="text-[11px] text-ink-3">CCU</span>
      </Cell>
      <Cell label="消耗率" icon={ccu.over ? Flame : Gauge} testId="colab-burn">
        <BurnMeter burn={ccu.burn} maxBurn={ccu.maxBurn} ratio={ccu.burnRatio} over={ccu.over} />
      </Cell>
    </div>
  );
}

/** Burn rate against the strictest `maxBurnRate`; the bar moves by `transform` only, once per poll. */
const BurnMeter = memo(function BurnMeter({
  burn,
  maxBurn,
  ratio,
  over,
}: {
  burn: number | null;
  maxBurn: number | null;
  ratio: number | null;
  over: boolean;
}) {
  const pct = ratio === null ? 0 : Math.max(0, Math.min(1, ratio));
  return (
    <div className="min-w-0 flex-1">
      <div className="flex items-baseline gap-1">
        <span className={cn("text-[17px] font-semibold leading-none tabular-nums", over ? "text-warn" : "text-ink")}>{formatCcu(burn)}</span>
        <span className="text-[11px] text-ink-3">CCU/h</span>
      </div>
      {maxBurn !== null && (
        <div
          role="meter"
          aria-label="CCU 消耗率占上限"
          aria-valuemin={0}
          aria-valuemax={maxBurn}
          aria-valuenow={burn ?? 0}
          className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-3"
        >
          <div
            className={cn("h-full w-full origin-left rounded-full transition-transform duration-500", over ? "bg-warn" : "bg-accent")}
            style={{ transform: `scaleX(${pct})` }}
          />
        </div>
      )}
      <div className={cn("mt-1 truncate text-[11px]", over ? "text-warn" : "text-ink-3")}>
        {maxBurn !== null ? `上限 ${formatCcu(maxBurn)} CCU/h${over ? "，已超出，新任务会被拒绝" : ""}` : "未设上限 (maxBurnRate)"}
      </div>
    </div>
  );
});

// ── Per-account concurrency (the Hub's configured limit) ─────────────────────

function ConcurrencyNote({
  maxConc,
  occupancy,
  compact = false,
}: {
  maxConc: number | null;
  occupancy?: AccountOccupancy[];
  compact?: boolean;
}) {
  return (
    <div
      data-testid="colab-concurrency"
      data-limit={maxConc ?? ""}
      className={cn("min-w-0", !compact && "border-b border-line px-4 py-3")}
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5">
        <Pill
          tone={maxConc === null ? "standby" : "accent"}
          icon={Lock}
          title="Hub 配置的每账号活动运行时上限（Provider 与调度模块的 maxConcurrencyPerAccount 取更严者）"
        >
          {concurrencyLabel(maxConc)}
        </Pill>
        {occupancy?.map((o) => (
          <span
            key={o.name}
            data-testid="colab-account"
            data-full={accountFull(o) ? "true" : "false"}
            className="inline-flex h-5 max-w-full items-center gap-1.5 rounded-md bg-surface-2 px-1.5 text-[10.5px] text-ink-3 ring-1 ring-inset ring-line"
            title={o.hasToken ? undefined : "该账号没有 OAuth 凭据"}
          >
            <span className="min-w-0 truncate font-mono font-medium text-ink-2">{o.name}</span>
            <span className={cn("shrink-0 tabular-nums", accountFull(o) ? "font-semibold text-ink" : "text-ink-2")}>{occupancyText(o)}</span>
            {o.queued > 0 && <span className="shrink-0 tabular-nums">排队 {o.queued}</span>}
            {!o.hasToken && <span className="shrink-0 text-ink-4">未授权</span>}
          </span>
        ))}
      </div>
      <p className="mt-1.5 text-[11px] leading-relaxed text-ink-3">{concurrencyExplain(maxConc)}</p>
    </div>
  );
}

// ── Sessions ─────────────────────────────────────────────────────────────────

const SESSION_GRID = "lg:grid-cols-[minmax(11rem,1.1fr)_7.5rem_8.5rem_minmax(7rem,0.7fr)_minmax(13rem,1.4fr)_auto]";

function SessionsBlock({
  views,
  stoppedCount,
  accountErrors,
  error,
  user,
  busyKeys,
  canStart,
  onStop,
}: {
  views: ColabSessionView[];
  stoppedCount: number;
  accountErrors: Record<string, string>;
  error: string | null;
  user: AuthUser | null;
  busyKeys: ReadonlySet<string>;
  canStart: boolean;
  onStop: (v: ColabSessionView) => void;
}) {
  return (
    <section aria-label="Colab 会话" data-testid="colab-sessions" className="border-b border-line">
      <BlockHeader
        title="会话"
        count={views.length}
        hint={stoppedCount > 0 ? `另有 ${stoppedCount} 个已停止` : "停止会话会释放运行时，未保存的文件丢失"}
      />
      {error && <Note tone="warn">会话列表读取失败：{error}</Note>}
      {Object.entries(accountErrors).map(([acct, msg]) => (
        <Note key={acct} tone="warn" title={msg}>
          账号 {acct} 的 colab sessions 失败：{msg}
        </Note>
      ))}
      {views.length === 0 ? (
        <Empty>没有活动运行时。提交 pooled 任务时会自动启动共享运行时{canStart ? "，也可以点「启动会话」手动启动" : ""}。</Empty>
      ) : (
        <ul className="divide-y divide-line">
          {views.map((v) => (
            <SessionRow key={v.name} v={v} user={user} busy={busyKeys.has(`s:${v.name}`)} onStop={onStop} />
          ))}
        </ul>
      )}
    </section>
  );
}

function SessionRow({ v, user, busy, onStop }: { v: ColabSessionView; user: AuthUser | null; busy: boolean; onStop: (v: ColabSessionView) => void }) {
  const phase = sessionPhase(v.status);
  const why = stopBlockReason(v, user) ?? (busy ? "处理中…" : null);
  return (
    <li
      data-testid="colab-session"
      data-session={v.name}
      data-status={v.status}
      className={cn("grid grid-cols-1 gap-x-4 gap-y-2 px-4 py-2.5 lg:items-center", SESSION_GRID)}
    >
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 truncate font-mono text-[12.5px] font-semibold text-ink" title={v.name}>
            {v.name}
          </span>
          {v.pooled && (
            <Pill tone="neutral" title="已登记到共享池：pooled 任务排队复用这个运行时">
              共享池
            </Pill>
          )}
        </div>
        <div className="mt-0.5 truncate text-[10.5px] text-ink-4">账号 {v.account || "默认"}</div>
      </div>
      <div className="flex min-w-0 items-center gap-1.5 text-[12px] text-ink-2">
        <Cpu className="size-3.5 shrink-0 text-ink-4" />
        <span className="truncate">{acceleratorText(v)}</span>
      </div>
      <div className="min-w-0">
        <StateMark tone={phase.tone} icon={SESSION_ICON[phase.tone]} label={phase.label} />
        {v.activeJobId && <div className="mt-0.5 truncate font-mono text-[10.5px] text-ink-4">{v.activeJobId}</div>}
      </div>
      <div className="flex min-w-0 items-center gap-1.5 text-[11.5px] text-ink-3" title={v.ownerKind === "job" ? "当前任务的提交者" : "会话创建者"}>
        <User className="size-3 shrink-0 text-ink-4" />
        <span className="truncate">{v.owner ? `${v.owner}${v.ownerKind === "job" ? "（当前任务）" : ""}` : "—"}</span>
      </div>
      <div className="flex min-w-0 items-center gap-2" data-testid="colab-ssh">
        {v.sshProxyCommand ? (
          <>
            <code className="min-w-0 flex-1 truncate rounded-md bg-surface-2 px-2 py-1 font-mono text-[11px] text-ink-2 ring-1 ring-inset ring-line">
              {maskSshCommand(v.sshProxyCommand)}
            </code>
            <CopyButton value={v.sshProxyCommand} label="复制 SSH" title="复制完整的 SSH ProxyCommand（含代理与配置目录环境变量）" />
          </>
        ) : (
          <span className="inline-flex items-center gap-1.5 text-[11.5px] text-ink-4">
            <CircleDashed className="size-3.5 shrink-0" />
            {v.live ? "CLI 未返回 SSH 命令" : "等待 CLI 列出该运行时"}
          </span>
        )}
      </div>
      <div className="flex items-center justify-start lg:justify-end">
        <Button
          size="xs"
          variant="danger"
          icon={Power}
          iconClassName={busy ? "opacity-40" : undefined}
          disabled={why !== null}
          onClick={() => onStop(v)}
          title={why ?? "停止并释放该运行时（需确认）"}
          data-testid="colab-session-stop"
        >
          停止
        </Button>
      </div>
    </li>
  );
}

// ── Jobs ─────────────────────────────────────────────────────────────────────

function JobsBlock({
  lanes,
  total,
  error,
  user,
  busyKeys,
  now,
  onCancel,
}: {
  lanes: ReturnType<typeof colabJobLanes>;
  total: number;
  error: string | null;
  user: AuthUser | null;
  busyKeys: ReadonlySet<string>;
  now: number;
  onCancel: (job: ColabJob) => void;
}) {
  const groups: Array<{ key: string; title: string; jobs: ColabJob[] }> = [
    { key: "running", title: "运行中", jobs: lanes.running },
    { key: "queued", title: "排队中", jobs: lanes.queued },
    { key: "recent", title: "最近结束", jobs: lanes.recent },
  ];
  return (
    <section aria-label="Colab 任务" data-testid="colab-jobs" className="pb-1">
      <BlockHeader title="任务" count={total} hint={`运行中 ${lanes.running.length}，排队 ${lanes.queued.length}，按账号先进先出`} />
      {error && <Note tone="warn">任务列表读取失败：{error}</Note>}
      {total === 0 ? (
        <Empty>暂无任务。提交后按账号先进先出排队，达到该账号的并发上限后排队等待。</Empty>
      ) : (
        groups
          .filter((g) => g.jobs.length > 0)
          .map((g) => (
            <div key={g.key} data-testid="colab-job-group" data-group={g.key}>
              <div className="flex items-baseline gap-1.5 px-4 pb-1 pt-2 text-[11px] font-medium text-ink-3">
                {g.title}
                <span className="tabular-nums text-ink-4">{g.jobs.length}</span>
              </div>
              <ul className="divide-y divide-line border-y border-line">
                {g.jobs.map((job) => (
                  <JobRow
                    key={job.jobId}
                    job={job}
                    position={lanes.queuePosition[job.jobId]}
                    user={user}
                    busy={busyKeys.has(`j:${job.jobId}`)}
                    now={now}
                    onCancel={onCancel}
                  />
                ))}
              </ul>
            </div>
          ))
      )}
    </section>
  );
}

const JOB_GRID = "lg:grid-cols-[minmax(13rem,1fr)_minmax(14rem,1.5fr)_9.5rem_auto]";

function JobRow({
  job,
  position,
  user,
  busy,
  now,
  onCancel,
}: {
  job: ColabJob;
  position: number | undefined;
  user: AuthUser | null;
  busy: boolean;
  now: number;
  onCancel: (job: ColabJob) => void;
}) {
  const phase = jobPhase(job.status);
  const live = job.status === "queued" || job.status === "running";
  const why = cancelBlockReason(job, user) ?? (busy ? "处理中…" : null);
  return (
    <li
      data-testid="colab-job"
      data-job-id={job.jobId}
      data-status={job.status}
      className={cn("grid grid-cols-1 gap-x-4 gap-y-1.5 px-4 py-2.5 lg:items-center", JOB_GRID)}
    >
      <div className="min-w-0">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
          <StateMark tone={phase.tone} icon={JOB_ICON[job.status] ?? CircleDashed} label={phase.label} />
          <span className="min-w-0 truncate text-[12.5px] font-medium text-ink" title={job.jobId}>
            {job.name}
          </span>
          <Pill tone={TONE_PILL[job.mode === "pooled" ? "accent" : "standby"]}>{MODE_LABEL[job.mode]}</Pill>
          {position !== undefined && <span className="shrink-0 text-[11px] tabular-nums text-ink-3">队列第 {position} 位</span>}
        </div>
        <div className="mt-0.5 flex min-w-0 flex-wrap gap-x-3 text-[10.5px] text-ink-4">
          <span className="inline-flex items-center gap-1">
            <Cpu className="size-3 shrink-0" />
            {acceleratorText(job)}
          </span>
          <span>账号 {job.account || "默认"}</span>
          {job.submittedBy && <span className="min-w-0 truncate">提交者 {job.submittedBy}</span>}
          {job.sessionName && <span className="min-w-0 truncate font-mono">{job.sessionName}</span>}
        </div>
      </div>
      <div className="min-w-0">
        <code className="block truncate font-mono text-[11px] text-ink-2" title={job.command}>
          {job.command || "—"}
        </code>
        {job.status === "failed" && (job.error || job.exitCode !== null) && (
          <div className="mt-0.5 truncate text-[11px] text-crit" title={job.error ?? undefined}>
            {job.exitCode !== null ? `退出码 ${job.exitCode}` : ""}
            {job.exitCode !== null && job.error ? "，" : ""}
            {job.error ?? ""}
          </div>
        )}
      </div>
      <div className="text-[11.5px] tabular-nums text-ink-3">{jobTimeText(job, now)}</div>
      <div className="flex items-center justify-start lg:justify-end">
        {live ? (
          <Button
            size="xs"
            variant="danger"
            icon={X}
            iconClassName={busy ? "opacity-40" : undefined}
            disabled={why !== null}
            onClick={() => onCancel(job)}
            title={why ?? (job.status === "running" ? "终止正在运行的任务（需确认）" : "移出队列（需确认）")}
            data-testid="colab-job-cancel"
          >
            取消
          </Button>
        ) : (
          <span className="text-[11px] text-ink-4">{job.status === "completed" ? "已完成" : "已结束"}</span>
        )}
      </div>
    </li>
  );
}

// ── Dialogs ──────────────────────────────────────────────────────────────────

function Field({ label, hint, error, children }: { label: string; hint?: React.ReactNode; error?: string; children: React.ReactNode }) {
  return (
    <label className="block min-w-0">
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

function SelectBox({
  value,
  onChange,
  ariaLabel,
  testId,
  children,
}: {
  value: string;
  onChange: (v: string) => void;
  ariaLabel: string;
  testId?: string;
  children: React.ReactNode;
}) {
  return (
    <span className="relative block">
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-label={ariaLabel}
        data-testid={testId}
        className={cn(INPUT, "cursor-pointer appearance-none pr-8")}
      >
        {children}
      </select>
      <ChevronDown aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-3" />
    </span>
  );
}

function GpuOptions() {
  return (
    <>
      <option value="">无 GPU（CPU 运行时）</option>
      {COLAB_GPU_CHOICES.map((g) => (
        <option key={g} value={g}>
          {g}
        </option>
      ))}
    </>
  );
}

function defaultAccountOf(status: ColabStatus): string {
  const authorized = status.accounts.filter((a) => a.hasToken);
  if (status.defaultAccount && authorized.some((a) => a.name === status.defaultAccount)) return status.defaultAccount;
  return authorized[0]?.name ?? status.defaultAccount ?? "";
}

function FullAccountNote({ occ }: { occ: AccountOccupancy | undefined }) {
  if (!occ || !accountFull(occ)) return null;
  return (
    <div data-tone="warn" className="flex items-start gap-1.5 rounded-lg bg-warn/[0.06] px-2.5 py-2 text-[11.5px] leading-snug text-ink-2 ring-1 ring-inset ring-warn/25">
      <TriangleAlert className="mt-px size-3.5 shrink-0 text-warn" />
      <span>
        账号 <b className="font-medium text-ink">{occ.name}</b> 已有 {occ.active}/{occ.limit} 个活动运行时：新会话会被拒绝
        （CONCURRENCY_LIMIT_EXCEEDED），pooled 任务会排队等待。
      </span>
    </div>
  );
}

function DialogHead({ title, sub, onClose, busy }: { title: string; sub: string; onClose: () => void; busy: boolean }) {
  return (
    <div className="flex items-start gap-3">
      <div className="min-w-0 flex-1">
        <DialogTitle className="text-[15px] font-semibold tracking-[-0.01em] text-ink">{title}</DialogTitle>
        <p className="mt-1 text-[12px] leading-relaxed text-ink-3">{sub}</p>
      </div>
      <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} disabled={busy} aria-label="关闭（Esc）" />
    </div>
  );
}

function StartDialog({
  open,
  status,
  occupancy,
  onClose,
  onDone,
}: {
  open: boolean;
  status: ColabStatus;
  occupancy: AccountOccupancy[];
  onClose: () => void;
  onDone: () => void;
}) {
  const [account, setAccount] = useState("");
  const [gpu, setGpu] = useState<string>("T4");
  const [highMem, setHighMem] = useState(false);
  const [pooled, setPooled] = useState(true);
  const [busy, setBusy] = useState(false);
  const authorized = status.accounts.filter((a) => a.hasToken);
  const fallbackAccount = defaultAccountOf(status);

  useEffect(() => {
    if (!open) return;
    setAccount(fallbackAccount);
    setBusy(false);
  }, [open, fallbackAccount]);

  const idle = status.scheduler?.defaultIdleTimeoutSeconds ?? null;
  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    try {
      const s = await api.startColabSession(buildColabStart({ gpu, account, highMem, pooled }));
      toast.push({
        tone: "ok",
        text: `已启动会话 ${s.name}`,
        detail: pooled ? "已登记到共享池，pooled 任务会排队复用这个运行时" : "可在会话列表复制 SSH ProxyCommand",
      });
      onDone();
      onClose();
    } catch (err) {
      toast.push({ tone: "crit", text: "启动 Colab 会话失败", detail: colabErrorText(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} className="max-w-[480px]" testId="colab-start-dialog">
      <DialogHead title="启动 Colab 会话" sub="在 Hub 上执行 colab new：先过 CCU 守卫与账号运行时上限，成功后立即计 CCU。" onClose={onClose} busy={busy} />
      <form onSubmit={(e) => void submit(e)} className="mt-4 space-y-3">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="账号">
            <SelectBox value={account} onChange={setAccount} ariaLabel="Colab 账号" testId="colab-start-account">
              {authorized.map((a) => (
                <option key={a.name} value={a.name}>
                  {a.name}
                </option>
              ))}
            </SelectBox>
          </Field>
          <Field label="加速器">
            <SelectBox value={gpu} onChange={setGpu} ariaLabel="GPU 型号" testId="colab-start-gpu">
              <GpuOptions />
            </SelectBox>
          </Field>
        </div>
        <label className="flex items-start gap-2 text-[12px] text-ink-2">
          <input type="checkbox" checked={pooled} onChange={(e) => setPooled(e.target.checked)} className="mt-0.5 size-3.5 accent-[var(--color-accent)]" />
          <span>
            登记到共享池
            <span className="block text-[11px] text-ink-3">
              pooled 任务排队复用这个运行时{idle !== null ? `，空闲 ${Math.round(idle)} 秒后自动停止` : "，空闲超时后自动停止"}
            </span>
          </span>
        </label>
        <label className="flex items-start gap-2 text-[12px] text-ink-2">
          <input type="checkbox" checked={highMem} onChange={(e) => setHighMem(e.target.checked)} className="mt-0.5 size-3.5 accent-[var(--color-accent)]" />
          <span>
            High-RAM
            <span className="block text-[11px] text-ink-3">更大内存的运行时，消耗更多 CCU</span>
          </span>
        </label>
        <FullAccountNote occ={occupancy.find((o) => o.name === account)} />
        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          <Button variant="ghost" size="md" onClick={onClose} disabled={busy}>
            取消
          </Button>
          <Button type="submit" variant="primary" size="md" icon={Play} disabled={busy || !account}>
            {busy ? "启动中…" : "启动会话"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function SubmitDialog({
  open,
  status,
  occupancy,
  onClose,
  onDone,
}: {
  open: boolean;
  status: ColabStatus;
  occupancy: AccountOccupancy[];
  onClose: () => void;
  onDone: () => void;
}) {
  const fallbackAccount = defaultAccountOf(status);
  const [form, setForm] = useState<ColabSubmitForm>({ mode: "pooled", command: "", gpu: "T4", account: fallbackAccount });
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const authorized = status.accounts.filter((a) => a.hasToken);

  useEffect(() => {
    if (!open) return;
    setForm((f) => ({ ...f, command: "", account: fallbackAccount }));
    setTouched(false);
    setBusy(false);
  }, [open, fallbackAccount]);

  const errors = validateColabSubmit(form);
  const valid = Object.keys(errors).length === 0;
  const set = (patch: Partial<ColabSubmitForm>) => setForm((f) => ({ ...f, ...patch }));

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setTouched(true);
    if (!valid || busy) return;
    setBusy(true);
    try {
      const job = await api.submitColabJob(buildColabSubmit(form));
      toast.push({
        tone: "ok",
        text: `已提交 ${job.name}`,
        detail: job.status === "queued" ? "排队中：同账号的运行时空闲后按先进先出执行" : "已开始执行",
      });
      onDone();
      onClose();
    } catch (err) {
      toast.push({ tone: "crit", text: "提交 Colab 任务失败", detail: colabErrorText(err) });
    } finally {
      setBusy(false);
    }
  };

  const pooled = form.mode === "pooled";
  const accountLimit = occupancy.find((o) => o.name === form.account)?.limit ?? effectiveMaxConcurrent(status, form.account || null);
  const sub =
    accountLimit === null
      ? "任务进入所选账号的队列，达到该账号的并发上限后排队等待。"
      : `任务进入所选账号的队列：该账号并发上限 ${accountLimit}，超出后按先进先出排队等待。`;
  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} className="max-w-[560px]" testId="colab-submit-dialog">
      <DialogHead title="提交 Colab 任务" sub={sub} onClose={onClose} busy={busy} />
      <form onSubmit={(e) => void submit(e)} className="mt-4 space-y-3">
        <div>
          <Segmented<ColabJobMode>
            id="colab-mode"
            ariaLabel="Colab 任务模式"
            value={form.mode}
            onChange={(mode) => set({ mode })}
            options={MODE_OPTIONS}
            stretch
          />
          <p className="mt-1.5 text-[11px] leading-snug text-ink-3">
            {pooled
              ? "在账号的共享运行时上用 colab ssh 执行 Shell 命令：优先复用同配置的空闲运行时，没有则新建。"
              : "代码写入临时 .py 由 colab run 执行，结束即释放；启动前会停掉该账号空闲的共享运行时。"}
          </p>
        </div>
        <Field label={pooled ? "Shell 命令" : "Python 代码"} error={touched ? errors.command : undefined}>
          <textarea
            value={form.command}
            onChange={(e) => set({ command: e.target.value })}
            rows={4}
            spellCheck={false}
            autoComplete="off"
            placeholder={pooled ? "python train.py --epochs 3" : 'import torch\nprint(torch.cuda.get_device_name(0))'}
            data-testid="colab-submit-command"
            className={cn(INPUT, "h-auto min-h-[5.5rem] resize-y py-2 font-mono leading-relaxed")}
          />
        </Field>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="加速器" error={touched ? errors.gpu : undefined}>
            <SelectBox value={form.gpu} onChange={(gpu) => set({ gpu })} ariaLabel="GPU 型号" testId="colab-submit-gpu">
              <GpuOptions />
            </SelectBox>
          </Field>
          <Field label="账号" error={touched ? errors.account : undefined}>
            <SelectBox value={form.account} onChange={(account) => set({ account })} ariaLabel="Colab 账号" testId="colab-submit-account">
              {authorized.map((a) => (
                <option key={a.name} value={a.name}>
                  {a.name}
                </option>
              ))}
            </SelectBox>
          </Field>
        </div>
        <FullAccountNote occ={occupancy.find((o) => o.name === form.account)} />
        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          <Button variant="ghost" size="md" onClick={onClose} disabled={busy}>
            取消
          </Button>
          <Button type="submit" variant="primary" size="md" icon={Rocket} disabled={busy || (touched && !valid)}>
            {busy ? "提交中…" : "提交任务"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
