import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import {
  ArrowRightLeft,
  Ban,
  Cpu,
  Ghost,
  Grid2x2,
  History,
  Laptop,
  Lock,
  MapPin,
  Monitor,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  Server,
  Terminal,
  TriangleAlert,
  Undo2,
  User,
  UserX,
  Users,
  Workflow,
  Wrench,
  X,
} from "lucide-react";
import { SlotErrorBoundary } from "../../components/ErrorBoundary";
import { HistoryChart, type ChartSeries } from "../../components/HistoryChart";
import { MetricBar } from "../../components/MetricBar";
import { NodeZoneStorage } from "../../components/ZoneStorage";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { StatusDot } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api, ApiError, errorText } from "../../lib/api";
import { lockBodyScroll } from "../../lib/body-scroll-lock";
import {
  featureKind,
  featureLabel,
  featureTitle,
  gpuRole,
  nodeZone,
  normalizeSlurmStates,
  SLURM_DOWN_STATES,
  slurmIndexText,
  slurmNodeName,
  sortFeatures,
  zoneLabel,
  type GpuRole,
  type ZoneLabels,
} from "../../lib/fleet";
import {
  formatBytesGiB,
  formatDuration,
  formatMiB,
  formatTime,
  formatWatts,
  percentOf,
  serverNow,
  TEMP_HOT_C,
} from "../../lib/format";
import {
  downsample,
  HISTORY_RANGES,
  LIVE_WINDOW_MS,
  mergeHistory,
  RANGE_LABEL,
  RANGE_MS,
  type HistoryRange,
} from "../../lib/history";
import { press, spring } from "../../lib/motion";
import { gpuColor, MEASURE } from "../../lib/palette";
import { SlotRenderBridge, uiRegistry, type AppRuntimeContext, type NodeSlotProps } from "../../lib/plugin-registry";
import { useCoarseClock } from "../../lib/use-clock";
import { usePolling } from "../../lib/use-polling";
import { useZoneLabels } from "../../lib/zone-labels";
import { cn } from "../../lib/utils";
import type { GpuMetric, HistoryPoint, NodeSnapshot, PluginStatuses, SlurmJob } from "../../types";
import { canManualReclaim, describeGpuBorrow, formatReclaimMs } from "../jobs/preemption-model";
import { GpuVramBar } from "./GpuMatrix";
import { IdleChip, TempReadout, TONE_TEXT } from "./NodeCard";
import {
  canCopySsh,
  cleanSlurmReason,
  deriveNodeStatus,
  externalThresholdText,
  gpuView,
  hasSshCpuTelemetry,
  isStreamFrozen,
  LEVEL_LABEL,
  modelSummary,
  nodeAgg,
  nodeTarget,
  slurmEmptyGpuText,
  slurmHostCapacityText,
  slurmModelSummary,
  sortedGpus,
  VRAM_CRIT_PCT,
  VRAM_FULL_PCT,
  type GpuView,
  type NodeStatus,
} from "./node-state";
import { NODE_STATE_ICON } from "./node-status-icons";

interface NodeDrawerProps {
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  onClose: () => void;
}

const CORE_TABS = [
  { id: "overview", label: "概览" },
  { id: "trends", label: "趋势" },
] as const;

export const NodeDrawer: React.FC<NodeDrawerProps> = ({ node, ctx, onClose }) => {
  const titleId = useId();
  const extraTabs = useMemo(() => uiRegistry.getSlotItems<NodeSlotProps>("node-detail-tabs"), []);
  const tabs = useMemo(
    () => [...CORE_TABS, ...extraTabs.map((t) => ({ id: t.id, label: t.tabLabel ?? t.id }))],
    [extraTabs]
  );
  const [activeTab, setActiveTab] = useState<string>("overview");
  // Coarse hub-clock "now" (stops while the tab is hidden): `updatedAt` / `idleSince` are hub stamps.
  const browserNow = useCoarseClock(5000);
  const now = serverNow(ctx.serverOffsetMs, browserNow);
  const zoneLabels = useZoneLabels(ctx.snapshot?.zoneLabels);
  const closeRef = useRef<HTMLButtonElement>(null);

  const frozen = isStreamFrozen(ctx);
  const status = deriveNodeStatus(node, now, frozen);

  // ── Escape to close, body scroll lock, focus management (mount-only; SSE ticks must not re-run it) ──
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    // Shared ref-counted lock: closing the drawer with a ConfirmDialog still open must not leave
    // <body> stuck at overflow:hidden.
    const unlockScroll = lockBodyScroll();
    closeRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCloseRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      unlockScroll();
      prevFocus?.focus({ preventScroll: true });
    };
  }, []);

  const activeExtra = extraTabs.find((t) => t.id === activeTab);

  // Portal to <body>: no transformed ancestor may trap the fixed sheet.
  return createPortal(
    <>
      {/* Solid translucent overlay — no backdrop blur (a full-screen blur repaints every frame). */}
      <motion.div
        key="drawer-backdrop"
        className="fixed inset-0 z-40"
        style={{ backgroundColor: "var(--gh-overlay)" }}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.2 }}
        onClick={onClose}
        aria-hidden="true"
      />

      <motion.aside
        key="drawer-sheet"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="fixed inset-y-0 right-0 z-50 flex w-full max-w-[820px] flex-col border-l border-line-strong bg-surface shadow-sheet"
        initial={{ x: "100%" }}
        animate={{ x: 0 }}
        exit={{ x: "100%" }}
        transition={spring.sheet}
      >
        <DrawerHeader node={node} status={status} titleId={titleId} closeRef={closeRef} onClose={onClose} zoneLabels={zoneLabels} />

        {/* ── Tabs (core + plugin node-detail-tabs) ────────── */}
        <LayoutGroup id="drawer-tabs">
          <nav
            role="tablist"
            aria-label="节点详情"
            className="scrollbar-none flex shrink-0 items-center gap-1 overflow-x-auto border-b border-line px-3 sm:px-4"
          >
            {tabs.map((tab) => {
              const active = tab.id === activeTab;
              return (
                <motion.button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  whileTap={press}
                  onClick={() => setActiveTab(tab.id)}
                  className={cn(
                    "relative whitespace-nowrap px-3 py-2.5 text-[12.5px] font-medium transition-colors",
                    active ? "text-ink" : "text-ink-3 hover:text-ink-2"
                  )}
                >
                  {tab.label}
                  {active && (
                    <motion.span
                      layoutId="drawer-tab-indicator"
                      transition={spring.pill}
                      className="absolute inset-x-2 -bottom-px h-0.5 rounded-full bg-ink"
                    />
                  )}
                </motion.button>
              );
            })}
          </nav>
        </LayoutGroup>

        {/* ── Body ─────────────────────────────────────────── */}
        <div className="relative flex-1 overflow-y-auto overscroll-contain">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={activeTab}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16, ease: "easeOut" }}
              className="space-y-4 p-4 sm:p-5"
            >
              {activeTab === "trends" ? (
                <TrendsPanel node={node} ctx={ctx} frozen={frozen} />
              ) : activeTab === "overview" || !activeExtra ? (
                <OverviewPanel node={node} ctx={ctx} status={status} frozen={frozen} now={now} zoneLabels={zoneLabels} />
              ) : (
                <SlotErrorBoundary resetKey={`${node.id}:${activeExtra.id}`} scopeLabel={`node-detail-tabs:${activeExtra.id}`}>
                  <SlotRenderBridge item={activeExtra} props={{ node }} ctx={ctx} />
                </SlotErrorBoundary>
              )}
            </motion.div>
          </AnimatePresence>
        </div>
      </motion.aside>
    </>,
    document.body
  );
};

// ─────────────────────────────────────────────────────────────────────────────
// Header — Beszel-style meta line: icon + text, hairline separators, no pill soup
// ─────────────────────────────────────────────────────────────────────────────

function DrawerHeader({
  node,
  status,
  titleId,
  closeRef,
  onClose,
  zoneLabels,
}: {
  node: NodeSnapshot;
  status: NodeStatus;
  titleId: string;
  closeRef: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
  zoneLabels?: ZoneLabels;
}) {
  const target = nodeTarget(node);
  const gpus = sortedGpus(node);
  const OsIcon = node.os === "windows" ? Monitor : Server;

  const meta: Array<{ key: string; icon: React.ComponentType<{ className?: string }>; text: string; mono?: boolean; title?: string }> =
    [
      target.local
        ? { key: "target", icon: Laptop, text: "本机直采", title: "由 Hub 所在主机直接执行采集命令，无需 SSH" }
        : { key: "target", icon: Server, text: target.label, mono: true },
      { key: "os", icon: OsIcon, text: node.os === "windows" ? "Windows" : "Linux" },
    ];
  const models = modelSummary(gpus) || slurmModelSummary(node);
  if (models) meta.push({ key: "gpus", icon: Grid2x2, text: models });
  if (node.cpu) {
    meta.push({
      key: "cpu",
      icon: Cpu,
      text: `${Number(node.cpu.cores.toFixed(1))} 核 / ${formatBytesGiB(node.cpu.memTotalBytes)} GiB`,
    });
  } else {
    const slurmCap = slurmHostCapacityText(node);
    if (slurmCap) {
      meta.push({
        key: "cpu",
        icon: Cpu,
        text: slurmCap,
        title: "未配置 SSH 主机遥测，显示 Slurm 上报的静态容量",
      });
    }
  }
  if (node.group) meta.push({ key: "group", icon: Users, text: node.group });

  return (
    <header className="flex shrink-0 items-start gap-3 border-b border-line px-4 pb-3.5 pt-4 sm:px-5">
      <div className="min-w-0 flex-1">
        <div className="flex min-w-0 items-center gap-2.5">
          <StatusDot tone={status.tone} />
          <h2 id={titleId} className="truncate text-[16px] font-semibold tracking-[-0.015em] text-ink">
            {node.name}
          </h2>
          <span className={cn("shrink-0 text-[12px] font-medium", TONE_TEXT[status.tone])} title={status.detail}>
            {status.label}
          </span>
        </div>
        <ul className="mt-2 flex flex-wrap items-center gap-y-1.5 text-[12px] text-ink-3">
          {meta.map((m, i) => (
            <li key={m.key} className="flex min-w-0 items-center" title={m.title}>
              {i > 0 && <span aria-hidden="true" className="mx-2.5 h-3 w-px bg-line-strong" />}
              <m.icon className="mr-1.5 size-3.5 shrink-0 text-ink-4" />
              <span className={cn("truncate", m.mono && "font-mono text-[11.5px]")}>{m.text}</span>
            </li>
          ))}
        </ul>
        {canCopySsh(node) && (
          <div className="mt-2.5 flex min-w-0 items-center gap-2">
            <code className="min-w-0 truncate rounded-md bg-surface-2 px-2 py-1 font-mono text-[11px] text-ink-2 ring-1 ring-inset ring-line">
              {node.ssh?.commandHint}
            </code>
            <CopyButton value={node.ssh?.commandHint ?? ""} label="复制 SSH" title="复制 SSH 连接命令" />
          </div>
        )}
        <NodeTags node={node} zoneLabels={zoneLabels} />
      </div>
      <button
        ref={closeRef}
        type="button"
        onClick={onClose}
        aria-label="关闭详情（Esc）"
        title="关闭（Esc）"
        className="-mr-1.5 -mt-1 grid size-8 shrink-0 place-items-center rounded-lg text-ink-3 outline-none transition-colors duration-150 hover:bg-surface-3 hover:text-ink focus-visible:ring-2 focus-visible:ring-accent/50"
      >
        <X className="size-[18px]" />
      </button>
    </header>
  );
}

/**
 * One wrapped line of identity chips: zone and Slurm membership first, then the capability tags
 * the jobs picker filters on (accent = precision / interconnect), then free-form host tags.
 */
function NodeTags({ node, zoneLabels }: { node: NodeSnapshot; zoneLabels?: ZoneLabels }) {
  const zone = nodeZone(node);
  const zoneText = zoneLabel(zone, zoneLabels);
  const features = sortFeatures((node.features ?? []).filter((f) => featureKind(f) !== "zone"));
  // `idle*` → IDLE + NOT_RESPONDING, `MIXED+DRAIN` → MIXED, DRAIN: flags stripped, never shown raw.
  const slurmState = normalizeSlurmStates(node.slurmState);
  const slurmBad = slurmState.some((s) => SLURM_DOWN_STATES.has(s));
  const slurmPartial = slurmState.some((s) => s === "DRAIN" || s === "DRAINING" || s === "DRAINED" || s === "DEGRADED");
  const tags = (node.tags ?? []).filter((t) => !features.includes(t));
  return (
    <div className="mt-2.5 flex flex-wrap items-center gap-1" data-testid="drawer-tags">
      <Pill icon={MapPin} title={`调度区域：${zoneText}`}>
        {zoneText}
      </Pill>
      {/* The hub sends `slurmNode: null` for nodes Slurm does not manage: no badge for those. */}
      {Boolean(node.slurmNode) || slurmState.length > 0 ? (
        <Pill
          icon={Workflow}
          tone={slurmBad ? "crit" : slurmPartial ? "warn" : "neutral"}
          mono
          title={`Slurm 节点 ${slurmNodeName(node)}${slurmState.length ? `，状态 ${slurmState.join("+")}` : ""}${cleanSlurmReason(node.slurmReason) ? `（${cleanSlurmReason(node.slurmReason)}）` : ""}`}
        >
          {slurmNodeName(node)}
          {slurmState.length > 0 && ` / ${slurmState.join("+")}`}
        </Pill>
      ) : null}
      {features.length > 0 && <span aria-hidden="true" className="mx-1 h-3 w-px bg-line-strong" />}
      {features.map((f) => (
        <Pill key={f} tone={featureKind(f) === "capability" ? "accent" : "neutral"} title={featureTitle(f) ?? f}>
          {featureLabel(f)}
        </Pill>
      ))}
      {tags.map((t) => (
        <span key={t} className="inline-flex h-5 items-center rounded-md px-1.5 text-[10.5px] text-ink-3 ring-1 ring-inset ring-line">
          {t}
        </span>
      ))}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Overview — every per-GPU detail that was removed from the home cards
// ─────────────────────────────────────────────────────────────────────────────

/** GPU (identity, index, owner) | 算力 | 显存 | 温度 | 功耗 (+ clock / fan) | 调度 */
const DETAIL_GRID =
  "grid-cols-2 sm:grid-cols-[minmax(10.5rem,1.4fr)_minmax(4rem,0.6fr)_minmax(6.5rem,0.9fr)_3.5rem_minmax(8.5rem,1.2fr)_6.75rem]";

/**
 * A scheduler is registered and running. Unknown (plugin list not loaded yet) counts as "maybe":
 * the first request then settles it — a 404 / 503 stops the polling for good.
 */
function schedulerRunning(plugins: PluginStatuses | null): boolean {
  if (!plugins) return true;
  return (plugins.schedulers ?? []).some((p) => p.enabled && (p.status === "running" || p.status === "active"));
}

/**
 * Live Slurm queue, fetched while the drawer is open (job report progress for the owner line).
 * `enabled` is false while collection is paused or the tab is hidden — no polling behind a frozen view.
 */
function useJobIndex(enabled: boolean, manualPaused: boolean): Map<string, SlurmJob> {
  const [jobs, setJobs] = useState<Map<string, SlurmJob>>(() => new Map());
  const [stopped, setStopped] = useState(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async () => {
    try {
      const res = await api.listJobs();
      if (!mountedRef.current) return;
      setJobs(new Map((res.jobs ?? []).map((j) => [String(j.jobId), j])));
      if (res.available === false) setStopped(true); // scheduler registered but down — nothing to poll
    } catch (err: unknown) {
      // No scheduler plugin (404) or unavailable (503): stop instead of retrying.
      if (mountedRef.current && err instanceof ApiError && (err.status === 404 || err.status === 503)) {
        setStopped(true);
        return;
      }
      throw err;
    }
  }, []);

  usePolling(load, 10_000, { active: enabled && !stopped, manualPaused, immediate: true });
  return jobs;
}

function FrozenBanner({ ctx, at }: { ctx: AppRuntimeContext; at: number }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-line-strong bg-surface-2 px-3 py-2 text-[12px] text-ink-2">
      <StatusDot tone="standby" size="xs" />
      <span className="min-w-0 flex-1">
        采集已暂停，读数停在 <span className="tabular-nums">{formatTime(at)}</span>
      </span>
      {ctx.stream && (
        <Button size="xs" variant="live" icon={Play} onClick={ctx.stream.resume}>
          恢复采集
        </Button>
      )}
    </div>
  );
}

function OverviewPanel({
  node,
  ctx,
  status,
  frozen,
  now,
  zoneLabels,
}: {
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  status: NodeStatus;
  frozen: boolean;
  now: number;
  zoneLabels?: ZoneLabels;
}) {
  const gpus = sortedGpus(node);
  const agg = nodeAgg(gpus);
  const jobs = useJobIndex(schedulerRunning(ctx.plugins) && !frozen, Boolean(ctx.stream?.manualPaused));
  const isAdmin = ctx.user?.role === "admin";
  const StatusIcon = status.state === "live" && status.alert ? TriangleAlert : NODE_STATE_ICON[status.state];
  const allProcesses = gpus.flatMap((g, pos) =>
    (g.processes ?? []).map((p) => ({ ...p, gpuIndex: g.index, slot: pos, gpuTotalMiB: g.memTotalMiB }))
  );

  return (
    <>
      {frozen && <FrozenBanner ctx={ctx} at={node.updatedAt} />}

      {status.alert && (status.detail || cleanSlurmReason(node.slurmReason)) && (
        <div
          className={cn(
            "flex items-start gap-2 rounded-lg border px-3 py-2.5 text-[12px]",
            status.tone === "crit" ? "border-crit/30 bg-crit/[0.05]" : "border-warn/30 bg-warn/[0.05]"
          )}
        >
          <StatusIcon className={cn("mt-px size-4 shrink-0", TONE_TEXT[status.tone])} />
          <div className="min-w-0">
            <div className={cn("font-medium", TONE_TEXT[status.tone])}>{status.label}</div>
            {status.detail && <div className="mt-0.5 break-all font-mono text-[11px] text-ink-2">{status.detail}</div>}
            {(() => {
              const reason = cleanSlurmReason(node.slurmReason);
              if (!reason || status.detail.includes(reason)) return null;
              return <div className="mt-0.5 break-all font-mono text-[11px] text-ink-2">Slurm 原因：{reason}</div>;
            })()}
          </div>
        </div>
      )}

      {/* GPUs */}
      <section className="rounded-xl border border-line">
        <header className="flex items-center justify-between gap-3 border-b border-line px-3.5 py-2.5">
          <h3 className="text-[12.5px] font-semibold text-ink">
            GPU{" "}
            <span className="ml-1 font-normal tabular-nums text-ink-3">
              {gpus.length > 0
                ? `${gpus.length} 张`
                : typeof node.slurmGpusTotal === "number" && node.slurmGpusTotal > 0
                  ? `Slurm 上报 ${Math.round(node.slurmGpusTotal)} 张`
                  : "0 张"}
            </span>
          </h3>
          <div className="flex items-center gap-3 text-[11.5px]">
            {agg.hasPower && (
              <span className="tabular-nums text-ink-3">
                合计 <span className="text-ink-2">{formatWatts(agg.powerW)}</span>
              </span>
            )}
            <IdleChip idle={agg.idle} light={agg.light} total={agg.usable} faulty={agg.faulty} />
          </div>
        </header>
        {node.noGpu ? (
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">无 GPU 节点，仅采集 CPU / 内存</div>
        ) : gpus.length === 0 ? (
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">
            {node.channels?.gpu?.error ||
              (status.state === "slurm" ? slurmEmptyGpuText(node, status) : "等待 GPU 遥测数据接入…")}
          </div>
        ) : (
          <div className="px-3.5">
            <div className={cn("hidden gap-x-4 border-b border-line py-2 text-[11px] text-ink-4 sm:grid", DETAIL_GRID)}>
              <span>GPU 编号（物理 / Slurm）与归属</span>
              <span>算力</span>
              <span>显存</span>
              <span>温度</span>
              <span>功耗 / 频率</span>
              <span className="text-right">调度</span>
            </div>
            <ul className="divide-y divide-line" data-testid="drawer-gpu-list">
              {gpus.map((g, pos) => (
                <GpuDetailRow
                  key={g.uuid || g.index}
                  g={g}
                  node={node}
                  ctx={ctx}
                  slot={pos}
                  now={now}
                  jobs={jobs}
                  isAdmin={isAdmin}
                />
              ))}
            </ul>
          </div>
        )}
        {gpus.length > 0 && (
          <footer className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-line px-3.5 py-2 text-[11px] text-ink-4">
            <span className="inline-flex items-center gap-1">
              <Ban className="size-3" /> 手动排除：立即从 Slurm 撤下该卡，正在运行的作业不受影响
            </span>
            <span className="inline-flex items-center gap-1">
              <Lock className="size-3" /> 故障屏蔽卡不可自动恢复，需在「插件与节点」修改主机配置
            </span>
          </footer>
        )}
      </section>

      {/* Host */}
      {node.cpu ? (
        <section className="rounded-xl border border-line px-3.5 py-3">
          <h3 className="mb-2.5 text-[12.5px] font-semibold text-ink">主机资源</h3>
          <div className="grid grid-cols-2 gap-x-5 gap-y-3 sm:grid-cols-4">
            <HostReadout label="CPU">
              {node.cpu.usedCores.toFixed(1)}
              <span className="text-ink-3"> / {Number(node.cpu.cores.toFixed(1))} 核</span>
              <MetricBar percent={percentOf(node.cpu.usedCores, node.cpu.cores)} className="mt-1.5" label="CPU 占用" />
            </HostReadout>
            <HostReadout label="物理内存">
              {formatBytesGiB(node.cpu.memUsedBytes)}
              <span className="text-ink-3"> / {formatBytesGiB(node.cpu.memTotalBytes)} GiB</span>
              <MetricBar
                percent={percentOf(node.cpu.memUsedBytes, node.cpu.memTotalBytes)}
                className="mt-1.5"
                label="内存占用"
              />
            </HostReadout>
            <HostReadout label="1 分钟负载">{node.cpu.load1}</HostReadout>
            <HostReadout label="运行环境">{node.cpu.isContainer ? "容器 (cgroup)" : "宿主机"}</HostReadout>
          </div>
        </section>
      ) : !hasSshCpuTelemetry(node) && slurmHostCapacityText(node) ? (
        <section className="rounded-xl border border-line px-3.5 py-3" data-testid="drawer-slurm-host">
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <h3 className="text-[12.5px] font-semibold text-ink">主机资源</h3>
            <span className="text-[11px] text-ink-4">Slurm 静态上报（未配置 SSH 遥测）</span>
          </div>
          <div className="grid grid-cols-2 gap-x-5 gap-y-3 sm:grid-cols-4">
            {typeof node.slurmCpusTotal === "number" && node.slurmCpusTotal > 0 && (
              <HostReadout label="CPU（Slurm）">
                {typeof node.slurmCpusAlloc === "number" && Number.isFinite(node.slurmCpusAlloc) ? (
                  <>
                    {Math.round(node.slurmCpusAlloc)}
                    <span className="text-ink-3"> / {Math.round(node.slurmCpusTotal)} 核</span>
                    <MetricBar
                      percent={percentOf(node.slurmCpusAlloc, node.slurmCpusTotal)}
                      className="mt-1.5"
                      label="Slurm CPU 分配"
                    />
                  </>
                ) : (
                  <>{Math.round(node.slurmCpusTotal)} 核</>
                )}
              </HostReadout>
            )}
            {typeof node.slurmMemTotalMiB === "number" && node.slurmMemTotalMiB > 0 && (
              <HostReadout label="物理内存（Slurm）">
                {typeof node.slurmMemFreeMiB === "number" &&
                Number.isFinite(node.slurmMemFreeMiB) &&
                node.slurmMemFreeMiB >= 0 ? (
                  <>
                    {formatMiB(Math.max(0, node.slurmMemTotalMiB - node.slurmMemFreeMiB), 0)}
                    <span className="text-ink-3"> / {Math.round(node.slurmMemTotalMiB / 1024)} GiB</span>
                    <MetricBar
                      percent={percentOf(
                        Math.max(0, node.slurmMemTotalMiB - node.slurmMemFreeMiB),
                        node.slurmMemTotalMiB
                      )}
                      className="mt-1.5"
                      label="Slurm 内存占用"
                    />
                  </>
                ) : (
                  <>{Math.round(node.slurmMemTotalMiB / 1024)} GiB</>
                )}
              </HostReadout>
            )}
          </div>
        </section>
      ) : null}

      {/* Zone shared folder (models / datasets for offline loading) */}
      <NodeZoneStorage node={node} zoneLabels={zoneLabels} />

      {/* Processes */}
      <section className="rounded-xl border border-line">
        <header className="flex items-center justify-between gap-2 border-b border-line px-3.5 py-2.5">
          <h3 className="flex items-center gap-1.5 text-[12.5px] font-semibold text-ink">
            <Terminal className="size-3.5 text-ink-4" />
            GPU 计算进程
            <span className="font-normal tabular-nums text-ink-3">{allProcesses.length}</span>
          </h3>
          <span className="text-[11px] text-ink-4">约每 10 秒刷新</span>
        </header>
        {allProcesses.length === 0 ? (
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">
            {status.state === "slurm" ? "未配置 SSH 逐卡遥测，无实时进程列表" : "当前没有运行中的 GPU 计算进程"}
          </div>
        ) : (
          <ul className="divide-y divide-line px-3.5">
            {allProcesses.map((p) => (
              <li
                key={`${p.gpuUuid}-${p.pid}`}
                className="grid grid-cols-[3.25rem_minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 py-2 sm:grid-cols-[3.25rem_minmax(0,1fr)_5rem_8rem]"
              >
                <span className="inline-flex h-5 w-fit items-center gap-1.5 rounded bg-surface-2 pl-1 pr-1.5 text-[11px] font-medium text-ink-2 ring-1 ring-inset ring-line">
                  <span className="h-3 w-[3px] rounded-full" style={{ backgroundColor: gpuColor(p.slot) }} />
                  GPU{p.gpuIndex}
                </span>
                <div className="min-w-0">
                  <div className="truncate font-mono text-[12px] text-ink">{p.name}</div>
                  {p.fullName && p.fullName !== p.name && (
                    <div className="truncate font-mono text-[10.5px] text-ink-4" title={p.fullName}>
                      {p.fullName}
                    </div>
                  )}
                </div>
                <span className="text-right font-mono text-[11px] tabular-nums text-ink-3 sm:text-left">PID {p.pid}</span>
                <div className="col-span-3 sm:col-span-1">
                  <div className="mb-1 text-right text-[11.5px] tabular-nums text-ink">
                    {formatMiB(p.usedMiB)} <span className="text-ink-3">GiB</span>
                  </div>
                  <MetricBar percent={percentOf(p.usedMiB, p.gpuTotalMiB)} tone="neutral" label={`${p.name} 显存占比`} />
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}

function HostReadout({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] text-ink-3">{label}</div>
      <div className="mt-0.5 text-[13px] tabular-nums text-ink">{children}</div>
    </div>
  );
}

interface GpuRowProps {
  g: GpuMetric;
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  slot: number;
  now: number;
  jobs: Map<string, SlurmJob>;
  isAdmin: boolean;
}

function GpuDetailRow({ g, node, ctx, slot, now, jobs, isAdmin }: GpuRowProps) {
  const v = gpuView(g);
  const role = gpuRole(g);
  const faulty = v.mask === "fault";
  const job = role.job ? jobs.get(role.job.id) : undefined;

  return (
    <li
      data-gpu-index={g.index}
      className={cn("grid items-center gap-x-4 gap-y-2 py-2.5 text-[12px]", DETAIL_GRID, faulty && "opacity-90")}
    >
      <div className="col-span-2 flex min-w-0 items-center gap-2.5 sm:col-span-1">
        <GpuVramBar
          memPct={v.memPct}
          level={v.level}
          idle={v.idle}
          light={v.light}
          vramFull={v.vramFull}
          hot={v.hot}
          mask={v.mask}
          rogue={v.rogue}
          zombie={v.zombie}
          borrow={v.borrow}
          marks
          className="h-9 w-6 shrink-0"
        />
        <div className="min-w-0 flex-1">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              aria-hidden="true"
              className="h-2.5 w-[3px] shrink-0 rounded-full"
              style={{ backgroundColor: gpuColor(slot) }}
              title="与趋势图中的线条颜色一致"
            />
            <span className={cn("shrink-0 font-medium", faulty ? "text-ink-3" : "text-ink")}>GPU {g.index}</span>
            <span className="truncate text-ink-3" title={g.name}>
              {v.model}
            </span>
          </div>
          <div
            className="mt-0.5 font-mono text-[10.5px] tabular-nums text-ink-4"
            title="物理编号 = nvidia-smi 顺序；Slurm 编号 = GRES 中的序号（故障屏蔽卡不纳管，不占 Slurm 编号）"
          >
            物理 #{g.index} / Slurm {slurmIndexText(g)}
          </div>
          <OwnerLine g={g} v={v} role={role} job={job} now={now} thresholdText={externalThresholdText(ctx.snapshot?.externalThreshold)} />
        </div>
      </div>

      {faulty ? (
        <div className="col-span-2 flex min-w-0 items-center gap-2 rounded-md bg-crit/[0.05] px-2.5 py-1.5 text-[11.5px] text-ink-2 ring-1 ring-inset ring-crit/20 sm:col-span-4">
          <Wrench className="size-3.5 shrink-0 text-crit" />
          <span className="flex min-w-0 items-baseline gap-1">
            <b className="shrink-0 whitespace-nowrap font-medium text-crit">故障屏蔽</b>
            <span className="min-w-0 truncate text-ink-3" title="不参与调度、告警与空闲统计，读数不再展示">
              不参与调度、告警与空闲统计，读数不再展示
            </span>
          </span>
        </div>
      ) : (
        <>
          <div className="min-w-0">
            <div className="mb-1 tabular-nums text-ink">
              {v.util}%<span className="ml-1 text-[11px] text-ink-4 sm:hidden">算力</span>
            </div>
            <MetricBar percent={v.util} tone="load" label={`GPU ${g.index} 算力`} />
          </div>

          <div className="min-w-0">
            <div className={cn("mb-1 truncate tabular-nums", v.vramFull ? "text-warn" : "text-ink")}>
              {formatMiB(g.memUsedMiB)}
              <span className="text-ink-3"> / {formatMiB(g.memTotalMiB, 0)} GiB</span>
            </div>
            <MetricBar percent={v.memPct} tone="auto" warnAt={VRAM_FULL_PCT} critAt={VRAM_CRIT_PCT} label={`GPU ${g.index} 显存`} />
          </div>

          {/* Mobile: one wrapped line of vitals; ≥ sm: temperature and power become grid columns. */}
          <div className="col-span-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-ink-2 sm:contents">
            <TempReadout tempC={g.tempC} />
            <div className="min-w-0 tabular-nums">
              <div>
                {g.powerW !== null ? Math.round(g.powerW) : "-"}
                <span className="text-ink-4">{g.powerLimitW ? ` / ${Math.round(g.powerLimitW)} W` : " W"}</span>
              </div>
              <div className="mt-0.5 truncate text-[10.5px] text-ink-4" title="核心频率 / P-State / 风扇">
                {g.clockGrMHz !== null ? `${Math.round(g.clockGrMHz)}MHz` : "-"}
                {g.pstate ? ` / ${g.pstate}` : ""}
                {g.fanPct !== null ? ` / 风扇${Math.round(g.fanPct)}%` : ""}
              </div>
            </div>
          </div>
        </>
      )}

      <div className="col-span-2 flex justify-end sm:col-span-1">
        <ScheduleAction g={g} role={role} node={node} ctx={ctx} isAdmin={isAdmin} />
      </div>

      {/* A fault-masked card never shows a (stale) borrow overlay — same rule as the matrix cell mark. */}
      {v.borrow && <BorrowStrip g={g} node={node} ctx={ctx} isAdmin={isAdmin} />}
    </li>
  );
}

/**
 * Borrowed / returning card: the hover peek's borrow details as one full-width static line, so
 * touch users see them too (borrower, original owner job + idle streak, last return latency).
 * Admins get a confirm-guarded "手动归还" while the card is borrowed (not while it is returning).
 */
function BorrowStrip({ g, node, ctx, isAdmin }: { g: GpuMetric; node: NodeSnapshot; ctx: AppRuntimeContext; isAdmin: boolean }) {
  const b = describeGpuBorrow(g.preemption);
  if (!b) return null;
  const returning = b.badge.kind === "reclaiming";
  const Icon = returning ? Undo2 : ArrowRightLeft;
  return (
    <div
      data-testid="drawer-borrow"
      data-preemption-state={b.badge.state}
      className="col-span-full flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 rounded-md bg-accent/[0.05] px-2.5 py-1.5 text-[11.5px] text-ink-2 ring-1 ring-inset ring-accent/20"
    >
      <Icon className="size-3.5 shrink-0 text-accent" aria-hidden="true" />
      <span className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-1.5 gap-y-0.5">
        <b className="shrink-0 whitespace-nowrap font-medium text-accent">{returning ? "归还中" : "借卡中"}</b>
        <span className="min-w-0 break-all font-medium text-ink">{b.borrower}</span>
        {b.borrowerId && b.borrowerId !== b.borrower ? (
          <span className="font-mono text-[10.5px] text-ink-3">{b.borrowerId}</span>
        ) : null}
        {b.ownerJobId ? (
          <span className="whitespace-nowrap text-ink-3">
            原作业 <span className="font-mono text-ink-2">#{b.ownerJobId}</span>
            {b.idle ? (
              <>
                {" "}
                已空载 <span className="tabular-nums text-ink-2">{b.idle}</span>
              </>
            ) : null}
          </span>
        ) : (
          <>
            <span className="whitespace-nowrap text-ink-3">借用空闲卡</span>
            <span className="whitespace-nowrap text-ink-4">Slurm 作业到达即归还</span>
          </>
        )}
        {b.lastReclaim ? (
          <span className="whitespace-nowrap text-ink-3">
            上次归还 <span className="tabular-nums text-ink-2">{b.lastReclaim}</span>
          </span>
        ) : null}
      </span>
      {isAdmin && canManualReclaim(g.preemption) && (
        <ReclaimAction g={g} node={node} ctx={ctx} borrower={b.borrower} ownerJobId={b.ownerJobId} />
      )}
    </div>
  );
}

/** Admin "手动归还": freeze the borrower now and hand the card back (`POST /api/preemption/reclaim`). */
function ReclaimAction({
  g,
  node,
  ctx,
  borrower,
  ownerJobId,
}: {
  g: GpuMetric;
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  borrower: string;
  ownerJobId: string | null;
}) {
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  // The drawer may close while the daemon is still freezing the borrower.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const where = `${node.name} GPU ${g.index}`;
  const refreshSnapshot = ctx.refreshSnapshot;

  const run = async () => {
    setBusy(true);
    try {
      const res = await api.reclaimPreemptGpu(node.id, g.index, "web_ui");
      const took = formatReclaimMs(res.durationMs);
      toast.push(
        res.reclaimed
          ? {
              tone: "ok",
              text: `已归还 ${where}`,
              detail: `${took ? `用时 ${took}，` : ""}借卡任务已冻结到主机内存，卡再次空闲时自动恢复`,
            }
          : res.error
            ? {
                tone: "crit",
                text: `手动归还失败：${res.error === "owner_restore_failed" ? "原任务显存恢复失败，已保持安全拦截" : res.error}`,
                detail: where,
              }
            : { tone: "info", text: `${where} 无需归还`, detail: "这张卡当前没有借卡任务（可能刚结束或已被归还）" }
      );
      if (mountedRef.current) setConfirm(false);
      await refreshSnapshot();
    } catch (err) {
      const isRestoreFail = err instanceof ApiError && err.code === "OWNER_RESTORE_FAILED";
      toast.push({
        tone: "crit",
        text: isRestoreFail
          ? "手动归还失败：原任务显存恢复失败，已保持安全拦截"
          : `归还 ${where} 失败`,
        detail: isRestoreFail ? where : errorText(err),
      });
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  return (
    <>
      <Button
        size="xs"
        variant="secondary"
        icon={Undo2}
        iconClassName={busy ? "opacity-40" : undefined}
        disabled={busy}
        onClick={() => setConfirm(true)}
        title="立即冻结借卡任务并把这张卡还给原任务 / Slurm"
        data-testid="drawer-reclaim-button"
        className="ml-auto"
      >
        手动归还
      </Button>
      <ConfirmDialog
        open={confirm}
        title={`手动归还 ${where}？`}
        consequence={
          <>
            借卡任务 <b className="font-medium text-ink">{borrower}</b> 会被立即冻结（显存转存到主机内存），这张卡随即还给
            {ownerJobId ? (
              <>
                原作业 <span className="font-mono">#{ownerJobId}</span>
              </>
            ) : (
              " Slurm"
            )}
            。任务不会被结束，卡再次空闲时自动恢复运行。
          </>
        }
        confirmLabel="手动归还"
        busy={busy}
        onConfirm={() => void run()}
        onClose={() => setConfirm(false)}
      />
    </>
  );
}

/**
 * Who holds the card, in one or two short lines: fault / exclusion / Slurm job (+ report) / rogue /
 * light-occupied / zombie / idle.
 */
function OwnerLine({
  g,
  v,
  role,
  job,
  now,
  thresholdText,
}: {
  g: GpuMetric;
  v: GpuView;
  role: GpuRole;
  job: SlurmJob | undefined;
  now: number;
  /** External-process availability threshold in words (`externalThresholdText`). */
  thresholdText: string;
}) {
  const procs = g.processes ?? [];
  const line = "mt-0.5 flex min-w-0 items-center gap-1 text-[11px]";
  const report = job?.report ?? null;
  const progress = typeof report?.progress === "number" ? Math.max(0, Math.min(100, report.progress)) : null;

  let primary: React.ReactNode;
  if (v.mask === "fault") {
    primary = (
      <div className={cn(line, "text-crit")}>
        <Wrench className="size-3 shrink-0" />
        <span className="truncate" title={role.reasonText}>
          {role.staticMask ? "主机配置屏蔽" : "硬件故障"}：{role.reasonText || "hardware_fault"}
        </span>
      </div>
    );
  } else if (v.mask === "manual") {
    primary = (
      <div className={cn(line, "text-ink-2")}>
        <Ban className="size-3 shrink-0 text-ink-3" />
        <span className="truncate" title={role.reasonText}>
          已手动排除：{role.reasonText || "manual"}
        </span>
      </div>
    );
  } else if (role.job) {
    primary = (
      <div className={cn(line, "text-ink-2")} title={`Slurm 作业 #${role.job.id} ${role.job.name}${role.job.user ? `（${role.job.user}）` : ""}`}>
        <Workflow className="size-3 shrink-0 text-ink-3" />
        <span className="shrink-0 font-mono text-ink-3">#{role.job.id}</span>
        <span className="truncate">{role.job.name || "未命名作业"}</span>
        {role.job.user && <span className="shrink-0 text-ink-3">{role.job.user}</span>}
      </div>
    );
  } else if (role.rogue) {
    primary = (
      <div className={cn(line, "text-warn")} title="未经 Slurm 分配就在占用这张卡的进程">
        <UserX className="size-3 shrink-0" />
        <span className="truncate">
          野进程（{role.rogueUser ?? "未知用户"}）
          {role.roguePids.length > 0 && `，PID ${role.roguePids.join(", ")}`}
        </span>
      </div>
    );
  } else if (role.lightOccupied) {
    // Neutral: an external process sits within the availability threshold, Slurm may still use the card.
    const who = [
      role.lightProcess,
      role.lightPids.length ? `(PID ${role.lightPids.join(", ")})` : null,
      role.lightUser ? `/ ${role.lightUser}` : null,
    ]
      .filter(Boolean)
      .join(" ");
    primary = (
      <div data-testid="drawer-light" title={`可用阈值：${thresholdText}`}>
        <div className={cn(line, "text-ink-2")}>
          <User className="size-3 shrink-0 text-ink-3" />
          <span className="truncate">
            轻占用{role.freeMiB !== null ? `，剩 ${formatMiB(role.freeMiB)} GiB` : ""}
            {who ? <>，<span className="font-mono text-ink-3">{who}</span></> : null}
          </span>
        </div>
        <div className={cn(line, "text-ink-3")}>
          <span className="truncate">达可用阈值，允许 Slurm 调度（不触发无感借卡）</span>
        </div>
      </div>
    );
  } else if (g.owner?.source === "preempt_borrower") {
    // Drain guard exempted a managed borrower on a Slurm-free card: not a rogue, still schedulable.
    const pids = g.owner.pids ?? [];
    primary = (
      <div className={cn(line, "text-ink-2")} title="rexp-preemptd 管理的借卡进程；Slurm 仍视此卡为空闲，作业到达即归还">
        <ArrowRightLeft className="size-3 shrink-0 text-accent" />
        <span className="truncate">
          借卡任务临时占用，Slurm 可调度{pids.length > 0 && `，PID ${pids.join(", ")}`}
        </span>
      </div>
    );
  } else if (v.idle) {
    const idleMs = g.idleSince ? Math.max(0, now - g.idleSince) : 0;
    primary = <div className={cn(line, "text-ok")}>空闲 {formatDuration(idleMs)}</div>;
  } else {
    primary = (
      <div className={cn(line, "text-ink-3")}>
        <span className="truncate">
          {procs.length > 0 ? `${procs[0].name}${procs.length > 1 ? ` 等 ${procs.length} 个进程` : ""}` : LEVEL_LABEL[v.level]}
        </span>
      </div>
    );
  }

  return (
    <>
      {primary}
      {v.zombie && (
        <div className={cn(line, "text-warn")} title="占着显存，但连续 30 分钟以上几乎没有算力">
          <Ghost className="size-3 shrink-0" />
          <span className="truncate">僵尸卡：{Math.round(v.stalledMinutes)} 分钟无算力</span>
        </div>
      )}
      {role.job && progress !== null && (
        <div className="mt-1 flex min-w-0 items-center gap-2 text-[10.5px] text-ink-3" title={report?.message ?? undefined}>
          <MetricBar percent={progress} tone="neutral" label={`作业 #${role.job.id} 进度`} className="w-16 shrink-0" />
          <span className="shrink-0 tabular-nums text-ink-2">{Math.round(progress)}%</span>
          {report?.stage && <span className="truncate">{report.stage}</span>}
        </div>
      )}
    </>
  );
}

/**
 * In-place scheduling control. Exclude / resume are non-destructive, so they apply immediately and
 * the toast carries the inverse action as "撤销". A static host-config mask can never be resumed
 * from here; a `hardware_fault:` drain can — by an admin, after an explicit confirmation (force).
 */
function ScheduleAction({
  g,
  role,
  node,
  ctx,
  isAdmin,
}: {
  g: GpuMetric;
  role: GpuRole;
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  isAdmin: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [confirmForce, setConfirmForce] = useState(false);
  // The toast's "撤销" can fire after the drawer closed: never set state on an unmounted row.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const target = slurmNodeName(node);
  const where = `${node.name} GPU ${g.index}`;
  const refreshSnapshot = ctx.refreshSnapshot;

  const run = async (action: "drain" | "resume", undo: boolean, force = false) => {
    if (mountedRef.current) setBusy(true);
    try {
      const res =
        action === "drain"
          ? await api.drainGpu(target, g.index, { reason: "web_ui", kind: "manual", indexSpace: "physical" })
          : await api.resumeGpu(target, g.index, { indexSpace: "physical", ...(force ? { force: true } : {}) });
      if (res.ok === false) throw new Error(res.message || (action === "drain" ? "排除失败" : "恢复失败"));
      const inverse = action === "drain" ? "resume" : "drain";
      toast.push({
        tone: "ok",
        text: undo ? `已撤销：${where}` : action === "drain" ? `已排除 ${where}` : force ? `已强制恢复 ${where}` : `已恢复调度 ${where}`,
        detail: undo
          ? undefined
          : action === "drain"
            ? "Slurm 不再向这张卡派发新作业；运行中的作业不受影响"
            : force
              ? "hardware_fault 标记已清除，这张卡重新进入 Slurm 可分配池"
              : "这张卡重新进入 Slurm 可分配池",
        // A forced resume of a fault drain has no automatic inverse (re-marking a fault is a decision).
        action: undo || force ? undefined : { label: "撤销", run: () => void run(inverse, true) },
      });
      if (mountedRef.current) setConfirmForce(false);
      await refreshSnapshot();
    } catch (err) {
      toast.push({
        tone: "crit",
        text: `${action === "drain" ? "排除" : force ? "强制恢复" : "恢复"} ${where} 失败`,
        detail: errorText(err),
      });
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  if (role.staticMask) {
    return (
      <Button
        size="xs"
        variant="secondary"
        icon={Lock}
        disabled
        title="主机配置中已屏蔽此卡（excludedGpus），需在「插件与节点」中修改后才会重新纳管"
      >
        不可自动恢复
      </Button>
    );
  }

  if (role.mask === "fault") {
    if (!isAdmin) {
      return (
        <Button size="xs" variant="secondary" icon={Lock} disabled title="hardware_fault 屏蔽不会被自动恢复；需管理员确认后强制恢复">
          不可自动恢复
        </Button>
      );
    }
    return (
      <>
        <Button
          size="xs"
          variant="secondary"
          icon={Lock}
          iconClassName={busy ? "opacity-40" : undefined}
          disabled={busy}
          onClick={() => setConfirmForce(true)}
          title="hardware_fault 屏蔽不会被自动恢复；确认硬件已修复后可强制恢复调度"
        >
          强制恢复（不可自动恢复）
        </Button>
        <ConfirmDialog
          open={confirmForce}
          title={`强制恢复 ${where}？`}
          consequence={
            <>
              这张卡被标记为 <b className="font-medium text-ink">hardware_fault</b>
              {role.reasonText ? <span className="font-mono text-[11.5px]">（{role.reasonText}）</span> : null}。强制恢复后 Slurm
              会立即向它派发作业；若硬件仍有故障，作业可能崩溃或产出错误结果。
            </>
          }
          confirmLabel="强制恢复"
          requireText={`GPU ${g.index}`}
          busy={busy}
          onConfirm={() => void run("resume", false, true)}
          onClose={() => setConfirmForce(false)}
        />
      </>
    );
  }

  if (!isAdmin) {
    return <span className="text-[11px] text-ink-4" title="排除 / 恢复需要管理员权限">只读</span>;
  }

  const drained = role.mask === "manual" || role.drainKind === "external";

  return drained ? (
    <Button
      size="xs"
      variant="secondary"
      icon={RotateCcw}
      iconClassName={busy ? "opacity-40" : undefined}
      disabled={busy}
      onClick={() => void run("resume", false)}
      title={
        role.drainKind === "external"
          ? "该卡因野进程被 Drain Guard 撤下；若进程仍在，下一轮巡检会再次撤下"
          : "让 Slurm 重新向这张卡派发作业"
      }
    >
      恢复调度
    </Button>
  ) : (
    <Button
      size="xs"
      variant="ghost"
      icon={Ban}
      iconClassName={busy ? "opacity-40" : undefined}
      disabled={busy}
      onClick={() => void run("drain", false)}
      title="立即从 Slurm 撤下这张卡（运行中的作业不受影响），可随时恢复"
      className="ring-1 ring-inset ring-line"
    >
      手动排除
    </Button>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Trends — live follow (right edge = now) or explicit, frozen look-back
// ─────────────────────────────────────────────────────────────────────────────

type ViewMode = "live" | "history";

const MAX_CHART_POINTS = 720;

const MODE_OPTIONS: SegmentedOption<ViewMode>[] = [
  { value: "live", label: "实时跟随", icon: Radio },
  { value: "history", label: "历史回看", icon: History },
];

const RANGE_OPTIONS: SegmentedOption<HistoryRange>[] = HISTORY_RANGES.map((r) => ({ value: r, label: r }));

interface HistoryWindow {
  nodeId: string;
  range: HistoryRange;
  points: HistoryPoint[];
  fetchedAt: number;
}

function TrendsPanel({ node, ctx, frozen }: { node: NodeSnapshot; ctx: AppRuntimeContext; frozen: boolean }) {
  // Masked cards have no readings worth charting; keep each card's identity colour (its position
  // in the full physical list, as in the overview) so a line still matches its row.
  const gpuSig = sortedGpus(node)
    .map((g) => `${g.index}:${g.excluded ? 1 : 0}:${g.drained ? 1 : 0}:${g.drainReason ?? ""}`)
    .join(",");
  const gpus = useMemo(
    () =>
      sortedGpus(node)
        .map((g, slot) => ({ g, slot }))
        .filter(({ g }) => {
          const r = gpuRole(g);
          return r.mask !== "fault" && !r.staticMask;
        }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- rebuilt only when the card set / masks change
    [gpuSig]
  );
  const offsetMs = ctx.serverOffsetMs;
  const [mode, setMode] = useState<ViewMode>("live");
  const [range, setRange] = useState<HistoryRange>("1h");
  const [livePoints, setLivePoints] = useState<HistoryPoint[]>(() => node.sparkline);
  const [seeded, setSeeded] = useState(false);
  const [historyWin, setHistoryWin] = useState<HistoryWindow | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [historyNonce, setHistoryNonce] = useState(0);
  const [seedError, setSeedError] = useState<string | null>(null);

  // Seed once from the 15 min ring buffer (only when this tab is opened), then merge every SSE tick.
  useEffect(() => {
    let alive = true;
    setSeeded(false);
    setSeedError(null);
    api
      .getNodeHistory(node.id, "15m")
      .then((res) => {
        if (alive) setLivePoints((prev) => mergeHistory(res.points ?? [], prev, LIVE_WINDOW_MS));
      })
      .catch((err: unknown) => {
        if (alive) setSeedError(errorText(err));
      })
      .finally(() => {
        if (alive) setSeeded(true);
      });
    return () => {
      alive = false;
    };
  }, [node.id]);

  useEffect(() => {
    setLivePoints((prev) => mergeHistory(prev, node.sparkline ?? [], LIVE_WINDOW_MS));
  }, [node.sparkline]);

  // Look-back: fetched once per range; the window stays frozen until "刷新窗口".
  useEffect(() => {
    if (mode !== "history") return;
    let alive = true;
    setHistoryLoading(true);
    setHistoryError(null);
    // A different range / node must never keep showing the previous window (e.g. 1h data under
    // a "24h" label when the new request fails). "刷新窗口" on the same range keeps it until replaced.
    setHistoryWin((prev) => (prev && prev.range === range && prev.nodeId === node.id ? prev : null));
    api
      .getNodeHistory(node.id, range)
      .then((res) => {
        // fetchedAt on the hub clock: the window's right edge must line up with the hub's point stamps.
        if (alive)
          setHistoryWin({ nodeId: node.id, range, points: downsample(res.points ?? [], MAX_CHART_POINTS), fetchedAt: serverNow(offsetMs) });
      })
      .catch((err: unknown) => {
        if (alive) setHistoryError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (alive) setHistoryLoading(false);
      });
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- offsetMs is read at fetch time only
  }, [mode, range, node.id, historyNonce]);

  const points = mode === "live" ? livePoints : (historyWin?.points ?? []);
  const timestamps = useMemo(() => points.map((p) => p.ts), [points]);
  // `||`, not `??`: a 0 stamp (no reading yet) must fall through to the next candidate.
  const liveEnd = livePoints[livePoints.length - 1]?.ts || node.updatedAt || serverNow(offsetMs);
  const nowHub = serverNow(offsetMs);
  const domain: [number, number] =
    mode === "live"
      ? [liveEnd - LIVE_WINDOW_MS, liveEnd]
      : historyWin
        ? [historyWin.fetchedAt - RANGE_MS[historyWin.range], historyWin.fetchedAt]
        : [nowHub - RANGE_MS[range], nowHub];
  const endLabel = mode === "live" ? (frozen ? `${formatTime(liveEnd)} 冻结` : "现在") : formatTime(domain[1]);

  const charts = useMemo(() => {
    const gpuSeries = (pick: (g: HistoryPoint["gpus"][number]) => number | null, unit: string): ChartSeries[] =>
      gpus.map(({ g, slot }) => ({
        id: `${unit}-${g.index}`,
        label: `GPU${g.index}`,
        color: gpuColor(slot),
        unit,
        values: points.map((p) => {
          const row = (p.gpus ?? []).find((x) => x.index === g.index);
          return row ? pick(row) : null;
        }),
      }));
    return {
      util: gpuSeries((r) => r.util, "%"),
      mem: gpuSeries((r) => r.memPct, "%"),
      temp: gpuSeries((r) => r.temp, "°C"),
      power: gpuSeries((r) => r.power, "W"),
      host: [
        { id: "cpu", label: "CPU", color: MEASURE.cpu, unit: "%", values: points.map((p) => p.cpuPct) },
        { id: "mem", label: "内存", color: MEASURE.mem, unit: "%", values: points.map((p) => p.memPct) },
      ] satisfies ChartSeries[],
    };
  }, [gpus, points]);

  // Current readings (the memoised list above only carries index + colour slot).
  // Only the charted cards count (hardware_fault drains and static masks are filtered out above),
  // read live: the memoised `g` objects only refresh when the card set changes.
  const chartedIdx = new Set(gpus.map(({ g }) => g.index));
  const hasPower = (node.gpus ?? []).some((g) => chartedIdx.has(g.index) && g.powerW !== null);
  const chartLoading = mode === "history" ? historyLoading : !seeded && livePoints.length < 2;
  const emptyText = chartLoading ? "正在加载…" : mode === "history" ? "该时间范围内暂无数据（待机期间不记录）" : undefined;
  const common = { timestamps, domain, endLabel, loading: chartLoading, emptyText };

  return (
    <>
      {/* Mode controls: one row above the charts */}
      <div className="flex flex-wrap items-center gap-2">
        <Segmented<ViewMode> id="drawer-mode" ariaLabel="查看模式" value={mode} onChange={setMode} options={MODE_OPTIONS} />
        <AnimatePresence mode="popLayout" initial={false}>
          {mode === "history" ? (
            <motion.div
              key="ranges"
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -6 }}
              transition={spring.pop}
              className="max-w-full"
            >
              <Segmented<HistoryRange> id="drawer-range" ariaLabel="回看时间范围" value={range} onChange={setRange} options={RANGE_OPTIONS} />
            </motion.div>
          ) : (
            <motion.span
              key="live-hint"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="inline-flex items-center gap-1.5 text-[11.5px] text-ink-3"
            >
              <StatusDot tone={frozen ? "standby" : "ok"} size="xs" />
              最近 15 分钟，最右端为当前时刻
            </motion.span>
          )}
        </AnimatePresence>
      </div>

      {mode === "history" ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-accent/25 bg-accent/[0.05] px-3 py-2 text-[12px] text-ink-2">
          <History className="size-3.5 shrink-0 text-accent" />
          <span className="min-w-0 flex-1">
            正在回看 <b className="font-medium text-ink">{RANGE_LABEL[range]}</b>
            {historyWin && (
              <span className="text-ink-3">
                ，截至 <span className="tabular-nums">{formatTime(historyWin.fetchedAt)}</span>，窗口已冻结
              </span>
            )}
          </span>
          <Button
            size="xs"
            variant="ghost"
            icon={RefreshCw}
            onClick={() => setHistoryNonce((n) => n + 1)}
            disabled={historyLoading}
            title="重新拉取此窗口（截至当前时刻）"
          >
            {historyLoading ? "加载中…" : "刷新窗口"}
          </Button>
          <Button size="xs" variant="live" icon={Radio} onClick={() => setMode("live")}>
            回到实时
          </Button>
        </div>
      ) : (
        frozen && <FrozenBanner ctx={ctx} at={liveEnd} />
      )}

      {seedError && mode === "live" && (
        <div
          data-testid="trends-seed-error"
          className="flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/[0.05] px-3 py-2 text-[12px] text-ink-2"
        >
          <TriangleAlert className="mt-px size-3.5 shrink-0 text-warn" />
          <span className="min-w-0 break-words">最近 15 分钟历史读取失败（{seedError}），图表只显示打开后收到的实时推送。</span>
        </div>
      )}

      {historyError && mode === "history" && (
        <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3 py-2 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-3.5 shrink-0 text-crit" />
          历史数据读取失败：{historyError}
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {gpus.length > 0 && (
          <>
            <HistoryChart title="GPU 算力利用率 (%)" series={charts.util} max={100} {...common} />
            <HistoryChart title="GPU 显存占用 (%)" series={charts.mem} max={100} {...common} />
            <HistoryChart
              title="GPU 核心温度 (°C)"
              series={charts.temp}
              max={100}
              thresholds={[{ value: TEMP_HOT_C, label: `过热 ${TEMP_HOT_C}°C`, tone: "crit" }]}
              {...common}
            />
            {hasPower && <HistoryChart title="GPU 功耗 (W)" series={charts.power} {...common} />}
          </>
        )}
        <HistoryChart title="主机 CPU / 内存 (%)" series={charts.host} max={100} {...common} />
      </div>
    </>
  );
}
