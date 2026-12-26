import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import {
  Check,
  Copy,
  Cpu,
  Grid2x2,
  History,
  Laptop,
  Monitor,
  Play,
  Radio,
  RefreshCw,
  Server,
  Terminal,
  TriangleAlert,
  Users,
  X,
} from "lucide-react";
import { HistoryChart, type ChartSeries } from "../../components/HistoryChart";
import { MetricBar } from "../../components/MetricBar";
import { Button } from "../../components/ui/Button";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { StatusDot } from "../../components/ui/StatusDot";
import { api } from "../../lib/api";
import { formatBytesGiB, formatDuration, formatMiB, formatTime, formatWatts, percentOf, TEMP_HOT_C } from "../../lib/format";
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
import { uiRegistry, type AppRuntimeContext, type NodeSlotProps } from "../../lib/plugin-registry";
import { cn, copyText } from "../../lib/utils";
import type { GpuMetric, HistoryPoint, NodeSnapshot } from "../../types";
import { GpuTank } from "./GpuMatrix";
import { IdleChip, TempReadout, TONE_TEXT } from "./NodeCard";
import {
  canCopySsh,
  deriveNodeStatus,
  gpuView,
  isStreamFrozen,
  LEVEL_LABEL,
  modelSummary,
  nodeAgg,
  nodeTarget,
  sortedGpus,
  VRAM_CRIT_PCT,
  VRAM_FULL_PCT,
  type NodeStatus,
} from "./node-state";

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
  const [now, setNow] = useState(() => Date.now());
  const closeRef = useRef<HTMLButtonElement>(null);

  const frozen = isStreamFrozen(ctx);
  const status = deriveNodeStatus(node, now, frozen);

  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 5000);
    return () => window.clearInterval(t);
  }, []);

  // ── Escape to close, body scroll lock, focus management (mount-only; SSE ticks must not re-run it) ──
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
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
      document.body.style.overflow = prevOverflow;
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
        <DrawerHeader node={node} status={status} titleId={titleId} closeRef={closeRef} onClose={onClose} />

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
                <OverviewPanel node={node} ctx={ctx} status={status} frozen={frozen} now={now} />
              ) : (
                activeExtra.render({ node, ctx })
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
}: {
  node: NodeSnapshot;
  status: NodeStatus;
  titleId: string;
  closeRef: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const target = nodeTarget(node);
  const gpus = sortedGpus(node);
  const OsIcon = node.os === "windows" ? Monitor : Server;

  const meta: Array<{ key: string; icon: React.ComponentType<{ className?: string }>; text: string; mono?: boolean; title?: string }> =
    [
      target.local
        ? { key: "target", icon: Laptop, text: "本机直采", title: "由 GPU-Hub 所在主机直接执行采集命令，无需 SSH" }
        : { key: "target", icon: Server, text: target.label, mono: true },
      { key: "os", icon: OsIcon, text: node.os === "windows" ? "Windows" : "Linux" },
    ];
  if (gpus.length) meta.push({ key: "gpus", icon: Grid2x2, text: modelSummary(gpus) });
  if (node.cpu) {
    meta.push({
      key: "cpu",
      icon: Cpu,
      text: `${Number(node.cpu.cores.toFixed(1))} 核 · ${formatBytesGiB(node.cpu.memTotalBytes)} GiB`,
    });
  }
  if (node.group) meta.push({ key: "group", icon: Users, text: node.group });

  const handleCopy = async () => {
    const cmd = node.ssh?.commandHint;
    if (!cmd) return;
    if (await copyText(cmd)) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    }
  };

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
            <Button
              size="xs"
              variant="secondary"
              icon={copied ? Check : Copy}
              iconClassName={copied ? "text-ok" : undefined}
              onClick={handleCopy}
            >
              {copied ? "已复制" : "复制 SSH"}
            </Button>
          </div>
        )}
        {node.tags.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {node.tags.map((t) => (
              <span key={t} className="rounded px-1.5 py-0.5 text-[10.5px] text-ink-3 ring-1 ring-inset ring-line">
                {t}
              </span>
            ))}
          </div>
        )}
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

// ─────────────────────────────────────────────────────────────────────────────
// Overview — every per-GPU detail that was removed from the home cards
// ─────────────────────────────────────────────────────────────────────────────

const DETAIL_GRID =
  "grid-cols-2 sm:grid-cols-[minmax(10.5rem,1.5fr)_minmax(5rem,0.8fr)_minmax(7.5rem,1fr)_4rem_5.75rem_5rem_3rem]";

function FrozenBanner({ ctx, at }: { ctx: AppRuntimeContext; at: number }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-line-strong bg-surface-2 px-3 py-2 text-[12px] text-ink-2">
      <StatusDot tone="standby" size="xs" />
      <span className="min-w-0 flex-1">
        采集已暂停 · 读数停在 <span className="tabular-nums">{formatTime(at)}</span>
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
}: {
  node: NodeSnapshot;
  ctx: AppRuntimeContext;
  status: NodeStatus;
  frozen: boolean;
  now: number;
}) {
  const gpus = sortedGpus(node);
  const agg = nodeAgg(gpus);
  const allProcesses = gpus.flatMap((g, pos) =>
    (g.processes ?? []).map((p) => ({ ...p, gpuIndex: g.index, slot: pos, gpuTotalMiB: g.memTotalMiB }))
  );

  return (
    <>
      {frozen && <FrozenBanner ctx={ctx} at={node.updatedAt} />}

      {status.alert && status.detail && (
        <div
          className={cn(
            "flex items-start gap-2 rounded-lg border px-3 py-2.5 text-[12px]",
            status.tone === "crit" ? "border-crit/30 bg-crit/[0.05]" : "border-warn/30 bg-warn/[0.05]"
          )}
        >
          <status.icon className={cn("mt-px size-4 shrink-0", TONE_TEXT[status.tone])} />
          <div className="min-w-0">
            <div className={cn("font-medium", TONE_TEXT[status.tone])}>{status.label}</div>
            <div className="mt-0.5 break-all font-mono text-[11px] text-ink-2">{status.detail}</div>
          </div>
        </div>
      )}

      {/* GPUs */}
      <section className="rounded-xl border border-line">
        <header className="flex items-center justify-between gap-3 border-b border-line px-3.5 py-2.5">
          <h3 className="text-[12.5px] font-semibold text-ink">
            GPU <span className="ml-1 font-normal tabular-nums text-ink-3">{gpus.length} 张</span>
          </h3>
          <div className="flex items-center gap-3 text-[11.5px]">
            {agg.hasPower && (
              <span className="tabular-nums text-ink-3">
                合计 <span className="text-ink-2">{formatWatts(agg.powerW)}</span>
              </span>
            )}
            <IdleChip idle={agg.idle} total={agg.total} />
          </div>
        </header>
        {node.noGpu ? (
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">无 GPU 节点 · 仅采集 CPU / 内存</div>
        ) : gpus.length === 0 ? (
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">
            {node.channels?.gpu?.error || "等待 GPU 遥测数据接入…"}
          </div>
        ) : (
          <div className="px-3.5">
            <div className={cn("hidden gap-x-4 border-b border-line py-2 text-[11px] text-ink-4 sm:grid", DETAIL_GRID)}>
              <span>GPU</span>
              <span>算力</span>
              <span>显存</span>
              <span>温度</span>
              <span>功耗</span>
              <span>核心频率</span>
              <span>风扇</span>
            </div>
            <ul className="divide-y divide-line">
              {gpus.map((g, pos) => (
                <GpuDetailRow key={g.uuid || g.index} g={g} slot={pos} now={now} />
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Host */}
      {node.cpu && (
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
      )}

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
          <div className="px-3.5 py-6 text-center text-[12px] text-ink-3">当前没有运行中的 GPU 计算进程</div>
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

function GpuDetailRow({ g, slot, now }: { g: GpuMetric; slot: number; now: number }) {
  const v = gpuView(g);
  const procs = g.processes ?? [];
  const idleMs = g.idleSince ? Math.max(0, now - g.idleSince) : 0;
  const sub = v.idle
    ? `空闲 ${formatDuration(idleMs)}`
    : procs.length > 0
      ? `${procs[0].name}${procs.length > 1 ? ` 等 ${procs.length} 个进程` : ""}`
      : LEVEL_LABEL[v.level];

  return (
    <li className={cn("grid items-center gap-x-4 gap-y-2 py-2.5 text-[12px]", DETAIL_GRID)}>
      <div className="col-span-2 flex min-w-0 items-center gap-2.5 sm:col-span-1">
        <GpuTank memPct={v.memPct} level={v.level} idle={v.idle} vramFull={v.vramFull} hot={v.hot} className="h-8 w-5 shrink-0" />
        <div className="min-w-0">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              aria-hidden="true"
              className="h-2.5 w-[3px] shrink-0 rounded-full"
              style={{ backgroundColor: gpuColor(slot) }}
              title="与趋势图中的线条颜色一致"
            />
            <span className="shrink-0 font-medium text-ink">GPU {g.index}</span>
            <span className="truncate text-ink-3" title={g.name}>
              {v.model}
            </span>
          </div>
          <div className={cn("mt-0.5 truncate text-[11px]", v.idle ? "text-ok" : "text-ink-3")}>{sub}</div>
        </div>
      </div>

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

      {/* Mobile: one wrapped line of vitals; ≥ sm: each becomes its own grid column. */}
      <div className="col-span-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-ink-2 sm:contents">
        <TempReadout tempC={g.tempC} />
        <span className="tabular-nums">
          {g.powerW !== null ? Math.round(g.powerW) : "-"}
          <span className="text-ink-4">{g.powerLimitW ? ` / ${Math.round(g.powerLimitW)} W` : " W"}</span>
        </span>
        <span className="tabular-nums">
          {g.clockGrMHz !== null ? Math.round(g.clockGrMHz) : "-"}
          <span className="text-ink-4"> MHz</span>
        </span>
        <span className="tabular-nums" title="风扇转速">
          <span className="text-ink-4 sm:hidden">风扇 </span>
          {g.fanPct !== null ? `${Math.round(g.fanPct)}%` : "-"}
        </span>
      </div>
    </li>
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
  range: HistoryRange;
  points: HistoryPoint[];
  fetchedAt: number;
}

function TrendsPanel({ node, ctx, frozen }: { node: NodeSnapshot; ctx: AppRuntimeContext; frozen: boolean }) {
  const gpus = sortedGpus(node);
  const [mode, setMode] = useState<ViewMode>("live");
  const [range, setRange] = useState<HistoryRange>("1h");
  const [livePoints, setLivePoints] = useState<HistoryPoint[]>(() => node.sparkline);
  const [seeded, setSeeded] = useState(false);
  const [historyWin, setHistoryWin] = useState<HistoryWindow | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [historyNonce, setHistoryNonce] = useState(0);

  // Seed once from the 15 min ring buffer (only when this tab is opened), then merge every SSE tick.
  useEffect(() => {
    let alive = true;
    setSeeded(false);
    api
      .getNodeHistory(node.id, "15m")
      .then((res) => {
        if (alive) setLivePoints((prev) => mergeHistory(res.points, prev, LIVE_WINDOW_MS));
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setSeeded(true);
      });
    return () => {
      alive = false;
    };
  }, [node.id]);

  useEffect(() => {
    setLivePoints((prev) => mergeHistory(prev, node.sparkline, LIVE_WINDOW_MS));
  }, [node.sparkline]);

  // Look-back: fetched once per range; the window stays frozen until "刷新窗口".
  useEffect(() => {
    if (mode !== "history") return;
    let alive = true;
    setHistoryLoading(true);
    setHistoryError(null);
    api
      .getNodeHistory(node.id, range)
      .then((res) => {
        if (alive) setHistoryWin({ range, points: downsample(res.points, MAX_CHART_POINTS), fetchedAt: Date.now() });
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
  }, [mode, range, node.id, historyNonce]);

  const points = mode === "live" ? livePoints : (historyWin?.points ?? []);
  const timestamps = useMemo(() => points.map((p) => p.ts), [points]);
  const liveEnd = livePoints[livePoints.length - 1]?.ts ?? node.updatedAt ?? Date.now();
  const domain: [number, number] =
    mode === "live"
      ? [liveEnd - LIVE_WINDOW_MS, liveEnd]
      : historyWin
        ? [historyWin.fetchedAt - RANGE_MS[historyWin.range], historyWin.fetchedAt]
        : [Date.now() - RANGE_MS[range], Date.now()];
  const endLabel = mode === "live" ? (frozen ? `${formatTime(liveEnd)} 冻结` : "现在") : formatTime(domain[1]);

  const charts = useMemo(() => {
    const gpuSeries = (pick: (g: HistoryPoint["gpus"][number]) => number | null, unit: string): ChartSeries[] =>
      gpus.map((g, pos) => ({
        id: `${unit}-${g.index}`,
        label: `GPU${g.index}`,
        color: gpuColor(pos),
        unit,
        values: points.map((p) => {
          const row = p.gpus.find((x) => x.index === g.index);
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

  const hasPower = gpus.some((g) => g.powerW !== null);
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
              最近 15 分钟 · 最右端为当前时刻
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
                {" "}
                · 截至 <span className="tabular-nums">{formatTime(historyWin.fetchedAt)}</span> · 窗口已冻结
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
