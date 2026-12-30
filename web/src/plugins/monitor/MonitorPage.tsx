import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Blocks, Cloud, CloudOff, LayoutGrid, Rows3, Search, SearchX, TriangleAlert, X } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { gibText, nodeZone, parseFreeVramGiB, zoneDisplayTier, ZONES } from "../../lib/fleet";
import { serverNow } from "../../lib/format";
import { spring } from "../../lib/motion";
import { toSlotContext, useShellRuntime, type AppRuntimeContext } from "../../lib/plugin-registry";
import { useCoarseClock } from "../../lib/use-clock";
import { cn } from "../../lib/utils";
import { useZoneLabels } from "../../lib/zone-labels";
import type { ZoneId } from "../../types";
import { FleetSummary } from "./FleetSummary";
import { MatrixLegend } from "./GpuMatrix";
import { GpuPeek } from "./GpuPeek";
import { NodeCard } from "./NodeCard";
import { NodeDrawer } from "./NodeDrawer";
import { NodeListHeader, NodeRow } from "./NodeRow";
import {
  attentionReasons,
  deriveNodeStatus,
  externalThresholdText,
  hasLiveVramTelemetry,
  isOffline,
  isStreamFrozen,
  nodeAgg,
  sortedGpus,
  type NodeStatus,
} from "./node-state";
import { peekStore } from "./peek-store";

type StatusFilter = "all" | "idle" | "full" | "alert";
type ZoneFilter = "all" | ZoneId;
type ViewMode = "cards" | "list";

const VIEW_STORAGE_KEY = "gpu-hub-view";

interface NodeFacts {
  status: NodeStatus;
  zone: ZoneId;
  idle: number;
  /** Light-occupied cards: an external process within the availability threshold, still schedulable. */
  light: number;
  usable: number;
  hot: number;
  rogue: number;
  zombie: number;
  faulty: number;
  offline: boolean;
  /** Live per-card VRAM readings (not standby / Slurm-only / stale / collector trouble). */
  liveVram: boolean;
  /** Largest real-time free VRAM among cards Slurm may still be handed (MiB), null without readings. */
  maxFreeMiB: number | null;
  /** Why the node needs a human (collector, Slurm DOWN / DRAIN, critical health, heat, rogue, zombie). */
  attention: string[];
}

/**
 * Status filter rules — the same facts drive the counts, the filter and the card colours.
 * A light-occupied card is schedulable, so it counts toward "有空闲" and keeps a node out of "满载".
 */
function matches(f: NodeFacts, filter: StatusFilter): boolean {
  if (filter === "idle") return !f.offline && f.idle + f.light > 0;
  if (filter === "full") return !f.offline && f.usable > 0 && f.idle + f.light === 0;
  if (filter === "alert") return f.attention.length > 0;
  return true;
}

const VIEW_OPTIONS: SegmentedOption<ViewMode>[] = [
  { value: "cards", label: "矩阵", icon: LayoutGrid, iconOnlyOnMobile: true, title: "紧凑卡片 + GPU 矩阵" },
  { value: "list", label: "列表", icon: Rows3, iconOnlyOnMobile: true, title: "每台主机一行" },
];

const IDLE_MARK = (
  <span aria-hidden="true" className="size-2.5 shrink-0 rounded-[3px] border border-dashed border-ok/80 bg-ok/10" />
);
const FULL_MARK = <span aria-hidden="true" className="size-2.5 shrink-0 rounded-[3px] bg-util-4" />;

/** Real-time free-VRAM presets (GiB); "0" = no filter. Anything else comes from the custom box. */
const VRAM_PRESETS: SegmentedOption<string>[] = [
  { value: "0", label: "不限", title: "不按实时可用显存筛选" },
  ...[8, 12, 16, 24].map((g) => ({
    value: String(g),
    label: `≥${g}G`,
    title: `只看至少一张可调度 GPU 实时剩余显存 ≥ ${g} GiB 的主机（待机 / 无实时遥测的主机不计入）`,
  })),
];

/**
 * 可用显存 filter: presets + a compact custom GiB box. The control owns only the half-typed draft;
 * the committed threshold lives in the page (`value`, 0 = off). Memoised: SSE ticks never touch it.
 */
const VramFilter = memo(function VramFilter({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [draft, setDraft] = useState("");
  // A preset click or 清除筛选 elsewhere replaces the value: drop a draft that no longer matches it.
  const draftValue = parseFreeVramGiB(draft);
  const shownDraft = draft !== "" && (draftValue === value || Number.isNaN(draftValue)) ? draft : "";
  const invalid = Number.isNaN(draftValue) && shownDraft !== "";
  const preset = VRAM_PRESETS.some((o) => Number(o.value) === value) ? String(value) : "custom";
  return (
    <div data-testid="vram-filter" className="flex min-w-0 items-center gap-2 lg:shrink-0">
      <span className="shrink-0 text-[11.5px] font-medium text-ink-3" aria-hidden="true">
        <span className="hidden sm:inline">可用</span>显存
      </span>
      <Segmented<string>
        id="vram-filter"
        ariaLabel="按实时可用显存筛选"
        value={preset}
        onChange={(v) => {
          setDraft("");
          onChange(Number(v));
        }}
        options={VRAM_PRESETS}
        stretch="mobile"
        className="min-w-0 flex-1 sm:flex-none"
      />
      <label className="relative shrink-0" title="自定义：单卡实时剩余显存下限（GiB，0–1024）">
        <span className="sr-only">自定义可用显存下限（GiB）</span>
        <input
          data-testid="vram-filter-custom"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          value={shownDraft}
          placeholder={preset === "custom" && value > 0 ? gibText(value) : "自定义"}
          aria-invalid={invalid || undefined}
          onChange={(e) => {
            const raw = e.target.value;
            setDraft(raw);
            const v = parseFreeVramGiB(raw);
            if (v === null) {
              // Emptied the box: the typed threshold goes away with it (a clicked preset stays).
              if (draft !== "" || preset === "custom") onChange(0);
            } else if (!Number.isNaN(v)) {
              onChange(v);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setDraft("");
              if (shownDraft !== "" || preset === "custom") onChange(0);
              e.currentTarget.blur();
            }
          }}
          className={cn(
            "h-9 w-[4.75rem] rounded-lg border bg-surface pl-2 pr-6 text-[12px] tabular-nums text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-strong focus:border-accent/60",
            invalid ? "border-crit/60" : preset === "custom" && value > 0 ? "border-accent/50" : "border-line"
          )}
        />
        <span aria-hidden="true" className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-[11px] text-ink-4">
          G
        </span>
      </label>
    </div>
  );
});

function readViewMode(): ViewMode {
  try {
    return localStorage.getItem(VIEW_STORAGE_KEY) === "list" ? "list" : "cards";
  } catch {
    return "cards";
  }
}

export const MonitorPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [search, setSearch] = useState("");
  const [zoneFilter, setZoneFilter] = useState<ZoneFilter>("all");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  /** Real-time free-VRAM threshold in GiB; 0 = off. */
  const [minFreeVramGiB, setMinFreeVramGiB] = useState(0);
  const [viewMode, setViewModeState] = useState<ViewMode>(readViewMode);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  // Coarse clock for "stale" detection and idle durations — not a render loop; it stops while the
  // tab is hidden. Mapped onto the hub clock: every `updatedAt` / `idleSince` is a hub timestamp.
  const browserNow = useCoarseClock(5000);
  const now = serverNow(ctx.serverOffsetMs, browserNow);
  // Stable across SSE frames: only changes when the Hub's configured zone names change.
  const zoneLabels = useZoneLabels(ctx.snapshot?.zoneLabels);
  const searchRef = useRef<HTMLInputElement>(null);

  const setViewMode = useCallback((v: ViewMode) => {
    setViewModeState(v);
    try {
      localStorage.setItem(VIEW_STORAGE_KEY, v);
    } catch {
      /* ignore */
    }
  }, []);

  // "/" focuses search (unless already typing somewhere)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
      e.preventDefault();
      searchRef.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Leaving the page must not strand a hover peek.
  useEffect(() => () => peekStore.hide(true), []);

  const nodes = useMemo(() => ctx.snapshot?.nodes ?? [], [ctx.snapshot]);
  const frozen = isStreamFrozen(ctx);

  const facts = useMemo(() => {
    const map = new Map<string, NodeFacts>();
    for (const n of nodes) {
      const status = deriveNodeStatus(n, now, frozen);
      const agg = nodeAgg(sortedGpus(n));
      map.set(n.id, {
        status,
        zone: nodeZone(n),
        idle: agg.idle,
        light: agg.light,
        usable: agg.usable,
        hot: agg.hot,
        rogue: agg.rogue,
        zombie: agg.zombie,
        faulty: agg.faulty,
        offline: isOffline(status),
        liveVram: hasLiveVramTelemetry(n, status),
        maxFreeMiB: agg.maxFreeMiB,
        attention: attentionReasons(n, status, agg),
      });
    }
    return map;
  }, [nodes, now, frozen]);

  const zoneCounts = useMemo(() => {
    const c: Record<ZoneFilter, number> = { all: nodes.length, "zone-a": 0, "zone-b": 0, "zone-c": 0, cloud: 0 };
    for (const f of facts.values()) c[f.zone] += 1;
    return c;
  }, [nodes.length, facts]);

  const inZone = useMemo(
    () => (zoneFilter === "all" ? nodes : nodes.filter((n) => facts.get(n.id)?.zone === zoneFilter)),
    [nodes, facts, zoneFilter]
  );

  const counts = useMemo(() => {
    const c: Record<StatusFilter, number> = { all: inZone.length, idle: 0, full: 0, alert: 0 };
    for (const n of inZone) {
      const f = facts.get(n.id);
      if (!f) continue;
      if (matches(f, "idle")) c.idle += 1;
      if (matches(f, "full")) c.full += 1;
      if (matches(f, "alert")) c.alert += 1;
    }
    return c;
  }, [inZone, facts]);

  // Free-VRAM filter: conservative — a host without live per-card readings never passes, it is
  // counted instead so the scope line can say so (same rule as `?min_free_vram_gb=` on the hub).
  const minFreeMiB = minFreeVramGiB > 0 ? minFreeVramGiB * 1024 : 0;
  const noLiveVram = useMemo(
    () => (minFreeMiB > 0 ? inZone.filter((n) => facts.get(n.id)?.liveVram === false).length : 0),
    [inZone, facts, minFreeMiB]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return inZone.filter((n) => {
      const f = facts.get(n.id);
      if (!f || !matches(f, statusFilter)) return false;
      if (minFreeMiB > 0 && !(f.liveVram && f.maxFreeMiB !== null && f.maxFreeMiB >= minFreeMiB)) return false;
      if (!q) return true;
      const hay = [
        n.name,
        n.id,
        n.group,
        n.region,
        n.provider,
        n.zone ?? "",
        n.ssh?.alias ?? "",
        n.ssh?.host ?? "",
        n.ssh?.local ? "local 本机" : "",
        ...(n.tags ?? []),
        ...(n.features ?? []),
        ...(n.gpus ?? []).map((g) => g.name),
        ...(n.gpus ?? []).flatMap((g) => (g.processes ?? []).map((p) => `${p.name} ${p.user ?? ""}`)),
        ...(n.gpus ?? []).map((g) => (g.owner ? `${g.owner.jobName ?? ""} ${g.owner.user ?? ""}` : "")),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [inZone, facts, statusFilter, search, minFreeMiB]);

  // Same population everywhere (summary band, cards, drawer, picker): usable = not fault-masked.
  const usableCount = useMemo(() => [...facts.values()].reduce((s, f) => s + f.usable, 0), [facts]);
  const faultyCount = useMemo(() => [...facts.values()].reduce((s, f) => s + f.faulty, 0), [facts]);
  const gpuCount = usableCount + faultyCount;
  // Hubs with event-driven borrowing decorate GPUs with `preemption`: only then explain its mark.
  const borrowLegend = useMemo(() => nodes.some((n) => (n.gpus ?? []).some((g) => Boolean(g.preemption?.state))), [nodes]);
  // 轻占用 is only explained once some card actually carries it (same facts as the cells).
  const lightLegend = useMemo(() => [...facts.values()].some((f) => f.light > 0), [facts]);
  const thresholdText = externalThresholdText(ctx.snapshot?.externalThreshold);

  // Slot renderers (health badge, card actions) read stable shell callbacks/auth, never the
  // reactive snapshot — deriving from ShellRuntimeContext guarantees zero snapshot churn on cards.
  const shellRuntime = useShellRuntime();
  const slotCtx = useMemo<AppRuntimeContext>(
    () =>
      shellRuntime
        ? toSlotContext(shellRuntime)
        : toSlotContext({
            plugins: ctx.plugins,
            user: ctx.user,
            sseState: ctx.sseState,
            activeRoute: ctx.activeRoute,
            setActiveRoute: ctx.setActiveRoute,
            refreshSnapshot: ctx.refreshSnapshot,
            stream: ctx.stream,
          }),
    [
      shellRuntime,
      ctx.user,
      ctx.plugins,
      ctx.stream,
      ctx.sseState,
      ctx.activeRoute,
      ctx.setActiveRoute,
      ctx.refreshSnapshot,
    ]
  );

  const selectedNode = useMemo(
    () => (selectedNodeId ? (nodes.find((n) => n.id === selectedNodeId) ?? null) : null),
    [nodes, selectedNodeId]
  );

  const openNode = useCallback((id: string) => {
    peekStore.hide(true);
    setSelectedNodeId(id);
  }, []);
  const closeDrawer = useCallback(() => setSelectedNodeId(null), []);

  const hasFilters = search.trim() !== "" || statusFilter !== "all" || zoneFilter !== "all" || minFreeVramGiB > 0;
  const clearFilters = useCallback(() => {
    setSearch("");
    setStatusFilter("all");
    setZoneFilter("all");
    setMinFreeVramGiB(0);
  }, []);

  // Stable option arrays: the memoised Segmented controls skip every SSE tick unless a count changes.
  const statusOptions = useMemo<SegmentedOption<StatusFilter>[]>(
    () => [
      { value: "all", label: "全部", count: counts.all },
      {
        value: "idle",
        label: "有空闲",
        mark: IDLE_MARK,
        count: counts.idle,
        title: "至少有一张 GPU 空闲（无进程、低负载、显存几乎未用、未被排除）或轻占用（外部进程未超可用阈值，Slurm 仍可调度）",
      },
      {
        value: "full",
        label: "满载",
        mark: FULL_MARK,
        count: counts.full,
        title: "可用 GPU 全部被占用或已排除（没有空闲或轻占用的卡），暂时无法再放作业",
      },
      {
        value: "alert",
        label: "需关注",
        mark: <TriangleAlert aria-hidden="true" className={cn("size-3.5 shrink-0", counts.alert > 0 ? "text-crit" : "text-ink-4")} />,
        count: counts.alert,
        title: "采集异常 / 重连 / 数据过期，Slurm 整机 DOWN / DRAIN / 无响应，硬件体检异常，GPU ≥ 82°C，或存在野进程、僵尸卡",
      },
    ],
    [counts.all, counts.idle, counts.full, counts.alert]
  );

  const zoneOptions = useMemo<SegmentedOption<ZoneFilter>[]>(
    () => [
      { value: "all", label: "全部区域", count: zoneCounts.all },
      // Optional zones (Zone C, 独立网) appear once populated — or while selected, so a filter never vanishes under the user.
      ...ZONES.filter((z) => !z.optional || zoneCounts[z.id] > 0 || zoneFilter === z.id).map((z) => {
        // Hub-configured name (zoneLabels) first, else the built-in tier; none → just "Zone A".
        const tier = zoneDisplayTier(z.id, zoneLabels);
        return {
          value: z.id as ZoneFilter,
          icon: z.id === "cloud" ? Cloud : undefined,
          label:
            z.id === "cloud" || !tier ? (
              z.label
            ) : (
              <>
                {z.label}
                <span className="hidden sm:inline">（{tier}）</span>
              </>
            ),
          count: zoneCounts[z.id],
          title: tier && tier !== z.tier ? `${z.label}（${tier}）` : z.title,
        };
      }),
    ],
    [zoneCounts, zoneFilter, zoneLabels]
  );

  const animKey = `${viewMode}|${statusFilter}|${zoneFilter}|${minFreeVramGiB}`;
  const stagger = (i: number): React.CSSProperties => ({ animationDelay: `${Math.min(i, 12) * 28}ms` });

  return (
    <div className="space-y-5" data-testid="monitor-page">
      {ctx.snapshot && <FleetSummary nodes={nodes} summary={ctx.snapshot.summary} />}

      <section aria-label="节点" className="space-y-3">
        {/* ── Toolbar: search / status / zone / free VRAM / view ─
            Phone: every filter gets its own full-width row, so the last option is never clipped. */}
        <div data-testid="monitor-toolbar" className="flex flex-col gap-2 lg:flex-row lg:flex-wrap lg:items-center lg:gap-2.5">
          <div className="flex items-center gap-2 lg:w-64 lg:shrink-0">
            <div className="relative min-w-0 flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-4" />
              <input
                ref={searchRef}
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    setSearch("");
                    e.currentTarget.blur();
                  }
                }}
                placeholder="搜索主机、显卡、作业、进程…"
                aria-label="搜索节点"
                className="h-9 w-full rounded-lg border border-line bg-surface pl-8 pr-10 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-strong focus:border-accent/60 [&::-webkit-search-cancel-button]:hidden"
              />
              <div className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center">
                {search ? (
                  <button
                    type="button"
                    onClick={() => {
                      setSearch("");
                      searchRef.current?.focus();
                    }}
                    aria-label="清除搜索"
                    className="grid size-6 place-items-center rounded-md text-ink-3 hover:bg-surface-3 hover:text-ink"
                  >
                    <X className="size-3.5" />
                  </button>
                ) : (
                  <kbd className="hidden h-5 items-center rounded border border-line px-1.5 font-mono text-[10px] text-ink-4 sm:inline-flex">
                    /
                  </kbd>
                )}
              </div>
            </div>
            <Segmented<ViewMode>
              id="view-toggle-compact"
              ariaLabel="视图"
              value={viewMode}
              onChange={setViewMode}
              options={VIEW_OPTIONS}
              className="shrink-0 lg:hidden"
            />
          </div>

          <Segmented<StatusFilter>
            id="status-filter"
            ariaLabel="按状态筛选"
            value={statusFilter}
            onChange={setStatusFilter}
            options={statusOptions}
            stretch="mobile"
            className="lg:shrink-0"
          />
          <Segmented<ZoneFilter>
            id="zone-filter"
            ariaLabel="按区域筛选"
            value={zoneFilter}
            onChange={setZoneFilter}
            options={zoneOptions}
            stretch="mobile"
            className="lg:shrink-0"
          />
          <VramFilter value={minFreeVramGiB} onChange={setMinFreeVramGiB} />

          <AnimatePresence initial={false}>
            {hasFilters && (
              <motion.div
                key="clear-filters"
                initial={{ opacity: 0, scale: 0.92 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.92 }}
                transition={spring.pop}
                className="hidden shrink-0 lg:block"
              >
                <Button size="sm" variant="ghost" icon={X} onClick={clearFilters}>
                  清除筛选
                </Button>
              </motion.div>
            )}
          </AnimatePresence>
          <Segmented<ViewMode>
            id="view-toggle"
            ariaLabel="视图"
            value={viewMode}
            onChange={setViewMode}
            options={VIEW_OPTIONS}
            className="hidden shrink-0 lg:ml-auto lg:inline-flex"
          />
        </div>

        {/* ── Scope line + legend ──────────────────────────────── */}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <p className="text-[12px] text-ink-3">
            {filtered.length === nodes.length ? (
              <>
                <span className="tabular-nums text-ink-2">{nodes.length}</span> 台主机，
                <span className="tabular-nums text-ink-2">{usableCount}</span> 张可用 GPU
                {faultyCount > 0 && <span className="tabular-nums">，{faultyCount} 张故障屏蔽</span>}
                <span className="hidden 2xl:inline">；悬停 GPU 看归属，点击主机排除 / 恢复单卡</span>
              </>
            ) : (
              <>
                显示 <span className="tabular-nums text-ink-2">{filtered.length}</span> / {nodes.length} 台主机
                <button type="button" onClick={clearFilters} className="ml-2 text-ink-2 underline-offset-2 hover:underline lg:hidden">
                  清除筛选
                </button>
              </>
            )}
            {minFreeMiB > 0 && (
              <span data-testid="vram-scope" className="block text-ink-3" title="可调度 = 未屏蔽、未排除、未撤下的卡；无实时遥测（待机 / 仅 Slurm / 读数过期 / 采集异常）的主机按不满足处理">
                实时可用显存 ≥ <span className="tabular-nums text-ink-2">{gibText(minFreeVramGiB)}</span> GiB，已排除
                {noLiveVram > 0 ? <span className="tabular-nums"> {noLiveVram} 台</span> : null}无实时遥测的待机节点
              </span>
            )}
          </p>
          {gpuCount > 0 && <MatrixLegend showBorrow={borrowLegend} showLight={lightLegend} lightTitle={thresholdText} />}
        </div>

        {/* ── Nodes ───────────────────────────────────────────── */}
        {nodes.length === 0 ? (
          <EmptyState
            icon={Blocks}
            title={ctx.snapshot ? "还没有接入任何节点" : "正在读取集群快照…"}
            body={ctx.snapshot ? "在「插件与节点」页面添加一台 SSH 主机，或启用本机直采。" : undefined}
            action={
              ctx.snapshot ? (
                <Button variant="primary" size="sm" onClick={() => ctx.setActiveRoute("system")}>
                  前往添加节点
                </Button>
              ) : null
            }
          />
        ) : filtered.length === 0 ? (
          zoneFilter === "cloud" && zoneCounts.cloud === 0 ? (
            <EmptyState
              icon={CloudOff}
              title="云端实例不在本地节点监控中"
              body="AutoDL / SCNet / MornAI 实例在「云算力」页统一查看与开关机。"
              action={
                <Button variant="secondary" size="sm" icon={Cloud} onClick={() => ctx.setActiveRoute("cloud")}>
                  前往云算力
                </Button>
              }
            />
          ) : (
            <EmptyState
              icon={SearchX}
              title="没有符合条件的主机"
              body={
                minFreeMiB > 0
                  ? `没有主机的可调度 GPU 实时剩余显存 ≥ ${gibText(minFreeVramGiB)} GiB（待机 / 无实时遥测的主机不计入）。降低阈值，或清除筛选查看全部主机。`
                  : "换个关键词，或清除筛选查看全部主机。"
              }
              action={
                <Button variant="secondary" size="sm" icon={X} onClick={clearFilters}>
                  清除筛选
                </Button>
              }
            />
          )
        ) : viewMode === "cards" ? (
          <div key={animKey} className="grid grid-cols-1 gap-3 sm:grid-cols-[repeat(auto-fill,minmax(20rem,1fr))]">
            {filtered.map((node, i) => {
              const f = facts.get(node.id);
              if (!f) return null;
              return (
                <NodeCard
                  key={node.id}
                  node={node}
                  status={f.status}
                  ctx={slotCtx}
                  onSelect={openNode}
                  className="rise-in"
                  style={stagger(i)}
                />
              );
            })}
          </div>
        ) : (
          <div key={animKey} className="rise-in overflow-hidden rounded-xl border border-line bg-surface shadow-card">
            <NodeListHeader />
            <ul className="divide-y divide-line">
              {filtered.map((node, i) => {
                const f = facts.get(node.id);
                if (!f) return null;
                return (
                  <NodeRow
                    key={node.id}
                    node={node}
                    status={f.status}
                    ctx={slotCtx}
                    onSelect={openNode}
                    className="rise-in"
                    style={stagger(i)}
                  />
                );
              })}
            </ul>
          </div>
        )}
      </section>

      <GpuPeek nodes={nodes} now={now} externalThreshold={ctx.snapshot?.externalThreshold} />

      {/* ── Detail slide-over ───────────────────────────────── */}
      <AnimatePresence>
        {selectedNode && <NodeDrawer key={selectedNode.id} node={selectedNode} ctx={ctx} onClose={closeDrawer} />}
      </AnimatePresence>
    </div>
  );
};

function EmptyState({
  icon: Icon,
  title,
  body,
  action,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  body?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="rise-in flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-line-strong px-6 py-14 text-center">
      <span className="grid size-10 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
        <Icon className="size-5 text-ink-3" />
      </span>
      <div>
        <div className="text-[13.5px] font-medium text-ink">{title}</div>
        {body && <p className="mt-1 text-[12px] text-ink-3">{body}</p>}
      </div>
      {action}
    </div>
  );
}
