import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Blocks, LayoutGrid, Rows3, Search, SearchX, TriangleAlert, Users, X } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { spring } from "../../lib/motion";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import { FleetSummary } from "./FleetSummary";
import { MatrixLegend } from "./GpuMatrix";
import { GpuPeek } from "./GpuPeek";
import { NodeCard } from "./NodeCard";
import { NodeDrawer } from "./NodeDrawer";
import { NodeListHeader, NodeRow } from "./NodeRow";
import { deriveNodeStatus, isOffline, isStreamFrozen, nodeAgg, type NodeStatus } from "./node-state";
import { peekStore } from "./peek-store";

type StatusFilter = "all" | "idle" | "busy" | "alert";
type ViewMode = "cards" | "list";

const ALL_GROUPS = "__all__";
const VIEW_STORAGE_KEY = "gpu-hub-view";

interface NodeFacts {
  status: NodeStatus;
  idle: number;
  busy: number;
  hot: number;
  offline: boolean;
}

function matches(f: NodeFacts, filter: StatusFilter): boolean {
  if (filter === "idle") return !f.offline && f.idle > 0;
  if (filter === "busy") return f.busy > 0;
  if (filter === "alert") return f.status.alert || f.hot > 0;
  return true;
}

const VIEW_OPTIONS: SegmentedOption<ViewMode>[] = [
  { value: "cards", label: "矩阵", icon: LayoutGrid, iconOnlyOnMobile: true, title: "紧凑卡片 + GPU 矩阵" },
  { value: "list", label: "列表", icon: Rows3, iconOnlyOnMobile: true, title: "每台主机一行" },
];

const IDLE_MARK = (
  <span aria-hidden="true" className="size-2.5 rounded-[3px] border border-dashed border-ok/80 bg-ok/10" />
);
const BUSY_MARK = <span aria-hidden="true" className="size-2.5 rounded-[3px] bg-water-4" />;

function readViewMode(): ViewMode {
  try {
    return localStorage.getItem(VIEW_STORAGE_KEY) === "list" ? "list" : "cards";
  } catch {
    return "cards";
  }
}

export const MonitorPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [search, setSearch] = useState("");
  const [groupFilter, setGroupFilter] = useState<string>(ALL_GROUPS);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [viewMode, setViewModeState] = useState<ViewMode>(readViewMode);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const searchRef = useRef<HTMLInputElement>(null);

  const setViewMode = useCallback((v: ViewMode) => {
    setViewModeState(v);
    try {
      localStorage.setItem(VIEW_STORAGE_KEY, v);
    } catch {
      /* ignore */
    }
  }, []);

  // Coarse clock for "stale" detection and idle durations — not a render loop.
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 5000);
    return () => window.clearInterval(t);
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
      const agg = nodeAgg(n.gpus);
      map.set(n.id, { status, idle: agg.idle, busy: agg.busy, hot: agg.hot, offline: isOffline(status) });
    }
    return map;
  }, [nodes, now, frozen]);

  const groups = useMemo(() => [...new Set(nodes.map((n) => n.group).filter(Boolean))], [nodes]);
  const groupsKey = groups.join("\u0000");

  // Keep the group filter valid if groups change underneath it.
  useEffect(() => {
    if (groupFilter !== ALL_GROUPS && !groups.includes(groupFilter)) setGroupFilter(ALL_GROUPS);
  }, [groups, groupFilter]);

  const inGroup = useMemo(
    () => (groupFilter === ALL_GROUPS ? nodes : nodes.filter((n) => n.group === groupFilter)),
    [nodes, groupFilter]
  );

  const counts = useMemo(() => {
    const c: Record<StatusFilter, number> = { all: inGroup.length, idle: 0, busy: 0, alert: 0 };
    for (const n of inGroup) {
      const f = facts.get(n.id);
      if (!f) continue;
      if (matches(f, "idle")) c.idle += 1;
      if (matches(f, "busy")) c.busy += 1;
      if (matches(f, "alert")) c.alert += 1;
    }
    return c;
  }, [inGroup, facts]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return inGroup.filter((n) => {
      const f = facts.get(n.id);
      if (!f || !matches(f, statusFilter)) return false;
      if (!q) return true;
      const hay = [
        n.name,
        n.id,
        n.group,
        n.region,
        n.provider,
        n.ssh?.alias ?? "",
        n.ssh?.host ?? "",
        n.ssh?.local ? "local 本机" : "",
        ...n.tags,
        ...n.gpus.map((g) => g.name),
        ...n.gpus.flatMap((g) => (g.processes ?? []).map((p) => p.name)),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [inGroup, facts, statusFilter, search]);

  const gpuCount = useMemo(() => nodes.reduce((s, n) => s + n.gpus.length, 0), [nodes]);

  const selectedNode = useMemo(
    () => (selectedNodeId ? (nodes.find((n) => n.id === selectedNodeId) ?? null) : null),
    [nodes, selectedNodeId]
  );

  const openNode = useCallback((id: string) => {
    peekStore.hide(true);
    setSelectedNodeId(id);
  }, []);
  const closeDrawer = useCallback(() => setSelectedNodeId(null), []);

  const hasFilters = search.trim() !== "" || statusFilter !== "all" || groupFilter !== ALL_GROUPS;
  const clearFilters = useCallback(() => {
    setSearch("");
    setStatusFilter("all");
    setGroupFilter(ALL_GROUPS);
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
        title: "至少有一张 GPU 空闲（无进程、低负载、显存几乎未用）",
      },
      { value: "busy", label: "忙碌", mark: BUSY_MARK, count: counts.busy, title: "有 GPU 利用率 ≥ 30% 或有计算进程" },
      {
        value: "alert",
        label: "需关注",
        mark: <TriangleAlert aria-hidden="true" className={cn("size-3.5", counts.alert > 0 ? "text-crit" : "text-ink-4")} />,
        count: counts.alert,
        title: "采集异常、重连中、数据过期，或有 GPU ≥ 82°C（待机节能不算）",
      },
    ],
    [counts.all, counts.idle, counts.busy, counts.alert]
  );

  const groupOptions = useMemo<SegmentedOption<string>[]>(
    () => [
      { value: ALL_GROUPS, label: "全部分组", icon: Users },
      ...groupsKey
        .split("\u0000")
        .filter(Boolean)
        .map((g) => ({ value: g, label: g })),
    ],
    [groupsKey]
  );

  const animKey = `${viewMode}|${statusFilter}|${groupFilter}`;
  const stagger = (i: number): React.CSSProperties => ({ animationDelay: `${Math.min(i, 12) * 28}ms` });

  return (
    <div className="space-y-5">
      {ctx.snapshot && <FleetSummary nodes={nodes} summary={ctx.snapshot.summary} />}

      <section aria-label="节点" className="space-y-3">
        {/* ── Toolbar: search · status · group · view ─────────── */}
        <div className="flex flex-col gap-2.5 lg:flex-row lg:items-center">
          <div className="relative w-full lg:w-64 lg:shrink-0">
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
              placeholder="搜索主机、显卡型号、进程…"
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

          <div className="flex min-w-0 flex-1 items-center gap-2">
            <div className="scrollbar-none flex min-w-0 flex-1 items-center gap-2 overflow-x-auto">
              <Segmented<StatusFilter>
                id="status-filter"
                ariaLabel="按状态筛选"
                value={statusFilter}
                onChange={setStatusFilter}
                options={statusOptions}
                className="shrink-0"
              />
              {groups.length > 1 && (
                <Segmented<string>
                  id="group-filter"
                  ariaLabel="按分组筛选"
                  value={groupFilter}
                  onChange={setGroupFilter}
                  options={groupOptions}
                  className="shrink-0"
                />
              )}
            </div>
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
              className="shrink-0"
            />
          </div>
        </div>

        {/* ── Scope line + legend ──────────────────────────────── */}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <p className="text-[12px] text-ink-3">
            {filtered.length === nodes.length ? (
              <>
                <span className="tabular-nums text-ink-2">{nodes.length}</span> 台主机 ·{" "}
                <span className="tabular-nums text-ink-2">{gpuCount}</span> 张 GPU
                <span className="hidden sm:inline"> · 悬停 GPU 看明细，点击主机看趋势与进程</span>
              </>
            ) : (
              <>
                显示 <span className="tabular-nums text-ink-2">{filtered.length}</span> / {nodes.length} 台主机
                <button type="button" onClick={clearFilters} className="ml-2 text-ink-2 underline-offset-2 hover:underline lg:hidden">
                  清除筛选
                </button>
              </>
            )}
          </p>
          {gpuCount > 0 && <MatrixLegend />}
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
          <EmptyState
            icon={SearchX}
            title="没有符合条件的主机"
            body="换个关键词，或清除筛选查看全部主机。"
            action={
              <Button variant="secondary" size="sm" icon={X} onClick={clearFilters}>
                清除筛选
              </Button>
            }
          />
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
                  ctx={ctx}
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
                    ctx={ctx}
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

      <GpuPeek nodes={nodes} now={now} />

      {/* ── Detail slide-over ───────────────────────────────── */}
      <AnimatePresence>
        {selectedNode && <NodeDrawer key="node-drawer" node={selectedNode} ctx={ctx} onClose={closeDrawer} />}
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
