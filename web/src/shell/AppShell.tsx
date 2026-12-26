import React, { memo, useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { RefreshCw, ShieldCheck, TriangleAlert } from "lucide-react";
import { Button } from "../components/ui/Button";
import { ThemeToggle } from "../components/ui/ThemeToggle";
import { ToastViewport } from "../components/ui/Toast";
import { api } from "../lib/api";
import { formatTime } from "../lib/format";
import { press, spring } from "../lib/motion";
import {
  PluginSlot,
  uiRegistry,
  type AppRuntimeContext,
  type NavItemDef,
  type StreamStatus,
} from "../lib/plugin-registry";
import { cn } from "../lib/utils";
import type { AuthUser, MonitorSnapshot, PluginStatuses } from "../types";
import { MonitoringControl } from "./MonitoringControl";

/** Hidden this long → close the EventSource so the backend can drop to 0 viewers and stop SSH polling. */
const HIDDEN_STANDBY_MS = 25_000;
/** Retry delay when the browser gave up on the stream (EventSource readyState CLOSED). */
const HARD_RETRY_MS = 5_000;
/**
 * First paint uses a plain GET snapshot; the long-lived stream opens shortly after `load`,
 * so the initial page load can settle (network idle) before the never-ending SSE request starts.
 */
const STREAM_BOOT_DELAY_MS = 700;

type SseState = AppRuntimeContext["sseState"];

/** Product name, identical to the document <title>. */
const BRAND = "REXP Lab Hub";

/**
 * Keep the newest snapshot: a slow GET (or a stale SSE frame) that lands after a fresher one
 * must never roll the dashboard back in time.
 */
function newerSnapshot(prev: MonitorSnapshot | null, next: MonitorSnapshot): MonitorSnapshot {
  return prev && Number.isFinite(prev.ts) && Number.isFinite(next.ts) && next.ts < prev.ts ? prev : next;
}

/** 2×2 matrix glyph: the same tank vocabulary as the dashboard (filled · held · held · idle). */
function BrandMark() {
  return (
    <span
      aria-hidden="true"
      className="grid size-7 grid-cols-2 gap-[3px] rounded-lg border border-line-strong bg-surface p-[5px]"
    >
      <span className="rounded-[2px] bg-ink" />
      <span className="rounded-[2px] bg-ink-3" />
      <span className="rounded-[2px] bg-ink-4" />
      <span className="rounded-[2px] border border-dashed border-ink-3" />
    </span>
  );
}

interface TopNavProps {
  items: NavItemDef[];
  activeId: string | undefined;
  onSelect: (id: string) => void;
  badges: Array<string | number | null>;
}

/**
 * Primary navigation with a shared-element spring pill. Memoised on primitive badges so the
 * 1.5 s SSE ticks neither re-render nor re-measure the `layoutId` element.
 */
const TopNav = memo(
  function TopNav({ items, activeId, onSelect, badges }: TopNavProps) {
    return (
      <LayoutGroup id="topnav">
        <nav
          aria-label="主导航"
          className="order-last flex w-full items-center gap-0.5 rounded-lg border border-line bg-surface-2 p-[3px] md:order-none md:w-auto"
        >
          {items.map((item, i) => {
            const Icon = item.icon;
            const active = item.id === activeId;
            const badge = badges[i];
            return (
              <motion.button
                key={item.id}
                type="button"
                whileTap={press}
                onClick={() => onSelect(item.id)}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "relative flex h-7 min-w-0 flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-md px-2 text-[12.5px] font-medium transition-colors sm:px-3 md:flex-none",
                  active ? "text-ink" : "text-ink-3 hover:text-ink-2"
                )}
              >
                {active && (
                  <motion.span
                    layoutId="topnav-pill"
                    transition={spring.pill}
                    className="absolute inset-0 rounded-md bg-raised shadow-card ring-1 ring-line-strong"
                  />
                )}
                <span className="relative z-10 flex items-center gap-1.5">
                  <Icon className={cn("size-3.5", active ? "text-ink-2" : "text-ink-4")} />
                  {item.shortLabel ? (
                    <>
                      <span className="md:hidden">{item.shortLabel}</span>
                      <span className="hidden md:inline">{item.label}</span>
                    </>
                  ) : (
                    item.label
                  )}
                  {badge !== null && badge !== undefined && (
                    <span className="text-[11px] tabular-nums text-ink-3">{badge}</span>
                  )}
                </span>
              </motion.button>
            );
          })}
        </nav>
      </LayoutGroup>
    );
  },
  (a, b) =>
    a.items === b.items &&
    a.activeId === b.activeId &&
    a.onSelect === b.onSelect &&
    a.badges.length === b.badges.length &&
    a.badges.every((x, i) => x === b.badges[i])
);

export const AppShell: React.FC = () => {
  const navItems = useMemo(() => uiRegistry.getNavItems(), []);
  const [activeRoute, setActiveRoute] = useState<string>(() => navItems[0]?.id ?? "monitor");
  const [snapshot, setSnapshot] = useState<MonitorSnapshot | null>(null);
  const [plugins, setPlugins] = useState<PluginStatuses | null>(null);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authStrategy, setAuthStrategy] = useState<string>("none");
  const [sseState, setSseState] = useState<SseState>("connecting");
  const [authError, setAuthError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  // On-demand monitoring: explicit pause + automatic standby while the tab is hidden.
  const [manualPaused, setManualPaused] = useState(false);
  const [hiddenStandby, setHiddenStandby] = useState(false);
  const [connectNonce, setConnectNonce] = useState(0);
  const [booted, setBooted] = useState(false);
  const shouldConnect = !manualPaused && !hiddenStandby;

  const refreshSnapshot = useCallback(async () => {
    setRefreshing(true);
    try {
      const [snap, plg] = await Promise.all([api.getSnapshot(), api.getPlugins()]);
      setSnapshot((prev) => newerSnapshot(prev, snap));
      setPlugins(plg);
      setAuthError(null);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      setRefreshing(false);
    }
  }, []);

  // ── Boot: instant first paint from a GET snapshot, then arm the live stream after `load` ──
  useEffect(() => {
    void refreshSnapshot();
    let timer: number | undefined;
    const arm = () => {
      timer = window.setTimeout(() => setBooted(true), STREAM_BOOT_DELAY_MS);
    };
    if (document.readyState === "complete") arm();
    else window.addEventListener("load", arm, { once: true });
    return () => {
      window.removeEventListener("load", arm);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [refreshSnapshot]);

  // ── Identity ──
  useEffect(() => {
    let alive = true;
    api
      .getMe()
      .then((me) => {
        if (!alive) return;
        setUser(me.user);
        setAuthStrategy(me.authStrategy);
        setAuthError(null);
      })
      .catch((err: unknown) => {
        if (alive) setAuthError(err instanceof Error ? err.message : "需要登录认证");
      });
    return () => {
      alive = false;
    };
  }, []);

  // ── Page Visibility auto-standby ──
  useEffect(() => {
    let timer: number | undefined;
    const sync = () => {
      if (document.visibilityState === "hidden") {
        if (timer === undefined) {
          timer = window.setTimeout(() => {
            timer = undefined;
            setHiddenStandby(true);
          }, HIDDEN_STANDBY_MS);
        }
      } else {
        if (timer !== undefined) {
          window.clearTimeout(timer);
          timer = undefined;
        }
        setHiddenStandby(false);
      }
    };
    sync();
    document.addEventListener("visibilitychange", sync);
    return () => {
      document.removeEventListener("visibilitychange", sync);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  // ── SSE stream lifecycle (open only while someone is actually looking) ──
  useEffect(() => {
    if (!booted) return; // still "connecting" — first paint came from the GET snapshot
    if (!shouldConnect) {
      // Transport intentionally closed; `stream.status` explains why (paused / standby).
      setSseState("reconnecting");
      return;
    }

    let alive = true;
    let retryTimer: number | undefined;
    setSseState((prev) => (prev === "live" ? "reconnecting" : "connecting"));

    const es = new EventSource(api.streamUrl, { withCredentials: true });
    es.onopen = () => {
      if (alive) setSseState("live");
    };
    es.addEventListener("snapshot", (ev) => {
      if (!alive) return;
      try {
        const next = JSON.parse((ev as MessageEvent<string>).data) as MonitorSnapshot;
        setSnapshot((prev) => newerSnapshot(prev, next));
        setSseState("live");
        setAuthError(null);
      } catch {
        /* ignore malformed frame */
      }
    });
    es.addEventListener("plugins", (ev) => {
      if (!alive) return;
      try {
        setPlugins(JSON.parse((ev as MessageEvent<string>).data) as PluginStatuses);
      } catch {
        /* ignore malformed frame */
      }
    });
    es.onerror = () => {
      if (!alive) return;
      setSseState("reconnecting");
      // The browser retries on its own unless it gave up (e.g. HTTP error) — then retry ourselves.
      if (es.readyState === EventSource.CLOSED && retryTimer === undefined) {
        retryTimer = window.setTimeout(() => {
          if (alive) setConnectNonce((n) => n + 1);
        }, HARD_RETRY_MS);
      }
    };

    return () => {
      alive = false;
      if (retryTimer !== undefined) window.clearTimeout(retryTimer);
      es.close();
    };
  }, [booted, shouldConnect, connectNonce]);

  const pause = useCallback(() => setManualPaused(true), []);
  const resume = useCallback(() => {
    setManualPaused(false);
    setHiddenStandby(false);
  }, []);

  const streamStatus: StreamStatus = manualPaused ? "paused" : hiddenStandby ? "standby" : sseState;

  const ctx: AppRuntimeContext = {
    snapshot,
    plugins,
    user,
    sseState,
    activeRoute,
    setActiveRoute,
    refreshSnapshot,
    stream: { status: streamStatus, manualPaused, pause, resume },
  };

  const currentNav = navItems.find((n) => n.id === activeRoute) ?? navItems[0];
  const frozen = streamStatus === "paused" || streamStatus === "standby";
  const badges = navItems.map((item) => item.badge?.(ctx) ?? null);
  const monitoring = snapshot?.monitoring;

  return (
    <div className="flex min-h-dvh flex-col">
      <h1 className="sr-only">
        {BRAND} · {currentNav?.label ?? "算力大盘"}
      </h1>

      {/* ── Top bar: opaque surface, hairline bottom — no blur, no glow ── */}
      <header className="sticky top-0 z-30 border-b border-line bg-canvas">
        <div className="mx-auto flex w-full max-w-[1680px] flex-wrap items-center gap-x-4 gap-y-2.5 px-4 py-2.5 sm:px-6">
          <div className="flex items-center gap-2.5">
            <BrandMark />
            <span className="whitespace-nowrap text-[14px] font-semibold tracking-[-0.015em] text-ink">{BRAND}</span>
          </div>

          <TopNav items={navItems} activeId={currentNav?.id} onSelect={setActiveRoute} badges={badges} />

          <div className="ml-auto flex min-w-0 items-center gap-1.5">
            {/* Extension point for billing / alert topbar widgets */}
            <PluginSlot name="topbar-widgets" ctx={ctx} props={{}} />

            <MonitoringControl
              status={streamStatus}
              mode={monitoring?.mode}
              viewers={monitoring?.viewers ?? 1}
              standbyGraceMs={monitoring?.standbyGraceMs ?? 15000}
              onPause={pause}
              onResume={resume}
            />

            {snapshot?.ts ? (
              <span
                className="hidden px-1 text-[11.5px] tabular-nums text-ink-4 xl:inline"
                title={frozen ? "读数冻结时间" : "最近一次同步时间"}
              >
                {frozen ? "冻结" : "同步"} {formatTime(snapshot.ts)}
              </span>
            ) : null}

            <Button
              size="icon"
              variant="ghost"
              icon={RefreshCw}
              iconClassName={cn("transition-opacity", refreshing && "opacity-40")}
              onClick={() => void refreshSnapshot()}
              disabled={refreshing}
              title={frozen ? "获取一次最新快照（不恢复实时推送）" : "立即拉取一次快照"}
              aria-label="刷新快照"
            />

            <ThemeToggle />

            {user && (
              <div
                className="ml-1 hidden items-center gap-2 border-l border-line pl-3 lg:flex"
                title={`认证方式：${authStrategy}`}
              >
                <span className="grid size-6 place-items-center rounded-full bg-surface-4 text-[11px] font-semibold uppercase text-ink-2">
                  {user.name.slice(0, 1) || "?"}
                </span>
                <span className="max-w-[9rem] truncate text-[12px] text-ink-2">{user.name}</span>
                {user.role === "admin" && (
                  <span className="inline-flex items-center gap-0.5 text-[11px] text-ink-3" title="管理员">
                    <ShieldCheck className="size-3.5" />
                    管理员
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* ── Page ────────────────────────────────────────────────── */}
      <main className="mx-auto w-full max-w-[1680px] flex-1 px-4 pb-12 pt-5 sm:px-6">
        <AnimatePresence initial={false}>
          {authError && (
            <motion.div
              key="auth-error"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.2 }}
              className="overflow-hidden"
            >
              <div className="mb-4 flex items-start gap-2.5 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12.5px] text-ink-2">
                <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
                <span className="min-w-0 break-words">
                  接口访问受限或服务不可达：<span className="font-mono text-[11.5px]">{authError}</span>
                </span>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Opacity-only page cross-fade (a transform here would trap fixed-position overlays). */}
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={currentNav?.id ?? "none"}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16, ease: "easeOut" }}
          >
            {currentNav?.renderPage(ctx)}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* App-wide "已应用 · 撤销" feedback (portaled above drawers and dialogs). */}
      <ToastViewport />
    </div>
  );
};
