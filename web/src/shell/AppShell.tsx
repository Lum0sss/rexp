import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { RefreshCw, ShieldCheck, TriangleAlert } from "lucide-react";
import { RouteErrorBoundary } from "../components/ErrorBoundary";
import { Button } from "../components/ui/Button";
import { ThemeToggle } from "../components/ui/ThemeToggle";
import { ToastViewport } from "../components/ui/Toast";
import { api, ApiError } from "../lib/api";
import { formatTime } from "../lib/format";
import { press, spring } from "../lib/motion";
import {
  PluginSlot,
  ShellRuntimeReactContext,
  toSlotContext,
  uiRegistry,
  type AppRuntimeContext,
  type NavItemDef,
  type ShellRuntimeContext,
  type StreamControl,
  type StreamStatus,
} from "../lib/plugin-registry";
import {
  telemetryStore,
  useServerOffsetMs,
  useTelemetryMonitoring,
  useTelemetrySnapshot,
  useTelemetryTs,
} from "../lib/telemetry-store";
import { cn } from "../lib/utils";
import type { AuthUser, MonitorSnapshot, PluginStatuses } from "../types";
import { MonitoringControl } from "./MonitoringControl";

/** Hidden this long → close the EventSource so the backend can drop to 0 viewers and stop SSH polling. */
const HIDDEN_STANDBY_MS = 25_000;
/** Exponential reconnect backoff once the browser gave up on the stream (readyState CLOSED). */
const RETRY_BASE_MS = 2_000;
const RETRY_MAX_MS = 60_000;
/** The hub sends `event: ping` every 20 s when idle: this much silence = a dead stream. */
const WATCHDOG_MS = 45_000;
/**
 * First paint uses a plain GET snapshot; the long-lived stream opens shortly after `load`,
 * so the initial page load can settle (network idle) before the never-ending SSE request starts.
 */
const STREAM_BOOT_DELAY_MS = 700;

type SseState = AppRuntimeContext["sseState"];

/** Product name, the prefix of every document <title>. */
const BRAND = "REXP Lab Hub";

function routeFromHash(items: readonly NavItemDef[]): string | null {
  // Only the first segment picks the page; the rest belongs to it (`#/storage/zone-b`).
  let id = window.location.hash.replace(/^#\/?/, "").split(/[/?]/)[0];
  try {
    id = decodeURIComponent(id);
  } catch {
    return null;
  }
  return items.some((n) => n.id === id) ? id : null;
}

/** 2×2 matrix glyph: the same GPU-cell vocabulary as the node monitor (filled, held, held, idle). */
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

/** Narrow telemetry subscribers so 1.5s SSE ticks never re-render `AppShell` itself. */
function TopNavBridge({
  items,
  activeId,
  onSelect,
  shellCtx,
}: {
  items: NavItemDef[];
  activeId: string | undefined;
  onSelect: (id: string) => void;
  shellCtx: ShellRuntimeContext;
}) {
  const snapshot = useTelemetrySnapshot();
  const serverOffsetMs = useServerOffsetMs();
  const badgeCtx = useMemo<AppRuntimeContext>(
    () => ({ ...shellCtx, snapshot, serverOffsetMs }),
    [shellCtx, snapshot, serverOffsetMs]
  );
  const badges = items.map((item) => item.badge?.(badgeCtx) ?? null);
  return <TopNav items={items} activeId={activeId} onSelect={onSelect} badges={badges} />;
}

function HeaderMonitoringBridge({
  status,
  onPause,
  onResume,
}: {
  status: StreamStatus;
  onPause: () => void;
  onResume: () => void;
}) {
  const monitoring = useTelemetryMonitoring();
  return (
    <MonitoringControl
      status={status}
      mode={monitoring?.mode}
      viewers={monitoring?.viewers ?? 1}
      standbyGraceMs={monitoring?.standbyGraceMs ?? 15000}
      onPause={onPause}
      onResume={onResume}
    />
  );
}

function HeaderSyncStamp({ frozen }: { frozen: boolean }) {
  const ts = useTelemetryTs();
  if (!ts) return null;
  return (
    <span
      className="hidden px-1 text-[11.5px] tabular-nums text-ink-4 xl:inline"
      title={frozen ? "读数冻结时间" : "最近一次同步时间"}
    >
      {frozen ? "冻结" : "同步"} {formatTime(ts)}
    </span>
  );
}

function SnapshotPageBridge({
  nav,
  shellCtx,
}: {
  nav: NavItemDef;
  shellCtx: ShellRuntimeContext;
}) {
  const snapshot = useTelemetrySnapshot();
  const serverOffsetMs = useServerOffsetMs();
  const ctx = useMemo<AppRuntimeContext>(
    () => ({ ...shellCtx, snapshot, serverOffsetMs }),
    [shellCtx, snapshot, serverOffsetMs]
  );
  return <>{nav.renderPage(ctx)}</>;
}

function ShellOnlyPageBridge({
  nav,
  shellCtx,
}: {
  nav: NavItemDef;
  shellCtx: ShellRuntimeContext;
}) {
  const serverOffsetMs = useServerOffsetMs();
  const ctx = useMemo<AppRuntimeContext>(
    () => ({ ...shellCtx, snapshot: null, serverOffsetMs }),
    [shellCtx, serverOffsetMs]
  );
  return <>{nav.renderPage(ctx)}</>;
}

function ActivePageBridge({
  nav,
  shellCtx,
}: {
  nav: NavItemDef | undefined;
  shellCtx: ShellRuntimeContext;
}) {
  if (!nav) return null;
  if (nav.readsSnapshot === false) return <ShellOnlyPageBridge nav={nav} shellCtx={shellCtx} />;
  return <SnapshotPageBridge nav={nav} shellCtx={shellCtx} />;
}

export const AppShell: React.FC = () => {
  const navItems = useMemo(() => uiRegistry.getNavItems(), []);
  const fallbackRoute = navItems[0]?.id ?? "monitor";
  // Deep links / reloads keep the page: `#/jobs` → jobs. Unknown hashes fall back to the first page.
  const [activeRoute, setActiveRouteState] = useState<string>(() => routeFromHash(navItems) ?? fallbackRoute);
  const [plugins, setPlugins] = useState<PluginStatuses | null>(null);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authStrategy, setAuthStrategy] = useState<string>("none");
  const [sseState, setSseState] = useState<SseState>("connecting");
  const [authError, setAuthError] = useState<string | null>(null);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  /** The stream was refused for auth (401/403 on /api/me): stop auto-retrying until something changes. */
  const [authBlocked, setAuthBlocked] = useState(false);

  // On-demand monitoring: explicit pause + automatic standby while the tab is hidden.
  const [manualPaused, setManualPaused] = useState(false);
  const [hiddenStandby, setHiddenStandby] = useState(false);
  const [connectNonce, setConnectNonce] = useState(0);
  const [booted, setBooted] = useState(false);
  const shouldConnect = !manualPaused && !hiddenStandby;

  const mountedRef = useRef(true);
  const refreshSeqRef = useRef(0);
  const retryAttemptRef = useRef(0);
  const sseStateRef = useRef<SseState>("connecting");
  sseStateRef.current = sseState;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refreshSnapshot = useCallback(async () => {
    if (!mountedRef.current) return;
    // Manual refresh, saves and plugin actions overlap: only the newest request may write state.
    const seq = ++refreshSeqRef.current;
    const current = () => mountedRef.current && seq === refreshSeqRef.current;
    setRefreshing(true);
    try {
      const [snap, plg] = await Promise.all([api.getSnapshot(), api.getPlugins()]);
      if (!mountedRef.current) return;
      // telemetryStore merges via mergeSnapshot (monotonic ts, transient GPU carry, structural reuse)
      // and updates hub clock offset without re-rendering AppShell itself.
      telemetryStore.applySnapshot(snap);
      if (current()) {
        setPlugins(plg);
        setSnapshotError(null);
        setAuthBlocked(false);
      }
    } catch (err) {
      if (current()) setSnapshotError(err instanceof Error ? err.message : String(err));
    } finally {
      if (current()) setRefreshing(false);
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
        setUser(me.user ?? null);
        setAuthStrategy(me.authStrategy || "none");
        setAuthError(null);
      })
      .catch((err: unknown) => {
        if (alive) setAuthError(err instanceof Error ? err.message : "需要登录认证");
      });
    return () => {
      alive = false;
    };
  }, []);

  // ── Routing: hash ↔ active page (Back / Forward and manual hash edits included) ──
  const setActiveRoute = useCallback((id: string) => {
    setActiveRouteState(id);
    const want = `#/${encodeURIComponent(id)}`;
    // pushState: Back works, and there is no scroll-to-anchor jump as with location.hash.
    if (window.location.hash !== want) window.history.pushState(null, "", want);
  }, []);

  useEffect(() => {
    const sync = () => setActiveRouteState(routeFromHash(navItems) ?? fallbackRoute);
    window.addEventListener("popstate", sync);
    window.addEventListener("hashchange", sync);
    return () => {
      window.removeEventListener("popstate", sync);
      window.removeEventListener("hashchange", sync);
    };
  }, [navItems, fallbackRoute]);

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

  // ── Network back: reconnect at once instead of waiting out the backoff ──
  useEffect(() => {
    const onOnline = () => {
      retryAttemptRef.current = 0;
      setAuthBlocked(false);
      if (sseStateRef.current !== "live") setConnectNonce((n) => n + 1);
      void refreshSnapshot();
    };
    window.addEventListener("online", onOnline);
    return () => window.removeEventListener("online", onOnline);
  }, [refreshSnapshot]);

  // ── SSE stream lifecycle (open only while someone is actually looking) ──
  useEffect(() => {
    if (!booted) return; // still "connecting" — first paint came from the GET snapshot
    if (!shouldConnect || authBlocked) {
      // Transport intentionally closed; `stream.status` / the auth banner explain why.
      setSseState("reconnecting");
      return;
    }

    let alive = true;
    let retryTimer: number | undefined;
    let watchdog: number | undefined;
    setSseState((prev) => (prev === "live" ? "reconnecting" : "connecting"));

    const es = new EventSource(api.streamUrl, { withCredentials: true });

    const scheduleRetry = (delayMs?: number) => {
      if (!alive || retryTimer !== undefined) return;
      const attempt = retryAttemptRef.current++;
      // 2 s, 4 s, 8 s … capped at 60 s, ±25 % jitter so many tabs don't reconnect in lockstep.
      const base = Math.min(RETRY_MAX_MS, RETRY_BASE_MS * 2 ** Math.min(attempt, 6));
      const wait = delayMs ?? Math.round(base * (0.75 + Math.random() * 0.5));
      retryTimer = window.setTimeout(() => {
        if (alive) setConnectNonce((n) => n + 1);
      }, wait);
    };

    // Any frame (snapshot / plugins / ping) proves the stream is alive. The hub pings every 20 s,
    // so 45 s of silence means a proxy or a sleeping laptop dropped it without an error event.
    const kick = () => {
      if (watchdog !== undefined) window.clearTimeout(watchdog);
      watchdog = window.setTimeout(() => {
        if (!alive) return;
        es.close();
        setSseState("reconnecting");
        scheduleRetry(0);
      }, WATCHDOG_MS);
    };
    kick();

    es.onopen = () => {
      if (!alive) return;
      retryAttemptRef.current = 0;
      setSseState("live");
      kick();
    };
    es.addEventListener("snapshot", (ev) => {
      if (!alive) return;
      kick();
      try {
        const next = JSON.parse((ev as MessageEvent<string>).data) as MonitorSnapshot;
        telemetryStore.applySnapshot(next);
        setSseState("live");
        setAuthError(null);
        setSnapshotError(null);
      } catch {
        /* ignore malformed frame */
      }
    });
    es.addEventListener("plugins", (ev) => {
      if (!alive) return;
      kick();
      try {
        setPlugins(JSON.parse((ev as MessageEvent<string>).data) as PluginStatuses);
      } catch {
        /* ignore malformed frame */
      }
    });
    es.addEventListener("ping", (ev) => {
      if (!alive) return;
      kick();
      try {
        telemetryStore.noteHubTs((JSON.parse((ev as MessageEvent<string>).data) as { ts?: unknown }).ts);
      } catch {
        /* keepalive without a body */
      }
    });
    es.onerror = () => {
      if (!alive) return;
      setSseState("reconnecting");
      // The browser retries on its own unless it gave up (HTTP error status). Then ask /api/me
      // whether it was the session: a 401/403 must not become an endless reconnect loop.
      if (es.readyState !== EventSource.CLOSED) return;
      api
        .getMe()
        .then(() => scheduleRetry())
        .catch((err: unknown) => {
          if (!alive) return;
          if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
            setAuthBlocked(true);
            setAuthError(
              err.status === 401 ? "登录已失效，实时推送已停止，请重新登录后刷新页面" : "当前账号无权访问实时推送（403）"
            );
          } else {
            scheduleRetry();
          }
        });
    };

    return () => {
      alive = false;
      if (retryTimer !== undefined) window.clearTimeout(retryTimer);
      if (watchdog !== undefined) window.clearTimeout(watchdog);
      es.close();
    };
  }, [booted, shouldConnect, authBlocked, connectNonce]);

  const pause = useCallback(() => setManualPaused(true), []);
  const resume = useCallback(() => {
    retryAttemptRef.current = 0;
    setManualPaused(false);
    setHiddenStandby(false);
  }, []);

  const streamStatus: StreamStatus = manualPaused ? "paused" : hiddenStandby ? "standby" : sseState;

  // Stable identities: never change on SSE telemetry ticks so memoised cards and slots stay quiet.
  const stream = useMemo<StreamControl>(
    () => ({ status: streamStatus, manualPaused, pause, resume }),
    [streamStatus, manualPaused, pause, resume]
  );
  const shellCtx = useMemo<ShellRuntimeContext>(
    () => ({
      plugins,
      user,
      sseState,
      activeRoute,
      setActiveRoute,
      refreshSnapshot,
      stream,
    }),
    [plugins, user, sseState, activeRoute, setActiveRoute, refreshSnapshot, stream]
  );
  const slotCtx = useMemo<AppRuntimeContext>(() => toSlotContext(shellCtx), [shellCtx]);

  const currentNav = navItems.find((n) => n.id === activeRoute) ?? navItems[0];
  const frozen = streamStatus === "paused" || streamStatus === "standby";
  const pageLabel = currentNav?.label ?? "节点监控";
  const displayName = String(user?.name || user?.id || "").trim();

  useEffect(() => {
    document.title = `${BRAND} — ${pageLabel}`;
  }, [pageLabel]);

  return (
    <ShellRuntimeReactContext.Provider value={shellCtx}>
      <div className="flex min-h-dvh flex-col" data-stream-status={streamStatus} data-sse-state={sseState}>
        <h1 className="sr-only">
          {BRAND} — {pageLabel}
        </h1>

        {/* ── Top bar: opaque surface, hairline bottom — no blur, no glow ── */}
        <header className="sticky top-0 z-30 border-b border-line bg-canvas">
          <div className="mx-auto flex w-full max-w-[1680px] flex-wrap items-center gap-x-4 gap-y-2.5 px-4 py-2.5 sm:px-6">
            <div className="flex items-center gap-2.5">
              <BrandMark />
              <span className="whitespace-nowrap text-[14px] font-semibold tracking-[-0.015em] text-ink">{BRAND}</span>
            </div>

            <TopNavBridge items={navItems} activeId={currentNav?.id} onSelect={setActiveRoute} shellCtx={shellCtx} />

            <div className="ml-auto flex min-w-0 items-center gap-1.5">
              {/* Extension point for billing / alert topbar widgets */}
              <PluginSlot name="topbar-widgets" ctx={slotCtx} props={{}} />

              <HeaderMonitoringBridge status={streamStatus} onPause={pause} onResume={resume} />

              <HeaderSyncStamp frozen={frozen} />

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
                    {displayName.slice(0, 1) || "?"}
                  </span>
                  <span className="max-w-[9rem] truncate text-[12px] text-ink-2">{displayName || "未命名用户"}</span>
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
            {(authError ?? snapshotError) && (
              <motion.div
                key="auth-error"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.2 }}
                className="overflow-hidden"
              >
                <div
                  role="alert"
                  data-testid="shell-error-banner"
                  className="mb-4 flex items-start gap-2.5 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12.5px] text-ink-2"
                >
                  <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
                  <span className="min-w-0 break-words">
                    接口访问受限或服务不可达：<span className="font-mono text-[11.5px]">{authError ?? snapshotError}</span>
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
              <RouteErrorBoundary
                key={currentNav?.id ?? "none"}
                resetKey={currentNav?.id ?? "none"}
                scopeLabel={pageLabel}
                onReset={() => void refreshSnapshot()}
              >
                <ActivePageBridge nav={currentNav} shellCtx={shellCtx} />
              </RouteErrorBoundary>
            </motion.div>
          </AnimatePresence>
        </main>

        {/* App-wide "已应用" + 撤销 feedback (portaled above drawers and dialogs). */}
        <ToastViewport />
      </div>
    </ShellRuntimeReactContext.Provider>
  );
};
