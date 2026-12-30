// Frontend Plugin & UI Slot Engine.
// Feature modules register navigation pages AND slot renderers (topbar-widgets, node-card-badges,
// node-card-actions, node-detail-tabs) without modifying the core shell or monitor components.
import React, { createContext, useContext } from "react";
import { SlotErrorBoundary } from "../components/ErrorBoundary";
import type { AuthUser, MonitorSnapshot, NodeSnapshot, PluginStatuses } from "../types";

export type SlotName =
  | "topbar-widgets"
  | "node-card-badges"
  | "node-card-actions"
  | "node-detail-tabs";

/**
 * Live-stream lifecycle as seen by the browser:
 * - `connecting` / `live` / `reconnecting`: EventSource transport states.
 * - `paused`: the viewer explicitly paused collection (EventSource closed on purpose).
 * - `standby`: the tab was hidden long enough that the EventSource was closed automatically
 *   so the backend can drop to zero viewers and stop SSH polling.
 */
export type StreamStatus = "connecting" | "live" | "reconnecting" | "paused" | "standby";

export interface StreamControl {
  status: StreamStatus;
  /** True only when the viewer pressed "暂停采集" (auto-standby does not set this). */
  manualPaused: boolean;
  pause: () => void;
  resume: () => void;
}

/**
 * Stable shell runtime context: never changes on 1.5s SSE telemetry ticks so memoised node cards,
 * plugin slots, and non-telemetry pages do not re-render when only snapshot telemetry updates.
 */
export interface ShellRuntimeContext {
  plugins: PluginStatuses | null;
  user: AuthUser | null;
  /** Transport state. While paused / in standby it reports "reconnecting"; see `stream` for why. */
  sseState: "connecting" | "live" | "reconnecting";
  activeRoute: string;
  setActiveRoute: (route: string) => void;
  refreshSnapshot: () => Promise<void>;
  /** On-demand monitoring control (optional for backwards compatibility with older hosts). */
  stream?: StreamControl;
}

export interface AppRuntimeContext extends ShellRuntimeContext {
  snapshot: MonitorSnapshot | null;
  /**
   * Hub clock minus browser clock (`snapshot.ts − Date.now()` when the newest snapshot arrived).
   * Compare hub timestamps (`updatedAt`, `idleSince`, job times) with `serverNow(serverOffsetMs)`,
   * never with a raw `Date.now()` — a skewed laptop clock would flag every node stale.
   */
  serverOffsetMs?: number;
}

export const ShellRuntimeReactContext = createContext<ShellRuntimeContext | null>(null);

export function useShellRuntime(): ShellRuntimeContext | null {
  return useContext(ShellRuntimeReactContext);
}

/**
 * Build a stable `AppRuntimeContext` backed by shell callbacks/auth only (without reactive
 * `snapshot` churn) for memoised card/topbar plugin slots.
 */
export function toSlotContext(shell: ShellRuntimeContext): AppRuntimeContext {
  return {
    plugins: shell.plugins,
    user: shell.user,
    sseState: shell.sseState,
    activeRoute: shell.activeRoute,
    setActiveRoute: shell.setActiveRoute,
    refreshSnapshot: shell.refreshSnapshot,
    stream: shell.stream,
    snapshot: null,
    serverOffsetMs: 0,
  };
}

export interface NavItemDef {
  id: string;
  label: string;
  /** Compact label for the phone navigation bar (falls back to `label`). */
  shortLabel?: string;
  icon: React.ComponentType<{ className?: string }>;
  order: number;
  /** Set false when the page does not consume `ctx.snapshot`, skipping SSE re-renders on that route. */
  readsSnapshot?: boolean;
  badge?: (ctx: AppRuntimeContext) => string | number | null;
  renderPage: (ctx: AppRuntimeContext) => React.ReactNode;
}

export interface SlotContrib<P = Record<string, unknown>> {
  id: string;
  slot: SlotName;
  order?: number;
  /** Optional tab label when slot === 'node-detail-tabs' */
  tabLabel?: string;
  render: (props: P & { ctx: AppRuntimeContext }) => React.ReactNode;
}

export interface UiPlugin {
  id: string;
  name: string;
  navItems?: NavItemDef[];
  slots?: SlotContrib<any>[];
}

class UiPluginRegistry {
  #plugins = new Map<string, UiPlugin>();

  register(plugin: UiPlugin) {
    this.#plugins.set(plugin.id, plugin);
  }

  getNavItems(): NavItemDef[] {
    return [...this.#plugins.values()]
      .flatMap((p) => p.navItems ?? [])
      .sort((a, b) => a.order - b.order);
  }

  getSlotItems<P = Record<string, unknown>>(slot: SlotName): SlotContrib<P>[] {
    return [...this.#plugins.values()]
      .flatMap((p) => p.slots ?? [])
      .filter((s) => s.slot === slot)
      .sort((a, b) => (a.order ?? 100) - (b.order ?? 100)) as SlotContrib<P>[];
  }
}

export const uiRegistry = new UiPluginRegistry();

/**
 * Render a slot contribution inside a dedicated child component so synchronous throws from
 * `item.render(...)` happen under `<SlotErrorBoundary>` and are caught instead of escaping.
 */
export function SlotRenderBridge<P extends object>({
  item,
  props,
  ctx,
}: {
  item: SlotContrib<P>;
  props: P;
  ctx: AppRuntimeContext;
}) {
  return <>{item.render({ ...props, ctx })}</>;
}

// `object` (not `Record<string, unknown>`): interface props such as `NodeSlotProps` have no
// implicit index signature, so a Record constraint rejects `<PluginSlot<NodeSlotProps> …/>` (TS2344).
export function PluginSlot<P extends object>({
  name,
  ctx,
  props,
}: {
  name: SlotName;
  ctx: AppRuntimeContext;
  props: P;
}) {
  const items = uiRegistry.getSlotItems<P>(name);
  if (!items.length) return null;
  return (
    <>
      {items.map((item) => (
        <SlotErrorBoundary key={item.id} scopeLabel={`${name}:${item.id}`}>
          <SlotRenderBridge item={item} props={props} ctx={ctx} />
        </SlotErrorBoundary>
      ))}
    </>
  );
}

export interface NodeSlotProps {
  node: NodeSnapshot;
}
