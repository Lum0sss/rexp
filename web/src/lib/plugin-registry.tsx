// Frontend Plugin & UI Slot Engine.
// Feature modules register navigation pages AND slot renderers (topbar-widgets, node-card-badges,
// node-card-actions, node-detail-tabs) without modifying the core shell or monitor components.
import React from "react";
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

export interface AppRuntimeContext {
  snapshot: MonitorSnapshot | null;
  plugins: PluginStatuses | null;
  user: AuthUser | null;
  /** Transport state. While paused / in standby it reports "reconnecting"; see `stream` for why. */
  sseState: "connecting" | "live" | "reconnecting";
  activeRoute: string;
  setActiveRoute: (route: string) => void;
  refreshSnapshot: () => Promise<void>;
  /** On-demand monitoring control (optional for backwards compatibility with older hosts). */
  stream?: StreamControl;
  /**
   * Hub clock minus browser clock (`snapshot.ts − Date.now()` when the newest snapshot arrived).
   * Compare hub timestamps (`updatedAt`, `idleSince`, job times) with `serverNow(serverOffsetMs)`,
   * never with a raw `Date.now()` — a skewed laptop clock would flag every node stale.
   */
  serverOffsetMs?: number;
}

export interface NavItemDef {
  id: string;
  label: string;
  /** Compact label for the phone navigation bar (falls back to `label`). */
  shortLabel?: string;
  icon: React.ComponentType<{ className?: string }>;
  order: number;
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
        <React.Fragment key={item.id}>{item.render({ ...props, ctx })}</React.Fragment>
      ))}
    </>
  );
}

export interface NodeSlotProps {
  node: NodeSnapshot;
}
