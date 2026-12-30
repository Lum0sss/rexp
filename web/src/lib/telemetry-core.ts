import type { MonitorSnapshot } from "../types";
import { mergeSnapshot } from "./snapshot-merge";

/** Ignore hub/browser clock-offset jitter below this (network latency), so ticks do not re-render. */
export const OFFSET_EPSILON_MS = 1_000;

export interface TelemetryState {
  snapshot: MonitorSnapshot | null;
  serverOffsetMs: number;
}

export interface TelemetryStore {
  getState: () => TelemetryState;
  getSnapshot: () => MonitorSnapshot | null;
  getServerOffsetMs: () => number;
  subscribe: (listener: () => void) => () => void;
  applySnapshot: (next: MonitorSnapshot, nowMs?: number) => MonitorSnapshot;
  noteHubTs: (ts: unknown, nowMs?: number) => void;
  reset: () => void;
}

/**
 * Pure external telemetry store decoupled from React (unit-testable under plain Node).
 *
 * SSE snapshot frames push into this store without forcing `AppShell` or non-telemetry
 * sibling controls to re-render. React components subscribe via `useSyncExternalStore`
 * in `telemetry-store.ts`.
 */
export function createTelemetryStore(): TelemetryStore {
  let state: TelemetryState = { snapshot: null, serverOffsetMs: 0 };
  let latestHubTs = 0;
  const listeners = new Set<() => void>();

  const emit = () => {
    for (const listener of listeners) listener();
  };

  const computeOffset = (ts: unknown, nowMs: number): number => {
    if (typeof ts !== "number" || !Number.isFinite(ts) || ts <= 0) return state.serverOffsetMs;
    // A slow GET that lands after a fresher SSE frame / ping carries an old `ts`: measuring the
    // offset from it would skew every relative duration by the request's latency.
    if (ts < latestHubTs) return state.serverOffsetMs;
    latestHubTs = ts;
    const off = Math.round(ts - nowMs);
    return Math.abs(off - state.serverOffsetMs) > OFFSET_EPSILON_MS ? off : state.serverOffsetMs;
  };

  return {
    getState: () => state,
    getSnapshot: () => state.snapshot,
    getServerOffsetMs: () => state.serverOffsetMs,
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    applySnapshot: (next: MonitorSnapshot, nowMs = Date.now()) => {
      const nextOffset = computeOffset(next.ts, nowMs);
      const merged = mergeSnapshot(state.snapshot, next);
      if (merged !== state.snapshot || nextOffset !== state.serverOffsetMs) {
        state = { snapshot: merged, serverOffsetMs: nextOffset };
        emit();
      }
      return merged;
    },
    noteHubTs: (ts: unknown, nowMs = Date.now()) => {
      const nextOffset = computeOffset(ts, nowMs);
      if (nextOffset !== state.serverOffsetMs) {
        state = { ...state, serverOffsetMs: nextOffset };
        emit();
      }
    },
    reset: () => {
      latestHubTs = 0;
      if (state.snapshot !== null || state.serverOffsetMs !== 0) {
        state = { snapshot: null, serverOffsetMs: 0 };
        emit();
      }
    },
  };
}

export const telemetryStore = createTelemetryStore();
