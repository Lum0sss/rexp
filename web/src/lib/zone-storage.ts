// Shared, on-demand store for the Zone shared folder report. One request serves every consumer
// (Jobs strip, node drawer); no polling — the folders change rarely and every probe may cost an
// SSH round-trip on the Hub. A mount within the stale window reuses the last answer; the 刷新
// button asks the Hub to bypass its own probe cache (`?refresh=1`).

import { useEffect, useSyncExternalStore } from "react";
import type { ZoneStorageResponse } from "../types";
import { errorText, fetchZoneStorage } from "./api";

export interface ZoneStorageState {
  /** `absent` = the Hub has no zones module (older Hub): consumers render nothing. */
  status: "idle" | "loading" | "ready" | "absent" | "error";
  data: ZoneStorageResponse | null;
  error: string | null;
  loading: boolean;
}

const STALE_MS = 60_000;

let state: ZoneStorageState = { status: "idle", data: null, error: null, loading: false };
let fetchedAt = 0;
let seq = 0;
let inflight: Promise<void> | null = null;
const listeners = new Set<() => void>();

function patch(next: Partial<ZoneStorageState>): void {
  state = { ...state, ...next };
  for (const fn of [...listeners]) fn();
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

function getState(): ZoneStorageState {
  return state;
}

/** Fetch unless a fresh answer exists; `refresh` always re-probes (Hub cache bypassed). */
export function loadZoneStorage(opts: { refresh?: boolean } = {}): Promise<void> {
  const refresh = Boolean(opts.refresh);
  if (!refresh) {
    if (inflight) return inflight;
    if (state.status === "absent") return Promise.resolve();
    if (state.status === "ready" && Date.now() - fetchedAt < STALE_MS) return Promise.resolve();
  }
  const mine = ++seq;
  patch({ loading: true, status: state.data ? state.status : "loading" });
  const run = (async () => {
    try {
      const res = await fetchZoneStorage(undefined, refresh);
      if (mine !== seq) return;
      fetchedAt = Date.now();
      patch(res === null ? { status: "absent", data: null, error: null } : { status: "ready", data: res, error: null });
    } catch (err) {
      if (mine !== seq) return;
      // Keep the last good report on a blip; the error line says the refresh failed.
      patch({ status: state.data ? "ready" : "error", error: errorText(err) });
    } finally {
      if (mine === seq) {
        patch({ loading: false });
        inflight = null;
      }
    }
  })();
  inflight = run;
  return run;
}

export function refreshZoneStorage(): Promise<void> {
  return loadZoneStorage({ refresh: true });
}

/** Subscribe to the shared report; the first mount (or one after the stale window) fetches. */
export function useZoneStorage(): ZoneStorageState {
  const snap = useSyncExternalStore(subscribe, getState, getState);
  useEffect(() => {
    void loadZoneStorage();
  }, []);
  return snap;
}
