import { useEffect, useRef } from "react";
import {
  createPollingController,
  type PollResult,
  type PollingController,
  type PollingControllerOptions,
} from "./polling-core";
import { usePageVisible } from "./use-clock";

export { createPollingController, type PollResult, type PollingController, type PollingControllerOptions };

export interface UsePollingOptions {
  /** Poll only while true (default true). */
  active?: boolean;
  /** True when the user pressed "暂停采集" (`ctx.stream?.manualPaused`). Stops polling immediately. */
  manualPaused?: boolean;
  /** Run immediately when entering the active + visible + unpaused state (default true). */
  immediate?: boolean;
  /** Maximum backoff delay (ms) on consecutive failures. */
  maxBackoffMs?: number;
  /** Optional visibility override; defaults to `usePageVisible()`. */
  visible?: boolean;
}

/**
 * Shared polling hook honoring page visibility and `manualPaused`, deduplicating in-flight calls,
 * and applying bounded exponential backoff on consecutive errors.
 */
export function usePolling(
  fn: () => PollResult | Promise<PollResult>,
  intervalMs: number,
  options: UsePollingOptions = {}
): void {
  const { active = true, manualPaused = false, immediate = true, maxBackoffMs, visible } = options;
  const pageVisible = usePageVisible();
  const effectiveVisible = visible !== undefined ? visible : pageVisible;
  const enabled = active && effectiveVisible && !manualPaused;

  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    if (!enabled) return;
    const ctrl = createPollingController(() => fnRef.current(), {
      intervalMs,
      maxBackoffMs,
      immediate,
    });
    ctrl.start();
    return () => {
      ctrl.stop();
    };
  }, [enabled, intervalMs, maxBackoffMs, immediate]);
}
