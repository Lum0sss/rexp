export interface PollingControllerOptions {
  intervalMs: number;
  /** Maximum delay (ms) under consecutive-failure exponential backoff. */
  maxBackoffMs?: number;
  /** Run immediately when started (default true). */
  immediate?: boolean;
  setTimer?: (cb: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

export interface PollingController {
  start: () => void;
  stop: () => void;
  /** Trigger a poll run now unless one is already in flight or the controller is stopped. */
  triggerNow: () => void;
  readonly running: boolean;
  readonly inFlight: boolean;
  readonly consecutiveFailures: number;
}

export type PollResult = void | boolean;

/**
 * Pure timeout-chained polling controller (no raw `setInterval`, no React dependency):
 * - deduplicates overlapping in-flight async calls;
 * - applies bounded exponential backoff on consecutive failures (rejected promises or explicit
 *   `false` return values for handled errors) and resets on success (`true` / `undefined`);
 * - cancels pending timers cleanly on `stop()`.
 */
export function createPollingController(
  fn: () => PollResult | Promise<PollResult>,
  options: PollingControllerOptions
): PollingController {
  const baseMs = Math.max(100, Math.round(options.intervalMs));
  const maxBackoffMs = Math.max(baseMs, Math.round(options.maxBackoffMs ?? Math.min(baseMs * 8, 120_000)));
  const immediate = options.immediate !== false;
  const setTimer = options.setTimer ?? ((cb, ms) => setTimeout(cb, ms));
  const clearTimer = options.clearTimer ?? ((id) => clearTimeout(id));

  let active = false;
  let inFlight = false;
  let consecutiveFailures = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let runEpoch = 0;

  const cancelTimer = () => {
    if (timer !== null) {
      clearTimer(timer);
      timer = null;
    }
  };

  const nextDelay = (): number => {
    if (consecutiveFailures <= 0) return baseMs;
    const mult = 2 ** Math.min(consecutiveFailures, 4);
    return Math.min(maxBackoffMs, baseMs * mult);
  };

  const schedule = (delayMs: number) => {
    if (!active) return;
    cancelTimer();
    timer = setTimer(() => {
      timer = null;
      void tick();
    }, delayMs);
  };

  const tick = async () => {
    if (!active || inFlight) return;
    inFlight = true;
    const epoch = runEpoch;
    try {
      const outcome = await fn();
      if (epoch === runEpoch) {
        if (outcome === false) consecutiveFailures += 1;
        else consecutiveFailures = 0;
      }
    } catch {
      if (epoch === runEpoch) consecutiveFailures += 1;
    } finally {
      inFlight = false;
      if (active && epoch === runEpoch) {
        schedule(nextDelay());
      }
    }
  };

  return {
    start() {
      if (active) return;
      active = true;
      runEpoch += 1;
      consecutiveFailures = 0;
      if (immediate) void tick();
      else schedule(baseMs);
    },
    stop() {
      if (!active && timer === null) return;
      active = false;
      runEpoch += 1;
      cancelTimer();
    },
    triggerNow() {
      if (!active || inFlight) return;
      cancelTimer();
      void tick();
    },
    get running() {
      return active;
    },
    get inFlight() {
      return inFlight;
    },
    get consecutiveFailures() {
      return consecutiveFailures;
    },
  };
}
