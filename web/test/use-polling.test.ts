import { test } from "node:test";
import assert from "node:assert/strict";
import { createPollingController } from "../src/lib/polling-core.ts";

function fakeTimers() {
  let nextId = 1;
  const scheduled = new Map();
  const delays = [];
  return {
    delays,
    scheduled,
    setTimer(cb, ms) {
      const id = nextId++;
      scheduled.set(id, { cb, ms });
      delays.push(ms);
      return id;
    },
    clearTimer(id) {
      scheduled.delete(id);
    },
    async fireNext() {
      const first = scheduled.entries().next();
      if (first.done) return false;
      const [id, entry] = first.value;
      scheduled.delete(id);
      entry.cb();
      await Promise.resolve();
      await Promise.resolve();
      return true;
    },
  };
}

test("polling controller runs immediately, chains timeouts, and cancels cleanly on stop", async () => {
  const timers = fakeTimers();
  let runs = 0;
  const ctrl = createPollingController(
    async () => {
      runs += 1;
    },
    { intervalMs: 5000, immediate: true, setTimer: timers.setTimer, clearTimer: timers.clearTimer }
  );

  ctrl.start();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(runs, 1);
  assert.deepEqual(timers.delays, [5000]);

  await timers.fireNext();
  assert.equal(runs, 2);
  assert.deepEqual(timers.delays, [5000, 5000]);

  ctrl.stop();
  assert.equal(ctrl.running, false);
  assert.equal(timers.scheduled.size, 0, "stop clears pending timer");
});

test("polling controller deduplicates overlapping in-flight requests", async () => {
  const timers = fakeTimers();
  let runs = 0;
  let resolveRun = null;
  const ctrl = createPollingController(
    () =>
      new Promise((resolve) => {
        runs += 1;
        resolveRun = resolve;
      }),
    { intervalMs: 1000, immediate: true, setTimer: timers.setTimer, clearTimer: timers.clearTimer }
  );

  ctrl.start();
  assert.equal(runs, 1);
  assert.equal(ctrl.inFlight, true);
  assert.equal(timers.scheduled.size, 0, "next poll is not scheduled while current call is in flight");

  // Extra triggerNow while in flight is dropped.
  ctrl.triggerNow();
  assert.equal(runs, 1);

  resolveRun();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(ctrl.inFlight, false);
  assert.equal(timers.scheduled.size, 1, "next poll is scheduled only after completion");

  ctrl.stop();
});

test("polling controller applies bounded exponential backoff on failures and resets on success", async () => {
  const timers = fakeTimers();
  let shouldFail = true;
  const ctrl = createPollingController(
    async () => {
      if (shouldFail) throw new Error("boom");
    },
    {
      intervalMs: 1000,
      maxBackoffMs: 6000,
      immediate: true,
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    }
  );

  ctrl.start();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(ctrl.consecutiveFailures, 1);
  assert.deepEqual(timers.delays, [2000]);

  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 2);
  assert.deepEqual(timers.delays, [2000, 4000]);

  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 3);
  assert.deepEqual(timers.delays, [2000, 4000, 6000], "backoff capped at maxBackoffMs");

  shouldFail = false;
  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 0);
  assert.deepEqual(timers.delays, [2000, 4000, 6000, 1000], "success resets delay to base interval");

  ctrl.stop();
});

test("polling controller treats explicit false return as handled failure and resets on true", async () => {
  const timers = fakeTimers();
  let outcome = false;
  const ctrl = createPollingController(
    async () => outcome,
    {
      intervalMs: 1000,
      maxBackoffMs: 6000,
      immediate: true,
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    }
  );

  ctrl.start();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(ctrl.consecutiveFailures, 1);
  assert.deepEqual(timers.delays, [2000]);

  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 2);
  assert.deepEqual(timers.delays, [2000, 4000]);

  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 3);
  assert.deepEqual(timers.delays, [2000, 4000, 6000], "handled failure backoff capped at maxBackoffMs");

  outcome = true;
  await timers.fireNext();
  assert.equal(ctrl.consecutiveFailures, 0);
  assert.deepEqual(timers.delays, [2000, 4000, 6000, 1000], "returning true resets delay to base interval");

  ctrl.stop();
});
