import { test } from "node:test";
import assert from "node:assert/strict";
import { createTelemetryStore, OFFSET_EPSILON_MS } from "../src/lib/telemetry-core.ts";

const T0 = 1_700_000_000_000;

function makeSnap(ts, nodes = [], extra = {}) {
  return {
    ts,
    nodes,
    summary: {
      totalNodes: nodes.length,
      onlineNodes: nodes.length,
      totalGpus: 0,
      activeGpus: 0,
      idleGpus: 0,
      usedVramMiB: 0,
      totalVramMiB: 0,
      totalPowerW: 0,
      totalPowerLimitW: 0,
      maxTempC: null,
      usedCores: 0,
      totalCores: 0,
      usedMemBytes: 0,
      totalMemBytes: 0,
      hourlyCost: 0,
    },
    ...extra,
  };
}

test("telemetry store notifies subscribers on newer frames and suppresses stale frames", () => {
  const store = createTelemetryStore();
  let notifications = 0;
  const unsub = store.subscribe(() => {
    notifications += 1;
  });

  const s1 = makeSnap(T0 + 2000, [{ id: "n1", name: "n1", status: "running", noGpu: false, gpus: [], cpu: null, channels: {}, updatedAt: T0 + 2000 }]);
  store.applySnapshot(s1, T0 + 2000);
  assert.equal(notifications, 1);
  assert.equal(store.getSnapshot(), s1);

  // Older frame is rejected by mergeSnapshot -> zero notifications.
  const stale = makeSnap(T0 + 1000, [{ id: "n1", name: "n1", status: "running", noGpu: false, gpus: [], cpu: null, channels: {}, updatedAt: T0 + 1000 }]);
  store.applySnapshot(stale, T0 + 2500);
  assert.equal(notifications, 1);
  assert.equal(store.getSnapshot(), s1);

  unsub();
  store.applySnapshot(makeSnap(T0 + 4000, []), T0 + 4000);
  assert.equal(notifications, 1, "unsubscribed listener is not notified");
});

test("telemetry store applies clock-offset epsilon gating and ignores older pings", () => {
  const store = createTelemetryStore();
  let notifications = 0;
  store.subscribe(() => {
    notifications += 1;
  });

  // Offset within epsilon (500ms <= 1000ms) stays 0.
  store.noteHubTs(T0 + 500, T0);
  assert.equal(store.getServerOffsetMs(), 0);
  assert.equal(notifications, 0);

  // Offset beyond epsilon (5000ms > 1000ms) updates and notifies.
  store.noteHubTs(T0 + 5000, T0);
  assert.equal(store.getServerOffsetMs(), 5000);
  assert.equal(notifications, 1);

  // Small jitter around 5000ms (5400ms, diff 400ms <= 1000ms) does not churn.
  store.noteHubTs(T0 + 6400, T0 + 1000);
  assert.equal(store.getServerOffsetMs(), 5000);
  assert.equal(notifications, 1);

  // Older timestamp never moves the offset backwards.
  store.noteHubTs(T0 + 1000, T0 + 2000);
  assert.equal(store.getServerOffsetMs(), 5000);
  assert.equal(notifications, 1);

  // Drift > OFFSET_EPSILON_MS updates cleanly.
  store.noteHubTs(T0 + 10000 + OFFSET_EPSILON_MS + 500, T0 + 5000);
  assert.equal(store.getServerOffsetMs(), 5000 + OFFSET_EPSILON_MS + 500);
  assert.equal(notifications, 2);

  store.reset();
  assert.equal(store.getSnapshot(), null);
  assert.equal(store.getServerOffsetMs(), 0);
});
