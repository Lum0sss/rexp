import { test } from "node:test";
import assert from "node:assert/strict";
import { formatAgo, formatDuration, formatTick, formatTime, formatWatts, isNodeStale, percentOf, serverNow } from "../src/lib/format.ts";

test("formatDuration never renders NaN / Infinity", () => {
  assert.equal(formatDuration(Number.NaN), "-");
  assert.equal(formatDuration(Number.POSITIVE_INFINITY), "-");
  assert.equal(formatDuration(Number.NEGATIVE_INFINITY), "-");
  assert.equal(formatDuration(-5), "0s");
  assert.equal(formatDuration(59_999), "59s");
  assert.equal(formatDuration(65 * 60_000), "1h 5m");
  assert.equal(formatDuration(2 * 3600_000), "2h");
  assert.equal(formatDuration(26 * 3600_000), "1d 2h");
});

test("time helpers degrade to a placeholder on missing stamps", () => {
  assert.equal(formatTime(Number.NaN), "-");
  assert.equal(formatTime(0), "-");
  assert.equal(formatTick(Number.NaN, 60_000), "");
  assert.equal(formatAgo(Number.NaN), "-");
  assert.equal(formatAgo(-1000), "0s 前");
  assert.equal(formatWatts(Number.NaN), "-");
  assert.equal(formatWatts(2320), "2.32 kW");
  assert.equal(percentOf(5, 0), 0);
  assert.equal(percentOf(150, 100), 100);
});

test("serverNow maps the browser clock onto the hub clock", () => {
  assert.equal(serverNow(0, 1_000), 1_000);
  assert.equal(serverNow(-60_000, 1_000_000), 940_000);
  assert.equal(serverNow(undefined, 5_000), 5_000);
  assert.equal(serverNow(Number.NaN, 5_000), 5_000, "no snapshot yet → browser clock");
});

test("staleness is judged on the hub clock: a skewed laptop clock flags nothing", () => {
  const hubNow = 1_700_000_000_000;
  const updatedAt = hubNow - 3_000; // fresh on the hub
  const browserAhead = hubNow + 5 * 60_000; // laptop clock 5 min fast
  const offset = hubNow - browserAhead; // what AppShell derives from snapshot.ts
  assert.equal(isNodeStale(updatedAt, browserAhead), true, "raw browser clock would cry wolf");
  assert.equal(isNodeStale(updatedAt, serverNow(offset, browserAhead)), false);
  assert.equal(isNodeStale(hubNow - 30_000, serverNow(offset, browserAhead)), true, "really old stays stale");
  assert.equal(isNodeStale(Number.NaN, hubNow), false);
  assert.equal(isNodeStale(0, hubNow), false, "never reported ≠ stale");
});
