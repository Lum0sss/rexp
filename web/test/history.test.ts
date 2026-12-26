import { test } from "node:test";
import assert from "node:assert/strict";
import { downsample, mergeHistory, MERGE_BUCKET_MS } from "../src/lib/history.ts";

const pt = (ts, extra = {}) => ({ ts, cpuPct: 10, memPct: 20, gpus: [{ index: 0, util: 50, memPct: 40, temp: 60, power: 200 }], ...extra });
const WINDOW = 15 * 60_000;

test("a steady 500 ms cadence is not cascaded into a single point", () => {
  const points = Array.from({ length: 10 }, (_, i) => pt(i * 500));
  const merged = mergeHistory([], points, WINDOW);
  assert.equal(MERGE_BUCKET_MS, 800);
  assert.equal(merged.length, 5, "one point per 800 ms bucket anchored on its first sample");
  for (let i = 1; i < merged.length; i++) assert.ok(merged[i].ts > merged[i - 1].ts, "sorted, strictly increasing");
});

test("the normal ~1.5 s backend cadence keeps every sample", () => {
  const points = Array.from({ length: 20 }, (_, i) => pt(i * 1500));
  assert.equal(mergeHistory([], points, WINDOW).length, 20);
});

test("GPU and CPU readings of one tick fold together, later values win, gaps are filled", () => {
  const merged = mergeHistory(
    [pt(10_000, { cpuPct: 11, memPct: null })],
    [pt(10_300, { cpuPct: null, memPct: 33, gpus: [] })],
    WINDOW
  );
  assert.equal(merged.length, 1);
  assert.equal(merged[0].cpuPct, 11, "missing CPU filled from the earlier sample");
  assert.equal(merged[0].memPct, 33);
  assert.equal(merged[0].gpus.length, 1, "empty GPU list does not wipe the earlier reading");
});

test("points without a gpus array are normalised and non-finite stamps dropped", () => {
  const merged = mergeHistory([], [{ ts: 1_000, cpuPct: 1, memPct: 1 }, { ts: Number.NaN, cpuPct: 2, memPct: 2, gpus: [] }], WINDOW);
  assert.equal(merged.length, 1);
  assert.deepEqual(merged[0].gpus, []);
  assert.doesNotThrow(() => downsample([{ ts: 1, cpuPct: 1, memPct: 1 }, { ts: 2, cpuPct: 1, memPct: 1 }], 1));
});

test("the window trims behind the newest sample", () => {
  const points = Array.from({ length: 30 }, (_, i) => pt(i * 60_000));
  const merged = mergeHistory([], points, 10 * 60_000);
  assert.equal(merged[0].ts, 19 * 60_000);
  assert.equal(merged[merged.length - 1].ts, 29 * 60_000);
});

test("an empty incoming batch returns an already-clean base list as the same array", () => {
  const base = [pt(1), pt(2_000)];
  assert.equal(mergeHistory(base, [], WINDOW), base);
});

test("an empty incoming batch still normalises, sorts, dedups and trims the base list", () => {
  const base = [
    { ts: 600_000, cpuPct: 5, memPct: 5 }, // no gpus array
    pt(0), // outside a 5-minute window behind the newest sample
    pt(400_000),
    pt(400_300, { cpuPct: null, memPct: 77, gpus: [] }), // same backend tick as 400_000
    pt(400_000), // exact duplicate stamp
    { ts: Number.NaN, cpuPct: 1, memPct: 1, gpus: [] },
  ];
  const merged = mergeHistory(base, [], 5 * 60_000);
  assert.notEqual(merged, base);
  // 400_000 and 400_300 fold into one point stamped with the later sample; 0 falls out of the window.
  assert.deepEqual(merged.map((p) => p.ts), [400_300, 600_000], "sorted, deduped, trimmed to the window");
  assert.equal(merged[0].memPct, 77, "the later sample of the tick wins");
  assert.equal(merged[0].cpuPct, 10, "gaps filled from the earlier sample");
  assert.equal(merged[0].gpus.length, 1, "an empty GPU list does not wipe the earlier reading");
  assert.deepEqual(merged[1].gpus, [], "missing gpus normalised to []");
  assert.ok(merged.every((p) => Array.isArray(p.gpus)));
});
