import { test } from "node:test";
import assert from "node:assert/strict";
import { addGpusToSummary, gpuChannelFailed, mergeSnapshot } from "../src/lib/snapshot-merge.ts";

const T0 = 1_700_000_000_000;

function gpu(index, extra = {}) {
  return {
    index,
    uuid: `GPU-${index}`,
    name: "RTX 4090",
    util: 0,
    memUsedMiB: 1000,
    memTotalMiB: 24000,
    memFreeMiB: 23000,
    powerW: 100,
    powerLimitW: 450,
    tempC: 40,
    fanPct: null,
    clockGrMHz: null,
    processes: [],
    idleSince: T0 - 60_000,
    ...extra,
  };
}

function node(id, gpus, extra = {}) {
  return {
    id,
    name: id,
    noGpu: false,
    gpus,
    cpu: null,
    channels: { gpu: { state: "connected", error: "", at: T0 } },
    updatedAt: T0,
    gpuUpdatedAt: T0,
    ...extra,
  };
}

function summary(extra = {}) {
  return {
    totalNodes: 1,
    onlineNodes: 1,
    totalGpus: 0,
    activeGpus: 0,
    idleGpus: 0,
    excludedGpus: 0,
    drainedGpus: 0,
    stalledGpus: 0,
    lightOccupiedGpus: 0,
    usedVramMiB: 0,
    totalVramMiB: 0,
    freeVramMiB: 0,
    totalPowerW: 0,
    totalPowerLimitW: 0,
    maxTempC: null,
    usedCores: 0,
    totalCores: 0,
    usedMemBytes: 0,
    totalMemBytes: 0,
    hourlyCost: 0,
    ...extra,
  };
}

function snap(ts, nodes, extra = {}) {
  return { ts, nodes, summary: summary(), ...extra };
}

test("first snapshot passes through untouched", () => {
  const next = snap(T0, [node("a", [])]);
  assert.equal(mergeSnapshot(null, next), next);
});

test("an older frame never rolls the view back in time", () => {
  const prev = snap(T0 + 2000, [node("a", [gpu(0)])]);
  const stale = snap(T0 + 1000, [node("a", [gpu(0, { util: 99 })])]);
  assert.equal(mergeSnapshot(prev, stale), prev);
});

test("a transient empty GPU poll keeps the previous readings and their timestamp", () => {
  const readings = [gpu(0), gpu(1)];
  const prev = snap(T0, [node("a", readings, { gpuUpdatedAt: T0 - 500 })]);
  const next = snap(T0 + 1500, [node("a", [], { updatedAt: T0 + 1500, gpuUpdatedAt: T0 + 1500 })]);
  const out = mergeSnapshot(prev, next);
  assert.notEqual(out, next);
  assert.equal(out.nodes[0].gpus, readings);
  // Last real reading time stays, so a collector that keeps answering empty goes stale.
  assert.equal(out.nodes[0].gpuUpdatedAt, T0 - 500);
  // Everything else comes from the new frame.
  assert.equal(out.nodes[0].updatedAt, T0 + 1500);
  assert.equal(out.ts, T0 + 1500);
});

test("missing gpuUpdatedAt falls back to the ts of the frame that still had readings", () => {
  const prev = snap(T0, [node("a", [gpu(0)], { gpuUpdatedAt: undefined })]);
  const next = snap(T0 + 1500, [node("a", [], { gpuUpdatedAt: T0 + 1500 })]);
  assert.equal(mergeSnapshot(prev, next).nodes[0].gpuUpdatedAt, T0);
});

test("consecutive empty polls keep carrying the same readings and the first stamp", () => {
  const readings = [gpu(0)];
  const s1 = snap(T0, [node("a", readings, { gpuUpdatedAt: T0 })]);
  const s2 = mergeSnapshot(s1, snap(T0 + 1500, [node("a", [], { gpuUpdatedAt: T0 + 1500 })]));
  const s3 = mergeSnapshot(s2, snap(T0 + 3000, [node("a", [], { gpuUpdatedAt: T0 + 3000 })]));
  assert.equal(s3.nodes[0].gpus, readings);
  assert.equal(s3.nodes[0].gpuUpdatedAt, T0);
});

test("an explicit GPU channel error shows the error instead of old readings", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  const withError = snap(T0 + 1500, [
    node("a", [], { channels: { gpu: { state: "connected", error: "nvidia-smi: command not found", at: T0 } } }),
  ]);
  assert.deepEqual(mergeSnapshot(prev, withError).nodes[0].gpus, []);
  const nvml = snap(T0 + 1500, [node("a", [], { channels: { gpu: { state: "nvml-error", error: "", at: T0 } } })]);
  assert.deepEqual(mergeSnapshot(prev, nvml).nodes[0].gpus, []);
});

test("noGpu nodes and nodes that never had readings are left alone", () => {
  const prev = snap(T0, [node("a", [gpu(0)]), node("b", [])]);
  const next = snap(T0 + 1500, [node("a", [], { noGpu: true }), node("b", [])]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out, next);
  assert.deepEqual(out.nodes[0].gpus, []);
});

test("fresh non-empty readings always replace the previous ones", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  const fresh = [gpu(0, { util: 80 })];
  const next = snap(T0 + 1500, [node("a", fresh)]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out, next);
  assert.equal(out.nodes[0].gpus, fresh);
});

test("carried cards are added back into the hub summary with the hub's rules", () => {
  const readings = [
    gpu(0, { util: 50, memUsedMiB: 20000, memFreeMiB: 4000, powerW: 300.4, tempC: 71, idleSince: null }),
    gpu(1, { powerW: 100.4 }),
    gpu(2, { excluded: true, tempC: 99 }),
    gpu(3, { drained: true, drainReason: "hardware_fault: xid 79", tempC: 98 }),
    gpu(4, { drained: true, drainReason: "manual_exclude: maintenance", idleSince: T0, lightOccupied: false }),
  ];
  const prev = snap(T0, [node("a", readings), node("b", [gpu(0)])]);
  const next = snap(T0 + 1500, [node("a", []), node("b", [gpu(0)])], {
    summary: summary({ totalGpus: 1, idleGpus: 1, usedVramMiB: 1000, totalVramMiB: 24000, freeVramMiB: 23000, totalPowerW: 100, totalPowerLimitW: 450, maxTempC: 40 }),
  });
  const s = mergeSnapshot(prev, next).summary;
  assert.equal(s.totalGpus, 1 + 3); // two fault-masked cards never count as capacity
  assert.equal(s.excludedGpus, 2);
  assert.equal(s.activeGpus, 1);
  assert.equal(s.idleGpus, 1 + 1); // gpu 1 idle; gpu 4 is drained
  assert.equal(s.drainedGpus, 1);
  assert.equal(s.usedVramMiB, 1000 + 20000 + 1000 + 1000);
  assert.equal(s.totalVramMiB, 24000 * 4);
  assert.equal(s.freeVramMiB, 23000 + 4000 + 23000 + 23000);
  assert.equal(s.totalPowerW, Math.round(100 + 300.4 + 100.4 + 100));
  assert.equal(s.maxTempC, 71);
});

test("older hubs without optional summary counters stay without them", () => {
  const base = summary();
  delete base.excludedGpus;
  delete base.freeVramMiB;
  const s = addGpusToSummary(base, [gpu(0), gpu(1, { excluded: true })]);
  assert.equal(s.totalGpus, 1);
  assert.equal("excludedGpus" in s, false);
  assert.equal("freeVramMiB" in s, false);
});

test("gpuChannelFailed reads both the error text and the error states", () => {
  assert.equal(gpuChannelFailed({ channels: {} }), false);
  assert.equal(gpuChannelFailed({ channels: { gpu: { state: "connected", error: "", at: 0 } } }), false);
  assert.equal(gpuChannelFailed({ channels: { gpu: { state: "connected", error: "boom", at: 0 } } }), true);
  assert.equal(gpuChannelFailed({ channels: { gpu: { state: "error", error: "", at: 0 } } }), true);
});
