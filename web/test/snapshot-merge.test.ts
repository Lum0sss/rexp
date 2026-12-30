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
    status: "running",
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
  assert.equal(out.nodes[0], next.nodes[0]);
  assert.deepEqual(out.nodes[0].gpus, []);
  assert.equal(out.nodes[1], prev.nodes[1], "unchanged node b reuses its previous reference");
  assert.deepEqual(out.nodes[1].gpus, []);
});

test("fresh non-empty readings always replace the previous ones", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  const fresh = [gpu(0, { util: 80 })];
  const next = snap(T0 + 1500, [node("a", fresh)]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0], next.nodes[0]);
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

test("a carried idle RTX PRO 6000 (R595 util 100 %, pmon 0) is idle, never active", () => {
  const pro6000 = gpu(0, {
    name: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    util: 100,
    memUsedMiB: 0,
    memTotalMiB: 97887,
    memFreeMiB: 97887,
    processes: [],
    idleSince: T0 - 60_000,
    pmonAvailable: true,
    pmonSmPct: 0,
    pmonMemPct: 0,
  });
  const prev = snap(T0, [node("a", [pro6000])]);
  const next = snap(T0 + 1500, [node("a", [])], { summary: summary() });
  const s = mergeSnapshot(prev, next).summary;
  assert.equal(s.totalGpus, 1);
  assert.equal(s.activeGpus, 0, "device util is never read while pmon reports no activity");
  assert.equal(s.idleGpus, 1);

  // Same Hub rule for the other branches: pmon ≥ 30 % is active, no pmon falls back to util.
  const mixed = addGpusToSummary(summary(), [
    gpu(0, { util: 100, idleSince: null, pmonAvailable: true, pmonSmPct: 0, pmonMemPct: 45 }),
    gpu(1, { util: 90, idleSince: null }),
    gpu(2, { util: 90, idleSince: T0, pmonAvailable: false }),
  ]);
  assert.equal(mixed.activeGpus, 2, "pmon memory-controller 45 % and a legacy util 90 % card; the Hub-idle card is not active");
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

test("a node that left the new frame is not resurrected by the carry", () => {
  const readings = [gpu(0)];
  const prev = snap(T0, [node("a", readings), node("b", [gpu(0), gpu(1)])]);
  const next = snap(T0 + 1500, [node("a", [])], { summary: summary({ totalNodes: 1 }) });
  const out = mergeSnapshot(prev, next);
  assert.deepEqual(out.nodes.map((n) => n.id), ["a"]);
  assert.equal(out.nodes[0].gpus, readings);
  assert.equal(out.summary.totalGpus, 1, "only the carried cards of nodes still present are counted");
  // Nothing to carry at all: the frame passes through untouched.
  const fresh = snap(T0 + 3000, [node("a", [gpu(0, { util: 10 })])]);
  assert.equal(mergeSnapshot(out, fresh), fresh);
});

test("a stopped node never inherits GPU readings", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  const stopped = snap(T0 + 1500, [node("a", [], { status: "stopped", channels: {} })], {
    summary: summary({ onlineNodes: 0 }),
  });
  const out = mergeSnapshot(prev, stopped);
  assert.equal(out, stopped);
  assert.deepEqual(out.nodes[0].gpus, []);
  assert.equal(out.summary.onlineNodes, 0);
  assert.equal(out.summary.totalGpus, 0);
});

test("a frame without a finite ts never replaces one with a finite ts", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  for (const ts of [Number.NaN, Infinity, null, undefined, "1700000001000"]) {
    assert.equal(mergeSnapshot(prev, snap(ts, [node("a", [gpu(0, { util: 99 })])])), prev, `ts=${String(ts)}`);
  }
  // A malformed current frame does not block a well-formed newer one.
  const broken = snap(Number.NaN, [node("a", [gpu(0)])]);
  const good = snap(T0, [node("a", [gpu(0, { util: 5 })])]);
  assert.equal(mergeSnapshot(broken, good).nodes[0].gpus[0].util, 5);
});

test("a malformed gpuUpdatedAt on the carried node falls back to the previous frame's ts", () => {
  for (const bad of [Number.NaN, Infinity, -5, 0, "1700000000000", null]) {
    const prev = snap(T0, [node("a", [gpu(0)], { gpuUpdatedAt: bad })]);
    const next = snap(T0 + 1500, [node("a", [], { gpuUpdatedAt: T0 + 1500 })]);
    assert.equal(mergeSnapshot(prev, next).nodes[0].gpuUpdatedAt, T0, `gpuUpdatedAt=${String(bad)}`);
  }
});

test("reconnecting GPU channel (no error) keeps the readings and counts the node online again", () => {
  const readings = [gpu(0), gpu(1)];
  const prev = snap(T0, [node("a", readings)]);
  // The hub did not count it online: running, but no connected channel, no GPUs and no CPU reading.
  const next = snap(T0 + 1500, [node("a", [], { cpu: null, channels: { gpu: { state: "reconnecting", error: "", at: T0 } } })], {
    summary: summary({ totalNodes: 1, onlineNodes: 0 }),
  });
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0].gpus, readings);
  assert.equal(out.nodes[0].channels.gpu.state, "reconnecting", "the channel state still comes from the new frame");
  assert.equal(out.summary.onlineNodes, 1);
  assert.equal(out.summary.totalGpus, 2);
});

test("onlineNodes is left alone when the hub already counted the node", () => {
  const prev = snap(T0, [node("a", [gpu(0)]), node("b", [gpu(0)])]);
  const next = snap(
    T0 + 1500,
    [
      node("a", []), // GPU channel still connected
      node("b", [], { cpu: { cores: 8 }, channels: { gpu: { state: "reconnecting", error: "", at: T0 } } }), // CPU reading
    ],
    { summary: summary({ totalNodes: 2, onlineNodes: 2 }) }
  );
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0].gpus.length, 1);
  assert.equal(out.nodes[1].gpus.length, 1);
  assert.equal(out.summary.onlineNodes, 2);
});

test("onlineNodes never exceeds totalNodes, and older summaries without it stay untouched", () => {
  const prev = snap(T0, [node("a", [gpu(0)])]);
  const reconnecting = { cpu: null, channels: { gpu: { state: "reconnecting", error: "", at: T0 } } };
  const inconsistent = snap(T0 + 1500, [node("a", [], reconnecting)], { summary: summary({ totalNodes: 1, onlineNodes: 1 }) });
  assert.equal(mergeSnapshot(prev, inconsistent).summary.onlineNodes, 1);
  const base = summary({ totalNodes: 1 });
  delete base.onlineNodes;
  const older = snap(T0 + 1500, [node("a", [], reconnecting)], { summary: base });
  assert.equal("onlineNodes" in mergeSnapshot(prev, older).summary, false);
});

test("structural node reuse: unchanged nodes keep exact previous references across SSE frames", () => {
  const nA = node("a", [gpu(0, { util: 12 })], { cpu: { cores: 16, usedCores: 2, memUsedBytes: 1000, memTotalBytes: 8000, load1: "1.0", isContainer: false } });
  const nB = node("b", [gpu(0, { util: 80 })]);
  const prev = snap(T0, [nA, nB]);
  // Fresh JSON-parsed clone with only node b changed; node a is structurally identical.
  const next = snap(T0 + 1500, [
    JSON.parse(JSON.stringify(nA)),
    node("b", [gpu(0, { util: 92 })], { updatedAt: T0 + 1500, gpuUpdatedAt: T0 + 1500 }),
  ]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0], prev.nodes[0], "unchanged node keeps exact prev reference for React.memo");
  assert.notEqual(out.nodes[1], prev.nodes[1], "changed node receives the new object");
  assert.equal(out.nodes[1].gpus[0].util, 92);
});

test("structural reuse: all-unchanged cluster reuses prev.nodes array and prev.summary", () => {
  const prev = snap(T0, [node("a", [gpu(0)]), node("b", [gpu(0, { util: 40 })])], {
    summary: summary({ totalNodes: 2, onlineNodes: 2, totalGpus: 2, activeGpus: 1 }),
  });
  const clone = JSON.parse(JSON.stringify(prev));
  clone.ts = T0 + 1500;
  const out = mergeSnapshot(prev, clone);
  assert.equal(out.ts, T0 + 1500);
  assert.equal(out.nodes, prev.nodes, "nodes array reference is reused when every node is unchanged");
  assert.equal(out.summary, prev.summary, "summary reference is reused when structurally identical");
});

test("structural reuse: heartbeat-only timestamp advance keeps fresh stamps while reusing gpus/cpu/health subtrees", () => {
  const cpu = { cores: 24, usedCores: 2.4, memUsedBytes: 16 * 1024 ** 3, memTotalBytes: 64 * 1024 ** 3, load1: "-", isContainer: false };
  const health = { status: "healthy", checkedAt: T0 - 10_000, checks: [] };
  const prev = snap(T0, [node("win", [gpu(0, { util: 1 })], { cpu, health })]);
  const next = snap(T0 + 2000, [
    node("win", [gpu(0, { util: 1 })], {
      cpu: { ...cpu },
      health: { ...health, checks: [] },
      updatedAt: T0 + 2000,
      gpuUpdatedAt: T0 + 2000,
      channels: { gpu: { state: "connected", error: "", at: T0 + 2000 } },
    }),
  ]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0].updatedAt, T0 + 2000, "fresh updatedAt is preserved so staleness never false-triggers");
  assert.equal(out.nodes[0].gpuUpdatedAt, T0 + 2000, "fresh gpuUpdatedAt is preserved");
  assert.equal(out.nodes[0].gpus, prev.nodes[0].gpus, "unchanged gpus array reference is reused");
  assert.equal(out.nodes[0].cpu, prev.nodes[0].cpu, "unchanged cpu object reference is reused");
  assert.equal(out.nodes[0].health, prev.nodes[0].health, "unchanged health object reference is reused");
});

test("structural reuse: heartbeat-only update on noGpu node preserves empty gpus array reference", () => {
  const cpu = { cores: 32, usedCores: 4, memUsedBytes: 8 * 1024 ** 3, memTotalBytes: 64 * 1024 ** 3, load1: "0.5", isContainer: false };
  const prev = snap(T0, [node("login", [], { noGpu: true, cpu })]);
  const next = snap(T0 + 1500, [
    node("login", [], {
      noGpu: true,
      cpu: { ...cpu },
      updatedAt: T0 + 1500,
    }),
  ]);
  const out = mergeSnapshot(prev, next);
  assert.equal(out.nodes[0].updatedAt, T0 + 1500, "fresh updatedAt is preserved");
  assert.equal(out.nodes[0].gpus, prev.nodes[0].gpus, "empty gpus array reference is reused on noGpu nodes");
  assert.equal(out.nodes[0].cpu, prev.nodes[0].cpu, "unchanged cpu object reference is reused");
});
