import { test } from "node:test";
import assert from "node:assert/strict";
import {
  attentionReasons,
  deriveNodeStatus,
  gpuView,
  isMuted,
  nodeAgg,
  slurmAlert,
  sortedGpus,
} from "../src/plugins/monitor/node-state.ts";

const NOW = 1_700_000_000_000;

function gpu(index, extra = {}) {
  return {
    index,
    uuid: `GPU-${index}`,
    name: "NVIDIA GeForce RTX 4090",
    util: 0,
    memUsedMiB: 0,
    memTotalMiB: 24576,
    powerW: 30,
    powerLimitW: 450,
    tempC: 40,
    fanPct: 30,
    clockGrMHz: 210,
    processes: [],
    idleSince: NOW - 60_000,
    slurmIndex: index,
    ...extra,
  };
}

function node(extra = {}) {
  return {
    id: "node-a",
    provider: "static-ssh",
    name: "node-a",
    group: "lab",
    region: "",
    status: "online",
    os: "linux",
    accelerator: "nvidia",
    noGpu: false,
    protected: false,
    ssh: { alias: "node-a" },
    gpuFilter: null,
    pricing: { amount: 0, unit: "free", currency: "CNY" },
    tags: [],
    capabilities: {},
    meta: {},
    gpus: [gpu(0), gpu(1)],
    cpu: null,
    channels: { gpu: { state: "connected", error: "", at: NOW } },
    health: null,
    updatedAt: NOW - 1_000,
    gpuUpdatedAt: NOW - 1_000,
    sparkline: [],
    ...extra,
  };
}

test("a Slurm-only host (no collector, no SSH) is 'slurm', never stuck on 连接中", () => {
  const st = deriveNodeStatus(node({ ssh: null, channels: {}, gpus: [] }), NOW, false);
  assert.equal(st.state, "slurm");
  assert.equal(st.label, "仅 Slurm");
  assert.equal(st.alert, false);
  assert.equal(isMuted(st), true);

  const down = deriveNodeStatus(node({ ssh: null, channels: {}, gpus: [], slurmState: ["idle*"] }), NOW, false);
  assert.equal(down.state, "slurm");
  assert.equal(down.label, "Slurm NOT_RESPONDING");
  assert.equal(down.tone, "crit");
  assert.equal(down.alert, true);
});

test("Slurm state suffixes are stripped before alerting", () => {
  assert.deepEqual(slurmAlert({ slurmState: ["idle*"] }), { level: "down", states: ["NOT_RESPONDING"] });
  assert.deepEqual(slurmAlert({ slurmState: ["MIXED+DRAIN"] }), { level: "drain", states: ["DRAIN"] });
  assert.deepEqual(slurmAlert({ slurmState: ["drained$"] }), { level: "drain", states: ["DRAINED"] });
  assert.equal(slurmAlert({ slurmState: ["IDLE~"] }), null, "powered-off flag alone is not an alert");
  assert.equal(slurmAlert({ slurmState: ["MIXED"] }), null);
});

test("a live node keeps its readings but carries the Slurm DRAIN overlay", () => {
  const st = deriveNodeStatus(node({ slurmState: ["MIXED+DRAIN"] }), NOW, false);
  assert.equal(st.state, "live");
  assert.equal(st.label, "Slurm DRAIN");
  assert.equal(st.tone, "warn");
  assert.equal(st.alert, true);
});

test("staleness: node readings and GPU readings age separately (hub clock)", () => {
  assert.equal(deriveNodeStatus(node({ updatedAt: NOW - 30_000 }), NOW, false).state, "stale");
  const gpuStale = deriveNodeStatus(node({ gpuUpdatedAt: NOW - 25_000 }), NOW, false);
  assert.equal(gpuStale.state, "stale");
  assert.equal(gpuStale.label, "GPU 读数过期");
  assert.equal(deriveNodeStatus(node({ gpuUpdatedAt: NOW - 25_000, noGpu: true }), NOW, false).state, "live");
  assert.equal(deriveNodeStatus(node(), NOW, false).state, "live");
});

test("frozen, standby, reconnecting and error states", () => {
  assert.equal(deriveNodeStatus(node(), NOW, true).state, "frozen");
  assert.equal(deriveNodeStatus(node({ channels: { gpu: { state: "idle", error: "", at: NOW } } }), NOW, false).state, "standby");
  assert.equal(deriveNodeStatus(node({ channels: { gpu: { state: "reconnecting", error: "", at: NOW } } }), NOW, false).state, "reconnecting");
  const err = deriveNodeStatus(node({ channels: { gpu: { state: "nvml-error", error: "NVML init failed", at: NOW } } }), NOW, false);
  assert.equal(err.state, "error");
  assert.equal(err.detail, "NVML init failed");
});

test("excluded GPUs the hub left out are synthesised as shielded placeholders", () => {
  const n = node({ gpus: [gpu(0), gpu(1), gpu(3)], excludedGpus: [2], excludedGpuReasons: { 2: "hardware_fault:ecc" } });
  const gpus = sortedGpus(n);
  assert.deepEqual(
    gpus.map((g) => g.index),
    [0, 1, 2, 3]
  );
  assert.equal(gpus[2].excluded, true);
  assert.equal(gpus[2].excludedReason, "hardware_fault:ecc");

  const agg = nodeAgg(gpus);
  assert.equal(agg.total, 4);
  assert.equal(agg.faulty, 1);
  assert.equal(agg.usable, 3);
  assert.equal(agg.idle, 3, "a masked card is never idle capacity");

  const v = gpuView(gpus[2]);
  assert.equal(v.mask, "fault");
  assert.equal(v.model, "已屏蔽 GPU");
  assert.equal(v.idle, false);

  assert.deepEqual(sortedGpus(node({ gpus: [], excludedGpus: [2] })), [], "standby host: no fake matrix");
  assert.equal(sortedGpus(node({ gpus: [gpu(0), gpu(2, { excluded: true })], excludedGpus: [2] })).length, 2, "no duplicates");
});

test("需关注 reasons: critical health check, Slurm trouble, hot / rogue / zombie cards", () => {
  const healthy = node();
  const st = deriveNodeStatus(healthy, NOW, false);
  assert.deepEqual(attentionReasons(healthy, st, { hot: 0, rogue: 0, zombie: 0 }), []);

  const crit = node({ health: { status: "critical", checkedAt: NOW, gpus: [], findings: [] } });
  assert.ok(attentionReasons(crit, deriveNodeStatus(crit, NOW, false), { hot: 0, rogue: 0, zombie: 0 }).includes("硬件体检异常"));

  const drained = node({ slurmState: ["DRAIN"] });
  const reasons = attentionReasons(drained, deriveNodeStatus(drained, NOW, false), { hot: 1, rogue: 2, zombie: 0 });
  assert.deepEqual(reasons, ["Slurm DRAIN", "1 张过热", "2 张野进程"], "the Slurm label is not listed twice");

  // Paused browser: the overlay is hidden by the frozen state, but the node still needs attention.
  const frozenReasons = attentionReasons(drained, deriveNodeStatus(drained, NOW, true), { hot: 0, rogue: 0, zombie: 0 });
  assert.deepEqual(frozenReasons, ["Slurm DRAIN"]);
});
