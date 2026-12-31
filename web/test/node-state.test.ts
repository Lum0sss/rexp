import { test } from "node:test";
import assert from "node:assert/strict";
import {
  attentionReasons,
  cleanSlurmReason,
  deriveNodeStatus,
  effectiveGpuUtil,
  externalThresholdText,
  gpuStateWord,
  gpuView,
  hasLiveVramTelemetry,
  hasSshCpuTelemetry,
  hostMetricsFallback,
  isGpuBusy,
  isMuted,
  nodeAgg,
  slurmAlert,
  slurmEmptyGpuText,
  slurmHostCapacityText,
  slurmModelSummary,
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

// ── 轻占用 (light-occupied) & real-time free VRAM ─────────────────────────────

const lightGpu = (index, extra = {}) =>
  gpu(index, {
    idleSince: null,
    memUsedMiB: 2048,
    memFreeMiB: 22528,
    lightOccupied: true,
    processes: [{ gpuUuid: `GPU-${index}`, pid: 18299, name: "jupyter", user: "carol", usedMiB: 2048 }],
    owner: { source: "external_light", user: "carol", pids: [18299], processName: "jupyter" },
    ...extra,
  });

test("a light-occupied card renders neutral: own state word, no rogue / zombie, real free VRAM", () => {
  const v = gpuView(lightGpu(7, { stalled: true, stalledMinutes: 45 }));
  assert.equal(v.light, true);
  assert.equal(v.rogue, false);
  assert.equal(v.zombie, false);
  assert.equal(v.idle, false);
  assert.equal(v.freeMiB, 22528);
  assert.equal(gpuStateWord(v), "轻占用");
  assert.equal(v.memPct, 8.3, "the real (low) VRAM occupancy is drawn");
});

test("nodeAgg counts light cards apart from idle and keeps them out of 需关注", () => {
  const gpus = [
    gpu(0),
    lightGpu(1),
    gpu(2, { idleSince: null, util: 90, memUsedMiB: 20000, owner: { source: "slurm", jobId: "1", jobName: "j", user: "u" } }),
    gpu(3, { idleSince: null, drained: true, drainReason: "external_process:alice_pid1", memUsedMiB: 500 }),
  ];
  const agg = nodeAgg(gpus);
  assert.equal(agg.idle, 1);
  assert.equal(agg.light, 1);
  assert.equal(agg.rogue, 1, "the external_process drain is still a 野进程");
  assert.equal(agg.zombie, 0);
  assert.equal(agg.maxFreeMiB, 24576, "idle card 0 has the most free VRAM; the drained card 3 is not counted");

  const n = node({ gpus: [gpu(0, { idleSince: null }), lightGpu(1)] });
  const st = deriveNodeStatus(n, NOW, false);
  const lightOnly = nodeAgg(n.gpus);
  assert.equal(lightOnly.idle, 0);
  assert.equal(lightOnly.light, 1);
  assert.deepEqual(attentionReasons(n, st, lightOnly), [], "轻占用 never asks for attention");
});

test("nodeAgg.maxFreeMiB ignores masked / excluded / drained cards and is null without readings", () => {
  const agg = nodeAgg([
    gpu(0, { memUsedMiB: 20000 }),
    gpu(1, { excluded: true, excludedReason: "hardware_fault:ecc", memUsedMiB: 0 }),
    gpu(2, { drained: true, drainReason: "manual_exclude:maint", memUsedMiB: 0 }),
  ]);
  assert.equal(agg.maxFreeMiB, 24576 - 20000);
  assert.equal(nodeAgg([gpu(0, { memTotalMiB: 0 })]).maxFreeMiB, null);
  assert.equal(nodeAgg([]).maxFreeMiB, null);
});

test("hasLiveVramTelemetry: only live hosts with a reported VRAM total count for the free-VRAM filter", () => {
  const live = node();
  assert.equal(hasLiveVramTelemetry(live, deriveNodeStatus(live, NOW, false)), true);

  const standby = node({ channels: { gpu: { state: "idle", error: "", at: NOW } } });
  assert.equal(hasLiveVramTelemetry(standby, deriveNodeStatus(standby, NOW, false)), false, "standby keeps old readings — not real time");
  assert.equal(hasLiveVramTelemetry(standby, deriveNodeStatus(standby, NOW, true)), false, "a paused browser does not make standby live");

  const slurmOnly = node({ ssh: null, channels: {}, gpus: [] });
  assert.equal(hasLiveVramTelemetry(slurmOnly, deriveNodeStatus(slurmOnly, NOW, false)), false);

  const stale = node({ updatedAt: NOW - 60_000 });
  assert.equal(hasLiveVramTelemetry(stale, deriveNodeStatus(stale, NOW, false)), false);

  const noTotal = node({ gpus: [gpu(0, { memTotalMiB: 0 })] });
  assert.equal(hasLiveVramTelemetry(noTotal, deriveNodeStatus(noTotal, NOW, false)), false);

  const cpuOnly = node({ noGpu: true, gpus: [] });
  assert.equal(hasLiveVramTelemetry(cpuOnly, deriveNodeStatus(cpuOnly, NOW, false)), false);
});

test("externalThresholdText spells out the hub's availability threshold branches", () => {
  assert.equal(
    externalThresholdText(undefined),
    "剩余显存 ≥ 16 GiB（总显存 ≤ 16 GiB 的卡按剩余 ≥ 75%）且进程 SM/显存带宽 ≤ 5%",
    "Hub defaults: SM and memory-controller bounds are both 5"
  );
  // Current Hubs: per-process pmon SM / memory-controller bounds.
  assert.equal(
    externalThresholdText({ freeMemMiB: 8192, freeMemPct: null, maxUtil: 10, maxSmPct: 10, maxMemPct: 10 }),
    "剩余显存 ≥ 8 GiB 且进程 SM/显存带宽 ≤ 10%",
    "equal bounds read as one"
  );
  assert.equal(
    externalThresholdText({ freeMemMiB: 0, freeMemPct: 60, maxUtil: 10, maxSmPct: 10, maxMemPct: 20 }),
    "剩余显存 ≥ 60% 且进程 SM ≤ 10% 且显存带宽 ≤ 20%",
    "different bounds are spelled out apart"
  );
  assert.equal(
    externalThresholdText({ freeMemMiB: 8192, freeMemPct: null, maxUtil: 7, maxMemPct: 5 }),
    "剩余显存 ≥ 8 GiB 且进程 SM ≤ 7% 且显存带宽 ≤ 5%",
    "maxUtil is the legacy alias of maxSmPct"
  );
  // Older Hubs (only maxUtil): judged device-level utilisation before pmon existed.
  assert.equal(externalThresholdText({ freeMemMiB: 8192, freeMemPct: null, maxUtil: 10 }), "剩余显存 ≥ 8 GiB 且算力 ≤ 10%");
  assert.equal(externalThresholdText({ freeMemMiB: 0, freeMemPct: 60, maxUtil: 5 }), "剩余显存 ≥ 60% 且算力 ≤ 5%");
  assert.match(externalThresholdText({ freeMemMiB: null, freeMemPct: null, maxUtil: 5, maxSmPct: 5, maxMemPct: 5 }), /^已关闭/);
});

// ── Process-level pmon vs device-level util (RTX PRO 6000 Blackwell, R595) ────

/** Idle RTX PRO 6000 on driver R595: device util stuck at 100 %, pmon says nothing runs. */
const pro6000Idle = (index, extra = {}) =>
  gpu(index, {
    name: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    util: 100,
    memUsedMiB: 0,
    memTotalMiB: 97887,
    processes: [],
    idleSince: NOW - 120_000,
    pmonAvailable: true,
    pmonSmPct: 0,
    pmonMemPct: 0,
    ...extra,
  });

test("an idle R595 RTX PRO 6000 reporting util 100 % is idle, not busy, and draws 0 % compute", () => {
  const g = pro6000Idle(0);
  assert.equal(isGpuBusy(g), false);
  assert.equal(effectiveGpuUtil(g), 0);
  const v = gpuView(g);
  assert.equal(v.idle, true);
  assert.equal(v.busy, false);
  assert.equal(v.util, 0, "never the device-level 100 %");
  assert.equal(v.level, 0);
  assert.equal(gpuStateWord(v), "空闲");

  const agg = nodeAgg([g]);
  assert.equal(agg.idle, 1);
  assert.equal(agg.busy, 0);
  assert.equal(agg.avgUtil, 0);

  // pmon runs but sent no numbers for an empty card: still 0, never device util.
  const bare = pro6000Idle(1, { pmonSmPct: null, pmonMemPct: undefined });
  assert.equal(effectiveGpuUtil(bare), 0);
  assert.equal(isGpuBusy(bare), false);
});

test("pmon activity drives busy and the compute colour; device util is the fallback only without pmon", () => {
  // A process whose pmon SM is 45 % (memory controller 12 %): busy at 45 %, whatever util says.
  const proc = { gpuUuid: "GPU-0", pid: 4242, name: "python", user: "alice", usedMiB: 30_000, smPct: 45, memPct: 12, pmonType: "C" };
  const working = pro6000Idle(0, { idleSince: null, memUsedMiB: 30_000, processes: [proc], pmonSmPct: 45, pmonMemPct: 12 });
  assert.equal(isGpuBusy(working), true);
  const v = gpuView(working);
  assert.equal(v.util, 45);
  assert.equal(v.level, 2);
  assert.equal(v.busy, true);

  // The Hub's active rule also counts pmon ≥ 30 % on its own (e.g. a pmon-only process row).
  assert.equal(isGpuBusy(pro6000Idle(1, { idleSince: null, pmonSmPct: 45 })), true);
  assert.equal(isGpuBusy(pro6000Idle(1, { idleSince: null, pmonSmPct: 5, pmonMemPct: 31 })), true, "memory-controller bound");
  assert.equal(isGpuBusy(pro6000Idle(1, { idleSince: null, pmonSmPct: 29, pmonMemPct: 29 })), false);
  assert.equal(effectiveGpuUtil(pro6000Idle(1, { pmonSmPct: 12, pmonMemPct: 64 })), 64, "the higher of SM / memory controller");

  // No pmon (older Hub or collector): device util, and the Hub's idle verdict wins over a stale util.
  const legacyBusy = gpu(2, { util: 80, idleSince: null, pmonAvailable: false });
  assert.equal(isGpuBusy(legacyBusy), true);
  assert.equal(gpuView(legacyBusy).util, 80);
  assert.equal(isGpuBusy(gpu(3, { util: 80, idleSince: null })), true, "older Hub without pmon fields");
  const legacyIdle = gpu(4, { util: 100, idleSince: NOW - 60_000, pmonAvailable: false });
  assert.equal(isGpuBusy(legacyIdle), false, "Hub calls it idle: util alone never makes it busy");
  assert.equal(isGpuBusy(gpu(5, { util: 29, idleSince: null })), false);
  assert.equal(isGpuBusy(gpu(6, { util: 0, processes: [proc] })), true, "a compute process is always busy");

  // pmon available but this occupied card was not sampled: device util, as the Hub's stall rule does.
  assert.equal(effectiveGpuUtil(pro6000Idle(7, { idleSince: null, processes: [{ ...proc, smPct: null, memPct: null }], pmonSmPct: null, pmonMemPct: null, util: 73 })), 73);

  // Mixed node: the band's busy count equals the Hub's activeGpus for the same cards.
  const agg = nodeAgg([pro6000Idle(0), working, legacyIdle]);
  assert.equal(agg.busy, 1);
  assert.equal(agg.avgUtil, (0 + 45 + 100) / 3, "a legacy card without pmon keeps its device util");
});

// ── Slurm-only & heterogeneous DCU monitor cards ─────────────────────────────

test("slurmModelSummary maps canonical Slurm GRES names, skips *_faulty unless all faulty, and appends VRAM", () => {
  // Hygon BW1000 + vram64g feature
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: { bw1000: 1 }, features: ["zone-c", "dcu", "gfx936", "vram64g"] })),
    "1× Hygon BW1000 64G"
  );
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: { bw1000: 1 }, features: [] })),
    "1× Hygon BW1000"
  );

  // Canonical NVIDIA + Hygon mappings
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx4090: 4 }, features: [] })), "4× RTX 4090");
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx4090: 4 }, features: ["vram24g"] })),
    "4× RTX 4090 24G"
  );
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx4080s: 2 } })), "2× RTX 4080 SUPER");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx4070s: 1 } })), "1× RTX 4070 SUPER");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx3090: 8 } })), "8× RTX 3090");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { rtx_pro_6000: 4 } })), "4× RTX PRO 6000");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { k100: 4, z100: 2 }, features: ["vram64g"] })), "4× Hygon K100 + 2× Hygon Z100");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { a100: 8 } })), "8× A100");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { h100: 8 } })), "8× H100");
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: { t4: 2 } })), "2× T4");

  // Skip *_faulty when healthy GRES entries exist; retain when all entries are faulty
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: { v100: 6, v100_faulty: 2 } })),
    "6× V100"
  );
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: { v100_faulty: 2 } })),
    "2× V100"
  );

  // Fallback to features + slurmGpusTotal when slurmGpuTypes is empty/absent
  assert.equal(
    slurmModelSummary(node({ gpus: [], slurmGpuTypes: {}, features: ["bw1000", "vram64g"], slurmGpusTotal: 1 })),
    "1× Hygon BW1000 64G"
  );
  assert.equal(
    slurmModelSummary(node({ gpus: [], features: ["gfx936"], slurmGpusTotal: 1 })),
    "1× Hygon BW1000"
  );
  assert.equal(
    slurmModelSummary(node({ gpus: [], features: ["dcu"], slurmGpusTotal: 2 })),
    "2× Hygon DCU"
  );
  assert.equal(
    slurmModelSummary(node({ gpus: [], features: ["dcu"], slurmGpusTotal: null })),
    "Hygon DCU"
  );

  // Genuinely unknown: empty string
  assert.equal(slurmModelSummary(node({ gpus: [], slurmGpuTypes: {}, features: ["zone-a", "fp16"], slurmGpusTotal: null })), "");
  assert.equal(slurmModelSummary(node({ gpus: [], features: [] })), "");
});

test("deriveNodeStatus and slurmEmptyGpuText surface slurmReason cleanly", () => {
  assert.equal(cleanSlurmReason("Not responding"), "Not responding");
  assert.equal(cleanSlurmReason("none"), "");
  assert.equal(cleanSlurmReason("  NONE  "), "");
  assert.equal(cleanSlurmReason(undefined), "");

  const down = node({
    ssh: null,
    channels: {},
    gpus: [],
    slurmState: ["idle*"],
    slurmReason: "Not responding",
  });
  const downStatus = deriveNodeStatus(down, NOW, false);
  assert.equal(downStatus.state, "slurm");
  assert.equal(downStatus.label, "Slurm NOT_RESPONDING");
  assert.equal(downStatus.alert, true);
  assert.ok(downStatus.detail.includes("Not responding"), `expected detail to include slurmReason, got: ${downStatus.detail}`);
  assert.equal(slurmEmptyGpuText(down, downStatus), "Slurm NOT_RESPONDING（Not responding），未配置 SSH 遥测");

  const downNoReason = node({ ssh: null, channels: {}, gpus: [], slurmState: ["DOWN"], slurmReason: "none" });
  const downNoReasonStatus = deriveNodeStatus(downNoReason, NOW, false);
  assert.equal(slurmEmptyGpuText(downNoReason, downNoReasonStatus), "Slurm DOWN，未配置 SSH 遥测");

  const healthySlurm = node({ ssh: null, channels: {}, gpus: [], slurmState: ["IDLE"] });
  const healthyStatus = deriveNodeStatus(healthySlurm, NOW, false);
  assert.equal(healthyStatus.state, "slurm");
  assert.equal(healthyStatus.alert, false);
  assert.equal(slurmEmptyGpuText(healthySlurm, healthyStatus), "仅 Slurm 调度（未配置 SSH 逐卡遥测）");

  const liveDrained = node({ slurmState: ["MIXED+DRAIN"], slurmReason: "ECC fault on GPU 0" });
  const liveDrainedStatus = deriveNodeStatus(liveDrained, NOW, false);
  assert.equal(liveDrainedStatus.state, "live");
  assert.equal(liveDrainedStatus.alert, true);
  assert.ok(liveDrainedStatus.detail.includes("ECC fault on GPU 0"));
});

test("zero-ssh and disabled-CPU-telemetry nodes never render 主机指标等待中 in the card footer", () => {
  const slurmWithCap = node({
    ssh: null,
    channels: {},
    gpus: [],
    cpu: null,
    slurmCpusTotal: 64,
    slurmMemTotalMiB: 262144,
  });
  assert.equal(hasSshCpuTelemetry(slurmWithCap), false);
  assert.equal(slurmHostCapacityText(slurmWithCap), "Slurm 64 核 / 256 GiB");
  assert.equal(hostMetricsFallback(slurmWithCap).text, "Slurm 64 核 / 256 GiB");

  const slurmCpuOnly = node({ ssh: null, channels: {}, gpus: [], cpu: null, slurmCpusTotal: 32, slurmMemTotalMiB: null });
  assert.equal(hostMetricsFallback(slurmCpuOnly).text, "Slurm 32 核");

  const slurmNoCap = node({ ssh: null, channels: {}, gpus: [], cpu: null });
  assert.equal(hostMetricsFallback(slurmNoCap).text, "无 SSH 主机遥测");
  assert.notEqual(hostMetricsFallback(slurmNoCap).text, "主机指标等待中");

  const sshNoCpuCap = node({
    ssh: { alias: "dcu-01" },
    capabilities: { telemetryCpu: false },
    cpu: null,
    slurmCpusTotal: 16,
    slurmMemTotalMiB: 65536,
  });
  assert.equal(hasSshCpuTelemetry(sshNoCpuCap), false);
  assert.equal(hostMetricsFallback(sshNoCpuCap).text, "Slurm 16 核 / 64 GiB");

  const sshNoCpuCapNoSlurm = node({
    ssh: { alias: "dcu-01" },
    capabilities: { telemetryCpu: false },
    cpu: null,
  });
  assert.equal(hostMetricsFallback(sshNoCpuCapNoSlurm).text, "无 SSH 主机遥测");

  const sshWaiting = node({ ssh: { alias: "node-a" }, capabilities: { telemetryCpu: true }, cpu: null });
  assert.equal(hasSshCpuTelemetry(sshWaiting), true);
  assert.equal(hostMetricsFallback(sshWaiting).text, "主机指标等待中");

  const sshCpuErr = node({
    ssh: { alias: "node-a" },
    cpu: null,
    channels: { cpu: { state: "error", error: "ssh timeout", at: NOW } },
  });
  assert.equal(hostMetricsFallback(sshCpuErr).text, "主机指标异常");
});
