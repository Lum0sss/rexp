// Picker logic under plain Node (`npm --prefix web test`): no DOM, no bundler.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  BAD_NODE_STATES,
  cellQualifies,
  dropConstraint,
  effectiveExcludeNodes,
  effectiveGpuCount,
  EMPTY_PICK,
  evaluate,
  FREE_VRAM_PRESETS,
  freeVramExcludes,
  MAX_PICK_GPUS,
  minFreeMiB,
  nodeReservation,
  offeredGpuTypes,
  slurmFlags,
  TIME_RE,
  typeMatches,
  usableGpuTypes,
  validateConfigPath,
  validateWorkdir,
  vanishedConstraints,
} from "../src/plugins/jobs/picker.ts";
import { normalizeSlurmStates } from "../src/lib/fleet.ts";

// ── fixtures ────────────────────────────────────────────────────────────────

function gpu(index, name, extra = {}) {
  return {
    index,
    uuid: `GPU-${index}`,
    name,
    util: 0,
    memUsedMiB: 0,
    memTotalMiB: 24576,
    powerW: 30,
    powerLimitW: 450,
    tempC: 35,
    fanPct: 30,
    clockGrMHz: 210,
    processes: [],
    idleSince: 1,
    slurmIndex: index,
    ...extra,
  };
}

function snap(id, gpus, extra = {}) {
  return {
    id,
    provider: "static-ssh",
    name: id,
    group: "lab",
    region: "",
    status: "online",
    os: "linux",
    accelerator: "nvidia",
    noGpu: false,
    protected: false,
    ssh: { alias: id },
    gpuFilter: null,
    pricing: { amount: 0, unit: "free", currency: "CNY" },
    tags: [],
    capabilities: {},
    meta: {},
    gpus,
    cpu: null,
    channels: { gpu: { state: "connected", error: "", at: 1 } },
    health: null,
    updatedAt: 1,
    sparkline: [],
    zone: "zone-a",
    features: [],
    ...extra,
  };
}

function capNode(name, gpuTypes, extra = {}) {
  const total = Object.values(gpuTypes).reduce((s, n) => s + n, 0);
  return {
    name,
    partitions: ["gpu"],
    state: ["IDLE"],
    features: [],
    gpuTypes,
    gpusTotal: total,
    availableGpus: total,
    drainedGpus: [],
    ...extra,
  };
}

function caps(nodes, extra = {}) {
  const types = new Map();
  for (const n of nodes) for (const [t, c] of Object.entries(n.gpuTypes)) types.set(t, (types.get(t) ?? 0) + c);
  return {
    available: true,
    partitions: ["gpu"],
    gpuTypes: [...types].map(([name, total]) => ({ name, total })),
    features: { all: [], precision: ["fp16", "bf16", "fp8", "fp4"], interconnect: ["nvlink"], vram: ["vram24g", "vram32g"], zones: [] },
    nodes,
    ...extra,
  };
}

const pick = (over = {}) => ({ ...EMPTY_PICK, ...over });
const find = (res, name) => [...res.hits, ...res.waiting, ...res.stash].find((c) => c.name === name);

// ── faulty GRES types & hardware_fault drains ───────────────────────────────

test("a faulty-named GRES type (v100_faulty) is never offered nor counted", () => {
  const node = capNode("node-v", { v100: 3, v100_faulty: 1 });
  const c = caps([node]);

  assert.deepEqual(usableGpuTypes(node), { v100: 3 });
  assert.deepEqual(
    offeredGpuTypes(c).map((t) => t.name),
    ["v100"]
  );

  const any = find(evaluate(c, [], pick()), "node-v");
  assert.equal(any.total, 3, "only the healthy V100s are capacity");
  assert.equal(any.available, 3, "Slurm's free count loses the faulty card");
  assert.equal(any.masked, 1);
  assert.equal(any.gpuTypes.v100_faulty, undefined);

  const res = evaluate(c, [], pick({ gpuType: "v100_faulty" }));
  const faulty = find(res, "node-v");
  assert.equal(res.hits.length, 0);
  assert.equal(faulty.reasons[0].kind, "gpuType");
  assert.match(faulty.reasons[0].text, /故障卡/);
});

test("hardware_fault drains are subtracted from the usable type count", () => {
  const node = capNode("node-a", { rtx4090: 4 }, { drainedGpus: [{ index: 2, reason: "hardware_fault:ecc" }] });
  assert.deepEqual(usableGpuTypes(node), { rtx4090: 3 });
  const manual = capNode("node-b", { rtx4090: 4 }, { drainedGpus: [{ index: 2, reason: "manual_exclude:maint" }] });
  assert.deepEqual(usableGpuTypes(manual), { rtx4090: 4 }, "a manual exclusion is not a hardware fault");
});

// ── typeNamesDiffer fallback vs. masked-card resurrection ───────────────────

test("a requested model whose only card is fault-masked is never resurrected from Slurm counters", () => {
  const node = capNode("node-h", { rtx4090: 2, rtx5090: 1 }, { availableGpuTypes: { rtx4090: 2, rtx5090: 1 } });
  const host = snap("node-h", [
    gpu(0, "NVIDIA GeForce RTX 4090"),
    gpu(1, "NVIDIA GeForce RTX 4090"),
    gpu(2, "NVIDIA GeForce RTX 5090", { excluded: true, excludedReason: "hardware_fault:xid", slurmIndex: null }),
  ]);
  const res = evaluate(caps([node]), [host], pick({ gpuType: "rtx5090" }));
  const c = find(res, "node-h");
  assert.equal(res.hits.length, 0, "no hit on a masked-only model");
  assert.equal(c.total, 0);
  assert.equal(c.available, 0);
  assert.equal(c.telemetry, true, "telemetry stays authoritative");
  assert.ok(c.cells.every((cell) => !cell.synthetic), "no synthetic idle cells");
  assert.equal(c.reasons[0].kind, "capacity");
});

test("GRES type names that do not match nvidia-smi names fall back to Slurm counters", () => {
  const node = capNode("node-ada", { ada6000: 2 });
  const host = snap("node-ada", [gpu(0, "NVIDIA RTX 6000 Ada Generation"), gpu(1, "NVIDIA RTX 6000 Ada Generation")]);
  const res = evaluate(caps([node]), [host], pick({ gpuType: "ada6000" }));
  const c = find(res, "node-ada");
  assert.equal(c.telemetry, false);
  assert.equal(c.total, 2);
  assert.equal(c.available, 2);
  assert.ok(c.cells.every((cell) => cell.synthetic));
  assert.ok(res.hits.some((h) => h.name === "node-ada"));
});

test("a gpuFilter host reporting only part of its cards uses Slurm's counters", () => {
  const node = capNode("node-f", { rtx4090: 4 });
  const host = snap("node-f", [gpu(0, "NVIDIA GeForce RTX 4090"), gpu(1, "NVIDIA GeForce RTX 4090")], { gpuFilter: "4090" });
  const c = find(evaluate(caps([node]), [host], pick()), "node-f");
  assert.equal(c.telemetry, false);
  assert.equal(c.total, 4);
  assert.equal(c.available, 4);
});

test("telemetry narrows Slurm's figure: a rogue process makes a card unavailable", () => {
  const node = capNode("node-r", { rtx4090: 2 });
  const host = snap("node-r", [
    gpu(0, "NVIDIA GeForce RTX 4090"),
    gpu(1, "NVIDIA GeForce RTX 4090", { idleSince: null, owner: { source: "external", user: "someone", pids: [42] } }),
  ]);
  const c = find(evaluate(caps([node]), [host], pick()), "node-r");
  assert.equal(c.total, 2);
  assert.equal(c.rogue, 1);
  assert.equal(c.available, 1);
});

// ── heterogeneous hosts: per-type precision / VRAM ──────────────────────────

const MIX_TABLE = {
  rtx4090: ["fp16", "bf16", "fp8", "vram24g"],
  rtx5090: ["fp16", "bf16", "fp8", "fp4", "vram32g"],
};

function mixed() {
  const node = capNode(
    "node-mix",
    { rtx4090: 2, rtx5090: 2 },
    { availableGpuTypes: { rtx4090: 2, rtx5090: 2 }, features: ["fp16", "bf16", "fp8", "fp4", "vram24g", "vram32g"] }
  );
  const host = snap("node-mix", [
    gpu(0, "NVIDIA GeForce RTX 4090"),
    gpu(1, "NVIDIA GeForce RTX 4090"),
    gpu(2, "NVIDIA GeForce RTX 5090", { memTotalMiB: 32768 }),
    gpu(3, "NVIDIA GeForce RTX 5090", { memTotalMiB: 32768 }),
  ]);
  return { c: caps([node], { gpuTypeFeatures: MIX_TABLE }), host };
}

test("fp4 on a mixed 4090 + 5090 host counts only the 5090s and hints the type", () => {
  const { c, host } = mixed();
  const res = evaluate(c, [host], pick({ features: ["fp4"] }));
  const cand = find(res, "node-mix");
  assert.equal(cand.total, 2);
  assert.equal(cand.available, 2);
  assert.deepEqual(cand.typeHint, ["rtx5090"]);
  assert.ok(cand.cells.every((cell) => cell.type === "rtx5090"));
  assert.ok(res.hits.some((h) => h.name === "node-mix"));
});

test("vram32g selects the 5090s; a type with the wrong VRAM tier is blocked with a typeFeature reason", () => {
  const { c, host } = mixed();
  const v32 = find(evaluate(c, [host], pick({ features: ["vram32g"] })), "node-mix");
  assert.equal(v32.total, 2);
  assert.deepEqual(v32.typeHint, ["rtx5090"]);

  const wrong = find(evaluate(c, [host], pick({ gpuType: "rtx4090", features: ["vram32g"] })), "node-mix");
  assert.equal(wrong.reasons[0].kind, "typeFeature");
  assert.equal(wrong.available, 0);
});

test("tags no single card model satisfies (fp4 + vram24g) block the node and offer a relaxation", () => {
  const { c, host } = mixed();
  const res = evaluate(c, [host], pick({ features: ["fp4", "vram24g"] }));
  const cand = find(res, "node-mix");
  assert.equal(res.hits.length, 0);
  assert.equal(cand.total, 0, "unrelated cards are not shown as capacity");
  assert.equal(cand.available, 0);
  assert.equal(cand.reasons[0].kind, "typeFeature");
  assert.deepEqual(cand.reasons[0].relaxFeatures, ["vram24g"]);
});

// ── counts, flags, states, validation ───────────────────────────────────────

test("gpuCount is clamped to 0..MAX_PICK_GPUS; a typed request of 0 means one card", () => {
  assert.equal(MAX_PICK_GPUS, 8);
  assert.equal(effectiveGpuCount(pick({ gpuCount: 64 })), 8);
  assert.equal(effectiveGpuCount(pick({ gpuCount: -3 })), 0);
  assert.equal(effectiveGpuCount(pick({ gpuCount: Number.NaN })), 0);
  assert.equal(effectiveGpuCount(pick({ gpuCount: 2.7 })), 2);
  assert.equal(effectiveGpuCount(pick({ gpuType: "rtx4090", gpuCount: 0 })), 1);
  assert.ok(slurmFlags(pick({ gpuCount: 99 })).includes("--gres=gpu:8"));
  assert.deepEqual(slurmFlags(pick({ gpuCount: 0 })), [], "CPU-only: no --gres at all");
  assert.deepEqual(
    slurmFlags(pick({ partition: "gpu", pin: "node-a", gpuType: "rtx4090", gpuCount: 2, features: ["fp8"], excludeFeatures: ["p2p"] })),
    ["--partition=gpu", "--nodelist=node-a", "--gres=gpu:rtx4090:2", "--constraint=fp8&!p2p"]
  );
});

test("Slurm state suffixes are stripped; `*` means NOT_RESPONDING and blocks the node", () => {
  assert.deepEqual(normalizeSlurmStates("idle*"), ["NOT_RESPONDING", "IDLE"]);
  assert.deepEqual(normalizeSlurmStates(["MIXED+DRAIN"]), ["MIXED", "DRAIN"]);
  assert.deepEqual(normalizeSlurmStates(["IDLE~"]), ["IDLE"]);
  assert.deepEqual(normalizeSlurmStates(null), []);

  const res = evaluate(caps([capNode("node-z", { rtx4090: 2 }, { state: ["idle*"] })]), [], pick());
  const c = find(res, "node-z");
  assert.equal(res.hits.length, 0);
  assert.equal(c.reasons[0].kind, "down");
  assert.deepEqual(c.state, ["NOT_RESPONDING", "IDLE"]);
});

test("a single-GPU drain (DEGRADED-style MIXED) keeps the node schedulable", () => {
  const node = capNode("node-d", { rtx4090: 4 }, { state: ["MIXED"], availableGpus: 3, drainedGpus: [{ index: 1, reason: "manual_exclude:x" }] });
  const c = find(evaluate(caps([node]), [], pick()), "node-d");
  assert.equal(c.reasons.length, 0);
  assert.equal(c.available, 3);
});

test("model matching is exact after normalisation and respects memory sizes", () => {
  assert.equal(typeMatches("rtx4090", "NVIDIA GeForce RTX 4090"), true);
  assert.equal(typeMatches("rtx4090", "rtx4090d"), false);
  assert.equal(typeMatches("a100_80g", "A100-SXM4-80GB"), true);
  assert.equal(typeMatches("a100_40g", "A100-SXM4-80GB"), false);
});

test("constraints the cluster no longer offers surface as removable chips", () => {
  const c = caps([capNode("node-a", { rtx4090: 2 })]);
  const p = pick({ features: ["fp8", "weird-tag"], gpuType: "h100", partition: "gone", pin: "node-x", excludeNodes: ["node-a", "node-y"] });
  const v = vanishedConstraints(c, p);
  assert.deepEqual(
    v.map((x) => `${x.kind}:${x.value}`),
    ["feature:weird-tag", "gpuType:h100", "partition:gone", "pin:node-x", "excludeNode:node-y"]
  );
  let next = p;
  for (const x of v) next = dropConstraint(next, x);
  assert.deepEqual(vanishedConstraints(c, next), []);
  assert.deepEqual(next.features, ["fp8"]);
  assert.deepEqual(next.excludeNodes, ["node-a"]);
  assert.deepEqual(vanishedConstraints(null, p), [], "no capabilities yet: nothing is declared vanished");
});

test("workdir validation matches the hub (absolute, no `..` segment)", () => {
  assert.equal(validateWorkdir(""), null);
  assert.equal(validateWorkdir("/scratch/exp-1"), null);
  assert.equal(validateWorkdir("/scratch/a..b"), null, "dots inside a name are fine");
  assert.notEqual(validateWorkdir("/scratch/../etc"), null);
  assert.notEqual(validateWorkdir("relative/path"), null);
  assert.notEqual(validateWorkdir("/tmp/$(id)"), null);
});

test("BAD_NODE_STATES mirrors the hub's _UNAVAILABLE_NODE_STATES: such a node never counts as a hit", () => {
  // rexp/hub/plugins/schedulers/slurm.py::_UNAVAILABLE_NODE_STATES
  const hub = [
    "DOWN", "DRAIN", "DRAINING", "DRAINED", "FAIL", "FAILING", "NOT_RESPONDING", "POWERED_DOWN", "POWERING_DOWN",
    "POWER_DOWN", "FUTURE", "UNKNOWN", "OFFLINE", "REBOOT_REQUESTED", "REBOOT_ISSUED", "MAINTENANCE", "INVAL", "ERROR",
  ];
  for (const s of hub) assert.ok(BAD_NODE_STATES.has(s), `${s} is unavailable`);
  assert.ok(!BAD_NODE_STATES.has("IDLE") && !BAD_NODE_STATES.has("MIXED") && !BAD_NODE_STATES.has("DEGRADED"));

  for (const st of [["IDLE", "MAINTENANCE"], ["UNKNOWN"], ["IDLE", "REBOOT_ISSUED"], ["FUTURE"], ["MIXED", "OFFLINE"], ["IDLE", "INVAL"], ["ERROR"]]) {
    const res = evaluate(caps([capNode("node-s", { rtx4090: 2 }, { state: st })]), [], pick());
    assert.equal(res.hits.length, 0, `${st.join("+")} is not schedulable`);
    assert.equal(find(res, "node-s").reasons[0].kind, "down");
  }
});

test("TIME_RE mirrors the hub's _SLURM_TIME_RE", () => {
  for (const ok of ["60", "999999", "1:30", "90:00", "01:30:00", "100:00:00", "2-12", "2-12:30", "2-12:30:00", "0-1"]) {
    assert.ok(TIME_RE.test(ok), `accepts ${ok}`);
  }
  for (const bad of ["1:60", "1:30:60", "1:2", "2-", "2-123", "2-12:30:00:00", "1234567", "10000:00", "-1", "abc", "1h", ""]) {
    assert.ok(!TIME_RE.test(bad), `rejects ${bad}`);
  }
});

test("config path validation rejects a leading '-' (argv option smuggling), `..` and odd characters", () => {
  assert.equal(validateConfigPath("configs/base.yaml"), null);
  assert.equal(validateConfigPath("/srv/exp/cfg.yaml"), null);
  assert.notEqual(validateConfigPath("-oProxyCommand=x"), null);
  assert.notEqual(validateConfigPath("--help"), null);
  assert.notEqual(validateConfigPath(" -x"), null, "checked after trimming");
  assert.notEqual(validateConfigPath("../secrets.yaml"), null);
  assert.notEqual(validateConfigPath("cfg;id.yaml"), null);
  assert.notEqual(validateConfigPath(""), null);
});

// ── light-occupied cards & the real-time free-VRAM filter ───────────────────

/** node-main-like host: card 0 idle, card 1 light-occupied (jupyter, 2 GiB held), card 2 Slurm job. */
function lightHost(id = "node-l", extra = {}) {
  return snap(
    id,
    [
      gpu(0, "NVIDIA GeForce RTX 3090", { memUsedMiB: 18 }),
      gpu(1, "NVIDIA GeForce RTX 3090", {
        idleSince: null,
        memUsedMiB: 2048,
        memFreeMiB: 22528,
        lightOccupied: true,
        processes: [{ gpuUuid: "GPU-1", pid: 18299, name: "jupyter", user: "carol", usedMiB: 2048 }],
        owner: { source: "external_light", user: "carol", pids: [18299], processName: "jupyter", memUsedMiB: 2048, memFreeMiB: 22528 },
      }),
      gpu(2, "NVIDIA GeForce RTX 3090", { idleSince: null, util: 90, memUsedMiB: 20500, owner: { source: "slurm", jobId: "7", jobName: "train", user: "alice" } }),
    ],
    extra
  );
}

test("EMPTY_PICK has no free-VRAM filter; presets are 8 / 12 / 16 / 24 / 30 GiB", () => {
  assert.equal(EMPTY_PICK.minFreeVramGiB, null);
  assert.deepEqual([...FREE_VRAM_PRESETS], [8, 12, 16, 24, 30]);
  assert.equal(minFreeMiB(pick()), 0);
  assert.equal(minFreeMiB(pick({ minFreeVramGiB: 0 })), 0);
  assert.equal(minFreeMiB(pick({ minFreeVramGiB: 16 })), 16384);
});

test("a light-occupied card is its own cell state, schedulable, never rogue", () => {
  const node = capNode("node-l", { rtx3090: 3 }, { availableGpus: 2 });
  const c = find(evaluate(caps([node]), [lightHost()], pick()), "node-l");
  const states = Object.fromEntries(c.cells.map((cell) => [cell.physical, cell.state]));
  assert.deepEqual(states, { 0: "idle", 1: "light", 2: "busy" });
  assert.equal(c.rogue, 0, "an external_light owner is no rogue process");
  assert.equal(c.light, 1);
  assert.equal(c.available, 2, "idle + light both count as schedulable (Slurm sees both unallocated)");
  const light = c.cells.find((cell) => cell.state === "light");
  assert.equal(light.freeMiB, 22528);
  assert.equal(light.totalMiB, 24576);
  assert.match(light.note, /轻占用，剩 22\.0 GiB，jupyter [/] carol/);
  assert.equal(c.cells.find((cell) => cell.physical === 0).freeMiB, 24576 - 18, "idle card: total − used");
  assert.equal(c.lightBelow, 0, "no filter: nothing is below a threshold");
});

test("minFreeVramGiB counts only idle / light cards with enough free VRAM and flags light cards below it", () => {
  const node = capNode("node-l", { rtx3090: 3 }, { availableGpus: 2 });
  const at22 = find(evaluate(caps([node]), [lightHost()], pick({ minFreeVramGiB: 22 })), "node-l");
  assert.equal(at22.available, 2, "22528 MiB ≥ 22 GiB: the light card still qualifies");
  assert.equal(at22.lightBelow, 0);

  const at23 = find(evaluate(caps([node]), [lightHost()], pick({ minFreeVramGiB: 23 })), "node-l");
  assert.equal(at23.available, 1, "only the idle card has ≥ 23 GiB free");
  assert.equal(at23.lightBelow, 1, "the light card is below the threshold — Slurm may still pick it");
  assert.equal(at23.reasons.length, 0, "big-enough cards: still a candidate");
  assert.equal(at23.fits, true);
  assert.equal(at23.maxFreeMiB, 24576 - 18);

  assert.equal(cellQualifies({ state: "light", freeMiB: 22528 }, 23 * 1024), false);
  assert.equal(cellQualifies({ state: "idle", freeMiB: 24558 }, 23 * 1024), true);
  assert.equal(cellQualifies({ state: "busy", freeMiB: 24558 }, 0), false);
  assert.equal(cellQualifies({ state: "idle", freeMiB: null }, 1024), false, "no reading never qualifies under a filter");
});

test("free-VRAM filter: a standby / Slurm-only host without live readings goes to the stash (noTelemetry)", () => {
  const standby = capNode("node-standby", { rtx4090: 2 });
  const parked = capNode("node-parked", { rtx4090: 2 });
  const parkedHost = snap("node-parked", [gpu(0, "NVIDIA GeForce RTX 4090"), gpu(1, "NVIDIA GeForce RTX 4090")], {
    channels: { gpu: { state: "idle", error: "", at: 1 } },
  });
  const c = caps([standby, parked]);

  const off = evaluate(c, [parkedHost], pick());
  assert.equal(off.hits.length, 2, "no filter: Slurm counters / last readings still offer both");

  const res = evaluate(c, [parkedHost], pick({ minFreeVramGiB: 16 }));
  assert.equal(res.hits.length, 0);
  for (const name of ["node-standby", "node-parked"]) {
    const cand = find(res, name);
    assert.equal(cand.reasons[0].kind, "noTelemetry", name);
    assert.equal(cand.reasons[0].text, "无实时显存遥测（待机/仅 Slurm 计数）");
  }
  assert.deepEqual(freeVramExcludes(pick({ minFreeVramGiB: 16 }), res.stash), ["node-parked", "node-standby"]);

  const cpuOnly = evaluate(c, [parkedHost], pick({ minFreeVramGiB: 16, gpuCount: 0 }));
  assert.equal(cpuOnly.stash.length, 0, "a CPU-only request ignores the free-VRAM filter");
});

test("free-VRAM filter: cards whose total VRAM is below the threshold stash the node (freeVram)", () => {
  const small = capNode("node-small", { rtx4070s: 2 });
  const smallHost = snap("node-small", [
    gpu(0, "NVIDIA GeForce RTX 4070 SUPER", { memTotalMiB: 12282 }),
    gpu(1, "NVIDIA GeForce RTX 4070 SUPER", { memTotalMiB: 12282 }),
  ]);
  const big = capNode("node-big", { rtx5090: 1 });
  const bigHost = snap("node-big", [gpu(0, "NVIDIA GeForce RTX 5090", { memTotalMiB: 32768, idleSince: null, util: 95, memUsedMiB: 30000, owner: { source: "slurm", jobId: "9", jobName: "x", user: "u" } })]);
  const res = evaluate(caps([small, big]), [smallHost, bigHost], pick({ minFreeVramGiB: 16 }));

  const s = find(res, "node-small");
  assert.equal(s.reasons[0].kind, "freeVram");
  assert.match(s.reasons[0].text, /单卡显存最多 12 GiB < 16 GiB/);
  const b = find(res, "node-big");
  assert.equal(b.reasons.length, 0, "a big card that is merely busy now keeps the node in the queue");
  assert.equal(b.available, 0);
  assert.ok(res.waiting.some((x) => x.name === "node-big"));
});

test("free-VRAM filter: ties on availability rank the machine with the most free VRAM first", () => {
  const a = capNode("node-a", { rtx4090: 1 });
  const z = capNode("node-z", { rtx5090: 1 });
  const hosts = [
    snap("node-a", [gpu(0, "NVIDIA GeForce RTX 4090", { memTotalMiB: 24576 })]),
    snap("node-z", [gpu(0, "NVIDIA GeForce RTX 5090", { memTotalMiB: 32768 })]),
  ];
  const off = evaluate(caps([a, z]), hosts, pick());
  assert.deepEqual(off.hits.map((h) => h.name), ["node-a", "node-z"], "no filter: the old order (name) holds");
  const on = evaluate(caps([a, z]), hosts, pick({ minFreeVramGiB: 8 }));
  assert.deepEqual(on.hits.map((h) => h.name), ["node-z", "node-a"], "filter on: 32 GiB free beats 24 GiB free");
  assert.equal(on.hits[0].maxFreeMiB, 32768);
});

test("a BORROWED_FROM_FREE card offers its whole VRAM to the free-VRAM filter", () => {
  const node = capNode("node-b", { rtx4090: 1 });
  const host = snap("node-b", [
    gpu(0, "NVIDIA GeForce RTX 4090", { idleSince: null, util: 60, memUsedMiB: 20000, preemption: { state: "BORROWED_FROM_FREE", borrowerJobId: "brw-1" } }),
  ]);
  const c = find(evaluate(caps([node]), [host], pick({ minFreeVramGiB: 24 })), "node-b");
  assert.equal(c.cells[0].state, "idle");
  assert.equal(c.cells[0].freeMiB, 24576, "the borrower is frozen out when a job lands");
  assert.equal(c.available, 1);
});

test("free-VRAM excludes merge into --exclude, never naming a pinned or already-excluded machine", () => {
  const nodes = [capNode("node-a", { rtx4090: 1 }), capNode("node-b", { rtx4090: 1 }), capNode("node-c", { rtx4090: 1 })];
  const p = pick({ minFreeVramGiB: 16, excludeNodes: ["node-c"] });
  const res = evaluate(caps(nodes), [], p);
  const extra = freeVramExcludes(p, res.stash);
  assert.deepEqual(extra, ["node-a", "node-b"], "standby hosts are excluded; node-c is already in the user's list");
  assert.deepEqual(effectiveExcludeNodes(p, extra), ["node-c", "node-a", "node-b"]);
  assert.deepEqual(
    slurmFlags(p, extra).filter((f) => f.startsWith("--exclude")),
    ["--exclude=node-c,node-a,node-b"]
  );

  const pinned = pick({ minFreeVramGiB: 16, pin: "node-a" });
  const pinnedRes = evaluate(caps(nodes), [], pinned);
  assert.ok(!freeVramExcludes(pinned, pinnedRes.stash).includes("node-a"), "--nodelist and --exclude never name the same host");
  assert.deepEqual(freeVramExcludes(pick(), res.stash), [], "no filter: no extra excludes");
  assert.deepEqual(slurmFlags(pick({ excludeNodes: ["x"] })), ["--exclude=x", "--gres=gpu:1"], "old call shape unchanged");
});

// ── per-project node reservations ───────────────────────────────────────────

test("a reserved machine carries its project tag; older hubs (no field) carry none", () => {
  const reserved = capNode("node-r", { rtx4090: 4 }, {
    reservedProject: " llm-pretrain ",
    reservation: { node: "node-r", project: "llm-pretrain", reservedBy: "alice", reservedAt: "2026-12-01T08:00:00Z", note: "deadline run" },
    envProfile: { recommendedPython: "/opt/py311/bin/python", venvs: ["/opt/venvs/train"], modelDirs: [], models: [] },
  });
  const open = capNode("node-o", { rtx4090: 4 });
  const res = evaluate(caps([reserved, open]), [], pick());

  const r = find(res, "node-r");
  assert.equal(r.reservation.project, "llm-pretrain");
  assert.match(r.reservation.title, /已预留给项目 llm-pretrain/);
  assert.match(r.reservation.title, /预留人 alice，2026-12-01T08:00:00Z/);
  assert.match(r.reservation.title, /备注：deadline run/);
  assert.ok(!r.reservation.title.includes(String.fromCharCode(0xb7)), "no middle dot");
  assert.equal(r.fits, true, "a reservation is a label: the machine stays a candidate (the hub enforces it)");
  assert.equal(find(res, "node-o").reservation, null);

  // Only the record (no flat field), only the flat field, blank values.
  assert.equal(nodeReservation({ reservation: { node: "n", project: "vision" } }).project, "vision");
  assert.equal(nodeReservation({ reservedProject: "vision", reservation: null }).title.split("\n").length, 1, "no reserver / note lines when unknown");
  assert.equal(nodeReservation({ reservedProject: "   ", reservation: null }), null);
  assert.equal(nodeReservation({}), null);
});
