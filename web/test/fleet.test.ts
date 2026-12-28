import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ACCELERATOR_CHOICES,
  acceleratorCollected,
  acceleratorLabel,
  featureKind,
  featureLabel,
  gibText,
  gpuFreeMiB,
  gpuRole,
  gpuTypeFeatures,
  gpuTypeKey,
  isZoneId,
  nodeZone,
  normalizeZoneLabels,
  parseFreeVramGiB,
  partitionZone,
  slurmNodeName,
  zoneDisplayTier,
  ZONES,
  zoneLabel,
  zoneLabelsKey,
  zoneMeta,
  zoneOfTag,
} from "../src/lib/fleet.ts";

// Same shape as the hub's `capabilities.gpuTypeFeatures` table.
const HUB_TABLE = {
  v100: ["fp16", "vram32g"],
  a100: ["fp16", "bf16", "vram80g"],
  rtx4090: ["fp16", "bf16", "fp8", "vram24g"],
};

test("gpuTypeFeatures: a memory suffix never matches a table entry of another memory size", () => {
  const a40 = gpuTypeFeatures("A100_40G", HUB_TABLE);
  assert.ok(!a40.includes("vram80g"), `A100_40G must not inherit a100's vram80g (${a40})`);
  assert.deepEqual(a40, ["fp16", "bf16", "vram40g"], "precision kept, VRAM tier taken from the suffix");

  const v16 = gpuTypeFeatures("V100_16G", HUB_TABLE);
  assert.ok(!v16.includes("vram32g"), `V100_16G must not inherit v100's vram32g (${v16})`);
  assert.deepEqual(v16, ["fp16", "vram16g"]);

  // Same without a hub table (built-in table fallback).
  assert.deepEqual(gpuTypeFeatures("A100_40G"), ["fp16", "bf16", "vram40g"]);
  assert.deepEqual(gpuTypeFeatures("v100-16g"), ["fp16", "vram16g"]);

  // An explicit suffix on the table entry that differs is skipped too.
  assert.deepEqual(gpuTypeFeatures("a100_40g", { a100_80g: ["fp16", "bf16", "vram80g"] }), ["fp16", "bf16", "vram40g"]);
});

test("gpuTypeFeatures: matching memory sizes and suffix-less types keep using the table", () => {
  assert.deepEqual(gpuTypeFeatures("V100_32G", HUB_TABLE), ["fp16", "vram32g"], "same size as the entry's VRAM tag");
  assert.deepEqual(gpuTypeFeatures("a100_80g", HUB_TABLE), ["fp16", "bf16", "vram80g"]);
  assert.deepEqual(gpuTypeFeatures("a100", { a100_80g: ["fp16", "bf16", "vram80g"] }), ["fp16", "bf16", "vram80g"], "no suffix: model key match");
  assert.deepEqual(gpuTypeFeatures("rtx4090", HUB_TABLE), ["fp16", "bf16", "fp8", "vram24g"]);
  assert.equal(gpuTypeFeatures("mystery_16g", HUB_TABLE), null, "unknown model stays unknown");
});

test("gpuTypeFeatures: exact, then lower-case / '_'-normalised direct lookups win", () => {
  const table = { a100_40g: ["FP16", "bf16", "vram40g", "custom"] };
  assert.deepEqual(gpuTypeFeatures("a100_40g", table), ["fp16", "bf16", "vram40g", "custom"]);
  assert.deepEqual(gpuTypeFeatures("A100-40G", table), ["fp16", "bf16", "vram40g", "custom"], "A100-40G → a100_40g");
  assert.deepEqual(gpuTypeFeatures(" A100_40G ", table), ["fp16", "bf16", "vram40g", "custom"]);
});

test("accelerator kinds: every hub kind has a clear label; only NVIDIA is collected", () => {
  assert.deepEqual([...ACCELERATOR_CHOICES], ["nvidia", "none", "amd", "ascend", "musa"]);
  assert.equal(acceleratorLabel("nvidia"), "NVIDIA");
  assert.equal(acceleratorLabel("none"), "无卡");
  assert.equal(acceleratorLabel("amd"), "AMD / ROCm");
  assert.equal(acceleratorLabel("rocm"), "ROCm");
  assert.match(acceleratorLabel("ascend"), /Ascend/);
  assert.match(acceleratorLabel("musa"), /MUSA/);
  assert.ok(acceleratorLabel("\x64\x63\x75").endsWith("\x44\x43\x55"), "legacy kind keeps a readable label");
  assert.equal(acceleratorLabel(""), "NVIDIA", "the hub reads an empty accelerator as NVIDIA");
  assert.equal(acceleratorLabel("tpu"), "未知（tpu）");
  assert.equal(acceleratorCollected("nvidia"), true);
  assert.equal(acceleratorCollected("none"), true);
  for (const k of ["amd", "rocm", "ascend", "musa", "\x64\x63\x75"]) assert.equal(acceleratorCollected(k), false, k);
});

test("slurmNodeName falls back to the id when the hub sends slurmNode: null", () => {
  assert.equal(slurmNodeName({ id: "node-a", slurmNode: null }), "node-a");
  assert.equal(slurmNodeName({ id: "node-a", slurmNode: "slurm-a" }), "slurm-a");
});

// ── light-occupied cards (external process within the availability threshold) ──

function card(extra = {}) {
  return {
    index: 7,
    uuid: "GPU-M8-7",
    name: "RTX 3090",
    util: 0,
    memUsedMiB: 2048,
    memTotalMiB: 24576,
    powerW: 32,
    powerLimitW: 350,
    tempC: 35,
    fanPct: 45,
    clockGrMHz: 210,
    processes: [{ gpuUuid: "GPU-M8-7", pid: 18299, name: "jupyter", user: "carol", usedMiB: 2048 }],
    idleSince: null,
    slurmIndex: 6,
    ...extra,
  };
}

const LIGHT_OWNER = { source: "external_light", user: "carol", pids: [18299], processName: "jupyter", memUsedMiB: 2048, memFreeMiB: 22528 };

test("gpuRole: an external_light owner is light-occupied — never rogue, never zombie", () => {
  const r = gpuRole(card({ owner: LIGHT_OWNER, lightOccupied: true, memFreeMiB: 22528, stalled: true, stalledMinutes: 40 }));
  assert.equal(r.lightOccupied, true);
  assert.equal(r.rogue, false, "external_light is not a 野进程");
  assert.equal(r.rogueUser, null);
  assert.equal(r.zombie, false, "a light-occupied card is never flagged as a zombie, even with a stale stalled flag");
  assert.equal(r.lightUser, "carol");
  assert.deepEqual(r.lightPids, [18299]);
  assert.equal(r.lightProcess, "jupyter");
  assert.equal(r.freeMiB, 22528);
  assert.equal(r.mask, null);
  assert.equal(r.idle, false);
});

test("gpuRole: the hub's lightOccupied flag alone is enough; drained / masked / Slurm / rogue cards are never light", () => {
  const flagOnly = gpuRole(card({ lightOccupied: true }));
  assert.equal(flagOnly.lightOccupied, true);
  assert.equal(flagOnly.lightUser, "carol", "falls back to the process list");
  assert.deepEqual(flagOnly.lightPids, [18299]);

  assert.equal(gpuRole(card({ lightOccupied: true, drained: true, drainReason: "external_process:carol_pid18299" })).lightOccupied, false);
  assert.equal(gpuRole(card({ lightOccupied: true, excluded: true, excludedReason: "hardware_fault:ecc" })).lightOccupied, false);
  assert.equal(gpuRole(card({ lightOccupied: true, owner: { source: "slurm", jobId: "1", jobName: "j", user: "u" } })).lightOccupied, false);
  const heavy = gpuRole(card({ lightOccupied: true, owner: { source: "external", user: "alice", pids: [1] } }));
  assert.equal(heavy.lightOccupied, false);
  assert.equal(heavy.rogue, true, "a heavy external process stays a 野进程");
  assert.equal(gpuRole(card({ stalled: true })).zombie, true, "a plain held card can still be a zombie");
});

test("gpuFreeMiB: hub memFreeMiB first, else total − used; no total → null", () => {
  assert.equal(gpuFreeMiB({ memFreeMiB: 1000, memTotalMiB: 24576, memUsedMiB: 0 }), 1000);
  assert.equal(gpuFreeMiB({ memTotalMiB: 24576, memUsedMiB: 2048 }), 22528);
  assert.equal(gpuFreeMiB({ memFreeMiB: null, memTotalMiB: 24576, memUsedMiB: 30000 }), 0, "never negative");
  assert.equal(gpuFreeMiB({ memTotalMiB: 0, memUsedMiB: 0 }), null, "a card without a total makes no claim");
  assert.equal(gpuRole(card({ memTotalMiB: 0, memUsedMiB: 0 })).freeMiB, null);
});

test("parseFreeVramGiB: empty → null, 0 → off, (0, 1024] kept to one decimal, anything else NaN", () => {
  assert.equal(parseFreeVramGiB(""), null);
  assert.equal(parseFreeVramGiB("  "), null);
  assert.equal(parseFreeVramGiB("0"), 0);
  assert.equal(parseFreeVramGiB("16"), 16);
  assert.equal(parseFreeVramGiB("12.5"), 12.5);
  assert.equal(parseFreeVramGiB("12.54"), 12.5);
  assert.equal(parseFreeVramGiB("24G"), 24);
  assert.equal(parseFreeVramGiB("20 GiB"), 20);
  assert.equal(parseFreeVramGiB("7."), 7, "a trailing dot while typing is fine");
  assert.equal(parseFreeVramGiB("1024"), 1024);
  for (const bad of ["1025", "-1", "abc", "1e3", "Infinity", "NaN", "1,5"]) assert.ok(Number.isNaN(parseFreeVramGiB(bad)), bad);
  assert.equal(gibText(16), "16");
  assert.equal(gibText(12.5), "12.5");
});

test("zones: Zone C is a known, optional segment (independent network)", () => {
  assert.deepEqual(ZONES.map((z) => z.id), ["zone-a", "zone-b", "zone-c", "cloud"]);
  const c = ZONES.find((z) => z.id === "zone-c");
  assert.deepEqual(
    c && { label: c.label, tier: c.tier, title: c.title, optional: c.optional },
    { label: "Zone C", tier: "独立网", title: "独立隔离网络区域", optional: true }
  );
  assert.ok(isZoneId("zone-c") && isZoneId("cloud"));
  assert.ok(!isZoneId("zone-d") && !isZoneId("Zone-C") && !isZoneId(undefined));
  assert.equal(zoneLabel("zone-c"), "Zone C（独立网）");
  assert.equal(featureLabel("zone-c"), "Zone C");
  assert.equal(featureLabel("zone-d"), "zone-d", "unknown zone tags stay verbatim");
});

test("nodeZone / partitionZone recognise zone-c from the field, the tag or the partition", () => {
  assert.equal(nodeZone({ zone: "zone-c", provider: "static", features: [] }), "zone-c");
  assert.equal(nodeZone({ zone: "ZONE-C", provider: "static" }), "zone-c", "case-insensitive field");
  assert.equal(nodeZone({ provider: "static", features: ["fp16", "zone-c"] }), "zone-c", "zone-* feature tag");
  assert.equal(nodeZone({ provider: "autodl", features: ["zone-c"] }), "cloud", "cloud providers stay cloud");
  assert.equal(nodeZone({ provider: "static", features: ["zone-x"] }), "zone-a", "unknown tags fall back to Zone A");
  assert.equal(partitionZone(["gpu", "zone-c"]), "zone-c");
  assert.equal(partitionZone(["zone-b", "zone-c"]), "zone-b", "first zone partition wins");
  assert.equal(partitionZone(["gpu", "debug"]), "zone-a", "no zone partition falls back to Zone A");
});

test("zone-cloud: cloud instances attached to Slurm are filed under 云端, never Zone A", () => {
  // Real Hub: the attached instance registers as a static-ssh host in the zone-cloud partition.
  assert.equal(nodeZone({ id: "autodl-pro6000-1", zone: "zone-cloud", provider: "static-ssh", features: ["zone-cloud", "cloud", "autodl"] }), "cloud");
  // --mock Hub: same shape under the mock provider.
  assert.equal(
    nodeZone({ zone: "zone-cloud", provider: "mock", features: ["zone-cloud", "cloud", "autodl", "rtx4090d"] }),
    "cloud",
    "mock-attached node"
  );
  assert.equal(nodeZone({ zone: "ZONE-CLOUD ", provider: "static-ssh" }), "cloud", "case / whitespace-insensitive field");
  assert.equal(nodeZone({ provider: "static-ssh", features: ["fp16", "zone-cloud"] }), "cloud", "zone-cloud feature tag");
  assert.equal(nodeZone({ provider: "static-ssh", features: ["fp16", "cloud"] }), "cloud", "bare cloud feature tag");
  assert.equal(
    nodeZone({ zone: "gpu-cloud", provider: "static-ssh", features: ["gpu-cloud", "cloud", "scnet"] }),
    "cloud",
    "custom partition: the bare cloud feature still files it under 云端"
  );
  assert.equal(nodeZone({ zone: "cloud", provider: "static" }), "cloud", "the zone id itself");
  assert.equal(partitionZone(["zone-cloud"]), "cloud");
  assert.equal(partitionZone(["gpu", "zone-cloud"]), "cloud");
  assert.equal(partitionZone(["cloud", "gpu"]), "cloud", "the bare cloud spelling is the cloud zone too");

  // Zone A / B / C stay exactly as before.
  assert.equal(nodeZone({ zone: "zone-a", provider: "static-ssh", features: ["cloud"] }), "zone-a", "an explicit zone field wins");
  assert.equal(nodeZone({ provider: "static-ssh", features: ["zone-b", "cloud"] }), "zone-b", "first zone tag wins");
  assert.equal(nodeZone({ provider: "static-ssh", features: ["zone-cloudy", "cloudx"] }), "zone-a", "look-alikes are not zones");
  assert.equal(partitionZone(["zone-a", "zone-cloud"]), "zone-a");

  assert.equal(zoneOfTag("zone-cloud"), "cloud");
  assert.equal(zoneOfTag(" Cloud "), "cloud");
  assert.equal(zoneOfTag("zone-c"), "zone-c");
  assert.equal(zoneOfTag("zone-x"), null);
  assert.equal(zoneOfTag("gpu"), null);
  assert.equal(zoneOfTag(undefined), null);
  assert.equal(zoneOfTag(42), null);

  // Same taxonomy as the Hub's zones.is_cloud_zone_id: cloud-* / zone-cloud-* variants, sinfo `*`.
  assert.equal(zoneOfTag("zone-cloud-v2"), "cloud");
  assert.equal(zoneOfTag("cloud-autodl"), "cloud");
  assert.equal(zoneOfTag("Zone-Cloud-SCNet"), "cloud", "case-insensitive");
  assert.equal(zoneOfTag("zone-cloud*"), "cloud", "sinfo default-partition marker");
  assert.equal(zoneOfTag("cloud*"), "cloud");
  assert.equal(zoneOfTag("zone-a*"), "zone-a");
  assert.equal(zoneOfTag("zone-cloudy"), null, "look-alike");
  assert.equal(zoneOfTag("cloudx"), null, "look-alike");
  assert.equal(zoneOfTag("*"), null);
  assert.equal(partitionZone(["zone-cloud-v2*"]), "cloud", "a custom cloud partition is never Zone A");
  assert.equal(nodeZone({ zone: "zone-cloud-v2", provider: "static-ssh", features: [] }), "cloud");
  assert.equal(nodeZone({ provider: "static-ssh", features: ["fp16", "cloud-autodl"] }), "cloud");
  assert.equal(featureKind("cloud-autodl"), "zone");
  assert.equal(featureLabel("zone-cloud-v2"), "云端");

  // Tags: the cloud spellings read as the zone (shown on its own, never as a capability pill).
  assert.equal(featureLabel("zone-cloud"), "云端");
  assert.equal(featureLabel("cloud"), "云端");
  assert.equal(featureKind("zone-cloud"), "zone");
  assert.equal(featureKind("cloud"), "zone");
  assert.equal(featureKind("zone-x"), "zone", "unknown zone-* stays a zone tag");
  assert.equal(featureKind("autodl"), "other");
  assert.equal(zoneLabel("zone-cloud"), zoneLabel("cloud"), "a host configured with zone-cloud reads as 云端");
  assert.ok(zoneLabel("zone-cloud").startsWith("云端"));
});

test("zones: Zone A / B ship no room names; a Hub injects them through zoneLabels", () => {
  for (const id of ["zone-a", "zone-b"]) {
    const z = zoneMeta(id);
    assert.ok(z, id);
    assert.equal(z.tier, "", `${id} has no built-in tier`);
    assert.equal(z.title, `${z.label} 节点`);
    assert.equal(zoneLabel(id), z.label, "no dangling separator without a tier");
  }
  assert.equal(zoneMeta("zone-d"), undefined);

  assert.equal(zoneDisplayTier("zone-a", { "zone-a": "  Main hall  " }), "Main hall", "trimmed");
  assert.equal(zoneLabel("zone-b", { "zone-b": "Lab 2" }), "Zone B（Lab 2）");
  assert.equal(zoneLabel("zone-c", { "zone-c": "Air-gapped" }), "Zone C（Air-gapped）", "a configured name overrides the built-in tier");
  assert.equal(zoneDisplayTier("zone-c", {}), "独立网");
  assert.equal(zoneDisplayTier("zone-c", { "zone-c": "   " }), "独立网", "blank names fall back");
  assert.equal(zoneDisplayTier("zone-a", { "zone-a": 42 }), "", "non-string names are ignored");
  assert.equal(zoneDisplayTier("zone-a", null), "");
  assert.equal(zoneDisplayTier("toString", {}), "", "prototype keys are never names");
  assert.equal(zoneDisplayTier("zone-a", { "zone-a": "A\nB\tC" }), "A B C", "control characters collapse to spaces");
  assert.equal(zoneDisplayTier("zone-a", { "zone-a": "x".repeat(80) }).length, 64, "same cap as the Hub");
  assert.equal(zoneLabel("lab-x", { "lab-x": "Annex" }), "lab-x（Annex）", "unknown ids keep their id");
  assert.equal(zoneLabel("lab-x"), "lab-x");
});

test("zoneDisplayTier: the cloud zone also answers to the zone-cloud key a live Hub configures", () => {
  assert.equal(zoneDisplayTier("cloud", { "zone-cloud": "云端弹性" }), "云端弹性");
  assert.equal(zoneDisplayTier("cloud", { cloud: "Burst", "zone-cloud": "云端弹性" }), "Burst", "cloud wins when both are set");
  assert.equal(zoneDisplayTier("cloud", { cloud: "  ", "zone-cloud": "云端弹性" }), "云端弹性", "a blank cloud name falls through");
  assert.equal(zoneDisplayTier("zone-cloud", { cloud: "Burst" }), "Burst", "the partition spelling reads the zone's name");
  assert.equal(zoneDisplayTier("zone-cloud-v2", { "zone-cloud-v2": "V2" }), "V2", "an exact key wins");
  assert.equal(zoneDisplayTier("cloud", {}), "按量计费", "built-in tier without a configured name");
  assert.equal(zoneDisplayTier("zone-cloud", { "zone-a": "A" }), "", "an alias id never borrows the built-in tier");
  assert.equal(zoneLabel("zone-cloud"), "云端（按量计费）", "zoneLabel canonicalises first");
  assert.equal(zoneDisplayTier("zone-a", { "zone-cloud": "云端弹性" }), "", "never leaks into other zones");
  assert.equal(zoneLabel("cloud", { "zone-cloud": "云端弹性" }), "云端（云端弹性）");
  assert.equal(zoneLabel("zone-cloud-v2", { "zone-cloud": "云端弹性" }), "云端（云端弹性）");
});

test("gpuTypeFeatures: RTX PRO 6000 Blackwell and the SCNet accelerator card are known models", () => {
  const pro6000 = ["fp16", "bf16", "fp8", "fp4", "vram96g"];
  assert.deepEqual(gpuTypeFeatures("rtx_pro_6000"), pro6000, "the Hub's GRES type spelling");
  assert.deepEqual(gpuTypeFeatures("NVIDIA RTX PRO 6000 Blackwell Server Edition"), pro6000, "nvidia-smi name");
  assert.deepEqual(gpuTypeFeatures("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"), pro6000);
  assert.equal(gpuTypeKey("NVIDIA RTX PRO 6000 Blackwell Server Edition"), gpuTypeKey("rtx_pro_6000"));
  assert.equal(featureKind("rtx_pro_6000"), "model");
  assert.equal(featureLabel("rtx_pro_6000"), "RTX PRO 6000");
  // The SCNet card's name is built from char codes (it is masked in some tool output).
  const scnetCard = String.fromCharCode(98, 119) + "1000";
  assert.deepEqual(gpuTypeFeatures(scnetCard), ["fp16", "bf16", "vram64g"]);
  assert.deepEqual(gpuTypeFeatures(scnetCard.toUpperCase()), ["fp16", "bf16", "vram64g"]);
  // Existing keys keep resolving exactly as before.
  assert.deepEqual(gpuTypeFeatures("rtx4090"), ["fp16", "bf16", "fp8", "vram24g"]);
  assert.deepEqual(gpuTypeFeatures("NVIDIA GeForce RTX 4080 SUPER"), ["fp16", "bf16", "fp8", "vram32g"]);
});

test("normalizeZoneLabels / zoneLabelsKey: sanitised and order-independent", () => {
  assert.deepEqual(normalizeZoneLabels({ " zone-a ": " A ", "zone-b": "", "zone-c": 3 }), { "zone-a": "A" });
  assert.ok(Object.isFrozen(normalizeZoneLabels({ "zone-a": "A" })));
  for (const bad of [null, undefined, "zone-a", 7, [], ["A"], {}, { "zone-a": "  " }]) {
    assert.equal(normalizeZoneLabels(bad), undefined, JSON.stringify(bad));
    assert.equal(zoneLabelsKey(bad), "", JSON.stringify(bad));
  }
  assert.equal(zoneLabelsKey({ "zone-b": "B", "zone-a": "A" }), zoneLabelsKey({ "zone-a": "A", "zone-b": "B" }));
  assert.notEqual(zoneLabelsKey({ "zone-a": "A" }), zoneLabelsKey({ "zone-a": "B" }));
});
