import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ACCELERATOR_CHOICES,
  acceleratorCollected,
  acceleratorLabel,
  gpuTypeFeatures,
  slurmNodeName,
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
