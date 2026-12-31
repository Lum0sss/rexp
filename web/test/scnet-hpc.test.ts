import { test } from "node:test";
import assert from "node:assert/strict";
import {
  BW1000_MIN_PPN,
  buildHpcSubmit,
  cleanEfilePath,
  defaultHpcSubmitForm,
  efileCrumbs,
  efileJoin,
  efileParent,
  folderNameError,
  formatBytes,
  HPC_PHASE_LABEL,
  hpcCanWrite,
  hpcClusterOptions,
  hpcErrorText,
  hpcGuardOf,
  hpcJobPhase,
  hpcJobTimeText,
  hpcResourceText,
  isBw1000Target,
  normalizeEfileListing,
  normalizeHpcClusters,
  normalizeHpcJobs,
  normalizeHpcQueues,
  queueLoad,
  validateHpcSubmit,
} from "../src/plugins/cloud/scnet-hpc-model.ts";

const MIDDLE_DOT = String.fromCharCode(0xb7);

test("isBw1000Target mirrors the Hub rule: any DCU, or a BW1000 / DCU queue / accelerator name", () => {
  assert.equal(BW1000_MIN_PPN, 15);
  assert.equal(isBw1000Target("kshdnormal", 0), true, "kshd queue");
  assert.equal(isBw1000Target("xahdnormal", 0), false, "CPU queue, no DCU");
  assert.equal(isBw1000Target("xahdnormal", 1), true, "DCU requested");
  assert.equal(isBw1000Target("cpu", 0, "gfx936"), true, "accelerator type");
  assert.equal(isBw1000Target("cpu", 0, "cpu"), false);
});

test("submit defaults: 1 node, ppn 15, DCU 1, 02:00:00, and the exact payload", () => {
  const form = { ...defaultHpcSubmitForm("kshdnormal", "/public/home/demo/work"), cmd: "bash run.sh" };
  assert.deepEqual(validateHpcSubmit(form), {});
  assert.deepEqual(buildHpcSubmit(form, { clusterId: "mock-bw1000", jobManagerId: "" }), {
    clusterId: "mock-bw1000",
    queue: "kshdnormal",
    jobName: "rexp-hpc-job",
    cmd: "bash run.sh",
    workDir: "/public/home/demo/work",
    nnodes: 1,
    ppn: 15,
    dcu: 1,
    wallTime: "02:00:00",
  });
  assert.equal(buildHpcSubmit(form, { clusterId: "c1", jobManagerId: "jm-1" }).jobManagerId, "jm-1");
});

test("the ppn guard blocks a low core count unless explicitly overridden", () => {
  const base = { ...defaultHpcSubmitForm("kshdnormal", "/w"), cmd: "x", ppn: "4" };
  assert.deepEqual(hpcGuardOf(base), { target: true, low: true, ppn: 4 });
  assert.match(validateHpcSubmit(base).ppn ?? "", /15/);
  const overridden = { ...base, allowLowPpn: true };
  assert.equal(validateHpcSubmit(overridden).ppn, undefined);
  assert.equal(buildHpcSubmit(overridden, { clusterId: "c1" }).allowLowPpn, true);
  // A CPU-only job on a CPU queue is not a BW1000 target: no guard, no override sent.
  const cpu = { ...base, queue: "xahdnormal", dcu: "0", allowLowPpn: true };
  assert.equal(hpcGuardOf(cpu).target, false);
  assert.deepEqual(validateHpcSubmit(cpu), {});
  assert.equal("allowLowPpn" in buildHpcSubmit(cpu, { clusterId: "c1" }), false);
});

test("validateHpcSubmit uses the Hub's identifier / walltime / path rules", () => {
  const e = validateHpcSubmit({
    ...defaultHpcSubmitForm("", "work"),
    jobName: "bad name",
    wallTime: "2h",
    nnodes: "0",
    dcu: "-1",
  });
  assert.ok(e.queue && e.jobName && e.cmd && e.workDir && e.wallTime && e.nnodes && e.dcu);
  assert.deepEqual(validateHpcSubmit({ ...defaultHpcSubmitForm("q1", "/w"), cmd: "x", wallTime: "1-12:00:00" }), {});
});

test("hpcJobPhase maps Slurm long / short codes", () => {
  const cases: Array<[string, string]> = [
    ["RUNNING", "running"],
    ["R", "running"],
    ["PENDING", "pending"],
    ["PD", "pending"],
    ["CANCELLED", "cancelled"],
    ["CA", "cancelled"],
    ["COMPLETED", "completed"],
    ["CD", "completed"],
    ["FAILED", "failed"],
    ["TIMEOUT", "failed"],
    ["", "other"],
  ];
  for (const [s, want] of cases) assert.equal(hpcJobPhase(s), want, s);
  for (const label of Object.values(HPC_PHASE_LABEL)) assert.ok(!label.includes(MIDDLE_DOT));
});

test("hpcCanWrite mirrors the Hub's writer / admin gate", () => {
  assert.equal(hpcCanWrite({ role: "admin" }), true);
  assert.equal(hpcCanWrite({ role: "writer" }), true);
  assert.equal(hpcCanWrite({ role: "viewer" }), false);
  assert.equal(hpcCanWrite({ role: "user" }), false);
  assert.equal(hpcCanWrite(null), false);
});

test("normalisers: queues, jobs, clusters and efile listings get safe defaults", () => {
  const q = normalizeHpcQueues({
    configured: true,
    mock: true,
    queues: [{ name: "kshdnormal", freeNodes: 14, totalNodes: 64, maxCpus: 64, maxDcu: 4, maxWallTime: "72:00:00" }, { name: "" }, "x"],
  });
  assert.equal(q.mock, true);
  assert.equal(q.queues.length, 1);
  assert.equal(q.queues[0].maxDcu, 4);
  assert.equal(queueLoad(q.queues[0]), "free");
  assert.equal(queueLoad({ freeNodes: 0, totalNodes: 8 }), "full");
  assert.equal(queueLoad({ freeNodes: 2, totalNodes: 64 }), "tight");
  assert.equal(queueLoad({ freeNodes: null, totalNodes: 8 }), "unknown");

  // Negative sentinels from SCNet (e.g. -1 = unlimited/unspecified) become null so UI renders "—",
  // while 0 remains intact (0 DCU = CPU-only queue, 0 freeNodes = full queue).
  const qNeg = normalizeHpcQueues({
    configured: true,
    queues: [
      { name: "xahdnormal", freeNodes: 0, totalNodes: 32, maxCpus: -1, maxDcu: 0, maxWallTime: "-1" },
      { name: "unbounded", freeNodes: -1, totalNodes: "-1", maxCpus: "-1", maxDcu: -2, maxWallTime: -1 },
    ],
  });
  assert.equal(qNeg.queues.length, 2);
  assert.equal(qNeg.queues[0].freeNodes, 0);
  assert.equal(qNeg.queues[0].totalNodes, 32);
  assert.equal(qNeg.queues[0].maxCpus, null);
  assert.equal(qNeg.queues[0].maxDcu, 0);
  assert.equal(qNeg.queues[0].maxWallTime, null);
  assert.equal(qNeg.queues[1].freeNodes, null);
  assert.equal(qNeg.queues[1].totalNodes, null);
  assert.equal(qNeg.queues[1].maxCpus, null);
  assert.equal(qNeg.queues[1].maxDcu, null);
  assert.equal(qNeg.queues[1].maxWallTime, null);

  const j = normalizeHpcJobs({ jobs: [{ jobId: "900101", name: "sft", state: "RUNNING", nodes: 1, ppn: 16, dcu: 4, startTime: "2026-04-01 09:01:12" }, { name: "no id" }] });
  assert.equal(j.jobs.length, 1);
  assert.equal(j.total, 1);
  assert.equal(hpcResourceText(j.jobs[0]), "1 节点 / 16 核 / 4 DCU");
  assert.equal(hpcResourceText({ nodes: 2, ppn: 8, dcu: 0 }), "2 节点 / 8 核");
  assert.equal(hpcJobTimeText(j.jobs[0], "running"), "开始 04-01 09:01");
  assert.ok(!hpcResourceText(j.jobs[0]).includes(MIDDLE_DOT));

  const c = normalizeHpcClusters({
    configured: true,
    regions: [{ clusterId: "r1", clusterName: "Region 1" }, { clusterId: "r2", clusterName: "Region 2" }],
    clusters: [{ clusterId: "r1", jobManagerId: "jm-1", name: "Slurm-A" }],
    regionErrors: { r3: "timeout" },
  });
  const opts = hpcClusterOptions(c);
  assert.deepEqual(
    opts.map((o) => [o.key, o.label]),
    [
      ["r1|jm-1", "Region 1 / Slurm-A"],
      ["r2|", "Region 2"],
    ]
  );
  assert.deepEqual(c.regionErrors, ["r3：timeout"]);
  assert.equal(normalizeHpcClusters({ configured: false }).configured, false);

  const l = normalizeEfileListing({
    path: "/public/home/demo",
    entries: [
      { name: "run.sh", isDir: false, size: 2048 },
      { name: "work", path: "/public/home/demo/work", isDir: true },
      { name: "..", isDir: true },
    ],
  });
  assert.deepEqual(
    l.entries.map((e) => `${e.isDir ? "d" : "f"}:${e.path}`),
    ["d:/public/home/demo/work", "f:/public/home/demo/run.sh"]
  );
});

test("efile path helpers follow the Hub's absolute-path rule", () => {
  assert.equal(cleanEfilePath("/a//b/"), "/a/b");
  assert.equal(cleanEfilePath("/"), "/");
  assert.equal(cleanEfilePath("/a/../b"), null);
  assert.equal(cleanEfilePath("relative"), null);
  assert.equal(efileJoin("/", "x"), "/x");
  assert.equal(efileJoin("/a/b", "c"), "/a/b/c");
  assert.equal(efileParent("/a"), "/");
  assert.equal(efileParent("/"), null);
  assert.deepEqual(
    efileCrumbs("/public/home").map((c) => c.path),
    ["/", "/public", "/public/home"]
  );
  assert.equal(folderNameError("exp-99"), null);
  assert.ok(folderNameError("a/b"));
  assert.ok(folderNameError(".."));
  assert.ok(folderNameError("  "));
  assert.equal(formatBytes(1048576), "1.0 MB");
  assert.equal(formatBytes(512), "512 B");
});

test("hpcErrorText explains the Hub codes", () => {
  assert.match(hpcErrorText(Object.assign(new Error("got ppn=4"), { code: "BW1000_LOW_PPN" })), /15 核.*got ppn=4/);
  assert.equal(hpcErrorText({ code: "FORBIDDEN", message: "" }), "需要 writer 或 admin 角色");
  assert.equal(hpcErrorText(new Error("boom")), "boom");
});
