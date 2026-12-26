import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildGpuMappers,
  cleanReason,
  gpuMappingSignature,
  jobFailed,
  jobGpuPlacement,
  jobInteractiveSession,
  laneOf,
  metricText,
  queueCounts,
  resolveInteractiveSession,
  safeVscodeUri,
  splitLanes,
  srunAttachCommand,
} from "../src/plugins/jobs/job-lanes.ts";

const job = (jobId, state, extra = {}) => ({ jobId, name: `job-${jobId}`, user: "alice", state, gpuCount: 1, ...extra });

test("lanes: one rule for the board and the KPI band", () => {
  assert.equal(laneOf("preparing"), "running");
  assert.equal(laneOf("cancelling"), "running");
  assert.equal(laneOf("QUEUED"), "queued");
  assert.equal(laneOf("weird"), "running", "unknown live state still holds resources");
  assert.equal(laneOf("weird", false), "ended", "unknown history state is over");

  const active = [job("1", "running", { gpuCount: 4 }), job("2", "preparing", { gpuCount: 2 }), job("3", "queued", { gpuCount: 8 })];
  assert.deepEqual(queueCounts(active), { running: 2, queued: 1, gpusInUse: 6 });

  const lanes = splitLanes(active, [job("1", "completed"), job("9", "failed", { endTime: 5 })]);
  assert.deepEqual(
    lanes.running.map((j) => j.jobId).sort(),
    ["1", "2"]
  );
  assert.deepEqual(
    lanes.ended.map((j) => j.jobId),
    ["9"],
    "a job still in squeue is not duplicated from sacct"
  );
});

test("failure verdict and reasons", () => {
  assert.equal(jobFailed({ state: "completed", slurmStates: ["COMPLETED"], exitCode: 0 }), false);
  assert.equal(jobFailed({ state: "completed", slurmStates: ["TIMEOUT"], exitCode: 0 }), true);
  assert.equal(jobFailed({ state: "completed", slurmStates: [], exitCode: 137 }), true);
  assert.equal(jobFailed({ state: "failed" }), true);
  assert.equal(cleanReason("None"), "");
  assert.equal(cleanReason("(null)"), "");
  assert.equal(cleanReason(" Resources "), "Resources");
});

test("metric chips never show [object Object] or NaN noise", () => {
  assert.equal(metricText(Number.NaN), "NaN");
  assert.equal(metricText(Number.POSITIVE_INFINITY), "∞");
  assert.equal(metricText(0.000123), "1.2e-4");
  assert.equal(metricText(3.14159265), "3.142");
  assert.equal(metricText(null), "—");
  // 18-char budget: 17 characters of compact JSON + an ellipsis.
  assert.equal(metricText({ top1: 0.91, top5: 0.99 }), '{"top1":0.91,"top…');
  assert.equal(metricText([1, 2]), "[1,2]");
  assert.equal(metricText(true), "true");
  assert.equal(metricText(10n), "10");
});

test("interactive session: pending until Slurm places it, then SSH / VS Code from the live node", () => {
  const base = { jobId: "42", status: "pending_allocation", node: null, sshCommand: null, vscodeUri: null, user: "alice", workdir: "/scratch/w" };
  const pending = resolveInteractiveSession(base, job("42", "queued"));
  assert.equal(pending.pending, true);
  assert.equal(pending.sshCommand, null);
  assert.equal(pending.vscodeUri, null);
  assert.equal(pending.srunAttachCommand, srunAttachCommand("42"));
  assert.equal(srunAttachCommand("42"), "srun --jobid=42 --overlap --pty bash -l");

  const live = resolveInteractiveSession(base, job("42", "running", { batchHost: "node-b" }));
  assert.equal(live.pending, false);
  assert.equal(live.node, "node-b");
  assert.equal(live.sshCommand, "ssh " + "alice" + "@" + "node-b");
  assert.equal(live.vscodeUri, "vscode://vscode-remote/ssh-remote+alice@node-b/scratch/w");

  const hostile = resolveInteractiveSession({ ...base, user: "x;rm -rf ~" }, job("42", "running", { batchHost: "node-b" }));
  assert.equal(hostile.sshCommand, "ssh node-b", "unsafe user token is dropped");
  assert.equal(safeVscodeUri("javascript:alert(1)"), null);
  assert.equal(safeVscodeUri("https://example.com"), null);
});

test("GPU placement maps Slurm indices to physical cards per node", () => {
  const nodes = [
    // node-main: physical 1 is fault-masked, so Slurm #1 is physical 2.
    { id: "node-main", gpus: [{ index: 0, slurmIndex: 0 }, { index: 1, slurmIndex: null, excluded: true }, { index: 2, slurmIndex: 1 }] },
    // standby host: no telemetry, static mask of physical 0 → Slurm #0 is physical 1.
    { id: "node-standby", gpus: [], excludedGpus: [0] },
  ];
  const mappers = buildGpuMappers(nodes);

  const single = jobGpuPlacement(job("1", "running", { nodeList: ["node-main"], allocatedGpuIndices: [0, 1] }), mappers);
  assert.deepEqual(single, [{ node: "node-main", slurm: [0, 1], physical: [0, 2], remapped: true }]);

  const multi = jobGpuPlacement(
    job("2", "running", { nodes: "node-[main,standby]", allocatedGpuIndicesByNode: { "node-standby": [0], "node-main": [0] } }),
    mappers
  );
  assert.deepEqual(multi, [
    { node: "node-main", slurm: [0], physical: [0], remapped: false },
    { node: "node-standby", slurm: [0], physical: [1], remapped: true },
  ]);

  const ambiguous = jobGpuPlacement(job("3", "running", { nodeList: ["node-main", "node-standby"], allocatedGpuIndices: [1] }), mappers);
  assert.deepEqual(ambiguous, [{ node: "", slurm: [1], physical: [1], remapped: false }], "a flat list is never guessed onto one of several nodes");

  const sig = gpuMappingSignature(nodes);
  assert.equal(sig, gpuMappingSignature(nodes.map((n) => ({ ...n, gpus: (n.gpus ?? []).map((g) => ({ ...g, util: 99 })) }))), "utilisation does not change the signature");
  assert.notEqual(sig, gpuMappingSignature([{ ...nodes[0], excludedGpus: [1] }, nodes[1]]));
});

test("queue cards: an interactive job with interactive=null resolves its node from batchHost / nodeList", () => {
  const base = { comment: "rexp:interactive", interactive: null, workdir: "/scratch/dev" };
  const viaBatch = jobInteractiveSession(job("77", "running", { ...base, batchHost: "node-mixed-a" }));
  assert.equal(viaBatch.pending, false, "never stuck on 等待分配节点… once Slurm placed it");
  assert.equal(viaBatch.node, "node-mixed-a");
  assert.equal(viaBatch.sshCommand, "ssh node-mixed-a");
  assert.equal(viaBatch.vscodeUri, "vscode://vscode-remote/ssh-remote+node-mixed-a/scratch/dev");
  assert.equal(viaBatch.srunAttachCommand, srunAttachCommand("77"));

  const viaList = jobInteractiveSession(job("78", "running", { ...base, nodeList: ["node-b"] }));
  assert.equal(viaList.node, "node-b");
  assert.equal(viaList.pending, false);

  const queued = jobInteractiveSession(job("79", "queued", base));
  assert.equal(queued.pending, true);
  assert.equal(queued.sshCommand, null);
  assert.equal(queued.vscodeUri, null);
  assert.equal(queued.srunAttachCommand, srunAttachCommand("79"), "srun attach works before placement");

  // A stale `pending_allocation` block from submit time is overridden by the live placement too.
  const stale = { jobId: "80", status: "pending_allocation", node: null, sshCommand: null, vscodeUri: null, workdir: "/w", srunAttachCommand: "srun --jobid=80 --overlap --pty bash -l" };
  const placed = jobInteractiveSession(job("80", "running", { interactive: stale, batchHost: "node-c" }));
  assert.equal(placed.node, "node-c");
  assert.equal(placed.pending, false);
});

test("safeVscodeUri refuses whitespace and ASCII control characters anywhere in the link", () => {
  const ok = "vscode://vscode-remote/ssh-remote+alice@node-b/scratch/w";
  assert.equal(safeVscodeUri(ok), ok);
  assert.equal(safeVscodeUri(`  ${ok}  `), ok, "outer padding is trimmed, never kept");
  assert.equal(safeVscodeUri("vscode-insiders://vscode-remote/ssh-remote+node-b/w"), "vscode-insiders://vscode-remote/ssh-remote+node-b/w");
  for (const bad of [" ", "\t", "\n", "\r", "\x00", "\x1b", "\x1f", "\x7f", "\v", "\f"]) {
    assert.equal(safeVscodeUri(`vscode://vscode-remote/ssh-remote+alice@node-b/x${bad}y`), null, `rejects ${JSON.stringify(bad)}`);
  }
  assert.equal(safeVscodeUri("vscode://vscode-remote/ssh-remote+a b/x"), null, "a space inside the authority");
  assert.equal(safeVscodeUri("vscode://vscode-remote/ssh-remote+a\r\nInjected: 1"), null);
});
