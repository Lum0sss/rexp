// Event-driven GPU borrowing view model (web/src/plugins/jobs/preemption-model.ts) + its use in the
// monitor GPU view. Plain Node (type stripping, no bundler): `npm --prefix web test` in CI.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  borrowableGpuCount,
  borrowJobAsSlurmJob,
  borrowPlacement,
  borrowPlacementText,
  borrowStateMeta,
  borrowTimeText,
  buildBorrowPayload,
  canCancelBorrow,
  canManualReclaim,
  describeCancelOutcome,
  describeGpuBorrow,
  emptyPreemptionStatus,
  findPreemptNode,
  formatReclaimMs,
  gpuPreemptionBadge,
  isBorrowedFromFree,
  latestReclaimEvent,
  normalizeBorrowJob,
  normalizeBorrowLog,
  normalizeCancelBorrow,
  normalizePreemptionStatus,
  normalizeReclaim,
  normalizeSubmitBorrow,
  reclaimTriggerLabel,
  shouldShowBorrowLane,
  sortBorrowJobs,
  unwrapEnvelope,
} from "../src/plugins/jobs/preemption-model.ts";
import { EMPTY_PICK, evaluate } from "../src/plugins/jobs/picker.ts";
import { gpuRole } from "../src/lib/fleet.ts";
import { gpuStateWord, gpuView } from "../src/plugins/monitor/node-state.ts";

const NOW = 1_700_000_000_000;

/** A status exactly as the current hub serialises it (`PreemptionClusterStatus`). */
function fullStatus() {
  return {
    enabled: true,
    nodes: [
      {
        nodeId: "node-a",
        slurmNode: "slurm-a",
        available: true,
        isolationMode: "systemd-cgroup",
        memAvailableMiB: 196608,
        memReserveMiB: 8192,
        cudaCheckpointAvailable: true,
        gateLibAvailable: true,
        error: null,
        gpus: [
          { index: 1, state: "IDLE_FREE", eligible: true },
          { index: 0, state: "BORROWED_FROM_OWNER", eligible: true, ownerJobId: "4101", borrowerJobId: "brw-1", borrowerName: "eval", lastReclaimMs: 4210 },
          { index: 2, state: "IDLE_FREE", eligible: false, disabledReason: "unsupported_api:nccl" },
        ],
      },
      {
        nodeId: "node-b",
        available: false,
        error: "cuda-checkpoint missing",
        gpus: [{ index: 0, state: "IDLE_FREE", eligible: true }],
      },
    ],
    borrowJobs: [
      job({ borrowId: "brw-done", state: "COMPLETED", createdAt: NOW - 900_000, startedAt: NOW - 800_000, finishedAt: NOW - 100_000 }),
      job({ borrowId: "brw-q2", state: "QUEUED", gpuIndex: null, createdAt: NOW - 20_000 }),
      job({ borrowId: "brw-1", state: "RUNNING", startedAt: NOW - 540_000 }),
      job({ borrowId: "brw-q1", state: "QUEUED", gpuIndex: null, createdAt: NOW - 60_000 }),
      job({ borrowId: "brw-frozen", state: "FROZEN", freezeCount: 2, lastReclaimMs: 5340 }),
    ],
    recentEvents: [
      { ts: NOW - 300_000, node: "node-a", gpuIndex: 0, event: "START_BORROW", trigger: "api" },
      { ts: NOW - 120_000, node: "node-a", gpuIndex: 0, event: "RECLAIM", trigger: "cuda_gate", durationMs: 5340, borrowId: "brw-frozen" },
    ],
  };
}

function job(extra = {}) {
  return {
    borrowId: "brw-x",
    name: "embed",
    node: "node-a",
    gpuIndex: 0,
    state: "RUNNING",
    command: "python embed.py",
    workdir: "/srv/work",
    logPath: "/var/log/rexp-preempt/brw-x.log",
    user: "demo",
    autoRequeue: true,
    pid: 4242,
    freezeCount: 0,
    everRestored: false,
    lastReclaimMs: null,
    lastError: null,
    createdAt: NOW - 600_000,
    startedAt: NOW - 580_000,
    updatedAt: NOW - 5_000,
    finishedAt: null,
    ...extra,
  };
}

function gpu(index, extra = {}) {
  return {
    index,
    uuid: `GPU-${index}`,
    name: "Tesla V100-SXM2-32GB",
    util: 45,
    memUsedMiB: 8192,
    memTotalMiB: 32768,
    powerW: 120,
    powerLimitW: 300,
    tempC: 50,
    fanPct: null,
    clockGrMHz: 1380,
    processes: [],
    idleSince: null,
    slurmIndex: index,
    ...extra,
  };
}

// ── State vocabulary ─────────────────────────────────────────────────────────

test("borrow states: plain labels, tones and cancellability", () => {
  const expect = {
    RUNNING: ["借卡运行", "ok", true],
    FROZEN: ["显存已冻结", "accent", true],
    QUEUED: ["排队等空闲", "standby", true],
    COMPLETED: ["已完成", "ok", false],
    CANCELLED: ["已取消", "standby", false],
    FAILED: ["失败", "crit", false],
  };
  for (const [state, [label, tone, active]] of Object.entries(expect)) {
    const m = borrowStateMeta(state);
    assert.equal(m.label, label, state);
    assert.equal(m.tone, tone, state);
    assert.equal(m.active, active, state);
    assert.equal(canCancelBorrow({ state }), active, state);
  }
  // Case / whitespace tolerant.
  assert.equal(borrowStateMeta(" frozen ").label, "显存已冻结");
});

test("borrow states: an unknown state from a newer daemon is shown verbatim and never cancellable", () => {
  assert.deepEqual(borrowStateMeta("MIGRATING"), { state: "MIGRATING", label: "MIGRATING", tone: "neutral", active: false });
  assert.equal(borrowStateMeta(undefined).label, "未知");
  assert.equal(borrowStateMeta(null).active, false);
});

// ── Formatting ───────────────────────────────────────────────────────────────

test("formatReclaimMs: ms below a second, one decimal in seconds, m/s above a minute", () => {
  assert.equal(formatReclaimMs(6108.6), "6.1s");
  assert.equal(formatReclaimMs(4210), "4.2s");
  assert.equal(formatReclaimMs(5340), "5.3s");
  assert.equal(formatReclaimMs(850), "850ms");
  assert.equal(formatReclaimMs(0), "0ms");
  assert.equal(formatReclaimMs(999.6), "1.0s");
  assert.equal(formatReclaimMs(59_960), "1m00s");
  assert.equal(formatReclaimMs(61_000), "1m01s");
  assert.equal(formatReclaimMs(125_400), "2m05s");
});

test("formatReclaimMs: missing / invalid latency renders nothing (never a fake number)", () => {
  for (const v of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, -1, "4210"]) {
    assert.equal(formatReclaimMs(v), null, String(v));
  }
});

test("borrowTimeText follows the state on the hub clock", () => {
  assert.equal(borrowTimeText(job({ state: "RUNNING", startedAt: NOW - 540_000 }), NOW), "已运行 9m");
  assert.equal(borrowTimeText(job({ state: "RUNNING", startedAt: null }), NOW), "启动中");
  assert.equal(borrowTimeText(job({ state: "QUEUED", createdAt: NOW - 45_000 }), NOW), "已排队 45s");
  assert.equal(borrowTimeText(job({ state: "FROZEN" }), NOW), "卡空出后自动恢复");
  const done = borrowTimeText(job({ state: "COMPLETED", startedAt: NOW - 3_600_000, finishedAt: NOW - 60_000 }), NOW);
  assert.match(done, /结束 · 用时 59m$/);
  assert.equal(borrowTimeText(job({ state: "CANCELLED", finishedAt: null }), NOW), "已结束");
});

test("borrowPlacementText names node and GPU, or says the card is not picked yet", () => {
  assert.equal(borrowPlacementText({ node: "node-a", gpuIndex: 3 }), "node-a · GPU 3");
  assert.equal(borrowPlacementText({ node: "node-a", gpuIndex: null }), "node-a · 待分配 GPU");
  assert.equal(borrowPlacementText({ node: "", gpuIndex: undefined }), "待分配 GPU");
});

test("reclaimTriggerLabel speaks the event, not the code", () => {
  assert.equal(reclaimTriggerLabel("cuda_gate"), "原任务调用 CUDA");
  assert.equal(reclaimTriggerLabel("slurm_prolog"), "Slurm 作业抢占");
  assert.equal(reclaimTriggerLabel("slurm_epilog"), "Slurm 作业结束");
  assert.equal(reclaimTriggerLabel("internal"), "守护进程调度");
  assert.equal(reclaimTriggerLabel("reaper"), "进程退出回收");
  assert.equal(reclaimTriggerLabel("manual"), "手动归还");
  assert.equal(reclaimTriggerLabel("control_api"), "手动归还");
  assert.equal(reclaimTriggerLabel("admin_api"), "管理员手动归还");
  // Case / whitespace tolerant; spelling variants still land on the right words.
  assert.equal(reclaimTriggerLabel("  INTERNAL "), "守护进程调度");
  assert.equal(reclaimTriggerLabel("Slurm_Prolog"), "Slurm 作业抢占");
  assert.equal(reclaimTriggerLabel("process_reaper"), "进程退出回收");
  assert.equal(reclaimTriggerLabel(null), "");
  assert.equal(reclaimTriggerLabel(""), "");
});

test("reclaimTriggerLabel never leaks a raw English token into the UI", () => {
  for (const t of ["cuda_gate", "slurm_prolog", "slurm_epilog", "internal", "reaper", "manual", "control_api", "admin_api"]) {
    const label = reclaimTriggerLabel(t);
    assert.notEqual(label, t, t);
    assert.doesNotMatch(label, /_|^[a-z]+$/i, `${t} → ${label}`);
    assert.match(label, /[一-鿿]/, `${t} has a CJK label`);
  }
  assert.equal(reclaimTriggerLabel("future_trigger_v9"), "", "an unknown token renders nothing");
});

// ── Backward-compatible normalisation ────────────────────────────────────────

test("status: older hub / empty body → disabled, empty, never throws", () => {
  for (const raw of [undefined, null, "", 42, [], {}, { ok: true, message: "ok" }]) {
    assert.deepEqual(normalizePreemptionStatus(raw), emptyPreemptionStatus(), JSON.stringify(raw));
  }
  // Only a literal `true` enables the feature.
  assert.equal(normalizePreemptionStatus({ enabled: "yes" }).enabled, false);
  assert.equal(normalizePreemptionStatus({ enabled: 1 }).enabled, false);
});

test("status: payload may arrive flat, under `data` or under `details`", () => {
  const flat = normalizePreemptionStatus(fullStatus());
  assert.deepEqual(normalizePreemptionStatus({ ok: true, message: "ok", data: fullStatus() }), flat);
  assert.deepEqual(normalizePreemptionStatus({ ok: true, message: "ok", details: fullStatus() }), flat);
  assert.equal(flat.enabled, true);
  assert.equal(flat.nodes.length, 2);
  assert.equal(flat.borrowJobs.length, 5);
  // Newest event first, whatever order the daemon sent.
  assert.deepEqual(flat.recentEvents.map((e) => e.event), ["RECLAIM", "START_BORROW"]);
});

test("status: missing node / GPU fields get conservative defaults", () => {
  const s = normalizePreemptionStatus({
    enabled: true,
    nodes: [
      { nodeId: "n1", gpus: [{ index: "1", state: "idle_free" }, { state: "IDLE_FREE" }, { index: -2 }, null] },
      { slurmNode: "only-slurm-name", error: "daemon down" },
      { gpus: [] },
      "junk",
    ],
  });
  assert.equal(s.nodes.length, 2, "a node without any id is dropped");
  const [n1, n2] = s.nodes;
  assert.equal(n1.available, true, "no error + no flag → available");
  assert.deepEqual(n1.gpus.map((g) => g.index), [1], "GPUs without a valid index are dropped; numeric strings accepted");
  assert.equal(n1.gpus[0].state, "IDLE_FREE");
  assert.equal(n1.gpus[0].eligible, false, "eligibility must be explicit");
  assert.equal(n1.gpus[0].borrowerJobId, null);
  assert.equal(n1.cudaCheckpointAvailable, false);
  assert.equal(n2.nodeId, "only-slurm-name");
  assert.equal(n2.available, false, "an error without an explicit flag means unavailable");
  assert.deepEqual(n2.gpus, []);
  assert.deepEqual(s.borrowJobs, []);
  assert.deepEqual(s.recentEvents, []);
});

test("borrow job: missing fields default safely; junk rows are dropped", () => {
  assert.equal(normalizeBorrowJob(null), null);
  assert.equal(normalizeBorrowJob({ name: "no id" }), null);
  const j = normalizeBorrowJob({ borrowId: "brw-9", state: "running", gpuIndex: "2" });
  assert.deepEqual(j, {
    borrowId: "brw-9",
    name: "brw-9",
    node: "",
    gpuIndex: 2,
    state: "RUNNING",
    command: "",
    workdir: null,
    logPath: null,
    user: null,
    autoRequeue: true,
    pid: null,
    freezeCount: 0,
    everRestored: false,
    lastReclaimMs: null,
    lastError: null,
    createdAt: 0,
    startedAt: null,
    updatedAt: null,
    finishedAt: null,
  });
  assert.equal(normalizeBorrowJob({ borrowId: "b", autoRequeue: false }).autoRequeue, false);
  assert.equal(normalizeBorrowJob({ borrowId: "b", gpuIndex: null }).gpuIndex, null);
  assert.equal(normalizeBorrowJob({ borrowId: "b", freezeCount: -3 }).freezeCount, 0);
  assert.equal(normalizeBorrowJob({ borrowId: "b", lastReclaimMs: -1 }).lastReclaimMs, null);
  assert.equal(normalizeBorrowJob({ borrowId: "b", workdir: "  " }).workdir, null);
});

test("write answers: submit / cancel / reclaim survive any envelope shape", () => {
  const inner = { borrowId: "brw-n", name: "eval", node: "node-a", gpuIndex: 1, state: "RUNNING", logPath: "/l.log", job: job({ borrowId: "brw-n" }) };
  const viaData = normalizeSubmitBorrow({ ok: true, message: "ok", data: inner });
  assert.equal(viaData.borrowId, "brw-n");
  assert.equal(viaData.state, "RUNNING");
  assert.equal(viaData.job?.borrowId, "brw-n");
  // An ok_envelope that only carries the canonical lower-case job state + details.
  const viaDetails = normalizeSubmitBorrow({ ok: true, state: "queued", details: { borrowId: "brw-q", node: "node-a", gpuIndex: null } });
  assert.equal(viaDetails.state, "QUEUED");
  assert.equal(viaDetails.gpuIndex, null);
  assert.equal(viaDetails.name, "brw-q");

  assert.deepEqual(normalizeCancelBorrow({ ok: true, data: { node: "node-a", suspendBeforeKill: true } }, "brw-1"), {
    borrowId: "brw-1",
    node: "node-a",
    state: "CANCELLED",
    suspendBeforeKill: true,
  });
  assert.deepEqual(normalizeReclaim({ reclaimed: true, durationMs: 3850, state: "owner_active" }, "node-a", 0), {
    node: "node-a",
    gpuIndex: 0,
    reclaimed: true,
    durationMs: 3850,
    state: "OWNER_ACTIVE",
    error: null,
  });
  assert.equal(normalizeReclaim({}, "node-a", 2).reclaimed, false);
});

test("reclaim: a failed return keeps the daemon's error token; an absent error stays null", () => {
  // rexp/preempt/daemon.py answers `reclaimed: false` + `error` when the owner's VRAM restore fails.
  const failed = normalizeReclaim(
    { ok: true, data: { node: "node-a", gpuIndex: 1, reclaimed: false, durationMs: 1200, state: "BORROWED_FROM_OWNER", error: "owner_restore_failed" } },
    "node-a",
    1
  );
  assert.equal(failed.reclaimed, false);
  assert.equal(failed.error, "owner_restore_failed");
  assert.equal(failed.state, "BORROWED_FROM_OWNER");

  // Nothing to return (no borrower): no error field → null, so the UI shows the neutral "无需归还".
  const nothing = normalizeReclaim({ ok: true, data: { reclaimed: false } }, "node-a", 1);
  assert.equal(nothing.reclaimed, false);
  assert.equal(nothing.error, null);
  // Blank / non-string junk is treated as absent too.
  assert.equal(normalizeReclaim({ reclaimed: false, error: "  " }, "node-a", 1).error, null);
  assert.equal(normalizeReclaim({ reclaimed: false, error: null }, "node-a", 1).error, null);
});

test("cancel toast reports the state the daemon answered with, never an assumed success", () => {
  const done = describeCancelOutcome("eval", normalizeCancelBorrow({ ok: true, data: { state: "CANCELLED", suspendBeforeKill: true } }, "b"), false);
  assert.equal(done.tone, "ok");
  assert.equal(done.text, "已取消借卡任务 eval");
  assert.match(done.detail, /先冻结 CUDA 上下文/);
  assert.equal(describeCancelOutcome("q", { state: "CANCELLED" }, true).detail, "已从借卡队列移除");
  // An older hub that omits the state keeps the historical "cancelled" default.
  assert.equal(describeCancelOutcome("old", normalizeCancelBorrow({ ok: true }, "b"), false).tone, "ok");

  const finished = describeCancelOutcome("eval", { state: "COMPLETED" }, false);
  assert.equal(finished.tone, "info");
  assert.equal(finished.text, "借卡任务 eval 已结束（已完成）");
  assert.equal(describeCancelOutcome("eval", { state: "failed" }, false).text, "借卡任务 eval 已结束（失败）");

  const pending = describeCancelOutcome("eval", { state: "FROZEN" }, false);
  assert.equal(pending.tone, "info");
  assert.equal(pending.text, "已请求取消借卡任务 eval");
  assert.match(pending.detail, /显存已冻结/);

  const unknown = describeCancelOutcome("eval", { state: "CANCELLING" }, false);
  assert.equal(unknown.tone, "info");
  assert.doesNotMatch(unknown.text, /^已取消/, "an unconfirmed cancel is never reported as done");
  assert.match(unknown.detail, /CANCELLING/);
});

test("borrow logs map onto the shared JobLogResponse shape", () => {
  const flat = normalizeBorrowLog(
    { ok: true, borrowId: "brw-1", node: "node-a", path: "/var/log/b.log", lines: 2, content: "a\nb\n", truncated: false },
    "brw-1"
  );
  assert.deepEqual(flat, {
    ok: true,
    jobId: "brw-1",
    stream: "stdout",
    path: "/var/log/b.log",
    node: "node-a",
    lines: 2,
    truncated: false,
    content: "a\nb\n",
    warning: null,
  });
  const wrapped = normalizeBorrowLog({ ok: true, data: { content: "x\ny\nz", truncated: true } }, "brw-2", "node-b");
  assert.equal(wrapped.jobId, "brw-2");
  assert.equal(wrapped.node, "node-b", "falls back to the node the dialog asked for");
  assert.equal(wrapped.lines, 3, "line count derived from content when absent");
  assert.equal(wrapped.truncated, true);
  assert.equal(normalizeBorrowLog(null, "brw-3").content, "");
});

test("unwrapEnvelope: payload keys win over envelope keys", () => {
  assert.deepEqual(unwrapEnvelope({ ok: true, state: "queued", data: { state: "RUNNING" } }).state, "RUNNING");
  assert.deepEqual(unwrapEnvelope(null), {});
});

// ── Launch panel ─────────────────────────────────────────────────────────────

test("buildBorrowPayload trims, omits empty optionals and re-queues by default", () => {
  assert.deepEqual(buildBorrowPayload({ name: " eval ", command: " python eval.py \n", workdir: "  ", node: "" }), {
    name: "eval",
    command: "python eval.py",
    autoRequeue: true,
  });
  assert.deepEqual(
    buildBorrowPayload({ name: "eval", command: "python eval.py", workdir: "/srv/work", node: "node-a", gpuIndex: 0, autoRequeue: true }),
    { name: "eval", command: "python eval.py", workdir: "/srv/work", node: "node-a", gpuIndex: 0, autoRequeue: true }
  );
  assert.equal(buildBorrowPayload({ name: "a", command: "b", autoRequeue: false }).autoRequeue, false);
  for (const bad of [-1, 1.5, Number.NaN, null, undefined]) {
    assert.equal("gpuIndex" in buildBorrowPayload({ name: "a", command: "b", gpuIndex: bad }), false, String(bad));
  }
});

test("picker pin → borrow node, and the live count of cards free to borrow", () => {
  const s = normalizePreemptionStatus(fullStatus());
  assert.equal(findPreemptNode(s, "slurm-a")?.nodeId, "node-a", "Slurm node name resolves to the hub node id");
  assert.equal(findPreemptNode(s, "node-a")?.nodeId, "node-a");
  assert.equal(findPreemptNode(s, "elsewhere"), null);
  assert.equal(findPreemptNode(null, "node-a"), null);
  // node-a: GPU 1 free + eligible (GPU 0 borrowed, GPU 2 ineligible); node-b offline.
  assert.equal(borrowableGpuCount(s), 1);
  assert.equal(borrowableGpuCount(s, "node-b"), 0);
  assert.equal(borrowableGpuCount({ ...s, enabled: false }), 0);
  assert.equal(borrowableGpuCount(null), 0);
});

test("the borrow lane shows when the feature is on or old borrow jobs remain", () => {
  assert.equal(shouldShowBorrowLane(null), false);
  assert.equal(shouldShowBorrowLane(emptyPreemptionStatus()), false);
  assert.equal(shouldShowBorrowLane({ ...emptyPreemptionStatus(), enabled: true }), true);
  assert.equal(shouldShowBorrowLane({ ...emptyPreemptionStatus(), borrowJobs: [normalizeBorrowJob(job())] }), true);
});

// ── Borrow lane ──────────────────────────────────────────────────────────────

test("sortBorrowJobs: running → frozen → queued (FIFO) → finished", () => {
  const s = normalizePreemptionStatus(fullStatus());
  assert.deepEqual(sortBorrowJobs(s.borrowJobs).map((j) => j.borrowId), ["brw-1", "brw-frozen", "brw-q1", "brw-q2", "brw-done"]);
  assert.equal(latestReclaimEvent(s)?.durationMs, 5340);
  assert.equal(latestReclaimEvent(emptyPreemptionStatus()), null);
});

test("a borrow job reuses the Slurm logs dialog through a faithful adapter", () => {
  const frozen = normalizeBorrowJob(job({ borrowId: "brw-f", state: "FROZEN", gpuIndex: 4, node: "node-main" }));
  const asJob = borrowJobAsSlurmJob(frozen);
  assert.equal(asJob.jobId, "brw-f");
  assert.equal(asJob.state, "running", "frozen is alive: no verdict box, no 'ended' lane");
  assert.equal(asJob.nodes, "node-main");
  assert.equal(asJob.batchHost, "node-main");
  assert.equal(asJob.stdout, "/var/log/rexp-preempt/brw-x.log");
  assert.equal(asJob.command, "python embed.py");
  assert.equal(asJob.submitTime, Math.floor((NOW - 600_000) / 1000));
  assert.deepEqual(borrowPlacement(frozen), [{ node: "node-main", slurm: [], physical: [4], remapped: false }]);
  assert.deepEqual(borrowPlacement({ node: "n", gpuIndex: null }), []);

  const failed = borrowJobAsSlurmJob(normalizeBorrowJob(job({ state: "FAILED", lastError: "cuda-checkpoint restore timed out" })));
  assert.equal(failed.state, "failed");
  assert.equal(failed.stateReason, "cuda-checkpoint restore timed out");
  assert.ok(borrowJobAsSlurmJob(normalizeBorrowJob(job({ state: "FAILED" }))).stateReason, "a failure always explains itself");
  assert.equal(borrowJobAsSlurmJob(normalizeBorrowJob(job({ state: "CANCELLED" }))).state, "cancelled");
});

// ── GPU matrix / peek overlay ────────────────────────────────────────────────

test("gpuPreemptionBadge: only borrowed / returning cards get a mark", () => {
  assert.deepEqual(gpuPreemptionBadge({ state: "BORROWED_FROM_OWNER", ownerJobId: "4101" }), {
    kind: "borrowed",
    label: "借卡",
    state: "BORROWED_FROM_OWNER",
    fromOwner: true,
  });
  assert.deepEqual(gpuPreemptionBadge({ state: "borrowed_from_free" }), {
    kind: "borrowed",
    label: "借卡",
    state: "BORROWED_FROM_FREE",
    fromOwner: false,
  });
  assert.equal(gpuPreemptionBadge({ state: "RECLAIMING", ownerJobId: "7" })?.label, "归还中");
  for (const p of [undefined, null, {}, { state: "IDLE_FREE" }, { state: "OWNER_ACTIVE" }, { state: "DISABLED" }, "BORROWED_FROM_FREE"]) {
    assert.equal(gpuPreemptionBadge(p), null, JSON.stringify(p));
  }
});

test("describeGpuBorrow: borrower, owner, idle streak and last return for the peek", () => {
  assert.deepEqual(
    describeGpuBorrow({ state: "BORROWED_FROM_OWNER", borrowerJobId: "brw-1", borrowerName: "eval-mmlu", ownerJobId: "4101", idleStreakSec: 185, lastReclaimMs: 4210 }),
    {
      badge: { kind: "borrowed", label: "借卡", state: "BORROWED_FROM_OWNER", fromOwner: true },
      borrower: "eval-mmlu",
      borrowerId: "brw-1",
      ownerJobId: "4101",
      idle: "3m",
      lastReclaim: "4.2s",
    }
  );
  const bare = describeGpuBorrow({ state: "BORROWED_FROM_FREE", borrowerJobId: "brw-2" });
  assert.equal(bare.borrower, "brw-2", "falls back to the id when the name is missing");
  assert.equal(bare.idle, null);
  assert.equal(bare.lastReclaim, null);
  assert.equal(describeGpuBorrow({ state: "OWNER_ACTIVE", borrowerName: "x" }), null);
});

test("gpuView carries the borrow mark; a fault-masked card never does; no overlay = no mark", () => {
  const borrowed = gpuView(gpu(0, { preemption: { state: "BORROWED_FROM_OWNER", borrowerName: "eval" } }));
  assert.equal(borrowed.borrow, "borrowed");
  assert.equal(borrowed.preemptState, "BORROWED_FROM_OWNER");
  assert.equal(gpuStateWord(borrowed), "借卡");

  const returning = gpuView(gpu(1, { preemption: { state: "RECLAIMING" } }));
  assert.equal(returning.borrow, "reclaiming");
  assert.equal(gpuStateWord(returning), "归还中");

  const plain = gpuView(gpu(2));
  assert.equal(plain.borrow, null);
  assert.equal(plain.preemptState, null);

  const owner = gpuView(gpu(3, { preemption: { state: "OWNER_ACTIVE", ownerJobId: "4101" } }));
  assert.equal(owner.borrow, null, "an owner-active card is a normal Slurm card");

  const broken = gpuView(gpu(4, { excluded: true, excludedReason: "hardware_fault", preemption: { state: "BORROWED_FROM_FREE" } }));
  assert.equal(broken.mask, "fault");
  assert.equal(broken.borrow, null);
  assert.equal(gpuStateWord(broken), "故障屏蔽");
});

test("manual reclaim is offered only while a card is borrowed (not returning, not free)", () => {
  assert.equal(canManualReclaim({ state: "BORROWED_FROM_OWNER", ownerJobId: "101" }), true);
  assert.equal(canManualReclaim({ state: "borrowed_from_free" }), true);
  for (const p of [undefined, null, {}, { state: "RECLAIMING" }, { state: "IDLE_FREE" }, { state: "OWNER_ACTIVE" }, { state: "DISABLED" }]) {
    assert.equal(canManualReclaim(p), false, JSON.stringify(p));
  }
});

// ── `preempt_borrower` owner (drain guard) ───────────────────────────────────

/** The drain guard's answer for a managed borrower on a card Slurm has not allocated. */
const BORROWER_OWNER = { source: "preempt_borrower", pids: [31001] };
const BORROWER_PROC = { gpuUuid: "GPU-0", pid: 31001, name: "python", usedMiB: 8192 };

test("isBorrowedFromFree: preempt_borrower owner or BORROWED_FROM_FREE overlay; a Slurm owner or rogue wins", () => {
  assert.equal(isBorrowedFromFree({ owner: BORROWER_OWNER }), true);
  assert.equal(isBorrowedFromFree({ owner: null, preemption: { state: "borrowed_from_free" } }), true);
  assert.equal(isBorrowedFromFree({ preemption: { state: "BORROWED_FROM_OWNER", ownerJobId: "101" } }), false);
  assert.equal(isBorrowedFromFree({ owner: { source: "slurm", jobId: "101" }, preemption: { state: "BORROWED_FROM_FREE" } }), false);
  assert.equal(isBorrowedFromFree({ owner: { source: "external", pids: [9] }, preemption: { state: "BORROWED_FROM_FREE" } }), false);
  assert.equal(isBorrowedFromFree({}), false);
});

test("gpuRole: a preempt_borrower owner is neither a rogue process nor a Slurm job", () => {
  const role = gpuRole(gpu(0, { owner: BORROWER_OWNER, processes: [BORROWER_PROC] }));
  assert.equal(role.rogue, false);
  assert.deepEqual(role.roguePids, []);
  assert.equal(role.job, null);
  assert.equal(role.mask, null);
});

test("picker: a BORROWED_FROM_FREE card stays schedulable (the Slurm Prolog reclaims it at once)", () => {
  const caps = {
    available: true,
    partitions: ["gpu"],
    gpuTypes: [{ name: "v100", total: 3 }],
    features: { all: [], precision: [], interconnect: [], vram: [], zones: [] },
    nodes: [{ name: "node-a", partitions: ["gpu"], state: ["MIXED"], features: [], gpuTypes: { v100: 3 }, gpusTotal: 3, availableGpus: 2, drainedGpus: [] }],
  };
  const host = {
    id: "node-a",
    provider: "static-ssh",
    name: "node-a",
    slurmNode: "node-a",
    zone: "zone-a",
    features: [],
    gpuFilter: null,
    gpus: [
      // Borrower on a Slurm-free card: busy in telemetry, free for Slurm.
      gpu(0, { owner: BORROWER_OWNER, processes: [BORROWER_PROC], preemption: { state: "BORROWED_FROM_FREE", borrowerName: "eval" } }),
      gpu(1, { idleSince: NOW - 60_000, util: 0, memUsedMiB: 0 }),
      // Borrowed from a Slurm job's idle phase: the owner job still holds it.
      gpu(2, { owner: { source: "slurm", jobId: "101", jobName: "train", user: "demo" }, preemption: { state: "BORROWED_FROM_OWNER", ownerJobId: "101" } }),
    ],
  };
  const res = evaluate(caps, [host], { ...EMPTY_PICK, gpuCount: 2 });
  const c = [...res.hits, ...res.waiting, ...res.stash].find((x) => x.name === "node-a");
  assert.equal(c.telemetry, true);
  assert.deepEqual(c.cells.map((cell) => cell.state), ["idle", "idle", "busy"]);
  assert.match(c.cells[0].note, /借卡任务临时占用/);
  assert.equal(c.rogue, 0, "a managed borrower is never counted as a rogue blocker");
  assert.equal(c.available, 2);
  assert.ok(res.hits.some((h) => h.name === "node-a"), "two free cards → a hit for a 2-GPU request");

  // The same card held by a real rogue process stays blocked.
  const rogueHost = { ...host, gpus: [gpu(0, { owner: { source: "external", user: "x", pids: [9] }, processes: [BORROWER_PROC] }), host.gpus[1], host.gpus[2]] };
  const blocked = evaluate(caps, [rogueHost], { ...EMPTY_PICK, gpuCount: 2 }).waiting.find((x) => x.name === "node-a");
  assert.equal(blocked?.rogue, 1);
  assert.equal(blocked?.available, 1);
});
