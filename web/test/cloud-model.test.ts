import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { api, attachCloudSlurm, detachCloudSlurm, listCloudSlurmAttachments } from "../src/lib/api.ts";
import {
  burnByCurrency,
  canAttachToSlurm,
  canDetachFromSlurm,
  canNonGpuOf,
  DEFAULT_SLURM_CLOUD_PARTITION,
  inBillingLane,
  indexSlurmAttachments,
  isSlurmActive,
  countsTowardBurn,
  moneyList,
  noGpuBurnByCurrency,
  noGpuHourlyOf,
  normalizeSlurmAttachment,
  normalizeSlurmAttachments,
  phaseOf,
  phaseOfInstance,
  providerStatusMeta,
  regionErrorList,
  safeSshCommand,
  scaleTotals,
  slurmAttachBody,
  slurmAttachLabel,
  slurmAttachmentOf,
  slurmKey,
  slurmPartitionOf,
  slurmPortText,
  slurmStatusMeta,
  slurmSummary,
  sshCommandOf,
  undoActionOf,
  webTerminalHint,
  withSlurmAttachment,
} from "../src/plugins/cloud/cloud-model.ts";

test("phaseOf: no-GPU mode, transitions and settled states", () => {
  assert.equal(phaseOf("running"), "billing");
  assert.equal(phaseOf("Running"), "billing");
  assert.equal(phaseOf("non_gpu"), "nogpu");
  assert.equal(phaseOf("running-non-gpu"), "nogpu");
  assert.equal(phaseOf("stopping"), "transition");
  assert.equal(phaseOf("shutting_down"), "transition");
  assert.equal(phaseOf("starting"), "transition");
  assert.equal(phaseOf("stopped"), "off", "settled, not a transition");
  assert.equal(phaseOf("shutdown"), "off");
  assert.equal(phaseOf("released"), "off");
  assert.equal(phaseOf("Failed"), "failed");
  assert.equal(phaseOf(""), "off");
  assert.equal(phaseOf(undefined), "off");
  assert.equal(inBillingLane("nogpu"), true);
  assert.equal(inBillingLane("failed"), false);
});

test("burn is summed per currency, never mixed; no-GPU mode is not GPU burn", () => {
  const insts = [
    { id: "a", provider: "autodl", name: "a", status: "running", hourlyPrice: 2.5, currency: "CNY" },
    { id: "b", provider: "autodl", name: "b", status: "starting", hourlyPrice: 1.5 },
    { id: "c", provider: "mornai", name: "c", status: "running", hourlyPrice: 0.8, currency: "usd" },
    { id: "d", provider: "autodl", name: "d", status: "non_gpu", hourlyPrice: 9 },
    { id: "e", provider: "scnet", name: "e", status: "stopped", hourlyPrice: 7 },
    { id: "f", provider: "scnet", name: "f", status: "running", hourlyPrice: null },
  ];
  const burn = burnByCurrency(insts);
  assert.deepEqual(burn, [
    ["CNY", 4],
    ["USD", 0.8],
  ]);
  assert.equal(moneyList(burn), "¥4.00 + $0.80");
  assert.equal(moneyList(scaleTotals(burn, 24)), "¥96.00 + $19.20");
  assert.equal(moneyList([]), "—");
});

test("AutoDL no-GPU mode via startMode / nonGpuMode: running is nogpu (never billing), shutdown stays off", () => {
  // Live AutoDL Standard payload shape: plain "running", no-GPU flagged beside the status.
  const live = {
    id: "n1",
    provider: "autodl",
    name: "n1",
    status: "running",
    startMode: "non_gpu",
    nonGpuMode: true,
    gpuName: "RTX 4090",
    gpuCount: 4,
    hourlyPrice: 0.1,
    gpuHourlyPrice: 8.7,
    currency: "CNY",
  };
  assert.equal(phaseOf("running", "non_gpu"), "nogpu");
  assert.equal(phaseOf("running", undefined, true), "nogpu");
  assert.equal(phaseOf("Running", "NON-GPU"), "nogpu");
  assert.equal(phaseOf("running", "cpu_only"), "nogpu");
  assert.equal(phaseOfInstance(live), "nogpu");
  assert.equal(countsTowardBurn(phaseOfInstance(live)), false);
  assert.deepEqual(burnByCurrency([live]), [], "no-GPU instance adds nothing to GPU burn");
  assert.equal(noGpuHourlyOf(live), 0.1, "the real no-GPU rate, not the 8.7 GPU rate");
  assert.equal(moneyList(noGpuBurnByCurrency([live])), "¥0.10");

  // startMode survives shutdown: a stopped instance is off, whatever mode it last ran in.
  assert.equal(phaseOf("shutdown", "non_gpu", true), "off");
  assert.equal(phaseOf("stopped", "non_gpu"), "off");
  assert.equal(phaseOfInstance({ ...live, status: "shutdown" }), "off");
  assert.deepEqual(noGpuBurnByCurrency([{ ...live, status: "shutdown" }]), []);

  // Full-GPU start: billing, counted at the GPU rate.
  const gpu = { ...live, id: "g1", startMode: "gpu", nonGpuMode: false, hourlyPrice: 8.7 };
  assert.equal(phaseOf("running", "gpu", false), "billing");
  assert.equal(phaseOfInstance(gpu), "billing");
  assert.equal(countsTowardBurn(phaseOfInstance(gpu)), true);
  assert.deepEqual(burnByCurrency([live, gpu]), [["CNY", 8.7]]);
  assert.equal(phaseOf("running", ""), "billing", "empty startMode = GPU mode");
  assert.equal(phaseOf("running"), "billing", "one-argument calls keep working");

  // Undo of a no-GPU shutdown judged from the instance must go back to non_gpu, never `on`.
  assert.equal(undoActionOf("off", phaseOfInstance(live), true), "non_gpu");

  // Legacy status-only no-GPU rows: the price is not Hub-flagged as the no-GPU rate, so no number is claimed.
  assert.equal(noGpuHourlyOf({ hourlyPrice: 9 }), null);
  assert.equal(phaseOf("non_gpu"), "nogpu");
});

test("SSH: ready commands pass, provider shapes are normalised, injection is refused", () => {
  assert.equal(safeSshCommand("ssh  -p 2222   root@host.example"), "ssh -p 2222 root@host.example");
  assert.equal(safeSshCommand("ssh root@h; rm -rf /"), null);
  assert.equal(safeSshCommand("ssh $(whoami)@h"), null);
  assert.equal(safeSshCommand("jupyter-terminal"), null);

  assert.equal(sshCommandOf({ host: "h.example", port: 30022, user: "root" }), "ssh -p 30022 root@h.example");
  assert.equal(sshCommandOf({ host: "h.example", port: 22 }), "ssh root@h.example");
  assert.equal(sshCommandOf({ sshUrl: "ssh://dev@h.example:2200" }), "ssh -p 2200 " + "dev" + "@h.example");
  assert.equal(sshCommandOf({ sshUrl: "root@h.example:31000" }), "ssh -p 31000 root@h.example");
  assert.equal(sshCommandOf({ sshUrl: "ssh -p 2201 root@h.example" }), "ssh -p 2201 root@h.example");
  assert.equal(sshCommandOf({ serviceIp: "h.example:40022" }), "ssh -p 40022 root@h.example");
  assert.equal(sshCommandOf({ host: "bad host;x", serviceIp: "ok.example" }), "ssh root@ok.example");
  assert.equal(sshCommandOf({ host: "h.example", port: 70000 }), "ssh root@h.example", "out-of-range port falls back to 22");
  assert.equal(sshCommandOf({ commandHint: "jupyter-terminal" }), null);
  assert.equal(sshCommandOf(null), null);

  assert.equal(webTerminalHint({ commandHint: "jupyter-terminal" }), "jupyter-terminal");
  assert.equal(webTerminalHint({ commandHint: "ssh root@h" }), null);
  assert.equal(webTerminalHint({}), null);
});

test("region errors: both the map and the list shapes become display lines", () => {
  assert.deepEqual(regionErrorList({ "cluster-01": "timeout" }), ["cluster-01：timeout"]);
  assert.deepEqual(regionErrorList(["boom", { region: "r2", error: "403" }, { clusterId: "c3", message: "down" }, {}]), [
    "boom",
    "r2：403",
    "c3：down",
    "读取失败",
  ]);
  assert.deepEqual(regionErrorList(undefined), []);
  assert.ok(regionErrorList([`x${"y".repeat(400)}`])[0].length <= 160, "long upstream errors are clipped");
});

test("无卡开机 is never offered on AutoDL Pro (the provider rejects non_gpu with HTTP 400)", () => {
  assert.equal(canNonGpuOf({ nonGpu: true }, { provider: "autodl", tier: "pro" }), false);
  assert.equal(canNonGpuOf({ nonGpu: true }, { provider: "autodl", tier: "standard" }), true);
  assert.equal(canNonGpuOf({ nonGpu: true }, { provider: "autodl" }), true, "no tier = not Pro");
  assert.equal(canNonGpuOf({ nonGpu: true }, { provider: "scnet", tier: "pro" }), true, "the Pro rule is AutoDL-only");
  assert.equal(canNonGpuOf({ nonGpu: false }, { provider: "autodl" }), false);
  assert.equal(canNonGpuOf(undefined, { provider: "autodl" }), false, "unknown capabilities: not offered");
});

test("undo is computed from the pre-action phase: undoing a no-GPU shutdown never starts GPU billing", () => {
  assert.equal(undoActionOf("off", phaseOf("running"), true), "on");
  assert.equal(undoActionOf("off", phaseOf("non_gpu"), true), "non_gpu", "back to no-GPU mode, not full GPU billing");
  assert.notEqual(undoActionOf("off", phaseOf("non_gpu"), true), "on");
  assert.equal(undoActionOf("off", phaseOf("non_gpu"), false), null, "no-GPU mode unavailable: no undo at all rather than `on`");
  assert.equal(undoActionOf("on", phaseOf("stopped"), false), "off");
  assert.equal(undoActionOf("non_gpu", phaseOf("stopped"), true), "off");
  assert.equal(undoActionOf("release", phaseOf("running"), true), null, "release is irreversible");
  // AutoDL Pro: even a (mis-reported) no-GPU instance can only be undone without non_gpu → no undo.
  const pro = { provider: "autodl", tier: "pro" };
  assert.equal(undoActionOf("off", "nogpu", canNonGpuOf({ nonGpu: true }, pro)), null);
});

// ── Cloud instance → Slurm node ──────────────────────────────────────────────

/** The Hub's mock attachment, verbatim (`GET /api/plugins/cloud/slurm-attachments`). */
const MOCK_ATT = {
  provider: "autodl",
  instanceId: "autodl-mock-4090d",
  nodeName: "cloud-autodl-autodl-mock-4090d",
  partition: "zone-cloud",
  localPort: 16818,
  sshHost: "connect.autodl.example",
  sshPort: 28123,
  sshUser: "root",
  jumpHost: "",
  gpuType: "rtx4090d",
  gpuCount: 1,
  status: "attached",
  tunnelPid: 40818,
  attachedAtMs: 1735000000000,
  updatedAtMs: 1735000000000,
  lastError: "",
  createdBy: "admin",
  mock: true,
};

const RUNNING_GPU = { id: "autodl-mock-4090d", provider: "autodl", name: "autodl-4090d-sft", status: "running", gpuCount: 1 };
const ON = { enabled: true, mock: false };

test("normalizeSlurmAttachment: the Hub record passes through; partial / snake_case / junk never crash", () => {
  assert.deepEqual(normalizeSlurmAttachment(MOCK_ATT), MOCK_ATT, "a complete record is kept as is");

  const partial = normalizeSlurmAttachment({ provider: "AutoDL", instanceId: "i-1" });
  assert.equal(partial.provider, "autodl", "provider case-folded like the Hub");
  assert.equal(partial.status, "attached", "a listed row without status is attached");
  assert.equal(partial.nodeName, "");
  assert.equal(partial.localPort, null);
  assert.equal(partial.gpuCount, 0);
  assert.equal(partial.mock, false);
  assert.equal(partial.lastError, "");

  const snake = normalizeSlurmAttachment({ provider: "scnet", instance_id: "s-9", node_name: "cloud-scnet-s-9", local_port: "16820", status: "ERROR", last_error: "x".repeat(500) });
  assert.equal(snake.instanceId, "s-9");
  assert.equal(snake.nodeName, "cloud-scnet-s-9");
  assert.equal(snake.localPort, 16820, "numeric strings are accepted");
  assert.equal(snake.status, "error", "status lower-cased");
  assert.ok(snake.lastError.length <= 240, "long Hub errors are clipped");

  assert.equal(normalizeSlurmAttachment({ ...MOCK_ATT, localPort: 70000 }).localPort, null, "out-of-range port is dropped");
  assert.equal(normalizeSlurmAttachment({ ...MOCK_ATT, localPort: -1 }).localPort, null);
  assert.equal(normalizeSlurmAttachment({ ...MOCK_ATT, gpuCount: "lots" }).gpuCount, 0);
  for (const bad of [null, undefined, "x", 7, [], {}, { provider: "autodl" }, { instanceId: "i-1" }]) {
    assert.equal(normalizeSlurmAttachment(bad), null, JSON.stringify(bad));
  }
});

test("normalizeSlurmAttachments: enabled is fail-closed, defaults fill everything else", () => {
  const mock = normalizeSlurmAttachments({ enabled: true, mock: true, autoAttachProviders: [], partition: "zone-cloud", attachments: [MOCK_ATT, { junk: 1 }] });
  assert.equal(mock.enabled, true);
  assert.equal(mock.mock, true);
  assert.equal(mock.attachments.length, 1, "unusable rows are dropped");
  assert.deepEqual(mock.attachments[0], MOCK_ATT);

  const empty = normalizeSlurmAttachments({});
  assert.deepEqual(empty, { enabled: false, mock: false, autoAttachProviders: [], partition: DEFAULT_SLURM_CLOUD_PARTITION, attachments: [] });
  assert.equal(normalizeSlurmAttachments({ enabled: "true" }).enabled, false, "only a real true enables 接入 Slurm");
  assert.deepEqual(normalizeSlurmAttachments({ autoAttachProviders: ["autodl", "", 3, null] }).autoAttachProviders, ["autodl", "3"]);
  assert.deepEqual(normalizeSlurmAttachments(null).attachments, []);
  assert.deepEqual(normalizeSlurmAttachments({ attachments: "nope" }).attachments, []);
});

test("indexSlurmAttachments: active rows by provider:id, detached skipped, newest duplicate wins", () => {
  const detached = { ...MOCK_ATT, instanceId: "gone", status: "detached" };
  const older = { ...MOCK_ATT, nodeName: "old", updatedAtMs: 1 };
  const index = indexSlurmAttachments([older, MOCK_ATT, detached]);
  assert.equal(index.size, 1);
  assert.equal(index.get(slurmKey("autodl", "autodl-mock-4090d")).nodeName, MOCK_ATT.nodeName);
  assert.equal(slurmAttachmentOf(index, RUNNING_GPU).nodeName, MOCK_ATT.nodeName);
  assert.equal(slurmAttachmentOf(index, { provider: "AUTODL", id: "autodl-mock-4090d" }).nodeName, MOCK_ATT.nodeName, "provider case-folded");
  assert.equal(slurmAttachmentOf(index, { provider: "scnet", id: "autodl-mock-4090d" }), null, "ids are only unique per provider");
  assert.equal(slurmAttachmentOf(index, { provider: "autodl", id: "gone" }), null, "a detached row is no attachment");
  assert.equal(indexSlurmAttachments(undefined).size, 0);
  assert.equal(slurmKey(" AutoDL ", " i-1 "), "autodl:i-1");

  for (const s of ["attached", "attaching", "error"]) assert.equal(isSlurmActive({ status: s }), true, s);
  for (const s of ["detached", "", "weird"]) assert.equal(isSlurmActive({ status: s }), false, s);
  assert.equal(isSlurmActive(null), false);
});

test("canAttachToSlurm: only GPU-running, not-yet-attached instances on a Hub with the feature on", () => {
  assert.equal(canAttachToSlurm(RUNNING_GPU, null, ON), true);
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, status: "Running" }, null, ON), true);

  // Phase gates: never no-GPU mode, transitions, failures or stopped instances.
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, startMode: "non_gpu", nonGpuMode: true }, null, ON), false, "no-GPU mode");
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, status: "non_gpu" }, null, ON), false);
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, status: "starting" }, null, ON), false, "transition");
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, status: "failed" }, null, ON), false);
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, status: "shutdown" }, null, ON), false);

  // Already attached / attaching: no second attach; a failed attempt may be retried.
  assert.equal(canAttachToSlurm(RUNNING_GPU, { status: "attached" }, ON), false);
  assert.equal(canAttachToSlurm(RUNNING_GPU, { status: "attaching" }, ON), false);
  assert.equal(canAttachToSlurm(RUNNING_GPU, { status: "error" }, ON), true, "error = 重新接入");
  assert.equal(canAttachToSlurm(RUNNING_GPU, { status: "detached" }, ON), true);

  // Hub gates: older Hub (null), feature off, enabled not strictly true.
  assert.equal(canAttachToSlurm(RUNNING_GPU, null, null), false, "older Hub without the routes");
  assert.equal(canAttachToSlurm(RUNNING_GPU, null, { enabled: false, mock: false }), false, "slurmCloud disabled");
  assert.equal(canAttachToSlurm(RUNNING_GPU, null, { enabled: "true" }), false);

  // --mock demo instances: only on a mock Hub, whose Slurm side is simulated too.
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, mock: true }, null, { enabled: true, mock: true }), true);
  assert.equal(canAttachToSlurm({ ...RUNNING_GPU, mock: true }, null, ON), false);
});

test("移出 Slurm 撤销 is offered exactly where 接入 Slurm would be (CloudPage: canAttachToSlurm(inst, null, slurm))", () => {
  // After a detach the instance has no attachment (null): undo = the row's own attach rule, so a
  // detach on an instance that cannot be re-attached never offers a broken 撤销.
  const undo = (inst, slurm) => canAttachToSlurm(inst, null, slurm);
  assert.equal(undo(RUNNING_GPU, ON), true, "GPU-running instance on a Hub that allows attaching");
  assert.equal(undo({ ...RUNNING_GPU, status: "shutdown" }, ON), false, "off");
  assert.equal(undo({ ...RUNNING_GPU, startMode: "non_gpu", nonGpuMode: true }, ON), false, "no-GPU mode");
  assert.equal(undo({ ...RUNNING_GPU, status: "failed" }, ON), false, "failed");
  assert.equal(undo({ ...RUNNING_GPU, status: "stopping" }, ON), false, "transition");
  assert.equal(undo(RUNNING_GPU, { enabled: false, mock: false }), false, "cloud-to-Slurm switched off: detach works, undo does not");
  assert.equal(undo(RUNNING_GPU, null), false, "older Hub");
  assert.equal(undo({ ...RUNNING_GPU, mock: true }, ON), false, "a demo instance on a real Hub");
  assert.equal(undo({ ...RUNNING_GPU, mock: true }, { enabled: true, mock: true }), true, "a demo instance on the mock Hub");
  // A detach is still offered on those rows (any active attachment), only the 撤销 is not.
  assert.equal(canDetachFromSlurm({ ...MOCK_ATT, status: "attached" }), true);
});

test("canDetachFromSlurm: any active attachment, even with the feature switched off", () => {
  assert.equal(canDetachFromSlurm({ status: "attached" }), true);
  assert.equal(canDetachFromSlurm({ status: "attaching" }), true);
  assert.equal(canDetachFromSlurm({ status: "error" }), true, "a half-attached node can be cleaned up");
  assert.equal(canDetachFromSlurm({ status: "detached" }), false);
  assert.equal(canDetachFromSlurm(null), false);
});

test("Slurm strip text: status label + tone, partition, tunnel port, summary — never a middle dot", () => {
  assert.deepEqual(slurmStatusMeta("attached"), { label: "Slurm 已接入", tone: "accent" });
  assert.deepEqual(slurmStatusMeta("ATTACHING"), { label: "Slurm 接入中", tone: "warn" });
  assert.deepEqual(slurmStatusMeta("error"), { label: "Slurm 接入异常", tone: "crit" });
  assert.deepEqual(slurmStatusMeta("detached"), { label: "Slurm 已移出", tone: "standby" });
  assert.deepEqual(slurmStatusMeta("draining"), { label: "Slurm draining", tone: "standby" }, "unknown status stays readable");
  assert.deepEqual(slurmStatusMeta(""), { label: "Slurm 状态未知", tone: "standby" });

  assert.equal(slurmPartitionOf(MOCK_ATT), "zone-cloud");
  assert.equal(slurmPartitionOf({ partition: "" }, "gpu-cloud"), "gpu-cloud", "Hub default partition");
  assert.equal(slurmPartitionOf(null), DEFAULT_SLURM_CLOUD_PARTITION);

  assert.equal(slurmPortText(MOCK_ATT), "16818");
  assert.equal(slurmPortText({ localPort: null }), null);
  assert.equal(slurmPortText({ localPort: 0 }), null);
  assert.equal(slurmPortText(undefined), null);

  assert.equal(slurmSummary(MOCK_ATT), "cloud-autodl-autodl-mock-4090d / zone-cloud / 端口 16818");
  assert.equal(slurmSummary({ nodeName: "", partition: "", localPort: null }), "— / zone-cloud");
  assert.ok(!slurmSummary(MOCK_ATT).includes(String.fromCharCode(0xb7)));

  assert.equal(slurmAttachLabel(null), "接入 Slurm");
  assert.equal(slurmAttachLabel({ status: "detached" }), "接入 Slurm");
  assert.equal(slurmAttachLabel({ status: "error" }), "重新接入");
});

test("slurmAttachBody: only meaningful fields are sent; the Hub derives the rest", () => {
  assert.deepEqual(slurmAttachBody(undefined), {});
  assert.deepEqual(slurmAttachBody({}), {});
  assert.deepEqual(
    slurmAttachBody({ nodeName: " gpu-a ", partition: "zone-cloud", gpuType: "", jumpHost: "  ", sshKey: undefined, gpuCount: 2 }),
    { nodeName: "gpu-a", partition: "zone-cloud", gpuCount: 2 }
  );
  assert.deepEqual(slurmAttachBody({ gpuCount: 0 }), { gpuCount: 0 }, "0 GPUs is a real value");
  for (const bad of [-1, 65, 1.5, Number.NaN]) assert.deepEqual(slurmAttachBody({ gpuCount: bad }), {}, String(bad));
});

test("withSlurmAttachment: the attach / detach answer replaces the instance's row; null stays null", () => {
  const list = normalizeSlurmAttachments({ enabled: true, attachments: [{ ...MOCK_ATT, instanceId: "other", nodeName: "n-other" }] });
  const added = withSlurmAttachment(list, MOCK_ATT);
  assert.equal(added.attachments.length, 2);
  assert.equal(list.attachments.length, 1, "pure: the previous list is untouched");
  assert.equal(slurmAttachmentOf(indexSlurmAttachments(added.attachments), RUNNING_GPU).nodeName, MOCK_ATT.nodeName);

  const detached = withSlurmAttachment(added, { ...MOCK_ATT, status: "detached" });
  assert.equal(detached.attachments.length, 2, "replaced, not duplicated");
  assert.equal(slurmAttachmentOf(indexSlurmAttachments(detached.attachments), RUNNING_GPU), null, "detached: no strip");
  assert.equal(canAttachToSlurm(RUNNING_GPU, slurmAttachmentOf(indexSlurmAttachments(detached.attachments), RUNNING_GPU), ON), true, "接入 Slurm comes back");

  assert.equal(withSlurmAttachment(null, MOCK_ATT), null, "older Hub: nothing to merge into");
  assert.equal(withSlurmAttachment(list, null), list);
});

// ── API wire (`fetch` stubbed) ───────────────────────────────────────────────

const realFetch = globalThis.fetch;
let calls = [];

/** Replace `fetch` with a stub answering `status` + JSON `body`, recording every call. */
function stubFetch(status, body) {
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  };
}

afterEach(() => {
  globalThis.fetch = realFetch;
  calls = [];
});

test("listCloudSlurmAttachments: normalised list; null on an older Hub (404 / 405 / 501); other failures reject", async () => {
  assert.equal(api.listCloudSlurmAttachments, listCloudSlurmAttachments, "exposed on the api object");
  stubFetch(200, { enabled: true, mock: true, autoAttachProviders: [], partition: "zone-cloud", attachments: [MOCK_ATT] });
  const res = await listCloudSlurmAttachments();
  assert.equal(calls[0].url, "/api/plugins/cloud/slurm-attachments");
  assert.equal(calls[0].init.method, undefined, "a GET");
  assert.equal(res.enabled, true);
  assert.deepEqual(res.attachments, [MOCK_ATT]);

  calls = [];
  await listCloudSlurmAttachments({ includeDetached: true });
  assert.equal(calls[0].url, "/api/plugins/cloud/slurm-attachments?includeDetached=1");

  for (const status of [404, 405, 501]) {
    stubFetch(status, { error: "Not Found" });
    assert.equal(await listCloudSlurmAttachments(), null, `HTTP ${status} = older Hub`);
  }
  stubFetch(500, { error: "boom" });
  await assert.rejects(listCloudSlurmAttachments(), /boom/);
  stubFetch(403, { error: "Forbidden", errorDetail: { code: "FORBIDDEN" } });
  await assert.rejects(listCloudSlurmAttachments(), (err) => err.status === 403);
});

test("attachCloudSlurm: POSTs the cleaned payload, answers the normalised attachment", async () => {
  assert.equal(api.attachCloudSlurm, attachCloudSlurm);
  stubFetch(200, { ok: true, mock: true, attachment: MOCK_ATT });
  const res = await attachCloudSlurm("autodl", "autodl-mock-4090d");
  assert.equal(calls[0].url, "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-attach");
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].init.body), {}, "no payload: the Hub derives everything");
  assert.deepEqual(res, { ok: true, attachment: MOCK_ATT });

  calls = [];
  stubFetch(200, { ok: true, attachment: MOCK_ATT });
  await attachCloudSlurm("autodl", "id/with space", { nodeName: "gpu-a", jumpHost: "", gpuCount: 1 });
  assert.equal(calls[0].url, "/api/plugins/cloud/autodl/instances/id%2Fwith%20space/slurm-attach", "ids are URL-encoded");
  assert.deepEqual(JSON.parse(calls[0].init.body), { nodeName: "gpu-a", gpuCount: 1 });

  stubFetch(200, { ok: true });
  assert.deepEqual(await attachCloudSlurm("autodl", "i-1"), { ok: true, attachment: null }, "a missing attachment never crashes");
  stubFetch(200, { ok: false, message: "tunnel refused" });
  await assert.rejects(attachCloudSlurm("autodl", "i-1"), /tunnel refused/, "ok: false is a refusal");
  stubFetch(503, { error: "Cloud Slurm provisioning is disabled", errorDetail: { code: "CLOUD_SLURM_DISABLED" } });
  await assert.rejects(attachCloudSlurm("autodl", "i-1"), (err) => err.code === "CLOUD_SLURM_DISABLED");
});

test("detachCloudSlurm: always sends the strict confirm: true", async () => {
  assert.equal(api.detachCloudSlurm, detachCloudSlurm);
  const detached = { ...MOCK_ATT, status: "detached", tunnelPid: null };
  stubFetch(200, { ok: true, mock: true, provider: "autodl", instanceId: "autodl-mock-4090d", nodeName: MOCK_ATT.nodeName, attachment: detached });
  const res = await detachCloudSlurm("autodl", "autodl-mock-4090d");
  assert.equal(calls[0].url, "/api/plugins/cloud/autodl/instances/autodl-mock-4090d/slurm-detach");
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].init.body), { confirm: true });
  assert.equal(res.ok, true);
  assert.equal(res.nodeName, MOCK_ATT.nodeName);
  assert.equal(res.attachment.status, "detached");

  stubFetch(200, { ok: true });
  assert.deepEqual(
    await detachCloudSlurm("autodl", "i-1"),
    { ok: true, provider: "autodl", instanceId: "i-1", nodeName: "", attachment: null },
    "a bare ok answer falls back to the request"
  );
  stubFetch(400, { error: "Detaching a cloud instance from Slurm requires explicit confirm=true", errorDetail: { code: "CONFIRMATION_REQUIRED" } });
  await assert.rejects(detachCloudSlurm("autodl", "i-1"), (err) => err.code === "CONFIRMATION_REQUIRED");
});

test("providerStatusMeta: fixed state copy in the body, raw Hub message only as a tooltip", () => {
  const off = providerStatusMeta({ enabled: false, configured: false, message: "disabled" });
  assert.equal(off.state, "disabled");
  assert.equal(off.label, "已停用");
  assert.ok(!/disabled/i.test(off.label + off.detail), "no raw English in the visible copy");
  assert.equal(off.title, "disabled");

  const idle = providerStatusMeta({ enabled: true, configured: false, message: "AutoDL credentials not configured" });
  assert.equal(idle.state, "standby");
  assert.equal(idle.label, "未配置，待机");
  assert.ok(!/credentials|configured/i.test(idle.label + idle.detail));
  assert.equal(idle.title, "AutoDL credentials not configured");

  const ready = providerStatusMeta({ enabled: true, configured: true });
  assert.equal(ready.state, "ready");
  assert.equal(ready.label, "已接入");
  assert.equal(ready.title, undefined, "no message, no tooltip");

  assert.equal(providerStatusMeta({ enabled: false, configured: true }).state, "disabled", "disabled wins over configured");
  assert.equal(providerStatusMeta({ enabled: true, configured: false, message: "   " }).title, undefined);
  assert.equal(providerStatusMeta({ enabled: true, configured: false, message: "x".repeat(500) }).title?.length, 300);
});
