import { test } from "node:test";
import assert from "node:assert/strict";
import {
  burnByCurrency,
  canNonGpuOf,
  inBillingLane,
  countsTowardBurn,
  moneyList,
  noGpuBurnByCurrency,
  noGpuHourlyOf,
  phaseOf,
  phaseOfInstance,
  regionErrorList,
  safeSshCommand,
  scaleTotals,
  sshCommandOf,
  undoActionOf,
  webTerminalHint,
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
