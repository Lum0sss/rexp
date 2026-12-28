import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ALL_NODES,
  BINDING_UID_HINT,
  bindingNodeName,
  bindingNodeOptionsFromKey,
  bindingNodeOptionsKey,
  bindingProbeNodeId,
  canManageStaticHosts,
  MIN_BINDING_UID,
  nodeOverview,
  nodeOverviewKey,
  parseBindingUid,
  resolveBindingNodeOptions,
  shouldFetchStaticHosts,
  staticHostsView,
} from "../src/plugins/system/system-model.ts";

const NOW = 1_700_000_000_000;

/** A viewer+ snapshot node (same shape as `snapshot.nodes[i]`), live and collecting by default. */
function node(id, extra = {}) {
  return {
    id,
    name: id,
    provider: "static-ssh",
    group: "lab",
    region: "",
    status: "online",
    os: "linux",
    accelerator: "nvidia",
    noGpu: false,
    protected: false,
    ssh: { alias: `${id}.example.invalid` },
    gpuFilter: null,
    pricing: { amount: 0, unit: "free", currency: "CNY" },
    tags: [],
    capabilities: {},
    meta: {},
    gpus: [],
    cpu: null,
    channels: { gpu: { state: "connected", error: "", at: NOW } },
    health: null,
    updatedAt: NOW - 1_000,
    sparkline: [],
    ...extra,
  };
}

/** An admin-only static-ssh host config row (`GET /api/plugins/nodes-admin/hosts`). */
function host(id, extra = {}) {
  return { id, name: id, group: "lab", alias: "", host: "gpu.example.invalid", port: 22, user: "ops", jumpHost: "", ...extra };
}

// ── Who may read / edit the host config ──────────────────────────────────────

test("shouldFetchStaticHosts / canManageStaticHosts: admin only, unknown identity sends nothing", () => {
  assert.equal(shouldFetchStaticHosts({ role: "admin" }), true);
  assert.equal(canManageStaticHosts({ role: "admin" }), true);
  for (const user of [{ role: "viewer" }, { role: "writer" }, { role: "user" }, { role: "" }, { role: "ADMIN" }, null, undefined]) {
    assert.equal(shouldFetchStaticHosts(user), false, JSON.stringify(user) ?? "undefined");
    assert.equal(canManageStaticHosts(user), false, JSON.stringify(user) ?? "undefined");
  }
});

test("staticHostsView: editor for admin, read-only overview for viewer / writer, nothing before /api/me", () => {
  assert.equal(staticHostsView({ role: "admin" }), "manage");
  assert.equal(staticHostsView({ role: "viewer" }), "overview");
  assert.equal(staticHostsView({ role: "writer" }), "overview");
  assert.equal(staticHostsView({ role: "user" }), "overview");
  assert.equal(staticHostsView(null), "pending");
  assert.equal(staticHostsView(undefined), "pending");
});

// ── Binding node options ─────────────────────────────────────────────────────

test("resolveBindingNodeOptions: non-admin (no host config) builds the list from the snapshot alone", () => {
  const snapshot = [
    node("node-10", { name: "Node Ten" }),
    node("node-2", { slurmNode: "gpu-2", name: "Node Two" }),
    node("node-2", { name: "duplicate frame row" }),
    node("cloud-a", { provider: "autodl", name: "cloud-a", slurmNode: null }),
    node("  ", { name: "blank id" }),
    node(ALL_NODES, { name: "wildcard is never a node" }),
  ];
  const opts = resolveBindingNodeOptions([], snapshot);
  assert.deepEqual(opts, [
    { id: "cloud-a", hubId: "cloud-a", name: "", label: "cloud-a" },
    { id: "gpu-2", hubId: "node-2", name: "Node Two", label: "Node Two (gpu-2)" },
    { id: "node-10", hubId: "node-10", name: "Node Ten", label: "Node Ten (node-10)" },
  ]);
  assert.deepEqual(resolveBindingNodeOptions(null, null), []);
  assert.deepEqual(resolveBindingNodeOptions(undefined, snapshot), opts, "an absent host list is the same as an empty one");
});

test("resolveBindingNodeOptions: natural order, one option per binding key", () => {
  const opts = resolveBindingNodeOptions([], [node("node-10"), node("node-9"), node("node-1"), node("node-1")]);
  assert.deepEqual(opts.map((o) => o.id), ["node-1", "node-9", "node-10"]);
});

test("resolveBindingNodeOptions: admin merges host config and snapshot without losing a node", () => {
  const hosts = [
    host("node-main", { name: "Main rack", slurmNode: "gpu-main" }),
    host("node-new", { name: "Not collected yet" }), // configured, not in the snapshot yet
    host("node-bare", { name: "" }),
  ];
  const snapshot = [
    node("node-main", { name: "node-main", slurmNode: "gpu-main" }), // host config name wins
    node("node-bare", { name: "Bare from snapshot" }), // fills the name the config lacks
    node("autodl-4090", { provider: "autodl", name: "AutoDL 4090" }), // cloud: snapshot only
  ];
  const opts = resolveBindingNodeOptions(hosts, snapshot);
  assert.deepEqual(opts, [
    { id: "autodl-4090", hubId: "autodl-4090", name: "AutoDL 4090", label: "AutoDL 4090 (autodl-4090)" },
    { id: "gpu-main", hubId: "node-main", name: "Main rack", label: "Main rack (gpu-main)" },
    { id: "node-bare", hubId: "node-bare", name: "Bare from snapshot", label: "Bare from snapshot (node-bare)" },
    { id: "node-new", hubId: "node-new", name: "Not collected yet", label: "Not collected yet (node-new)" },
  ]);
  // Every node of either source is offered.
  const ids = new Set(opts.map((o) => o.hubId));
  for (const h of hosts) assert.ok(ids.has(h.id), h.id);
  for (const n of snapshot) assert.ok(ids.has(n.id), n.id);
});

test("resolveBindingNodeOptions: one option per Hub node, keyed by the Slurm name either source knows", () => {
  // Host config without a Slurm name, snapshot with one: a single option under the Slurm name.
  const late = resolveBindingNodeOptions([host("node-x", { name: "Rack X" })], [node("node-x", { slurmNode: "gpu-x" })]);
  assert.deepEqual(late, [{ id: "gpu-x", hubId: "node-x", name: "Rack X", label: "Rack X (gpu-x)" }]);
  // Host config with a Slurm name, snapshot row not (yet) carrying it: still one option.
  const early = resolveBindingNodeOptions([host("node-y", { slurmNode: "gpu-y" })], [node("node-y")]);
  assert.deepEqual(early, [{ id: "gpu-y", hubId: "node-y", name: "node-y", label: "node-y (gpu-y)" }]);
});

test("resolveBindingNodeOptions: options never carry an SSH target", () => {
  const opts = resolveBindingNodeOptions([host("h1", { host: "gpu.example.invalid", user: "ops", jumpHost: "jump.example.invalid" })], [node("h1")]);
  const flat = JSON.stringify(opts);
  for (const secret of ["gpu.example.invalid", "jump.example.invalid", "ops", "h1.example.invalid"]) {
    assert.ok(!flat.includes(secret), secret);
  }
});

test("bindingNodeOptionsKey: equal lists share a key, a rename changes it, the key rebuilds the list", () => {
  const a = resolveBindingNodeOptions([], [node("n1", { name: "One" }), node("n2")]);
  const b = resolveBindingNodeOptions([], [node("n2"), node("n1", { name: "One", updatedAt: NOW })]);
  assert.equal(bindingNodeOptionsKey(a), bindingNodeOptionsKey(b), "live readings do not change the key");
  const renamed = resolveBindingNodeOptions([], [node("n1", { name: "Uno" }), node("n2")]);
  assert.notEqual(bindingNodeOptionsKey(a), bindingNodeOptionsKey(renamed));
  assert.deepEqual(bindingNodeOptionsFromKey(bindingNodeOptionsKey(a)), a);
  assert.deepEqual(bindingNodeOptionsFromKey(bindingNodeOptionsKey([])), []);
});

test("bindingNodeName / bindingProbeNodeId: by binding key or Hub id; the wildcard has no node", () => {
  const opts = resolveBindingNodeOptions([], [node("node-main", { name: "Main rack", slurmNode: "gpu-main" }), node("n2")]);
  assert.equal(bindingNodeName("gpu-main", opts), "Main rack");
  assert.equal(bindingNodeName("node-main", opts), "Main rack", "a binding saved under the Hub id still shows the name");
  assert.equal(bindingNodeName("n2", opts), "", "a name equal to the id is not repeated");
  assert.equal(bindingNodeName("gone", opts), "");
  assert.equal(bindingNodeName(ALL_NODES, opts), "");
  assert.equal(bindingNodeName("gpu-main", []), "", "no options yet: the card shows the raw id");
  // The UID probe resolves Hub node ids, so a Slurm-name key is translated.
  assert.equal(bindingProbeNodeId("gpu-main", opts), "node-main");
  assert.equal(bindingProbeNodeId("n2", opts), "n2");
  assert.equal(bindingProbeNodeId("gone", opts), "gone");
});

// ── Read-only node overview ──────────────────────────────────────────────────

test("nodeOverview: grouped by zone in configured order, natural order inside, Monitor status wording", () => {
  const zones = nodeOverview(
    [
      node("cloud-x", { provider: "autodl", name: "cloud-x" }),
      node("b-10", { zone: "zone-b" }),
      node("b-2", { zone: "zone-b", channels: { gpu: { state: "error", error: "ssh refused", at: NOW } } }),
      node("a-1", { slurmNode: "gpu-a1", channels: { gpu: { state: "idle", error: "", at: NOW } } }),
      node("a-1", { name: "duplicate" }),
      node("slurm-only", { ssh: null, channels: {} }),
    ],
    NOW,
    false
  );
  assert.deepEqual(
    zones.map((z) => [z.zone, z.nodes.map((n) => n.id)]),
    [
      ["zone-a", ["a-1", "slurm-only"]],
      ["zone-b", ["b-2", "b-10"]],
      ["cloud", ["cloud-x"]],
    ]
  );
  const [a1, slurmOnly] = zones[0].nodes;
  assert.deepEqual(a1, { id: "a-1", name: "a-1", slurmNode: "gpu-a1", tone: "standby", label: "待机节能", note: "" });
  assert.equal(slurmOnly.label, "仅 Slurm");
  assert.equal(slurmOnly.note, "", "calm states are not spelled out");
  const b2 = zones[1].nodes[0];
  assert.equal(b2.tone, "crit");
  assert.equal(b2.note, "采集异常", "trouble is spelled out next to the dot");
  assert.equal(zones[1].nodes[1].tone, "ok");
  assert.equal(zones[1].nodes[1].note, "");
});

test("nodeOverview: stale and frozen readings, empty input, no SSH target in the output", () => {
  const [stale] = nodeOverview([node("s1", { updatedAt: NOW - 60_000 })], NOW, false)[0].nodes;
  assert.equal(stale.tone, "warn");
  assert.equal(stale.note, "数据过期");
  const [frozen] = nodeOverview([node("f1")], NOW, true)[0].nodes;
  assert.equal(frozen.label, "读数冻结");
  assert.equal(frozen.note, "");
  assert.deepEqual(nodeOverview(null, NOW, false), []);
  assert.deepEqual(nodeOverview([], NOW, false), []);
  const flat = nodeOverviewKey(nodeOverview([node("n1", { ssh: { host: "gpu.example.invalid", user: "ops", port: 2222 } })], NOW, false));
  assert.ok(!flat.includes("gpu.example.invalid") && !flat.includes("ops") && !flat.includes("2222"));
});

test("nodeOverviewKey: stable across frames that change nothing visible", () => {
  const one = nodeOverviewKey(nodeOverview([node("n1", { updatedAt: NOW - 1_000 })], NOW, false));
  const two = nodeOverviewKey(nodeOverview([node("n1", { updatedAt: NOW - 2_000, gpus: [] })], NOW + 500, false));
  assert.equal(one, two);
  const down = nodeOverviewKey(nodeOverview([node("n1", { channels: { gpu: { state: "reconnecting", error: "", at: NOW } } })], NOW, false));
  assert.notEqual(one, down);
});

test("parseBindingUid: blank is no UID; only whole numbers >= the Hub's MIN_NON_SYSTEM_UID pass", () => {
  assert.equal(MIN_BINDING_UID, 1000, "must match rexp/hub/store.py MIN_NON_SYSTEM_UID");
  assert.deepEqual(parseBindingUid(""), { ok: true, uid: null });
  assert.deepEqual(parseBindingUid("   "), { ok: true, uid: null });
  assert.deepEqual(parseBindingUid("1000"), { ok: true, uid: 1000 });
  assert.deepEqual(parseBindingUid(" 2001 "), { ok: true, uid: 2001 });
  for (const bad of ["0", "1", "999", "-2000", "2000.5", "abc", "NaN"]) {
    const res = parseBindingUid(bad);
    assert.equal(res.ok, false, bad);
    assert.match(res.ok ? "" : res.error, />= 1000/, bad);
  }
});

test("BINDING_UID_HINT states the server floor, not only the recommendation", () => {
  assert.match(BINDING_UID_HINT, />= 1000/);
  assert.match(BINDING_UID_HINT, /2000\+/);
});
