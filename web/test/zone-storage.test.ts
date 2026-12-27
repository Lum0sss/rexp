import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_ZONE_MOUNT_PATH,
  emptyZoneStorage,
  entryPath,
  normalizeZoneStorage,
  offlineEnvLine,
  shellQuote,
  sortZoneStorage,
  visibleEntries,
  zoneHealthMeta,
  zoneStorageForNode,
  zoneStorageLabel,
} from "../src/lib/zone-storage-model.ts";

// Same shape as `GET /api/plugins/zones/storage` (rexp/hub/plugins/modules/zones.py).
const HUB = {
  zones: [
    {
      zone: "zone-b",
      label: "zone-b",
      mountPath: "/mnt/zone-shared",
      autoMounted: true,
      hfOffline: true,
      envHints: { REXP_ZONE_SHARED_DIR: "/mnt/zone-shared", TRANSFORMERS_OFFLINE: "1", HF_HUB_OFFLINE: "1" },
      nodes: ["node-win-b"],
      probeNode: "node-win-b",
      probeMode: "local",
      mountCheckMethod: "mountpoint",
      exists: false,
      mounted: false,
      health: "unmounted",
      entries: [],
      entryCount: 0,
      truncated: false,
      checkedAt: 1_700_000_000_000,
      cached: false,
      error: "",
    },
    {
      zone: "zone-a",
      label: "Zone A 主力",
      mountPath: "/data/shared/",
      autoMounted: true,
      hfOffline: true,
      envHints: { HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", REXP_ZONE_SHARED_DIR: "/data/shared/" },
      nodes: ["node-main", "node-flagship"],
      probeNode: "node-main",
      probeMode: "ssh",
      mountCheckMethod: "ssh:mountpoint",
      exists: true,
      mounted: true,
      health: "healthy",
      entries: [
        { name: "Qwen2.5-7B", kind: "dir" },
        { name: "datasets", kind: "symlink" },
        { name: "README.md", kind: "file" },
        { name: "../escape", kind: "dir" },
        { name: "", kind: "dir" },
      ],
      entryCount: 140,
      truncated: true,
      checkedAt: 1_700_000_000_000,
      cached: true,
      error: "",
    },
  ],
  defaultMountPath: "/mnt/zone-shared",
  hfOfflineRecommended: true,
  checkedAt: 1_700_000_000_500,
};

test("normalizeZoneStorage keeps the Hub payload and drops unsafe entry names", () => {
  const r = normalizeZoneStorage(HUB);
  assert.equal(r.zones.length, 2);
  assert.equal(r.defaultMountPath, "/mnt/zone-shared");
  assert.equal(r.hfOfflineRecommended, true);
  const a = r.zones.find((z) => z.zone === "zone-a");
  assert.ok(a);
  assert.deepEqual(
    a.entries.map((e) => e.name),
    ["Qwen2.5-7B", "datasets", "README.md"],
    "names with a slash or empty names are never rendered as folders"
  );
  assert.equal(a.health, "healthy");
  assert.equal(a.probeMode, "ssh");
  assert.equal(a.entryCount, 140);
  assert.equal(a.cached, true);
});

test("normalizeZoneStorage tolerates envelopes, missing fields and junk", () => {
  const wrapped = normalizeZoneStorage({ data: { zones: [{ zone: "zone-c" }] } });
  assert.equal(wrapped.zones.length, 1);
  const c = wrapped.zones[0];
  assert.equal(c.mountPath, DEFAULT_ZONE_MOUNT_PATH, "missing mountPath falls back to the default");
  assert.equal(c.label, "zone-c");
  assert.equal(c.health, "unmounted", "no health and not mounted → unmounted");
  assert.deepEqual(c.entries, []);
  assert.deepEqual(c.nodes, []);
  assert.equal(c.hfOffline, true);

  assert.deepEqual(normalizeZoneStorage(null).zones, []);
  assert.deepEqual(normalizeZoneStorage({ zones: [null, 3, { label: "no id" }] }).zones, [], "entries without a zone id are dropped");

  // `?zone=` answers carry the single zone too; it is merged into `zones` once.
  const single = normalizeZoneStorage({ zones: [], zone: { zone: "zone-a", health: "healthy", mounted: true }, filter: { zone: "zone-a" } });
  assert.equal(single.zones.length, 1);
  assert.equal(single.zone?.zone, "zone-a");
  assert.deepEqual(single.filter, { zone: "zone-a" });

  assert.deepEqual(emptyZoneStorage().zones, []);
});

test("zoneHealthMeta: every state has a label + tone (colour is never the only cue)", () => {
  assert.deepEqual(
    ["healthy", "directory_only", "unmounted", "error"].map((h) => [zoneHealthMeta(h).label, zoneHealthMeta(h).tone]),
    [
      ["已挂载", "ok"],
      ["本地目录", "neutral"],
      ["未挂载", "warn"],
      ["探测失败", "crit"],
    ]
  );
  assert.equal(zoneHealthMeta("something-new").tone, "warn", "unknown states read as not mounted");
  for (const h of ["healthy", "directory_only", "unmounted", "error"]) assert.ok(zoneHealthMeta(h).title.length > 0);
});

test("offlineEnvLine: HF flags first, then the shared dir; values shell-quoted", () => {
  const [b, a] = normalizeZoneStorage(HUB).zones;
  assert.equal(offlineEnvLine(b), "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR=/mnt/zone-shared");
  assert.equal(offlineEnvLine(a), "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR=/data/shared/");
  // Older payload without hints: derived from the mount path.
  assert.equal(
    offlineEnvLine({ envHints: {}, mountPath: "/mnt/my models", hfOffline: true }),
    "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR='/mnt/my models'"
  );
  assert.equal(
    offlineEnvLine({ envHints: { HF_HUB_OFFLINE: "0", "BAD KEY": "x", EXTRA: "it's" }, mountPath: "/m", hfOffline: false }),
    "HF_HUB_OFFLINE=0 EXTRA='it'\\''s'",
    "invalid env keys are skipped; quotes escaped"
  );
  assert.equal(shellQuote(""), "''");
  assert.equal(shellQuote("/mnt/zone-shared"), "/mnt/zone-shared");
  assert.equal(shellQuote("$(rm -rf /)"), "'$(rm -rf /)'");
});

test("entryPath joins with exactly one slash", () => {
  assert.equal(entryPath("/mnt/zone-shared", "Qwen2.5-7B"), "/mnt/zone-shared/Qwen2.5-7B");
  assert.equal(entryPath("/data/shared/", "datasets"), "/data/shared/datasets");
  assert.equal(entryPath("/", "x"), "/x");
});

test("visibleEntries counts what the Hub did not list (maxEntries) as more", () => {
  const a = normalizeZoneStorage(HUB).zones.find((z) => z.zone === "zone-a");
  assert.ok(a);
  const two = visibleEntries(a, 2);
  assert.deepEqual(two.shown.map((e) => e.name), ["Qwen2.5-7B", "datasets"]);
  assert.equal(two.more, 138, "140 items in the folder, 2 shown");
  const all = visibleEntries({ entries: a.entries, entryCount: 0, truncated: false }, 10);
  assert.equal(all.shown.length, 3);
  assert.equal(all.more, 0);
});

test("sortZoneStorage follows the fleet order (A, B, C), extra ids last", () => {
  const zones = normalizeZoneStorage({
    zones: [{ zone: "lab-x" }, { zone: "zone-c" }, { zone: "zone-b" }, { zone: "zone-a" }, { zone: "aux" }],
  }).zones;
  assert.deepEqual(
    sortZoneStorage(zones).map((z) => z.zone),
    ["zone-a", "zone-b", "zone-c", "aux", "lab-x"]
  );
});

test("zoneStorageLabel: the Hub label unless it is just the id", () => {
  const [b, a] = normalizeZoneStorage(HUB).zones;
  assert.equal(zoneStorageLabel(b), "Zone B");
  assert.equal(zoneStorageLabel(a), "Zone A 主力");
  assert.equal(zoneStorageLabel({ zone: "zone-c", label: "zone-c" }), "Zone C");
  assert.equal(zoneStorageLabel({ zone: "lab-x", label: "lab-x" }), "lab-x");
});

test("zoneStorageLabel: a deployment zone name (snapshot.zoneLabels) follows the generic label", () => {
  const labels = { "zone-b": "Lab 2", "lab-x": "Annex" };
  assert.equal(zoneStorageLabel({ zone: "zone-b", label: "zone-b" }, labels), "Zone B（Lab 2）");
  assert.equal(zoneStorageLabel({ zone: "lab-x", label: "lab-x" }, labels), "lab-x（Annex）");
  assert.equal(zoneStorageLabel({ zone: "zone-a", label: "Zone A 主力" }, { "zone-a": "Hall" }), "Zone A 主力", "the Hub's own label wins");
  assert.equal(zoneStorageLabel({ zone: "zone-c", label: "zone-c" }, labels), "Zone C", "built-in tiers are not appended here");
  assert.equal(zoneStorageLabel({ zone: "zone-b", label: "zone-b" }, undefined), "Zone B");
});

test("zoneStorageForNode: the Hub's node list first, then zone id / zone-* tag, never a guess", () => {
  const r = normalizeZoneStorage(HUB);
  assert.equal(zoneStorageForNode(r, { id: "node-flagship" })?.zone, "zone-a", "listed node");
  assert.equal(zoneStorageForNode(r, { id: "new-host", zone: "zone-b" })?.zone, "zone-b", "by zone id");
  assert.equal(zoneStorageForNode(r, { id: "new-host", features: ["fp16", "zone-a"] })?.zone, "zone-a", "by zone-* tag");
  assert.equal(zoneStorageForNode(r, { id: "cloud-1", zone: "cloud" }), null, "cloud has no shared folder");
  assert.equal(zoneStorageForNode(r, { id: "bare" }), null, "no zone info → no folder (no zone-a fallback)");
  assert.equal(zoneStorageForNode(null, { id: "node-main" }), null);
});
