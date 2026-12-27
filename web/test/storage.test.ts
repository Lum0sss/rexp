import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  api,
  ApiError,
  browseZoneStorage,
  refreshZoneStorageProbe,
  resetZoneStorageConfig,
  updateZoneStorageConfig,
} from "../src/lib/api.ts";
import { normalizeZoneStorage, offlineEnvPairs, zoneHealthMeta } from "../src/lib/zone-storage-model.ts";
import {
  breadcrumbs,
  browseState,
  buildZoneConfigPayload,
  CAPACITY_CRIT_PCT,
  CAPACITY_WARN_PCT,
  capacityOf,
  configChanged,
  configFormOf,
  filterEntries,
  formatBytes,
  fullPath,
  groupHfEntries,
  HF_GROUP_LABEL,
  hasHfRepos,
  hfContext,
  isNavigable,
  joinSubpath,
  KIND_LABEL,
  kindLabel,
  MOUNT_PATH_MAX,
  normalizeMountPath,
  NOTE_MAX,
  parentSubpath,
  parseHfRepo,
  probeModeText,
  SNIPPET_KINDS,
  SNIPPET_LABEL,
  snippetEnvPairs,
  snippetFor,
  splitSubpath,
  storageErrorText,
  storageHash,
  SUBPATH_MAX_DEPTH,
  SUBPATH_MAX_LEN,
  subpathError,
  undoPlan,
  validateZoneConfig,
  zoneEditBlock,
  zoneFromHash,
} from "../src/plugins/storage/storage-model.ts";

// Same shapes as `/api/plugins/zones/storage[/:zone[/refresh]]` (rexp/hub/plugins/modules/zones.py).
// Paths are generic examples; no private hosts. Escapes are built from char codes so the source
// itself stays free of backslashes and invisible characters.
const ROUTE = "/api/plugins/zones/storage";
const MOUNT = "/mnt/zone-shared";
const DOT = String.fromCharCode(0xb7);
const BS = String.fromCharCode(92);
const NL = String.fromCharCode(10);
const CONT = " " + BS + NL + "  ";
const GiB = 1024 ** 3;
const TiB = 1024 ** 4;
const HINTS = { HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", REXP_ZONE_SHARED_DIR: MOUNT };

/** One Zone as `_format_zone_payload` returns it (zone-a root listing, healthy mount). */
function zonePayload(over = {}) {
  return {
    zone: "zone-a",
    label: "zone-a",
    mountPath: MOUNT,
    subpath: "",
    diskUsage: { totalBytes: 4 * TiB, usedBytes: 3 * TiB, availBytes: 1 * TiB },
    config: { mountPath: MOUNT, probeNode: null, note: "", custom: false },
    autoMounted: true,
    hfOffline: true,
    envHints: { ...HINTS },
    nodes: ["node-a1", "node-a2", "node-main"],
    probeNode: "node-main",
    probeMode: "local",
    mountCheckMethod: "mountpoint",
    exists: true,
    mounted: true,
    health: "healthy",
    entries: [
      { name: "hf_hub", kind: "dir" },
      { name: "models", kind: "dir" },
      { name: "latest", kind: "symlink" },
      { name: "README.md", kind: "file" },
    ],
    entryCount: 4,
    truncated: false,
    checkedAt: 1_767_000_000_000,
    cached: false,
    error: "",
    ...over,
  };
}

function report(zone, filter) {
  const out = { zones: [zone], defaultMountPath: MOUNT, hfOfflineRecommended: true, checkedAt: 1_767_000_000_500, zone };
  if (filter) out.filter = filter;
  return out;
}

const HF_ENTRIES = [
  { name: "models--Qwen--Qwen2.5-7B-Instruct", kind: "dir" },
  { name: "datasets--openai--gsm8k", kind: "dir" },
  { name: "models--BAAI--bge-m3", kind: "dir" },
  { name: "spaces--demo-org--chat", kind: "dir" },
  { name: "version.txt", kind: "file" },
  { name: "models--looks-like--a-file", kind: "file" },
];

const realFetch = globalThis.fetch;
let calls = [];

/** Replace `fetch` with a stub answering `status` + JSON `body`, recording every call. */
function mockFetch(status, body) {
  calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return new Response(text, { status, headers: { "Content-Type": "application/json" } });
  };
}

function hubError(message, code) {
  return { ok: false, error: message, errorDetail: { code, message } };
}

afterEach(() => {
  globalThis.fetch = realFetch;
  calls = [];
});

async function rejects(promise) {
  try {
    await promise;
  } catch (err) {
    return err;
  }
  assert.fail("expected a rejection");
}

const bodyOf = (i = 0) => JSON.parse(calls[i].init.body);

// ── Capacity ─────────────────────────────────────────────────────────────────

test("formatBytes: binary units like df -h, one decimal below 100", () => {
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(1023), "1023 B");
  assert.equal(formatBytes(1536), "1.5 KiB");
  assert.equal(formatBytes(512 * 1024 ** 2), "512 MiB");
  assert.equal(formatBytes(12.34 * GiB), "12.3 GiB");
  assert.equal(formatBytes(150 * GiB), "150 GiB");
  assert.equal(formatBytes(3.6 * TiB), "3.6 TiB");
  for (const bad of [null, undefined, Number.NaN, -1, Infinity]) assert.equal(formatBytes(bad), "—", `formatBytes(${bad})`);
});

test("capacityOf: df Use% semantics (used / (used + avail)), tone at the shared thresholds", () => {
  assert.equal(capacityOf(null), null);
  assert.equal(capacityOf(undefined), null);
  assert.equal(capacityOf({ totalBytes: 0, usedBytes: 0, availBytes: 0 }), null, "no positive total: not measured");

  // Reserved root blocks: used + avail < total, so Use% is measured against used + avail.
  const reserved = capacityOf({ totalBytes: 100, usedBytes: 50, availBytes: 40 });
  assert.ok(Math.abs(reserved.pct - 55.5556) < 0.001, `pct ${reserved.pct}`);
  assert.equal(reserved.tone, "ok");
  assert.deepEqual([reserved.used, reserved.avail, reserved.total], ["50 B", "40 B", "100 B"]);

  assert.equal(CAPACITY_WARN_PCT, 85);
  assert.equal(CAPACITY_CRIT_PCT, 95);
  assert.equal(capacityOf({ totalBytes: 1000, usedBytes: 849, availBytes: 151 }).tone, "ok");
  assert.equal(capacityOf({ totalBytes: 1000, usedBytes: 850, availBytes: 150 }).tone, "warn");
  assert.equal(capacityOf({ totalBytes: 1000, usedBytes: 950, availBytes: 50 }).tone, "crit");
  assert.equal(capacityOf({ totalBytes: 1000, usedBytes: 0, availBytes: 0 }).pct, 0, "empty df answer falls back to used / total");

  const big = capacityOf({ totalBytes: 4 * TiB, usedBytes: 3 * TiB, availBytes: 1 * TiB });
  assert.equal(big.pct, 75);
  assert.deepEqual([big.used, big.total, big.avail], ["3.0 TiB", "4.0 TiB", "1.0 TiB"]);
});

// ── Sub-folder paths ─────────────────────────────────────────────────────────

test("subpathError: the Hub's validate_subpath rules, refused before any request", () => {
  for (const ok of ["", "models", "models/dlm", "models/dlm/", "datasets/my set", "hf_hub/models--Qwen--Qwen2.5-7B-Instruct"]) {
    assert.equal(subpathError(ok), null, `accepts ${JSON.stringify(ok)}`);
  }
  assert.equal(subpathError("/models"), "路径必须相对挂载点，不能以 / 开头");
  assert.equal(subpathError("models//dlm"), "路径不能含空段");
  assert.equal(subpathError("models" + BS + "dlm"), "路径只能用 / 分隔");
  for (const dotSeg of ["models/../etc", "./models", "models/.", ".cache", "models/.git/objects"]) {
    assert.equal(subpathError(dotSeg), "路径不能含 . 或 .. 段，也不能进入隐藏目录", dotSeg);
  }
  for (const code of [0, 7, 0x1b, 0x7f, 0x85, 0x200e, 0x202e, 0x2066]) {
    assert.equal(subpathError("models" + String.fromCharCode(code) + "x"), "路径含控制字符", `U+${code.toString(16)}`);
  }
  assert.equal(SUBPATH_MAX_LEN, 1024);
  assert.equal(subpathError("a".repeat(SUBPATH_MAX_LEN)), null);
  assert.equal(subpathError("a".repeat(SUBPATH_MAX_LEN + 1)), `路径不超过 ${SUBPATH_MAX_LEN} 个字符`);
  assert.equal(SUBPATH_MAX_DEPTH, 32);
  assert.equal(subpathError(Array.from({ length: SUBPATH_MAX_DEPTH }, () => "a").join("/")), null);
  assert.equal(subpathError(Array.from({ length: SUBPATH_MAX_DEPTH + 1 }, () => "a").join("/")), `路径不超过 ${SUBPATH_MAX_DEPTH} 层`);
});

test("joinSubpath / parentSubpath / splitSubpath: drill down and back up", () => {
  assert.equal(joinSubpath("", "models"), "models");
  assert.equal(joinSubpath("models", "dlm"), "models/dlm");
  assert.equal(joinSubpath("models", ""), null);
  assert.equal(joinSubpath("models", "a/b"), null, "an entry name never carries a separator");
  assert.equal(joinSubpath("models", ".git"), null, "hidden folders are never entered");
  assert.equal(joinSubpath("models", ".."), null);
  assert.equal(joinSubpath("a".repeat(1020), "abcdef"), null, "result longer than the Hub accepts");

  assert.equal(parentSubpath("models/dlm"), "models");
  assert.equal(parentSubpath("models"), "");
  assert.equal(parentSubpath(""), "");
  assert.deepEqual(splitSubpath("models/dlm/"), ["models", "dlm"]);
  assert.deepEqual(splitSubpath(""), []);
});

test("fullPath: absolute path on the nodes for the current folder or one entry", () => {
  assert.equal(fullPath(MOUNT), MOUNT);
  assert.equal(fullPath(`${MOUNT}/`), MOUNT, "trailing slash of the mount dropped");
  assert.equal(fullPath(MOUNT, "models/dlm"), `${MOUNT}/models/dlm`);
  assert.equal(fullPath(MOUNT, "models/dlm", "README.md"), `${MOUNT}/models/dlm/README.md`);
  assert.equal(fullPath(MOUNT, "", "hf_hub"), `${MOUNT}/hf_hub`);
  assert.equal(fullPath("/", "data"), "/data");
});

test("breadcrumbs: the root crumb carries the whole mount path, the last crumb is current", () => {
  assert.deepEqual(breadcrumbs(MOUNT, ""), [{ label: MOUNT, subpath: "", current: true }]);
  assert.deepEqual(breadcrumbs(`${MOUNT}/`, "models/dlm"), [
    { label: MOUNT, subpath: "", current: false },
    { label: "models", subpath: "models", current: false },
    { label: "dlm", subpath: "models/dlm", current: true },
  ]);
});

test("entry kinds: Chinese labels, folders and links are navigable", () => {
  assert.deepEqual(KIND_LABEL, { dir: "目录", symlink: "链接", file: "文件", other: "其他" });
  assert.equal(kindLabel("dir"), "目录");
  assert.equal(kindLabel("socket"), "其他");
  assert.equal(isNavigable({ kind: "dir" }), true);
  assert.equal(isNavigable({ kind: "symlink" }), true);
  assert.equal(isNavigable({ kind: "file" }), false);
  assert.equal(isNavigable({ kind: "other" }), false);
});

// ── HuggingFace cache ────────────────────────────────────────────────────────

test("parseHfRepo: models--org--name / datasets--org--name / spaces--org--name", () => {
  assert.deepEqual(parseHfRepo("models--Qwen--Qwen2.5-7B-Instruct"), {
    type: "model",
    repoId: "Qwen/Qwen2.5-7B-Instruct",
    folder: "models--Qwen--Qwen2.5-7B-Instruct",
  });
  assert.equal(parseHfRepo("datasets--openai--gsm8k").repoId, "openai/gsm8k");
  assert.equal(parseHfRepo("datasets--openai--gsm8k").type, "dataset");
  assert.equal(parseHfRepo("spaces--demo-org--chat").type, "space");
  assert.equal(parseHfRepo("models--gpt2").repoId, "gpt2", "legacy repos without an org");
  for (const not of ["models", "models--", "models--a----b", "checkpoints", "Models--a--b", "hf_hub"]) {
    assert.equal(parseHfRepo(not), null, not);
  }
});

test("hasHfRepos / hfContext: a cache root holds repo folders; a repo folder names the repo", () => {
  assert.equal(hasHfRepos(HF_ENTRIES), true);
  assert.equal(hasHfRepos([{ name: "models--looks-like--a-file", kind: "file" }]), false, "files never count as repos");
  assert.equal(hasHfRepos([{ name: "checkpoints", kind: "dir" }]), false);

  assert.deepEqual(hfContext("hf_hub", HF_ENTRIES), { cacheSubpath: "hf_hub", repo: null });
  assert.deepEqual(hfContext("", HF_ENTRIES), { cacheSubpath: "", repo: null });
  const inside = hfContext("hf_hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots", [{ name: "abc123", kind: "dir" }]);
  assert.equal(inside.cacheSubpath, "hf_hub");
  assert.equal(inside.repo.repoId, "Qwen/Qwen2.5-7B-Instruct");
  assert.equal(hfContext("models/dlm", [{ name: "checkpoints", kind: "dir" }]), null);
});

test("groupHfEntries: repos grouped by type and sorted by repo id, everything else kept in order", () => {
  const g = groupHfEntries(HF_ENTRIES);
  assert.deepEqual(
    g.models.map((i) => i.repo.repoId),
    ["BAAI/bge-m3", "Qwen/Qwen2.5-7B-Instruct"]
  );
  assert.deepEqual(
    g.datasets.map((i) => i.repo.repoId),
    ["openai/gsm8k"]
  );
  assert.deepEqual(
    g.spaces.map((i) => i.entry.name),
    ["spaces--demo-org--chat"]
  );
  assert.deepEqual(
    g.other.map((e) => e.name),
    ["version.txt", "models--looks-like--a-file"]
  );
  assert.deepEqual(HF_GROUP_LABEL, { models: "模型", datasets: "数据集", spaces: "Spaces" });
});

test("filterEntries: case-insensitive on the folder name and on the HF repo id", () => {
  assert.deepEqual(
    filterEntries(HF_ENTRIES, "GSM").map((e) => e.name),
    ["datasets--openai--gsm8k"]
  );
  assert.deepEqual(
    filterEntries(HF_ENTRIES, "qwen/qwen2.5").map((e) => e.name),
    ["models--Qwen--Qwen2.5-7B-Instruct"],
    "the repo id with a slash matches the cache folder"
  );
  const all = filterEntries(HF_ENTRIES, "   ");
  assert.equal(all.length, HF_ENTRIES.length);
  assert.notEqual(all, HF_ENTRIES, "a copy, never the caller's array");
  assert.deepEqual(filterEntries(HF_ENTRIES, "nothing-like-this"), []);
});

// ── Listing state ────────────────────────────────────────────────────────────

test("browseState: unmounted / no probe node / missing folder / probe error / empty / ready", () => {
  const base = { exists: true, error: "", entries: [{ name: "a", kind: "dir" }], subpath: "" };
  assert.equal(browseState({ ...base, health: "healthy" }), "ready");
  assert.equal(browseState({ ...base, health: "directory_only" }), "ready");
  assert.equal(browseState({ ...base, health: "healthy", entries: [] }), "empty");
  assert.equal(browseState({ ...base, health: "unmounted", exists: false, entries: [] }), "unmounted");
  assert.equal(browseState({ ...base, health: "no_probe_node", entries: [] }), "no-probe");
  assert.equal(browseState({ ...base, health: "healthy", exists: false, entries: [] }), "unmounted", "root that does not exist");
  assert.equal(
    browseState({ ...base, health: "error", exists: false, subpath: "models/nope", error: "Subpath not found or not a directory: models/nope", entries: [] }),
    "missing"
  );
  assert.equal(browseState({ ...base, health: "error", subpath: "models", error: "Permission denied", entries: [] }), "error");
  assert.equal(
    browseState({ ...base, health: "error", error: "Configured probeNode has no SSH or local execution config: node-x", entries: [] }),
    "error"
  );
});

test("probeModeText: how the Hub reached the probe node", () => {
  assert.equal(probeModeText("local"), "本机探测");
  assert.equal(probeModeText("ssh"), "经 SSH 探测");
  assert.equal(probeModeText("missing_node"), "探测节点不存在");
  assert.equal(probeModeText("unprobed"), "探测节点无执行配置");
  assert.equal(probeModeText(""), "未探测");
  assert.equal(probeModeText("future_mode"), "future_mode");
});

// ── Snippets ─────────────────────────────────────────────────────────────────

const CTX = { zone: "zone-a", mountPath: MOUNT, hfOffline: true, envHints: { ...HINTS }, subpath: "", entries: [] };
const ENV_ROOT = `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR=${MOUNT}`;

test("snippet kinds: 离线变量 / Slurm / Enroot / Python in that order", () => {
  assert.deepEqual([...SNIPPET_KINDS], ["env", "slurm", "enroot", "python"]);
  assert.deepEqual(SNIPPET_LABEL, { env: "离线变量", slurm: "Slurm", enroot: "Enroot", python: "Python" });
});

test("env snippet: offline flags, plus cd into the browsed folder outside a HF cache", () => {
  assert.equal(snippetFor("env", CTX), `export ${ENV_ROOT}`);
  assert.equal(snippetFor("env", { ...CTX, subpath: "models/dlm" }), `export ${ENV_ROOT}${NL}cd ${MOUNT}/models/dlm`);
  assert.equal(
    snippetFor("env", { ...CTX, subpath: "datasets/my set" }).split(NL)[1],
    `cd '${MOUNT}/datasets/my set'`,
    "paths with spaces are shell-quoted"
  );
  const hf = snippetFor("env", { ...CTX, subpath: "hf_hub", entries: HF_ENTRIES });
  assert.equal(hf, `export ${ENV_ROOT} HF_HUB_CACHE=${MOUNT}/hf_hub`, "a HF cache root sets HF_HUB_CACHE instead of cd");
});

test("snippetEnvPairs: HF_HUB_CACHE points at the cache root, also from inside a repo folder", () => {
  const pairs = snippetEnvPairs({ ...CTX, subpath: "hf_hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots", entries: [] });
  assert.deepEqual(pairs.at(-1), ["HF_HUB_CACHE", `${MOUNT}/hf_hub`]);
  assert.deepEqual(
    pairs.slice(0, 2).map(([k]) => k),
    ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"],
    "HF flags first"
  );
  assert.equal(snippetEnvPairs(CTX).some(([k]) => k === "HF_HUB_CACHE"), false);
  // An older Hub without envHints: flags derived from hfOffline + the mount path.
  assert.deepEqual(snippetEnvPairs({ ...CTX, envHints: {}, hfOffline: false }), [
    ["HF_HUB_OFFLINE", "0"],
    ["TRANSFORMERS_OFFLINE", "0"],
    ["REXP_ZONE_SHARED_DIR", MOUNT],
  ]);
});

test("slurm snippet: sbatch with --export, --partition only for zone-* ids", () => {
  const s = snippetFor("slurm", { ...CTX, subpath: "models/dlm" });
  assert.equal(
    s,
    ["sbatch", "--partition=zone-a", `--export=ALL,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,REXP_ZONE_SHARED_DIR=${MOUNT}`, `job.sh ${MOUNT}/models/dlm`].join(CONT)
  );
  for (const zone of ["cloud", "gpu-pool", "zone_a"]) {
    assert.equal(snippetFor("slurm", { ...CTX, zone }).includes("--partition"), false, zone);
  }
});

test("enroot snippet: srun with the Zone mounted read-only and the folder as argument", () => {
  const s = snippetFor("enroot", { ...CTX, subpath: "models" });
  const lines = s.split(CONT);
  assert.equal(lines[0], "srun");
  assert.ok(lines.includes("--partition=zone-a"));
  assert.ok(lines.includes('--container-image="$IMAGE"'));
  assert.ok(lines.includes(`--container-mounts=${MOUNT}:${MOUNT}:ro`), "the whole mount, read-only");
  assert.equal(lines.at(-1), `bash job.sh ${MOUNT}/models`);
});

test("python snippet: env set before any HF import; snapshot_download inside a repo folder", () => {
  const plain = snippetFor("python", { ...CTX, subpath: "models/dlm" });
  assert.ok(plain.startsWith(`import os${NL}${NL}os.environ["HF_HUB_OFFLINE"] = "1"`));
  assert.ok(plain.endsWith(`ZONE_DIR = Path("${MOUNT}/models/dlm")`));
  assert.equal(plain.includes("snapshot_download"), false);

  const repo = snippetFor("python", { ...CTX, subpath: "hf_hub/models--Qwen--Qwen2.5-7B-Instruct", entries: [{ name: "snapshots", kind: "dir" }] });
  const lines = repo.split(NL);
  const envAt = lines.indexOf('os.environ["HF_HUB_OFFLINE"] = "1"');
  const importAt = lines.indexOf("from huggingface_hub import snapshot_download");
  assert.ok(envAt >= 0 && importAt > envAt, "offline flags precede the huggingface_hub import");
  assert.ok(lines.includes(`os.environ["HF_HUB_CACHE"] = "${MOUNT}/hf_hub"`));
  assert.ok(lines.includes('    "Qwen/Qwen2.5-7B-Instruct",'));
  assert.ok(lines.includes('    repo_type="model",'));
  assert.ok(lines.includes(`    cache_dir="${MOUNT}/hf_hub",`));
  assert.ok(lines.includes("    local_files_only=True,"));

  const ds = snippetFor("python", { ...CTX, subpath: "hf_hub/datasets--openai--gsm8k", entries: [] });
  assert.ok(ds.includes('repo_type="dataset",'));
});

// ── Admin config ─────────────────────────────────────────────────────────────

test("zoneEditBlock: admins only, and only ids the Hub's PUT accepts", () => {
  assert.equal(zoneEditBlock("zone-a", null), "只有管理员可以修改共享存储配置");
  assert.equal(zoneEditBlock("zone-a", { role: "viewer" }), "只有管理员可以修改共享存储配置");
  assert.equal(zoneEditBlock("zone-a", { role: "writer" }), "只有管理员可以修改共享存储配置");
  assert.equal(zoneEditBlock("zone-a", { role: "admin" }), null);
  assert.equal(zoneEditBlock("lab_01", { role: "admin" }), null);
  for (const id of ["all", "Zone-A", "zone.a", "-zone", "z".repeat(33)]) {
    assert.match(zoneEditBlock(id, { role: "admin" }), /不支持在线编辑/, id);
  }
});

test("configFormOf: from the stored config, falling back to the probed mount path", () => {
  assert.deepEqual(configFormOf({ mountPath: MOUNT, config: null }), { mountPath: MOUNT, probeNode: "", note: "" });
  assert.deepEqual(
    configFormOf({ mountPath: MOUNT, config: { mountPath: "/data/models", probeNode: "node-a1", note: "Qwen 权重", custom: true } }),
    { mountPath: "/data/models", probeNode: "node-a1", note: "Qwen 权重" }
  );
});

test("normalizeMountPath: duplicate slashes, dot segments and trailing slash dropped", () => {
  assert.equal(normalizeMountPath("  //mnt//zone-shared/./models/  "), "/mnt/zone-shared/models");
  assert.equal(normalizeMountPath("/"), "/");
  assert.equal(normalizeMountPath("//"), "/");
});

test("validateZoneConfig: the Hub's PUT rules for mount path, probe node and note", () => {
  const ok = { mountPath: MOUNT, probeNode: "", note: "" };
  assert.deepEqual(validateZoneConfig(ok), {});
  for (const good of ["/data/models", "/srv/shared/hf", "/tmp/rexp-ui-zone", "/libx/data", "/opt/models", "/home/shared", "/variant/x", "/mnt/zone-shared/"]) {
    assert.deepEqual(validateZoneConfig({ ...ok, mountPath: good }), {}, good);
  }
  const mountErr = (mountPath) => validateZoneConfig({ ...ok, mountPath }).mountPath;
  assert.equal(mountErr(""), "请输入挂载路径");
  assert.equal(mountErr("   "), "请输入挂载路径");
  assert.equal(mountErr("mnt/zone"), "必须是以 / 开头的绝对 POSIX 路径");
  assert.equal(mountErr("C:" + BS + "data"), "必须是以 / 开头的绝对 POSIX 路径");
  assert.equal(mountErr("/mnt/../etc"), "挂载路径不能含 ..");
  assert.equal(mountErr("/"), "挂载路径不能是根目录 /");
  assert.equal(mountErr("//"), "挂载路径不能是根目录 /");
  assert.equal(mountErr("/etc"), "挂载路径不能位于系统目录 /etc 下");
  assert.equal(mountErr("/etc/zone"), "挂载路径不能位于系统目录 /etc 下");
  assert.equal(mountErr("/proc/1"), "挂载路径不能位于系统目录 /proc 下");
  // Same lists as the Hub: all of /usr, /var and /run; /home only as itself.
  assert.equal(mountErr("/usr/lib64/x"), "挂载路径不能位于系统目录 /usr 下");
  assert.equal(mountErr("/usr/local/share/models"), "挂载路径不能位于系统目录 /usr 下");
  assert.equal(mountErr("/var/lib/models"), "挂载路径不能位于系统目录 /var 下");
  assert.equal(mountErr("/run/shared"), "挂载路径不能位于系统目录 /run 下");
  assert.equal(mountErr("/home"), "挂载路径不能是 /home 本身，可以用它的子目录");
  assert.equal(mountErr("/home/"), "挂载路径不能是 /home 本身，可以用它的子目录");
  assert.equal(mountErr("/srv/data/.ssh"), "挂载路径不能指向 .ssh");
  assert.equal(mountErr("/mnt/a" + String.fromCharCode(0x202e) + "b"), "挂载路径含控制字符");
  assert.equal(MOUNT_PATH_MAX, 512);
  assert.equal(mountErr("/" + "a".repeat(MOUNT_PATH_MAX)), `挂载路径不超过 ${MOUNT_PATH_MAX} 个字符`);

  const probeErr = (probeNode) => validateZoneConfig({ ...ok, probeNode }).probeNode;
  for (const good of ["node-a1", "node_main", "gpu01.lab", "A1"]) assert.equal(probeErr(good), undefined, good);
  for (const bad of ["bad node", "a..b", "-node", ".node", "n".repeat(81), "node/1"]) assert.equal(probeErr(bad), "节点标识无效", bad);

  const noteErr = (note) => validateZoneConfig({ ...ok, note }).note;
  assert.equal(NOTE_MAX, 200);
  assert.equal(noteErr("Qwen 权重，维护：平台组"), undefined);
  assert.equal(noteErr("n".repeat(NOTE_MAX)), undefined);
  assert.equal(noteErr("n".repeat(NOTE_MAX + 1)), `备注不超过 ${NOTE_MAX} 个字符`);
  assert.equal(noteErr("bell" + String.fromCharCode(7)), "备注含控制字符");
  // The Hub applies Python str.isprintable(): only the ASCII space is an allowed separator.
  for (const code of [0x3000, 0xa0, 0x200b, 0x2028]) {
    assert.equal(noteErr("权重" + String.fromCharCode(code) + "目录"), "备注不能含全角空格、零宽字符等不可打印字符", `U+${code.toString(16)}`);
  }
  assert.equal(noteErr(" 首尾空格会被去掉 "), undefined);
});

test("buildZoneConfigPayload / configChanged: normalised payload, no-op edits are not changes", () => {
  assert.deepEqual(buildZoneConfigPayload({ mountPath: " /data//models/ ", probeNode: " ", note: "  hf 权重  " }), {
    mountPath: "/data/models",
    probeNode: null,
    note: "hf 权重",
  });
  assert.deepEqual(buildZoneConfigPayload({ mountPath: "/data/models", probeNode: "node-a1", note: "" }).probeNode, "node-a1");

  const entry = { mountPath: MOUNT, config: { mountPath: MOUNT, probeNode: null, note: "", custom: false } };
  assert.equal(configChanged({ mountPath: `${MOUNT}/`, probeNode: "", note: "  " }, entry), false);
  assert.equal(configChanged({ mountPath: "/data/models", probeNode: "", note: "" }, entry), true);
  assert.equal(configChanged({ mountPath: MOUNT, probeNode: "node-a1", note: "" }, entry), true);
  assert.equal(configChanged({ mountPath: MOUNT, probeNode: "", note: "新备注" }, entry), true);
  assert.equal(configChanged({ mountPath: MOUNT, probeNode: "", note: "" }, { mountPath: MOUNT, config: null }), false, "older Hub without config");
});

test("undoPlan: re-store a previous override, or drop the new one", () => {
  assert.deepEqual(undoPlan(null), { kind: "reset" });
  assert.deepEqual(undoPlan(undefined), { kind: "reset" });
  assert.deepEqual(undoPlan({ mountPath: MOUNT, probeNode: null, note: "", custom: false }), { kind: "reset" });
  assert.deepEqual(undoPlan({ mountPath: "/data/models", probeNode: "node-a1", note: "旧备注", custom: true }), {
    kind: "put",
    payload: { mountPath: "/data/models", probeNode: "node-a1", note: "旧备注" },
  });
});

// ── Errors + routing ─────────────────────────────────────────────────────────

test("storageErrorText: Hub codes get a Chinese head, the Hub message is kept", () => {
  assert.equal(storageErrorText(new ApiError("Admin role required", 403, "FORBIDDEN")), "需要管理员权限：Admin role required");
  assert.equal(
    storageErrorText(new ApiError("subpath contains forbidden segment '..'", 400, "INVALID_SUBPATH")),
    "路径无效：subpath contains forbidden segment '..'"
  );
  assert.equal(storageErrorText(new ApiError("Zone not found: zone-x", 404, "ZONE_NOT_FOUND")), "Zone 不存在：Zone not found: zone-x");
  assert.equal(storageErrorText({ code: "FORBIDDEN" }), "需要管理员权限");
  assert.equal(storageErrorText(new ApiError("挂载路径无效", 400, "INVALID_MOUNT_PATH")), "挂载路径无效", "no doubled head");
  assert.equal(storageErrorText(new ApiError("boom", 500, "SOMETHING_NEW")), "boom");
  assert.equal(storageErrorText(new Error("network down")), "network down");
  assert.equal(storageErrorText("plain text"), "plain text");
  assert.equal(storageErrorText(null), "请求失败");
});

test("zoneFromHash / storageHash: #/storage/<zone> deep links, anything odd ignored", () => {
  assert.equal(zoneFromHash("#/storage/zone-b"), "zone-b");
  assert.equal(zoneFromHash("#storage/zone-b"), "zone-b");
  assert.equal(zoneFromHash("#/storage/zone-a?tab=x"), "zone-a");
  assert.equal(zoneFromHash("#/storage/zone%2Db"), "zone-b");
  for (const not of ["", "#/storage", "#/storage/", "#/jobs/zone-a", "#/storage/..", "#/storage/%E0%A4%A", "#/storage/-x", "#/storage/a%20b"]) {
    assert.equal(zoneFromHash(not), null, JSON.stringify(not));
  }
  assert.equal(storageHash(), "#/storage");
  assert.equal(storageHash(null), "#/storage");
  assert.equal(storageHash("zone-b"), "#/storage/zone-b");
  assert.equal(zoneFromHash(storageHash("lab_01.x")), "lab_01.x", "round trip");
});

// ── zone-storage-model additions used by the page ────────────────────────────

test("normalizeZoneStorage: diskUsage, config, subpath and filter read tolerantly", () => {
  const res = normalizeZoneStorage(
    report(
      zonePayload({
        subpath: "/models/dlm/",
        diskUsage: { totalBytes: 1000, usedBytes: 600 },
        config: { mountPath: "", probeNode: "", note: "  shared models  ", custom: "yes" },
      }),
      { zone: "zone-a", subpath: "models/dlm" }
    )
  );
  const z = res.zone;
  assert.equal(z.subpath, "models/dlm", "slashes trimmed");
  assert.deepEqual(z.diskUsage, { totalBytes: 1000, usedBytes: 600, availBytes: 400 }, "avail derived when missing");
  assert.deepEqual(z.config, { mountPath: MOUNT, probeNode: null, note: "shared models", custom: false }, "custom only when true");
  assert.deepEqual(res.filter, { zone: "zone-a", subpath: "models/dlm" });

  const bare = normalizeZoneStorage({ zones: [zonePayload({ diskUsage: { totalBytes: 0, usedBytes: 0, availBytes: 0 }, config: undefined, subpath: undefined })] });
  assert.equal(bare.zones[0].diskUsage, null);
  assert.equal(bare.zones[0].config, null, "older Hub: no config");
  assert.equal(bare.zones[0].subpath, "");
  assert.equal(bare.filter, undefined);
});

test("zoneHealthMeta: no_probe_node is a warning with its fix; offlineEnvPairs keeps HF flags first", () => {
  const meta = zoneHealthMeta("no_probe_node");
  assert.equal(meta.label, "无探测节点");
  assert.equal(meta.tone, "warn");
  assert.match(meta.title, /共享存储页/);
  assert.deepEqual(
    offlineEnvPairs({ envHints: { REXP_ZONE_SHARED_DIR: MOUNT, TRANSFORMERS_OFFLINE: "1", HF_HUB_OFFLINE: "1", "bad key": "x" }, mountPath: MOUNT, hfOffline: true }),
    [
      ["HF_HUB_OFFLINE", "1"],
      ["TRANSFORMERS_OFFLINE", "1"],
      ["REXP_ZONE_SHARED_DIR", MOUNT],
    ]
  );
});

// ── API client ───────────────────────────────────────────────────────────────

test("api exposes the storage methods", () => {
  assert.equal(api.browseZoneStorage, browseZoneStorage);
  assert.equal(api.updateZoneStorage, updateZoneStorageConfig);
  assert.equal(api.resetZoneStorage, resetZoneStorageConfig);
  assert.equal(api.refreshZoneStorageProbe, refreshZoneStorageProbe);
});

test("browseZoneStorage: GET ?zone=&subpath=&refresh=1 and the single Zone back", async () => {
  const sub = zonePayload({ subpath: "models/dlm", entries: [{ name: "checkpoints", kind: "dir" }, { name: "config.json", kind: "file" }], entryCount: 2 });
  mockFetch(200, report(sub, { zone: "zone-a", subpath: "models/dlm" }));
  const entry = await browseZoneStorage("zone-a", "models/dlm", { refresh: true });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, `${ROUTE}?zone=zone-a&subpath=models%2Fdlm&refresh=1`);
  assert.equal(calls[0].init.method, undefined, "a plain GET");
  assert.equal(calls[0].init.credentials, "include");
  assert.equal(entry.zone, "zone-a");
  assert.equal(entry.subpath, "models/dlm");
  assert.deepEqual(
    entry.entries.map((e) => e.name),
    ["checkpoints", "config.json"]
  );
  assert.equal(browseState(entry), "ready");
});

test("browseZoneStorage: root without subpath / refresh; outer slashes trimmed", async () => {
  mockFetch(200, report(zonePayload()));
  await browseZoneStorage("zone-a");
  assert.equal(calls[0].url, `${ROUTE}?zone=zone-a`);
  mockFetch(200, report(zonePayload({ subpath: "models" })));
  await browseZoneStorage("zone-a", "/models/");
  assert.equal(calls[0].url, `${ROUTE}?zone=zone-a&subpath=models`);
});

test("browseZoneStorage: a missing folder is a normal answer that reads as 'missing'", async () => {
  mockFetch(
    200,
    report(
      zonePayload({ subpath: "models/nope", health: "error", exists: false, entries: [], entryCount: 0, error: "Subpath not found or not a directory: models/nope" }),
      { zone: "zone-a", subpath: "models/nope" }
    )
  );
  const entry = await browseZoneStorage("zone-a", "models/nope");
  assert.equal(browseState(entry), "missing");
});

test("browseZoneStorage: Hub refusals keep status + code; ZONE_NOT_FOUND is not swallowed", async () => {
  mockFetch(400, hubError("subpath contains forbidden segment '..'", "INVALID_SUBPATH"));
  const bad = await rejects(browseZoneStorage("zone-a", "models/x"));
  assert.ok(bad instanceof ApiError);
  assert.equal(bad.status, 400);
  assert.equal(bad.code, "INVALID_SUBPATH");
  assert.match(storageErrorText(bad), /^路径无效：/);

  mockFetch(404, hubError("Zone not found: zone-x", "ZONE_NOT_FOUND"));
  const gone = await rejects(browseZoneStorage("zone-x", "models"));
  assert.equal(gone.code, "ZONE_NOT_FOUND");
});

test("browseZoneStorage: falls back to zones[], rejects NO_ZONE when the Zone is absent", async () => {
  mockFetch(200, { zones: [zonePayload({ zone: "zone-b", label: "zone-b" })], defaultMountPath: MOUNT });
  const entry = await browseZoneStorage("zone-b");
  assert.equal(entry.zone, "zone-b");

  mockFetch(200, { zones: [], defaultMountPath: MOUNT });
  const err = await rejects(browseZoneStorage("zone-a"));
  assert.ok(err instanceof ApiError);
  assert.equal(err.code, "NO_ZONE");
  assert.equal(err.status, 200);
});

test("updateZoneStorageConfig: PUT the full body, answer the fresh root listing + persisted", async () => {
  const fresh = zonePayload({
    mountPath: "/data/models",
    health: "directory_only",
    mounted: false,
    config: { mountPath: "/data/models", probeNode: null, note: "权重", custom: true },
    envHints: { ...HINTS, REXP_ZONE_SHARED_DIR: "/data/models" },
  });
  mockFetch(200, { ok: true, zone: fresh, persisted: true });
  const res = await updateZoneStorageConfig("zone-a", { mountPath: "/data/models", note: "权重" });
  assert.equal(calls[0].url, `${ROUTE}/zone-a`);
  assert.equal(calls[0].init.method, "PUT");
  assert.equal(calls[0].init.headers["Content-Type"], "application/json");
  assert.deepEqual(bodyOf(), { mountPath: "/data/models", probeNode: null, note: "权重" }, "probeNode null = automatic");
  assert.equal(res.persisted, true);
  assert.equal(res.zone.mountPath, "/data/models");
  assert.equal(res.zone.config.custom, true);
  assert.equal(res.zone.health, "directory_only");

  mockFetch(200, { ok: true, zone: fresh, persisted: false });
  const notSaved = await updateZoneStorageConfig("zone-a", { mountPath: "/data/models", probeNode: "node-a1", note: "" });
  assert.equal(notSaved.persisted, false, "in effect until the Hub restarts");
  assert.equal(bodyOf().probeNode, "node-a1");

  mockFetch(200, { ok: true, zone: fresh, persisted: true });
  await updateZoneStorageConfig("lab zone", { mountPath: "/data/models" });
  assert.equal(calls[0].url, `${ROUTE}/lab%20zone`, "zone id URL-encoded");
});

test("updateZoneStorageConfig: refusals keep their codes; ok:false is a failure", async () => {
  mockFetch(403, hubError("Admin role required", "FORBIDDEN"));
  const forbidden = await rejects(updateZoneStorageConfig("zone-a", { mountPath: "/data/models" }));
  assert.equal(forbidden.status, 403);
  assert.equal(forbidden.code, "FORBIDDEN");
  assert.equal(storageErrorText(forbidden), "需要管理员权限：Admin role required");

  mockFetch(400, hubError("mountPath must not be under /etc", "INVALID_MOUNT_PATH"));
  const invalid = await rejects(updateZoneStorageConfig("zone-a", { mountPath: "/etc/x" }));
  assert.equal(invalid.code, "INVALID_MOUNT_PATH");

  mockFetch(200, { ok: false, message: "config locked" });
  const notOk = await rejects(updateZoneStorageConfig("zone-a", { mountPath: "/data/models" }));
  assert.ok(notOk instanceof ApiError);
  assert.equal(notOk.message, "config locked");

  mockFetch(200, { ok: true, persisted: true });
  const noZone = await rejects(updateZoneStorageConfig("zone-a", { mountPath: "/data/models" }));
  assert.equal(noZone.code, "NO_ZONE", "an answer without the fresh Zone is not a success");
});

test("resetZoneStorageConfig: DELETE without a body; zone id + persisted back", async () => {
  mockFetch(200, { ok: true, reset: true, zone: "zone-a", persisted: true });
  const res = await resetZoneStorageConfig("zone-a");
  assert.equal(calls[0].url, `${ROUTE}/zone-a`);
  assert.equal(calls[0].init.method, "DELETE");
  assert.equal(calls[0].init.body, undefined);
  assert.deepEqual(res, { zone: "zone-a", persisted: true });

  mockFetch(200, { ok: true, reset: true, persisted: false });
  assert.deepEqual(await resetZoneStorageConfig("zone-b"), { zone: "zone-b", persisted: false });

  mockFetch(403, hubError("Admin role required", "FORBIDDEN"));
  assert.equal((await rejects(resetZoneStorageConfig("zone-a"))).code, "FORBIDDEN");
});

test("refreshZoneStorageProbe: POST …/:zone/refresh (or all), normalised report back", async () => {
  mockFetch(200, { ok: true, zones: [zonePayload()], zone: zonePayload(), checkedAt: 1_767_000_000_900 });
  const one = await refreshZoneStorageProbe("zone-a");
  assert.equal(calls[0].url, `${ROUTE}/zone-a/refresh`);
  assert.equal(calls[0].init.method, "POST");
  assert.equal(calls[0].init.body, undefined);
  assert.equal(one.zone.zone, "zone-a");
  assert.equal(one.zone.cached, false);
  assert.equal(one.checkedAt, 1_767_000_000_900);

  mockFetch(200, { ok: true, zones: [zonePayload(), zonePayload({ zone: "zone-b", label: "zone-b" })], checkedAt: 1 });
  const all = await refreshZoneStorageProbe("all");
  assert.equal(calls[0].url, `${ROUTE}/all/refresh`);
  assert.equal(all.zone, undefined);
  assert.equal(all.zones.length, 2);

  mockFetch(200, { ok: false, error: "probe busy" });
  assert.equal((await rejects(refreshZoneStorageProbe("zone-a"))).message, "probe busy");
});

// ── ui-design: never the U+00B7 middle dot ───────────────────────────────────

test("no U+00B7 middle dot in any storage label, message, snippet or source file", () => {
  const texts = [
    ...Object.values(KIND_LABEL),
    ...Object.values(HF_GROUP_LABEL),
    ...Object.values(SNIPPET_LABEL),
    ...["local", "ssh", "missing_node", "unprobed", ""].map(probeModeText),
    ...["healthy", "directory_only", "unmounted", "error", "no_probe_node"].flatMap((h) => {
      const m = zoneHealthMeta(h);
      return [m.label, m.title];
    }),
    zoneEditBlock("zone-a", null),
    zoneEditBlock("all", { role: "admin" }),
    ...["", "x", "/", "/home", "/etc/a", "/a/../b", "/srv/.ssh", "/" + "a".repeat(600)].map((mountPath) => validateZoneConfig({ mountPath, probeNode: "bad node", note: "n".repeat(300) })).flatMap(Object.values),
    validateZoneConfig({ mountPath: "/data", probeNode: "", note: "a" + String.fromCharCode(0x3000) + "b" }).note,
    ...["/a", "a//b", ".x", "a".repeat(2000), "a" + BS + "b"].map(subpathError),
    ...["INVALID_SUBPATH", "ZONE_NOT_FOUND", "INVALID_ZONE", "INVALID_MOUNT_PATH", "INVALID_PROBE_NODE", "INVALID_NOTE", "INVALID_BODY", "INVALID_PARAMETER", "FORBIDDEN", "UNAUTHORIZED", "NO_ZONE"].map((code) =>
      storageErrorText({ code })
    ),
    ...SNIPPET_KINDS.map((k) => snippetFor(k, { ...CTX, subpath: "hf_hub/models--Qwen--Qwen2.5-7B-Instruct" })),
    ...SNIPPET_KINDS.map((k) => snippetFor(k, { ...CTX, subpath: "models/dlm" })),
    ...breadcrumbs(MOUNT, "models/dlm").map((c) => c.label),
    formatBytes(null),
    formatBytes(3.6 * TiB),
  ];
  for (const t of texts) {
    assert.equal(typeof t, "string");
    assert.equal(t.includes(DOT), false, `middle dot in ${JSON.stringify(t)}`);
  }
  for (const rel of [
    "../src/plugins/storage/StoragePage.tsx",
    "../src/plugins/storage/storage-model.ts",
    "../src/plugins/storage/index.tsx",
    "../src/components/ZoneStorage.tsx",
  ]) {
    const src = readFileSync(new URL(rel, import.meta.url), "utf8");
    assert.equal(src.includes(DOT), false, `middle dot in ${rel}`);
  }
});
