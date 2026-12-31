import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { api, ApiError, deleteContainerImage, fetchJobsContainers, importContainerImage } from "../src/lib/api.ts";
import {
  advancedSummary,
  containerCompat,
  containerErrors,
  containerFlags,
  containerPayload,
  containerPool,
  containerSupportFromCaps,
  containerTitle,
  deriveSqshFilename,
  EMPTY_CONTAINER,
  hasAdvanced,
  imageError,
  importBody,
  importErrors,
  isForbiddenHostPath,
  jobContainer,
  mountError,
  normalizeContainers,
  normalizeImportResult,
  parseMounts,
  shortImageName,
  supportBadge,
} from "../src/plugins/jobs/container-model.ts";

const DOT = String.fromCharCode(0xb7);
const draft = (patch = {}) => ({ ...EMPTY_CONTAINER, ...patch });
const SUPPORT = { supported: ["node-flagship", "node-main", "node-mixed-a"], unsupported: ["node-win-b"], unknown: [] };

// ── Node support ─────────────────────────────────────────────────────────────

test("containerSupportFromCaps: null on a Hub without container support, sorted lists otherwise", () => {
  assert.equal(containerSupportFromCaps(null), null);
  assert.equal(containerSupportFromCaps({ nodes: [] }), null);
  assert.equal(containerSupportFromCaps({ nodes: [{ name: "a" }] }), null, "no node carries the key: an older Hub");
  const s = containerSupportFromCaps({
    nodes: [
      { name: "node-z", containerSupported: true },
      { name: "node-win", containerSupported: false },
      { name: "node-a", containerSupported: true },
      { name: "node-new", containerSupported: null },
      { name: "node-old" },
    ],
  });
  assert.deepEqual(s, { supported: ["node-a", "node-z"], unsupported: ["node-win"], unknown: ["node-new"] });
});

test("supportBadge: count of capable nodes, 未探测 before any probe, 未启用 without Enroot", () => {
  const ok = supportBadge(SUPPORT);
  assert.equal(ok.tone, "ok");
  assert.equal(ok.text, "3 节点可用");
  assert.match(ok.title, /不支持：node-win-b/);
  const unknown = supportBadge({ supported: [], unsupported: [], unknown: ["n1"] });
  assert.equal(unknown.tone, "unknown");
  assert.equal(unknown.text, "未探测");
  const off = supportBadge({ supported: [], unsupported: ["node-win-b"], unknown: [] });
  assert.equal(off.tone, "off");
  assert.equal(off.text, "未启用");
  for (const b of [ok, unknown, off]) assert.ok(!b.text.includes(DOT) && !b.title.includes(DOT), "no middle dot");
});

// ── Draft → submit fields ────────────────────────────────────────────────────

test("containerPayload: nothing without an image, only non-default fields with one", () => {
  assert.deepEqual(containerPayload(draft({ workdir: "/workspace", writable: true })), {}, "no image: no container field at all");
  assert.deepEqual(containerPayload(draft({ image: "   " })), {});
  assert.deepEqual(containerPayload(draft({ image: " nvcr.io/nvidia/pytorch:25.01-py3 " })), {
    containerImage: "nvcr.io/nvidia/pytorch:25.01-py3",
  });
  assert.deepEqual(
    containerPayload(
      draft({
        image: "/mnt/zone-shared/images/a.sqsh",
        workdir: " /workspace ",
        mounts: "/mnt/zone-shared:/data:ro\n\n /scratch:/scratch , /opt/x:/x:rw",
        writable: true,
        remapRoot: true,
        mountHome: false,
        name: " env1 ",
        save: "/mnt/zone-shared/images/env1.sqsh",
      })
    ),
    {
      containerImage: "/mnt/zone-shared/images/a.sqsh",
      containerMounts: ["/mnt/zone-shared:/data:ro", "/scratch:/scratch", "/opt/x:/x:rw"],
      containerWorkdir: "/workspace",
      containerWritable: true,
      containerRemapRoot: true,
      containerName: "env1",
      containerSave: "/mnt/zone-shared/images/env1.sqsh",
      containerMountHome: false,
    }
  );
});

test("parseMounts / hasAdvanced / advancedSummary", () => {
  assert.deepEqual(parseMounts(" /a:/b \n, /c:/d,,\n"), ["/a:/b", "/c:/d"]);
  assert.deepEqual(parseMounts(""), []);
  assert.equal(hasAdvanced(EMPTY_CONTAINER), false);
  assert.equal(hasAdvanced(draft({ mountHome: false })), true);
  assert.equal(hasAdvanced(draft({ image: "python:3.12-slim" })), false, "the image alone is not an advanced option");
  assert.equal(advancedSummary(EMPTY_CONTAINER), "默认");
  assert.equal(advancedSummary(draft({ workdir: "/workspace", mounts: "/a:/b\n/c:/d", writable: true })), "/workspace, 2 个挂载, 可写");
});

// ── Validation (mirrors the Hub) ─────────────────────────────────────────────

test("imageError: OCI URIs and absolute .sqsh paths pass, unsafe values are refused", () => {
  for (const ok of [
    "",
    "nvcr.io/nvidia/pytorch:25.01-py3",
    "python:3.12-slim",
    "docker://nvcr.io#nvidia/pytorch:25.01-py3",
    "enroot://x/y:1",
    "repo@sha256:abc123",
    "/mnt/zone-shared/images/a.sqsh",
  ]) {
    assert.equal(imageError(ok), null, ok);
  }
  const bad: Array<[string, RegExp]> = [
    ["ubuntu 22.04", /空白/],
    ["ubuntu;rm", /shell/],
    ["-v", /- 开头/],
    ["a/../b", /\.\./],
    ["/mnt/x/image.tar", /\.sqsh/],
    ["/etc/images/a.sqsh", /受保护/],
    ["/mnt/zone-shared/images/a.sqsh/", /不能以 \/ 结尾/],
    ["/mnt/zone-shared/images/a.sqsh//", /不能以 \/ 结尾/],
    ["/boot/a.sqsh", /受保护/],
    ["/var/lib/slurm/a.sqsh", /受保护/],
    ["a//b", /registry/],
    ["a/", /registry/],
    ["_bad", /registry/],
    ["/mnt/a:b.sqsh", /冒号/],
  ];
  for (const [v, re] of bad) assert.match(imageError(v) ?? "", re, v);
});

test("mountError: host:ctr[:ro|rw] with clean absolute paths, protected host paths refused", () => {
  assert.equal(mountError("/mnt/zone-shared:/data"), null);
  assert.equal(mountError("/mnt/zone-shared:/data:ro"), null);
  assert.equal(mountError("/scratch/u:/scratch:rw"), null);
  assert.match(mountError("/mnt/a") ?? "", /格式/);
  assert.match(mountError("/a:/b:ro:x") ?? "", /格式/);
  assert.match(mountError("relative:/data") ?? "", /绝对路径/);
  assert.match(mountError("/mnt/a:/") ?? "", /不能是 \//);
  assert.match(mountError("/mnt/a:/data:rx") ?? "", /ro 或 rw/);
  assert.match(mountError("/etc/slurm:/slurm") ?? "", /受保护/);
  assert.match(mountError("/home/u/.ssh:/k:ro") ?? "", /受保护/);
  assert.match(mountError("/var:/v") ?? "", /受保护/, "a parent of a protected root is refused too");
  assert.match(mountError("/run/munge:/run/munge:ro") ?? "", /受保护/, "the MUNGE socket never enters a container");
  assert.match(mountError("/var/lib/munge:/m") ?? "", /受保护/);
  assert.match(mountError("/a/../etc:/x") ?? "", /\.\./);
});

test("isForbiddenHostPath: system roots, their parents and any .ssh segment", () => {
  assert.equal(isForbiddenHostPath("/"), true);
  assert.equal(isForbiddenHostPath("/etc"), true);
  assert.equal(isForbiddenHostPath("/etc/"), true);
  assert.equal(isForbiddenHostPath("/run"), true, "parent of /run/rexp-preempt");
  assert.equal(isForbiddenHostPath("/root/.SSH/id"), true);
  assert.equal(isForbiddenHostPath("/etcetera"), false);
  assert.equal(isForbiddenHostPath("/mnt/zone-shared"), false);
});

test("isForbiddenHostPath: same roots as the Hub's _CONTAINER_FORBIDDEN_ROOTS (boot, MUNGE, Slurm state)", () => {
  for (const p of [
    "/boot",
    "/boot/efi",
    "/run/munge",
    "/run/munge/munge.socket.2",
    "/var/run/munge",
    "/var/lib/munge/munge.seed",
    "/var/lib/slurm",
    "/var/lib/slurm/slurmd/job00102",
    "/var/lib",
  ]) {
    assert.equal(isForbiddenHostPath(p), true, p);
  }
  for (const p of ["/bootstrap", "/var/lib/docker", "/run/user/1000", "/var/lib/slurm-backup"]) {
    assert.equal(isForbiddenHostPath(p), false, p);
  }
});

test("containerErrors: inline errors only once an image is set", () => {
  assert.deepEqual(containerErrors(draft({ workdir: "relative", name: "-x" })), {}, "no image: nothing is sent, nothing is checked");
  assert.deepEqual(
    containerErrors(
      draft({
        image: "python:3.12-slim",
        workdir: "/workspace",
        mounts: "/mnt/zone-shared:/data:ro",
        name: "env-1",
        save: "/mnt/zone-shared/images/env.sqsh",
      })
    ),
    {}
  );
  const e = containerErrors(draft({ image: "bad image", workdir: "work", mounts: "/ok:/ok\n/etc:/e", name: "-x", save: "/mnt/x/env.tar" }));
  assert.match(e.image ?? "", /空白/);
  assert.match(e.workdir ?? "", /绝对路径/);
  assert.match(e.mounts ?? "", /\/etc:\/e/);
  assert.match(e.name ?? "", /容器名/);
  assert.match(e.save ?? "", /\.sqsh/);
  const many = Array.from({ length: 33 }, (_, i) => `/d${i}:/c${i}`).join("\n");
  assert.match(containerErrors(draft({ image: "python:3.12-slim", mounts: many })).mounts ?? "", /32/);
  assert.match(containerErrors(draft({ image: "python:3.12-slim", save: "/proc/x.sqsh" })).save ?? "", /受保护/);
  assert.match(containerErrors(draft({ image: "python:3.12-slim", save: "/mnt/zone-shared/images/env.sqsh/" })).save ?? "", /不能以 \/ 结尾/);
  assert.match(containerErrors(draft({ image: "/mnt/zone-shared/images/a.sqsh/" })).image ?? "", /不能以 \/ 结尾/);
  for (const msg of Object.values(e)) assert.ok(!String(msg).includes(DOT), "no middle dot");
});

// ── Image names and the import form ──────────────────────────────────────────

test("shortImageName / deriveSqshFilename (same rule as the Hub's derive_sqsh_filename)", () => {
  assert.equal(shortImageName("nvcr.io/nvidia/pytorch:25.01-py3"), "pytorch:25.01-py3");
  assert.equal(shortImageName("docker://nvcr.io#nvidia/pytorch:25.01-py3"), "pytorch:25.01-py3");
  assert.equal(shortImageName("python:3.12-slim"), "python:3.12-slim");
  assert.equal(shortImageName("/mnt/zone-shared/images/vllm-openai-latest.sqsh"), "vllm-openai-latest.sqsh");
  assert.equal(shortImageName("  "), "");
  assert.equal(shortImageName(null), "");
  assert.equal(deriveSqshFilename("nvcr.io/nvidia/pytorch:25.01-py3"), "nvcr.io-nvidia-pytorch-25.01-py3.sqsh");
  assert.equal(deriveSqshFilename("docker://python:3.12-slim"), "python-3.12-slim.sqsh");
  assert.equal(deriveSqshFilename("vllm/vllm-openai:latest"), "vllm-vllm-openai-latest.sqsh");
  assert.equal(deriveSqshFilename("@@@"), "container-image.sqsh");
});

test("importErrors / importBody: an OCI image, an optional safe .sqsh name, only non-empty fields sent", () => {
  assert.deepEqual(importErrors("nvcr.io/nvidia/pytorch:25.01-py3", ""), {});
  assert.deepEqual(importErrors("nvcr.io/nvidia/pytorch:25.01-py3", "pytorch-custom"), {});
  assert.deepEqual(importErrors("nvcr.io/nvidia/pytorch:25.01-py3", "pytorch-custom.sqsh"), {});
  assert.match(importErrors("", "").image ?? "", /OCI/);
  assert.match(importErrors("/mnt/zone-shared/images/a.sqsh", "").image ?? "", /本地 \.sqsh/);
  assert.match(importErrors("bad image", "").image ?? "", /空白/);
  assert.match(importErrors("python:3.12-slim", "../x").name ?? "", /文件名/);
  assert.match(importErrors("python:3.12-slim", "-x").name ?? "", /文件名/);
  assert.deepEqual(importBody({ image: " python:3.12-slim ", name: " ", partition: "zone-a", node: "", targetDir: undefined }), {
    image: "python:3.12-slim",
    partition: "zone-a",
  });
});

// ── Compatibility with the picked node / candidates ─────────────────────────

test("containerCompat: pinned node must support it; otherwise unsupported candidates are dropped", () => {
  const pinnedBad = containerCompat(SUPPORT, "node-win-b", ["node-win-b"]);
  assert.equal(pinnedBad.tone, "crit");
  assert.match(pinnedBad.blocker ?? "", /node-win-b/);
  const pinnedOk = containerCompat(SUPPORT, "node-main", ["node-main"]);
  assert.equal(pinnedOk.tone, "ok");
  assert.equal(pinnedOk.blocker, null);
  const pinnedUnknown = containerCompat({ ...SUPPORT, unknown: ["node-new"] }, "node-new", ["node-new"]);
  assert.equal(pinnedUnknown.tone, "warn");
  assert.equal(pinnedUnknown.blocker, null);

  const free = containerCompat(SUPPORT, null, ["node-flagship", "node-main", "node-mixed-a", "node-win-b"]);
  assert.equal(free.blocker, null);
  assert.equal(free.tone, "ok");
  assert.deepEqual(free.autoExcluded, ["node-win-b"]);
  assert.equal(free.text, "3 台候选机器支持容器运行，提交时自动排除 node-win-b");

  const onlyWin = containerCompat(SUPPORT, null, ["node-win-b"]);
  assert.equal(onlyWin.tone, "crit");
  assert.ok(onlyWin.blocker, "every candidate unsupported: the Hub would refuse, so the panel does");
  const unknownPool = containerCompat({ supported: [], unsupported: [], unknown: ["n1"] }, null, ["n1"]);
  assert.equal(unknownPool.tone, "warn");
  assert.equal(unknownPool.blocker, null);
  assert.equal(unknownPool.text, "候选机器尚未探测容器运行时，提交时由 Hub 校验");
  // No capable candidate yet, some unprobed, some known-unsupported: the dropped ones are still named.
  const unknownAndWin = containerCompat({ supported: [], unsupported: ["node-win-b"], unknown: ["n1"] }, null, ["n1", "node-win-b"]);
  assert.equal(unknownAndWin.tone, "warn");
  assert.equal(unknownAndWin.blocker, null);
  assert.deepEqual(unknownAndWin.autoExcluded, ["node-win-b"]);
  assert.equal(unknownAndWin.text, "候选机器尚未探测容器运行时，由 Hub 校验，提交时自动排除 node-win-b");
  for (const c of [pinnedBad, pinnedOk, pinnedUnknown, free, onlyWin, unknownPool, unknownAndWin]) {
    assert.ok(!c.text.includes(DOT) && !(c.blocker ?? "").includes(DOT), "no middle dot");
  }
});

test("containerPool: the launch summary counts only candidates a container job can land on", () => {
  const hits = [{ name: "node-win-b", available: 4 }, { name: "node-main", available: 2 }, { name: "node-flagship", available: 1 }];
  const free = containerCompat(SUPPORT, null, hits.map((c) => c.name));
  const pool = containerPool(hits, free);
  assert.deepEqual(pool.map((c) => c.name), ["node-main", "node-flagship"], "the unsupported top hit is dropped, order kept");
  assert.equal(pool[0].name, "node-main", "空闲最多 is the best capable machine");
  assert.deepEqual(containerPool(hits, null), hits, "no image: the picker's own result");
  assert.notEqual(containerPool(hits, null), hits, "always a new array (the caller memoises)");
  assert.deepEqual(containerPool(hits, containerCompat(SUPPORT, "node-main", ["node-main"])), hits, "a pin auto-excludes nothing");
  assert.deepEqual(containerPool([{ name: "node-win-b" }], containerCompat(SUPPORT, null, ["node-win-b"])), [], "all unsupported: nothing left to start on");
});

test("containerCompat: local .sqsh imageNodes scopes per-node availability for pinned and multi-candidate pools", () => {
  const support = { supported: ["kss", "v100", "edge-88"], unsupported: ["win-box"], unknown: [] };
  const zoneANodes = ["kss", "v100"];

  // Pinned to an Enroot node in Zone B that lacks the Zone A .sqsh -> blocked
  const pinnedMissing = containerCompat(support, "edge-88", ["edge-88"], zoneANodes);
  assert.equal(pinnedMissing.tone, "crit");
  assert.match(pinnedMissing.blocker ?? "", /edge-88.*缺少该镜像/);
  assert.match(pinnedMissing.text, /缺少该镜像/);
  assert.match(pinnedMissing.text, /kss, v100/);

  // Pinned to a Zone A node that has the .sqsh -> ok
  const pinnedHas = containerCompat(support, "kss", ["kss"], zoneANodes);
  assert.equal(pinnedHas.tone, "ok");
  assert.equal(pinnedHas.blocker, null);

  // Unpinned across Zone A + Zone B -> edge-88 auto-excluded with missing-image reason
  const multi = containerCompat(support, null, ["kss", "v100", "edge-88"], zoneANodes);
  assert.equal(multi.tone, "ok");
  assert.equal(multi.blocker, null);
  assert.deepEqual(multi.autoExcluded, ["edge-88"]);
  assert.match(multi.text, /2 台候选机器/);
  assert.match(multi.text, /edge-88（缺少该镜像）/);
  assert.deepEqual(
    containerPool([{ name: "edge-88" }, { name: "kss" }, { name: "v100" }], multi).map((c) => c.name),
    ["kss", "v100"]
  );

  // Unpinned with both Enroot-unsupported and image-missing nodes -> both excluded and clearly explained
  const mixed = containerCompat(support, null, ["kss", "edge-88", "win-box"], zoneANodes);
  assert.equal(mixed.tone, "ok");
  assert.equal(mixed.blocker, null);
  assert.deepEqual(mixed.autoExcluded, ["edge-88", "win-box"]);
  assert.match(mixed.text, /win-box（不支持容器）/);
  assert.match(mixed.text, /edge-88（缺少该镜像）/);

  // Unpinned where every candidate lacks the .sqsh -> blocked
  const allMissing = containerCompat(support, null, ["edge-88"], zoneANodes);
  assert.equal(allMissing.tone, "crit");
  assert.match(allMissing.blocker ?? "", /缺少该镜像/);
  assert.deepEqual(allMissing.autoExcluded, ["edge-88"]);

  // Unpinned where candidates are a mix of unsupported and image-missing (none runnable) -> blocked
  const noneRunnable = containerCompat(support, null, ["edge-88", "win-box"], zoneANodes);
  assert.equal(noneRunnable.tone, "crit");
  assert.ok(noneRunnable.blocker);
  assert.deepEqual(noneRunnable.autoExcluded, ["edge-88", "win-box"]);

  // Null / empty imageNodes keeps unrestricted behavior
  const unrestricted = containerCompat(support, null, ["kss", "edge-88"], null);
  assert.deepEqual(unrestricted.autoExcluded, []);
  assert.equal(unrestricted.tone, "ok");

  for (const c of [pinnedMissing, pinnedHas, multi, mixed, allMissing, noneRunnable, unrestricted]) {
    assert.ok(!c.text.includes(DOT) && !(c.blocker ?? "").includes(DOT), "no middle dot");
  }
});

// ── Hub answers ──────────────────────────────────────────────────────────────

test("normalizeContainers: safe defaults, de-duplicated nodes / images / presets, junk dropped", () => {
  assert.deepEqual(normalizeContainers(null), {
    ok: true,
    available: false,
    engine: "enroot+pyxis",
    supportedNodes: [],
    unsupportedNodes: [],
    unknownNodes: [],
    imageDirs: [],
    localImages: [],
    presets: [],
  });
  const r = normalizeContainers({
    ok: true,
    supportedNodes: ["node-a", "node-a", 3, " node-b "],
    unsupportedNodes: ["node-win"],
    imageDirs: ["/mnt/zone-shared/images"],
    localImages: [
      { name: "a.sqsh", path: "/mnt/zone-shared/images/a.sqsh", sizeBytes: 6442450944, mtime: 1739500000, nodes: ["node-a"] },
      { path: "/mnt/zone-shared/images/a.sqsh", sizeBytes: 1 },
      { path: "/mnt/zone-shared/images/b.sqsh", sizeBytes: -5 },
      { name: "no-path" },
      "junk",
    ],
    presets: [
      { id: "p1", label: "PyTorch", image: "nvcr.io/nvidia/pytorch:25.01-py3", category: "training", tags: ["pytorch", 1] },
      { id: "dup", image: "nvcr.io/nvidia/pytorch:25.01-py3" },
      { label: "no image" },
    ],
  });
  assert.equal(r.available, true, "derived from supportedNodes when absent");
  assert.deepEqual(r.supportedNodes, ["node-a", "node-b"]);
  assert.deepEqual(r.imageDirs, ["/mnt/zone-shared/images"]);
  assert.deepEqual(r.localImages, [
    { name: "a.sqsh", path: "/mnt/zone-shared/images/a.sqsh", sizeBytes: 6442450944, mtime: 1739500000, nodes: ["node-a"] },
    { name: "b.sqsh", path: "/mnt/zone-shared/images/b.sqsh", sizeBytes: 0, mtime: 0 },
  ]);
  assert.deepEqual(r.presets, [{ id: "p1", label: "PyTorch", image: "nvcr.io/nvidia/pytorch:25.01-py3", category: "training", tags: ["pytorch"] }]);
});

test("normalizeImportResult: string job id, the asked image as fallback, a next action", () => {
  const res = normalizeImportResult(
    { ok: true, jobId: 205, node: "node-flagship", enrootUri: "docker://nvcr.io#nvidia/pytorch:25.01-py3", outputPath: "/mnt/zone-shared/images/p.sqsh", state: "running" },
    "nvcr.io/nvidia/pytorch:25.01-py3"
  );
  assert.equal(res.jobId, "205");
  assert.equal(res.image, "nvcr.io/nvidia/pytorch:25.01-py3");
  assert.equal(res.state, "running");
  assert.equal(res.nextAction, "GET /api/plugins/jobs/205/logs");
  const bare = normalizeImportResult(null, " x ");
  assert.equal(bare.image, "x");
  assert.equal(bare.state, "queued");
  assert.equal(bare.nextAction, "GET /api/plugins/jobs/list");
});

test("jobContainer / containerFlags / containerTitle: tolerant of partial answers", () => {
  assert.equal(jobContainer(null), null);
  assert.equal(jobContainer({}), null);
  assert.equal(jobContainer({ container: null }), null);
  assert.equal(jobContainer({ container: { image: "" } }), null);
  const c = jobContainer({
    container: {
      image: "nvcr.io/nvidia/pytorch:25.01-py3",
      mounts: ["/mnt/zone-shared:/mnt/zone-shared:ro"],
      workdir: "/workspace",
      writable: true,
      remapRoot: false,
      name: null,
      save: null,
      mountHome: true,
    },
  });
  assert.deepEqual(c, {
    image: "nvcr.io/nvidia/pytorch:25.01-py3",
    mounts: ["/mnt/zone-shared:/mnt/zone-shared:ro"],
    workdir: "/workspace",
    writable: true,
    remapRoot: false,
    name: null,
    save: null,
    mountHome: true,
  });
  assert.deepEqual(jobContainer({ container: { image: "python:3.12-slim" } }), {
    image: "python:3.12-slim",
    mounts: [],
    workdir: null,
    writable: false,
    remapRoot: false,
    name: null,
    save: null,
    mountHome: true,
  });
  assert.deepEqual(containerFlags(c), ["工作目录 /workspace", "可写层"]);
  assert.deepEqual(containerFlags({ ...c, writable: false, workdir: null, remapRoot: true, mountHome: false, name: "env", save: "/s/e.sqsh" }), [
    "root 映射",
    "不挂载 Home",
    "容器名 env",
    "退出保存 /s/e.sqsh",
  ]);
  const t = containerTitle(c);
  assert.match(t, /容器镜像 nvcr\.io\/nvidia\/pytorch:25\.01-py3/);
  assert.match(t, /挂载 \/mnt\/zone-shared:\/mnt\/zone-shared:ro/);
  assert.ok(!t.includes(DOT), "no middle dot");
});

// ── API client ───────────────────────────────────────────────────────────────

const realFetch = globalThis.fetch;
let calls = [];

/** Replace `fetch` with a stub answering `status` + JSON `body`, recording every call. */
function mockFetch(status, body) {
  calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  };
}

afterEach(() => {
  globalThis.fetch = realFetch;
  calls = [];
});

test("fetchJobsContainers: GET, ?refresh=1 only when asked, null on an older Hub", async () => {
  assert.equal(api.fetchJobsContainers, fetchJobsContainers);
  mockFetch(200, { ok: true, available: true, supportedNodes: ["node-a"], localImages: [], presets: [] });
  const r = await fetchJobsContainers();
  assert.equal(calls.length, 1);
  assert.ok(calls[0].url.endsWith("/api/plugins/jobs/containers"), calls[0].url);
  assert.equal(r?.available, true);
  assert.deepEqual(r?.supportedNodes, ["node-a"]);
  await fetchJobsContainers(true);
  assert.ok(calls[calls.length - 1].url.endsWith("/api/plugins/jobs/containers?refresh=1"), calls[calls.length - 1].url);

  mockFetch(404, { error: "not found" });
  assert.equal(await fetchJobsContainers(), null, "a Hub without the route: the catalog is simply absent");
  mockFetch(503, { error: "down", errorDetail: { code: "SCHEDULER_ERROR", message: "down" } });
  await assert.rejects(fetchJobsContainers(), (e) => e instanceof ApiError && e.status === 503);
});

test("importContainerImage: POSTs only the non-empty fields and keeps the Hub's error code", async () => {
  assert.equal(api.importContainerImage, importContainerImage);
  mockFetch(200, {
    ok: true,
    jobId: "205",
    node: "node-flagship",
    image: "nvcr.io/nvidia/pytorch:25.01-py3",
    enrootUri: "docker://nvcr.io#nvidia/pytorch:25.01-py3",
    outputPath: "/mnt/zone-shared/images/pytorch-custom.sqsh",
    state: "running",
    nextAction: "GET /api/plugins/jobs/205/logs",
  });
  const res = await importContainerImage({ image: " nvcr.io/nvidia/pytorch:25.01-py3 ", name: "pytorch-custom", partition: "" });
  assert.equal(calls[0].init.method, "POST");
  assert.ok(calls[0].url.endsWith("/api/plugins/jobs/containers/import"), calls[0].url);
  assert.deepEqual(JSON.parse(calls[0].init.body), { image: "nvcr.io/nvidia/pytorch:25.01-py3", name: "pytorch-custom" });
  assert.equal(res.jobId, "205");
  assert.equal(res.node, "node-flagship");
  assert.equal(res.outputPath, "/mnt/zone-shared/images/pytorch-custom.sqsh");

  mockFetch(400, {
    error: "Node 'node-win-b' does not support Enroot+Pyxis container import.",
    errorDetail: { code: "CONTAINER_UNSUPPORTED_ON_NODE", message: "unsupported" },
  });
  await assert.rejects(
    importContainerImage({ image: "ubuntu:22.04", node: "node-win-b" }),
    (e) => e instanceof ApiError && e.status === 400 && e.code === "CONTAINER_UNSUPPORTED_ON_NODE"
  );
  mockFetch(200, { ok: false, message: "refused" });
  await assert.rejects(importContainerImage({ image: "ubuntu:22.04" }), /refused/);
});

test("deleteContainerImage: DELETEs ?path=[&node=] and preserves Hub error codes", async () => {
  assert.equal(api.deleteContainerImage, deleteContainerImage);
  mockFetch(200, { ok: true, path: "/mnt/zone-shared/images/demo.sqsh", deleted: true });
  const res = await deleteContainerImage(" /mnt/zone-shared/images/demo.sqsh ");
  assert.equal(calls.length, 1);
  assert.equal(calls[0].init.method, "DELETE");
  assert.ok(
    calls[0].url.endsWith("/api/plugins/jobs/containers/images?path=%2Fmnt%2Fzone-shared%2Fimages%2Fdemo.sqsh"),
    calls[0].url
  );
  assert.deepEqual(res, { ok: true, path: "/mnt/zone-shared/images/demo.sqsh", deleted: true });

  mockFetch(200, { ok: true, path: "/mnt/zone-shared/images/demo.sqsh", deleted: true });
  await deleteContainerImage("/mnt/zone-shared/images/demo.sqsh", "   ");
  assert.ok(
    calls[0].url.endsWith("/api/plugins/jobs/containers/images?path=%2Fmnt%2Fzone-shared%2Fimages%2Fdemo.sqsh"),
    calls[0].url
  );

  mockFetch(200, { ok: true, path: "/mnt/zone-shared/images/demo.sqsh", deleted: true });
  await deleteContainerImage("/mnt/zone-shared/images/demo.sqsh", " node-gpu-01 ");
  assert.ok(
    calls[0].url.endsWith("/api/plugins/jobs/containers/images?path=%2Fmnt%2Fzone-shared%2Fimages%2Fdemo.sqsh&node=node-gpu-01"),
    calls[0].url
  );

  mockFetch(200, { ok: true, path: "/mnt/zone-shared/images/demo.sqsh", deleted: true });
  await deleteContainerImage("/mnt/zone-shared/images/demo.sqsh", "node/a b");
  assert.ok(
    calls[0].url.endsWith("/api/plugins/jobs/containers/images?path=%2Fmnt%2Fzone-shared%2Fimages%2Fdemo.sqsh&node=node%2Fa+b"),
    calls[0].url
  );

  await assert.rejects(
    deleteContainerImage("   "),
    (e) => e instanceof ApiError && e.status === 400 && e.code === "INVALID_IMAGE_PATH"
  );

  mockFetch(403, { error: "Admin required", errorDetail: { code: "FORBIDDEN", message: "Admin required" } });
  await assert.rejects(
    deleteContainerImage("/mnt/zone-shared/images/demo.sqsh"),
    (e) => e instanceof ApiError && e.status === 403 && e.code === "FORBIDDEN"
  );

  mockFetch(400, {
    error: "Refused outside imageDirs",
    errorDetail: { code: "FORBIDDEN_IMAGE_PATH", message: "Refused outside imageDirs" },
  });
  await assert.rejects(
    deleteContainerImage("/tmp/demo.sqsh"),
    (e) => e instanceof ApiError && e.status === 400 && e.code === "FORBIDDEN_IMAGE_PATH"
  );
});
