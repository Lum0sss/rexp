// Pure model of Enroot + Pyxis container execution on the Jobs page: node support from the Slurm
// capabilities, the launch form draft and its submit fields, client-side validation that mirrors
// the Hub (rexp/hub/plugins/schedulers/slurm.py `validate_container_*`), compatibility of the
// image with the picked node / candidates, the `/containers` catalog and a job's container block.
// No React / DOM / fetch: unit-tested under web/test/container.test.ts.

import type {
  ContainerImageItem,
  ContainerPresetItem,
  ImportContainerRequest,
  ImportContainerResponse,
  JobContainerSpec,
  JobsContainersResponse,
  SlurmCapNode,
  SubmitJobPayload,
} from "../../types";

/** Same bounds as the Hub (`_CONTAINER_MAX_LEN`, `_CONTAINER_MAX_MOUNTS`). */
export const CONTAINER_MAX_LEN = 512;
export const CONTAINER_MAX_MOUNTS = 32;

// ── Node support ─────────────────────────────────────────────────────────────

/** Slurm node names by container capability (each list sorted). */
export interface ContainerSupport {
  supported: string[];
  unsupported: string[];
  /** Not probed yet (`containerSupported: null`): the Hub decides at submit time. */
  unknown: string[];
}

/**
 * Container support from `/api/plugins/jobs/capabilities`. `null` when no node carries the
 * `containerSupported` key at all: that Hub predates container execution and would silently run
 * the command on the host, so the launch panel must not offer the section.
 */
export function containerSupportFromCaps(
  caps: { nodes?: ReadonlyArray<Pick<SlurmCapNode, "name" | "containerSupported">> | null } | null | undefined
): ContainerSupport | null {
  const raw: unknown = caps?.nodes;
  const nodes = (Array.isArray(raw) ? raw : []) as ReadonlyArray<Pick<SlurmCapNode, "name" | "containerSupported">>;
  const known = nodes.filter((n) => Boolean(n) && typeof n === "object" && "containerSupported" in n && typeof n.name === "string" && n.name !== "");
  if (known.length === 0) return null;
  const out: ContainerSupport = { supported: [], unsupported: [], unknown: [] };
  for (const n of known) {
    if (n.containerSupported === true) out.supported.push(n.name);
    else if (n.containerSupported === false) out.unsupported.push(n.name);
    else out.unknown.push(n.name);
  }
  out.supported.sort();
  out.unsupported.sort();
  out.unknown.sort();
  return out;
}

export type SupportTone = "ok" | "unknown" | "off";

/** Header badge of the launch panel's container section. */
export function supportBadge(s: ContainerSupport): { tone: SupportTone; text: string; title: string } {
  if (s.supported.length > 0) {
    return {
      tone: "ok",
      text: `${s.supported.length} 节点可用`,
      title: `Enroot + Pyxis 可用：${s.supported.join(", ")}${s.unsupported.length ? `；不支持：${s.unsupported.join(", ")}` : ""}`,
    };
  }
  if (s.unknown.length > 0) {
    return { tone: "unknown", text: "未探测", title: `尚未探测 Enroot + Pyxis：${s.unknown.join(", ")}；展开后可「重新探测」` };
  }
  return { tone: "off", text: "未启用", title: "没有节点安装 Enroot + Pyxis（spank_pyxis.so）" };
}

// ── Launch form draft ────────────────────────────────────────────────────────

export interface ContainerDraft {
  /** OCI image URI or absolute `.sqsh` path; empty = run on the host. */
  image: string;
  workdir: string;
  /** Raw textarea: one `host:ctr[:ro|rw]` per line (commas also split). */
  mounts: string;
  writable: boolean;
  remapRoot: boolean;
  /** Hub default true (Pyxis mounts the user's home). */
  mountHome: boolean;
  name: string;
  save: string;
}

export const EMPTY_CONTAINER: ContainerDraft = {
  image: "",
  workdir: "",
  mounts: "",
  writable: false,
  remapRoot: false,
  mountHome: true,
  name: "",
  save: "",
};

/** Mount entries of the textarea: split on new lines and commas (never valid inside one entry). */
export function parseMounts(text: string): string[] {
  return String(text ?? "")
    .split(/[\n,]/)
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Any advanced option away from its default (the 高级选项 fold opens itself when true). */
export function hasAdvanced(d: ContainerDraft): boolean {
  return Boolean(d.workdir.trim() || parseMounts(d.mounts).length || d.writable || d.remapRoot || !d.mountHome || d.name.trim() || d.save.trim());
}

/** One-line summary of the advanced options for the folded header ("默认" when untouched). */
export function advancedSummary(d: ContainerDraft): string {
  const parts: string[] = [];
  const wd = d.workdir.trim();
  if (wd) parts.push(wd);
  const n = parseMounts(d.mounts).length;
  if (n) parts.push(`${n} 个挂载`);
  if (d.writable) parts.push("可写");
  if (d.remapRoot) parts.push("root");
  if (!d.mountHome) parts.push("不挂 Home");
  if (d.name.trim()) parts.push(`名 ${d.name.trim()}`);
  if (d.save.trim()) parts.push("退出保存");
  return parts.length ? parts.join(", ") : "默认";
}

type ContainerFields = Pick<
  SubmitJobPayload,
  | "containerImage"
  | "containerMounts"
  | "containerWorkdir"
  | "containerWritable"
  | "containerRemapRoot"
  | "containerName"
  | "containerSave"
  | "containerMountHome"
>;

/**
 * Submit fields of the draft. No image = no container field at all (the Hub refuses container
 * options without an image); otherwise only non-empty / non-default values are sent.
 */
export function containerPayload(d: ContainerDraft): ContainerFields {
  const image = d.image.trim();
  if (!image) return {};
  const out: ContainerFields = { containerImage: image };
  const mounts = parseMounts(d.mounts);
  if (mounts.length) out.containerMounts = mounts;
  const wd = d.workdir.trim();
  if (wd) out.containerWorkdir = wd;
  if (d.writable) out.containerWritable = true;
  if (d.remapRoot) out.containerRemapRoot = true;
  const name = d.name.trim();
  if (name) out.containerName = name;
  const save = d.save.trim();
  if (save) out.containerSave = save;
  if (!d.mountHome) out.containerMountHome = false;
  return out;
}

// ── Validation (mirrors the Hub; the Hub still has the final word) ──────────

const SHELL_META = /[;|&$`()<>'"\\!*?{}[\]~]/;
const CONTROL_OR_SPACE = /[\s\u0000-\u001f\u007f]/;
const OCI_RE = /^(?:(?:docker|enroot):\/\/)?[A-Za-z0-9][A-Za-z0-9._:@#\/-]{0,511}$/;
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const SQSH_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.sqsh$/;
/** Same list as the Hub's `_CONTAINER_FORBIDDEN_ROOTS` (system, boot, MUNGE / Slurm state, rexp preempt, root keys). */
const FORBIDDEN_ROOTS = [
  "/etc",
  "/proc",
  "/sys",
  "/dev",
  "/boot",
  "/run/munge",
  "/var/run/munge",
  "/var/lib/munge",
  "/var/lib/slurm",
  "/var/spool/slurm",
  "/run/rexp-preempt",
  "/root/.ssh",
];

function unsafeChars(s: string): boolean {
  return CONTROL_OR_SPACE.test(s) || SHELL_META.test(s);
}

/** `/a//b/./c/` → `/a/b/c` (no `..` here: callers reject it first). */
function normPath(p: string): string {
  const parts = p.split("/").filter((x) => x && x !== ".");
  return `/${parts.join("/")}`;
}

/** Host paths a container may never mount or write (`is_forbidden_container_host_path`, minus Hub-only state dirs). */
export function isForbiddenHostPath(path: string): boolean {
  const norm = normPath(path);
  if (norm === "/") return true;
  if (norm.split("/").some((seg) => seg.toLowerCase() === ".ssh")) return true;
  return FORBIDDEN_ROOTS.some((root) => norm === root || norm.startsWith(`${root}/`) || root.startsWith(`${norm}/`));
}

/** Clean absolute POSIX path rules shared by workdir / mounts / save; null = fine. */
function pathError(raw: string, what: string): string | null {
  if (!raw || raw.length > CONTAINER_MAX_LEN) return `${what}不能为空，最长 ${CONTAINER_MAX_LEN} 个字符`;
  if (unsafeChars(raw)) return `${what}不能含空白或 shell 特殊字符`;
  if (raw.includes(",") || raw.includes(":")) return `${what}不能含逗号或冒号`;
  if (!raw.startsWith("/")) return `${what}须为绝对路径`;
  if (raw.split("/").includes("..")) return `${what}不能含 ..`;
  return null;
}

/** OCI image URI (`registry/repo:tag`, `docker://` / `enroot://`) or an absolute `.sqsh` path; null = fine. */
export function imageError(raw: string): string | null {
  const s = raw.trim();
  if (!s) return null;
  if (s.length > CONTAINER_MAX_LEN) return `镜像地址最长 ${CONTAINER_MAX_LEN} 个字符`;
  if (unsafeChars(s)) return "镜像地址不能含空白或 shell 特殊字符";
  if (s.startsWith("-")) return "镜像地址不能以 - 开头";
  if (s.includes("..")) return "镜像地址不能含 ..";
  if (s.startsWith("/")) {
    // The Hub refuses a trailing "/" before normalising (a directory, never a `.sqsh` file).
    if (s.endsWith("/")) return "本地镜像路径不能以 / 结尾";
    const pe = pathError(s, "本地镜像路径");
    if (pe) return pe;
    if (!normPath(s).endsWith(".sqsh")) return "本地镜像须为 .sqsh 文件";
    if (isForbiddenHostPath(s)) return "本地镜像位于受保护的系统目录";
    return null;
  }
  if (!OCI_RE.test(s)) return "OCI 镜像格式：registry/repo:tag";
  const body = s.replace(/^(?:docker|enroot):\/\//, "");
  if (!body || body.startsWith("/") || body.endsWith("/") || body.includes("//")) return "OCI 镜像格式：registry/repo:tag";
  return null;
}

/** One `host_src:ctr_dst[:ro|rw]` entry; null = fine. */
export function mountError(entry: string): string | null {
  const parts = entry.split(":");
  if (parts.length < 2 || parts.length > 3) return `挂载 ${entry} 格式应为 宿主机路径:容器路径[:ro|rw]`;
  const src = parts[0];
  const dst = parts[1];
  const mode = parts.length === 3 ? parts[2] : null;
  const se = pathError(src, "挂载源");
  if (se) return `挂载 ${entry}：${se}`;
  const de = pathError(dst, "容器路径");
  if (de) return `挂载 ${entry}：${de}`;
  if (normPath(dst) === "/") return `挂载 ${entry}：容器路径不能是 /`;
  if (mode !== null && mode !== "ro" && mode !== "rw") return `挂载 ${entry}：模式只能是 ro 或 rw`;
  if (isForbiddenHostPath(src)) return `挂载 ${entry}：宿主机路径受保护，不能挂载`;
  return null;
}

export type ContainerErrors = Partial<Record<"image" | "workdir" | "mounts" | "name" | "save", string>>;

/** Inline errors of the draft. Without an image nothing is sent, so nothing is checked. */
export function containerErrors(d: ContainerDraft): ContainerErrors {
  const e: ContainerErrors = {};
  if (!d.image.trim()) return e;
  const ie = imageError(d.image);
  if (ie) e.image = ie;
  const wd = d.workdir.trim();
  if (wd) {
    const we = pathError(wd, "容器工作目录");
    if (we) e.workdir = we;
  }
  const mounts = parseMounts(d.mounts);
  if (mounts.length > CONTAINER_MAX_MOUNTS) e.mounts = `最多 ${CONTAINER_MAX_MOUNTS} 条挂载`;
  else {
    for (const m of mounts) {
      const me = mountError(m);
      if (me) {
        e.mounts = me;
        break;
      }
    }
  }
  const name = d.name.trim();
  if (name && !NAME_RE.test(name)) e.name = "容器名：字母数字开头，只含 . _ -，最长 64";
  const save = d.save.trim();
  if (save) {
    const pe = save.endsWith("/") ? "保存路径不能以 / 结尾" : pathError(save, "保存路径");
    if (pe) e.save = pe;
    else if (!normPath(save).endsWith(".sqsh")) e.save = "保存路径须以 .sqsh 结尾";
    else if (isForbiddenHostPath(save)) e.save = "保存路径位于受保护的系统目录";
  }
  return e;
}

// ── Image names ──────────────────────────────────────────────────────────────

/** `nvcr.io/nvidia/pytorch:25.01-py3` → `pytorch:25.01-py3`; a `.sqsh` path → its file name. */
export function shortImageName(image: string | null | undefined): string {
  const s = String(image ?? "")
    .trim()
    .replace(/^(?:docker|enroot):\/\//, "")
    .replace(/#/g, "/");
  if (!s) return "";
  const segs = s.split("/").filter(Boolean);
  return segs[segs.length - 1] || s;
}

export function isLocalImage(image: string): boolean {
  return image.trim().startsWith("/");
}

/** The `.sqsh` name the Hub derives from an OCI image when none is given (`derive_sqsh_filename`). */
export function deriveSqshFilename(image: string): string {
  let base = String(image ?? "")
    .trim()
    .replace(/^(?:docker|enroot):\/\//, "");
  base = base.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[._-]+|[._-]+$/g, "");
  if (!base) base = "container-image";
  if (!/^[A-Za-z0-9]/.test(base)) base = `img-${base}`;
  const stem = base.slice(0, 115).replace(/[._-]+$/, "") || "container-image";
  return `${stem}.sqsh`;
}

/** Import form: an OCI image (never a local path) and an optional `.sqsh` file name; null = fine. */
export function importErrors(image: string, name: string): { image?: string; name?: string } {
  const out: { image?: string; name?: string } = {};
  const img = image.trim();
  if (!img) out.image = "请填写要导入的 OCI 镜像";
  else if (isLocalImage(img)) out.image = "导入需要 OCI 镜像地址，本地 .sqsh 可直接使用";
  else {
    const ie = imageError(img);
    if (ie) out.image = ie;
  }
  const n = name.trim();
  if (n) {
    const full = n.endsWith(".sqsh") ? n : `${n}.sqsh`;
    if (!SQSH_NAME_RE.test(full) || full.includes("..")) out.name = "文件名：字母数字开头，只含 . _ -";
  }
  return out;
}

/** Request body of an import: only the non-empty fields. */
export function importBody(req: ImportContainerRequest): ImportContainerRequest {
  const out: ImportContainerRequest = { image: req.image.trim() };
  const name = req.name?.trim();
  if (name) out.name = name;
  const dir = req.targetDir?.trim();
  if (dir) out.targetDir = dir;
  const node = req.node?.trim();
  if (node) out.node = node;
  const part = req.partition?.trim();
  if (part) out.partition = part;
  return out;
}

// ── Compatibility of the image with the picked node / candidates ────────────

export interface ContainerCompat {
  tone: "ok" | "warn" | "crit";
  text: string;
  /** Submit is refused while set (the Hub would answer `CONTAINER_UNSUPPORTED_ON_NODE`). */
  blocker: string | null;
  /** Candidates the Hub drops from a container job (it adds them to `--exclude`). */
  autoExcluded: string[];
}

/**
 * Where a container job can land. A pinned node must support Enroot + Pyxis (and have the local
 * `.sqsh` when `imageNodes` scopes it to a subset of nodes); without a pin unsupported nodes and
 * nodes missing the selected `.sqsh` are auto-excluded, refusing when none is left.
 */
export function containerCompat(
  support: ContainerSupport,
  pin: string | null,
  candidates: ReadonlyArray<string>,
  imageNodes?: ReadonlyArray<string> | null
): ContainerCompat {
  const unsupported = new Set(support.unsupported);
  const supported = new Set(support.supported);
  const scopedNodes = imageNodes && imageNodes.length > 0 ? new Set(imageNodes) : null;
  const scopedLabel = scopedNodes ? [...scopedNodes].sort().join(", ") : "";
  if (pin) {
    if (unsupported.has(pin)) {
      const text = `${pin} 不支持 Enroot + Pyxis 容器，取消固定节点或清空镜像`;
      return { tone: "crit", text, blocker: `所选节点 ${pin} 不支持容器运行`, autoExcluded: [] };
    }
    if (scopedNodes && !scopedNodes.has(pin)) {
      const text = `${pin} 缺少该镜像（仅位于 ${scopedLabel}），请切换节点或换选镜像`;
      return { tone: "crit", text, blocker: `所选节点 ${pin} 缺少该镜像`, autoExcluded: [] };
    }
    if (supported.has(pin)) return { tone: "ok", text: `固定节点 ${pin} 支持容器运行`, blocker: null, autoExcluded: [] };
    return { tone: "warn", text: `固定节点 ${pin} 尚未探测容器运行时，提交时由 Hub 校验`, blocker: null, autoExcluded: [] };
  }
  const pool = [...new Set(candidates)];
  const unsupportedPool = pool.filter((n) => unsupported.has(n)).sort();
  const missingImagePool = scopedNodes ? pool.filter((n) => !unsupported.has(n) && !scopedNodes.has(n)).sort() : [];
  const autoExcluded = [...new Set([...unsupportedPool, ...missingImagePool])].sort();
  if (pool.length > 0 && autoExcluded.length === pool.length) {
    if (missingImagePool.length > 0 && unsupportedPool.length === 0) {
      return {
        tone: "crit",
        text: `满足条件的机器（${pool.join(", ")}）均缺少该镜像（仅位于 ${scopedLabel}）`,
        blocker: "满足条件的机器均缺少该镜像",
        autoExcluded,
      };
    }
    if (missingImagePool.length > 0) {
      return {
        tone: "crit",
        text: `满足条件的机器（${pool.join(", ")}）不支持容器或缺少该镜像（仅位于 ${scopedLabel}）`,
        blocker: "满足条件的机器不支持容器或缺少该镜像",
        autoExcluded,
      };
    }
    return {
      tone: "crit",
      text: `满足条件的机器（${pool.join(", ")}）都不支持 Enroot + Pyxis 容器`,
      blocker: "满足条件的机器都不支持容器运行",
      autoExcluded,
    };
  }
  const excludedSet = new Set(autoExcluded);
  const able = pool.filter((n) => !excludedSet.has(n) && supported.has(n));
  const unknown = pool.filter((n) => !excludedSet.has(n) && !supported.has(n) && !unsupported.has(n));
  // Every unpinned line ends with the same tail, so the dropped candidates are always named.
  let tail = "";
  if (unsupportedPool.length > 0 && missingImagePool.length > 0) {
    tail = `，提交时自动排除 ${unsupportedPool.join(", ")}（不支持容器）、${missingImagePool.join(", ")}（缺少该镜像）`;
  } else if (unsupportedPool.length > 0) {
    tail = `，提交时自动排除 ${unsupportedPool.join(", ")}`;
  } else if (missingImagePool.length > 0) {
    tail = `，提交时自动排除 ${missingImagePool.join(", ")}（缺少该镜像）`;
  }
  if (able.length === 0 && unknown.length > 0) {
    const head = autoExcluded.length ? "候选机器尚未探测容器运行时，由 Hub 校验" : "候选机器尚未探测容器运行时，提交时由 Hub 校验";
    return { tone: "warn", text: `${head}${tail}`, blocker: null, autoExcluded };
  }
  const availableSupported = scopedNodes ? support.supported.filter((n) => scopedNodes.has(n)) : support.supported;
  const head = pool.length ? `${able.length} 台候选机器支持容器运行` : `${availableSupported.length} 个节点支持容器运行`;
  return {
    tone: (pool.length ? able.length : availableSupported.length) > 0 ? "ok" : "warn",
    text: `${head}${tail}`,
    blocker: null,
    autoExcluded,
  };
}

/**
 * Candidates a container job can still land on: the Hub adds `autoExcluded` to `--exclude`, so
 * the launch summary (立即开始 count, 空闲最多, submit hint) must not count them. No compat = all.
 */
export function containerPool<T extends { name: string }>(candidates: ReadonlyArray<T>, compat: ContainerCompat | null): T[] {
  const excluded = compat?.autoExcluded ?? [];
  if (excluded.length === 0) return [...candidates];
  const drop = new Set(excluded);
  return candidates.filter((c) => !drop.has(c.name));
}

// ── Hub answers ──────────────────────────────────────────────────────────────

const str = (v: unknown, d = ""): string => (typeof v === "string" ? v.trim() : typeof v === "number" && Number.isFinite(v) ? String(v) : d);
const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : 0);
const strList = (v: unknown): string[] =>
  Array.isArray(v) ? [...new Set(v.filter((x): x is string => typeof x === "string").map((x) => x.trim()).filter(Boolean))] : [];
const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v) && typeof v === "object" && !Array.isArray(v);

function normImage(raw: unknown): ContainerImageItem | null {
  if (!isObj(raw)) return null;
  const path = str(raw.path);
  if (!path) return null;
  const nodes = strList(raw.nodes);
  return {
    name: str(raw.name) || path.slice(path.lastIndexOf("/") + 1) || path,
    path,
    sizeBytes: num(raw.sizeBytes),
    mtime: num(raw.mtime),
    ...(Array.isArray(raw.nodes) ? { nodes } : {}),
  };
}

function normPreset(raw: unknown): ContainerPresetItem | null {
  if (!isObj(raw)) return null;
  const image = str(raw.image);
  if (!image) return null;
  return { id: str(raw.id) || image, label: str(raw.label) || image, image, category: str(raw.category), tags: strList(raw.tags) };
}

/** `GET /containers` from any Hub version: missing fields get safe defaults, bad items are dropped. */
export function normalizeContainers(raw: unknown): JobsContainersResponse {
  const r = isObj(raw) ? raw : {};
  const seenPaths = new Set<string>();
  const localImages = (Array.isArray(r.localImages) ? r.localImages : [])
    .map(normImage)
    .filter((x): x is ContainerImageItem => x !== null && !seenPaths.has(x.path) && Boolean(seenPaths.add(x.path)));
  const seenPresets = new Set<string>();
  const presets = (Array.isArray(r.presets) ? r.presets : [])
    .map(normPreset)
    .filter((x): x is ContainerPresetItem => x !== null && !seenPresets.has(x.image) && Boolean(seenPresets.add(x.image)));
  const supportedNodes = strList(r.supportedNodes);
  return {
    ok: r.ok !== false,
    available: typeof r.available === "boolean" ? r.available : supportedNodes.length > 0,
    engine: str(r.engine) || "enroot+pyxis",
    supportedNodes,
    unsupportedNodes: strList(r.unsupportedNodes),
    unknownNodes: strList(r.unknownNodes),
    imageDirs: strList(r.imageDirs),
    localImages,
    presets,
  };
}

/** `POST /containers/import` answer; `image` falls back to what was asked. */
export function normalizeImportResult(raw: unknown, image: string): ImportContainerResponse {
  const r = isObj(raw) ? raw : {};
  const jobId = str(r.jobId);
  return {
    ok: true,
    jobId,
    node: str(r.node),
    image: str(r.image) || image.trim(),
    enrootUri: str(r.enrootUri),
    outputPath: str(r.outputPath),
    state: str(r.state) || "queued",
    nextAction: str(r.nextAction) || (jobId ? `GET /api/plugins/jobs/${jobId}/logs` : "GET /api/plugins/jobs/list"),
  };
}

/** A job's container block, tolerant of partial / older answers; null = host job. */
export function jobContainer(job: { container?: unknown } | null | undefined): JobContainerSpec | null {
  const c = job?.container;
  if (!isObj(c)) return null;
  const image = str(c.image);
  if (!image) return null;
  return {
    image,
    mounts: strList(c.mounts),
    workdir: str(c.workdir) || null,
    writable: c.writable === true,
    remapRoot: c.remapRoot === true,
    name: str(c.name) || null,
    save: str(c.save) || null,
    mountHome: c.mountHome !== false,
  };
}

/** Option chips of a job's container (logs dialog), in a stable order. */
export function containerFlags(c: JobContainerSpec): string[] {
  const out: string[] = [];
  if (c.workdir) out.push(`工作目录 ${c.workdir}`);
  if (c.writable) out.push("可写层");
  if (c.remapRoot) out.push("root 映射");
  if (!c.mountHome) out.push("不挂载 Home");
  if (c.name) out.push(`容器名 ${c.name}`);
  if (c.save) out.push(`退出保存 ${c.save}`);
  return out;
}

/** Hover text of a job card's container badge. */
export function containerTitle(c: JobContainerSpec): string {
  return [
    `容器镜像 ${c.image}`,
    ...containerFlags(c),
    c.mounts.length ? `挂载 ${c.mounts.join(", ")}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}
