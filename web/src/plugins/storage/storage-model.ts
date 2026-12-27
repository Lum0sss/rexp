// Pure model of the 共享存储 page: capacity readout, sub-folder paths and breadcrumbs, HuggingFace
// cache detection, the context-aware job snippets and the admin config form. Mirrors the Hub's
// own rules (rexp/hub/plugins/modules/zones.py) so the UI refuses what the Hub would refuse.
// No React / DOM / fetch: unit-tested under web/test/storage.test.ts.

import { entryPath, offlineEnvPairs, shellQuote } from "../../lib/zone-storage-model";
import type {
  AuthUser,
  ZoneDiskUsage,
  ZoneStorageConfig,
  ZoneStorageConfigPayload,
  ZoneStorageDirEntry,
  ZoneStorageEntry,
} from "../../types";

// ── Capacity ─────────────────────────────────────────────────────────────────

export const CAPACITY_WARN_PCT = 85;
export const CAPACITY_CRIT_PCT = 95;

const UNITS = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];

/** `512 MiB`, `12.3 GiB`, `3.6 TiB` (binary units, like `df -h`). */
export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "—";
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < UNITS.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${i === 0 || v >= 100 ? Math.round(v) : v.toFixed(1)} ${UNITS[i]}`;
}

export type CapacityTone = "ok" | "warn" | "crit";

export interface CapacityReadout {
  /** 0..100, `df` Use% semantics: used / (used + avail). */
  pct: number;
  used: string;
  total: string;
  avail: string;
  tone: CapacityTone;
}

/** Capacity numbers of a Zone folder's filesystem; null when the Hub could not measure it. */
export function capacityOf(du: ZoneDiskUsage | null | undefined): CapacityReadout | null {
  if (!du || !(du.totalBytes > 0)) return null;
  const base = du.usedBytes + du.availBytes;
  const ratio = base > 0 ? du.usedBytes / base : du.usedBytes / du.totalBytes;
  const pct = Math.max(0, Math.min(100, ratio * 100));
  return {
    pct,
    used: formatBytes(du.usedBytes),
    total: formatBytes(du.totalBytes),
    avail: formatBytes(du.availBytes),
    tone: pct >= CAPACITY_CRIT_PCT ? "crit" : pct >= CAPACITY_WARN_PCT ? "warn" : "ok",
  };
}

// ── Sub-folder paths (same rules as the Hub's `validate_subpath`) ────────────

export const SUBPATH_MAX_LEN = 1024;
export const SUBPATH_MAX_DEPTH = 32;

// C0 / C1 controls and bidi overrides, as rejected by the Hub.
const CONTROL_RE = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/;

/** Why `sub` is not a browsable folder path relative to the mount, or null when it is. */
export function subpathError(sub: string): string | null {
  if (sub === "") return null;
  if (sub.length > SUBPATH_MAX_LEN) return `路径不超过 ${SUBPATH_MAX_LEN} 个字符`;
  if (CONTROL_RE.test(sub)) return "路径含控制字符";
  if (sub.includes("\\")) return "路径只能用 / 分隔";
  if (sub.startsWith("/")) return "路径必须相对挂载点，不能以 / 开头";
  if (sub.includes("//")) return "路径不能含空段";
  const trimmed = sub.endsWith("/") ? sub.slice(0, -1) : sub;
  const segs = trimmed.split("/");
  if (segs.length > SUBPATH_MAX_DEPTH) return `路径不超过 ${SUBPATH_MAX_DEPTH} 层`;
  if (segs.some((s) => !s || s === "." || s === ".." || s.startsWith("."))) return "路径不能含 . 或 .. 段，也不能进入隐藏目录";
  return null;
}

export function splitSubpath(sub: string): string[] {
  return sub.split("/").filter(Boolean);
}

/** `models` + `dlm` → `models/dlm`; null when the result is not a valid folder path. */
export function joinSubpath(base: string, name: string): string | null {
  if (!name || name.includes("/")) return null;
  const next = base ? `${base}/${name}` : name;
  return subpathError(next) ? null : next;
}

export function parentSubpath(sub: string): string {
  return splitSubpath(sub).slice(0, -1).join("/");
}

/** Absolute path on the nodes: `/mnt/zone-shared` + `models/dlm` (+ `README.md`). */
export function fullPath(mountPath: string, subpath = "", name?: string): string {
  const segs = [...splitSubpath(subpath), ...(name ? [name] : [])];
  let p = mountPath.replace(/\/+$/, "") || "/";
  for (const seg of segs) p = entryPath(p, seg);
  return p;
}

export interface Crumb {
  label: string;
  subpath: string;
  current: boolean;
}

/** `/mnt/zone-shared` › `models` › `dlm`: the root crumb carries the whole mount path. */
export function breadcrumbs(mountPath: string, subpath: string): Crumb[] {
  const segs = splitSubpath(subpath);
  const out: Crumb[] = [{ label: mountPath.replace(/\/+$/, "") || "/", subpath: "", current: segs.length === 0 }];
  segs.forEach((s, i) => out.push({ label: s, subpath: segs.slice(0, i + 1).join("/"), current: i === segs.length - 1 }));
  return out;
}

// ── Entries ──────────────────────────────────────────────────────────────────

export const KIND_LABEL: Record<string, string> = { dir: "目录", symlink: "链接", file: "文件", other: "其他" };

export function kindLabel(kind: string): string {
  return KIND_LABEL[kind] ?? "其他";
}

/** Folders and links can be opened (a link to a file answers "not a directory"). */
export function isNavigable(e: Pick<ZoneStorageDirEntry, "kind">): boolean {
  return e.kind === "dir" || e.kind === "symlink";
}

// ── HuggingFace hub cache (`models--org--name`, `datasets--org--name`) ──────

export type HfRepoType = "model" | "dataset" | "space";

export interface HfRepo {
  type: HfRepoType;
  /** `Qwen/Qwen2.5-7B-Instruct` (the cache folder name with `--` turned back into `/`). */
  repoId: string;
  folder: string;
}

const HF_RE = /^(models|datasets|spaces)--(.+)$/;

export function parseHfRepo(name: string): HfRepo | null {
  const m = HF_RE.exec(name);
  if (!m) return null;
  const parts = m[2].split("--");
  if (parts.some((p) => !p)) return null;
  const type: HfRepoType = m[1] === "models" ? "model" : m[1] === "datasets" ? "dataset" : "space";
  return { type, repoId: parts.join("/"), folder: name };
}

export function hasHfRepos(entries: ReadonlyArray<ZoneStorageDirEntry>): boolean {
  return entries.some((e) => isNavigable(e) && parseHfRepo(e.name) !== null);
}

export interface HfContext {
  /** Sub-folder of the HF cache root (the folder holding `models--*` / `datasets--*`). */
  cacheSubpath: string;
  /** The repo whose cache folder is the current folder or one of its parents. */
  repo: HfRepo | null;
}

/** Where the current folder sits in a HuggingFace cache, if it does. */
export function hfContext(subpath: string, entries: ReadonlyArray<ZoneStorageDirEntry>): HfContext | null {
  const segs = splitSubpath(subpath);
  for (let i = 0; i < segs.length; i += 1) {
    const repo = parseHfRepo(segs[i]);
    if (repo) return { cacheSubpath: segs.slice(0, i).join("/"), repo };
  }
  return hasHfRepos(entries) ? { cacheSubpath: splitSubpath(subpath).join("/"), repo: null } : null;
}

export interface HfItem {
  entry: ZoneStorageDirEntry;
  repo: HfRepo;
}

export interface HfGroups {
  models: HfItem[];
  datasets: HfItem[];
  spaces: HfItem[];
  other: ZoneStorageDirEntry[];
}

export const HF_GROUP_LABEL: Record<Exclude<keyof HfGroups, "other">, string> = { models: "模型", datasets: "数据集", spaces: "Spaces" };

/** Repo folders grouped by type (sorted by repo id); everything else stays in `other`, in Hub order. */
export function groupHfEntries(entries: ReadonlyArray<ZoneStorageDirEntry>): HfGroups {
  const out: HfGroups = { models: [], datasets: [], spaces: [], other: [] };
  for (const entry of entries) {
    const repo = isNavigable(entry) ? parseHfRepo(entry.name) : null;
    if (!repo) out.other.push(entry);
    else if (repo.type === "model") out.models.push({ entry, repo });
    else if (repo.type === "dataset") out.datasets.push({ entry, repo });
    else out.spaces.push({ entry, repo });
  }
  const byId = (a: HfItem, b: HfItem) => a.repo.repoId.localeCompare(b.repo.repoId);
  out.models.sort(byId);
  out.datasets.sort(byId);
  out.spaces.sort(byId);
  return out;
}

/** Case-insensitive name filter; HF folders also match on their repo id (`qwen/qwen2.5`). */
export function filterEntries(entries: ReadonlyArray<ZoneStorageDirEntry>, query: string): ZoneStorageDirEntry[] {
  const q = query.trim().toLowerCase();
  if (!q) return [...entries];
  return entries.filter((e) => e.name.toLowerCase().includes(q) || (parseHfRepo(e.name)?.repoId.toLowerCase().includes(q) ?? false));
}

// ── Listing state ────────────────────────────────────────────────────────────

export type BrowseState = "unmounted" | "no-probe" | "missing" | "error" | "empty" | "ready";

/** What the directory browser shows for one listing answer. */
export function browseState(
  entry: Pick<ZoneStorageEntry, "health" | "exists" | "error" | "entries" | "subpath">
): BrowseState {
  if (entry.health === "no_probe_node") return "no-probe";
  if (entry.health === "unmounted") return "unmounted";
  if (entry.health === "error") return entry.subpath && /not found|not a directory/i.test(entry.error) ? "missing" : "error";
  if (!entry.exists && !entry.subpath) return "unmounted";
  return entry.entries.length === 0 ? "empty" : "ready";
}

export function probeModeText(mode: string): string {
  switch (mode) {
    case "local":
      return "本机探测";
    case "ssh":
      return "经 SSH 探测";
    case "missing_node":
      return "探测节点不存在";
    case "unprobed":
      return "探测节点无执行配置";
    default:
      return mode || "未探测";
  }
}

// ── Context-aware snippets ───────────────────────────────────────────────────

export type SnippetKind = "env" | "slurm" | "enroot" | "python";

export const SNIPPET_KINDS: ReadonlyArray<SnippetKind> = ["env", "slurm", "enroot", "python"];

export const SNIPPET_LABEL: Record<SnippetKind, string> = { env: "离线变量", slurm: "Slurm", enroot: "Enroot", python: "Python" };

export interface SnippetContext {
  zone: string;
  mountPath: string;
  hfOffline: boolean;
  envHints: Record<string, string>;
  /** The folder being browsed (relative to the mount). */
  subpath: string;
  /** Its listing (detects a HuggingFace cache folder). */
  entries: ReadonlyArray<ZoneStorageDirEntry>;
}

/** Offline env pairs plus `HF_HUB_CACHE` when the browsed folder is (inside) a HuggingFace cache. */
export function snippetEnvPairs(ctx: SnippetContext): Array<[string, string]> {
  const pairs = offlineEnvPairs(ctx);
  const hf = hfContext(ctx.subpath, ctx.entries);
  if (hf && !pairs.some(([k]) => k === "HF_HUB_CACHE")) pairs.push(["HF_HUB_CACHE", fullPath(ctx.mountPath, hf.cacheSubpath)]);
  return pairs;
}

const CONT = " \\\n  ";
const py = (s: string) => JSON.stringify(s);

/**
 * Ready-to-paste usage of the browsed folder: shell env, `sbatch`, a Pyxis / Enroot `srun` with the
 * Zone mounted read-only, or Python (offline flags set before any HF import). Zone ids of the form
 * `zone-*` double as Slurm partitions, so only those add `--partition`.
 */
export function snippetFor(kind: SnippetKind, ctx: SnippetContext): string {
  const pairs = snippetEnvPairs(ctx);
  const root = fullPath(ctx.mountPath);
  const target = fullPath(ctx.mountPath, ctx.subpath);
  const hf = hfContext(ctx.subpath, ctx.entries);
  const partition = /^zone-[A-Za-z0-9_.-]+$/.test(ctx.zone) ? [shellQuote(`--partition=${ctx.zone}`)] : [];
  const exportArg = shellQuote(`--export=${["ALL", ...pairs.map(([k, v]) => `${k}=${v}`)].join(",")}`);

  switch (kind) {
    case "env": {
      const lines = [`export ${pairs.map(([k, v]) => `${k}=${shellQuote(v)}`).join(" ")}`];
      if (ctx.subpath && !hf) lines.push(`cd ${shellQuote(target)}`);
      return lines.join("\n");
    }
    case "slurm":
      return ["sbatch", ...partition, exportArg, `job.sh ${shellQuote(target)}`].join(CONT);
    case "enroot":
      return [
        "srun",
        ...partition,
        '--container-image="$IMAGE"',
        shellQuote(`--container-mounts=${root}:${root}:ro`),
        exportArg,
        `bash job.sh ${shellQuote(target)}`,
      ].join(CONT);
    case "python": {
      const lines = ["import os", "", ...pairs.map(([k, v]) => `os.environ[${py(k)}] = ${py(v)}`), ""];
      if (hf?.repo) {
        const cache = fullPath(ctx.mountPath, hf.cacheSubpath);
        lines.push(
          "from huggingface_hub import snapshot_download",
          "",
          "local_dir = snapshot_download(",
          `    ${py(hf.repo.repoId)},`,
          `    repo_type=${py(hf.repo.type)},`,
          `    cache_dir=${py(cache)},`,
          "    local_files_only=True,",
          ")"
        );
      } else {
        lines.push("from pathlib import Path", "", `ZONE_DIR = Path(${py(target)})`);
      }
      return lines.join("\n");
    }
  }
}

// ── Admin config (same rules as the Hub's PUT validation) ────────────────────

/** Zone ids the Hub lets an admin edit (`validate_admin_zone_id`). */
export const ADMIN_ZONE_ID_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/;
export const NODE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
export const MOUNT_PATH_MAX = 512;
export const NOTE_MAX = 200;

// The Hub's `_FORBIDDEN_POSIX_ROOTS` (the path itself or anything below it) and
// `_FORBIDDEN_EXACT_POSIX_PATHS` (only the path itself; `/home/<dir>` stays allowed).
const FORBIDDEN_ROOTS = [
  "/etc",
  "/proc",
  "/sys",
  "/dev",
  "/boot",
  "/root",
  "/bin",
  "/sbin",
  "/lib",
  "/lib64",
  "/usr",
  "/var",
  "/var/lib",
  "/run",
];

/** Why 配置 is unavailable for this user / Zone, or null. */
export function zoneEditBlock(zoneId: string, user: Pick<AuthUser, "role"> | null | undefined): string | null {
  if (!user || user.role !== "admin") return "只有管理员可以修改共享存储配置";
  if (zoneId === "all" || !ADMIN_ZONE_ID_RE.test(zoneId)) return "该 Zone 标识不支持在线编辑（仅小写字母、数字、- 与 _，最长 32 个字符）";
  return null;
}

export interface ZoneConfigForm {
  mountPath: string;
  /** `""` = automatic probe-node choice. */
  probeNode: string;
  note: string;
}

export function configFormOf(entry: Pick<ZoneStorageEntry, "mountPath" | "config">): ZoneConfigForm {
  return {
    mountPath: entry.config?.mountPath ?? entry.mountPath,
    probeNode: entry.config?.probeNode ?? "",
    note: entry.config?.note ?? "",
  };
}

/** POSIX normalisation as the Hub stores it: duplicate slashes and `.` segments dropped. */
export function normalizeMountPath(raw: string): string {
  const segs = raw.trim().split("/").filter((s) => s && s !== ".");
  return `/${segs.join("/")}`;
}

export type ZoneConfigErrors = Partial<Record<keyof ZoneConfigForm, string>>;

// Python `str.isprintable()` as the Hub applies it to the note: no control / format / separator
// characters except the ASCII space (a full-width space, NBSP or zero-width space is refused).
const NON_PRINTABLE_RE = /(?! )[\p{C}\p{Z}]/u;

export function validateZoneConfig(form: ZoneConfigForm): ZoneConfigErrors {
  const errors: ZoneConfigErrors = {};
  const mount = form.mountPath.trim();
  if (!mount) errors.mountPath = "请输入挂载路径";
  else if (mount.length > MOUNT_PATH_MAX) errors.mountPath = `挂载路径不超过 ${MOUNT_PATH_MAX} 个字符`;
  else if (CONTROL_RE.test(mount)) errors.mountPath = "挂载路径含控制字符";
  else if (mount.includes("\\") || !mount.startsWith("/")) errors.mountPath = "必须是以 / 开头的绝对 POSIX 路径";
  else if (mount.split("/").includes("..")) errors.mountPath = "挂载路径不能含 ..";
  else {
    const norm = normalizeMountPath(mount);
    const root = FORBIDDEN_ROOTS.find((r) => norm === r || norm.startsWith(`${r}/`));
    if (norm === "/") errors.mountPath = "挂载路径不能是根目录 /";
    else if (norm === "/home") errors.mountPath = "挂载路径不能是 /home 本身，可以用它的子目录";
    else if (root) errors.mountPath = `挂载路径不能位于系统目录 ${root} 下`;
    else if (norm.split("/").includes(".ssh")) errors.mountPath = "挂载路径不能指向 .ssh";
  }
  const probe = form.probeNode.trim();
  if (probe && (probe.includes("..") || !NODE_ID_RE.test(probe))) errors.probeNode = "节点标识无效";
  const note = form.note.trim();
  if (CONTROL_RE.test(form.note)) errors.note = "备注含控制字符";
  else if (NON_PRINTABLE_RE.test(note)) errors.note = "备注不能含全角空格、零宽字符等不可打印字符";
  else if (note.length > NOTE_MAX) errors.note = `备注不超过 ${NOTE_MAX} 个字符`;
  return errors;
}

export function buildZoneConfigPayload(form: ZoneConfigForm): ZoneStorageConfigPayload {
  return { mountPath: normalizeMountPath(form.mountPath), probeNode: form.probeNode.trim() || null, note: form.note.trim() };
}

/** The form differs from what the Hub currently stores. */
export function configChanged(form: ZoneConfigForm, entry: Pick<ZoneStorageEntry, "mountPath" | "config">): boolean {
  const next = buildZoneConfigPayload(form);
  const cur = configFormOf(entry);
  return (
    next.mountPath !== normalizeMountPath(cur.mountPath) ||
    (next.probeNode ?? "") !== cur.probeNode.trim() ||
    (next.note ?? "") !== cur.note.trim()
  );
}

export type UndoPlan = { kind: "put"; payload: ZoneStorageConfigPayload } | { kind: "reset" };

/** How to put the previous config back: re-store a previous override, or drop the new one. */
export function undoPlan(prev: ZoneStorageConfig | null | undefined): UndoPlan {
  if (prev?.custom) return { kind: "put", payload: { mountPath: prev.mountPath, probeNode: prev.probeNode, note: prev.note } };
  return { kind: "reset" };
}

// ── Errors + routing ─────────────────────────────────────────────────────────

const CODE_TEXT: Record<string, string> = {
  INVALID_SUBPATH: "路径无效",
  ZONE_NOT_FOUND: "Zone 不存在",
  INVALID_ZONE: "Zone 标识无效",
  INVALID_MOUNT_PATH: "挂载路径无效",
  INVALID_PROBE_NODE: "探测节点无效",
  INVALID_NOTE: "备注无效",
  INVALID_BODY: "请求格式无效",
  INVALID_PARAMETER: "参数无效",
  FORBIDDEN: "需要管理员权限",
  UNAUTHORIZED: "未登录",
  NO_ZONE: "Hub 未返回该 Zone",
};

export function storageErrorText(err: unknown): string {
  const code = err && typeof err === "object" && "code" in err ? String((err as { code?: unknown }).code ?? "") : "";
  const msg = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  const head = CODE_TEXT[code];
  if (!head) return msg || "请求失败";
  return msg && !msg.includes(head) ? `${head}：${msg}` : head;
}

const ZONE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

/** `#/storage/zone-b` → `zone-b` (deep link from the Jobs strip / node drawer); null otherwise. */
export function zoneFromHash(hash: string): string | null {
  const m = /^#\/?storage\/([^/?#]+)/.exec(hash);
  if (!m) return null;
  let id: string;
  try {
    id = decodeURIComponent(m[1]);
  } catch {
    return null;
  }
  return ZONE_ID_RE.test(id) ? id : null;
}

export function storageHash(zone?: string | null): string {
  return zone ? `#/storage/${encodeURIComponent(zone)}` : "#/storage";
}
