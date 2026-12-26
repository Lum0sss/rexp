// Visual GPU picker — pure logic shared by the candidate chart, the stash and the launch panel.
// Mirrors the backend contract (rexp/hub/kernel/contracts.py SubmitJobSpec + schedulers/slurm.py
// build_sbatch_argv / build_constraint_expr) so the live flag preview is exactly what gets sent.
import { gpuRole, gpuTypeKey, nodeZone, slurmNodeName } from "../../lib/fleet";
import type { GpuMetric, JobCapabilities, NodeSnapshot, SlurmCapNode, ZoneId } from "../../types";

export const MAX_PICK_GPUS = 8;

export interface PickerState {
  /** Required capability features (`--constraint=a&b`). */
  features: string[];
  /** Forbidden features (`--constraint=…&!c`). */
  excludeFeatures: string[];
  gpuType: string | null;
  gpuCount: number;
  partition: string | null;
  /** Pinned node (`--nodelist`). Single pin: a single-node job runs on exactly one machine. */
  pin: string | null;
  excludeNodes: string[];
}

export const EMPTY_PICK: PickerState = {
  features: [],
  excludeFeatures: [],
  gpuType: null,
  gpuCount: 1,
  partition: null,
  pin: null,
  excludeNodes: [],
};

export type CellState = "idle" | "busy" | "rogue" | "drained";

export interface CandidateCell {
  physical: number;
  slurm: number | null;
  type: string;
  state: CellState;
  /** Owner / reason line for the cell tooltip. */
  note: string;
}

export type StashKind =
  | "excludedNode"
  | "notPinned"
  | "partition"
  | "missingFeature"
  | "forbiddenFeature"
  | "gpuType"
  | "capacity"
  | "down";

export interface StashReason {
  kind: StashKind;
  text: string;
}

export interface Candidate {
  name: string;
  nodeId: string | null;
  displayName: string;
  zone: ZoneId;
  partitions: string[];
  features: string[];
  state: string[];
  gpuTypes: Record<string, number>;
  /** Slurm-managed cards of the requested type (all types when none is chosen). */
  total: number;
  /** Free right now — idle in telemetry AND schedulable in Slurm. */
  available: number;
  /** Slurm's own count (can over-state when a rogue process sits on an "unallocated" card). */
  slurmAvailable: number;
  /** Fault-masked cards on this host (never offered). */
  masked: number;
  cells: CandidateCell[];
  pinned: boolean;
  fits: boolean;
  reasons: StashReason[];
}

const BAD_NODE_STATES = new Set(["DOWN", "FAIL", "FAILING", "NOT_RESPONDING", "POWERED_DOWN", "INVALID"]);

function typeMatches(key: string, type: string): boolean {
  const t = type.toLowerCase();
  return key === t || (key.length > 2 && t.length > 2 && (key.startsWith(t) || t.startsWith(key)));
}

function cellFor(g: GpuMetric): CandidateCell | null {
  const role = gpuRole(g);
  if (role.mask === "fault" || role.staticMask) return null; // not a Slurm card at all
  const type = gpuTypeKey(g.name);
  const base = { physical: g.index, slurm: g.slurmIndex ?? null, type };
  if (g.drained || role.mask === "manual") {
    return { ...base, state: "drained", note: role.drainKind === "external" ? `野进程占用后已撤下 · ${role.rogueUser ?? ""}` : "已手动排除" };
  }
  if (role.job) return { ...base, state: "busy", note: `#${role.job.id} ${role.job.name} · ${role.job.user}` };
  if (role.rogue) return { ...base, state: "rogue", note: `野进程 · ${role.rogueUser ?? "未知用户"}` };
  if (role.idle) return { ...base, state: "idle", note: "空闲" };
  return { ...base, state: "busy", note: (g.processes ?? [])[0]?.name ?? "使用中" };
}

/** Machines with each feature (for the chip counters). */
export function featureMachineCounts(caps: JobCapabilities | null): Record<string, number> {
  const out: Record<string, number> = {};
  for (const n of caps?.nodes ?? []) for (const f of new Set(n.features)) out[f] = (out[f] ?? 0) + 1;
  return out;
}

export function evaluate(
  caps: JobCapabilities | null,
  nodes: NodeSnapshot[],
  pick: PickerState
): { hits: Candidate[]; waiting: Candidate[]; stash: Candidate[] } {
  const bySlurm = new Map<string, NodeSnapshot>();
  for (const n of nodes) bySlurm.set(slurmNodeName(n), n);
  const need = effectiveGpuCount(pick);

  const all: Candidate[] = (caps?.nodes ?? []).map((cn: SlurmCapNode) => {
    const snap = bySlurm.get(cn.name) ?? null;
    const gpus = snap ? [...snap.gpus].sort((a, b) => a.index - b.index) : [];
    const masked = gpus.filter((g) => {
      const r = gpuRole(g);
      return r.mask === "fault" || r.staticMask;
    }).length;
    let cells = gpus.map(cellFor).filter((c): c is CandidateCell => c !== null);
    if (pick.gpuType) cells = cells.filter((c) => typeMatches(c.type, pick.gpuType as string));

    const typeTotal = pick.gpuType ? (cn.gpuTypes[pick.gpuType] ?? 0) : cn.gpusTotal;
    const total = snap ? cells.length : typeTotal;
    const singleType = Object.keys(cn.gpuTypes).length <= 1;
    const slurmAvailable = pick.gpuType && !singleType ? Math.min(cn.availableGpus, typeTotal) : pick.gpuType && !typeTotal ? 0 : cn.availableGpus;
    const telemetryIdle = cells.filter((c) => c.state === "idle").length;
    // Both must agree: Slurm thinks it is unallocated AND telemetry sees it idle (no rogue process).
    const available = snap ? Math.min(telemetryIdle, Math.max(slurmAvailable, 0)) : Math.max(slurmAvailable, 0);

    const reasons: StashReason[] = [];
    const state = cn.state.map((s) => s.toUpperCase());
    if (state.some((s) => BAD_NODE_STATES.has(s))) reasons.push({ kind: "down", text: `节点 ${state.join("+")}` });
    if (pick.excludeNodes.includes(cn.name)) reasons.push({ kind: "excludedNode", text: "已手动排除这台机器" });
    if (pick.pin && pick.pin !== cn.name) reasons.push({ kind: "notPinned", text: `已固定到 ${pick.pin}` });
    if (pick.partition && !cn.partitions.includes(pick.partition)) {
      reasons.push({ kind: "partition", text: `不在分区 ${pick.partition}` });
    }
    const missing = pick.features.filter((f) => !cn.features.includes(f));
    if (missing.length) reasons.push({ kind: "missingFeature", text: `缺少 ${missing.map(featureShort).join(" / ")}` });
    const forbidden = pick.excludeFeatures.filter((f) => cn.features.includes(f));
    if (forbidden.length) reasons.push({ kind: "forbiddenFeature", text: `带有已排除的 ${forbidden.map(featureShort).join(" / ")}` });
    if (pick.gpuType && !(cn.gpuTypes[pick.gpuType] > 0)) reasons.push({ kind: "gpuType", text: `没有 ${pick.gpuType.toUpperCase()}` });
    else if (need > 0 && total < need) reasons.push({ kind: "capacity", text: `最多 ${total} 张${pick.gpuType ? ` ${pick.gpuType.toUpperCase()}` : ""}` });

    return {
      name: cn.name,
      nodeId: snap?.id ?? null,
      displayName: snap?.name ?? cn.name,
      zone: snap ? nodeZone(snap) : ((cn.partitions.find((p) => p === "zone-a" || p === "zone-b") as ZoneId | undefined) ?? "zone-a"),
      partitions: cn.partitions,
      features: cn.features,
      state,
      gpuTypes: cn.gpuTypes,
      total,
      available,
      slurmAvailable,
      masked,
      cells,
      pinned: pick.pin === cn.name,
      fits: reasons.length === 0 && available >= need,
      reasons,
    };
  });

  const order = (a: Candidate, b: Candidate) =>
    Number(b.pinned) - Number(a.pinned) || b.available - a.available || b.total - a.total || a.name.localeCompare(b.name);
  const eligible = all.filter((c) => c.reasons.length === 0);
  return {
    hits: eligible.filter((c) => c.fits).sort(order),
    waiting: eligible.filter((c) => !c.fits).sort(order),
    stash: all.filter((c) => c.reasons.length > 0).sort((a, b) => a.name.localeCompare(b.name)),
  };
}

function featureShort(f: string): string {
  const k = f.toLowerCase();
  if (k === "nvlink") return "NVLink";
  if (k === "p2p") return "P2P";
  return k.toUpperCase();
}

/** Backend rule: a GPU type with count 0 means one card. */
export function effectiveGpuCount(pick: PickerState): number {
  return pick.gpuType && pick.gpuCount === 0 ? 1 : pick.gpuCount;
}

/** The scheduling half of `build_sbatch_argv`, in the same order. */
export function slurmFlags(pick: PickerState): string[] {
  const flags: string[] = [];
  if (pick.partition) flags.push(`--partition=${pick.partition}`);
  if (pick.pin) flags.push(`--nodelist=${pick.pin}`);
  if (pick.excludeNodes.length) flags.push(`--exclude=${pick.excludeNodes.join(",")}`);
  const n = effectiveGpuCount(pick);
  if (n > 0) flags.push(pick.gpuType ? `--gres=gpu:${pick.gpuType}:${n}` : `--gres=gpu:${n}`);
  const constraint = [...pick.features, ...pick.excludeFeatures.map((f) => `!${f}`)].join("&");
  if (constraint) flags.push(`--constraint=${constraint}`);
  return flags;
}

// ─────────────────────────────────────────────────────────────────────────────
// Client-side validation — the same regexes as rexp/hub/kernel/contracts.py
// ─────────────────────────────────────────────────────────────────────────────

export const JOB_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$/;
export const TIME_RE = /^(?:\d{1,3}-)?\d{1,3}:\d{2}(?::\d{2})?$|^\d{1,6}$/;
export const SIGNAL_RE = /^(?:[BR]:)?(?:SIG)?[A-Z0-9]{1,12}@\d{1,6}$/;
export const WORKDIR_RE = /^\/[A-Za-z0-9_./+-]{1,256}$/;
export const IDENT_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
export const CONFIG_PATH_RE = /^[A-Za-z0-9_./+-]{1,256}$/;

export function validateWorkdir(v: string): string | null {
  const s = v.trim();
  if (!s) return null;
  if (s.includes("..") || !WORKDIR_RE.test(s)) return "工作目录必须是干净的绝对路径（/ 开头，不含 ..）";
  return null;
}

export function validateName(v: string): string | null {
  const s = v.trim();
  if (!s) return "请填写作业名";
  if (!JOB_NAME_RE.test(s)) return "作业名只能用字母、数字、空格和 _ . -，且以字母或数字开头";
  return null;
}
