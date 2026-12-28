// Pure model of the 插件与节点 page's permission split and node lists. The static-ssh host config
// (`GET /api/plugins/nodes-admin/hosts`: SSH host / port / user / jump host) is admin-only on the
// Hub, so only an admin session reads it; everyone else (viewer / writer) gets the read-only node
// overview and the account-binding node names from the viewer+ snapshot (`snapshot.nodes`), never
// from that route. No DOM, no fetch: unit-tested under web/test/system-model.test.ts.

import { nodeZone, ZONES } from "../../lib/fleet";
import type { AuthUser, NodeSnapshot, StaticHostConfig } from "../../types";
import { deriveNodeStatus } from "../monitor/node-state";

// ── Who may read / edit the static-ssh host config ─────────────────────────

type RoleHolder = Pick<AuthUser, "role"> | null | undefined;

/** Add / edit / delete hosts and reload the static-ssh provider: admin only, like the Hub. */
export function canManageStaticHosts(user: RoleHolder): boolean {
  return user?.role === "admin";
}

/**
 * Whether this session may request `GET /api/plugins/nodes-admin/hosts` at all. The Hub answers 403
 * to anyone but an admin, and an unknown identity (`/api/me` not answered yet) sends nothing.
 */
export function shouldFetchStaticHosts(user: RoleHolder): boolean {
  return canManageStaticHosts(user);
}

/** What the hosts area shows: the editor (admin), the read-only overview, or nothing yet. */
export type StaticHostsView = "manage" | "overview" | "pending";

export function staticHostsView(user: RoleHolder): StaticHostsView {
  if (!user) return "pending";
  return canManageStaticHosts(user) ? "manage" : "overview";
}

// ── Account-binding node choices ───────────────────────────────────────────

/** The binding wildcard: one Linux account on every node. Never a node of its own. */
export const ALL_NODES = "*";

/** Mirrors the Hub's `MIN_NON_SYSTEM_UID`: `PUT /bindings` and the UID probe refuse lower UIDs (400 `INVALID_UID`). */
export const MIN_BINDING_UID = 1000;

/** Placeholder / tooltip copy for the UID field, kept in step with `MIN_BINDING_UID`. */
export const BINDING_UID_HINT = `>= ${MIN_BINDING_UID}，推荐 2000+`;

/** The optional UID field: blank → `null` (no UID); otherwise a whole number the Hub will accept. */
export function parseBindingUid(text: string): { ok: true; uid: number | null } | { ok: false; error: string } {
  const t = text.trim();
  if (!t) return { ok: true, uid: null };
  const n = Number(t);
  if (!Number.isInteger(n) || n < MIN_BINDING_UID) {
    return { ok: false, error: `UID 必须是 >= ${MIN_BINDING_UID} 的整数（非系统账号），推荐 2000+` };
  }
  return { ok: true, uid: n };
}

export interface BindingNodeOption {
  /** What a binding stores as `nodeId`: the Slurm node name, else the Hub node id. */
  id: string;
  /** Hub node id: the UID probe looks the node up by it. Equals `id` for a node outside Slurm. */
  hubId: string;
  /** Display name; "" when it would only repeat `id`. */
  name: string;
  /** Option text: `name (id)`, or `id` alone. */
  label: string;
}

type HostLike = Pick<StaticHostConfig, "id" | "name"> & { slurmNode?: string | null };
type NodeLike = Pick<NodeSnapshot, "id" | "name"> & { slurmNode?: string | null };

function text(v: unknown): string {
  return typeof v === "string" ? v.trim() : "";
}

function toOption(hubIdRaw: unknown, nameRaw: unknown, slurmRaw: unknown): BindingNodeOption | null {
  const hubId = text(hubIdRaw);
  const id = text(slurmRaw) || hubId;
  if (!id || id === ALL_NODES) return null;
  return withLabel({ id, hubId: hubId || id, name: text(nameRaw) });
}

const COLLATOR = new Intl.Collator("en", { numeric: true });

function withLabel(o: Omit<BindingNodeOption, "label">): BindingNodeOption {
  const name = o.name && o.name !== o.id ? o.name : "";
  return { id: o.id, hubId: o.hubId, name, label: name ? `${name} (${o.id})` : o.id };
}

/**
 * Nodes a binding can target, one per node, in natural order (`node-2` before `node-10`). The
 * admin host config comes first (its configured names win); the snapshot adds every node the
 * config does not list (cloud, Slurm-only) and fills a missing name or Slurm name. A node is keyed
 * by its Slurm name when either source knows one (the convention bindings are saved under), else
 * by its Hub id. With no host config (every non-admin session) the snapshot alone is the list,
 * so nothing depends on the admin-only route.
 */
export function resolveBindingNodeOptions(
  hosts: ReadonlyArray<HostLike> | null | undefined,
  snapshotNodes: ReadonlyArray<NodeLike> | null | undefined
): BindingNodeOption[] {
  const byKey = new Map<string, BindingNodeOption>();
  const keyOfHub = new Map<string, string>();
  const add = (o: BindingNodeOption | null) => {
    if (!o) return;
    const prevKey = byKey.has(o.id) ? o.id : keyOfHub.get(o.hubId);
    const prev = prevKey !== undefined ? byKey.get(prevKey) : undefined;
    if (!prev) {
      byKey.set(o.id, o);
      keyOfHub.set(o.hubId, o.id);
      return;
    }
    // The same node again (another source, or a repeated row): first name wins, gaps are filled.
    const sameNode = prev.hubId === o.hubId;
    const slurmLate = sameNode && prev.id === prev.hubId && o.id !== o.hubId;
    const next = withLabel({ id: slurmLate ? o.id : prev.id, hubId: prev.hubId, name: prev.name || o.name });
    byKey.delete(prev.id);
    byKey.set(next.id, next);
    keyOfHub.set(next.hubId, next.id);
  };
  for (const h of hosts ?? []) add(toOption(h?.id, h?.name, h?.slurmNode));
  for (const n of snapshotNodes ?? []) add(toOption(n?.id, n?.name, n?.slurmNode));
  return [...byKey.values()].sort((a, b) => COLLATOR.compare(a.id, b.id));
}

/**
 * Primitive identity of an option list: the page rebuilds the list from it, so the memoised
 * bindings card only re-renders when a node is added, removed or renamed, never on an SSE frame.
 */
export function bindingNodeOptionsKey(options: ReadonlyArray<BindingNodeOption>): string {
  return JSON.stringify(options.map((o) => [o.id, o.hubId, o.name, o.label]));
}

export function bindingNodeOptionsFromKey(key: string): BindingNodeOption[] {
  const rows = JSON.parse(key) as Array<[string, string, string, string]>;
  return rows.map(([id, hubId, name, label]) => ({ id, hubId, name, label }));
}

/** Display name of a binding's node (by binding key, then by Hub id); "" when unknown or the wildcard. */
export function bindingNodeName(nodeId: string, options: ReadonlyArray<BindingNodeOption>): string {
  const id = text(nodeId);
  if (!id || id === ALL_NODES) return "";
  return (options.find((o) => o.id === id) ?? options.find((o) => o.hubId === id))?.name ?? "";
}

/** The Hub node id to probe for a binding key (the probe route resolves Hub ids, not Slurm names). */
export function bindingProbeNodeId(nodeId: string, options: ReadonlyArray<BindingNodeOption>): string {
  const id = text(nodeId);
  return options.find((o) => o.id === id)?.hubId ?? id;
}

// ── Read-only node overview (viewer / writer) ──────────────────────────────

export type OverviewTone = "ok" | "warn" | "crit" | "standby" | "off";

export interface OverviewNode {
  id: string;
  name: string;
  /** Slurm node name when it differs from `name`, else "". */
  slurmNode: string;
  tone: OverviewTone;
  /** Same wording as the Monitor (`deriveNodeStatus`). */
  label: string;
  /** Status worth spelling out next to the dot (trouble or no reading yet); "" when calm. */
  note: string;
}

export interface OverviewZone {
  zone: string;
  nodes: OverviewNode[];
}

const ZONE_ORDER = new Map<string, number>(ZONES.map((z, i) => [z.id, i]));

/**
 * Snapshot nodes grouped by zone (configured zone order), natural order inside a zone, each with
 * the Monitor's live status. Carries no SSH target: names, Slurm names and state only.
 * `now` is on the Hub clock (`serverNow(ctx.serverOffsetMs)`), like `deriveNodeStatus`.
 */
export function nodeOverview(
  nodes: ReadonlyArray<NodeSnapshot> | null | undefined,
  now: number,
  streamFrozen: boolean
): OverviewZone[] {
  const zones = new Map<string, OverviewNode[]>();
  const seen = new Set<string>();
  for (const n of nodes ?? []) {
    const id = text(n?.id);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const status = deriveNodeStatus(n, now, streamFrozen);
    const name = text(n.name) || id;
    const slurm = text(n.slurmNode);
    const calm = status.tone === "ok" || status.tone === "standby";
    const item: OverviewNode = {
      id,
      name,
      slurmNode: slurm && slurm !== name ? slurm : "",
      tone: status.tone,
      label: status.label,
      note: calm ? "" : status.label,
    };
    const zone = nodeZone(n);
    const list = zones.get(zone);
    if (list) list.push(item);
    else zones.set(zone, [item]);
  }
  const rank = (z: string) => ZONE_ORDER.get(z) ?? ZONES.length;
  return [...zones.entries()]
    .sort(([a], [b]) => rank(a) - rank(b) || COLLATOR.compare(a, b))
    .map(([zone, list]) => ({ zone, nodes: list.sort((a, b) => COLLATOR.compare(a.name, b.name) || COLLATOR.compare(a.id, b.id)) }));
}

/** Primitive identity of an overview (see `bindingNodeOptionsKey`). */
export function nodeOverviewKey(zones: ReadonlyArray<OverviewZone>): string {
  return JSON.stringify(zones);
}
