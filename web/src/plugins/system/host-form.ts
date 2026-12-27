// Pure host-editor rules (no React / lucide imports, so they run under `node --test`).
// Same rules as the hub's SSH argv validators (rexp/hub/kernel/ssh_runner.py): anything else is
// rejected server-side, so the editor says it before the round trip.

export const SSH_USER_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/;
export const SSH_ALIAS_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SSH_HOSTNAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$/;
const JUMP_STD_RE = /^(?:([^@]+)@)?([^@:\s]+)(?::(\d{1,5}))?$/;
const JUMP_V6_RE = /^(?:([^@]+)@)?\[([0-9A-Fa-f:]+)\](?::(\d{1,5}))?$/;
const HEX_GROUP_RE = /^[0-9A-Fa-f]{1,4}$/;
const IPV4_RE = /^(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$/;

/** Default reason the hub records for a masked card. */
export const DEFAULT_MASK_REASON = "hardware_fault";

export function validPort(raw: string | undefined): boolean {
  if (raw === undefined || raw === "") return true;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 1 && n <= 65535;
}

/**
 * A real IPv6 literal, optionally in brackets: 1–4 hex digits per group, at most one `::`
 * (never `:::`), exactly 8 groups without `::` / at most 7 with it, and an optional trailing
 * dotted IPv4 that counts as two groups (`::ffff:192.0.2.1`).
 */
export function isIpv6Literal(raw: string): boolean {
  const h = raw.startsWith("[") && raw.endsWith("]") ? raw.slice(1, -1) : raw;
  if (!h.includes(":") || h.includes(":::")) return false;
  const halves = h.split("::");
  if (halves.length > 2) return false;
  const groups = halves.flatMap((half) => (half === "" ? [] : half.split(":")));
  let count = groups.length;
  // Only the very last token may be dotted IPv4 (so never before a trailing `::`).
  const tail = h.slice(h.lastIndexOf(":") + 1);
  if (tail.includes(".")) {
    if (!IPV4_RE.test(tail)) return false;
    groups.pop();
    count += 1; // an embedded IPv4 fills two 16-bit groups
  }
  if (!groups.every((g) => HEX_GROUP_RE.test(g))) return false;
  return halves.length === 2 ? count <= 7 : count === 8;
}

/** Hostname / IPv4 (hostname charset) or a well-formed IPv6 literal; never an option or `user@`. */
export function validSshHost(h: string): boolean {
  if (h.startsWith("-") || h.includes("@")) return false;
  return SSH_HOSTNAME_RE.test(h) || isIpv6Literal(h);
}

/** `[user@]host[:port]` hops, comma separated (ssh -J); null = valid. */
export function jumpHostError(v: string): string | null {
  for (const raw of v.split(",")) {
    const hop = raw.trim();
    if (!hop || hop.startsWith("-") || /\s/.test(hop)) return "跳板机格式应为 [用户@]主机[:端口]，多个跳板用英文逗号分隔";
    const m = JUMP_V6_RE.exec(hop) ?? JUMP_STD_RE.exec(hop);
    if (!m) return "跳板机格式应为 [用户@]主机[:端口]，多个跳板用英文逗号分隔";
    const [, user, host, port] = m;
    if (user !== undefined && !SSH_USER_RE.test(user)) return `跳板机用户名「${user}」不合法`;
    if (!validSshHost(host)) return `跳板机主机「${host}」不合法`;
    if (!validPort(port)) return "跳板机端口须在 1–65535 之间";
  }
  return null;
}

/**
 * `excludedGpuReasons` payload: exactly one reason per masked card (keyed by physical index),
 * none for unmasked cards. A cleared field is sent explicitly as the default `hardware_fault` —
 * omitting the key would let the hub keep the stale custom reason.
 */
export function maskReasonsPayload(
  excluded: readonly number[],
  reasons: Readonly<Record<string, string | undefined>>
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const i of excluded) {
    const r = (reasons[String(i)] ?? "").trim();
    out[String(i)] = r || DEFAULT_MASK_REASON;
  }
  return out;
}
