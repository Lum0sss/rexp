// Pure model of the personal API key band (AiIntegrationCard → ApiKeys): name cleaning with the
// Hub's rules, role / expiry wording, who may mint or revoke in this session, and the one-click
// Claude Code MCP command. No DOM, no fetch — unit-tested under web/test/api-keys.test.ts.

import { shellQuote } from "../../lib/zone-storage-model";
import type { ApiKeyInfo, AuthUser } from "../../types";

/** Same limit as the Hub's `validate_api_key_name` (1..64 characters after trimming). */
export const KEY_NAME_MAX = 64;
/** The live `len/64` counter appears from this length on. */
export const KEY_NAME_COUNTER_AT = 48;

/**
 * Characters the Hub rejects in a key name: C0 / C1 controls, DEL, and bidi marks / embeddings /
 * overrides / isolates (they can make a name read differently from what it is).
 */
const KEY_NAME_FORBIDDEN = /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;

/** Typed / pasted name with the Hub-forbidden characters removed; `stripped` says whether any were. */
export function cleanKeyName(raw: string): { value: string; stripped: boolean } {
  const value = raw.replace(KEY_NAME_FORBIDDEN, "");
  return { value, stripped: value.length !== raw.length };
}

/** A name the Hub will accept: non-empty after trimming and at most `KEY_NAME_MAX` long. */
export function keyNameValid(name: string): boolean {
  const t = name.trim();
  return t.length > 0 && t.length <= KEY_NAME_MAX && cleanKeyName(t).value === t;
}

// ── Expiry ─────────────────────────────────────────────────────────────────

export type ExpiryChoice = "never" | "30" | "90" | "365";

/** Create-form choice → `expiresInDays` (null = never expires, the field is not sent). */
export const EXPIRY_DAYS: Readonly<Record<ExpiryChoice, number | null>> = { never: null, "30": 30, "90": 90, "365": 365 };

const DAY_MS = 86_400_000;
/** A key expiring within this window is flagged (warn wording) so its owner can rotate it. */
export const EXPIRY_SOON_MS = 7 * DAY_MS;

export function isoMs(s: string | null | undefined): number {
  const ms = s ? Date.parse(s) : NaN;
  return Number.isFinite(ms) ? ms : NaN;
}

export type KeyExpiry =
  | { state: "never" }
  | { state: "active" | "soon" | "expired"; at: number; daysLeft: number };

/** Expiry of one key against the Hub clock `now` (ms). */
export function keyExpiry(k: Pick<ApiKeyInfo, "expiresAt">, now: number): KeyExpiry {
  const at = isoMs(k.expiresAt);
  if (!Number.isFinite(at)) return { state: "never" };
  const left = at - now;
  if (left <= 0) return { state: "expired", at, daysLeft: 0 };
  return { state: left <= EXPIRY_SOON_MS ? "soon" : "active", at, daysLeft: Math.ceil(left / DAY_MS) };
}

/** Still authenticates: not revoked and not past its expiry. */
export function keyUsable(k: Pick<ApiKeyInfo, "revokedAt" | "expiresAt">, now: number): boolean {
  return !k.revokedAt && keyExpiry(k, now).state !== "expired";
}

// ── Role ───────────────────────────────────────────────────────────────────

export type KeyRole = "admin" | "writer" | "viewer";

/** The Hub only authenticates these three roles; anything else is shown as (and is at most) read-only. */
export function keyRole(role: string | null | undefined): KeyRole {
  return role === "admin" || role === "writer" ? role : "viewer";
}

export function keyRoleLabel(role: string | null | undefined): string {
  const r = keyRole(role);
  return r === "admin" ? "管理员" : r === "writer" ? "读写" : "只读";
}

// ── Who may mint / revoke in this session ──────────────────────────────────

export interface KeyAccess {
  canCreate: boolean;
  canRevoke: boolean;
  /** Why something is off: no identity yet, free-access mode, or an API-key session. */
  reason: "no-user" | "none" | "api-key" | null;
}

/**
 * Mirrors the Hub: minting needs an authenticated, non-`none`, non-`api-key` session; revoking
 * is refused only to API-key sessions (a key never manages keys).
 */
export function keyAccess(user: Pick<AuthUser, "strategy"> | null | undefined): KeyAccess {
  if (!user) return { canCreate: false, canRevoke: false, reason: "no-user" };
  const s = String(user.strategy ?? "").trim().toLowerCase() || "none";
  if (s === "api-key") return { canCreate: false, canRevoke: false, reason: "api-key" };
  if (s === "none") return { canCreate: false, canRevoke: true, reason: "none" };
  return { canCreate: true, canRevoke: true, reason: null };
}

// ── Client command ─────────────────────────────────────────────────────────

const PLAIN_SECRET = /^[A-Za-z0-9_-]+$/;

/**
 * `claude mcp add --transport http rexp <mcpUrl> --header "Authorization: Bearer <key>"`, the
 * documented form (options after `<name> <url>`, so a variadic `--header` cannot swallow them).
 * The URL is quoted like the Hub's own snippet (`shlex.quote`); a key outside `[A-Za-z0-9_-]`
 * (never minted by the Hub) is single-quoted instead of double-quoted.
 */
export function claudeMcpCommand(secret: string, mcpUrl: string): string {
  const header = `Authorization: Bearer ${secret}`;
  const quoted = PLAIN_SECRET.test(secret) ? `"${header}"` : shellQuote(header);
  return `claude mcp add --transport http rexp ${shellQuote(mcpUrl)} --header ${quoted}`;
}
