import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import { ApiError, createApiKey, listApiKeys, normalizeApiKey, revokeApiKey } from "../src/lib/api.ts";
import {
  claudeMcpCommand,
  cleanKeyName,
  EXPIRY_DAYS,
  KEY_NAME_MAX,
  keyAccess,
  keyExpiry,
  keyNameValid,
  keyRole,
  keyRoleLabel,
  keyUsable,
} from "../src/plugins/system/api-keys-model.ts";

// Same shapes as `/api/plugins/account-bindings/api-keys` (rexp/hub/plugins/modules/account_bindings.py).
const ROUTE = "/api/plugins/account-bindings/api-keys";
const SECRET = `rexp_${"ab".repeat(24)}`;
const ROW = {
  id: "key_0123456789abcdef",
  authSubject: "alice",
  authProvider: "forward-auth",
  name: "laptop-claude",
  keyPrefix: SECRET.slice(0, 12),
  role: "writer",
  createdAt: "2026-12-01T08:00:00+00:00",
  expiresAt: null,
  lastUsedAt: "2026-12-20T08:00:00+00:00",
  revokedAt: null,
};

const realFetch = globalThis.fetch;
let calls = [];

/** Replace `fetch` with a stub answering `status` + JSON `body` (or raw text), recording every call. */
function mockFetch(status, body) {
  calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return new Response(text, { status, headers: { "Content-Type": "application/json" } });
  };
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

// ── normalizeApiKey ───────────────────────────────────────────────────────────

test("normalizeApiKey: full row keeps owner and expiry, never the plaintext", () => {
  const k = normalizeApiKey({ ...ROW, expiresAt: "2027-03-01T08:00:00+00:00", apiKey: SECRET });
  assert.deepEqual(k, {
    id: ROW.id,
    name: "laptop-claude",
    keyPrefix: ROW.keyPrefix,
    role: "writer",
    createdAt: ROW.createdAt,
    lastUsedAt: ROW.lastUsedAt,
    revokedAt: null,
    expiresAt: "2027-03-01T08:00:00+00:00",
    authSubject: "alice",
  });
  assert.equal("apiKey" in k, false);
});

test("normalizeApiKey: fail-closed defaults for older / partial Hubs", () => {
  const k = normalizeApiKey({ id: " key_1 " });
  assert.equal(k.id, "key_1");
  assert.equal(k.name, "key_1", "a nameless key is labelled by its id");
  assert.equal(k.role, "viewer", "an absent role never reads as writer");
  assert.equal(k.expiresAt, null);
  assert.equal(k.lastUsedAt, null);
  assert.equal("authSubject" in k, false);
  assert.equal(normalizeApiKey({ id: "k", role: " ADMIN " }).role, "admin");
  assert.equal(normalizeApiKey({ id: "k", role: 3 }).role, "viewer");
  for (const bad of [null, undefined, "key_1", 7, [], [ROW], {}, { id: "  " }, { id: 5 }]) {
    assert.equal(normalizeApiKey(bad), null, JSON.stringify(bad));
  }
});

// ── listApiKeys ───────────────────────────────────────────────────────────────

test("listApiKeys: own keys by default, ?all=1 for the admin view, junk rows dropped", async () => {
  mockFetch(200, { ok: true, apiKeys: [ROW, { name: "no id" }, null, { ...ROW, id: "key_2", authSubject: "bob" }] });
  const mine = await listApiKeys();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, ROUTE);
  assert.equal(calls[0].init.method, undefined, "GET");
  assert.equal(calls[0].init.credentials, "include");
  assert.deepEqual(mine.map((k) => k.id), [ROW.id, "key_2"]);

  // `calls` accumulates across the three reads of this one mock.
  await listApiKeys({ all: true });
  assert.equal(calls.length, 2);
  assert.equal(calls[1].url, `${ROUTE}?all=1`);
  await listApiKeys({ all: false });
  assert.equal(calls.length, 3);
  assert.equal(calls[2].url, ROUTE);
});

test("listApiKeys: a missing list is empty; ok:false and HTTP errors reject with ApiError", async () => {
  mockFetch(200, { ok: true });
  assert.deepEqual(await listApiKeys(), []);

  mockFetch(200, { ok: false, message: "store offline" });
  const refused = await rejects(listApiKeys());
  assert.ok(refused instanceof ApiError);
  assert.equal(refused.message, "store offline");

  mockFetch(404, { error: "Not Found" });
  const absent = await rejects(listApiKeys());
  assert.ok(absent instanceof ApiError);
  assert.equal(absent.status, 404, "the UI maps 404 / 405 / 501 to 'no API-key routes on this Hub'");

  mockFetch(403, { error: "Admin role required", errorDetail: { code: "FORBIDDEN", message: "Admin role required" } });
  const forbidden = await rejects(listApiKeys({ all: true }));
  assert.equal(forbidden.status, 403);
  assert.equal(forbidden.code, "FORBIDDEN");
});

// ── createApiKey ──────────────────────────────────────────────────────────────

test("createApiKey: POST { name } without expiry, plaintext returned once", async () => {
  mockFetch(200, { ok: true, apiKey: { ...ROW, apiKey: SECRET } });
  const created = await createApiKey("laptop-claude");
  assert.equal(calls[0].url, ROUTE);
  assert.equal(calls[0].init.method, "POST");
  assert.equal(calls[0].init.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(calls[0].init.body), { name: "laptop-claude" });
  assert.equal(created.apiKey, SECRET);
  assert.equal(created.id, ROW.id);
  assert.equal(created.authSubject, "alice");

  mockFetch(200, { ok: true, apiKey: { ...ROW, apiKey: SECRET } });
  await createApiKey("x", { expiresInDays: null });
  assert.deepEqual(JSON.parse(calls[0].init.body), { name: "x" }, "never-expiring keys do not send the field (older Hubs)");
});

test("createApiKey: expiresInDays is sent as an integer and must be 1..365", async () => {
  mockFetch(200, { ok: true, apiKey: { ...ROW, expiresAt: "2027-01-26T08:00:00+00:00", apiKey: SECRET } });
  const created = await createApiKey("ci", { expiresInDays: 30 });
  assert.deepEqual(JSON.parse(calls[0].init.body), { name: "ci", expiresInDays: 30 });
  assert.equal(created.expiresAt, "2027-01-26T08:00:00+00:00");
  for (const days of Object.values(EXPIRY_DAYS)) {
    if (days === null) continue;
    mockFetch(200, { ok: true, apiKey: { ...ROW, apiKey: SECRET } });
    await createApiKey("ci", { expiresInDays: days });
    assert.equal(JSON.parse(calls[0].init.body).expiresInDays, days);
  }
  for (const bad of [0, -1, 366, 1.5, Number.NaN, Infinity]) {
    mockFetch(200, { ok: true, apiKey: { ...ROW, apiKey: SECRET } });
    const err = await rejects(createApiKey("ci", { expiresInDays: bad }));
    assert.ok(err instanceof ApiError, String(bad));
    assert.equal(err.code, "INVALID_EXPIRES");
    assert.equal(calls.length, 0, `nothing is sent for expiresInDays=${bad}`);
  }
});

test("createApiKey: a Hub answer without the plaintext is an error; refusals keep their code", async () => {
  mockFetch(200, { ok: true, apiKey: { ...ROW } });
  const noSecret = await rejects(createApiKey("x"));
  assert.equal(noSecret.code, "NO_SECRET");

  mockFetch(200, { ok: true, apiKey: { apiKey: SECRET } });
  assert.equal((await rejects(createApiKey("x"))).code, "NO_SECRET", "a key without an id is not a key");

  const msg = "API keys require forward-auth or an authenticated session";
  mockFetch(400, { error: msg, errorDetail: { code: "AUTH_REQUIRED_FOR_API_KEY", message: msg } });
  const none = await rejects(createApiKey("x"));
  assert.equal(none.status, 400);
  assert.equal(none.code, "AUTH_REQUIRED_FOR_API_KEY");
  assert.equal(none.message, msg);
  assert.ok(!none.message.includes("rexp_"), "errors never carry a key");
});

// ── revokeApiKey ──────────────────────────────────────────────────────────────

test("revokeApiKey: DELETE with the id URL-encoded", async () => {
  mockFetch(200, { ok: true, revoked: true });
  assert.equal(await revokeApiKey("key_1/../x"), true);
  assert.equal(calls[0].url, `${ROUTE}/key_1%2F..%2Fx`);
  assert.equal(calls[0].init.method, "DELETE");
  assert.equal(calls[0].init.body, undefined);

  mockFetch(200, { ok: true, revoked: false });
  assert.equal(await revokeApiKey("key_1"), false);

  mockFetch(404, { error: "API key not found or not authorized", errorDetail: { code: "NOT_FOUND" } });
  const gone = await rejects(revokeApiKey("key_1"));
  assert.equal(gone.status, 404);

  mockFetch(403, { error: "API keys cannot revoke API keys", errorDetail: { code: "FORBIDDEN" } });
  assert.equal((await rejects(revokeApiKey("key_1"))).code, "FORBIDDEN");
});

// ── Pure model (api-keys-model.ts) ────────────────────────────────────────────

test("cleanKeyName / keyNameValid follow the Hub's validate_api_key_name", () => {
  assert.deepEqual(cleanKeyName("laptop-claude"), { value: "laptop-claude", stripped: false });
  assert.deepEqual(cleanKeyName("lap\ttop\n"), { value: "laptop", stripped: true });
  assert.deepEqual(cleanKeyName("a\u0000b\u007fc\u0085d"), { value: "abcd", stripped: true }, "C0, DEL and C1 controls");
  assert.deepEqual(cleanKeyName("evil\u202egnp.exe\u2066x\u2069\u200e\u061c"), { value: "evilgnp.exex", stripped: true }, "bidi controls");
  assert.deepEqual(cleanKeyName("实验室 笔记本"), { value: "实验室 笔记本", stripped: false });
  assert.equal(keyNameValid("  ok  "), true);
  assert.equal(keyNameValid("   "), false);
  assert.equal(keyNameValid("x".repeat(KEY_NAME_MAX)), true);
  assert.equal(keyNameValid("x".repeat(KEY_NAME_MAX + 1)), false);
  assert.equal(keyNameValid("a\u202eb"), false);
  assert.equal(KEY_NAME_MAX, 64, "same limit as the Hub");
});

test("keyRole / keyRoleLabel: only an explicit writer reads 读写; unknown roles are read-only", () => {
  assert.equal(keyRoleLabel("writer"), "读写");
  assert.equal(keyRoleLabel("admin"), "管理员");
  for (const r of ["viewer", "user", "", undefined, null, "WRITER"]) {
    assert.equal(keyRoleLabel(r), "只读", String(r));
    assert.equal(keyRole(r), "viewer");
  }
});

test("keyExpiry / keyUsable on the Hub clock", () => {
  const now = Date.parse("2027-01-01T00:00:00Z");
  assert.deepEqual(keyExpiry({ expiresAt: null }, now), { state: "never" });
  assert.deepEqual(keyExpiry({ expiresAt: "not a date" }, now), { state: "never" });
  assert.equal(keyExpiry({ expiresAt: "2027-03-01T00:00:00Z" }, now).state, "active");
  const soon = keyExpiry({ expiresAt: "2027-01-03T12:00:00Z" }, now);
  assert.equal(soon.state, "soon");
  assert.equal(soon.daysLeft, 3);
  assert.equal(keyExpiry({ expiresAt: "2026-12-31T23:59:59Z" }, now).state, "expired");
  assert.equal(keyUsable({ revokedAt: null, expiresAt: null }, now), true);
  assert.equal(keyUsable({ revokedAt: "2026-12-01T00:00:00Z", expiresAt: null }, now), false);
  assert.equal(keyUsable({ revokedAt: null, expiresAt: "2026-12-01T00:00:00Z" }, now), false);
});

test("keyAccess mirrors the Hub: none cannot mint, api-key sessions cannot mint or revoke", () => {
  assert.deepEqual(keyAccess(null), { canCreate: false, canRevoke: false, reason: "no-user" });
  assert.deepEqual(keyAccess({ strategy: "none" }), { canCreate: false, canRevoke: true, reason: "none" });
  assert.deepEqual(keyAccess({ strategy: "" }), { canCreate: false, canRevoke: true, reason: "none" });
  assert.deepEqual(keyAccess({ strategy: "API-Key" }), { canCreate: false, canRevoke: false, reason: "api-key" });
  assert.deepEqual(keyAccess({ strategy: "forward-auth" }), { canCreate: true, canRevoke: true, reason: null });
});

test("claudeMcpCommand: documented option order, URL quoted like the Hub's snippet", () => {
  assert.equal(
    claudeMcpCommand(SECRET, "https://hub.example.com/mcp"),
    `claude mcp add --transport http rexp https://hub.example.com/mcp --header "Authorization: Bearer ${SECRET}"`
  );
  assert.equal(
    claudeMcpCommand(SECRET, "https://hub.example.com/a b/mcp"),
    `claude mcp add --transport http rexp 'https://hub.example.com/a b/mcp' --header "Authorization: Bearer ${SECRET}"`
  );
  // A key outside [A-Za-z0-9_-] (never minted by the Hub) cannot break out of the quotes.
  assert.equal(
    claudeMcpCommand('x"; rm -rf ~', "https://h/mcp"),
    `claude mcp add --transport http rexp https://h/mcp --header 'Authorization: Bearer x"; rm -rf ~'`
  );
});
