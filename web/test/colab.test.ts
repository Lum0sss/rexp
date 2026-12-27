import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import {
  ApiError,
  cancelColabJob,
  fetchColabJobs,
  fetchColabSessions,
  fetchColabStatus,
  startColabSession,
  stopColabSession,
  submitColabJob,
} from "../src/lib/api.ts";
import {
  accountFull,
  accountOccupancy,
  acceleratorText,
  buildColabStart,
  buildColabSubmit,
  cancelBlockReason,
  ccuReadout,
  COLAB_COMMAND_MAX,
  colabCanWrite,
  colabErrorText,
  colabJobLanes,
  colabReadiness,
  concurrencyExplain,
  concurrencyLabel,
  effectiveMaxConcurrent,
  formatCcu,
  formatHours,
  JOB_PHASE,
  jobPhase,
  jobTimeText,
  maskProxyUrl,
  maskSshCommand,
  mergeColabSessions,
  MODE_LABEL,
  normalizeColabJob,
  normalizeColabSessions,
  normalizeColabStatus,
  occupancyText,
  READINESS_LABEL,
  sessionPhase,
  splitCode,
  STANDBY_GUIDE,
  stopBlockReason,
  stripProxyCredentials,
  validateColabSubmit,
} from "../src/plugins/cloud/colab-model.ts";

// Same shapes as `/api/plugins/colab/*` (rexp/hub/plugins/modules/colab.py over providers/colab.py).
// Hosts are documentation names / TEST-NET addresses only.
const ROUTE = "/api/plugins/colab";
const DOT = String.fromCharCode(0xb7);

const DISABLED = {
  id: "colab",
  enabled: false,
  configured: false,
  cliAvailable: false,
  message: "Colab provider is disabled or not registered",
};

const READY = {
  id: "colab",
  name: "Google Colab (google-colab-cli)",
  enabled: true,
  configured: true,
  cliAvailable: true,
  binary: "/opt/colab/bin/colab",
  proxyConfigured: true,
  proxyUrl: "socks5://proxy.lab.example.com:1080",
  defaultAccount: "default",
  accounts: [
    {
      name: "default",
      configDir: "/srv/colab/default",
      proxyUrl: "socks5://proxy.lab.example.com:1080",
      maxConcurrency: 2,
      minCcuBalance: 5,
      hasToken: true,
      configured: true,
    },
    { name: "backup", configDir: null, proxyUrl: null, maxConcurrency: 3, minCcuBalance: 0, hasToken: false, configured: false },
  ],
  minCcuBalance: 2,
  maxBurnRate: 4,
  maxConcurrencyPerAccount: 2,
  capabilities: { create: true },
  message: "",
  scheduler: {
    dbPath: "/srv/hub/colab_scheduler.db",
    minCcuBalance: 0,
    maxBurnRate: null,
    maxConcurrencyPerAccount: null,
    defaultIdleTimeoutSeconds: 300,
    jobsByStatus: { queued: 2, running: 1, bogus: -3 },
    runningByAccount: { default: 1 },
    pooledSessions: { busy: 1 },
  },
  usage: {
    configured: true,
    cliAvailable: true,
    account: "default",
    ccuBalance: 42.5,
    burnRatePerHour: 1.7,
    estimatedHoursRemaining: 25,
    tier: "Pro",
    checkedAt: 1767000000000,
    raw: { ccu: 42.5 },
    provider: "colab",
  },
};

const SSH_CMD =
  "env HTTP_PROXY=socks5://proxy.lab.example.com:1080 XDG_CONFIG_HOME=/srv/colab/default COLAB_CONFIG_DIR=/srv/colab/default /opt/colab/bin/colab ssh --proxy-mode -s pool-default-1a2b3c4d";

const SESSIONS = {
  configured: true,
  cliAvailable: true,
  provider: "colab",
  sessions: [
    {
      name: "pool-default-1a2b3c4d",
      account: "default",
      status: "RUNNING",
      gpu: "T4",
      tpu: null,
      highMem: false,
      runtimeId: "rt-1",
      createdAt: 1767000000,
      sshProxyCommand: SSH_CMD,
    },
    { name: "manual-a100", account: "default", status: "running", gpu: "A100", highMem: true, createdAt: "2026-12-27T08:00:00Z", sshProxyCommand: "colab ssh\n-s x" },
    { account: "default", status: "running" },
  ],
  pooledSessions: [
    {
      name: "pool-default-1a2b3c4d",
      account: "default",
      gpu: "T4",
      tpu: null,
      highMem: false,
      status: "busy",
      activeJobId: "colab-aaaaaaaaaaaa",
      idleTimeoutSeconds: 300,
      createdAt: 1767000000000,
      lastUsedAt: 1767000100000,
      stoppedAt: null,
    },
    {
      name: "pool-default-old",
      account: "default",
      gpu: "L4",
      highMem: false,
      status: "stopped",
      activeJobId: null,
      idleTimeoutSeconds: 300,
      createdAt: 1766000000000,
      lastUsedAt: 1766000100000,
      stoppedAt: 1766000200000,
    },
  ],
  accountErrors: { backup: "Colab OAuth token not configured" },
};

const NOW = 1767000600000;
const JOB = {
  jobId: "colab-aaaaaaaaaaaa",
  name: "train-small",
  mode: "pooled",
  account: "default",
  gpu: "T4",
  tpu: null,
  highMem: false,
  sessionName: "pool-default-1a2b3c4d",
  script: null,
  command: "python train.py --epochs 3",
  args: [],
  status: "running",
  exitCode: null,
  error: null,
  ccuBalanceAtSubmit: 42.5,
  idleTimeoutSeconds: 300,
  minCcuBalance: 5,
  maxBurnRate: 4,
  createdAt: NOW - 4_000_000,
  startedAt: NOW - 3_900_000,
  finishedAt: null,
  updatedAt: NOW - 1000,
  submittedBy: "alice",
};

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

function hubError(status, code, message) {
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

// ── /status ───────────────────────────────────────────────────────────────────

test("fetchColabStatus: disabled provider (the --mock Hub) normalises to a quiet, fully-defaulted status", async () => {
  mockFetch(200, DISABLED);
  const s = await fetchColabStatus();
  assert.equal(calls[0].url, `${ROUTE}/status`);
  assert.equal(calls[0].init.method, undefined, "a plain GET");
  assert.equal(s.enabled, false);
  assert.equal(s.configured, false);
  assert.equal(s.cliAvailable, false);
  assert.deepEqual(s.accounts, []);
  assert.equal(s.scheduler, null);
  assert.equal(s.usage, null);
  assert.equal(colabReadiness(s), "disabled");
});

test("fetchColabStatus: includeUsage, accounts, scheduler and usage; Hub filesystem paths are dropped", async () => {
  mockFetch(200, READY);
  const s = await fetchColabStatus({ includeUsage: true });
  assert.equal(calls[0].url, `${ROUTE}/status?includeUsage=true`);
  assert.equal(colabReadiness(s), "ready");
  assert.equal(s.defaultAccount, "default");
  assert.equal(s.proxyUrl, "socks5://proxy.lab.example.com:1080");
  assert.deepEqual(s.accounts[0], {
    name: "default",
    proxyUrl: "socks5://proxy.lab.example.com:1080",
    maxConcurrency: 2,
    minCcuBalance: 5,
    hasToken: true,
    configured: true,
  });
  assert.equal(s.accounts[1].hasToken, false);
  assert.equal(s.scheduler.defaultIdleTimeoutSeconds, 300);
  assert.deepEqual(s.scheduler.jobsByStatus, { queued: 2, running: 1 }, "negative counts dropped");
  assert.equal(s.usage.ccuBalance, 42.5);
  assert.equal(s.usage.tier, "Pro");
  const flat = JSON.stringify(s);
  assert.equal(flat.includes("/srv/"), false, "configDir / dbPath never reach the UI state");
  assert.equal(flat.includes("/opt/colab"), false, "the resolved CLI path is not kept either");
});

test("fetchColabStatus: a Hub without the colab module resolves null; real failures reject with the Hub code", async () => {
  for (const code of [404, 405, 501]) {
    mockFetch(code, { error: "Not Found" });
    assert.equal(await fetchColabStatus(), null, String(code));
  }
  mockFetch(503, hubError(503, "COLAB_UNAVAILABLE", "Colab provider is disabled or not registered"));
  const err = await rejects(fetchColabStatus());
  assert.ok(err instanceof ApiError);
  assert.equal(err.status, 503);
  assert.equal(err.code, "COLAB_UNAVAILABLE");
});

test("normalizeColabStatus: credentials in any proxy URL never survive; junk input is a disabled status", () => {
  const s = normalizeColabStatus({
    ...READY,
    proxyUrl: "http://alice:pw-in-url@proxy.lab.example.com:3128",
    accounts: [{ ...READY.accounts[0], proxyUrl: "socks5://bob:pw@proxy.lab.example.com:1080" }, { name: "" }, null],
  });
  const flat = JSON.stringify(s);
  for (const secret of ["alice", "pw-in-url", "bob:", ":pw@"]) assert.equal(flat.includes(secret), false, secret);
  assert.equal(s.accounts.length, 1, "nameless / non-object accounts dropped");
  assert.equal(stripProxyCredentials("socks5://u:p@h.example.com:1"), "socks5://h.example.com:1");
  assert.equal(stripProxyCredentials("http://h.example.com\nx"), null);
  for (const junk of [null, undefined, "x", 3, []]) {
    const d = normalizeColabStatus(junk);
    assert.equal(d.enabled, false);
    assert.equal(d.maxBurnRate, null);
  }
});

// ── /sessions + /jobs ─────────────────────────────────────────────────────────

test("fetchColabSessions: live + pooled, timestamps to ms, unsafe ssh commands dropped, per-account errors kept", async () => {
  mockFetch(200, SESSIONS);
  const r = await fetchColabSessions();
  assert.equal(calls[0].url, `${ROUTE}/sessions`);
  assert.equal(r.sessions.length, 2, "a nameless live session is dropped");
  assert.equal(r.sessions[0].status, "running", "status lower-cased");
  assert.equal(r.sessions[0].createdAt, 1767000000000, "CLI seconds become ms");
  assert.equal(r.sessions[1].createdAt, Date.parse("2026-12-27T08:00:00Z"));
  assert.equal(r.sessions[0].sshProxyCommand, SSH_CMD);
  assert.equal(r.sessions[1].sshProxyCommand, null, "a command with a newline is never offered for copy");
  assert.equal(r.pooledSessions.length, 2);
  assert.equal(r.pooledSessions[0].activeJobId, "colab-aaaaaaaaaaaa");
  assert.deepEqual(r.accountErrors, { backup: "Colab OAuth token not configured" });
});

test("fetchColabJobs: limit clamped to 1..500, rows normalised", async () => {
  mockFetch(200, { jobs: [JOB, { jobId: "colab-b", status: "QUEUED", exitCode: 1.5, mode: "weird" }, { name: "no id" }], total: 3 });
  const jobs = await fetchColabJobs({ limit: 40 });
  assert.equal(calls[0].url, `${ROUTE}/jobs?limit=40`);
  assert.equal(jobs.length, 2);
  assert.equal(jobs[0].mode, "pooled");
  assert.equal(jobs[1].status, "queued");
  assert.equal(jobs[1].mode, "ephemeral", "unknown modes fall back to ephemeral");
  assert.equal(jobs[1].exitCode, null, "a non-integer exit code is not shown");
  assert.equal(jobs[1].name, "colab-b", "a nameless job is labelled by its id");
  mockFetch(200, { jobs: [] });
  await fetchColabJobs({ limit: 0 });
  assert.equal(calls[0].url, `${ROUTE}/jobs?limit=1`);
  await fetchColabJobs({ limit: 9999 });
  assert.equal(calls[1].url, `${ROUTE}/jobs?limit=500`);
});

// ── Writes ────────────────────────────────────────────────────────────────────

test("startColabSession: POSTs the payload and returns the new runtime; refusals keep their code", async () => {
  mockFetch(200, { ok: true, provider: "colab", account: "default", name: "s-1", status: "running", gpu: "T4", highMem: false, sshProxyCommand: SSH_CMD });
  const s = await startColabSession(buildColabStart({ gpu: "T4", account: "default", highMem: false, pooled: true }));
  assert.equal(calls[0].url, `${ROUTE}/sessions`);
  assert.equal(calls[0].init.method, "POST");
  assert.deepEqual(bodyOf(), { gpu: "T4", account: "default", pooled: true });
  assert.equal(s.name, "s-1");
  mockFetch(200, { ok: true, account: "default" });
  assert.equal((await rejects(startColabSession({}))).code, "NO_SESSION");
  mockFetch(409, hubError(409, "CONCURRENCY_LIMIT_EXCEEDED", "Account 'default' already has 1/1 active session(s)/job(s)"));
  const err = await rejects(startColabSession({ account: "default" }));
  assert.equal(err.code, "CONCURRENCY_LIMIT_EXCEEDED");
  assert.equal(colabErrorText(err), "账号并发已满：Account 'default' already has 1/1 active session(s)/job(s)");
});

test("stopColabSession: always confirm=true, name URL-encoded, account only when known", async () => {
  mockFetch(200, { ok: true, provider: "colab", account: "default", name: "pool-a", status: "stopped" });
  const r = await stopColabSession("pool-a", { account: "default" });
  assert.equal(calls[0].url, `${ROUTE}/sessions/pool-a/stop`);
  assert.deepEqual(bodyOf(), { confirm: true, account: "default" });
  assert.deepEqual(r, { name: "pool-a", account: "default", status: "stopped" });
  await stopColabSession("odd name/x", { account: null });
  assert.equal(calls[1].url, `${ROUTE}/sessions/odd%20name%2Fx/stop`);
  assert.deepEqual(bodyOf(1), { confirm: true });
  mockFetch(409, hubError(409, "SESSION_BUSY", "Colab session 'pool-a' is busy with an active job; cancel the job before stopping"));
  assert.equal(colabErrorText(await rejects(stopColabSession("pool-a"))).startsWith("会话正在执行任务，先取消该任务再停止："), true);
  mockFetch(403, hubError(403, "FORBIDDEN", "Only an admin or the session owner can stop this Colab session"));
  assert.equal((await rejects(stopColabSession("pool-a"))).code, "FORBIDDEN");
});

test("submitColabJob: body omits empty GPU / account; envelope refusals and missing jobs reject", async () => {
  mockFetch(200, { ok: true, job: { ...JOB, status: "queued", startedAt: null } });
  const payload = buildColabSubmit({ mode: "pooled", command: "  nvidia-smi  ", gpu: "", account: " " });
  assert.deepEqual(payload, { mode: "pooled", command: "nvidia-smi" });
  const job = await submitColabJob(payload);
  assert.equal(calls[0].url, `${ROUTE}/jobs/submit`);
  assert.deepEqual(bodyOf(), { mode: "pooled", command: "nvidia-smi" });
  assert.equal(job.status, "queued");
  mockFetch(200, { ok: false, message: "nope" });
  assert.equal((await rejects(submitColabJob(payload))).message, "nope");
  mockFetch(200, { ok: true });
  assert.equal((await rejects(submitColabJob(payload))).code, "NO_JOB");
  mockFetch(409, hubError(409, "CCU_GUARD_REJECTED", "CCU balance (1.00) for account 'default' is below minimum guard (5.00)"));
  assert.equal(colabErrorText(await rejects(submitColabJob(payload))).startsWith("CCU 守卫拒绝："), true);
});

test("cancelColabJob: always confirm=true, optional stopSession, alreadyTerminal mapped", async () => {
  mockFetch(200, { ok: true, alreadyTerminal: false, job: { ...JOB, status: "cancelled" } });
  const r = await cancelColabJob("colab-aaaaaaaaaaaa");
  assert.equal(calls[0].url, `${ROUTE}/jobs/colab-aaaaaaaaaaaa/cancel`);
  assert.deepEqual(bodyOf(), { confirm: true });
  assert.equal(r.alreadyTerminal, false);
  assert.equal(r.job.status, "cancelled");
  await cancelColabJob("colab-aaaaaaaaaaaa", { stopSession: true });
  assert.deepEqual(bodyOf(1), { confirm: true, stopSession: true });
  mockFetch(200, { ok: true, alreadyTerminal: true, job: { ...JOB, status: "completed" } });
  assert.equal((await cancelColabJob("x")).alreadyTerminal, true);
});

// ── Readiness, standby guidance, configured per-account concurrency ──────────

test("colabReadiness: disabled → no CLI → no OAuth → ready, each with calm actionable guidance", () => {
  assert.equal(colabReadiness({ enabled: false, cliAvailable: true, configured: true }), "disabled");
  assert.equal(colabReadiness({ enabled: true, cliAvailable: false, configured: false }), "no-cli");
  assert.equal(colabReadiness({ enabled: true, cliAvailable: true, configured: false }), "no-oauth");
  assert.equal(colabReadiness({ enabled: true, cliAvailable: true, configured: true }), "ready");
  assert.match(STANDBY_GUIDE.disabled.steps[0], /plugins\.providers\.colab\.enabled: true/);
  assert.match(STANDBY_GUIDE["no-cli"].steps.join(" "), /COLAB_CLI_BIN/);
  assert.match(STANDBY_GUIDE["no-oauth"].steps.join(" "), /COLAB_OAUTH_TOKEN/);
  for (const g of Object.values(STANDBY_GUIDE)) {
    assert.equal(/错误|失败|error/i.test(g.title + g.detail), false, "standby is not presented as an error");
  }
  assert.deepEqual(splitCode("在 `plugins.yaml` 中"), [
    { code: false, text: "在 " },
    { code: true, text: "plugins.yaml" },
    { code: false, text: " 中" },
  ]);
});

test("concurrency label: rendered from the configured limit, never a built-in number", () => {
  for (const k of [1, 2, 3, 8]) {
    assert.equal(concurrencyLabel(k), `每账号并发上限 ${k}`);
    assert.ok(concurrencyExplain(k).includes(`最多同时保持 ${k} 个活动运行时`), String(k));
  }
  assert.equal(concurrencyLabel(2.9), "每账号并发上限 2", "integer limits only");
  for (const none of [null, undefined, 0, -1, Number.NaN]) {
    assert.equal(concurrencyLabel(none), "每账号并发上限未上报", String(none));
    assert.match(concurrencyExplain(none), /未上报/);
    assert.doesNotMatch(concurrencyExplain(none), /\d+ 个活动运行时/, "no number is claimed when none is configured");
  }
  for (const k of [null, 1, 2, 5]) assert.doesNotMatch(concurrencyLabel(k), /maxConcurrent=/);
});

test("effectiveMaxConcurrent: status.maxConcurrencyPerAccount / account limit, tightened by the scheduler cap", () => {
  const s = normalizeColabStatus(READY);
  assert.equal(effectiveMaxConcurrent(s), 2, "default account: its configured maxConcurrency");
  assert.equal(effectiveMaxConcurrent(s, "backup"), 3, "account limit when the module sets none");
  const capped = normalizeColabStatus({ ...READY, scheduler: { ...READY.scheduler, maxConcurrencyPerAccount: 1 } });
  assert.equal(effectiveMaxConcurrent(capped, "backup"), 1, "module cap tightens the account limit");
  const loose = normalizeColabStatus({ ...READY, scheduler: { ...READY.scheduler, maxConcurrencyPerAccount: 5 } });
  assert.equal(effectiveMaxConcurrent(loose, "backup"), 3, "the stricter of the two wins");
  const older = normalizeColabStatus({ ...READY, maxConcurrencyPerAccount: 4, accounts: [{ name: "default", hasToken: true }] });
  assert.equal(older.accounts[0].maxConcurrency, null, "no invented per-account default");
  assert.equal(effectiveMaxConcurrent(older), 4, "an account without its own limit inherits status.maxConcurrencyPerAccount");
  assert.equal(effectiveMaxConcurrent(older, "missing"), 4, "an unknown account still gets the provider setting");
  assert.equal(effectiveMaxConcurrent(normalizeColabStatus(DISABLED)), null, "nothing reported: null, not a guess");
  const moduleOnly = normalizeColabStatus({ enabled: true, scheduler: { maxConcurrencyPerAccount: 2 } });
  assert.equal(effectiveMaxConcurrent(moduleOnly), 2, "only the scheduler cap is known");
});

test("accountOccupancy: live runtimes against the configured limit plus queued jobs per account", () => {
  const s = normalizeColabStatus(READY);
  const views = mergeColabSessions(normalizeColabSessions(SESSIONS).sessions, normalizeColabSessions(SESSIONS).pooledSessions).active;
  const occ = accountOccupancy(s, views, [{ account: "default", status: "queued" }, { account: "default", status: "running" }]);
  assert.deepEqual(occ, [
    { name: "default", hasToken: true, active: 2, limit: 2, queued: 1 },
    { name: "backup", hasToken: false, active: 0, limit: 3, queued: 0 },
  ]);
  assert.equal(occupancyText(occ[0]), "已占 2/2");
  assert.equal(occupancyText(occ[1]), "已占 0/3");
  assert.equal(occupancyText({ active: 1, limit: null }), "已占 1", "no limit reported: only the count");
  assert.equal(accountFull(occ[0]), true);
  assert.equal(accountFull(occ[1]), false);
  assert.equal(accountFull({ active: 9, limit: null }), false, "unknown limit is never reported as full");
  assert.equal(accountFull(undefined), false);
});

// ── Sessions ──────────────────────────────────────────────────────────────────

test("mergeColabSessions: one row per runtime, pooled state wins, ssh from the CLI, owner from the active job", () => {
  const r = normalizeColabSessions(SESSIONS);
  const jobs = [normalizeColabJob(JOB)];
  const { active, stoppedCount } = mergeColabSessions(r.sessions, r.pooledSessions, jobs);
  assert.equal(stoppedCount, 1, "the stopped pooled runtime is only counted");
  assert.deepEqual(
    active.map((v) => v.name),
    ["pool-default-1a2b3c4d", "manual-a100"],
    "busy first"
  );
  const pool = active[0];
  assert.equal(pool.status, "busy");
  assert.equal(pool.pooled, true);
  assert.equal(pool.live, true);
  assert.equal(pool.sshProxyCommand, SSH_CMD);
  assert.equal(pool.owner, "alice");
  assert.equal(pool.ownerKind, "job");
  const manual = active[1];
  assert.equal(manual.pooled, false);
  assert.equal(manual.owner, null);
  assert.equal(acceleratorText(manual), "A100 High-RAM");
  assert.equal(acceleratorText({ gpu: null, tpu: "v5e", highMem: false }), "TPU v5e");
  assert.equal(acceleratorText({ gpu: null, tpu: null, highMem: false }), "CPU");
  const withCreator = mergeColabSessions([{ ...r.sessions[1], createdBy: "bob" }], [], []).active[0];
  assert.equal(withCreator.owner, "bob");
  assert.equal(withCreator.ownerKind, "creator");
});

test("sessionPhase / jobPhase: every state carries a label (never colour alone)", () => {
  assert.deepEqual(sessionPhase("busy"), { tone: "accent", label: "执行任务中", busy: true, stopped: false });
  assert.equal(sessionPhase("ready").label, "空闲可复用");
  assert.equal(sessionPhase("RUNNING").tone, "ok");
  assert.equal(sessionPhase("stopping").tone, "warn");
  assert.equal(sessionPhase("stopped").stopped, true);
  assert.equal(sessionPhase("error").tone, "crit");
  assert.equal(sessionPhase("").label, "未知");
  assert.equal(jobPhase("failed").tone, "crit");
  assert.equal(jobPhase("queued").label, "排队中");
  assert.equal(jobPhase("mystery").label, "mystery");
});

test("maskSshCommand: env assignments and the absolute CLI path hidden, the colab ssh part readable", () => {
  const shown = maskSshCommand(SSH_CMD);
  assert.equal(shown, "… colab ssh --proxy-mode -s pool-default-1a2b3c4d");
  assert.equal(shown.includes("/srv/"), false);
  assert.equal(shown.includes("proxy.lab"), false);
  assert.equal(maskSshCommand("/usr/bin/python3 /opt/colab/colab.py ssh --proxy-mode -s x"), "… colab ssh --proxy-mode -s x");
  assert.equal(maskSshCommand("colab ssh --proxy-mode -s x"), "colab ssh --proxy-mode -s x");
  assert.equal(maskSshCommand("weird http://u:p@h.example.com"), "weird http://***@h.example.com");
  assert.equal(maskSshCommand(null), "");
});

test("maskProxyUrl: no credentials, host partly masked", () => {
  assert.equal(maskProxyUrl("socks5://203.0.113.7:1080"), "socks5://203.*.*.7:1080");
  assert.equal(maskProxyUrl("http://u:p@proxy.corp.example.com:3128"), "http://proxy.***.com:3128");
  assert.equal(maskProxyUrl("http://example.com"), "http://e***.com");
  assert.equal(maskProxyUrl("socks5h://localhost:9050"), "socks5h://localhost:9050");
  assert.equal(maskProxyUrl("http://[2001:db8::1]:8080"), "http://[…]:8080");
  assert.equal(maskProxyUrl(null), null);
});

test("permissions: viewers read only; stop blocked while busy or for a known non-owner", () => {
  const admin = { id: "root", role: "admin" };
  const alice = { id: "alice", role: "writer" };
  const viewer = { id: "v", role: "viewer" };
  assert.equal(colabCanWrite(alice), true);
  assert.equal(colabCanWrite(viewer), false);
  assert.equal(colabCanWrite(null), false);
  const base = { status: "ready", activeJobId: null, owner: "bob", ownerKind: "creator" };
  assert.equal(stopBlockReason(base, viewer), "只读账号不能停止会话");
  assert.equal(stopBlockReason({ ...base, status: "busy" }, admin), "会话正在执行任务，先取消该任务");
  assert.equal(stopBlockReason(base, alice), "只有管理员或会话创建者可以停止");
  assert.equal(stopBlockReason(base, admin), null);
  assert.equal(stopBlockReason({ ...base, owner: "alice" }, alice), null);
  assert.equal(stopBlockReason({ ...base, ownerKind: "job" }, alice), null, "a job submitter is not the creator: the Hub decides");
  assert.equal(stopBlockReason({ ...base, status: "stopping" }, admin), "会话已在停止");
  assert.equal(cancelBlockReason({ status: "running" }, alice), null);
  assert.equal(cancelBlockReason({ status: "completed" }, alice), "任务已结束");
  assert.equal(cancelBlockReason({ status: "queued" }, viewer), "只读账号不能取消任务");
});

// ── Jobs ──────────────────────────────────────────────────────────────────────

test("colabJobLanes: running newest first, queued FIFO with per-account positions, recent bounded", () => {
  const j = (id, status, account, t) =>
    normalizeColabJob({ jobId: id, status, account, createdAt: t, startedAt: t, finishedAt: status === "completed" ? t : null, updatedAt: t });
  const lanes = colabJobLanes(
    [
      j("q2", "queued", "default", 300),
      j("q1", "queued", "default", 100),
      j("qb", "queued", "backup", 200),
      j("r1", "running", "default", 50),
      j("r2", "running", "backup", 80),
      ...Array.from({ length: 8 }, (_, i) => j(`d${i}`, "completed", "default", 1000 + i)),
    ],
    6
  );
  assert.deepEqual(lanes.running.map((x) => x.jobId), ["r2", "r1"]);
  assert.deepEqual(lanes.queued.map((x) => x.jobId), ["q1", "qb", "q2"]);
  assert.deepEqual(lanes.queuePosition, { q1: 1, qb: 1, q2: 2 });
  assert.equal(lanes.recent.length, 6);
  assert.equal(lanes.recent[0].jobId, "d7");
});

test("jobTimeText: queued / running / ended on the Hub clock", () => {
  assert.equal(jobTimeText({ status: "queued", createdAt: NOW - 180_000, startedAt: null, finishedAt: null, updatedAt: null }, NOW), "已排队 3m");
  assert.equal(jobTimeText({ status: "running", createdAt: null, startedAt: NOW - 3_900_000, finishedAt: null, updatedAt: null }, NOW), "已运行 1h 5m");
  assert.equal(
    jobTimeText({ status: "completed", createdAt: null, startedAt: NOW - 1_020_000, finishedAt: NOW - 300_000, updatedAt: null }, NOW),
    "5m 前结束，用时 12m"
  );
  assert.equal(jobTimeText({ status: "failed", createdAt: null, startedAt: null, finishedAt: null, updatedAt: null }, NOW), "已结束");
});

// ── CCU ───────────────────────────────────────────────────────────────────────

test("ccuReadout: balance, hours, strictest burn ceiling, low / over guards", () => {
  const r = ccuReadout(normalizeColabStatus(READY));
  assert.equal(r.balance, 42.5);
  assert.equal(r.burn, 1.7);
  assert.equal(r.hours, 25);
  assert.equal(r.maxBurn, 4);
  assert.ok(Math.abs(r.burnRatio - 0.425) < 1e-9);
  assert.equal(r.minBalance, 5, "the account guard is the strictest");
  assert.equal(r.low, false);
  assert.equal(r.over, false);
  const hot = ccuReadout(
    normalizeColabStatus({
      ...READY,
      scheduler: { ...READY.scheduler, maxBurnRate: 1.5 },
      usage: { ...READY.usage, ccuBalance: 3, burnRatePerHour: 2, estimatedHoursRemaining: null },
    })
  );
  assert.equal(hot.maxBurn, 1.5, "module ceiling tighter than the provider's");
  assert.equal(hot.over, true);
  assert.equal(hot.low, true);
  assert.equal(hot.hours, 1.5, "derived from balance / burn when the Hub sends none");
  const none = ccuReadout(normalizeColabStatus({ ...READY, usage: undefined, maxBurnRate: null }));
  assert.equal(none.balance, null);
  assert.equal(none.burnRatio, null);
  assert.equal(formatCcu(42.54), "42.5");
  assert.equal(formatCcu(250.4), "250");
  assert.equal(formatCcu(12345), "12,345");
  assert.equal(formatCcu(null), "—");
  assert.equal(formatHours(0.25), "15 分钟");
  assert.equal(formatHours(25), "25.0 小时");
  assert.equal(formatHours(72), "3.0 天");
  assert.equal(formatHours(null), "—");
});

// ── Forms + errors ────────────────────────────────────────────────────────────

test("validateColabSubmit: command required and bounded; GPU / account follow the Hub identifier rules", () => {
  const ok = { mode: "pooled", command: "nvidia-smi", gpu: "T4", account: "default" };
  assert.deepEqual(validateColabSubmit(ok), {});
  assert.equal(validateColabSubmit({ ...ok, command: "  " }).command, "请输入要执行的 Shell 命令");
  assert.equal(validateColabSubmit({ ...ok, mode: "ephemeral", command: "" }).command, "请输入要运行的 Python 代码");
  assert.match(validateColabSubmit({ ...ok, command: "x".repeat(COLAB_COMMAND_MAX + 1) }).command, /不超过/);
  assert.ok(validateColabSubmit({ ...ok, gpu: "T4; rm -rf /" }).gpu);
  assert.ok(validateColabSubmit({ ...ok, account: "-bad" }).account);
  assert.deepEqual(validateColabSubmit({ ...ok, gpu: "", account: "" }), {}, "empty = CPU / default account");
  assert.deepEqual(buildColabStart({ gpu: "", account: "", highMem: true, pooled: false }), { highMem: true, pooled: false });
});

test("colabErrorText: Hub codes become a short readable head; unknown codes keep the message", () => {
  assert.equal(colabErrorText(new ApiError("Colab provider is disabled or not registered", 503, "COLAB_UNAVAILABLE")), "Colab 不可用：Colab provider is disabled or not registered");
  assert.equal(colabErrorText(new ApiError("boom", 502, "COLAB_CLI_ERROR")), "colab CLI 执行失败：boom");
  assert.equal(colabErrorText(new ApiError("plain", 500)), "plain");
  assert.equal(colabErrorText(new ApiError("", 403, "FORBIDDEN")), "无权限");
  assert.equal(colabErrorText(null), "请求失败");
});

// ── ui-design: no middle dot anywhere in the Colab copy ──────────────────────

test("no U+00B7 middle dot in any Colab label, guide, explanation or formatted text", () => {
  const texts = [
    ...Object.values(READINESS_LABEL),
    ...Object.values(MODE_LABEL),
    ...Object.values(JOB_PHASE).map((p) => p.label),
    ...Object.values(STANDBY_GUIDE).flatMap((g) => [g.title, g.detail, ...g.steps]),
    ...[null, 1, 2, 4].flatMap((n) => [concurrencyLabel(n), concurrencyExplain(n)]),
    occupancyText({ active: 1, limit: 2 }),
    occupancyText({ active: 1, limit: null }),
    ...["busy", "ready", "idle", "running", "stopping", "starting", "stopped", "error", "x"].map((s) => sessionPhase(s).label),
    jobTimeText({ status: "completed", createdAt: null, startedAt: NOW - 1_020_000, finishedAt: NOW - 300_000, updatedAt: null }, NOW),
    colabErrorText(new ApiError("m", 409, "SESSION_BUSY")),
    maskSshCommand(SSH_CMD),
    formatHours(3),
  ];
  for (const t of texts) assert.equal(t.includes(DOT), false, t);
});
