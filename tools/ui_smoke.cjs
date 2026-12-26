#!/usr/bin/env node
// UI smoke + visual regression screenshots against the Python Hub in `--mock` mode (CI only).
//
//   REXP_WEB_DIST=$PWD/web/dist .venv/bin/python -m rexp hub serve --host 127.0.0.1 --port 3800 --mock --monitoring-mode always &
//   NODE_PATH=/tmp/pw-runner/node_modules node tools/ui_smoke.cjs
//
// Captures the review screenshots (desktop 1440 + phone 390, incl. the 插件与节点 page with the AI
// integration card), asserts the layout / picker fixes, the REXP Lab Hub header, the zero-idle-GPU
// red lines (no backdrop-filter / fixed background / infinite animation) and physical GPU numbers on
// job cards, and fails on ANY console.error, page error or 4xx/5xx. Never run a frontend build
// locally — this script consumes the CI-built web/dist.
"use strict";

const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const BASE = process.env.UI_BASE || "http://127.0.0.1:3800";
const OUT = process.env.SHOT_DIR || "/tmp/shots";
const SETTLE_MS = 1800;

const errors = [];
const notes = [];

function track(page, tag) {
  page.on("pageerror", (e) => errors.push(`[${tag}] pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`[${tag}] console.error: ${m.text()}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().startsWith(BASE)) errors.push(`[${tag}] HTTP ${r.status()} ${r.url()}`);
  });
}

function check(cond, msg) {
  if (cond) notes.push(`ok  · ${msg}`);
  else errors.push(`FAIL · ${msg}`);
}

async function shot(page, name, fullPage = false) {
  const file = path.join(OUT, name);
  await page.screenshot({ path: file, fullPage });
  notes.push(`shot · ${name}`);
}

async function nav(page, index) {
  await page.locator('nav[aria-label="主导航"] button').nth(index).click();
}

async function noHorizontalOverflow(page, label) {
  const { sw, cw } = await page.evaluate(() => ({
    sw: document.documentElement.scrollWidth,
    cw: document.documentElement.clientWidth,
  }));
  check(sw <= cw, `${label}: no horizontal overflow (scrollWidth ${sw} ≤ ${cw})`);
}

async function lastRadioVisible(page, groupLabel, viewport) {
  const group = page.locator(`[role="radiogroup"][aria-label="${groupLabel}"]`).first();
  const radios = group.locator('[role="radio"]');
  const n = await radios.count();
  if (!n) return check(false, `${groupLabel}: radiogroup present`);
  const box = await radios.nth(n - 1).boundingBox();
  const clipped = await radios.nth(n - 1).evaluate((el) => {
    const label = el.querySelector(".truncate");
    return label ? label.scrollWidth > label.clientWidth + 1 : false;
  });
  check(Boolean(box) && box.x >= 0 && box.x + box.width <= viewport + 0.5, `${groupLabel}: last option inside ${viewport}px (right=${box ? Math.round(box.x + box.width) : "?"})`);
  check(!clipped, `${groupLabel}: last option label not truncated`);
}

async function radio(page, groupLabel, index) {
  await page.locator(`[role="radiogroup"][aria-label="${groupLabel}"] [role="radio"]`).nth(index).click();
}

/** Every element matching `selector` keeps its content inside its own box (no inner overflow). */
async function noInnerOverflow(page, selector, label) {
  const over = await page.locator(selector).evaluateAll((els) =>
    els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => `${el.scrollWidth}>${el.clientWidth}`)
  );
  check(over.length === 0, `${label}: content fits without horizontal scroll (${over.join(", ") || "all fit"})`);
}

/** The element's box lies fully inside the viewport width. */
async function insideViewport(page, selector, viewport, label) {
  const box = await page.locator(selector).first().boundingBox();
  check(Boolean(box) && box.x >= 0 && box.x + box.width <= viewport + 0.5, `${label}: inside ${viewport}px (right=${box ? Math.round(box.x + box.width) : "?"})`);
}

const RFC1918 = /(?<![0-9.])(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})(?![0-9.])/;

async function checkAiCard(page, tag) {
  await page.waitForSelector('[data-testid="ai-integration"] [data-testid="ai-mcp-url"]', { timeout: 15_000 });
  const url = (await page.locator('[data-testid="ai-mcp-url"]').innerText()).trim();
  check(/^https?:\/\/[^\s]+\/mcp$/.test(url), `${tag}: MCP endpoint shown (${url})`);
  const cells = await page.locator('[data-testid="ai-tool-tiers"] [data-tier]').evaluateAll((els) =>
    els.reduce((acc, el) => ({ ...acc, [el.dataset.tier]: (acc[el.dataset.tier] || 0) + 1 }), {})
  );
  check(cells.read === 7 && cells.write === 3 && cells.admin === 2, `${tag}: 12 tools as 7 read / 3 write / 2 admin cells (${JSON.stringify(cells)})`);
  check((await page.locator('[data-tier-lane="forbidden"]').getByText("云实例不可逆释放已禁止 AI 触发").count()) === 1, `${tag}: cloud release shown as forbidden for AI`);
}

/** Full-page shots: start from the top so the sticky header is not captured mid-page. */
async function toTop(page) {
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(250);
}

/** The product header is the REXP Lab Hub top bar (title and visible brand agree). */
async function brandHeader(page, tag) {
  const title = await page.title();
  const brand = page.locator("header").getByText("REXP Lab Hub", { exact: true }).first();
  const visible = (await brand.count()) > 0 && (await brand.isVisible());
  check(title.startsWith("REXP Lab Hub") && visible, `${tag}: REXP Lab Hub page header (title "${title}", brand visible ${visible})`);
}

/**
 * ui-design zero-idle-GPU red lines on the live DOM: no backdrop-filter, no fixed background
 * attachment, no infinite animation (CSS or WAAPI) — elements and their ::before / ::after.
 */
async function zeroIdleGpu(page, tag) {
  const r = await page.evaluate(() => {
    const blur = [];
    const fixed = [];
    const loops = [];
    const label = (el, pseudo) => {
      const cls = typeof el.className === "string" ? el.className.trim().split(/\s+/).slice(0, 3).join(".") : "";
      return `${el.tagName.toLowerCase()}${el.dataset && el.dataset.testid ? `[${el.dataset.testid}]` : ""}${cls ? `.${cls}` : ""}${pseudo || ""}`;
    };
    for (const el of document.querySelectorAll("*")) {
      for (const pseudo of [null, "::before", "::after"]) {
        const cs = getComputedStyle(el, pseudo);
        const bf = cs.backdropFilter || cs.webkitBackdropFilter || "none";
        if (bf !== "none") blur.push(label(el, pseudo));
        if ((cs.backgroundAttachment || "").split(",").some((v) => v.trim() === "fixed")) fixed.push(label(el, pseudo));
        if (cs.animationName !== "none" && (cs.animationIterationCount || "").split(",").some((v) => v.trim() === "infinite")) {
          loops.push(label(el, pseudo));
        }
      }
    }
    for (const a of document.getAnimations()) {
      const t = a.effect && a.effect.getTiming ? a.effect.getTiming() : null;
      if (t && t.iterations === Infinity) loops.push(`animation:${a.animationName || a.id || "waapi"}`);
    }
    return { blur, fixed, loops };
  });
  const list = (xs) => xs.slice(0, 4).join(", ") || "none";
  check(r.blur.length === 0, `${tag}: no backdrop-filter (${list(r.blur)})`);
  check(r.fixed.length === 0, `${tag}: no background-attachment: fixed (${list(r.fixed)})`);
  check(r.loops.length === 0, `${tag}: no infinite animation (${list(r.loops)})`);
}

/** A GPU job on node-kss (phys 0 = masked V100, phys 1 = 4080S = Slurm #0); appended to the sacct answer. */
const KSS_JOB_ID = "9105";
function kssHistoryJob() {
  const now = Math.floor(Date.now() / 1000);
  return {
    jobId: KSS_JOB_ID,
    name: "bench-4080s",
    user: "carol",
    account: "lab",
    partition: "zone-a",
    qos: "normal",
    state: "completed",
    slurmStates: ["COMPLETED"],
    stateReason: "",
    nodes: "node-kss",
    features: "bf16",
    cpus: 4,
    memoryMb: 8192,
    timeLimitMin: 60,
    gpuCount: 1,
    gpuType: "rtx4080s",
    allocatedGpuIndices: [0],
    submitTime: now - 5400,
    eligibleTime: now - 5400,
    startTime: now - 5390,
    endTime: now - 3600,
    elapsedSec: 1790,
    exitCode: 0,
  };
}

async function noTruncatedRadios(page, groupLabel) {
  const group = page.locator(`[role="radiogroup"][aria-label="${groupLabel}"]`).first();
  const truncated = await group.locator('[role="radio"] .truncate').evaluateAll((els) =>
    els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => el.textContent)
  );
  check(truncated.length === 0, `${groupLabel}: every option label fits (${truncated.join(", ") || "none truncated"})`);
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();

  // ── Desktop 1440 ───────────────────────────────────────────────────────────
  const desk = await browser.newContext({ viewport: { width: 1440, height: 960 }, colorScheme: "dark" });
  const page = await desk.newPage();
  track(page, "desktop");
  await page.goto(BASE, { waitUntil: "load" });
  await page.waitForSelector('[data-testid="node-card"]', { timeout: 30_000 });
  await page.waitForTimeout(SETTLE_MS + 1200); // a few SSE ticks so live values settle
  await shot(page, "desktop-1440.png", true);
  await brandHeader(page, "desktop");
  await zeroIdleGpu(page, "desktop monitor");

  // Fix #1: the power readout never wraps; no footer overflows its card.
  const power = await page.locator('[data-testid="card-power"]').evaluateAll((els) =>
    els.map((el) => Math.round(el.getBoundingClientRect().height))
  );
  check(power.length > 0 && power.every((h) => h <= 20), `card power single line at 1440 (heights ${power.join(",")})`);
  const footerOverflow = await page.locator('[data-testid="node-card"] footer').evaluateAll((els) =>
    els.filter((el) => el.scrollWidth > el.clientWidth + 1).length
  );
  check(footerOverflow === 0, `card footers fit their cards (${footerOverflow} overflowing)`);
  const cols = await page.evaluate(() => {
    const cards = [...document.querySelectorAll('[data-testid="node-card"]')];
    return new Set(cards.map((c) => Math.round(c.getBoundingClientRect().top))).size === 1 ? cards.length : -1;
  });
  check(cols === 4, `4 node cards on one row at 1440 (${cols})`);
  const faultCells = await page.locator('[data-gpu-state="fault"]').count();
  check(faultCells >= 1, `fault-masked GPU rendered with the fault mask (${faultCells})`);
  check((await page.locator('[data-testid="matrix-legend"]').count()) === 1, "matrix legend present");

  // Drawer on the host with the masked V100 + the P8 4080S.
  await page.locator('[data-testid="node-card"][data-node-id="node-kss"] header button').first().click();
  await page.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
  await page.waitForTimeout(700);
  check((await page.locator('[data-testid="drawer-tags"]').count()) === 1, "drawer capability tags present");
  check((await page.getByText("不可自动恢复").count()) >= 1, "fault card shows 不可自动恢复");
  check((await page.getByText("物理 #1 · Slurm #0").count()) >= 1, "physical → Slurm index mapping shown");
  await zeroIdleGpu(page, "desktop drawer");
  await shot(page, "desktop-drawer-overview.png");

  await page.getByRole("tab", { name: "硬件体检" }).click();
  await page.waitForSelector('[data-testid="health-tab"]', { timeout: 10_000 });
  // The hub seeds this host's report (V100 masked + 4080S idling in P8 at Gen1/4); keep it on screen.
  await page.waitForTimeout(500);
  check((await page.locator('[data-pcie-state="power-saving"]').count()) >= 1, "P8 idle link drawn as power-saving (neutral)");
  check((await page.getByText(/P8 空载节能/).count()) >= 1, "P8 空载节能 label shown");
  check((await page.locator('[aria-label="低于最大协商速率"]').count()) === 0, "no warning triangle for the idle P8 link");
  check((await page.locator('[data-testid="health-tab"] [data-excluded="true"]').count()) >= 1, "excluded GPU carries the masking explanation");
  await shot(page, "desktop-drawer.png");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(500);

  // B3: job cards name the physical GPU. The mock sacct history has no GPU job on node-kss, so
  // append one (Slurm #0 there is physical #1 — the masked V100 is physical #0).
  await page.route("**/api/plugins/jobs/history**", async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.jobs = [...(json.jobs || []).filter((j) => j.jobId !== KSS_JOB_ID), kssHistoryJob()];
    await route.fulfill({ response, json });
  });

  // Jobs & picker: require NVLink, ask for 2 cards → the 8×3090 NVLink host is the only hit.
  await nav(page, 1);
  await page.waitForSelector('[data-testid="candidate-row"]', { timeout: 15_000 });
  await page.waitForTimeout(600);
  const kssCard = page.locator(`[data-testid="job-card"][data-job-id="${KSS_JOB_ID}"]`);
  await kssCard.waitFor({ timeout: 15_000 });
  const kssText = (await kssCard.innerText()).replace(/\s+/g, " ");
  const kssGpuTitle = (await kssCard.locator('[title*="物理序号"]').first().getAttribute("title")) || "";
  check(
    /node-kss\s*·\s*GPU 1(?!\d)/.test(kssText) && !/GPU 0(?!\d)/.test(kssText),
    `node-kss job shows physical GPU 1, never the masked GPU 0 (${kssText})`
  );
  check(/Slurm 序号 0 → 物理序号 1/.test(kssGpuTitle), `node-kss job maps Slurm #0 → physical #1 (${kssGpuTitle || "no title"})`);
  check((await page.locator('[data-testid="history-warning"]').count()) === 0, "sacct history healthy: no history warning");
  await zeroIdleGpu(page, "desktop jobs");
  // Any type: the flagship's 4090 #1 really holds a rogue process the Slurm count misses → −1 is right.
  const flagAny = page.locator('[data-testid="candidate-row"][data-node="node-flagship"]');
  check((await flagAny.getAttribute("data-rogue")) === "1", `any type: flagship rogue deduction is the real one (data-rogue=${await flagAny.getAttribute("data-rogue")})`);
  await page.locator('[data-feature="nvlink"] button').first().click();
  await page.getByRole("button", { name: "增加一张" }).click();
  await page.waitForTimeout(600);
  const flags = (await page.locator('[data-testid="slurm-flags"] code').innerText()).replace(/\s+/g, " ");
  check(/--gres=gpu:2/.test(flags) && /--constraint=nvlink/.test(flags), `live Slurm flags (${flags})`);
  const hits = await page.locator('[data-testid="candidate-row"][data-fits="true"]').count();
  const stash = await page.locator('[data-testid="stash-item"]').count();
  check(hits === 1 && stash === 3, `NVLink ×2 → 1 hit + 3 stashed (${hits} / ${stash})`);
  check((await page.locator('[data-testid="job-card"]').count()) >= 3, "job board lists queue + history");

  // Heterogeneous host (2× 4090 + 2× 5090): filtering by rtx5090 must use the per-type Slurm count —
  // the rogue process sits on a 4090, so the 5090 row may never show a 野进程 deduction.
  await page.getByRole("button", { name: "重置" }).click();
  await page.locator('[data-gpu-type="rtx5090"]').click();
  await page.waitForTimeout(600);
  const flags5090 = (await page.locator('[data-testid="slurm-flags"] code').innerText()).replace(/\s+/g, " ");
  check(/--gres=gpu:rtx5090:1/.test(flags5090), `rtx5090 flags (${flags5090})`);
  const flag5090 = page.locator('[data-testid="candidate-row"][data-node="node-flagship"]');
  check((await flag5090.getAttribute("data-fits")) === "true", "rtx5090: flagship can start now");
  check((await flag5090.getAttribute("data-available")) === "1", `rtx5090: flagship offers exactly its 1 idle 5090 (${await flag5090.getAttribute("data-available")})`);
  check((await flag5090.getAttribute("data-rogue")) === "0", "rtx5090: flagship carries no rogue deduction");
  check((await page.locator('[data-testid="candidate-chart"] [data-testid="rogue-deduction"]').count()) === 0, "rtx5090: no 野进程 label anywhere in the candidate chart");
  check((await page.locator('[data-testid="candidate-chart"]').getByText("野进程 −").count()) === 0, "rtx5090: no 野进程 − text rendered");
  const hits5090 = await page.locator('[data-testid="candidate-row"][data-fits="true"]').count();
  const stash5090 = await page.locator('[data-testid="stash-item"]').count();
  check(hits5090 === 1 && stash5090 === 3, `rtx5090 → 1 hit + 3 stashed (${hits5090} / ${stash5090})`);
  await noInnerOverflow(page, '[data-testid="candidate-row"][data-fits="true"] [data-testid="candidate-name"]', "desktop candidate names (1440)");
  await page.mouse.move(5, 5);
  await toTop(page);
  await shot(page, "desktop-jobs.png", true);

  // Cloud
  await nav(page, 2);
  await page.waitForSelector('[data-testid="cloud-instance"]', { timeout: 15_000 });
  await page.waitForTimeout(500);
  check((await page.locator('[data-testid="provider-card"]').count()) === 3, "3 cloud provider cards");
  check(!/(^|\s)hatch(\s|$)/.test((await page.locator('[data-lane="off"] header').getAttribute("class")) || ""), "stopped lane: no hatch pattern under the header text");
  await shot(page, "desktop-cloud.png", true);

  // 插件与节点 + AI CLI integration (4th nav item)
  await nav(page, 3);
  await page.waitForSelector('[data-testid="system-page"]', { timeout: 15_000 });
  await checkAiCard(page, "desktop system");
  await page.locator('[data-testid="ai-tool-tiers"] button', { hasText: "slurm_cancel_job" }).click();
  check((await page.getByText(/confirm=true 二次确认）/).count()) >= 1, "tool chip reveals its purpose (slurm_cancel_job)");
  check((await page.locator('[data-testid="ai-snippet"] pre').innerText()).startsWith("claude mcp add --transport http rexp "), "Claude Code snippet is the real command");
  await radio(page, "AI 客户端", 2);
  await page.waitForTimeout(300);
  check((await page.locator('[data-testid="ai-snippet"] pre').innerText()).includes('"mcpServers"'), "Antigravity snippet is the mcpServers JSON");
  await radio(page, "AI 客户端", 0);
  await page.locator('[data-testid="ai-skill-toggle"]').click();
  await page.waitForSelector('[data-testid="ai-skill-markdown"]', { timeout: 15_000 });
  const md = await page.locator('[data-testid="ai-skill-markdown"]').innerText();
  check(md.includes("name: rexp-cluster") && md.includes("Available MCP Tools (12)"), "live SKILL.md preview rendered");
  check(!RFC1918.test(md), "SKILL.md preview carries no private IP");
  await noInnerOverflow(page, '[data-testid="ai-integration"] pre', "desktop AI code boxes");
  check((await page.locator('[data-testid="plugin-group"] [data-status-raw]').evaluateAll((els) => els.filter((el) => /[A-Za-z]/.test(el.textContent || "")).length)) === 0, "plugin status badges are all localised");
  // Masonry plugin columns: no group is stretched to a taller neighbour (no big empty card body).
  const slack = await page.locator('[data-testid="plugin-group"]').evaluateAll((els) =>
    els.map((el) => {
      const last = el.querySelector("ul > li:last-child") || el.lastElementChild;
      return Math.round(el.getBoundingClientRect().bottom - last.getBoundingClientRect().bottom);
    })
  );
  check(slack.length >= 5 && slack.every((d) => d <= 4), `plugin groups hug their content (bottom slack ${slack.join(",")} px)`);
  await zeroIdleGpu(page, "desktop system");
  await page.waitForTimeout(400);
  await page.mouse.move(5, 5);
  await toTop(page);
  await shot(page, "desktop-system.png", true);
  await desk.close();

  // ── Mobile 390 ─────────────────────────────────────────────────────────────
  const mob = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", hasTouch: true, isMobile: true });
  const m = await mob.newPage();
  track(m, "mobile");
  await m.goto(BASE, { waitUntil: "load" });
  await m.waitForSelector('[data-testid="node-card"]', { timeout: 30_000 });
  await m.waitForTimeout(SETTLE_MS);
  await brandHeader(m, "mobile");
  await zeroIdleGpu(m, "mobile monitor");
  // Fix #2: the filter bar never clips its last option.
  await lastRadioVisible(m, "按状态筛选", 390);
  await lastRadioVisible(m, "按区域筛选", 390);
  await noHorizontalOverflow(m, "mobile monitor");
  await shot(m, "mobile-390.png", true);

  await nav(m, 1);
  await m.waitForSelector('[data-testid="candidate-row"]', { timeout: 15_000 });
  await m.waitForTimeout(800);
  await noHorizontalOverflow(m, "mobile jobs");
  await noTruncatedRadios(m, "作业类型");
  await shot(m, "mobile-jobs-390.png", true);

  await nav(m, 3);
  await m.waitForSelector('[data-testid="system-page"]', { timeout: 15_000 });
  await checkAiCard(m, "mobile system");
  await noTruncatedRadios(m, "AI 客户端");
  await lastRadioVisible(m, "AI 客户端", 390);
  await radio(m, "AI 客户端", 2); // the multi-line JSON is the widest snippet
  await m.waitForTimeout(300);
  await m.locator('[data-testid="ai-skill-toggle"]').click();
  await m.waitForSelector('[data-testid="ai-skill-markdown"]', { timeout: 15_000 });
  await m.waitForTimeout(400);
  await noInnerOverflow(m, '[data-testid="ai-integration"] pre', "mobile AI code boxes");
  await noInnerOverflow(m, '[data-testid="ai-mcp-url"]', "mobile MCP url");
  await insideViewport(m, '[data-testid="ai-snippet"] button', 390, "mobile snippet copy button");
  await insideViewport(m, '[data-testid="ai-integration"] [data-testid="ai-mcp-url"] + button', 390, "mobile MCP url copy button");
  await noInnerOverflow(m, '[data-testid="ai-skill"] .truncate', "mobile SKILL.md title");
  await noHorizontalOverflow(m, "mobile system");
  await toTop(m);
  await shot(m, "mobile-system-390.png", true);
  await mob.close();

  await browser.close();

  console.log(notes.join("\n"));
  if (errors.length) {
    console.error(`\nUI smoke failed (${errors.length}):\n` + errors.join("\n"));
    process.exit(1);
  }
  console.log("\nUI smoke passed: 0 console errors, 0 page errors, all layout checks green.");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
