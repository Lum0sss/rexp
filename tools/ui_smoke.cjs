#!/usr/bin/env node
// UI smoke + visual regression screenshots against the Python Hub in `--mock` mode (CI only).
//
//   REXP_WEB_DIST=$PWD/web/dist .venv/bin/python -m rexp hub serve --host 127.0.0.1 --port 3800 --mock --monitoring-mode always &
//   NODE_PATH=/tmp/pw-runner/node_modules node tools/ui_smoke.cjs
//
// Captures the six review screenshots, asserts the v2 layout fixes, and fails on ANY console.error
// or page error. Never run a frontend build locally — this script consumes the CI-built web/dist.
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

  // Jobs & picker: require NVLink, ask for 2 cards → the 8×3090 NVLink host is the only hit.
  await nav(page, 1);
  await page.waitForSelector('[data-testid="candidate-row"]', { timeout: 15_000 });
  await page.locator('[data-feature="nvlink"] button').first().click();
  await page.getByRole("button", { name: "增加一张" }).click();
  await page.waitForTimeout(600);
  const flags = (await page.locator('[data-testid="slurm-flags"] code').innerText()).replace(/\s+/g, " ");
  check(/--gres=gpu:2/.test(flags) && /--constraint=nvlink/.test(flags), `live Slurm flags (${flags})`);
  const hits = await page.locator('[data-testid="candidate-row"][data-fits="true"]').count();
  const stash = await page.locator('[data-testid="stash-item"]').count();
  check(hits === 1 && stash === 3, `NVLink ×2 → 1 hit + 3 stashed (${hits} / ${stash})`);
  check((await page.locator('[data-testid="job-card"]').count()) >= 3, "job board lists queue + history");
  await page.mouse.move(5, 5);
  await shot(page, "desktop-jobs.png", true);

  // Cloud
  await nav(page, 2);
  await page.waitForSelector('[data-testid="cloud-instance"]', { timeout: 15_000 });
  await page.waitForTimeout(500);
  check((await page.locator('[data-testid="provider-card"]').count()) === 3, "3 cloud provider cards");
  await shot(page, "desktop-cloud.png", true);
  await desk.close();

  // ── Mobile 390 ─────────────────────────────────────────────────────────────
  const mob = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", hasTouch: true, isMobile: true });
  const m = await mob.newPage();
  track(m, "mobile");
  await m.goto(BASE, { waitUntil: "load" });
  await m.waitForSelector('[data-testid="node-card"]', { timeout: 30_000 });
  await m.waitForTimeout(SETTLE_MS);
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
