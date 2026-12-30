#!/usr/bin/env node
// UI smoke + visual regression screenshots against the Python Hub in `--mock` mode (CI only).
//
//   REXP_WEB_DIST=$PWD/web/dist .venv/bin/python -m rexp hub serve --host 127.0.0.1 --port 3800 --mock --monitoring-mode always &
//   NODE_PATH=/tmp/pw-runner/node_modules node tools/ui_smoke.cjs
//
// Captures the review screenshots (desktop 1440 + phone 390, incl. the 插件与节点 page with the AI
// integration card, the Job Logs dialog, the node drawer and the cloud page), asserts the layout /
// picker fixes, the REXP Lab Hub header, a live SSE stream, the zero-idle-GPU red lines (no
// backdrop-filter / fixed background / infinite animation), physical GPU numbers on job cards, the
// Job Logs dialog against the hub's real logs route, and zero horizontal overflow at 390px. Also
// covers event-driven GPU borrowing (无感借卡) against the hub's MockPreemptionPlugin: the static
// borrow mark + peek on the Monitor, the borrow lane (cards, logs through the shared dialog, a
// typed-confirm cancel), and the launch panel's borrow toggle (submit → card → cancel, so the run
// leaves the mock state as it found it). Also covers the external-process availability threshold: the
// mock's node-main GPU 7 (jupyter, 2 GiB held, 22 GiB free) is a neutral 轻占用 cell (matrix, peek,
// drawer, picker), and the real-time free-VRAM filters (Monitor 可用显存, Jobs 实时显存 → --exclude).
// Also covers the Zone 公共目录 (`GET /api/plugins/zones/storage`: Jobs strip + node drawer section,
// mount path, health badge, HF_HUB_OFFLINE copy, ?refresh=1), the uPlot trend charts (canvas in a
// fixed 156px frame, snapped hover tooltip, zero idle loops) and the Radix dialogs (labelled modal,
// focus in + focus restore, Esc / overlay dismissal, scroll lock without a body margin shift).
// Also covers the personal API Keys band at 1440 and 390 (list, minting disabled under the mock's
// `none` auth with its reason, MCP / REST API wording, the admin 我的 / 全员 toggle on `?all=1`, the
// manual refresh, no overflow, no API key in any DOM attribute) with element review shots.
// Also covers the 插件与节点 role split at 1440 and 390 (checkSystemAdminSplit): the admin host
// editor + its admin-only config read, no read-only node overview, binding picker fed by the snapshot.
// Also covers the Google Colab section of the cloud page at 1440 and 390: the --mock Hub mounts the
// colab module with the provider disabled, so the section is a calm standby card (how to enable the
// provider, the per-account concurrency note rendered from the Hub's configured limit (the disabled
// mock reports none, so no number is claimed), no start / submit, no crit tone) that
// reads only `GET /api/plugins/colab/status` (the job routes would answer 503), plus the manual
// refresh, no overflow and element review shots. Every zero-idle-GPU checkpoint also asserts zero
// U+00B7 middle dots in rendered text, the document title and title / aria-label / placeholder / alt.
// Also covers the 共享存储 page (3rd nav item, entered from the Jobs strip's 打开管理 deep link) at
// 1440 and 390: the Zone rail (equal-height cards with health, node count and capacity) or the phone
// chip strip, the topology header (mount path, probe node, nodes, capacity, 刷新 → POST …/refresh,
// admin 配置), the snippet strip (离线变量 / Slurm / Enroot / Python), the read-only browser (只读浏览,
// breadcrumbs, unmounted state) and the #/storage/<zone> hash. On a loopback Hub it also runs the
// admin config round trip on a throwaway fixture folder created on the Hub host (form validation,
// 保存 → PUT, 撤销 → DELETE or PUT of the previous override, multi-level ?zone=&subpath= browsing with
// the HuggingFace cache view, filter, breadcrumbs, empty folder and symlink, 恢复默认 → DELETE) and
// leaves the Zone config as it found it. Nav order: 监控, 作业, 存储, 云端, 节点.
// Also covers the SCNet BW1000 HPC / Slurm panel of the cloud page at 1440 and 390 against the
// hub's mock SCNet region (`/api/plugins/cloud/scnet/*`): cluster picker, queue capacity bars,
// jobs with a confirm-gated 取消 (dismiss sends nothing; the desktop round trip submits a job and
// cancels it with `confirm: true`), the efile browser and the submit dialog's BW1000 ppn >= 15
// guard, plus element review shots. The AI card asserts 32 MCP tools (15 read / 11 write / 6 admin),
// incl. `slurm_stage_files`, read-tier `slurm_wait_jobs` / `slurm_container_images`, write-tier `slurm_update_job` /
// `slurm_reserve_node` / `slurm_import_container_image` and the admin-tier `cloud_slurm_attach` / `cloud_slurm_detach`,
// and the live SKILL.md's "Available MCP Tools (32)"; a clicked tool chip shows exactly the live `GET /api/ai/config`
// summary (slurm_cancel_job: PENDING + confirm=true). Provider cards keep their detail line localised
// (no raw "disabled" / "not configured"). Job cards with a `project` tag / live `SM … W` readout and
// candidate rows with a project reservation are checked for overflow and the middle dot whenever
// the hub sends them; on the desktop the smoke reserves a candidate host itself
// (`PUT /api/plugins/jobs/reservations/:node`), checks the rendered 预留 tag and releases it with
// `DELETE` before any submit, leaving the mock as found.
// Also covers cloud instance → Slurm node at 1440 and 390 against the mock's running GPU instance
// (`autodl-mock-4090d`, `/api/plugins/cloud/slurm-attachments` + `…/slurm-attach` / `…/slurm-detach`):
// 接入 Slurm only on GPU-running rows, the Slurm 已接入 strip (node name, zone-cloud, tunnel port), the
// node filed under 云端 (not Zone A) on the Monitor, 移出 Slurm behind a confirm dialog (dismiss sends
// nothing; confirm POSTs `confirm: true`), then the strip gone, 接入 Slurm back and the node gone from
// the snapshot — the mock state is left as found. Review shots desktop-cloud-slurm*.png / mobile-cloud-slurm-390.png.
// Also covers Enroot + Pyxis container execution on the Jobs page at 1440 and 390 (checkContainers):
// job 102's container badge (short image name, RW, full URI in its tooltip, inside its card), the
// Enroot tag on exactly the container-capable candidate rows, and the launch panel's 容器环境
// section (folded by default, hidden in borrow mode; opening it reads `GET /api/plugins/jobs/containers`
// once without ?refresh=1; cached .sqsh chips with GiB sizes and the preset chips match the Hub; a
// preset fills the image field; inline errors block submit and stay flagged on a folded 高级选项;
// auto-excluded unsupported candidates, which the launch summary's 立即开始 count / 空闲最多 never
// count; advanced options; zero overflow / idle GPU / middle dots with every fold open). On the
// desktop the inline 拉取镜像到共享盘 import runs once (POST …/containers/import, job id shown,
// 使用此路径), its job is cancelled again and 刷新 drops it from the running / queued lanes. Job
// 102's logs dialog shows its container block (image, option chips, mounts) at both widths
// (checkContainerLogs). Review shots desktop-launch-container.png / mobile-launch-container-390.png
// (the 容器环境 section alone, shot clear of the sticky top bar) and desktop-job-logs-container.png /
// mobile-job-logs-container-390.png.
// Fails on ANY console.error, page error or 4xx/5xx. Only the
// hub's own --mock data is used (no request interception; `/api/preemption/status` is read once up
// front because the mock syncs its GPU overlay into snapshots on that read). Never run a frontend
// build locally — this script consumes the CI-built web/dist.
"use strict";

const fs = require("fs");
const os = require("os");
const path = require("path");
const { chromium } = require("playwright");

const BASE = process.env.UI_BASE || "http://127.0.0.1:3800";
const OUT = process.env.SHOT_DIR || "/tmp/shots";
const SETTLE_MS = 1800;

const errors = [];
const notes = [];
/** Every `/api/plugins/colab/*` request per page (`{ page, method, path }`), for checkColab. */
const colabRequests = [];
/** Every read of the admin-only static-ssh host config (`GET /api/plugins/nodes-admin/hosts`) per page. */
const hostConfigReads = [];

function track(page, tag) {
  page.on("request", (r) => {
    const url = r.url();
    if (url.startsWith(BASE) && url.includes("/api/plugins/colab/")) colabRequests.push({ page, method: r.method(), path: new URL(url).pathname });
    if (url.startsWith(BASE) && r.method() === "GET" && new URL(url).pathname === "/api/plugins/nodes-admin/hosts") hostConfigReads.push({ page });
  });
  page.on("pageerror", (e) => errors.push(`[${tag}] pageerror: ${e.message}`));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`[${tag}] console.error: ${m.text()}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().startsWith(BASE)) errors.push(`[${tag}] HTTP ${r.status()} ${r.url()}`);
  });
}

function check(cond, msg) {
  if (cond) notes.push(`ok   ${msg}`);
  else errors.push(`FAIL ${msg}`);
}

async function shot(page, name, fullPage = false) {
  const file = path.join(OUT, name);
  await page.screenshot({ path: file, fullPage });
  notes.push(`shot ${name}`);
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

/**
 * 插件与节点 role split, admin side (the --mock Hub runs `none` auth = admin): the static-ssh host
 * editor is shown and its admin-only config route is read; the read-only node overview a viewer /
 * writer gets instead is absent; the binding node picker lists the snapshot's nodes too. The
 * non-admin side (no host-config request at all) is pinned by web/test/system-model.test.ts.
 */
async function checkSystemAdminSplit(page, tag) {
  await page.waitForSelector('[data-testid="static-hosts"]', { timeout: 15_000 });
  check((await page.locator('[data-testid="node-overview"]').count()) === 0, `${tag}: admin gets the host editor, not the read-only node overview`);
  check(hostConfigReads.some((r) => r.page === page), `${tag}: admin reads the static-ssh host config`);
  const picks = await page.locator('[data-testid="binding-node"] option').count();
  check(picks >= 2, `${tag}: binding node picker lists the fleet (${Math.max(0, picks - 1)} nodes besides *)`);
}

async function checkAiCard(page, tag) {
  await page.waitForSelector('[data-testid="ai-integration"] [data-testid="ai-mcp-url"]', { timeout: 15_000 });
  const url = (await page.locator('[data-testid="ai-mcp-url"]').innerText()).trim();
  check(/^https?:\/\/[^\s]+\/mcp$/.test(url), `${tag}: MCP endpoint shown (${url})`);
  const cells = await page.locator('[data-testid="ai-tool-tiers"] [data-tier]').evaluateAll((els) =>
    els.reduce((acc, el) => ({ ...acc, [el.dataset.tier]: (acc[el.dataset.tier] || 0) + 1 }), {})
  );
  check(cells.read === 15 && cells.write === 11 && cells.admin === 6, `${tag}: 32 tools as 15 read / 11 write / 6 admin cells (${JSON.stringify(cells)})`);
  const laneTools = async (tier) => (await page.locator(`[data-testid="ai-tool-tiers"] [data-tier-lane="${tier}"] button`).allInnerTexts()).map((t) => t.trim());
  const readTools = await laneTools("read");
  const writeTools = await laneTools("write");
  check(
    readTools.includes("slurm_wait_jobs") && ["slurm_update_job", "slurm_reserve_node"].every((n) => writeTools.includes(n)),
    `${tag}: slurm_wait_jobs is read-tier, slurm_update_job / slurm_reserve_node are write-tier (read: ${readTools.filter((n) => n.startsWith("slurm_")).join(", ")}; write: ${writeTools.filter((n) => n.startsWith("slurm_")).join(", ")})`
  );
  check(
    readTools.includes("slurm_container_images") &&
      writeTools.includes("slurm_import_container_image") &&
      !writeTools.includes("slurm_container_images") &&
      !readTools.includes("slurm_import_container_image"),
    `${tag}: Enroot / Pyxis tools: slurm_container_images is read-tier, slurm_import_container_image is write-tier`
  );
  check(
    ["scnet_hpc_queues", "scnet_hpc_jobs", "scnet_efile_ls"].every((n) => readTools.includes(n)) &&
      ["scnet_hpc_submit", "scnet_hpc_cancel"].every((n) => writeTools.includes(n)),
    `${tag}: SCNet HPC tools sit in the read / write tiers (read: ${readTools.filter((n) => n.startsWith("scnet_")).join(", ")}; write: ${writeTools.filter((n) => n.startsWith("scnet_")).join(", ")})`
  );
  const adminLane = page.locator('[data-testid="ai-tool-tiers"] [data-tier-lane="admin"]');
  const adminTools = (await adminLane.locator("button").allInnerTexts()).map((t) => t.trim());
  check(
    ["zone_storage_update", "zone_storage_reset"].every((n) => adminTools.includes(n)) && (await adminLane.innerText()).includes("共享存储配置"),
    `${tag}: shared storage config tools sit in the admin tier (${adminTools.join(", ")})`
  );
  check(
    ["cloud_slurm_attach", "cloud_slurm_detach"].every((n) => adminTools.includes(n)) &&
      !["cloud_slurm_attach", "cloud_slurm_detach"].some((n) => readTools.includes(n) || writeTools.includes(n)) &&
      (await adminLane.innerText()).includes("云卡接入 / 移出 Slurm"),
    `${tag}: cloud-to-Slurm tools sit in the admin tier only (${adminTools.filter((n) => n.startsWith("cloud_")).join(", ") || "none"})`
  );
  check((await page.locator('[data-tier-lane="forbidden"]').getByText("云实例不可逆释放已禁止 AI 触发").count()) === 1, `${tag}: cloud release shown as forbidden for AI`);
}

/**
 * Clicking a tool chip reveals the Hub's own one-line summary of that tool. The expected text is
 * read from the live `GET /api/ai/config` (`tools[].description`, the spec's `summary`), never
 * hard-coded, so refining a tool's wording cannot break the smoke; `mustMention` pins the few
 * words the summary has to keep (e.g. the confirm rule of a destructive tool).
 */
async function checkToolPurpose(page, tag, name, mustMention = []) {
  const r = await page.request.get(`${BASE}/api/ai/config`).catch(() => null);
  const body = r && r.ok() ? await r.json().catch(() => null) : null;
  const data = body && typeof body === "object" ? { ...body, ...(body.details || {}), ...(body.data || {}) } : {};
  const spec = (Array.isArray(data.tools) ? data.tools : []).find((t) => t && t.name === name);
  const want = String((spec && (spec.summary || spec.description)) || "").replace(/\s+/g, " ").trim();
  check(Boolean(want), `${tag}: GET /api/ai/config describes ${name} (HTTP ${r ? r.status() : 0})`);
  const chip = page.locator('[data-testid="ai-tool-tiers"] button', { hasText: name });
  await chip.click();
  check((await chip.getAttribute("aria-pressed")) === "true", `${tag}: ${name} chip is pressed`);
  const shown = (await page.locator('[data-testid="ai-tool-tiers"] [aria-live="polite"]').innerText()).replace(/\s+/g, " ").trim();
  check(
    Boolean(want) && shown.startsWith(name) && shown.includes(want),
    `tool chip reveals its purpose (${name}) as the live /api/ai/config summary (${shown || "nothing shown"})`
  );
  check(mustMention.every((w) => shown.includes(w)), `${tag}: ${name} purpose mentions ${mustMention.join(" + ")}`);
}

/**
 * P2-19 regression: every provider card's detail line is localised. The hub's raw status words
 * ("disabled", "… not configured") may only live in the hover title, never in the visible text.
 */
async function checkProviderDetailLocalised(page, tag) {
  const details = page.locator('[data-testid="provider-detail"]');
  const n = await details.count();
  const raw = await details.evaluateAll((els) =>
    els.map((el) => (el.textContent || "").replace(/\s+/g, " ").trim()).filter((t) => /\bdisabled\b|not\s+configured/i.test(t))
  );
  check(n >= 1 && raw.length === 0, `${tag}: provider detail lines are localised, no raw disabled / not configured (${raw.join(" | ") || `${n} cards clean`})`);
}

/**
 * Optional hub fields on the jobs page, checked whenever the hub sends them (an older --mock queue
 * may not): a job's `project` chip and a running job's live `SM 92% 380W` readout stay inside their
 * card, the readout keeps that compact shape and only sits in the 运行中 lane; a candidate row's
 * project reservation tag stays inside its row. No middle dot anywhere on the page.
 */
async function checkJobExtras(page, tag) {
  const sel = '[data-testid="job-project"], [data-testid="job-gpu-live"], [data-testid="candidate-reserved"]';
  if ((await page.locator(sel).count()) === 0) {
    notes.push(`skip ${tag}: hub sent no job project / live GPU / node reservation fields`);
    return;
  }
  const escapes = await page.evaluate(() => {
    const out = [];
    const pairs = [
      ['[data-testid="job-project"], [data-testid="job-gpu-live"]', '[data-testid="job-card"]'],
      ['[data-testid="candidate-reserved"]', '[data-testid="candidate-row"]'],
    ];
    for (const [child, box] of pairs) {
      for (const el of document.querySelectorAll(child)) {
        const host = el.closest(box);
        if (!host) continue;
        const a = el.getBoundingClientRect();
        const b = host.getBoundingClientRect();
        if (a.left < b.left - 0.5 || a.right > b.right + 0.5) out.push(`${el.dataset.testid}@${host.dataset.jobId || host.dataset.node || "?"}`);
      }
    }
    return out;
  });
  check(escapes.length === 0, `${tag}: project / live GPU / reservation tags stay inside their card or row (${escapes.join(", ") || "all inside"})`);
  const live = (await page.locator('[data-testid="job-gpu-live"]').allInnerTexts()).map((t) => t.trim());
  check(
    live.every((t) => t && /^(?:SM \d{1,3}%)?(?:(?:^| )\d+W)?$/.test(t)),
    `${tag}: live GPU readouts read "SM n% nW" (${live.slice(0, 4).join(" | ") || "none"})`
  );
  check(
    (await page.locator('[data-testid="job-board"] [data-lane]:not([data-lane="running"]) [data-testid="job-gpu-live"]').count()) === 0,
    `${tag}: live GPU readouts only on running cards`
  );
  await noMiddleDot(page, `${tag} job extras`);
}

// ── Enroot + Pyxis container execution (Jobs page) ───────────────────────────
const CONTAINERS_API = "/api/plugins/jobs/containers";
/** The --mock queue's containerized job: writable NGC PyTorch, workdir /workspace, shared folder read-only. */
const MOCK_CONTAINER_JOB = {
  id: "102",
  hostJob: "101",
  image: "nvcr.io/nvidia/pytorch:25.01-py3",
  short: "pytorch:25.01-py3",
  flags: ["工作目录 /workspace", "可写层"],
  mount: "/mnt/zone-shared:/mnt/zone-shared:ro",
};
/** One of the two `.sqsh` images every mock Enroot node reports (6442450944 bytes). */
const MOCK_SQSH = { path: "/mnt/zone-shared/images/pytorch-25.01-py3.sqsh", name: "pytorch-25.01-py3.sqsh", size: "6.0 GiB" };
/** The preset the smoke clicks (one of the Hub's CONTAINER_IMAGE_PRESETS). */
const PRESET_PICK = { image: "vllm/vllm-openai:latest", short: "vllm-openai:latest" };
/** Throwaway `.sqsh` name of the desktop import round trip. */
const IMPORT_PICK = { image: "python:3.12-slim", derived: "python-3.12-slim.sqsh", name: "ui-smoke-import" };

/** Elements matching `selector` that stick out of their closest `boxSelector` or the viewport width. */
async function boxEscapes(page, selector, boxSelector, viewport) {
  return page.locator(selector).evaluateAll(
    (els, { box, vw }) =>
      els
        .filter((el) => el.getClientRects().length > 0)
        .filter((el) => {
          const a = el.getBoundingClientRect();
          const host = el.parentElement ? el.parentElement.closest(box) : null;
          const b = host ? host.getBoundingClientRect() : { left: 0, right: vw };
          return a.left < Math.max(0, b.left) - 0.5 || a.right > Math.min(vw, b.right) + 0.5;
        })
        .map((el) => `${el.dataset.testid || el.tagName.toLowerCase()}@${Math.round(el.getBoundingClientRect().right)}`),
    { box: boxSelector, vw: viewport }
  );
}

/** Text of every element matching `selector` that its own `truncate` clips. */
async function clippedTexts(page, selector) {
  return page.locator(selector).evaluateAll((els) =>
    els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => (el.textContent || "").trim())
  );
}

/** Room kept between a review shot and the sticky top bar / the viewport edges. */
const SHOT_MARGIN = 24;

/**
 * Element review shot clear of the sticky top bar. A tall element (容器环境 with every fold open;
 * on the desktop it sits in the launch panel, which scrolls itself below the bar) would otherwise
 * be captured beyond the viewport with the bar painted across its middle. The viewport grows just
 * enough for the element to fit fully below the bar (and inside the panel's own scroll area), the
 * element is centred, its position is asserted, the shot taken and the viewport restored.
 */
async function clearElementShot(page, selector, name, tag) {
  const el = page.locator(selector).first();
  const vp = page.viewportSize();
  const bar = await page.evaluate(() => {
    const top = [...document.querySelectorAll("header")].find((h) => ["sticky", "fixed"].includes(getComputedStyle(h).position));
    return top ? Math.ceil(top.getBoundingClientRect().height) : 0;
  });
  const box0 = await el.boundingBox();
  const need = Math.ceil(box0 ? box0.height : 0) + 2 * (bar + SHOT_MARGIN);
  const grow = Boolean(vp) && need > vp.height;
  if (grow) {
    await page.setViewportSize({ width: vp.width, height: need });
    await page.waitForTimeout(300);
  }
  try {
    await el.evaluate((e) => e.scrollIntoView({ block: "center", inline: "nearest" }));
    await page.waitForTimeout(300);
    const box = await el.boundingBox();
    const viewH = (page.viewportSize() || { height: 0 }).height;
    check(
      Boolean(box) && box.y >= bar - 0.5 && box.y + box.height <= viewH + 0.5,
      `${tag}: ${name} sits fully below the ${bar}px sticky top bar (top=${box ? Math.round(box.y) : "?"}, bottom=${box ? Math.round(box.y + box.height) : "?"} of ${viewH})`
    );
    await el.screenshot({ path: path.join(OUT, name) });
    notes.push(`shot ${name}`);
  } finally {
    if (grow) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(300);
    }
  }
}

/**
 * Job 102's logs dialog at this width: its 容器 detail shows the full image URI (never the short
 * name), exactly the option chips of the mock job (工作目录 /workspace, 可写层) and its read-only
 * shared-folder mount, all wrapped inside the block, the dialog and the viewport (zero horizontal
 * overflow), with zero middle dots and zero idle GPU; a review shot, then Esc closes it and the
 * body scroll lock is released.
 */
async function checkContainerLogs(page, tag, viewport, shotName) {
  const id = MOCK_CONTAINER_JOB.id;
  const btn = page.locator(`[data-testid="job-card"][data-job-id="${id}"] [data-testid="job-logs-button"]`);
  if (!(await btn.waitFor({ timeout: 15_000 }).then(() => true, () => false))) {
    check(false, `${tag}: container job ${id} offers 日志`);
    return;
  }
  await btn.click();
  const dlg = page.locator(`[data-testid="job-logs-dialog"][data-job-id="${id}"]`);
  if (!(await dlg.waitFor({ timeout: 10_000 }).then(() => true, () => false))) {
    check(false, `${tag}: container job ${id} logs dialog opens`);
    return;
  }
  try {
    const block = dlg.locator('[data-testid="job-log-container"]');
    const seen = await block.waitFor({ timeout: 5_000 }).then(() => true, () => false);
    check(seen, `${tag}: job ${id} logs dialog shows its 容器 block`);
    if (!seen) return;
    await page.waitForTimeout(400);
    const c = await block.evaluate((el) => ({
      image: el.dataset.image || "",
      code: ((el.querySelector("code") || {}).textContent || "").trim(),
      flags: [...el.querySelectorAll('[data-testid="job-log-container-flag"]')].map((s) => (s.textContent || "").trim()),
      mounts: ((el.querySelector('[data-testid="job-log-container-mounts"]') || {}).textContent || "").replace(/\s+/g, " ").trim(),
    }));
    check(
      c.image === MOCK_CONTAINER_JOB.image && c.code === MOCK_CONTAINER_JOB.image,
      `${tag}: logs 容器 block shows the full image URI (${c.code || "none"})`
    );
    check(
      JSON.stringify(c.flags) === JSON.stringify(MOCK_CONTAINER_JOB.flags),
      `${tag}: logs 容器 block shows the job's option chips (${c.flags.join(" | ") || "none"})`
    );
    check(c.mounts === `挂载 ${MOCK_CONTAINER_JOB.mount}`, `${tag}: logs 容器 block lists its mount (${c.mounts || "none"})`);
    await noHorizontalOverflow(page, `${tag} container logs dialog`);
    await overlayFits(page, '[role="dialog"]', `${tag} container logs dialog`);
    await noInnerOverflow(
      page,
      '[data-testid="job-log-container"], [data-testid="job-log-container"] > span, [data-testid="job-log-container-flag"], [data-testid="job-log-container-mounts"]',
      `${tag} logs 容器 block`
    );
    const escapes = await boxEscapes(
      page,
      '[data-testid="job-log-container"] code, [data-testid="job-log-container-flag"], [data-testid="job-log-container-mounts"]',
      '[data-testid="job-log-container"]',
      viewport
    );
    check(escapes.length === 0, `${tag}: logs 容器 image / chips / mounts inside the block and ${viewport}px (${escapes.join(", ") || "all inside"})`);
    // zeroIdleGpu also scans the whole page (dialog included) for U+00B7 middle dots.
    await zeroIdleGpu(page, `${tag} container logs dialog`);
    if (shotName) await shot(page, shotName);
  } finally {
    await page.keyboard.press("Escape");
    const gone = await dlg.waitFor({ state: "detached", timeout: 5_000 }).then(() => true, () => false);
    check(gone, `${tag}: Esc closes the container job's logs dialog`);
    await scrollUnlocked(page, `${tag} container logs dialog closed`);
  }
}

/**
 * Enroot + Pyxis container execution on the Jobs page against the --mock Hub (3 Enroot nodes,
 * node-win-b without, 2 cached `.sqsh`, 5 presets, job 102 in a writable NGC PyTorch container).
 * Job 102's badge: short image name in full, RW, the full URI + options in its tooltip, inside its
 * card and the viewport; host job 101 has none. The Enroot tag sits on exactly the container-capable
 * candidate rows. The launch panel's 容器环境 section: folded with no image and an "N 节点可用"
 * badge matching the live capabilities; opening it reads `GET /api/plugins/jobs/containers` once
 * (never ?refresh=1, which would SSH-probe every node); the cached `.sqsh` chips (name + GiB) and
 * the preset chips are exactly the Hub's; a preset click fills the image field (pressed chip,
 * folded summary, launch summary, compat line auto-excluding the unsupported candidates, the
 * 立即开始 count / 空闲最多 counting only the remaining capable hits, submit unchanged); an unsafe
 * image or workdir shows its inline error and blocks submit; a folded 高级选项 / 容器环境 keeps
 * that error flagged on its header; the cached `.sqsh` chip; the advanced fold (Hub defaults,
 * 可写层 → RW). With `roundTrip` the inline import: the POST carries only the non-empty fields, the
 * result names the job id, 使用此路径 fills the image field, the import job shows on the board and
 * is then cancelled through `POST /api/plugins/jobs/:id/cancel` and 刷新 drops it from the running /
 * queued lanes (the mock is left as found). With every fold open: zero horizontal overflow, every
 * control inside the section and the viewport, chip labels untruncated, zero idle GPU + zero middle
 * dots, a review shot of the section alone, fully below the sticky top bar. Ends with the image
 * cleared, the switches back to their defaults and the section folded.
 */
async function checkContainers(page, tag, viewport, { roundTrip = false, shotName = "" } = {}) {
  // ── Job card badge ──
  const badge = page.locator(`[data-testid="job-card"][data-job-id="${MOCK_CONTAINER_JOB.id}"] [data-testid="job-container"]`);
  if (await badge.waitFor({ timeout: 15_000 }).then(() => true, () => false)) {
    const b = await badge.evaluate((el) => {
      const card = el.closest('[data-testid="job-card"]');
      const label = el.querySelector(".truncate");
      const a = el.getBoundingClientRect();
      const c = card ? card.getBoundingClientRect() : a;
      return {
        image: el.dataset.image || "",
        writable: el.dataset.writable || "",
        text: (el.textContent || "").replace(/\s+/g, " ").trim(),
        title: el.getAttribute("title") || "",
        clipped: label ? label.scrollWidth > label.clientWidth + 1 : true,
        inside: a.left >= c.left - 0.5 && a.right <= c.right + 0.5,
        right: Math.round(a.right),
      };
    });
    check(b.image === MOCK_CONTAINER_JOB.image, `${tag}: job ${MOCK_CONTAINER_JOB.id} container badge carries its image (${b.image || "none"})`);
    check(
      b.text.startsWith(MOCK_CONTAINER_JOB.short) && !b.text.includes("nvcr.io") && !b.clipped,
      `${tag}: container badge shows the short image name in full (${b.text})`
    );
    check(b.writable === "true" && b.text.endsWith("RW"), `${tag}: writable container badge is marked RW (${b.text})`);
    check(
      b.title.includes(`容器镜像 ${MOCK_CONTAINER_JOB.image}`) && b.title.includes("工作目录 /workspace") && b.title.includes("可写层"),
      `${tag}: container badge tooltip carries the full image URI and its options`
    );
    check(b.inside && b.right <= viewport + 0.5, `${tag}: container badge inside its card and ${viewport}px (right=${b.right})`);
  } else {
    check(false, `${tag}: job ${MOCK_CONTAINER_JOB.id} renders its container badge`);
  }
  check(
    (await page.locator(`[data-testid="job-card"][data-job-id="${MOCK_CONTAINER_JOB.hostJob}"] [data-testid="job-container"]`).count()) === 0,
    `${tag}: host job ${MOCK_CONTAINER_JOB.hostJob} carries no container badge`
  );

  // ── Enroot tag on the candidate rows ──
  const capable = (await slurmCaps(page)).filter((n) => n && n.containerSupported === true).map((n) => n.name);
  const rows = await page.locator('[data-testid="candidate-row"]').evaluateAll((els) =>
    els.map((el) => {
      const t = el.querySelector('[data-testid="candidate-enroot"]');
      const a = t ? t.getBoundingClientRect() : null;
      const r = el.getBoundingClientRect();
      return { node: el.dataset.node || "", ct: el.dataset.container || "", tag: Boolean(t), inside: !a || (a.left >= r.left - 0.5 && a.right <= r.right + 0.5) };
    })
  );
  check(
    capable.length > 0 && rows.length > 0 && rows.every((r) => r.tag === (r.ct === "enroot") && r.tag === capable.includes(r.node)),
    `${tag}: Enroot tag on exactly the container-capable candidate rows (${rows.filter((r) => r.tag).map((r) => r.node).join(", ") || "none"}; caps ${capable.join(", ")})`
  );
  check(rows.every((r) => r.inside), `${tag}: Enroot tags stay inside their candidate rows`);

  // ── 容器环境 section, folded ──
  const section = page.locator('[data-testid="container-section"]');
  if (!(await section.waitFor({ timeout: 10_000 }).then(() => true, () => false))) {
    check(false, `${tag}: launch panel offers the 容器环境 section`);
    return;
  }
  const toggle = page.locator('[data-testid="container-toggle"]');
  const summary = page.locator('[data-testid="container-summary"]');
  const support = page.locator('[data-testid="container-support"]');
  const launchLine = page.locator('[data-testid="launch-container-summary"]');
  const input = page.locator('[data-testid="container-image-input"]');
  const compat = page.locator('[data-testid="container-compat"]');
  const submit = page.locator('[data-testid="launch-submit"]');
  check(
    (await section.getAttribute("data-open")) === "false" && (await section.getAttribute("data-image")) === null && (await toggle.getAttribute("aria-expanded")) === "false",
    `${tag}: 容器环境 starts folded with no image`
  );
  check((await summary.innerText()).includes("未启用"), `${tag}: folded 容器环境 says the job runs on the host`);
  const supportText = (await support.innerText()).trim();
  check(
    (await support.getAttribute("data-tone")) === "ok" && supportText === `${capable.length} 节点可用`,
    `${tag}: support badge counts the Enroot nodes (${supportText}; caps ${capable.length})`
  );
  check((await launchLine.count()) === 0, `${tag}: no container line in the launch summary before an image is chosen`);
  const submitBefore = await submit.isEnabled();

  // ── Open: the catalog is read once, never with the live re-probe ──
  const catalogGets = [];
  const onRequest = (r) => {
    const u = new URL(r.url());
    if (r.method() === "GET" && u.pathname === CONTAINERS_API) catalogGets.push(u.search);
  };
  page.on("request", onRequest);
  await toggle.click();
  await page.locator('[data-testid="container-local-image"]').first().waitFor({ timeout: 15_000 }).catch(() => {});
  await page.waitForTimeout(400);
  page.off("request", onRequest);
  check(
    catalogGets.length === 1 && catalogGets[0] === "",
    `${tag}: opening 容器环境 reads GET ${CONTAINERS_API} once, without ?refresh=1 (${catalogGets.map((s) => s || "plain").join(", ") || "none"})`
  );
  check(
    (await section.getAttribute("data-open")) === "true" && (await toggle.getAttribute("aria-expanded")) === "true",
    `${tag}: 容器环境 expands`
  );
  check((await page.locator('[data-testid="container-catalog-error"]').count()) === 0, `${tag}: image catalog read without error`);

  const hub = (await pageJson(page, CONTAINERS_API)) || {};
  const hubLocal = Array.isArray(hub.localImages) ? hub.localImages : [];
  const hubPresets = Array.isArray(hub.presets) ? hub.presets : [];
  const locals = await page.locator('[data-testid="container-local-image"]').evaluateAll((els) =>
    els.map((el) => ({
      path: el.dataset.path || "",
      text: (el.textContent || "").replace(/\s+/g, " ").trim(),
      size: ((el.querySelector('[data-testid="container-local-size"]') || {}).textContent || "").trim(),
    }))
  );
  check(
    locals.length >= 2 && locals.length === Math.min(hubLocal.length, 6) && locals.every((l) => hubLocal.some((h) => h && h.path === l.path)),
    `${tag}: cached .sqsh chips are the Hub's (${locals.map((l) => l.path.split("/").pop()).join(", ") || "none"})`
  );
  const pyt = locals.find((l) => l.path === MOCK_SQSH.path);
  check(
    Boolean(pyt) && pyt.text.includes(MOCK_SQSH.name) && pyt.size === MOCK_SQSH.size,
    `${tag}: cached image chip shows its name and size (${pyt ? pyt.text : "missing"})`
  );
  const presets = await page.locator('[data-testid="container-preset"]').evaluateAll((els) => els.map((el) => el.dataset.image || ""));
  check(
    presets.length >= 2 &&
      presets.length === hubPresets.length &&
      hubPresets.every((p) => p && presets.includes(p.image)) &&
      [PRESET_PICK.image, MOCK_CONTAINER_JOB.image].every((i) => presets.includes(i)),
    `${tag}: preset chips are the Hub's ${hubPresets.length} presets (${presets.join(", ")})`
  );

  // ── Preset → image field ──
  const presetChip = page.locator(`[data-testid="container-preset"][data-image="${PRESET_PICK.image}"]`);
  const localChip = page.locator(`[data-testid="container-local-image"][data-path="${MOCK_SQSH.path}"]`);
  if (!(await presetChip.count()) || !(await localChip.count())) {
    check(false, `${tag}: the ${PRESET_PICK.short} preset and the ${MOCK_SQSH.name} chip are there to click`);
    return;
  }
  await presetChip.click();
  await page.waitForTimeout(300);
  check(
    (await input.inputValue()) === PRESET_PICK.image && (await presetChip.getAttribute("aria-pressed")) === "true" && (await section.getAttribute("data-image")) === PRESET_PICK.image,
    `${tag}: clicking the ${PRESET_PICK.short} preset fills the image field (${await input.inputValue()})`
  );
  check((await summary.innerText()).includes(PRESET_PICK.short), `${tag}: 容器环境 header names the chosen image`);
  check(
    (await launchLine.count()) === 1 && (await launchLine.innerText()).includes("在容器中运行") && (await launchLine.innerText()).includes(PRESET_PICK.short),
    `${tag}: launch summary says the job runs in the container`
  );
  const compatText = (await compat.count()) ? (await compat.innerText()).replace(/\s+/g, " ").trim() : "";
  const compatTone = (await compat.count()) ? await compat.getAttribute("data-tone") : null;
  check(compatTone === "ok", `${tag}: compat line is ok for an unpinned job (${compatTone || "none"}: ${compatText})`);
  const excluded = (((await compat.count()) && (await compat.getAttribute("data-excluded"))) || "").split(",").filter(Boolean);
  const unsupportedRows = rows.filter((r) => r.ct === "none").map((r) => r.node);
  check(
    unsupportedRows.every((n) => excluded.includes(n)) && excluded.every((n) => !capable.includes(n)) && (excluded.length === 0 || compatText.includes(`提交时自动排除 ${excluded.join(", ")}`)),
    `${tag}: unsupported candidates are auto-excluded (${excluded.join(", ") || "none"}; rows without Enroot ${unsupportedRows.join(", ") || "none"})`
  );
  // The launch summary counts the container job's real pool: the auto-excluded hits are never
  // "可立即开始" and never 空闲最多 (rows and summary read in one go, so a poll cannot split them).
  const pool = await page.evaluate(() => {
    const avail = document.querySelector('[data-testid="launch-availability"]');
    const best = document.querySelector('[data-testid="launch-best"]');
    return {
      fits: [...document.querySelectorAll('[data-testid="candidate-row"][data-fits="true"]')].map((el) => el.dataset.node || ""),
      hits: avail ? Number(avail.dataset.hits) : -1,
      text: avail ? (avail.textContent || "").trim() : "",
      best: best ? best.dataset.node || "" : null,
    };
  });
  const runnable = pool.fits.filter((n) => !excluded.includes(n));
  check(
    pool.hits === runnable.length &&
      (runnable.length === 0 || pool.text === `${runnable.length} 台可立即开始`) &&
      (pool.best === null ? runnable.length === 0 : runnable.includes(pool.best)),
    `${tag}: launch summary counts only container-capable hits (${pool.text || "none"}; 空闲最多 ${pool.best || "none"}; hits ${pool.fits.join(", ") || "none"} minus ${excluded.join(", ") || "none"})`
  );
  check((await submit.isEnabled()) === submitBefore, `${tag}: a valid image adds no submit blocker`);

  // ── Unsafe image → inline error, submit blocked ──
  await input.fill("bad image");
  await page.waitForTimeout(250);
  check(
    (await section.innerText()).includes("镜像地址不能含空白或 shell 特殊字符") && (await input.getAttribute("aria-invalid")) === "true" && (await submit.isDisabled()),
    `${tag}: an unsafe image shows its inline error and blocks submit`
  );

  // ── Cached .sqsh chip ──
  await localChip.click();
  await page.waitForTimeout(250);
  check(
    (await input.inputValue()) === MOCK_SQSH.path &&
      (await localChip.getAttribute("aria-pressed")) === "true" &&
      (await presetChip.getAttribute("aria-pressed")) === "false" &&
      (await input.getAttribute("aria-invalid")) === null,
    `${tag}: clicking the cached .sqsh chip uses its path (${await input.inputValue()})`
  );

  // ── Advanced fold ──
  const advToggle = page.locator('[data-testid="container-advanced-toggle"]');
  await advToggle.click();
  await page.locator('[data-testid="container-advanced"]').waitFor({ timeout: 5_000 }).catch(() => {});
  await page.waitForTimeout(300);
  const advIds = ["container-workdir", "container-name", "container-mounts", "container-writable", "container-remap-root", "container-mount-home", "container-save"];
  const advCounts = await Promise.all(advIds.map((id) => page.locator(`[data-testid="${id}"]`).count()));
  check(advCounts.every((n) => n === 1), `${tag}: advanced fold offers workdir / name / mounts / writable / remap-root / mount-home / save (${advCounts.join(",")})`);
  const sw = (id) => page.locator(`[data-testid="${id}"]`).getAttribute("aria-checked");
  check(
    (await sw("container-writable")) === "false" && (await sw("container-remap-root")) === "false" && (await sw("container-mount-home")) === "true",
    `${tag}: advanced switches start at the Hub defaults (home mounted)`
  );
  await page.locator('[data-testid="container-writable"]').click();
  await page.waitForTimeout(250);
  check(
    (await sw("container-writable")) === "true" && (await summary.innerText()).includes("RW") && (await launchLine.innerText()).includes("RW"),
    `${tag}: 可写层 marks the image RW in both summaries`
  );
  const workdir = page.locator('[data-testid="container-workdir"]');
  await workdir.fill("workspace");
  await page.waitForTimeout(250);
  check(
    (await section.innerText()).includes("容器工作目录须为绝对路径") && (await submit.isDisabled()),
    `${tag}: a relative container workdir shows its inline error and blocks submit`
  );
  // Folded, the error stays on the header: 高级选项 shows it in place of its summary, and a folded
  // 容器环境 carries a 需修正 pill naming it (the body re-opens with the catalog already read).
  await advToggle.click();
  await page.locator('[data-testid="container-advanced"]').waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
  const advFlag = page.locator('[data-testid="container-advanced-toggle-error"]');
  check(
    (await advToggle.getAttribute("data-error")) === "true" && (await advFlag.count()) === 1 && (await advFlag.innerText()).includes("容器工作目录须为绝对路径"),
    `${tag}: a folded 高级选项 flags its workdir error on the header (${(await advFlag.count()) ? (await advFlag.innerText()).trim() : "no flag"})`
  );
  await toggle.click();
  await page.locator('[data-testid="container-body"]').waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
  const sectionFlag = page.locator('[data-testid="container-error-flag"]');
  check(
    (await toggle.getAttribute("data-error")) === "true" &&
      (await sectionFlag.count()) === 1 &&
      (await sectionFlag.innerText()).includes("需修正") &&
      ((await sectionFlag.locator("[title]").first().getAttribute("title")) || "").includes("容器工作目录须为绝对路径"),
    `${tag}: a folded 容器环境 shows a 需修正 pill naming the error`
  );
  await toggle.click();
  await page.locator('[data-testid="container-body"]').waitFor({ timeout: 5_000 }).catch(() => {});
  await advToggle.click();
  await page.locator('[data-testid="container-advanced"]').waitFor({ timeout: 5_000 }).catch(() => {});
  await page.waitForTimeout(300);
  check((await sectionFlag.count()) === 0 && (await advFlag.count()) === 0, `${tag}: open folds show the error inline only, no header flag`);
  await workdir.fill("/workspace");
  await page.waitForTimeout(250);
  check((await submit.isEnabled()) === submitBefore, `${tag}: an absolute workdir clears the blocker`);

  // ── Import fold (desktop: the full round trip) ──
  await page.locator('[data-testid="container-import-toggle"]').click();
  await page.locator('[data-testid="container-import-form"]').waitFor({ timeout: 5_000 }).catch(() => {});
  await page.waitForTimeout(300);
  const importImage = page.locator('[data-testid="container-import-image"]');
  const importName = page.locator('[data-testid="container-import-name"]');
  check((await importImage.count()) === 1 && (await importName.count()) === 1, `${tag}: 拉取镜像到共享盘 opens the import form`);
  if (roundTrip && (await importImage.count())) {
    await importImage.fill(IMPORT_PICK.image);
    await page.waitForTimeout(200);
    check((await importName.getAttribute("placeholder")) === IMPORT_PICK.derived, `${tag}: import name placeholder is the Hub-derived ${IMPORT_PICK.derived}`);
    await importName.fill(IMPORT_PICK.name);
    const posted = page.waitForResponse((r) => r.request().method() === "POST" && new URL(r.url()).pathname === `${CONTAINERS_API}/import`, { timeout: 15_000 }).catch(() => null);
    await page.locator('[data-testid="container-import-submit"]').click();
    const res = await posted;
    const sent = res ? res.request().postDataJSON() : null;
    const body = res ? await res.json().catch(() => null) : null;
    const jobId = body && body.jobId ? String(body.jobId) : "";
    check(
      Boolean(sent) && sent.image === IMPORT_PICK.image && sent.name === IMPORT_PICK.name && Object.values(sent).every((v) => typeof v === "string" && v !== ""),
      `${tag}: import POST carries only the non-empty fields (${JSON.stringify(sent)})`
    );
    check(Boolean(res) && res.status() === 200 && Boolean(jobId), `${tag}: import job submitted (HTTP ${res ? res.status() : 0}, job ${jobId || "none"})`);
    if (jobId) {
      try {
        const result = page.locator('[data-testid="container-import-result"]');
        await result.waitFor({ timeout: 10_000 }).catch(() => {});
        const resultText = (await result.count()) ? (await result.innerText()).replace(/\s+/g, " ") : "";
        check(
          (await result.getAttribute("data-job-id").catch(() => null)) === jobId && resultText.includes(`#${jobId}`) && resultText.includes(`${IMPORT_PICK.name}.sqsh`),
          `${tag}: import result shows the job id and the .sqsh path (${resultText || "none"})`
        );
        check((await page.getByText(`已提交镜像导入作业 #${jobId}`).count()) >= 1, `${tag}: import toast names job #${jobId}`);
        const useBtn = page.locator('[data-testid="container-import-use"]');
        if (await useBtn.count()) {
          await useBtn.click();
          await page.waitForTimeout(250);
        }
        check(
          Boolean(body.outputPath) && (await input.inputValue()) === String(body.outputPath),
          `${tag}: 使用此路径 puts the imported .sqsh into the image field (${await input.inputValue()})`
        );
        const importCard = page.locator(`[data-testid="job-card"][data-job-id="${jobId}"]`);
        check(await importCard.waitFor({ timeout: 15_000 }).then(() => true, () => false), `${tag}: import job #${jobId} shows on the job board`);
        await closeToasts(page);
      } finally {
        const cancel = await page.request.post(`${BASE}/api/plugins/jobs/${encodeURIComponent(jobId)}/cancel`, { data: {} }).catch(() => null);
        check(Boolean(cancel) && cancel.status() === 200, `${tag}: import job #${jobId} cancelled again (HTTP ${cancel ? cancel.status() : 0})`);
        // The cancel went around the UI: 刷新 re-reads the queue at once, so the job leaves the
        // running / queued lanes (sacct history keeps it as cancelled) before any later shot,
        // instead of lingering there until the next poll.
        if (cancel && cancel.status() === 200) {
          await page.locator('[data-testid="jobs-refresh"]').click({ timeout: 10_000 }).catch(() => {});
          const left = await page
            .waitForFunction(
              (id) => !document.querySelector(`[data-testid="job-board"] :is([data-lane="running"], [data-lane="queued"]) [data-testid="job-card"][data-job-id="${id}"]`),
              jobId,
              { timeout: 15_000 }
            )
            .then(() => true, () => false);
          check(left, `${tag}: after 刷新 the cancelled import job #${jobId} has left the running / queued lanes`);
        }
      }
    }
  }

  // ── Everything open: layout, red lines, review shot ──
  await page.waitForTimeout(300);
  await noHorizontalOverflow(page, `${tag} (容器环境 open)`);
  await noInnerOverflow(
    page,
    '[data-testid="launch-panel"], [data-testid="container-section"], [data-testid="container-body"], [data-testid="container-catalog"], [data-testid="container-advanced"], [data-testid="container-import-form"]',
    `${tag} 容器环境`
  );
  const escapes = await boxEscapes(
    page,
    '[data-testid="container-section"] button, [data-testid="container-section"] input, [data-testid="container-section"] textarea, [data-testid="container-compat"]',
    '[data-testid="container-section"]',
    viewport
  );
  check(escapes.length === 0, `${tag}: every 容器环境 control inside the section and ${viewport}px (${escapes.join(", ") || "all inside"})`);
  await insideViewport(page, '[data-testid="container-section"]', viewport, `${tag} 容器环境`);
  const clipped = await clippedTexts(page, '[data-testid="container-local-image"] .truncate, [data-testid="container-preset"] .truncate');
  check(clipped.length === 0, `${tag}: image chip labels fit untruncated (${clipped.join(", ") || "all fit"})`);
  await zeroIdleGpu(page, `${tag} 容器环境`);
  if (shotName) await clearElementShot(page, '[data-testid="container-section"]', shotName, tag);

  // ── Leave the panel as found ──
  await workdir.fill("");
  if ((await sw("container-writable")) === "true") await page.locator('[data-testid="container-writable"]').click();
  await page.locator('[data-testid="container-image-clear"]').click();
  await page.waitForTimeout(300);
  check(
    (await input.inputValue()) === "" &&
      (await section.getAttribute("data-image")) === null &&
      (await launchLine.count()) === 0 &&
      (await compat.count()) === 0 &&
      (await summary.innerText()).includes("未启用") &&
      (await submit.isEnabled()) === submitBefore,
    `${tag}: clearing the image returns the job to a host run`
  );
  await toggle.click();
  await page.waitForTimeout(400);
  check((await section.getAttribute("data-open")) === "false", `${tag}: 容器环境 folds again`);
}

/**
 * Project reservation round trip on the live --mock Hub: reserve the first candidate host for a
 * throwaway project (`PUT /api/plugins/jobs/reservations/:node`), 刷新 re-reads the capabilities
 * and that row shows its 预留 tag (project + tooltip; inside the row and middle-dot free via
 * checkJobExtras), then `DELETE` releases it and the next 刷新 drops the tag. It all happens
 * before any submit on this page, so the Hub's reservation guard never sees one of the smoke's
 * jobs and the mock is left as found. A host somebody else already reserved is left alone.
 */
async function reservationRoundTrip(page, tag) {
  const PROJECT = "ui-smoke-proj";
  const NOTE = "ui smoke round trip";
  const node = await page.locator('[data-testid="candidate-row"]').first().getAttribute("data-node").catch(() => null);
  if (!node) return check(false, `${tag}: a candidate row to reserve`);
  const list = await page.request.get(`${BASE}/api/plugins/jobs/reservations`).catch(() => null);
  const body = list && list.ok() ? await list.json().catch(() => null) : null;
  if (!body || !Array.isArray(body.reservations)) {
    return check(false, `${tag}: GET /api/plugins/jobs/reservations lists the reservations (HTTP ${list ? list.status() : 0})`);
  }
  if (body.reservations.some((r) => r && r.node === node)) {
    notes.push(`skip ${tag}: ${node} already carries a reservation, round trip not run`);
    return;
  }
  const url = `${BASE}/api/plugins/jobs/reservations/${encodeURIComponent(node)}`;
  const refresh = page.locator('section[aria-label="调度器"]').getByRole("button", { name: "刷新" });
  const chip = page.locator(`[data-testid="candidate-row"][data-node="${node}"] [data-testid="candidate-reserved"]`);
  let reserved = false;
  try {
    const put = await page.request.put(url, { data: { project: PROJECT, note: NOTE } }).catch(() => null);
    reserved = Boolean(put) && put.status() === 200;
    check(reserved, `${tag}: PUT reserves ${node} for ${PROJECT} (HTTP ${put ? put.status() : 0})`);
    if (!reserved) return;
    await refresh.click();
    const seen = await chip.waitFor({ timeout: 15_000 }).then(() => true, () => false);
    check(seen, `${tag}: candidate row ${node} shows its 预留 tag after 刷新`);
    if (!seen) return;
    const text = (await chip.innerText()).replace(/\s+/g, " ").trim();
    const title = (await chip.getAttribute("title")) || "";
    check((await chip.getAttribute("data-project")) === PROJECT && text.includes("预留") && text.includes(PROJECT), `${tag}: 预留 tag names the project (${text})`);
    check(title.includes(`已预留给项目 ${PROJECT}`) && title.includes(`备注：${NOTE}`), `${tag}: 预留 tag tooltip explains the reservation and its note`);
    await checkJobExtras(page, `${tag} (${node} reserved)`);
  } finally {
    if (reserved) {
      const del = await page.request.delete(url).catch(() => null);
      check(Boolean(del) && del.status() === 200, `${tag}: DELETE releases the ${node} reservation (HTTP ${del ? del.status() : 0})`);
      await refresh.click().catch(() => {});
      await chip.waitFor({ state: "detached", timeout: 15_000 }).catch(() => {});
      check((await chip.count()) === 0, `${tag}: 预留 tag gone after the release + 刷新`);
    }
  }
}

/** A full personal API key (`rexp_` + 48 hex). The 12-char `keyPrefix` shown in lists never matches. */
const FULL_KEY = /rexp_[0-9a-f]{20,}/i;

/** No attribute anywhere in the DOM (title / aria-* / data-* / value …) carries a full API key. */
async function noSecretInAttributes(page, label) {
  const hits = await page.evaluate((src) => {
    const re = new RegExp(src, "i");
    const out = [];
    for (const el of document.querySelectorAll("*")) {
      for (const a of el.attributes) if (re.test(a.value)) out.push(`${el.tagName.toLowerCase()}[${a.name}]`);
    }
    return out;
  }, FULL_KEY.source);
  check(hits.length === 0, `${label}: no API key in any DOM attribute (${hits.slice(0, 4).join(", ") || "none"})`);
}

/**
 * Personal API Keys band under the hub's --mock (auth strategy `none`, local admin): the list
 * loads, minting is disabled with the Forward-Auth reason, the wording says MCP / REST API, the
 * admin 我的 / 全员 toggle and the manual refresh hit the real routes (`?all=1`), and the band fits
 * `viewport` with no secret in any attribute.
 */
async function checkApiKeys(page, tag, viewport) {
  const band = page.locator('[data-testid="api-keys"]');
  await page.waitForSelector('[data-testid="api-keys"][data-state="ready"], [data-testid="api-keys"][data-state="absent"]', { timeout: 15_000 });
  const state = await band.getAttribute("data-state");
  check(state === "ready", `${tag}: API Keys band reads its list (data-state=${state})`);
  if (state !== "ready") return;
  const blocked = await page.locator('[data-testid="api-key-create"]').getAttribute("data-blocked");
  check(blocked === "none", `${tag}: minting is off under auth "none" (data-blocked=${blocked})`);
  check(
    (await page.locator('[data-testid="api-key-create-submit"]').isDisabled()) && (await page.locator('[data-testid="api-key-name"]').isDisabled()),
    `${tag}: name input and 生成 Key are disabled under auth "none"`
  );
  const note = (await page.locator('[data-testid="api-key-blocked-note"]').innerText()).trim();
  check(note.includes("Forward-Auth"), `${tag}: the disabled form says why (${note.slice(0, 40)}…)`);
  check((await page.locator('[data-testid="api-key-expiry-picker"]').count()) === 0, `${tag}: no expiry picker while minting is off`);
  const text = (await band.innerText()).replace(/\s+/g, " ");
  check(text.includes("REST API") && !/CLI/.test(text), `${tag}: API Keys wording is MCP / REST API (no CLI claim)`);
  check((await page.locator('[data-testid="api-key-reveal"]').count()) === 0, `${tag}: no plaintext reveal without a fresh key`);

  // Local admin: 我的 Key / 全员 Key, backed by GET …/api-keys?all=1.
  const scopeGroup = '[role="radiogroup"][aria-label="API Key 范围"]';
  check((await page.locator(scopeGroup).count()) === 1, `${tag}: admin sees the 我的 Key / 全员 Key toggle`);
  await lastRadioVisible(page, "API Key 范围", viewport);
  const allResp = page.waitForResponse((r) => r.url().includes("/api/plugins/account-bindings/api-keys?all=1"), { timeout: 10_000 });
  await radio(page, "API Key 范围", 1);
  const all = await allResp.then((r) => r.status(), () => 0);
  check(all === 200, `${tag}: 全员 Key reads ?all=1 (HTTP ${all})`);
  const allReady = await page
    .waitForSelector('[data-testid="api-keys"][data-scope="all"][data-state="ready"]', { timeout: 10_000 })
    .then(() => true, () => false);
  check(allReady, `${tag}: 全员 Key list rendered`);
  await radio(page, "API Key 范围", 0);
  const mineReady = await page
    .waitForSelector('[data-testid="api-keys"][data-scope="mine"][data-state="ready"]', { timeout: 10_000 })
    .then(() => true, () => false);
  check(mineReady, `${tag}: back to 我的 Key`);

  // Manual refresh re-reads the list.
  const again = page.waitForResponse((r) => /\/api\/plugins\/account-bindings\/api-keys(?:\?|$)/.test(r.url()), { timeout: 10_000 });
  await page.locator('[data-testid="api-key-refresh"]').click();
  const refreshed = await again.then((r) => r.status(), () => 0);
  check(refreshed === 200, `${tag}: API Key list refresh button re-reads the list (HTTP ${refreshed})`);
  await page.waitForSelector('[data-testid="api-keys"][data-state="ready"]', { timeout: 10_000 });
  await page.waitForTimeout(300);

  await noInnerOverflow(page, '[data-testid="api-keys"], [data-testid="api-keys"] > div', `${tag} API Keys band`);
  await insideViewport(page, '[data-testid="api-key-refresh"]', viewport, `${tag} API Key refresh button`);
  await insideViewport(page, '[data-testid="api-key-create-submit"]', viewport, `${tag} 生成 Key button`);
  await noSecretInAttributes(page, `${tag} system page`);
}

/**
 * Google Colab section under the hub's --mock (colab module mounted, provider disabled): a calm
 * standby card with the enable steps and the configured-concurrency note, no write buttons,
 * no crit tone, only `GET /api/plugins/colab/status` read (also on manual refresh), and the
 * section fits `viewport` without inner overflow.
 */
async function checkColab(page, tag, viewport) {
  const sel = '[data-testid="colab-panel"]';
  const settled = await page
    .waitForSelector(`${sel}:not([data-state="loading"])`, { timeout: 15_000 })
    .then(() => true, () => false);
  check(settled, `${tag}: Colab section rendered on the cloud page`);
  if (!settled) return;
  const panel = page.locator(sel);
  await panel.scrollIntoViewIfNeeded();
  const state = await panel.getAttribute("data-state");
  check(state === "disabled", `${tag}: Colab reads the mock's disabled provider (data-state=${state})`);
  check((await panel.locator('[data-testid="colab-standby"]').count()) === 1, `${tag}: Colab shows the standby card`);
  check((await panel.locator('[data-tone="crit"]').count()) === 0, `${tag}: Colab standby carries no crit tone`);
  const text = (await panel.innerText()).replace(/\s+/g, " ");
  // The concurrency note comes from the Hub's configured limit; the disabled mock reports none,
  // so the UI must say so instead of claiming a built-in number.
  const conc = panel.locator('[data-testid="colab-concurrency"]');
  const concText = (await conc.innerText().catch(() => "")).replace(/\s+/g, " ");
  const concLimit = await conc.getAttribute("data-limit").catch(() => null);
  check(
    concText.includes("每账号并发上限") && concLimit === "" && concText.includes("未上报") && !/maxConcurrent=/.test(concText),
    `${tag}: Colab concurrency note reads the configured limit (none reported by the mock: data-limit="${concLimit}")`
  );
  check(
    text.includes("plugins.yaml") && text.includes("plugins.providers.colab.enabled: true"),
    `${tag}: Colab standby says how to enable the provider`
  );
  check(
    (await panel.locator('[data-testid="colab-start-session"], [data-testid="colab-submit-job"]').count()) === 0,
    `${tag}: no Colab start / submit while the provider is disabled`
  );
  check(
    (await panel.locator('[data-testid="colab-status-band"], [data-testid="colab-sessions"], [data-testid="colab-jobs"]').count()) === 0,
    `${tag}: no CCU band / sessions / jobs while the provider is disabled`
  );

  // Manual refresh re-reads /status (with usage) and nothing else.
  const again = page.waitForResponse((r) => r.url().includes("/api/plugins/colab/status"), { timeout: 10_000 });
  await page.locator('[data-testid="colab-refresh"]').click();
  const refreshed = await again.then((r) => r.status(), () => 0);
  check(refreshed === 200, `${tag}: Colab refresh re-reads /status (HTTP ${refreshed})`);
  await page.waitForSelector('[data-testid="colab-refresh"]:not([disabled])', { timeout: 10_000 }).catch(() => {});
  await page.waitForTimeout(300);
  const paths = [...new Set(colabRequests.filter((r) => r.page === page).map((r) => `${r.method} ${r.path}`))];
  check(
    paths.length === 1 && paths[0] === "GET /api/plugins/colab/status",
    `${tag}: Colab reads only GET /api/plugins/colab/status while disabled (${paths.join(", ") || "none"})`
  );

  await noInnerOverflow(page, `${sel}, ${sel} > *, ${sel} [data-testid="colab-standby"] > *, ${sel} ol li`, `${tag} Colab section`);
  await insideViewport(page, sel, viewport, `${tag} Colab section`);
  await insideViewport(page, '[data-testid="colab-refresh"]', viewport, `${tag} Colab refresh button`);
  await insideViewport(page, '[data-testid="colab-checklist"]', viewport, `${tag} Colab checklist`);
  await noMiddleDot(page, `${tag} Colab`);
}

const SCNET_HPC = "/api/plugins/cloud/scnet/hpc/jobs";

/**
 * SCNet BW1000 HPC / Slurm panel under the hub's --mock (the mock provider serves the synthetic
 * `mock-bw1000` region): the cluster picker, the 3 mock queues with free / total node bars and the
 * ≥15 核 tag on the BW1000 queues, the seeded running + queued jobs with 取消 (opening and
 * dismissing the confirm dialog sends nothing), the efile browser (home listing with folders first,
 * folder navigation, breadcrumbs, writer controls) and the submit dialog defaults (1 node, ppn 15,
 * dcu 1, 02:00:00) with the BW1000 ppn guard reacting to ppn 4. With `roundTrip` it also submits a
 * job and cancels it through the confirm dialog, asserting `confirm: true` on the wire. Fits
 * `viewport`, zero U+00B7.
 */
async function checkScnetHpc(page, tag, viewport, { roundTrip = false, shots = "" } = {}) {
  const sel = '[data-testid="scnet-hpc-panel"]';
  const settled = await seen(page, `${sel}:not([data-state="loading"])`, 15_000);
  check(settled, `${tag}: SCNet HPC panel rendered on the cloud page`);
  if (!settled) return false;
  const panel = page.locator(sel);
  await panel.scrollIntoViewIfNeeded();
  const state = await panel.getAttribute("data-state");
  const mock = await panel.getAttribute("data-mock");
  check(state === "ready" && mock === "true", `${tag}: SCNet HPC reads the mock BW1000 region (data-state=${state}, data-mock=${mock})`);
  if (state !== "ready") return false;
  check((await panel.getByText("模拟数据", { exact: true }).count()) === 1, `${tag}: SCNet HPC marks the mock data`);
  check((await panel.locator('[data-tone="crit"]').count()) === 0, `${tag}: SCNet HPC mock carries no crit tone`);

  const clusterOpts = (await panel.locator('[data-testid="scnet-hpc-cluster"] option').allInnerTexts()).map((t) => t.trim());
  check(clusterOpts.length >= 1 && clusterOpts[0].includes("Mock"), `${tag}: SCNet cluster picker lists the mock cluster (${clusterOpts.join(" | ")})`);

  // Queues: free / total nodes, per-node limits, walltime; the BW1000 ppn rule tagged where it applies.
  check(await seen(page, `${sel} [data-testid="scnet-hpc-queue"]`, 10_000), `${tag}: SCNet queues listed`);
  const queues = await panel.locator('[data-testid="scnet-hpc-queue"]').evaluateAll((els) =>
    els.map((el) => ({ name: el.dataset.queue, load: el.dataset.load, text: (el.textContent || "").replace(/\s+/g, " ") }))
  );
  const normal = queues.find((q) => q.name === "kshdnormal");
  const cpuOnly = queues.find((q) => q.name === "xahdnormal");
  check(
    queues.length === 3 &&
      Boolean(normal) &&
      /14\s*\/\s*64/.test(normal.text) &&
      normal.text.includes("72:00:00") &&
      normal.text.includes("≥15 核") &&
      Boolean(cpuOnly) &&
      !cpuOnly.text.includes("≥15 核") &&
      queues.every((q) => q.load && q.load !== "unknown"),
    `${tag}: SCNet queues show free / total nodes, walltime and the BW1000 tag (${queues.map((q) => `${q.name}:${q.load}`).join(", ")})`
  );

  // Jobs: the seeded running + queued jobs; 取消 only on active rows.
  const jobs = await panel.locator('[data-testid="scnet-hpc-job"]').evaluateAll((els) =>
    els.map((el) => ({ id: el.dataset.jobId, phase: el.dataset.phase, cancel: el.querySelectorAll('[data-testid="scnet-hpc-cancel"]').length }))
  );
  const active = (p) => p === "running" || p === "pending";
  check(
    jobs.some((j) => j.id === "900101" && j.phase === "running") &&
      jobs.some((j) => j.id === "900102" && j.phase === "pending") &&
      jobs.every((j) => j.cancel === (active(j.phase) ? 1 : 0)),
    `${tag}: SCNet jobs listed with 取消 on active rows only (${jobs.map((j) => `${j.id}:${j.phase}${j.cancel ? "+取消" : ""}`).join(", ")})`
  );

  // 取消 asks first: dismissing the confirm dialog must send nothing.
  let cancelPosts = 0;
  const onCancelReq = (r) => {
    if (r.method() === "POST" && r.url().includes(`${SCNET_HPC}/`) && r.url().endsWith("/cancel")) cancelPosts += 1;
  };
  page.on("request", onCancelReq);
  await panel.locator('[data-testid="scnet-hpc-job"][data-job-id="900102"] [data-testid="scnet-hpc-cancel"]').click();
  const confirm = page.locator('[data-testid="confirm-dialog"]');
  const asked = await confirm.waitFor({ timeout: 5_000 }).then(() => true, () => false);
  check(asked && (await confirm.innerText()).includes("900102"), `${tag}: SCNet 取消 opens a confirm dialog naming the job`);
  if (asked) {
    await confirm.getByRole("button", { name: "保留" }).click();
    await confirm.waitFor({ state: "hidden", timeout: 5_000 }).catch(() => {});
  }
  await page.waitForTimeout(300);
  page.off("request", onCancelReq);
  check(cancelPosts === 0, `${tag}: dismissing the SCNet confirm dialog sends no cancel request (${cancelPosts})`);
  await scrollUnlocked(page, `${tag} SCNet confirm dialog closed`);

  // efile: home listing (folders first) → open a sub-folder → breadcrumbs.
  const toggle = panel.locator('[data-testid="scnet-efile-toggle"]');
  if ((await toggle.getAttribute("aria-expanded")) !== "true") await toggle.click();
  check(await seen(page, `${sel} [data-testid="scnet-efile-entry"]`, 10_000), `${tag}: efile lists the home folder`);
  const efile = panel.locator('[data-testid="scnet-efile"]');
  const efileEntries = () =>
    efile.locator('[data-testid="scnet-efile-entry"]').evaluateAll((els) => els.map((el) => `${el.dataset.dir === "true" ? "d" : "f"}:${el.dataset.name}`));
  const home = (await efile.getAttribute("data-path")) || "";
  const names = await efileEntries();
  const firstFile = names.findIndex((n) => n.startsWith("f:"));
  check(
    home.startsWith("/public/home/") &&
      names.includes("d:work") &&
      names.includes("d:datasets") &&
      firstFile > 0 &&
      names.slice(firstFile).every((n) => n.startsWith("f:")),
    `${tag}: efile home lists folders first (${home}: ${names.join(", ")})`
  );
  check(
    (await efile.locator('[data-testid="scnet-efile-mkdir"]').count()) === 1 && (await efile.locator('[data-testid="scnet-efile-submit-here"]').count()) === 1,
    `${tag}: efile offers 新建文件夹 / 在此目录提交作业 to a writer`
  );
  await efile.locator('[data-testid="scnet-efile-entry"][data-name="work"] button').click();
  const inWork = await page
    .waitForFunction((s) => ((document.querySelector(s) || {}).getAttribute?.("data-path") || "").endsWith("/work"), `${sel} [data-testid="scnet-efile"]`, { timeout: 10_000 })
    .then(() => true, () => false);
  const workNames = inWork ? await efileEntries() : [];
  const crumbs = (await efile.locator('[data-testid="scnet-efile-path"]').innerText()).replace(/\s+/g, "");
  check(inWork && workNames.length >= 2 && workNames.every((n) => n.startsWith("d:")) && crumbs.endsWith("work"), `${tag}: efile opens a sub-folder with breadcrumbs (${crumbs}: ${workNames.join(", ")})`);

  // Submit dialog: defaults, workDir from the efile folder, the BW1000 ppn guard.
  await panel.locator('[data-testid="scnet-hpc-submit"]').click();
  const sd = page.locator('[data-testid="scnet-hpc-submit-dialog"]');
  const opened = await sd.waitFor({ timeout: 5_000 }).then(() => true, () => false);
  check(opened, `${tag}: 提交 BW1000 作业 opens the submit dialog`);
  if (opened) {
    await page.waitForTimeout(350);
    const val = (id) => sd.locator(`[data-testid="scnet-hpc-field-${id}"]`).inputValue();
    const d = {
      queue: await val("queue"),
      nnodes: await val("nnodes"),
      ppn: await val("ppn"),
      dcu: await val("dcu"),
      wallTime: await val("walltime"),
      workDir: await val("workdir"),
    };
    check(
      d.queue === "kshdnormal" && d.nnodes === "1" && d.ppn === "15" && d.dcu === "1" && d.wallTime === "02:00:00" && d.workDir === `${home}/work`,
      `${tag}: submit defaults to 1 node / ppn 15 / dcu 1 / 02:00:00 in the open efile folder (${JSON.stringify(d)})`
    );
    const guard = sd.locator('[data-testid="scnet-hpc-guard"]');
    check(
      (await guard.getAttribute("data-target")) === "true" && (await guard.getAttribute("data-low")) === "false" && (await guard.innerText()).includes("15 核"),
      `${tag}: the BW1000 guard states the 15-core rule`
    );
    const ppn = sd.locator('[data-testid="scnet-hpc-field-ppn"]');
    await ppn.fill("4");
    check(
      (await guard.getAttribute("data-low")) === "true" && (await sd.locator('[data-testid="scnet-hpc-allow-low"]').count()) === 1 && (await guard.innerText()).includes("BW1000_LOW_PPN"),
      `${tag}: ppn 4 trips the BW1000 guard with an explicit override`
    );
    if (shots) {
      await overlayFits(page, '[data-testid="scnet-hpc-submit-dialog"]', `${tag} SCNet submit dialog`);
      await insideViewport(page, '[data-testid="scnet-hpc-submit-dialog"]', viewport, `${tag} SCNet submit dialog`);
      await noMiddleDot(page, `${tag} SCNet submit dialog`);
      await elementShot(page, '[data-testid="scnet-hpc-submit-dialog"]', `${shots}-scnet-hpc-submit${viewport < 1024 ? `-${viewport}` : ""}.png`);
    }
    await ppn.fill("15");
    check((await guard.getAttribute("data-low")) === "false", `${tag}: ppn 15 clears the BW1000 guard`);

    if (roundTrip) {
      await sd.locator('[data-testid="scnet-hpc-field-name"]').fill("ui-smoke-hpc");
      await sd.locator('[data-testid="scnet-hpc-field-cmd"]').fill("bash run_bw1000.sh");
      const subReq = page.waitForRequest((r) => r.method() === "POST" && r.url().includes(`${SCNET_HPC}/submit`), { timeout: 10_000 });
      const subRes = page.waitForResponse((r) => r.url().includes(`${SCNET_HPC}/submit`), { timeout: 10_000 });
      await sd.locator('[data-testid="scnet-hpc-submit-confirm"]').click();
      const body = await subReq.then((r) => r.postDataJSON(), () => null);
      const res = await subRes.catch(() => null);
      const json = res ? await res.json().catch(() => ({})) : {};
      check(
        Boolean(res) && res.status() === 200 && Boolean(body) && body.ppn === 15 && body.dcu === 1 && body.nnodes === 1 && body.wallTime === "02:00:00" && !("allowLowPpn" in body),
        `${tag}: submit POSTs ppn 15 / dcu 1 / 1 node / 02:00:00 without an override (HTTP ${res ? res.status() : "none"})`
      );
      await sd.waitFor({ state: "hidden", timeout: 5_000 }).catch(() => {});
      const newId = String(json.jobId || "");
      const row = `${sel} [data-testid="scnet-hpc-job"][data-job-id="${newId}"]`;
      check(Boolean(newId) && (await seen(page, `${row}[data-phase="pending"]`, 10_000)), `${tag}: the submitted job ${newId} appears as 排队中`);
      if (newId) {
        await closeToasts(page);
        await page.locator(`${row} [data-testid="scnet-hpc-cancel"]`).click();
        check(await confirm.waitFor({ timeout: 5_000 }).then(() => true, () => false), `${tag}: cancelling ${newId} asks first`);
        const cReq = page.waitForRequest((r) => r.method() === "POST" && r.url().endsWith(`${SCNET_HPC}/${newId}/cancel`), { timeout: 10_000 });
        const cRes = page.waitForResponse((r) => r.url().endsWith(`${SCNET_HPC}/${newId}/cancel`), { timeout: 10_000 });
        await page.waitForTimeout(300);
        await confirm.getByRole("button", { name: "取消作业" }).click();
        const cBody = await cReq.then((r) => r.postDataJSON(), () => null);
        const cStatus = await cRes.then((r) => r.status(), () => 0);
        check(cStatus === 200 && Boolean(cBody) && cBody.confirm === true && Boolean(cBody.clusterId), `${tag}: cancel POSTs confirm: true (HTTP ${cStatus}, ${JSON.stringify(cBody)})`);
        check(await seen(page, `${row}[data-phase="cancelled"]`, 10_000), `${tag}: the cancelled job shows 已取消 without a 取消 button`);
        await closeToasts(page);
      }
    } else {
      await page.keyboard.press("Escape");
      await sd.waitFor({ state: "hidden", timeout: 5_000 }).catch(() => {});
    }
    await scrollUnlocked(page, `${tag} SCNet submit dialog closed`);
  }

  await noInnerOverflow(
    page,
    `${sel}, ${sel} [data-testid="scnet-hpc-queue"], ${sel} [data-testid="scnet-hpc-job"], ${sel} [data-testid="scnet-efile-path"], ${sel} [data-testid="scnet-efile"] > div`,
    `${tag} SCNet HPC panel`
  );
  await insideViewport(page, sel, viewport, `${tag} SCNet HPC panel`);
  await insideViewport(page, '[data-testid="scnet-hpc-submit"]', viewport, `${tag} SCNet submit button`);
  await insideViewport(page, '[data-testid="scnet-hpc-refresh"]', viewport, `${tag} SCNet refresh button`);
  await insideViewport(page, '[data-testid="scnet-hpc-cluster"]', viewport, `${tag} SCNet cluster picker`);
  await noMiddleDot(page, `${tag} SCNet HPC`);
  return true;
}

/** Full-page shots: start from the top so the sticky header is not captured mid-page. */
// ── Cloud instance → Slurm node ──────────────────────────────────────────────
const CLOUD_SLURM_LIST = "/api/plugins/cloud/slurm-attachments";
/** The --mock Hub's running full-GPU instance (status running, 1x RTX 4090D). */
const MOCK_SLURM_PROVIDER = "autodl";
const MOCK_SLURM_INSTANCE = "autodl-mock-4090d";

/** Same-origin JSON GET from inside the page (the Hub session applies); null on any failure. */
async function pageJson(page, url) {
  return page.evaluate(async (u) => {
    try {
      const r = await fetch(u, { credentials: "include" });
      return r.ok ? await r.json() : null;
    } catch {
      return null;
    }
  }, url);
}

/**
 * Cleanup for a cloud-to-Slurm run that bailed out mid-way: closes the 移出 confirm if it is still open
 * (dismissing sends nothing), then POSTs the same strict `{ confirm: true }` detach the dialog sends,
 * straight from the page (the Hub session applies). Best effort, never throws.
 */
async function detachCloudSlurmLeftover(page, tag, detachPath) {
  const dlg = page.locator('[data-testid="cloud-slurm-detach-dialog"]');
  if (await dlg.isVisible().catch(() => false)) {
    await page.keyboard.press("Escape").catch(() => {});
    await dlg.waitFor({ state: "hidden", timeout: 3_000 }).catch(() => {});
  }
  const status = await page
    .evaluate(async (u) => {
      try {
        const r = await fetch(u, {
          method: "POST",
          credentials: "include",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ confirm: true }),
        });
        return r.status;
      } catch {
        return 0;
      }
    }, detachPath)
    .catch(() => 0);
  notes.push(`note ${tag}: cloud-to-Slurm run stopped before its own 移出 Slurm, cleanup detach sent (HTTP ${status})`);
}

/**
 * Cloud → Slurm round trip on the mock's running GPU instance: 接入 Slurm (only on GPU-running rows)
 * → the Slurm 已接入 strip names node, zone-cloud and the tunnel port → (`full`) the node is filed
 * under 云端 on the Monitor, never Zone A, and dismissing the 移出 confirm sends nothing → 移出 Slurm
 * confirmed POSTs `confirm: true` → strip gone, 接入 Slurm back, no attachment and no node card left.
 * Resolves whether the round trip ran.
 */
async function checkCloudSlurm(page, tag, viewport, { full = false, shots = "" } = {}) {
  const listing = await pageJson(page, CLOUD_SLURM_LIST);
  check(
    Boolean(listing) && listing.enabled === true && Array.isArray(listing.attachments),
    `${tag}: cloud-to-Slurm list answers (enabled ${listing && listing.enabled}, mock ${listing && listing.mock}, partition ${listing && listing.partition})`
  );
  const row = `[data-testid="cloud-instance"][data-instance-id="${MOCK_SLURM_INSTANCE}"]`;
  if (!(await seen(page, row, 10_000))) {
    check(false, `${tag}: the mock running GPU instance is listed (${MOCK_SLURM_INSTANCE})`);
    return false;
  }
  const attachBtn = page.locator(`${row} [data-testid="cloud-slurm-attach"]`);
  const detachBtn = page.locator(`${row} [data-testid="cloud-slurm-detach"]`);
  const badge = page.locator(`${row} [data-testid="cloud-slurm-badge"]`);
  const offered = await attachBtn.waitFor({ timeout: 10_000 }).then(() => true, () => false);
  check(offered && (await badge.count()) === 0, `${tag}: 接入 Slurm offered on the running GPU instance, no strip yet (badges ${await badge.count()})`);
  const offeredPhases = await page.locator('[data-testid="cloud-instance"]').evaluateAll((els) =>
    els.filter((el) => el.querySelector('[data-testid="cloud-slurm-attach"]')).map((el) => el.dataset.phase)
  );
  check(offeredPhases.length >= 1 && offeredPhases.every((p) => p === "billing"), `${tag}: 接入 Slurm only on GPU-running rows (${offeredPhases.join(",") || "none"})`);
  if (!offered) return false;

  // 接入 Slurm: one POST, the strip appears with the Hub's node name / partition / port.
  const attachPath = `/api/plugins/cloud/${MOCK_SLURM_PROVIDER}/instances/${MOCK_SLURM_INSTANCE}/slurm-attach`;
  const detachPath = `/api/plugins/cloud/${MOCK_SLURM_PROVIDER}/instances/${MOCK_SLURM_INSTANCE}/slurm-detach`;
  // Set once 接入 Slurm is clicked, cleared once the confirmed 移出 Slurm answers 200. Any early return
  // or throw in between still detaches in `finally`, so a desktop failure never leaves the mock
  // attached and cascades into the mobile pass (接入 Slurm would not be offered there).
  let attachedInRun = false;
  try {
    await attachBtn.scrollIntoViewIfNeeded().catch(() => {});
    const attachRes = page.waitForResponse((r) => r.request().method() === "POST" && new URL(r.url()).pathname === attachPath, { timeout: 15_000 });
    attachedInRun = true;
    await attachBtn.click();
    const res = await attachRes.catch(() => null);
    const body = res ? await res.json().catch(() => null) : null;
    const att = (body && body.attachment) || {};
    const node = String(att.nodeName || "");
    const port = String(att.localPort || "");
    check(
      Boolean(res) && res.status() === 200 && Boolean(body) && body.ok === true && Boolean(node) && att.partition === "zone-cloud" && /^\d+$/.test(port),
      `${tag}: 接入 Slurm POSTs once and the Hub attaches (HTTP ${res ? res.status() : "?"}, ${node} / ${att.partition} / ${port})`
    );
    const attached = await seen(page, `${row} [data-testid="cloud-slurm-badge"][data-status="attached"]`, 10_000);
    const badgeText = attached ? (await badge.innerText()).replace(/\s+/g, " ").trim() : "";
    check(
      attached && badgeText.includes("Slurm 已接入") && Boolean(node) && badgeText.includes(node) && badgeText.includes("zone-cloud") && badgeText.includes(port),
      `${tag}: the Slurm 已接入 strip names node, partition and tunnel port (${badgeText})`
    );
    check((await attachBtn.count()) === 0 && (await detachBtn.count()) === 1, `${tag}: 接入 Slurm turns into 移出 Slurm on the same row`);
    await closeToasts(page);
    await page.mouse.move(5, 5);
    await noInnerOverflow(page, `${row}, ${row} [data-testid="cloud-slurm-badge"]`, `${tag} attached instance row`);
    if (viewport < 1024) {
      await insideViewport(page, `${row} [data-testid="cloud-slurm-badge"]`, viewport, `${tag} Slurm strip`);
      await insideViewport(page, `${row} [data-testid="cloud-slurm-detach"]`, viewport, `${tag} 移出 Slurm button`);
    }
    await noHorizontalOverflow(page, `${tag} cloud (Slurm attached)`);
    await zeroIdleGpu(page, `${tag} cloud (Slurm attached)`);
    if (viewport >= 1024) {
      await elementShot(page, row, `${shots}-cloud-slurm-row.png`);
      await toTop(page);
      await shot(page, `${shots}-cloud-slurm.png`, true);
    } else {
      await elementShot(page, row, `${shots}-cloud-slurm-390.png`);
    }

    if (full && node) {
      // The attached node is a fleet card filed under 云端 (zone-cloud → cloud), never under Zone A.
      await nav(page, 0);
      const card = `[data-node-id="${node}"]`;
      const inFleet = await seen(page, card, 15_000);
      const zoneRadio = (needle) => page.locator('[role="radiogroup"][aria-label="按区域筛选"] [role="radio"]', { hasText: needle }).first();
      let inZoneA = -1;
      let inCloud = -1;
      if (inFleet) {
        await zoneRadio("Zone A").click();
        await page.waitForTimeout(700);
        inZoneA = await page.locator(card).count();
        await zoneRadio("云端").click();
        await page.waitForTimeout(700);
        inCloud = await page.locator(card).count();
        await page.locator('[role="radiogroup"][aria-label="按区域筛选"] [role="radio"]').first().click();
        await page.waitForTimeout(400);
      }
      check(inFleet && inZoneA === 0 && inCloud >= 1, `${tag}: the zone-cloud node is filed under 云端, not Zone A (fleet ${inFleet}, Zone A ${inZoneA}, 云端 ${inCloud})`);
      await nav(page, 3);
      check(await seen(page, `${row} [data-testid="cloud-slurm-badge"][data-status="attached"]`, 15_000), `${tag}: the strip survives a page reload (GET ${CLOUD_SLURM_LIST})`);
      await page.waitForTimeout(400);
    }

    const dlg = page.locator('[data-testid="cloud-slurm-detach-dialog"]');
    if (full) {
      // 移出 Slurm asks first: dismissing the dialog must send nothing and keep the node attached.
      let posts = 0;
      const onReq = (r) => {
        if (r.method() === "POST" && new URL(r.url()).pathname === detachPath) posts += 1;
      };
      page.on("request", onReq);
      await detachBtn.click();
      const asked = await dlg.waitFor({ timeout: 5_000 }).then(() => true, () => false);
      const dlgText = asked ? (await dlg.innerText()).replace(/\s+/g, " ") : "";
      check(
        asked && dlgText.includes(node) && dlgText.includes("SSH 隧道") && dlgText.includes("zone-cloud") && dlgText.includes("不会关机"),
        `${tag}: 移出 Slurm asks first, naming the tunnel, node, partition and 不会关机 (${dlgText.slice(0, 96)})`
      );
      if (asked) {
        await dialogA11y(page, "移出 Slurm", `${tag} 移出 Slurm dialog`);
        await noMiddleDot(page, `${tag} 移出 Slurm dialog`);
        await page.waitForTimeout(400);
        await elementShot(page, '[data-testid="cloud-slurm-detach-dialog"]', `${shots}-cloud-slurm-detach-dialog.png`);
        await dlg.getByRole("button", { name: "保留" }).click();
        await dlg.waitFor({ state: "hidden", timeout: 5_000 }).catch(() => {});
      }
      await page.waitForTimeout(300);
      page.off("request", onReq);
      check(posts === 0 && (await badge.count()) === 1, `${tag}: dismissing 移出 Slurm sends nothing and the node stays attached (${posts} POST, badges ${await badge.count()})`);
      await scrollUnlocked(page, `${tag} 移出 Slurm dialog dismissed`);
    }

    // Confirmed 移出 Slurm: `confirm: true` on the wire, then the row is back to 接入 Slurm.
    await detachBtn.click();
    const asked = await dlg.waitFor({ timeout: 5_000 }).then(() => true, () => false);
    check(asked, `${tag}: 移出 Slurm opens the confirm dialog`);
    if (!asked) return false;
    if (viewport < 1024) {
      await page.waitForTimeout(400);
      await overlayFits(page, '[data-testid="cloud-slurm-detach-dialog"]', `${tag} 移出 Slurm dialog`);
      await insideViewport(page, '[data-testid="cloud-slurm-detach-dialog"]', viewport, `${tag} 移出 Slurm dialog panel`);
      await insideViewport(page, '[data-testid="cloud-slurm-detach-confirm"]', viewport, `${tag} 移出 Slurm confirm button`);
      await noMiddleDot(page, `${tag} 移出 Slurm dialog`);
    }
    const dReq = page.waitForRequest((r) => r.method() === "POST" && new URL(r.url()).pathname === detachPath, { timeout: 10_000 });
    const dRes = page.waitForResponse((r) => r.request().method() === "POST" && new URL(r.url()).pathname === detachPath, { timeout: 15_000 });
    await dlg.locator('[data-testid="cloud-slurm-detach-confirm"]').click();
    const dBody = await dReq.then((r) => r.postDataJSON(), () => null);
    const dStatus = await dRes.then((r) => r.status(), () => 0);
    check(dStatus === 200 && Boolean(dBody) && dBody.confirm === true, `${tag}: 移出 Slurm POSTs confirm: true (HTTP ${dStatus}, ${JSON.stringify(dBody)})`);
    if (dStatus === 200) attachedInRun = false;
    const gone = await page
      .waitForSelector(`${row} [data-testid="cloud-slurm-badge"]`, { state: "detached", timeout: 10_000 })
      .then(() => true, () => false);
    const back = await seen(page, `${row} [data-testid="cloud-slurm-attach"]`, 10_000);
    check(gone && back, `${tag}: the strip is gone and 接入 Slurm is back (gone ${gone}, button ${back})`);
    await dlg.waitFor({ state: "hidden", timeout: 5_000 }).catch(() => {});
    await scrollUnlocked(page, `${tag} 移出 Slurm dialog closed`);
    await closeToasts(page);

    // Leave the mock as found: no active attachment, no node card.
    const after = await pageJson(page, CLOUD_SLURM_LIST);
    const snap = await pageJson(page, "/api/plugins/monitor/snapshot");
    const leftAttachment = Boolean(after) && after.attachments.some((a) => a.instanceId === MOCK_SLURM_INSTANCE && a.status !== "detached");
    const leftNode = Boolean(snap) && Array.isArray(snap.nodes) && snap.nodes.some((n) => n.id === node);
    check(Boolean(after) && Boolean(snap) && !leftAttachment && !leftNode, `${tag}: mock left clean (attachment ${leftAttachment}, node card ${leftNode})`);
    await noHorizontalOverflow(page, `${tag} cloud (Slurm detached)`);
    return true;
  } finally {
    if (attachedInRun) await detachCloudSlurmLeftover(page, tag, detachPath);
  }
}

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
 * When `opts.idleDomBudgetMs` is set, also observes `[data-testid="node-card"]` across an idle
 * SSE window with a MutationObserver to verify unchanged cards do not mutate the DOM on ticks.
 */
async function zeroIdleGpu(page, tag, opts = {}) {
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
  if (opts && typeof opts.idleDomBudgetMs === "number" && opts.idleDomBudgetMs > 0) {
    const budget = await page.evaluate(
      (ms) =>
        new Promise((resolve) => {
          const cards = [...document.querySelectorAll('[data-testid="node-card"]')];
          const byNode = Object.fromEntries(cards.map((el) => [el.dataset.nodeId || "?", 0]));
          let total = 0;
          const observers = cards.map((el) => {
            const id = el.dataset.nodeId || "?";
            const obs = new MutationObserver((records) => {
              const count = records.length;
              byNode[id] = (byNode[id] || 0) + count;
              total += count;
            });
            obs.observe(el, { childList: true, subtree: true, attributes: true, characterData: true });
            return obs;
          });
          window.setTimeout(() => {
            for (const obs of observers) obs.disconnect();
            resolve({ cardCount: cards.length, total, byNode });
          }, ms);
        }),
      opts.idleDomBudgetMs
    );
    const unchangedCount = Object.prototype.hasOwnProperty.call(budget.byNode, "node-win-b")
      ? budget.byNode["node-win-b"]
      : budget.total;
    check(
      budget.cardCount >= 1 && unchangedCount === 0 && budget.total === 0,
      `${tag}: idle SSE DOM mutation budget (${budget.cardCount} cards, total=${budget.total}, byNode=${JSON.stringify(budget.byNode)})`
    );
  }
  await noMiddleDot(page, tag);
}

/**
 * Fault-injection smoke: verify 401 Unauthorized and 503 Service Unavailable API responses render
 * the shell error banner gracefully with zero uncaught pageerror and no blank screen.
 */
async function checkFaultInjection(browser) {
  const scenarios = [
    {
      name: "fault-401",
      status: 401,
      body: { error: "Authentication required", code: "UNAUTHORIZED" },
      interceptMe: true,
      needle: "Authentication required",
    },
    {
      name: "fault-503",
      status: 503,
      body: { error: "Hub telemetry temporarily unavailable", code: "SERVICE_UNAVAILABLE" },
      interceptMe: false,
      needle: "Hub telemetry temporarily unavailable",
    },
  ];
  for (const sc of scenarios) {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, colorScheme: "dark", locale: "zh-CN" });
    const p = await ctx.newPage();
    const pageErrors = [];
    p.on("pageerror", (e) => pageErrors.push(e.message));
    try {
      await p.route(`${BASE}/api/**`, async (route) => {
        const pathname = new URL(route.request().url()).pathname;
        if (pathname === "/api/me") {
          if (sc.interceptMe) {
            await route.fulfill({ status: sc.status, contentType: "application/json", body: JSON.stringify(sc.body) });
          } else {
            await route.fulfill({
              status: 200,
              contentType: "application/json",
              body: JSON.stringify({ user: { id: "smoke", name: "Smoke", role: "viewer" }, authStrategy: "none" }),
            });
          }
          return;
        }
        if (
          pathname === "/api/plugins/monitor/snapshot" ||
          pathname === "/api/plugins" ||
          pathname === "/api/stream" ||
          pathname === "/events" ||
          pathname === "/api/plugins/monitor/stream"
        ) {
          await route.fulfill({ status: sc.status, contentType: "application/json", body: JSON.stringify(sc.body) });
          return;
        }
        await route.continue();
      });
      await p.goto(BASE, { waitUntil: "load" });
      const banner = p.locator('[data-testid="shell-error-banner"]');
      const bannerSeen = await banner.waitFor({ timeout: 10_000 }).then(() => true, () => false);
      const bannerText = bannerSeen ? (await banner.innerText()).replace(/\s+/g, " ").trim() : "";
      check(pageErrors.length === 0, `${sc.name}: zero uncaught pageerror (${pageErrors.join(" | ") || "none"})`);
      await brandHeader(p, sc.name);
      check(
        bannerSeen && bannerText.includes("接口访问受限或服务不可达") && bannerText.includes(sc.needle),
        `${sc.name}: graceful error banner rendered without blank screen (${bannerText || "missing"})`
      );
      await zeroIdleGpu(p, sc.name);
    } finally {
      await ctx.close();
    }
  }
}

/** ui-design absolute rule: the U+00B7 middle dot never appears in UI copy (built here, never typed). */
const MIDDLE_DOT = String.fromCharCode(0xb7);

/**
 * No U+00B7 in any rendered text node (script / style excluded), the document title, or the
 * title / aria-label / placeholder / alt attributes. Hits are reported with the dot spelled out.
 */
async function noMiddleDot(page, tag) {
  const hits = await page.evaluate((dot) => {
    const out = [];
    const show = (s) => s.replace(/\s+/g, " ").trim().slice(0, 48).split(dot).join("<U+00B7>");
    if (document.title.includes(dot)) out.push(`document.title "${show(document.title)}"`);
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) =>
        n.parentElement && n.parentElement.closest("script, style, noscript, template") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
    });
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const t = n.nodeValue || "";
      if (t.includes(dot)) out.push(`text "${show(t)}"`);
    }
    const attrs = ["title", "aria-label", "placeholder", "alt"];
    for (const el of document.querySelectorAll("[title], [aria-label], [placeholder], [alt]")) {
      for (const a of attrs) {
        const v = el.getAttribute(a);
        if (v && v.includes(dot)) out.push(`${el.tagName.toLowerCase()}[${a}] "${show(v)}"`);
      }
    }
    return out;
  }, MIDDLE_DOT);
  check(hits.length === 0, `${tag}: zero U+00B7 middle dots in text / title / labels (${hits.slice(0, 3).join(", ") || "none"})`);
}

/** Waits until the element's text contains `needle`; resolves to whether it did (never throws). */
/** Waits until `selector`'s text contains `needle` (a string) or matches it (a RegExp). */
async function waitText(page, selector, needle, timeout = 10_000) {
  const isRe = needle instanceof RegExp;
  try {
    await page.waitForFunction(
      ({ sel, txt, re, flags }) => {
        const text = (document.querySelector(sel) || {}).textContent || "";
        return re ? new RegExp(txt, flags).test(text) : text.includes(txt);
      },
      { sel: selector, txt: isRe ? needle.source : needle, re: isRe, flags: isRe ? needle.flags : "" },
      { timeout }
    );
    return true;
  } catch {
    return false;
  }
}

/**
 * After an overlay closes, every body lock must be fully released: the drawer's ref-counted inline
 * `overflow`, and the Radix dialog's react-remove-scroll attribute + outside `pointer-events: none`.
 */
async function scrollUnlocked(page, label) {
  const released = () =>
    document.body.style.overflow !== "hidden" &&
    !document.body.hasAttribute("data-scroll-locked") &&
    document.body.style.pointerEvents !== "none";
  const ok = await page.waitForFunction(released, null, { timeout: 5_000 }).then(() => true, () => false);
  const state = await page.evaluate(() => ({
    overflow: document.body.style.overflow || "''",
    scrollLocked: document.body.getAttribute("data-scroll-locked"),
    pointerEvents: document.body.style.pointerEvents || "''",
  }));
  check(ok, `${label}: <body> scroll lock released (${JSON.stringify(state)})`);
}

/** Radix dialog wiring: labelled modal, focus inside, scroll lock without a sideways body shift. */
async function dialogA11y(page, titleNeedle, label) {
  const r = await page.locator('[role="dialog"]').last().evaluate((el) => {
    const id = el.getAttribute("aria-labelledby");
    const title = id ? document.getElementById(id) : null;
    const active = document.activeElement;
    return {
      modal: el.getAttribute("aria-modal"),
      title: title ? title.textContent.replace(/\s+/g, " ").trim() : "",
      focusInside: Boolean(active && el.contains(active)),
      locked: document.body.hasAttribute("data-scroll-locked"),
      bodyMargin: getComputedStyle(document.body).marginRight,
    };
  });
  check(r.modal === "true" && r.title.includes(titleNeedle), `${label}: labelled modal dialog (title "${r.title}")`);
  check(r.focusInside, `${label}: focus moved into the dialog`);
  check(r.locked && r.bodyMargin === "0px", `${label}: scroll locked without a body margin shift (${r.bodyMargin})`);
}

/** Zone 公共目录 rows as rendered (`li[data-zone]` inside `scope`). */
async function zoneRows(page, scope) {
  return page.locator(`${scope} li[data-zone]`).evaluateAll((els) =>
    els.map((el) => ({
      zone: el.dataset.zone,
      health: el.dataset.health,
      path: ((el.querySelector('[data-testid="zone-mount-path"]') || {}).textContent || "").trim(),
    }))
  );
}

const ZONE_HEALTHS = ["healthy", "directory_only", "unmounted", "error"];

/** The fixed overlay that hosts a dialog / drawer must not scroll sideways either. */
async function overlayFits(page, selector, label) {
  const over = await page.locator(selector).evaluateAll((els) =>
    els
      .flatMap((el) => [el, el.parentElement].filter(Boolean))
      .filter((el) => el.scrollWidth > el.clientWidth + 1)
      .map((el) => `${el.tagName.toLowerCase()} ${el.scrollWidth}>${el.clientWidth}`)
  );
  check(over.length === 0, `${label}: overlay fits the viewport (${over.join(", ") || "all fit"})`);
}

/** Launch-panel resource preset groups (aria-labels of the segmented controls in `ResourceRow`). */
const RESOURCE_GROUPS = ["CPU 核数", "内存", "时限"];

async function noTruncatedRadios(page, groupLabel) {
  const group = page.locator(`[role="radiogroup"][aria-label="${groupLabel}"]`).first();
  const truncated = await group.locator('[role="radio"] .truncate').evaluateAll((els) =>
    els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => el.textContent)
  );
  check(truncated.length === 0, `${groupLabel}: every option label fits (${truncated.join(", ") || "none truncated"})`);
}

/** Element-only review shot (e.g. the launch panel with the borrow toggle on). */
async function elementShot(page, selector, name) {
  await page.locator(selector).first().screenshot({ path: path.join(OUT, name) });
  notes.push(`shot ${name}`);
}

// ── 共享存储 (shared storage page) ───────────────────────────────────────────
const ZONE_STORAGE = "/api/plugins/zones/storage";
const STORAGE_HEALTHS = [...ZONE_HEALTHS, "no_probe_node"];
const STORAGE_STATES = ["unmounted", "no-probe", "missing", "error", "empty", "ready"];
const DEFAULT_MOUNT = "/mnt/zone-shared";

/** Waits for `selector`; resolves whether it appeared (never throws). */
async function seen(page, selector, timeout = 10_000) {
  return page.waitForSelector(selector, { timeout }).then(() => true, () => false);
}

/** Closes every toast (the 撤销 toast lives 8 s and can cover the browser's lower rows). */
async function closeToasts(page) {
  const btns = page.locator('button[aria-label="关闭提示"]');
  for (let i = 0; i < 6 && (await btns.count()) > 0; i++) {
    await btns.first().click().catch(() => {});
    await page.waitForTimeout(120);
  }
  await page
    .waitForFunction(() => document.querySelectorAll('button[aria-label="关闭提示"]').length === 0, null, { timeout: 5_000 })
    .catch(() => {});
}

/** What the 共享存储 page shows right now (selection, header, browser, snippet). */
async function storageView(page) {
  return page.evaluate(() => {
    const q = (s) => document.querySelector(s);
    const ds = (s) => (q(s) || { dataset: {} }).dataset;
    const text = (s) => ((q(s) || {}).textContent || "").trim();
    const all = (s, f) => [...document.querySelectorAll(s)].map(f);
    return {
      zone: ds('[data-testid="storage-page"]').zone || "",
      health: ds('[data-testid="storage-topology"]').health || "",
      mount: text('[data-testid="storage-mount-path"]'),
      state: ds('[data-testid="storage-browser"]').state || "",
      view: ds('[data-testid="storage-browser"]').view || "",
      subpath: ds('[data-testid="storage-browser"]').subpath ?? "",
      entries: all('[data-testid="storage-entry"]', (el) => `${el.dataset.kind}:${el.dataset.name}`),
      repos: all('[data-testid="storage-hf-repo"]', (el) => el.dataset.repo),
      groups: all('[data-testid="storage-hf-group"]', (el) => el.dataset.group),
      crumbs: all('[data-testid="storage-breadcrumbs"] [data-subpath]', (el) => el.textContent.trim()),
      kind: ds('[data-testid="storage-snippets"]').kind || "",
      snippet: text('pre[data-testid="storage-snippet"]'),
    };
  });
}

/** Waits until the browser shows `subpath` / one of `state` / the header shows `mount` (resolves a boolean). */
async function waitBrowser(page, want, timeout = 15_000) {
  return page
    .waitForFunction(
      ({ subpath, state, mount }) => {
        const b = document.querySelector('[data-testid="storage-browser"]');
        const m = document.querySelector('[data-testid="storage-mount-path"]');
        if (!b) return false;
        if (subpath !== null && b.dataset.subpath !== subpath) return false;
        if (state !== null && !state.includes(b.dataset.state)) return false;
        if (mount !== null && (!m || m.textContent.trim() !== mount)) return false;
        return true;
      },
      { subpath: want.subpath ?? null, state: want.state ?? null, mount: want.mount ?? null },
      { timeout }
    )
    .then(() => true, () => false);
}

/**
 * 共享存储 page, read-only part (both widths): Zone rail (1440) or chip strip (390) with health,
 * the topology header, 刷新 → POST …/:zone/refresh, the four snippets, the 只读浏览 browser with its
 * breadcrumbs and state, Zone switching kept in the hash, a #/storage/<zone> deep link, and the
 * layout red lines (no overflow, no blur / fixed background / loops, no U+00B7).
 */
async function checkStorage(page, tag, viewport) {
  const ready = await seen(page, '[data-testid="storage-page"][data-state="ready"] [data-testid="storage-topology"]', 15_000);
  check(ready, `${tag}: 共享存储 page renders the Zone report`);
  if (!ready) return false;
  const title = await page.title();
  check(title.startsWith("REXP Lab Hub — 共享存储"), `${tag}: document title names the 共享存储 page (${title})`);
  const hash = await page.evaluate(() => location.hash);
  check(/^#\/storage(?:\/|$)/.test(hash), `${tag}: hash route follows the page (${hash})`);

  // Zone selector: rail cards at 1440, a horizontal chip strip at 390 (never both).
  const desktop = viewport >= 1024;
  const pick = desktop ? '[data-testid="storage-zone-card"]' : '[data-testid="storage-zone-chip"]';
  const zones = await page.locator(pick).evaluateAll((els) =>
    els.map((el) => ({
      zone: el.dataset.zone,
      health: el.dataset.health,
      current: el.getAttribute("aria-current") === "true",
      h: Math.round(el.getBoundingClientRect().height),
      meter: Boolean(el.querySelector('[role="meter"]')),
      text: el.textContent.replace(/\s+/g, " ").trim(),
    }))
  );
  check(["zone-a", "zone-b"].every((z) => zones.some((r) => r.zone === z)), `${tag}: Zone ${desktop ? "rail" : "strip"} lists Zone A + B (${zones.map((r) => `${r.zone}:${r.health}`).join(",")})`);
  check(zones.length > 0 && zones.every((r) => STORAGE_HEALTHS.includes(r.health)), `${tag}: every Zone carries a health state`);
  check(zones.filter((r) => r.current).length === 1, `${tag}: exactly one Zone is selected`);
  const hidden = desktop ? '[data-testid="storage-zone-strip"]' : '[data-testid="storage-zone-rail"]';
  check(await page.locator(hidden).isHidden(), `${tag}: only the ${desktop ? "rail" : "chip strip"} is shown at ${viewport}px`);
  if (desktop) {
    const heights = [...new Set(zones.map((r) => r.h))];
    check(heights.length === 1, `${tag}: Zone rail cards share one height (${heights.join(",")} px)`);
    check(zones.every((r) => /个节点|无节点/.test(r.text) && r.text.includes(DEFAULT_MOUNT)), `${tag}: rail cards show mount path and node count`);
    check(zones.every((r) => r.meter || r.text.includes("容量未上报")), `${tag}: rail cards show a capacity bar or say capacity is not reported`);
  }

  // Region B: topology + capacity header.
  const v = await storageView(page);
  check(v.mount === DEFAULT_MOUNT, `${tag}: header shows the mount path (${v.mount})`);
  check(STORAGE_HEALTHS.includes(v.health), `${tag}: header carries the health state (${v.health})`);
  const steps = await page.locator('[data-testid="storage-flow"] > li[data-testid]').count();
  check(steps === 3, `${tag}: topology reads 挂载路径 → 探测节点 → 挂载节点 (${steps} steps)`);
  const probe = (await page.locator('[data-testid="storage-flow-probe"]').innerText()).replace(/\s+/g, " ");
  check(/本机探测|经 SSH 探测|探测节点不存在|探测节点无执行配置/.test(probe), `${tag}: probe step says how the Hub probes (${probe})`);
  const nodes = (await page.locator('[data-testid="storage-flow-nodes"]').innerText()).replace(/\s+/g, " ");
  check(/^挂载节点 \d+/.test(nodes), `${tag}: node step counts the Zone's nodes (${nodes.slice(0, 40)})`);
  check((await page.locator('[data-testid="storage-capacity"]').count()) === 1, `${tag}: capacity panel present`);
  check(
    (await page.locator('[data-testid="storage-refresh"]').count()) === 1 && (await page.locator('[data-testid="storage-configure"]').isEnabled()),
    `${tag}: 刷新 and the admin 配置 are offered (local admin)`
  );
  check(
    (await page.locator(`[data-testid="storage-flow-mount"] button[title="复制挂载路径：${v.mount}"]`).count()) === 1,
    `${tag}: the mount path has its copy button`
  );

  // Region D: read-only browser.
  check((await page.locator('[data-testid="storage-readonly"]').innerText()).includes("只读浏览"), `${tag}: browser carries the 只读浏览 badge`);
  check(v.subpath === "" && v.crumbs.length === 1 && v.crumbs[0] === v.mount, `${tag}: root breadcrumb is the mount path (${v.crumbs.join(" / ")})`);
  check((await page.locator(`[data-testid="storage-breadcrumbs"] button[title="复制当前目录：${v.mount}"]`).count()) === 1, `${tag}: breadcrumbs copy the current folder`);
  check(STORAGE_STATES.includes(v.state), `${tag}: browser state is one of the known states (${v.state})`);
  if (v.health === "unmounted") {
    // The CI runner has no /mnt/zone-shared: the calm unmounted state with the admin's next step.
    check(v.state === "unmounted", `${tag}: an unmounted Zone shows the unmounted state (${v.state})`);
    const why = (await page.locator('[data-testid="storage-browser-state"]').innerText().catch(() => "")).replace(/\s+/g, " ");
    check(why.includes("共享目录未挂载") && why.includes(DEFAULT_MOUNT), `${tag}: unmounted state explains itself (${why.slice(0, 48)})`);
    check((await page.locator('[data-testid="storage-state-configure"]').count()) === 1, `${tag}: unmounted state offers 修改挂载配置 to the admin`);
    check((await page.locator('[data-testid="storage-browser"] [data-tone="crit"], [data-testid="storage-topology"] [data-tone="crit"]').count()) === 0, `${tag}: unmounted is not shown as a failure`);
  }

  // Region C: the snippet follows the chosen kind (and the browsed folder, see the config round trip).
  const group = "代码片段类型";
  const kinds = [
    ["env", (s) => s.startsWith("export HF_HUB_OFFLINE=1") && s.includes(`REXP_ZONE_SHARED_DIR=${v.mount}`)],
    ["slurm", (s) => s.startsWith("sbatch") && s.includes(`--partition=${v.zone}`) && s.includes("--export=ALL,HF_HUB_OFFLINE=1")],
    ["enroot", (s) => s.startsWith("srun") && s.includes(`--container-mounts=${v.mount}:${v.mount}:ro`)],
    ["python", (s) => s.startsWith("import os") && s.includes('os.environ["HF_HUB_OFFLINE"] = "1"')],
  ];
  for (let i = 0; i < kinds.length; i++) {
    const [kind, ok] = kinds[i];
    await radio(page, group, i);
    await seen(page, `[data-testid="storage-snippets"][data-kind="${kind}"]`, 5_000);
    const s = (await storageView(page)).snippet;
    check(ok(s), `${tag}: ${kind} snippet rendered (${s.split("\n")[0].slice(0, 56)})`);
  }
  await lastRadioVisible(page, group, viewport);
  await noTruncatedRadios(page, group);
  await radio(page, group, 0);
  check((await page.locator('[data-testid="storage-snippets"] button[title="复制离线变量片段"]').count()) === 1, `${tag}: the snippet has its copy button`);

  // 刷新 re-probes only this Zone (Hub cache bypassed).
  const refreshed = page.waitForResponse((r) => r.request().method() === "POST" && r.url().includes(`${ZONE_STORAGE}/${v.zone}/refresh`), { timeout: 10_000 });
  await page.locator('[data-testid="storage-refresh"]').click();
  const rs = await refreshed.then((r) => r.status(), () => 0);
  check(rs === 200, `${tag}: 刷新 re-probes ${v.zone} (POST …/${v.zone}/refresh HTTP ${rs})`);
  await page.waitForSelector('[data-testid="storage-refresh"]:not([disabled])', { timeout: 10_000 }).catch(() => {});
  check((await page.locator('[data-testid="storage-error"]').count()) === 0, `${tag}: no storage error after 刷新`);

  // Switching Zones: selection, header and hash (replaceState) follow; a hash edit deep-links back.
  const other = zones.find((r) => !r.current);
  if (other) {
    await page.locator(`${pick}[data-zone="${other.zone}"]`).click();
    const switched = await seen(page, `[data-testid="storage-page"][data-zone="${other.zone}"]`, 5_000);
    check(switched && (await page.locator(`${pick}[data-zone="${other.zone}"]`).getAttribute("aria-current")) === "true", `${tag}: selecting ${other.zone} switches the page`);
    const h = await page.evaluate(() => location.hash);
    check(h === `#/storage/${other.zone}`, `${tag}: the selected Zone is kept in the hash (${h})`);
    await page.evaluate((z) => {
      location.hash = `#/storage/${z}`;
    }, v.zone);
    check(await seen(page, `[data-testid="storage-page"][data-zone="${v.zone}"]`, 5_000), `${tag}: #/storage/${v.zone} deep link selects ${v.zone} without leaving the page`);
  }

  await page.mouse.move(5, 5);
  await page.waitForTimeout(300);
  await noHorizontalOverflow(page, `${tag} storage`);
  await noInnerOverflow(
    page,
    '[data-testid="storage-topology"], [data-testid="storage-topology"] > *, [data-testid="storage-flow"] > li, [data-testid="storage-snippets"], [data-testid="storage-snippets"] > *, pre[data-testid="storage-snippet"], [data-testid="storage-browser"], [data-testid="storage-browser"] > *',
    `${tag} storage page`
  );
  for (const id of ["storage-topology", "storage-refresh", "storage-configure", "storage-snippets", "storage-browser"]) {
    await insideViewport(page, `[data-testid="${id}"]`, viewport, `${tag} ${id}`);
  }
  await zeroIdleGpu(page, `${tag} storage`);
  return true;
}

/** Throwaway folder tree on the Hub host: a HF cache, nested folders, an empty folder, a link, a dotfile. */
function makeStorageFixture() {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "rexp-ui-zone-")));
  const touch = (rel, body = "fixture") => {
    fs.mkdirSync(path.dirname(path.join(root, rel)), { recursive: true });
    fs.writeFileSync(path.join(root, rel), body);
  };
  touch("README.md", "UI smoke fixture");
  touch("models/dlm/README.md");
  fs.mkdirSync(path.join(root, "datasets"));
  touch("hf_hub/version.txt", "1");
  touch("hf_hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/0123abcd/config.json", "{}");
  fs.mkdirSync(path.join(root, "hf_hub/models--Qwen--Qwen2.5-0.5B-Instruct/blobs"));
  fs.mkdirSync(path.join(root, "hf_hub/models--Qwen--Qwen2.5-0.5B-Instruct/refs"));
  fs.mkdirSync(path.join(root, "hf_hub/models--BAAI--bge-m3/snapshots"), { recursive: true });
  fs.mkdirSync(path.join(root, "hf_hub/datasets--openai--gsm8k/snapshots"), { recursive: true });
  touch(".hidden/never-listed.txt");
  let linked = true;
  try {
    fs.symlinkSync("models/dlm", path.join(root, "latest"));
  } catch {
    linked = false;
  }
  return { root, linked };
}

/**
 * Admin config round trip on the 共享存储 page against the hub's real routes, on a fixture folder
 * created on the Hub host (loopback Hub only; `UI_SMOKE_STORAGE_WRITE=0` skips it): a system path
 * is refused in the form, 保存 → PUT, 撤销 → DELETE, 保存 again → multi-level ?zone=&subpath=
 * browsing (raw list, HF cache view, filter, breadcrumbs, empty folder, symlink) with the snippets
 * following the folder, 撤销 of an edit → PUT of the previous override, 恢复默认 → DELETE. A
 * safety net DELETE runs whatever happens, so the Zone ends with its default config.
 */
async function storageWriteFlow(page, tag) {
  const host = new URL(BASE).hostname;
  if (!["127.0.0.1", "localhost", "[::1]", "::1"].includes(host) || process.env.UI_SMOKE_STORAGE_WRITE === "0") {
    notes.push(`skip ${tag}: 共享存储 config round trip (Hub is not on this host)`);
    return false;
  }
  let fixture;
  try {
    fixture = makeStorageFixture();
  } catch (err) {
    notes.push(`skip ${tag}: 共享存储 config round trip (fixture: ${err.message})`);
    return false;
  }
  const { root, linked } = fixture;
  // The Hub's PUT only takes a clean absolute POSIX path outside the system roots.
  if (!root.startsWith("/") || /^\/(?:etc|proc|sys|dev|boot|root|bin|sbin|lib|lib64|usr|var|run)(?:\/|$)/.test(root)) {
    fs.rmSync(root, { recursive: true, force: true });
    notes.push(`skip ${tag}: 共享存储 config round trip (temp dir ${root} is not a valid mount path)`);
    return false;
  }

  const zone = "zone-a";
  await page.locator(`[data-testid="storage-zone-card"][data-zone="${zone}"]`).click();
  await seen(page, `[data-testid="storage-page"][data-zone="${zone}"]`, 5_000);
  const dlg = '[data-testid="storage-config-dialog"]';
  const zoneUrl = `${ZONE_STORAGE}/${zone}`;
  const onZone = (method) => (r) => r.request().method() === method && new URL(r.url()).pathname === zoneUrl;
  const undoBtn = page.locator("[data-toast-viewport] button", { hasText: "撤销" });
  const openConfig = async () => {
    await page.locator('[data-testid="storage-configure"]').click();
    const open = await seen(page, dlg, 5_000);
    await page.waitForTimeout(350);
    return open;
  };
  const save = async (label) => {
    const put = page.waitForResponse(onZone("PUT"), { timeout: 15_000 });
    await page.locator('[data-testid="storage-config-save"]').click();
    const st = await put.then((r) => r.status(), () => 0);
    check(st === 200, `${tag}: ${label} writes the config (PUT HTTP ${st})`);
    await page.locator(dlg).waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
    return st === 200;
  };
  // Click something that reads a sub-folder; checks the ?zone=&subpath= GET and the rendered folder.
  const go = async (locator, subpath, label) => {
    const resp = page.waitForResponse(
      (r) => {
        if (r.request().method() !== "GET" || new URL(r.url()).pathname !== ZONE_STORAGE) return false;
        const qs = new URL(r.url()).searchParams;
        return qs.get("zone") === zone && qs.get("subpath") === subpath;
      },
      { timeout: 15_000 }
    );
    await locator.click();
    const st = await resp.then((r) => r.status(), () => 0);
    const shown = await waitBrowser(page, { subpath, state: ["ready", "empty"] });
    check(st === 200 && shown, `${tag}: ${label} reads ?zone=${zone}&subpath=${subpath} (HTTP ${st})`);
    return st === 200 && shown;
  };
  const openEntry = (name) => page.locator(`[data-testid="storage-entry"][data-name="${name}"] button[title^="打开 "]`);
  const crumb = (subpath) => page.locator(`[data-testid="storage-breadcrumbs"] button[data-subpath="${subpath}"]`);
  const toRoot = async () => {
    await crumb("").click();
    return waitBrowser(page, { subpath: "", state: ["ready"] });
  };

  try {
    // 1. The dialog: prefilled fields, auto probe node, the effect note, validation before any PUT.
    check(await openConfig(), `${tag}: 配置 opens the config dialog`);
    await dialogA11y(page, "配置", `${tag} storage config dialog`);
    const effect = (await page.locator('[data-testid="storage-config-effect"]').innerText()).replace(/\s+/g, " ");
    check(effect.includes("保存后立即写入 Hub 配置并重新探测，不修改各节点本机挂载"), `${tag}: config dialog states when and where the change applies`);
    check((await page.locator('[data-testid="storage-config-mount"]').inputValue()) === DEFAULT_MOUNT, `${tag}: mount path prefilled with the current one`);
    const opts = await page.locator('[data-testid="storage-config-probe"] option').evaluateAll((els) => els.map((o) => ({ value: o.value, text: o.textContent })));
    check(
      opts.length >= 2 && opts[0].value === "" && opts[0].text.includes("自动") && opts.slice(1).every((o) => o.value),
      `${tag}: probe node = 自动 + the Zone's nodes (${opts.map((o) => o.value || "auto").join(",")})`
    );
    check(await page.locator('[data-testid="storage-config-save"]').isDisabled(), `${tag}: 保存 stays disabled while nothing changed`);
    check((await page.locator('[data-testid="storage-config-reset"]').count()) === 0, `${tag}: no 恢复默认 on a default config`);
    let puts = 0;
    const countPut = (r) => {
      if (r.method() === "PUT" && r.url().includes(ZONE_STORAGE)) puts += 1;
    };
    page.on("request", countPut);
    await page.locator('[data-testid="storage-config-mount"]').fill("/etc/zone-shared");
    await page.locator('[data-testid="storage-config-save"]').click();
    check(await waitText(page, dlg, "挂载路径不能位于系统目录 /etc 下", 3_000), `${tag}: a system path is refused in the form`);
    await page.waitForTimeout(300);
    page.off("request", countPut);
    check(puts === 0, `${tag}: a refused path sends no PUT (${puts})`);
    await noMiddleDot(page, `${tag} storage config dialog`);
    await overlayFits(page, '[role="dialog"]', `${tag} storage config dialog`);
    await elementShot(page, dlg, "desktop-storage-config.png");

    // 2. 保存 → PUT: the fixture root replaces the unmounted state; 撤销 drops the override (DELETE).
    await page.locator('[data-testid="storage-config-mount"]').fill(root);
    if (await save("保存")) {
      check(await waitBrowser(page, { mount: root, subpath: "", state: ["ready"] }), `${tag}: the fixture root is listed after saving`);
      await scrollUnlocked(page, `${tag} storage config dialog closed`);
      check(await undoBtn.waitFor({ timeout: 5_000 }).then(() => true, () => false), `${tag}: the save toast offers 撤销`);
      const del = page.waitForResponse(onZone("DELETE"), { timeout: 15_000 });
      const reprobe = page.waitForResponse((r) => r.request().method() === "POST" && new URL(r.url()).pathname === `${zoneUrl}/refresh`, { timeout: 15_000 });
      await undoBtn.click();
      const ds = await del.then((r) => r.status(), () => 0);
      const rs = await reprobe.then((r) => r.status(), () => 0);
      check(ds === 200 && rs === 200, `${tag}: 撤销 of the first override drops it and re-probes (DELETE ${ds}, POST refresh ${rs})`);
      check(await waitBrowser(page, { mount: DEFAULT_MOUNT, subpath: "" }), `${tag}: back to ${DEFAULT_MOUNT} after 撤销`);
      check(await waitText(page, "[data-toast-viewport]", "已撤销", 5_000), `${tag}: 撤销 confirms in a toast`);
    }
    await closeToasts(page);

    // 3. 保存 again (with a note) and browse the fixture level by level.
    check(await openConfig(), `${tag}: 配置 opens again`);
    await page.locator('[data-testid="storage-config-mount"]').fill(root);
    await page.locator('[data-testid="storage-config-note"]').fill("UI smoke 夹具");
    if (!(await save("保存 with a note"))) return false;
    check(await waitBrowser(page, { mount: root, subpath: "", state: ["ready"] }), `${tag}: the fixture root is listed`);
    await closeToasts(page);
    let v = await storageView(page);
    check(["directory_only", "healthy"].includes(v.health), `${tag}: the fixture probes as a readable folder (${v.health})`);
    check((await page.locator('[data-testid="storage-note"]').innerText().catch(() => "")).includes("UI smoke 夹具"), `${tag}: the note is shown under the header`);
    check((await page.locator('[data-testid="storage-topology"]').innerText()).includes("自定义配置"), `${tag}: the header says 自定义配置`);
    const pct = (await page.locator('[data-testid="storage-capacity"]').getAttribute("data-pct")) || "";
    const capText = await page.locator('[data-testid="storage-capacity"]').innerText();
    check(/^[0-9]+$/.test(pct) && Number(pct) <= 100 && /[0-9] (?:B|KiB|MiB|GiB|TiB|PiB)/.test(capText), `${tag}: capacity measured on the fixture's filesystem (${pct}%)`);
    check((await page.locator(`[data-testid="storage-zone-card"][data-zone="${zone}"] [role="meter"]`).count()) === 1, `${tag}: the rail card shows the capacity bar`);
    const rootWant = ["dir:datasets", "dir:hf_hub", "dir:models", ...(linked ? ["symlink:latest"] : []), "file:README.md"];
    check(JSON.stringify(v.entries) === JSON.stringify(rootWant), `${tag}: root lists folders, links, then files, dotfiles hidden (${v.entries.join(",")})`);
    check(v.view === "raw" && (await page.locator('[role="radiogroup"][aria-label="目录视图"]').count()) === 0, `${tag}: no HF view toggle without HF repos`);
    check(
      (await page.locator(`[data-testid="storage-entry"][data-name="README.md"] button[title="复制完整路径：${root}/README.md"]`).count()) === 1 &&
        (await openEntry("README.md").count()) === 0,
      `${tag}: files copy their full path and are not opened`
    );
    await page.locator('[data-testid="storage-filter"]').fill("READ");
    v = await storageView(page);
    const footer = (await page.locator('[data-testid="storage-browser"] footer').innerText().catch(() => "")).replace(/\s+/g, " ");
    check(JSON.stringify(v.entries) === '["file:README.md"]' && footer.includes(`显示 1 / ${rootWant.length} 项`), `${tag}: the filter narrows the folder (${v.entries.join(",")}; ${footer.slice(0, 24)})`);
    await page.locator('[data-testid="storage-filter"]').fill("");

    // HuggingFace cache root: repo folders grouped as 模型 / 数据集, repo ids decoded.
    if (await go(openEntry("hf_hub"), "hf_hub", "opening hf_hub")) {
      v = await storageView(page);
      check(v.view === "hf" && JSON.stringify(v.groups) === '["models","datasets","other"]', `${tag}: HF cache shown as model / dataset groups (${v.view}: ${v.groups.join(",")})`);
      check(JSON.stringify(v.repos) === '["BAAI/bge-m3","Qwen/Qwen2.5-0.5B-Instruct","openai/gsm8k"]', `${tag}: repo ids decoded and sorted (${v.repos.join(",")})`);
      check(JSON.stringify(v.crumbs) === JSON.stringify([root, "hf_hub"]), `${tag}: breadcrumbs ${v.crumbs.join(" / ")}`);
      check(v.snippet.includes(`HF_HUB_CACHE=${root}/hf_hub`) && !v.snippet.includes("cd "), `${tag}: 离线变量 snippet points HF_HUB_CACHE at the cache root`);
      await page.locator('[data-testid="storage-filter"]').fill("gsm8k");
      v = await storageView(page);
      check(JSON.stringify(v.repos) === '["openai/gsm8k"]' && JSON.stringify(v.groups) === '["datasets"]', `${tag}: the filter matches HF repo ids (${v.repos.join(",")})`);
      await page.locator('[data-testid="storage-filter"]').fill("");
      await radio(page, "目录视图", 1);
      await seen(page, '[data-testid="storage-browser"][data-view="raw"]', 3_000);
      v = await storageView(page);
      check(v.entries.includes("dir:models--Qwen--Qwen2.5-0.5B-Instruct") && v.entries.includes("file:version.txt"), `${tag}: 原始目录 lists the cache folders as they are`);
      await radio(page, "目录视图", 0);
      await seen(page, '[data-testid="storage-browser"][data-view="hf"]', 3_000);
      await lastRadioVisible(page, "目录视图", 1440);
      await page.mouse.move(5, 5);
      await page.waitForTimeout(300);
      await noInnerOverflow(page, '[data-testid="storage-hf-repo"], [data-testid="storage-breadcrumbs"]', `${tag} storage HF view`);
      await zeroIdleGpu(page, `${tag} storage HF view`);
      await toTop(page);
      await shot(page, "desktop-storage.png", true);

      // Inside one repo: the Python snippet becomes snapshot_download from the shared cache.
      const repoDir = "hf_hub/models--Qwen--Qwen2.5-0.5B-Instruct";
      if (await go(page.locator('[data-testid="storage-hf-repo"][data-repo="Qwen/Qwen2.5-0.5B-Instruct"] button[title^="打开 "]'), repoDir, "opening a model repo")) {
        v = await storageView(page);
        check(JSON.stringify(v.entries) === '["dir:blobs","dir:refs","dir:snapshots"]' && v.view === "raw", `${tag}: repo folder listed (${v.entries.join(",")})`);
        check(JSON.stringify(v.crumbs) === JSON.stringify([root, "hf_hub", "models--Qwen--Qwen2.5-0.5B-Instruct"]), `${tag}: three-level breadcrumbs`);
        await radio(page, "代码片段类型", 3);
        await seen(page, '[data-testid="storage-snippets"][data-kind="python"]', 3_000);
        v = await storageView(page);
        check(
          v.snippet.includes("snapshot_download(") && v.snippet.includes('"Qwen/Qwen2.5-0.5B-Instruct",') && v.snippet.includes(`cache_dir="${root}/hf_hub",`) && v.snippet.includes("local_files_only=True"),
          `${tag}: Python snippet loads the repo offline from the shared cache`
        );
        await radio(page, "代码片段类型", 0);
        await seen(page, '[data-testid="storage-snippets"][data-kind="env"]', 3_000);
        check(await go(crumb("hf_hub"), "hf_hub", "the hf_hub breadcrumb"), `${tag}: breadcrumb back to the cache root`);
      }
    }
    check(await toRoot(), `${tag}: the root breadcrumb returns to the mount root`);

    // Nested folders: cd / the job argument follow the folder; a parent crumb goes one level up.
    if ((await go(openEntry("models"), "models", "opening models")) && (await go(openEntry("dlm"), "models/dlm", "opening models/dlm"))) {
      v = await storageView(page);
      check(JSON.stringify(v.entries) === '["file:README.md"]', `${tag}: models/dlm listed (${v.entries.join(",")})`);
      // Opening two folders can leave the page scrolled; the tab strip must not sit under the sticky header.
      await toTop(page);
      await radio(page, "代码片段类型", 0);
      await seen(page, '[data-testid="storage-snippets"][data-kind="env"]', 3_000);
      v = await storageView(page);
      check(v.snippet.split("\n").includes(`cd ${root}/models/dlm`), `${tag}: 离线变量 snippet cds into the browsed folder (${v.kind}: ${v.snippet.slice(0, 80)})`);
      await radio(page, "代码片段类型", 1);
      await seen(page, '[data-testid="storage-snippets"][data-kind="slurm"]', 3_000);
      check((await storageView(page)).snippet.includes(`job.sh ${root}/models/dlm`), `${tag}: Slurm snippet passes the browsed folder`);
      await radio(page, "代码片段类型", 0);
      await seen(page, '[data-testid="storage-snippets"][data-kind="env"]', 3_000);
      check(await go(crumb("models"), "models", "the models breadcrumb"), `${tag}: a parent breadcrumb goes one level up`);
    }
    check(await toRoot(), `${tag}: back at the mount root`);

    // An empty folder, then a symlinked folder (resolved inside the mount).
    if (await go(openEntry("datasets"), "datasets", "opening the empty datasets folder")) {
      v = await storageView(page);
      const msg = (await page.locator('[data-testid="storage-browser-state"]').innerText().catch(() => "")).trim();
      check(v.state === "empty" && msg.includes("目录为空"), `${tag}: an empty folder says 目录为空 (${v.state})`);
    }
    check(await toRoot(), `${tag}: back at the mount root`);
    if (linked && (await go(openEntry("latest"), "latest", "opening the latest symlink"))) {
      check(JSON.stringify((await storageView(page)).entries) === '["file:README.md"]', `${tag}: a symlinked folder lists its target`);
      check(await toRoot(), `${tag}: back at the mount root`);
    }
    await noHorizontalOverflow(page, `${tag} storage (browsing)`);

    // 4. 撤销 of an edit puts the previous override back (PUT with the old note).
    check(await openConfig(), `${tag}: 配置 opens on the custom config`);
    await page.locator('[data-testid="storage-config-note"]').fill("UI smoke 撤销");
    if (await save("an edited note")) {
      check(await waitText(page, '[data-testid="storage-note"]', "UI smoke 撤销", 5_000), `${tag}: the edited note is shown`);
      const undoReq = page.waitForRequest((r) => r.method() === "PUT" && new URL(r.url()).pathname === zoneUrl, { timeout: 10_000 });
      const undoResp = page.waitForResponse(onZone("PUT"), { timeout: 15_000 });
      await undoBtn.click();
      const body = await undoReq.then((r) => r.postDataJSON(), () => null);
      const us = await undoResp.then((r) => r.status(), () => 0);
      check(
        us === 200 && body && body.mountPath === root && body.note === "UI smoke 夹具" && body.probeNode === null,
        `${tag}: 撤销 of an edit re-stores the previous override (PUT ${us} ${JSON.stringify(body && { note: body.note, probeNode: body.probeNode })})`
      );
      check(await waitText(page, '[data-testid="storage-note"]', "UI smoke 夹具", 5_000), `${tag}: the previous note is back`);
    }
    await closeToasts(page);

    // 5. 恢复默认: explicit confirmation, then DELETE + re-probe back to the default mount path.
    check(await openConfig(), `${tag}: 配置 opens for 恢复默认`);
    const resetBtn = page.locator('[data-testid="storage-config-reset"]');
    check((await resetBtn.count()) === 1, `${tag}: 恢复默认 offered on a custom config`);
    if ((await resetBtn.count()) === 1) {
      await resetBtn.click();
      const confirm = page.locator('[data-testid="confirm-dialog"]');
      const asked = await confirm.waitFor({ timeout: 5_000 }).then(() => true, () => false);
      check(asked, `${tag}: 恢复默认 asks for confirmation`);
      if (asked) {
        await page.waitForTimeout(350);
        check((await confirm.innerText()).includes("不修改各节点本机挂载"), `${tag}: the confirmation states the consequence`);
        const del = page.waitForResponse(onZone("DELETE"), { timeout: 15_000 });
        await confirm.getByRole("button", { name: "恢复默认" }).click();
        const ds = await del.then((r) => r.status(), () => 0);
        check(ds === 200, `${tag}: 恢复默认 drops the override (DELETE HTTP ${ds})`);
        check(await waitBrowser(page, { mount: DEFAULT_MOUNT, subpath: "" }), `${tag}: back to ${DEFAULT_MOUNT} after 恢复默认`);
        check(await waitText(page, "[data-toast-viewport]", "已恢复默认配置", 5_000), `${tag}: 恢复默认 confirms in a toast`);
        await confirm.waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
        await scrollUnlocked(page, `${tag} 恢复默认 confirmation closed`);
        check((await page.locator('[data-testid="storage-topology"]').innerText()).includes("默认配置"), `${tag}: the header says 默认配置 again`);
      }
    }
    await closeToasts(page);
    return true;
  } finally {
    // Safety net: never leave an override behind, whatever failed above.
    const r = await page.request.get(`${BASE}${ZONE_STORAGE}?zone=${zone}&refresh=1`).catch(() => null);
    const body = r && r.ok() ? await r.json().catch(() => null) : null;
    const z = body && (body.zone || (Array.isArray(body.zones) ? body.zones.find((x) => x.zone === zone) : null));
    if (!z || (z.config && z.config.custom)) {
      const d = await page.request.delete(`${BASE}${zoneUrl}`).catch(() => null);
      check(Boolean(d) && d.status() === 200, `${tag}: safety-net DELETE restored the default ${zone} config (HTTP ${d ? d.status() : 0})`);
      await page.request.post(`${BASE}${zoneUrl}/refresh`).catch(() => null);
    }
    fs.rmSync(root, { recursive: true, force: true });
  }
}

// ── Event-driven GPU borrowing (无感借卡) ──────────────────────────────────────
const BORROWED_STATES = new Set(["BORROWED_FROM_OWNER", "BORROWED_FROM_FREE", "RECLAIMING"]);
const BORROW_LABEL = { RUNNING: "借卡运行", FROZEN: "显存已冻结", QUEUED: "排队等空闲", COMPLETED: "已完成", CANCELLED: "已取消", FAILED: "失败" };
const BORROW_ACTIVE = new Set(["RUNNING", "FROZEN", "QUEUED"]);

/**
 * Reads `/api/preemption/status` the way the Jobs page does (`ok_envelope` → `data`). In --mock mode
 * this read also syncs the plugin's per-GPU overlay into the snapshot store (`GpuMetric.preemption`).
 */
async function preemptionStatus(page, tag) {
  const r = await page.request.get(`${BASE}/api/preemption/status`);
  const body = r.ok() ? await r.json().catch(() => null) : null;
  const data = body && typeof body === "object" ? { ...body, ...(body.details || {}), ...(body.data || {}) } : {};
  check(r.status() === 200 && data.enabled === true, `${tag}: /api/preemption/status reports borrowing enabled (HTTP ${r.status()})`);
  const nodes = Array.isArray(data.nodes) ? data.nodes : [];
  return {
    jobs: Array.isArray(data.borrowJobs) ? data.borrowJobs : [],
    borrowed: nodes.flatMap((n) => (n.gpus || []).filter((g) => BORROWED_STATES.has(g.state)).map((g) => ({ ...g, node: n.nodeId }))),
  };
}

/** Slurm capabilities as the Jobs page reads them (`nodes` may sit at the top level or in data / details). */
async function slurmCaps(page) {
  const r = await page.request.get(`${BASE}/api/plugins/jobs/capabilities`);
  const body = r.ok() ? await r.json().catch(() => null) : null;
  const data = body && typeof body === "object" ? { ...body, ...(body.details || {}), ...(body.data || {}) } : {};
  return Array.isArray(data.nodes) ? data.nodes : [];
}

/** Node ids of the Monitor cards currently rendered. */
async function cardIds(page) {
  return page.locator('[data-testid="node-card"]').evaluateAll((els) => els.map((el) => el.getAttribute("data-node-id")));
}

/** Borrow cards as rendered: id, state, Pill label and flattened text. */
async function borrowCards(page) {
  return page.locator('[data-testid="borrow-job-card"]').evaluateAll((els) =>
    els.map((el) => {
      const header = el.querySelector("header");
      return {
        id: el.getAttribute("data-borrow-id") || "",
        state: el.getAttribute("data-borrow-state") || "",
        pill: ((header && header.firstElementChild && header.firstElementChild.textContent) || "").trim(),
        text: (el.textContent || "").replace(/\s+/g, " "),
      };
    })
  );
}

/** Waits until the borrow card `id` reports `state` (polled via the Jobs page refresh). */
async function waitBorrowState(page, id, state, timeout = 15_000) {
  return page
    .waitForFunction(
      ({ id: bid, state: want }) => {
        const el = [...document.querySelectorAll('[data-testid="borrow-job-card"]')].find((c) => c.getAttribute("data-borrow-id") === bid);
        return Boolean(el) && el.getAttribute("data-borrow-state") === want;
      },
      { id, state },
      { timeout }
    )
    .then(() => true, () => false);
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch();

  // ── Desktop 1440 ───────────────────────────────────────────────────────────
  const desk = await browser.newContext({ viewport: { width: 1440, height: 960 }, colorScheme: "dark", locale: "zh-CN" });
  const page = await desk.newPage();
  track(page, "desktop");
  // Borrowing overlay first, so the very first Monitor snapshot already carries it.
  const preempt = await preemptionStatus(page, "desktop");
  await page.goto(BASE, { waitUntil: "load" });
  await page.waitForSelector('[data-testid="node-card"]', { timeout: 30_000 });
  await page.waitForTimeout(SETTLE_MS + 1200); // a few SSE ticks so live values settle
  await shot(page, "desktop-1440.png", true);
  await brandHeader(page, "desktop");
  await zeroIdleGpu(page, "desktop monitor");

  // Live SSE: the stream opens after the boot delay and keeps pushing snapshots (the hub also sends
  // `event: ping` keepalives, which the client watchdog relies on).
  const live = await page
    .waitForSelector('[data-stream-status="live"]', { timeout: 15_000 })
    .then(() => true)
    .catch(() => false);
  check(live, `SSE stream live (data-stream-status=${await page.locator("[data-stream-status]").first().getAttribute("data-stream-status")})`);
  check((await page.locator('[data-testid="monitoring-control"]').getAttribute("data-status")) === "live", "monitoring control reports the live stream");
  const syncLabel = page.locator('header [title="最近一次同步时间"]');
  const syncA = (await syncLabel.count()) ? await syncLabel.innerText() : "";
  await page.waitForTimeout(3_500);
  const syncB = (await syncLabel.count()) ? await syncLabel.innerText() : "";
  check(Boolean(syncA) && syncA !== syncB, `SSE snapshots keep arriving (sync ${syncA || "?"} → ${syncB || "?"})`);
  await zeroIdleGpu(page, "desktop monitor idle SSE", { idleDomBudgetMs: 2600 });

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

  // 轻占用: node-main GPU 7 (jupyter holds 2 GiB, 22 GiB free, util 0 → within the external-process
  // availability threshold) is a calm dashed cell with its real VRAM fill and a neutral word — no
  // warning colour, no 野进程 badge, still schedulable.
  const lightCell = page.locator('[data-testid="node-card"][data-node-id="node-main"] [data-gpu-state="light"]');
  check((await lightCell.count()) === 1, `node-main has exactly one 轻占用 cell (${await lightCell.count()})`);
  if ((await lightCell.count()) === 1) {
    const aria = (await lightCell.getAttribute("aria-label")) || "";
    check(/^GPU 7 /.test(aria) && aria.includes("轻占用") && aria.includes("Slurm 可调度"), `light cell is GPU 7, 轻占用, Slurm 可调度 (${aria})`);
    check((await lightCell.innerText()).includes("轻占用"), "light cell states 轻占用");
    const loud = await lightCell.evaluate((el) => el.querySelectorAll(".text-warn, .text-crit, svg").length);
    check(loud === 0, `light cell carries no warning colour, badge or icon (${loud})`);
    await lightCell.hover();
    const peekLight = page.locator('[data-testid="gpu-peek"] [data-testid="peek-light"]');
    const peekLightShown = await peekLight.waitFor({ timeout: 5_000 }).then(() => true, () => false);
    if (peekLightShown) await page.waitForTimeout(450);
    const peekLightText = peekLightShown ? (await peekLight.innerText()).replace(/\s+/g, " ") : "";
    check(
      /轻占用，剩 22\.0 GiB/.test(peekLightText) && peekLightText.includes("jupyter") && peekLightText.includes("PID 18299") && peekLightText.includes("达可用阈值，允许 Slurm 调度（不触发无感借卡）"),
      `GPU peek explains 轻占用 (${peekLightText || "no peek"})`
    );
    await zeroIdleGpu(page, "desktop light peek");
    await shot(page, "desktop-light-peek.png");
    await page.mouse.move(5, 5);
    await page.waitForTimeout(300);
  }
  check((await page.locator('[data-testid="matrix-legend"]').innerText()).includes("轻占用"), "matrix legend explains 轻占用");

  // 无感借卡 on the Monitor: a borrowed / reclaiming card carries a static accent mark, a 借卡 word and
  // `data-preemption-state`; the peek names the borrower, the owner job and the last reclaim latency.
  await preemptionStatus(page, "desktop monitor"); // node runtimes exist by now → re-sync the overlay
  check(preempt.borrowed.length >= 1, `mock status lists a borrowed GPU (${preempt.borrowed.map((g) => `${g.node}#${g.index}`).join(",") || "none"})`);
  const borrowCells = page.locator("[data-preemption-state]");
  const borrowSeen = await borrowCells.first().waitFor({ timeout: 15_000 }).then(() => true, () => false);
  const cellStates = await borrowCells.evaluateAll((els) => els.map((el) => el.getAttribute("data-preemption-state") || ""));
  check(borrowSeen && cellStates.every((s) => BORROWED_STATES.has(s)), `borrowed GPU cells marked on the Monitor (${cellStates.join(",") || "none"})`);
  const firstBorrowed = preempt.borrowed[0];
  const peekCell = firstBorrowed
    ? page.locator(`[data-testid="node-card"][data-node-id="${firstBorrowed.node}"] [data-preemption-state]`).first()
    : borrowCells.first();
  check((await peekCell.count()) === 1, `borrow mark sits on the right host (${firstBorrowed ? firstBorrowed.node : "?"})`);
  const cellWords = await borrowCells.evaluateAll((els) => els.map((el) => (el.textContent || "").trim()));
  check(cellWords.some((t) => /借卡|归还中/.test(t)), `borrowed cell states 借卡 / 归还中 (${cellWords.join(" | ") || "none"})`);
  check((await page.locator('[data-testid="matrix-legend"]').innerText()).includes("借卡"), "matrix legend explains the 借卡 mark");
  if ((await peekCell.count()) === 1) {
    await peekCell.hover();
    const peekBorrow = page.locator('[data-testid="gpu-peek"] [data-testid="peek-borrow"]');
    const peekShown = await peekBorrow.waitFor({ timeout: 5_000 }).then(() => true, () => false);
    if (peekShown) await page.waitForTimeout(450);
    const peekText = peekShown ? (await peekBorrow.innerText()).replace(/\s+/g, " ") : "";
    const fb = firstBorrowed || {};
    check(
      peekShown &&
        /借卡运行|正在归还/.test(peekText) &&
        (!fb.borrowerName || peekText.includes(fb.borrowerName)) &&
        (fb.ownerJobId ? peekText.includes(`原作业 #${fb.ownerJobId}`) : peekText.includes("借用空闲卡")) &&
        (fb.lastReclaimMs == null || /上次归还 \d/.test(peekText)),
      `GPU peek explains the borrow (${peekText || "no peek"})`
    );
    await zeroIdleGpu(page, "desktop borrow peek");
    await shot(page, "desktop-borrow-peek.png");
    await page.mouse.move(5, 5);
    await page.waitForTimeout(300);
  }

  // Touch users have no hover peek: the drawer row repeats the borrow in one static line, and an
  // admin gets a confirm-guarded 手动归还 while the card is borrowed. Not clicked here — the Jobs
  // checks below rely on the mock borrower's state.
  if (firstBorrowed) {
    await page.locator(`[data-testid="node-card"][data-node-id="${firstBorrowed.node}"] header button`).first().click();
    await page.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
    await page.waitForTimeout(700);
    const row = page.locator(`[data-testid="drawer-gpu-list"] li[data-gpu-index="${firstBorrowed.index}"]`);
    await row.scrollIntoViewIfNeeded().catch(() => {});
    const drawerBorrow = row.locator('[data-testid="drawer-borrow"]');
    const dbShown = await drawerBorrow.waitFor({ timeout: 5_000 }).then(() => true, () => false);
    const dbText = dbShown ? (await drawerBorrow.innerText()).replace(/\s+/g, " ") : "";
    check(
      dbShown &&
        /借卡中|归还中/.test(dbText) &&
        (!firstBorrowed.borrowerName || dbText.includes(firstBorrowed.borrowerName)) &&
        (firstBorrowed.ownerJobId ? dbText.includes(`原作业 #${firstBorrowed.ownerJobId}`) : dbText.includes("借用空闲卡")) &&
        (firstBorrowed.lastReclaimMs == null || /上次归还 \d/.test(dbText)),
      `drawer GPU row summarises the borrow (${dbText || "none"})`
    );
    const adminDrawer = (await page.locator('[data-testid="drawer-gpu-list"]').getByText("只读", { exact: true }).count()) === 0;
    if (adminDrawer && firstBorrowed.state !== "RECLAIMING") {
      const reclaimBtn = row.locator('[data-testid="drawer-reclaim-button"]');
      check((await reclaimBtn.count()) === 1, "admin sees 手动归还 on the borrowed GPU row");
      await reclaimBtn.scrollIntoViewIfNeeded().catch(() => {});
      await insideViewport(page, `[data-testid="drawer-gpu-list"] li[data-gpu-index="${firstBorrowed.index}"] [data-testid="drawer-reclaim-button"]`, 1440, "desktop borrow drawer 手动归还");
    }
    check((await page.locator('[data-testid="drawer-reclaim-button"]').count()) <= preempt.borrowed.length, "手动归还 only on borrowed GPU rows");
    await page.waitForTimeout(200);
    await zeroIdleGpu(page, "desktop borrow drawer");
    await shot(page, "desktop-drawer-borrow.png");
    await page.keyboard.press("Escape");
    await page.waitForTimeout(500);
    await scrollUnlocked(page, "desktop borrow drawer closed");
  }

  // Drawer row of the 轻占用 card: a neutral two-line owner text, no warning.
  await page.locator('[data-testid="node-card"][data-node-id="node-main"] header button').first().click();
  await page.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
  await page.waitForTimeout(700);
  const lightRow = page.locator('[data-testid="drawer-gpu-list"] li[data-gpu-index="7"] [data-testid="drawer-light"]');
  await lightRow.scrollIntoViewIfNeeded().catch(() => {});
  const lightRowText = (await lightRow.count()) ? (await lightRow.innerText()).replace(/\s+/g, " ") : "";
  check(
    /轻占用，剩 22\.0 GiB/.test(lightRowText) && lightRowText.includes("jupyter") && lightRowText.includes("允许 Slurm 调度"),
    `drawer GPU 7 row explains 轻占用 (${lightRowText || "none"})`
  );
  check((await page.locator('[data-testid="drawer-gpu-list"] li[data-gpu-index="7"] .text-warn').count()) === 0, "drawer 轻占用 row has no warning colour");
  await zeroIdleGpu(page, "desktop light drawer");
  await shot(page, "desktop-drawer-light.png");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(500);
  await scrollUnlocked(page, "desktop light drawer closed");

  // 可用显存 (real-time free VRAM of one schedulable card): ≥16G keeps node-main (idle 3090s with
  // 23.98 GiB free) and drops node-mixed-a (its only usable card has ~8.5 GiB free); ≥24G keeps only
  // the flagship's idle 5090 (32 GiB) — node-main's 24558 MiB is just under 24 GiB.
  const allHosts = (await cardIds(page)).length;
  await radio(page, "按实时可用显存筛选", 3);
  await page.waitForTimeout(500);
  const at16 = await cardIds(page);
  check(at16.includes("node-main") && at16.includes("node-flagship") && !at16.includes("node-mixed-a"), `可用显存 ≥16G keeps node-main + flagship, drops node-mixed-a (${at16.join(",")})`);
  const scope16 = (await page.locator('[data-testid="vram-scope"]').innerText().catch(() => "")).replace(/\s+/g, " ");
  check(scope16.includes("实时可用显存 ≥ 16 GiB") && scope16.includes("无实时遥测的待机节点"), `scope line states the free-VRAM filter (${scope16 || "none"})`);
  await radio(page, "按实时可用显存筛选", 4);
  await page.waitForTimeout(500);
  const at24 = await cardIds(page);
  check(at24.length === 1 && at24[0] === "node-flagship", `可用显存 ≥24G keeps only the flagship (${at24.join(",")})`);
  await page.locator('[data-testid="vram-filter-custom"]').fill("20");
  await page.waitForTimeout(500);
  const at20 = await cardIds(page);
  check(at20.includes("node-main") && !at20.includes("node-mixed-a"), `custom 20 GiB keeps node-main (${at20.join(",")})`);
  check(
    (await page.locator('[role="radiogroup"][aria-label="按实时可用显存筛选"] [role="radio"][aria-checked="true"]').count()) === 0,
    "a custom threshold leaves no preset selected"
  );
  await noInnerOverflow(page, '[data-testid="vram-filter"]', "desktop 可用显存 filter");
  await zeroIdleGpu(page, "desktop vram filter");
  await toTop(page);
  await shot(page, "desktop-vram-filter.png");
  await radio(page, "按实时可用显存筛选", 0);
  await page.waitForTimeout(500);
  check((await cardIds(page)).length === allHosts, `可用显存 不限 restores all ${allHosts} hosts`);
  check((await page.locator('[data-testid="vram-scope"]').count()) === 0, "scope note gone once the filter is off");

  // Drawer on the host with the masked V100 + the P8 4080S.
  await page.locator('[data-testid="node-card"][data-node-id="node-mixed-a"] header button').first().click();
  await page.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
  await page.waitForTimeout(700);
  check((await page.locator('[data-testid="drawer-tags"]').count()) === 1, "drawer capability tags present");
  check((await page.getByText("不可自动恢复").count()) >= 1, "fault card shows 不可自动恢复");
  check((await page.getByText("物理 #1 / Slurm #0").count()) >= 1, "physical → Slurm index mapping shown");
  // Zone 公共目录 of this zone-a host: path + health + copy actions (no /mnt/zone-shared on the CI runner).
  const nodeZone = page.locator('[data-testid="node-zone-storage"]');
  const nodeZoneSeen = await nodeZone.locator('[data-testid="zone-mount-path"]').waitFor({ timeout: 15_000 }).then(() => true, () => false);
  check(nodeZoneSeen, "drawer shows the node's Zone 公共目录");
  if (nodeZoneSeen) {
    const nz = await nodeZone.locator("[data-zone]").first().evaluate((el) => ({ zone: el.dataset.zone, health: el.dataset.health }));
    const nzPath = (await nodeZone.locator('[data-testid="zone-mount-path"]').innerText()).trim();
    check(nz.zone === "zone-a" && ZONE_HEALTHS.includes(nz.health) && nzPath === "/mnt/zone-shared", `drawer zone folder: ${nz.zone} / ${nz.health} / ${nzPath}`);
    check((await nodeZone.getByRole("button", { name: "复制离线变量" }).count()) === 1, "drawer zone folder offers 复制离线变量");
    const drawerManage = await nodeZone.locator('[data-testid="zone-storage-manage"]').getAttribute("href").catch(() => null);
    check(drawerManage === `#/storage/${nz.zone}`, `drawer 打开管理 deep-links to the node's Zone on the 共享存储 page (${drawerManage})`);
    await noInnerOverflow(page, '[data-testid="node-zone-storage"]', "desktop drawer zone folder");
  }
  await zeroIdleGpu(page, "desktop drawer");
  await shot(page, "desktop-drawer-overview.png");

  // 趋势: uPlot canvases in a fixed-height frame; hovering snaps a crosshair + tooltip; idle = no loops.
  await page.getByRole("tab", { name: "趋势" }).click();
  const chartSeen = await page.locator(".gh-chart canvas").first().waitFor({ timeout: 20_000 }).then(() => true, () => false);
  check(chartSeen, `trends tab renders uPlot canvases (${await page.locator(".gh-chart canvas").count()})`);
  if (chartSeen) {
    const frames = await page.locator('.gh-chart[data-chart="uplot"]').evaluateAll((els) =>
      els.map((el) => {
        const c = el.querySelector("canvas");
        return { frame: Math.round(el.getBoundingClientRect().height), canvas: c ? Math.round(c.getBoundingClientRect().height) : 0, w: c ? c.width : 0 };
      })
    );
    check(frames.every((f) => f.frame === 156 && (f.canvas === 0 || f.canvas === 156)), `chart frames keep their 156px box (${JSON.stringify(frames.slice(0, 3))})`);
    const over = page.locator(".gh-chart .u-over").first();
    await over.scrollIntoViewIfNeeded();
    const obox = await over.boundingBox();
    if (obox) await page.mouse.move(obox.x + obox.width - 6, obox.y + obox.height / 2, { steps: 4 });
    else await over.hover();
    const tipSeen = await page.locator('[data-testid="chart-tooltip"]').first().waitFor({ timeout: 5_000 }).then(() => true, () => false);
    check(tipSeen, "hovering a chart shows the snapped tooltip");
    await page.mouse.move(4, 4);
    await page.locator('[data-testid="chart-tooltip"]').waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
    check((await page.locator('[data-testid="chart-tooltip"]').count()) === 0, "tooltip hides when the pointer leaves");
    await page.waitForTimeout(400);
    await zeroIdleGpu(page, "desktop trends");
    await shot(page, "desktop-drawer-trends.png");
  }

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
  await scrollUnlocked(page, "desktop drawer closed");

  // Jobs & picker: require NVLink, ask for 2 cards → the 8×3090 NVLink host is the only hit.
  await nav(page, 1);
  await page.waitForSelector('[data-testid="candidate-row"]', { timeout: 15_000 });
  await page.waitForTimeout(600);
  check((await page.evaluate(() => location.hash)) === "#/jobs", `hash route follows the page (${await page.evaluate(() => location.hash)})`);
  check((await page.title()).startsWith("REXP Lab Hub — 作业"), `document title names the page (${await page.title()})`);

  // Job cards name the physical GPUs (Slurm → physical remapping itself is unit-tested in
  // web/test/job-lanes.test.ts). Only the hub's own mock queue is used — no request interception.
  const card101 = page.locator('[data-testid="job-card"][data-job-id="101"]');
  await card101.waitFor({ timeout: 15_000 });
  const text101 = (await card101.innerText()).replace(/\s+/g, " ");
  check(/node-main\s*GPU 0,1,2,3(?![\d,])/.test(text101), `job 101 shows node-main GPU 0,1,2,3 (${text101})`);
  const title101 = (await card101.locator('[title*="物理"]').first().getAttribute("title")) || "";
  check(title101.includes("node-main"), `job 101 placement tooltip names the node (${title101 || "no title"})`);
  const text103 = (await page.locator('[data-testid="job-card"][data-job-id="103"]').innerText()).replace(/\s+/g, " ");
  check(/Resources/.test(text103) && /node-mixed-a/.test(text103), `queued job 103 shows Slurm's reason (${text103})`);
  check((await page.locator('[data-testid="history-warning"]').count()) === 0, "sacct history healthy: no history warning");
  check((await page.locator('[data-testid="jobs-list-error"]').count()) === 0, "job list loaded without error");
  check((await page.locator('[data-testid="job-logs-button"]').count()) === (await page.locator('[data-testid="job-card"]').count()), "every job card offers 日志");
  await checkJobExtras(page, "desktop jobs");
  await reservationRoundTrip(page, "desktop jobs");
  await zeroIdleGpu(page, "desktop jobs");

  // Zone 公共目录 strip under the candidates: one row per mock Zone (A, B) with the default shared
  // folder; the CI runner has no /mnt/zone-shared, so health is whatever the hub's local probe says.
  const zoneStrip = page.locator('[data-testid="zone-storage"]');
  const zoneStripSeen = await zoneStrip.locator('li[data-zone="zone-a"]').waitFor({ timeout: 15_000 }).then(() => true, () => false);
  check(zoneStripSeen, "jobs page shows the Zone 公共目录 strip");
  if (zoneStripSeen) {
    const zr = await zoneRows(page, '[data-testid="zone-storage"]');
    check(["zone-a", "zone-b"].every((z) => zr.some((r) => r.zone === z)), `zone strip lists Zone A + B (${zr.map((r) => r.zone).join(",")})`);
    check(zr.every((r) => r.path === "/mnt/zone-shared"), `zone rows show the shared mount path (${zr.map((r) => r.path).join(",")})`);
    check(zr.every((r) => ZONE_HEALTHS.includes(r.health)), `zone rows carry a health badge state (${zr.map((r) => r.health).join(",")})`);
    check((await zoneStrip.innerText()).includes("HF_HUB_OFFLINE=1"), "zone strip states the HF_HUB_OFFLINE=1 hint");
    check((await zoneStrip.getByRole("button", { name: "复制离线变量" }).count()) === zr.length, "every zone row offers 复制离线变量");
    const stripManage = await zoneStrip.locator('header [data-testid="zone-storage-manage"]').getAttribute("href").catch(() => null);
    check(stripManage === "#/storage", `zone strip 打开管理 links to the 共享存储 page (${stripManage})`);
    // 刷新 re-probes with ?refresh=1 (Hub cache bypassed) and must come back without an error line.
    await zoneStrip.locator('[data-testid="zone-storage-refresh"]').click();
    await page.waitForFunction(() => {
      const b = document.querySelector('[data-testid="zone-storage"] [data-testid="zone-storage-refresh"]');
      return b && !b.disabled;
    }, null, { timeout: 15_000 }).catch(() => {});
    check((await zoneStrip.locator('[data-testid="zone-storage-error"]').count()) === 0, "zone strip refresh succeeds");
    await noInnerOverflow(page, '[data-testid="zone-storage"] li[data-zone]', "desktop zone rows");
    await zeroIdleGpu(page, "desktop zone strip");
    await elementShot(page, '[data-testid="zone-storage"]', "desktop-zone-storage.png");
  }

  // Job Logs & details (job 101): hub logs route, stream switch, line count, submission details.
  await card101.locator('[data-testid="job-logs-button"]').click();
  const dlg = page.locator('[data-testid="job-logs-dialog"][data-job-id="101"]');
  await dlg.waitFor({ timeout: 10_000 });
  await dialogA11y(page, "#101", "desktop logs dialog");
  check(await waitText(page, '[data-testid="job-log-content"]', "loss="), "job 101 log tail rendered (loss=…)");
  const meta101 = (await dlg.locator('[data-testid="job-log-meta"]').innerText()).replace(/\s+/g, " ");
  check(meta101.includes("/scratch/rexp-slurm-101.out") && meta101.includes("node-main"), `log meta shows path and node (${meta101})`);
  const dlgText = (await dlg.innerText()).replace(/\s+/g, " ");
  check(
    dlgText.includes("torchrun --nproc_per_node=4 train.py") &&
      dlgText.includes("sbatch --partition=zone-a --gres=gpu:rtx3090:4") &&
      dlgText.includes("/srv/rexp/projects/qwen3"),
    "logs dialog shows command, submit line and workdir"
  );
  const nodeRow = (await dlg.locator('[data-testid="job-log-node"]').innerText()).replace(/\s+/g, " ").trim();
  check(
    /^node-main\s*GPU 0,1,2,3(?![\d,])/.test(nodeRow) && (nodeRow.match(/node-main/g) || []).length === 1,
    `logs dialog shows the physical placement once on one line (${nodeRow})`
  );
  await radio(page, "日志流", 1);
  check(await waitText(page, '[data-testid="job-log-content"]', "stderr 暂无输出"), "stderr toggle fetches the other stream");
  await radio(page, "日志流", 0);
  await radio(page, "日志行数", 2);
  check(await waitText(page, '[data-testid="job-log-content"]', "loss="), "stdout restored after the toggle");
  check(await waitText(page, '[data-testid="job-log-meta"]', /最后 \d+ 行/), "line-count switch re-reads the tail");
  await dlg.locator('[data-testid="job-log-refresh"]').click();
  check(await waitText(page, '[data-testid="job-log-content"]', "loss="), "manual refresh keeps the tail");
  check((await page.locator('[data-testid="job-log-error"]').count()) === 0, "no log read error");
  await page.waitForTimeout(400);
  await zeroIdleGpu(page, "desktop logs dialog");
  await shot(page, "desktop-job-logs.png");
  await page.keyboard.press("Escape");
  await dlg.waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
  check((await dlg.count()) === 0, "Esc closes the logs dialog");
  await scrollUnlocked(page, "logs dialog closed");
  await page.waitForTimeout(300);
  const refocused = await page.evaluate(() => {
    const a = document.activeElement;
    return a ? a.getAttribute("data-testid") || a.tagName.toLowerCase() : "";
  });
  check(refocused === "job-logs-button", `focus returns to the 日志 button after close (${refocused})`);

  // ── 无感借卡 lane: the mock plugin's RUNNING + FROZEN borrowers ──────────────────
  const lane = page.locator('[data-testid="borrow-lane"]');
  check(await lane.waitFor({ timeout: 15_000 }).then(() => true, () => false), "jobs page shows the 无感借卡 lane");
  await page.locator('[data-testid="borrow-job-card"]').first().waitFor({ timeout: 15_000 }).catch(() => {});
  const cards0 = await borrowCards(page);
  const activeIds = preempt.jobs.filter((j) => BORROW_ACTIVE.has(String(j.state).toUpperCase())).map((j) => j.borrowId);
  check(
    cards0.length >= 1 && activeIds.length >= 1 && activeIds.every((id) => cards0.some((c) => c.id === id)),
    `every active borrow job has a card (${cards0.map((c) => `${c.id}:${c.state}`).join(", ") || "none"})`
  );
  check(cards0.every((c) => BORROW_LABEL[c.state] && c.pill === BORROW_LABEL[c.state]), `borrow cards carry localised state pills (${cards0.map((c) => c.pill).join(", ")})`);
  check(cards0.every((c) => /GPU \d+|待分配 GPU/.test(c.text) && /冻结 \d+ 次/.test(c.text)), "borrow cards show node GPU and the freeze count");
  const frozenCard = cards0.find((c) => c.state === "FROZEN");
  check(Boolean(frozenCard) && /冻结 [1-9]\d* 次/.test(frozenCard.text) && /归还 \d+(\.\d)?s/.test(frozenCard.text), `frozen borrower shows its freezes and reclaim latency (${frozenCard ? frozenCard.text : "none"})`);
  check(/空闲可借 \d+ 张/.test(await page.locator('[data-testid="borrow-free"]').innerText()), "lane header counts the borrowable GPUs");
  const lastReclaim = page.locator('[data-testid="borrow-last-reclaim"]');
  const lastReclaimText = (await lastReclaim.count()) ? (await lastReclaim.innerText()).replace(/\s+/g, " ") : "";
  check(/最近归还：.+ GPU \d+，用时 \d+(\.\d)?s/.test(lastReclaimText), `lane shows the latest reclaim (${lastReclaimText || "none"})`);
  await noInnerOverflow(page, '[data-testid="borrow-job-card"]', "desktop borrow cards");
  await noInnerOverflow(page, '[data-testid="borrow-lane"]', "desktop borrow lane");

  // Borrow logs reuse the Job Logs dialog through its custom fetcher (stdout only: no stream switch).
  const runCard = page.locator('[data-testid="borrow-job-card"][data-borrow-state="RUNNING"]').first();
  const runId = (await runCard.count()) ? await runCard.getAttribute("data-borrow-id") : null;
  const runJob = preempt.jobs.find((j) => j.borrowId === runId) || {};
  check(Boolean(runId), `a RUNNING borrower is listed (${runId || "none"})`);
  if (runId) {
    await runCard.locator('[data-testid="borrow-logs-button"]').click();
    const bdlg = page.locator(`[data-testid="job-logs-dialog"][data-job-id="${runId}"]`);
    await bdlg.waitFor({ timeout: 10_000 });
    check(await waitText(page, '[data-testid="job-log-content"]', "[rexp-preempt]"), `borrow log tail rendered for ${runId}`);
    const bmeta = (await bdlg.locator('[data-testid="job-log-meta"]').innerText()).replace(/\s+/g, " ");
    check(bmeta.includes(runId), `borrow log meta names the daemon log (${bmeta})`);
    const bnode = (await bdlg.locator('[data-testid="job-log-node"]').innerText()).replace(/\s+/g, " ").trim();
    check(bnode.includes(String(runJob.node || "?")) && bnode.includes(`GPU ${runJob.gpuIndex}`), `borrow logs dialog shows its physical GPU (${bnode})`);
    check(!runJob.command || (await bdlg.innerText()).includes(runJob.command), "borrow logs dialog shows the command");
    check((await page.locator('[role="dialog"] [role="radiogroup"][aria-label="日志流"]').count()) === 0, "borrow logs offer no stderr switch (daemon writes one log)");
    await radio(page, "日志行数", 2);
    check(await waitText(page, '[data-testid="job-log-content"]', "[rexp-preempt]"), "borrow log line-count switch re-reads the tail");
    check((await page.locator('[data-testid="job-log-error"]').count()) === 0, "no borrow log read error");
    await page.waitForTimeout(300);
    await zeroIdleGpu(page, "desktop borrow logs");
    await shot(page, "desktop-borrow-logs.png");
    await page.keyboard.press("Escape");
    await bdlg.waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
    check((await bdlg.count()) === 0, "Esc closes the borrow logs dialog");
    await scrollUnlocked(page, "borrow logs dialog closed");
  }

  // Cancelling a frozen borrower is guarded: the confirm stays disabled until its ID is typed.
  const frozenLoc = page.locator('[data-testid="borrow-job-card"][data-borrow-state="FROZEN"]').first();
  if (await frozenLoc.count()) {
    await frozenLoc.locator('[data-testid="borrow-cancel-button"]').click();
    const confirmFrozen = page.locator('[role="dialog"]').getByRole("button", { name: "取消借卡任务", exact: true });
    await confirmFrozen.waitFor({ timeout: 5_000 });
    check(await confirmFrozen.isDisabled(), "cancelling a frozen borrower needs its ID typed first");
    check((await page.locator('[role="dialog"]').last().innerText()).includes("主机内存"), "cancel dialog explains the frozen state");
    await page.keyboard.press("Escape");
    await confirmFrozen.waitFor({ state: "detached", timeout: 5_000 }).catch(() => {});
    await scrollUnlocked(page, "borrow cancel dialog dismissed");
  }

  // Launch panel: 1 GPU + command → the borrow toggle; on → Slurm resources give way to the hint.
  const borrowToggle = page.locator('[data-testid="borrow-mode-toggle"]');
  check(await borrowToggle.waitFor({ timeout: 15_000 }).then(() => true, () => false), "launch panel offers 无感借卡 for a 1-GPU command job");
  check((await borrowToggle.getAttribute("aria-checked")) === "false", "borrow toggle is off by default");
  check((await borrowToggle.innerText()).includes("无感借卡（空闲借用，遇需冻结）"), "borrow toggle names the mode");
  await borrowToggle.click();
  await page.waitForTimeout(300);
  check((await borrowToggle.getAttribute("aria-checked")) === "true", "borrow toggle switches on");
  check((await page.locator('[data-testid="borrow-mode-hint"]').innerText()).includes("单卡低优先级"), "borrow hint explains freeze-and-return");
  const borrowSubmit = page.locator('[data-testid="launch-submit"]');
  check(
    (await borrowSubmit.getAttribute("data-borrow")) === "true" && (await borrowSubmit.innerText()).includes("提交借卡") && (await borrowSubmit.isEnabled()),
    `submit becomes 提交借卡 (${(await borrowSubmit.innerText()).trim()})`
  );
  check((await page.locator('[data-testid="borrow-target"]').innerText()).includes("借卡目标"), "summary names the borrow target");
  check((await page.locator('[data-testid="container-section"]').count()) === 0, "borrow mode hides the 容器环境 section (borrowers run on the host)");
  for (const g of RESOURCE_GROUPS) {
    check((await page.locator(`[data-testid="launch-panel"] [role="radiogroup"][aria-label="${g}"]`).count()) === 0, `borrow mode hides the ${g} presets`);
  }
  await noTruncatedRadios(page, "作业类型");
  await noInnerOverflow(page, '[data-testid="borrow-mode-toggle"], [data-testid="borrow-mode-hint"], [data-testid="borrow-target"], [data-testid="launch-submit"]', "desktop borrow controls");
  await noInnerOverflow(page, '[data-testid="launch-panel"]', "desktop launch panel (borrow mode)");
  await zeroIdleGpu(page, "desktop launch borrow");
  await elementShot(page, '[data-testid="launch-panel"]', "desktop-launch-borrow.png");

  // Submit → a new borrow card → cancel it (typed confirm) so later checks see the original mock state.
  await borrowSubmit.click();
  const newCard = page.locator('[data-testid="borrow-job-card"]', { hasText: "train-job" }).first();
  const submitted = await newCard.waitFor({ timeout: 15_000 }).then(() => true, () => false);
  const newId = submitted ? await newCard.getAttribute("data-borrow-id") : null;
  const newState = submitted ? await newCard.getAttribute("data-borrow-state") : null;
  check(Boolean(newId) && (newState === "RUNNING" || newState === "QUEUED"), `borrow submit adds a card (${newId || "none"}: ${newState || "?"})`);
  if (newId) {
    await page.locator(`[data-testid="borrow-job-card"][data-borrow-id="${newId}"] [data-testid="borrow-cancel-button"]`).click();
    const confirmNew = page.locator('[role="dialog"]').getByRole("button", { name: "取消借卡任务", exact: true });
    await confirmNew.waitFor({ timeout: 5_000 });
    const typeBox = page.locator('[role="dialog"] input');
    if (await typeBox.count()) {
      check(await confirmNew.isDisabled(), "cancel confirm disabled before the ID is typed");
      await typeBox.fill(newId);
    }
    check(await confirmNew.isEnabled(), "cancel confirm enabled once confirmed");
    await confirmNew.click();
    check(await waitBorrowState(page, newId, "CANCELLED"), `cancelled borrower shows 已取消 (${newId})`);
    await scrollUnlocked(page, "borrow cancel confirmed");
    const cancelledPill = await page.locator(`[data-testid="borrow-job-card"][data-borrow-id="${newId}"] header > :first-child`).innerText().catch(() => "");
    check(cancelledPill.trim() === BORROW_LABEL.CANCELLED, `cancelled card pill reads 已取消 (${cancelledPill.trim() || "?"})`);
  }

  // Off again → the Slurm resource presets come back untruncated.
  await borrowToggle.click();
  await page.waitForTimeout(300);
  check((await borrowToggle.getAttribute("aria-checked")) === "false", "borrow toggle switches back off");
  for (const g of RESOURCE_GROUPS) {
    check((await page.locator(`[data-testid="launch-panel"] [role="radiogroup"][aria-label="${g}"]`).count()) >= 1, `resource presets return after borrow mode (${g})`);
  }
  check((await page.locator('[data-testid="launch-submit"]').getAttribute("data-borrow")) === null, "submit returns to the Slurm path");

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
  // Resource presets (128G / 256G …) never truncate in the 380 px launch panel.
  for (const g of RESOURCE_GROUPS) {
    check((await page.locator(`[role="radiogroup"][aria-label="${g}"]`).count()) >= 1, `desktop launch panel renders the ${g} presets`);
    await noTruncatedRadios(page, g);
  }
  // 实时显存 on the picker. 轻占用 counts as schedulable (Slurm sees the card unallocated).
  await page.getByRole("button", { name: "重置" }).click();
  await page.waitForTimeout(500);
  const capNodes = await slurmCaps(page);
  const mainCap = capNodes.find((n) => n.name === "node-main") || {};
  const mainSlurmFree = typeof mainCap.availableGpus === "number" ? mainCap.availableGpus : 3;
  const mainRow = page.locator('[data-testid="candidate-row"][data-node="node-main"]');
  check((await mainRow.locator('[data-cell-state="light"]').count()) === 1, "picker: node-main GPU 7 is a 轻占用 cell");
  check(
    (await mainRow.getAttribute("data-available")) === String(Math.min(3, mainSlurmFree)),
    `picker: idle ×2 + 轻占用 ×1 schedulable on node-main (data-available=${await mainRow.getAttribute("data-available")}, Slurm free ${mainSlurmFree})`
  );
  await page.locator('[data-vram-preset="30"]').click();
  await page.waitForTimeout(600);
  const flags30 = (await page.locator('[data-testid="slurm-flags"] code').innerText()).replace(/\s+/g, " ");
  const vramStash = await page.locator('[data-testid="stash-item"][data-stash-kind="freeVram"]').evaluateAll((els) => els.map((el) => el.getAttribute("data-node")));
  check(vramStash.includes("node-main") && vramStash.includes("node-win-b"), `实时显存 ≥30G stashes the 24 GiB hosts (${vramStash.join(",") || "none"})`);
  check(/--exclude=\S*node-main/.test(flags30) && /--exclude=\S*node-win-b/.test(flags30), `实时显存 ≥30G becomes --exclude (${flags30})`);
  check((await page.locator('[data-testid="candidate-row"][data-node="node-flagship"]').getAttribute("data-fits")) === "true", "实时显存 ≥30G: flagship's idle 5090 can start now");
  await page.locator('[data-testid="stash-item"][data-stash-kind="freeVram"] button').first().click();
  await page.waitForTimeout(500);
  check((await page.locator('[data-testid="stash-item"][data-stash-kind="freeVram"]').count()) === 0, "放宽 clears the 实时显存 condition");
  check((await page.locator('[data-vram-preset="0"]').getAttribute("aria-pressed")) === "true", "实时显存 back to 不限");
  check(!/--exclude=/.test((await page.locator('[data-testid="slurm-flags"] code').innerText())), "no --exclude once the condition is gone");
  // Custom 23 GiB: node-main's idle 3090s (23.98 GiB free) qualify, its 轻占用 card (22 GiB) does not —
  // Slurm may still hand that card out, and the launch panel says so in one line.
  await page.locator('[data-testid="free-vram-custom"]').fill("23");
  await page.waitForTimeout(600);
  check(
    (await mainRow.getAttribute("data-available")) === String(Math.min(2, mainSlurmFree)),
    `实时显存 ≥23G: only node-main's idle cards count (data-available=${await mainRow.getAttribute("data-available")})`
  );
  const lightNote = page.locator('[data-testid="vram-light-note"]');
  check(
    (await lightNote.count()) === 1 && ((await lightNote.getAttribute("data-nodes")) || "").split(",").includes("node-main"),
    `launch panel notes node-main's 轻占用 card below 23 GiB (${(await lightNote.count()) ? (await lightNote.innerText()).trim() : "none"})`
  );
  const hitOrder = await page
    .locator('[data-testid="candidate-row"][data-fits="true"]')
    .evaluateAll((els) => els.map((el) => [el.getAttribute("data-node"), Number(el.getAttribute("data-available")), Number(el.getAttribute("data-max-free-mib") || -1)]));
  const ranked = hitOrder.every((r, i) => i === 0 || r[1] < hitOrder[i - 1][1] || (r[1] === hitOrder[i - 1][1] && r[2] <= hitOrder[i - 1][2]));
  check(hitOrder.length >= 2 && ranked, `hits ranked by availability, then most free VRAM (${JSON.stringify(hitOrder)})`);
  await noInnerOverflow(page, '[data-testid="launch-panel"]', "desktop launch panel (实时显存)");
  await noInnerOverflow(page, '[data-testid="picker-conditions"]', "desktop picker conditions (实时显存)");
  await zeroIdleGpu(page, "desktop jobs vram");
  await elementShot(page, '[data-testid="picker-conditions"]', "desktop-picker-vram.png");
  await page.getByRole("button", { name: "重置" }).click();
  await page.waitForTimeout(400);
  check((await page.locator('[data-testid="free-vram-custom"]').inputValue()) === "", "重置 clears the custom 实时显存 box");

  // 容器环境 (Enroot / Pyxis): job 102's badge, the Enroot candidate tags, the launch panel section
  // and the inline import round trip (its job is cancelled again right away).
  await checkContainers(page, "desktop jobs", 1440, { roundTrip: true, shotName: "desktop-launch-container.png" });
  await checkContainerLogs(page, "desktop jobs", 1440, "desktop-job-logs-container.png");

  await page.mouse.move(5, 5);
  // Dismiss all transient toasts and wait until the exit animation fully removes them from the DOM.
  const dismissToasts = async (label) => {
    const closeBtns = page.locator('button[aria-label="关闭提示"]');
    for (let i = 0; i < 6; i++) {
      if ((await closeBtns.count()) === 0) break;
      await closeBtns.first().click().catch(() => {});
      await page.waitForTimeout(150);
    }
    await page
      .waitForFunction(() => document.querySelectorAll('button[aria-label="关闭提示"]').length === 0, { timeout: 6_000 })
      .catch(() => {});
    await page.waitForTimeout(300);
    const left = await closeBtns.count();
    check(left === 0, `${label}: zero lingering toasts (${left})`);
  };
  await dismissToasts("desktop jobs");
  await toTop(page);
  await shot(page, "desktop-jobs.png", true);

  // 共享存储 (3rd nav item, order 25: between 作业与选卡 and 云算力), entered through the Jobs strip's
  // 打开管理 deep link; then the admin config round trip on a fixture folder (loopback Hub only).
  const manageLink = page.locator('[data-testid="zone-storage"] header [data-testid="zone-storage-manage"]');
  if ((await manageLink.count()) === 1) await manageLink.click();
  else {
    check(false, "jobs strip offers 打开管理");
    await nav(page, 2);
  }
  const storageSeen = await seen(page, '[data-testid="storage-page"]', 15_000);
  check(storageSeen, "打开管理 opens the 共享存储 page");
  // innerText: the phone short label is display:none at 1440 (textContent would carry both).
  const navNames = await page.locator('nav[aria-label="主导航"] button').evaluateAll((els) => els.map((el) => el.innerText.replace(/[0-9\s]+/g, "")));
  check(
    JSON.stringify(navNames) === JSON.stringify(["节点监控", "作业与选卡", "共享存储", "云算力", "插件与节点"]),
    `nav order: 共享存储 sits between 作业与选卡 and 云算力 (${navNames.join(" / ")})`
  );
  check((await page.locator('nav[aria-label="主导航"] button').nth(2).getAttribute("aria-current")) === "page", "共享存储 is the active (3rd) nav item");
  if (storageSeen && (await checkStorage(page, "desktop", 1440))) {
    await elementShot(page, '[data-testid="storage-browser"]', "desktop-storage-browser.png");
    await storageWriteFlow(page, "desktop");
    await noHorizontalOverflow(page, "desktop storage (after the config round trip)");
    await zeroIdleGpu(page, "desktop storage (after the config round trip)");
  }
  if (!notes.includes("shot desktop-storage.png")) {
    await page.mouse.move(5, 5);
    await toTop(page);
    await shot(page, "desktop-storage.png", true);
  }

  // Cloud (4th nav item)
  await nav(page, 3);
  await page.waitForSelector('[data-testid="cloud-instance"]', { timeout: 15_000 });
  await page.waitForTimeout(500);
  await dismissToasts("desktop cloud");
  check((await page.locator('[data-testid="provider-card"]').count()) === 3, "3 cloud provider cards");
  await checkProviderDetailLocalised(page, "desktop cloud");
  check(!/(^|\s)hatch(\s|$)/.test((await page.locator('[data-lane="off"] header').getAttribute("class")) || ""), "stopped lane: no hatch pattern under the header text");
  const burnText = (await page.locator('[data-testid="cloud-burn"]').innerText()).replace(/\s+/g, " ");
  check(burnText.includes("¥2.38") && !/NaN/.test(burnText), `burn line sums the billing instances per currency (${burnText})`);
  check((await page.locator('[data-testid="provider-card"]').getByText(/账单/).count()) === 0, "provider cards make no bill-viewer claim");
  check((await page.locator('[data-testid="provider-issue"]').count()) === 0, "mock providers report no list / region / wallet errors");
  if (await checkScnetHpc(page, "desktop", 1440, { roundTrip: true, shots: "desktop" })) {
    await page.mouse.move(5, 5);
    await elementShot(page, '[data-testid="scnet-hpc-panel"]', "desktop-scnet-hpc.png");
  }
  await checkColab(page, "desktop", 1440);
  await page.mouse.move(5, 5);
  await elementShot(page, '[data-testid="colab-panel"]', "desktop-colab.png");
  await zeroIdleGpu(page, "desktop cloud");
  await noHorizontalOverflow(page, "desktop cloud");
  await toTop(page);
  await shot(page, "desktop-cloud.png", true);
  // Cloud → Slurm: attach, Monitor 云端 filing, confirm-gated detach; leaves the mock as found.
  if (await checkCloudSlurm(page, "desktop", 1440, { full: true, shots: "desktop" })) {
    await zeroIdleGpu(page, "desktop cloud (after the Slurm round trip)");
  }

  // 插件与节点 + AI CLI integration (5th nav item)
  await nav(page, 4);
  await page.waitForSelector('[data-testid="system-page"]', { timeout: 15_000 });
  await page.waitForSelector('[data-testid="account-bindings"]', { timeout: 15_000 });
  await checkSystemAdminSplit(page, "desktop system");
  await checkAiCard(page, "desktop system");
  await checkToolPurpose(page, "desktop system", "slurm_cancel_job", ["PENDING", "confirm=true"]);
  check((await page.locator('[data-testid="ai-snippet"] pre').innerText()).startsWith("claude mcp add --transport http rexp "), "Claude Code snippet is the real command");
  await radio(page, "AI 客户端", 2);
  await page.waitForTimeout(300);
  check((await page.locator('[data-testid="ai-snippet"] pre').innerText()).includes('"mcpServers"'), "Antigravity snippet is the mcpServers JSON");
  await radio(page, "AI 客户端", 0);
  await page.locator('[data-testid="ai-skill-toggle"]').click();
  await page.waitForSelector('[data-testid="ai-skill-markdown"]', { timeout: 15_000 });
  const md = await page.locator('[data-testid="ai-skill-markdown"]').innerText();
  check(md.includes("name: rexp-cluster") && md.includes("Available MCP Tools (32)"), "live SKILL.md preview rendered (32 MCP tools)");
  check(!RFC1918.test(md), "SKILL.md preview carries no private IP");
  await noInnerOverflow(page, '[data-testid="ai-integration"] pre', "desktop AI code boxes");
  await checkApiKeys(page, "desktop", 1440);
  await noHorizontalOverflow(page, "desktop system");
  await page.mouse.move(5, 5);
  await elementShot(page, '[data-testid="api-keys"]', "desktop-api-keys.png");
  check((await page.locator('[data-testid="plugin-group"] [data-status-raw]').evaluateAll((els) => els.filter((el) => /[A-Za-z]/.test(el.textContent || "")).length)) === 0, "plugin status badges are all localised");
  const badAccel = await page.locator("[data-accelerator]").evaluateAll((els) =>
    els.filter((el) => !(el.textContent || "").trim() || (el.textContent || "").includes("未知")).map((el) => el.getAttribute("data-accelerator"))
  );
  check(badAccel.length === 0, `every host row names its accelerator clearly (${badAccel.join(",") || "ok"})`);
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
  const mob = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", hasTouch: true, isMobile: true, locale: "zh-CN" });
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
  await lastRadioVisible(m, "按实时可用显存筛选", 390);
  await noTruncatedRadios(m, "按实时可用显存筛选");
  await insideViewport(m, '[data-testid="vram-filter-custom"]', 390, "mobile 可用显存 custom box");
  await noHorizontalOverflow(m, "mobile monitor");
  const mAllHosts = (await cardIds(m)).length;
  await radio(m, "按实时可用显存筛选", 3);
  await m.waitForTimeout(500);
  const mAt16 = await cardIds(m);
  check(mAt16.includes("node-main") && !mAt16.includes("node-mixed-a"), `mobile: 可用显存 ≥16G filters the hosts (${mAt16.join(",")})`);
  await noHorizontalOverflow(m, "mobile monitor (可用显存 ≥16G)");
  await noInnerOverflow(m, '[data-testid="vram-scope"]', "mobile free-VRAM scope note");
  await zeroIdleGpu(m, "mobile vram filter");
  await shot(m, "mobile-vram-filter-390.png");
  await radio(m, "按实时可用显存筛选", 0);
  await m.waitForTimeout(500);
  check((await cardIds(m)).length === mAllHosts, "mobile: 可用显存 不限 restores all hosts");
  // The borrow mark at 390: still on the cell, legend wraps instead of scrolling sideways.
  const mBorrowSeen = await m.locator("[data-preemption-state]").first().waitFor({ timeout: 15_000 }).then(() => true, () => false);
  check(mBorrowSeen, `mobile: borrowed GPU cell marked (${await m.locator("[data-preemption-state]").count()})`);
  await noInnerOverflow(m, '[data-testid="matrix-legend"]', "mobile matrix legend (with 借卡)");
  await shot(m, "mobile-390.png", true);

  // Node drawer at 390: full-width sheet, nothing scrolls sideways.
  await m.locator('[data-testid="node-card"][data-node-id="node-mixed-a"] header button').first().click();
  await m.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
  await m.waitForTimeout(700);
  await noHorizontalOverflow(m, "mobile drawer");
  await noInnerOverflow(m, 'aside[role="dialog"] > div.overflow-y-auto', "mobile drawer body");
  await noInnerOverflow(m, '[data-testid="drawer-gpu-list"]', "mobile drawer GPU list");
  if (await m.locator('[data-testid="node-zone-storage"] [data-testid="zone-mount-path"]').waitFor({ timeout: 10_000 }).then(() => true, () => false)) {
    await m.locator('[data-testid="node-zone-storage"]').scrollIntoViewIfNeeded().catch(() => {});
    await noInnerOverflow(m, '[data-testid="node-zone-storage"], [data-testid="node-zone-storage"] [data-testid="zone-entries"]', "mobile drawer zone folder");
    await insideViewport(m, '[data-testid="node-zone-storage"]', 390, "mobile drawer zone folder");
    await elementShot(m, '[data-testid="node-zone-storage"]', "mobile-drawer-zone-390.png");
  } else {
    check(false, "mobile drawer shows the node's Zone 公共目录");
  }
  await zeroIdleGpu(m, "mobile drawer");
  await shot(m, "mobile-drawer-390.png");
  await m.keyboard.press("Escape");
  await m.waitForTimeout(500);
  await scrollUnlocked(m, "mobile drawer closed");

  // Mobile borrow drawer on the flagship host showing borrow details + admin 手动归还 at 390px.
  if (firstBorrowed) {
    await m.locator(`[data-testid="node-card"][data-node-id="${firstBorrowed.node}"] header button`).first().click();
    await m.waitForSelector('[data-testid="drawer-gpu-list"]', { timeout: 10_000 });
    await m.waitForTimeout(700);
    const mRow = m.locator(`[data-testid="drawer-gpu-list"] li[data-gpu-index="${firstBorrowed.index}"]`);
    await mRow.scrollIntoViewIfNeeded().catch(() => {});
    check((await mRow.locator('[data-testid="drawer-borrow"]').count()) === 1, "mobile drawer shows borrow summary");
    const mReclaim = mRow.locator('[data-testid="drawer-reclaim-button"]');
    if ((await mReclaim.count()) === 1) {
      await mReclaim.scrollIntoViewIfNeeded().catch(() => {});
      await insideViewport(m, `[data-testid="drawer-gpu-list"] li[data-gpu-index="${firstBorrowed.index}"] [data-testid="drawer-reclaim-button"]`, 390, "mobile borrow drawer 手动归还");
    }
    await noHorizontalOverflow(m, "mobile borrow drawer");
    await zeroIdleGpu(m, "mobile borrow drawer");
    await shot(m, "mobile-drawer-borrow-390.png");
    await m.keyboard.press("Escape");
    await m.waitForTimeout(500);
    await scrollUnlocked(m, "mobile borrow drawer closed");
  }

  await nav(m, 1);
  await m.waitForSelector('[data-testid="candidate-row"]', { timeout: 15_000 });
  await m.waitForTimeout(800);
  await noHorizontalOverflow(m, "mobile jobs");
  // Zone 公共目录 at 390: rows stack (label + badge / path + copy / chips / env copy), nothing clips.
  if (await m.locator('[data-testid="zone-storage"] li[data-zone]').first().waitFor({ timeout: 15_000 }).then(() => true, () => false)) {
    const mzr = await zoneRows(m, '[data-testid="zone-storage"]');
    check(mzr.length >= 2 && mzr.every((r) => r.path === "/mnt/zone-shared"), `mobile: zone strip rows (${mzr.map((r) => `${r.zone}:${r.health}`).join(",")})`);
    await noInnerOverflow(m, '[data-testid="zone-storage"], [data-testid="zone-storage"] li[data-zone]', "mobile zone strip");
    await insideViewport(m, '[data-testid="zone-storage"]', 390, "mobile zone strip");
    await elementShot(m, '[data-testid="zone-storage"]', "mobile-zone-storage-390.png");
  } else {
    check(false, "mobile: jobs page shows the Zone 公共目录 strip");
  }
  // 实时显存 row at 390: chips + the custom box wrap, nothing scrolls sideways.
  await m.locator('[data-vram-preset="16"]').click();
  await m.waitForTimeout(500);
  check((await m.locator('[data-vram-preset="16"]').getAttribute("aria-pressed")) === "true", "mobile: 实时显存 ≥16G selected");
  await noHorizontalOverflow(m, "mobile jobs (实时显存 ≥16G)");
  await insideViewport(m, '[data-testid="free-vram-custom"]', 390, "mobile 实时显存 custom box");
  await noInnerOverflow(m, '[data-testid="picker-conditions"]', "mobile picker conditions");
  await elementShot(m, '[data-testid="picker-conditions"]', "mobile-picker-vram-390.png");
  await m.getByRole("button", { name: "重置" }).click();
  await m.waitForTimeout(400);
  await noTruncatedRadios(m, "作业类型");
  for (const g of RESOURCE_GROUPS) {
    check((await m.locator(`[role="radiogroup"][aria-label="${g}"]`).count()) >= 1, `mobile launch panel renders the ${g} presets`);
    await noTruncatedRadios(m, g);
  }
  await noInnerOverflow(m, '[data-testid="job-card"]', "mobile job cards");
  await checkJobExtras(m, "mobile jobs");

  // 无感借卡 at 390: cards stack in one column; the toggle wraps its text; borrow mode never overflows.
  await m.locator('[data-testid="borrow-job-card"]').first().waitFor({ timeout: 15_000 }).catch(() => {});
  const mCards = await borrowCards(m);
  check(mCards.length >= 1 && mCards.every((c) => BORROW_LABEL[c.state] && c.pill === BORROW_LABEL[c.state]), `mobile: borrow cards render (${mCards.map((c) => c.pill).join(", ") || "none"})`);
  await noInnerOverflow(m, '[data-testid="borrow-job-card"]', "mobile borrow cards");
  await noInnerOverflow(m, '[data-testid="borrow-lane"]', "mobile borrow lane");
  await insideViewport(m, '[data-testid="borrow-lane"]', 390, "mobile borrow lane");
  const mToggle = m.locator('[data-testid="borrow-mode-toggle"]');
  check(await mToggle.waitFor({ timeout: 15_000 }).then(() => true, () => false), "mobile: borrow toggle offered");
  await insideViewport(m, '[data-testid="borrow-mode-toggle"]', 390, "mobile borrow toggle");
  await mToggle.click();
  await m.waitForTimeout(300);
  check((await mToggle.getAttribute("aria-checked")) === "true", "mobile: borrow toggle switches on");
  await noHorizontalOverflow(m, "mobile jobs (borrow mode)");
  await noInnerOverflow(m, '[data-testid="borrow-mode-toggle"], [data-testid="borrow-mode-hint"], [data-testid="borrow-target"], [data-testid="launch-submit"]', "mobile borrow controls");
  await insideViewport(m, '[data-testid="borrow-mode-hint"]', 390, "mobile borrow hint");
  await insideViewport(m, '[data-testid="launch-submit"]', 390, "mobile borrow submit");
  await noTruncatedRadios(m, "作业类型");
  await zeroIdleGpu(m, "mobile launch borrow");
  await elementShot(m, '[data-testid="launch-panel"]', "mobile-launch-borrow-390.png");
  await mToggle.click();
  await m.waitForTimeout(300);
  check((await mToggle.getAttribute("aria-checked")) === "false", "mobile: borrow toggle switches back off");
  await noHorizontalOverflow(m, "mobile jobs (borrow off)");
  // 容器环境 at 390: badge, Enroot tags, section open with every fold, nothing clips or scrolls sideways.
  await checkContainers(m, "mobile jobs", 390, { shotName: "mobile-launch-container-390.png" });
  await checkContainerLogs(m, "mobile jobs", 390, "mobile-job-logs-container-390.png");

  await toTop(m);
  await shot(m, "mobile-jobs-390.png", true);

  // Job Logs dialog at 390: controls wrap, the tail wraps, nothing scrolls sideways.
  await m.locator('[data-testid="job-card"][data-job-id="101"] [data-testid="job-logs-button"]').click();
  await m.waitForSelector('[data-testid="job-logs-dialog"][data-job-id="101"]', { timeout: 10_000 });
  check(await waitText(m, '[data-testid="job-log-content"]', "loss="), "mobile: job 101 log tail rendered");
  await m.waitForTimeout(400);
  await noHorizontalOverflow(m, "mobile logs dialog");
  await overlayFits(m, '[role="dialog"]', "mobile logs dialog");
  await insideViewport(m, '[role="dialog"]', 390, "mobile logs dialog panel");
  await insideViewport(m, '[data-testid="job-log-refresh"]', 390, "mobile log refresh button");
  await noInnerOverflow(m, '[data-testid="job-log-content"]', "mobile log tail");
  await zeroIdleGpu(m, "mobile logs dialog");
  await shot(m, "mobile-job-logs-390.png");
  // A press on the overlay outside the panel (top-left padding) dismisses the dialog.
  await m.mouse.click(4, 4);
  const mDlgGone = await m
    .locator('[data-testid="job-logs-dialog"]')
    .waitFor({ state: "detached", timeout: 5_000 })
    .then(() => true, () => false);
  check(mDlgGone, "mobile: pressing the overlay closes the logs dialog");
  await scrollUnlocked(m, "mobile logs dialog closed");
  await m.waitForTimeout(200);

  // 共享存储 at 390 (3rd nav item): Zone chips in a horizontal strip; header, snippets and browser
  // full width; the five nav items (监控 / 作业 / 存储 / 云端 / 节点) still fit the phone bar.
  await nav(m, 2);
  const mStorageSeen = await seen(m, '[data-testid="storage-page"]', 15_000);
  check(mStorageSeen, "mobile: the 3rd nav item opens the 共享存储 page");
  const mNav = await m.locator('nav[aria-label="主导航"] button').evaluateAll((els) =>
    els.map((el) => {
      const r = el.getBoundingClientRect();
      return { left: r.left, right: r.right, fits: el.scrollWidth <= el.clientWidth + 1, text: el.innerText.replace(/\s+/g, " ").trim() };
    })
  );
  check(
    mNav.length === 5 && mNav.every((b) => b.left >= 0 && b.right <= 390.5 && b.fits),
    `mobile: five nav items fit 390px (${mNav.map((b) => `${b.text}${b.fits ? "" : " clipped"}`).join(" / ")})`
  );
  check(mNav.length === 5 && mNav[2].text.startsWith("存储"), `mobile: 存储 is the 3rd nav item (${mNav.map((b) => b.text).join(" / ")})`);
  if (mStorageSeen && (await checkStorage(m, "mobile", 390))) {
    await insideViewport(m, '[data-testid="storage-zone-strip"]', 390, "mobile storage Zone strip");
    await noInnerOverflow(m, '[data-testid="storage-zone-chip"]', "mobile storage Zone chips");
    await noInnerOverflow(m, '[data-testid="storage-flow"] > li', "mobile storage topology steps");
    await insideViewport(m, 'pre[data-testid="storage-snippet"]', 390, "mobile storage snippet");
    await insideViewport(m, '[data-testid="storage-filter"]', 390, "mobile storage filter");
    await elementShot(m, '[data-testid="storage-browser"]', "mobile-storage-browser-390.png");
  }
  await noHorizontalOverflow(m, "mobile storage");
  await noMiddleDot(m, "mobile storage");
  await toTop(m);
  await shot(m, "mobile-storage-390.png", true);

  await nav(m, 3);
  await m.waitForSelector('[data-testid="cloud-instance"]', { timeout: 15_000 });
  await m.waitForTimeout(500);
  await noHorizontalOverflow(m, "mobile cloud");
  await checkProviderDetailLocalised(m, "mobile cloud");
  await noInnerOverflow(m, '[data-testid="cloud-burn"]', "mobile cloud burn line");
  await noInnerOverflow(m, '[data-testid="cloud-instance"]', "mobile cloud instance rows");
  if (await checkScnetHpc(m, "mobile", 390, { shots: "mobile" })) {
    await elementShot(m, '[data-testid="scnet-hpc-panel"]', "mobile-scnet-hpc-390.png");
  }
  await checkColab(m, "mobile", 390);
  await elementShot(m, '[data-testid="colab-panel"]', "mobile-colab-390.png");
  await zeroIdleGpu(m, "mobile cloud");
  await noHorizontalOverflow(m, "mobile cloud (with Colab)");
  await toTop(m);
  await shot(m, "mobile-cloud-390.png", true);
  // Cloud → Slurm at 390: the attached strip and the confirm dialog fit the phone; detach leaves it clean.
  await checkCloudSlurm(m, "mobile", 390, { shots: "mobile" });
  await noHorizontalOverflow(m, "mobile cloud (after the Slurm round trip)");

  await nav(m, 4);
  await m.waitForSelector('[data-testid="system-page"]', { timeout: 15_000 });
  await m.waitForSelector('[data-testid="account-bindings"]', { timeout: 15_000 });
  await checkSystemAdminSplit(m, "mobile system");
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
  await checkApiKeys(m, "mobile", 390);
  await noTruncatedRadios(m, "API Key 范围");
  await elementShot(m, '[data-testid="api-keys"]', "mobile-api-keys-390.png");
  await noHorizontalOverflow(m, "mobile system");
  await noMiddleDot(m, "mobile system");
  await toTop(m);
  await shot(m, "mobile-system-390.png", true);
  await mob.close();

  // Fault-injection smoke (401 / 503 API error banner graceful handling without blank screen).
  await checkFaultInjection(browser);

  await browser.close();

  console.log(notes.join("\n"));
  if (errors.length) {
    console.error(`\nUI smoke failed (${errors.length}):\n` + errors.join("\n"));
    process.exit(1);
  }
  console.log("\nUI smoke passed: 0 console errors, 0 page errors, all layout checks green.");
})().catch((err) => {
  if (errors.length) console.error("\nCaptured page/console errors:\n" + errors.join("\n"));
  console.error(err);
  process.exit(1);
});
