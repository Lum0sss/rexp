import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { createApp } from "../server/http/server.mjs";
import { parseCpuStatLine } from "../server/plugins/collectors/linux-cpu.mjs";
import { parseComputeAppsOutput, parseNvidiaSmiLine } from "../server/plugins/collectors/nvidia-smi.mjs";
import { parseGpuHealthOutput } from "../server/plugins/modules/health.mjs";

describe("Telemetry parsers", () => {
  it("parses nvidia-smi CSV lines including datacenter [N/A] fan fields", () => {
    const rtx = parseNvidiaSmiLine("0, GPU-abc, NVIDIA GeForce RTX 4090, 88, 20120, 24564, 378.5, 450.0, 72, 65, 2640");
    assert.equal(rtx.index, 0);
    assert.equal(rtx.name, "RTX 4090");
    assert.equal(rtx.util, 88);
    assert.equal(rtx.powerW, 378.5);
    assert.equal(rtx.fanPct, 65);
    assert.equal(rtx.clockGrMHz, 2640);

    const v100 = parseNvidiaSmiLine("1, GPU-v100, Tesla V100-SXM2-32GB, 12, 512, 32768, 55.2, 300.0, 41, [N/A], 1380");
    assert.equal(v100.name, "Tesla V100-SXM2-32GB");
    assert.equal(v100.fanPct, null);

    const err = parseNvidiaSmiLine("Failed to initialize NVML: Unknown Error");
    assert.ok(err.nvmlError);
  });

  it("parses nvidia-smi compute apps and CPUSTAT lines", () => {
    const procs = parseComputeAppsOutput("GPU-abc, 12345, /usr/bin/python3, 18432\nGPU-def, 99, C:\\Ollama\\ollama.exe, 8192");
    assert.equal(procs.length, 2);
    assert.equal(procs[0].name, "python3");
    assert.equal(procs[0].usedMiB, 18432);
    assert.equal(procs[1].name, "ollama.exe");

    const cpu = parseCpuStatLine("CPUSTAT 6.25 32 53687091200 137438953472 4.12 0");
    assert.equal(cpu.usedCores, 6.25);
    assert.equal(cpu.cores, 32);
    assert.equal(cpu.load1, "4.12");
    assert.equal(cpu.isContainer, false);
  });

  it("parses GPU health inspection output across ECC, row remapper, and PCIe link", () => {
    const csv = "0, GPU-0, RTX 4090, 00000000:01:00.0, 4, 4, 8, 16, 65, 310.0, 90, 0x0000000000000000";
    const detail = `
GPU 00000000:01:00.0
    ECC Mode
        Current                           : Enabled
    Remapped Rows
        Correctable Error                 : 2
        Uncorrectable Error               : 1
        Pending                           : No
        Remapping Failure Occurred        : No
`;
    const report = parseGpuHealthOutput(csv, detail);
    assert.equal(report.status, "critical");
    assert.equal(report.gpus[0].eccMode, "Enabled");
    assert.ok(report.findings.some((f) => f.severity === "warn" && f.message.includes("PCIe")));
    assert.ok(report.findings.some((f) => f.severity === "critical" && f.message.includes("不可纠正重映射")));
  });
});

describe("GPU-Hub server, plugin isolation, forward-auth, and SSE", () => {
  it("serves mock nodes, history, forward-auth protection, and LAN host CRUD", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "gpu-hub-test-"));
    const configPath = join(tmp, "config.json");
    let app;
    try {
      app = await createApp({
        configPath,
        configMutator(cfg) {
          cfg.storage.sqlitePath = ":memory:";
          cfg.auth.strategy = "forward-auth";
          cfg.plugins.providers["static-ssh"].enabled = true;
          cfg.plugins.providers["static-ssh"].hosts = [];
          cfg.plugins.providers.mock.enabled = true;
          cfg.plugins.providers.mock.intervalMs = 500;
        },
      });
      const addr = await app.listen(0, "127.0.0.1");
      const base = `http://127.0.0.1:${addr.port}`;

      // 1. Healthz is unauthenticated
      const hz = await fetch(`${base}/api/healthz`);
      assert.equal(hz.status, 200);

      // 2. API rejects missing forward-auth header
      const unauth = await fetch(`${base}/api/plugins/monitor/snapshot`);
      assert.equal(unauth.status, 401);

      // 3. Viewer role can read snapshot & plugins
      const viewerHeaders = { "x-auth-request-user": "alice", "x-auth-request-groups": "dev" };
      const snapRes = await fetch(`${base}/api/plugins/monitor/snapshot`, { headers: viewerHeaders });
      assert.equal(snapRes.status, 200);
      const snap = await snapRes.json();
      assert.equal(snap.nodes.length, 4);
      assert.ok(snap.summary.totalGpus >= 15);

      // 4. Viewer cannot mutate hosts (403)
      const forbidden = await fetch(`${base}/api/plugins/nodes-admin/hosts`, {
        method: "POST",
        headers: { ...viewerHeaders, "content-type": "application/json" },
        body: JSON.stringify({ id: "lan-test", name: "Test", alias: "10.0.0.5" }),
      });
      assert.equal(forbidden.status, 403);

      // 5. Admin can add & delete a static LAN host dynamically
      const adminHeaders = { "x-auth-request-user": "tron", "x-auth-request-groups": "admin" };
      const addRes = await fetch(`${base}/api/plugins/nodes-admin/hosts`, {
        method: "POST",
        headers: { ...adminHeaders, "content-type": "application/json" },
        body: JSON.stringify({ id: "lan-test", name: "Test Box", alias: "10.0.0.55", os: "linux", accelerator: "none", enabled: false }),
      });
      assert.equal(addRes.status, 200);
      const listRes = await fetch(`${base}/api/plugins/nodes-admin/hosts`, { headers: adminHeaders });
      const listJson = await listRes.json();
      assert.equal(listJson.hosts.length, 1);

      const delRes = await fetch(`${base}/api/plugins/nodes-admin/hosts/lan-test`, { method: "DELETE", headers: adminHeaders });
      assert.equal(delRes.status, 200);

      // 6. SQLite rollup & history endpoint work
      app.store.persistRollup();
      const histRes = await fetch(`${base}/api/plugins/monitor/nodes/mock-8x3090/history?range=30m`, { headers: viewerHeaders });
      const hist = await histRes.json();
      assert.ok(hist.points.length >= 1);

      // 7. SSE stream delivers initial snapshot with X-Accel-Buffering: no
      const ac = new AbortController();
      const sseRes = await fetch(`${base}/api/stream`, { headers: viewerHeaders, signal: ac.signal });
      assert.equal(sseRes.status, 200);
      assert.equal(sseRes.headers.get("x-accel-buffering"), "no");
      const reader = sseRes.body.getReader();
      const { value } = await reader.read();
      const chunk = new TextDecoder().decode(value);
      assert.ok(chunk.includes("event: snapshot"));
      ac.abort();
    } finally {
      if (app) await app.close();
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("supports on-demand monitoring (standby at 0 viewers, wakes on SSE, returns to standby after grace)", async () => {
    const tmp = mkdtempSync(join(tmpdir(), "gpuhub-ondemand-"));
    const configPath = join(tmp, "config.json");
    let app;
    try {
      app = await createApp({
        configPath,
        configMutator(cfg) {
          cfg.storage.sqlitePath = ":memory:";
          cfg.monitoring = { mode: "on-demand", standbyGraceMs: 120 };
          cfg.auth.strategy = "none";
          cfg.plugins.providers["static-ssh"].enabled = true;
          cfg.plugins.providers["static-ssh"].hosts = [
            { id: "local-box", name: "Local Box", local: true, os: "linux", accelerator: "none", enabled: true },
          ];
          cfg.plugins.providers.mock.enabled = false;
        },
      });
      const addr = await app.listen(0, "127.0.0.1");
      const base = `http://127.0.0.1:${addr.port}`;

      // 1. Starts in standby with zero active collector handles
      assert.equal(app.pluginHost.collectorHandles.size, 0);
      const st0 = await (await fetch(`${base}/api/plugins/monitor/status`)).json();
      assert.equal(st0.mode, "on-demand");
      assert.equal(st0.active, false);
      assert.equal(st0.viewers, 0);

      // 2. Opening SSE wakes monitoring immediately
      const ac = new AbortController();
      const sseRes = await fetch(`${base}/api/stream`, { signal: ac.signal });
      assert.equal(sseRes.status, 200);
      const reader = sseRes.body.getReader();
      await reader.read();

      const st1 = await (await fetch(`${base}/api/plugins/monitor/status`)).json();
      assert.equal(st1.active, true);
      assert.equal(st1.viewers, 1);

      // 3. Closing SSE returns to standby after grace window and drops all collector handles
      ac.abort();
      await reader.cancel().catch(() => {});
      await new Promise((r) => setTimeout(r, 320));

      const st2 = await (await fetch(`${base}/api/plugins/monitor/status`)).json();
      assert.equal(st2.active, false);
      assert.equal(st2.viewers, 0);
      assert.equal(app.pluginHost.collectorHandles.size, 0);
    } finally {
      if (app) await app.close();
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
