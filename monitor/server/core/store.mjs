// Unified in-memory state + 2s Ring Buffer + Node 24 built-in SQLite (1m rollup, events, plugin KV).
import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { ROOT_DIR } from "./config.mjs";
import { sanitizeNodeForClient } from "./types.mjs";

export class TelemetryStore {
  constructor(storageConfig = {}, eventBus) {
    this.ringLimit = storageConfig.ringBufferPoints ?? 1800;
    this.rollupIntervalMs = storageConfig.rollupIntervalMs ?? 60000;
    this.retentionDays = storageConfig.retentionDays ?? 14;
    this.eventBus = eventBus;

    this.nodes = new Map();        // nodeId -> NodeDescriptor
    this.runtime = new Map();      // nodeId -> { gpus, cpu, channels, health, updatedAt }
    this.history = new Map();      // nodeId -> Array<{ ts, cpuPct, memPct, gpus: [{ idx, util, memPct, temp, power }] }>
    this.idleTracker = new Map();  // `${nodeId}:${gpuIdx}` -> timestamp ms
    this.monitoringState = {
      mode: "on-demand",
      active: false,
      viewers: 0,
      standbyGraceMs: 15000,
      standbyAt: null,
    };

    const dbPath = storageConfig.sqlitePath === ":memory:"
      ? ":memory:"
      : resolve(ROOT_DIR, storageConfig.sqlitePath ?? "./data/gpu-hub.db");
    if (dbPath !== ":memory:") {
      mkdirSync(dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.#initSchema();
    this.#rollupTimer = null;
  }

  #rollupTimer;

  #initSchema() {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;

      CREATE TABLE IF NOT EXISTS telemetry_rollup (
        ts INTEGER NOT NULL,
        node_id TEXT NOT NULL,
        cpu_pct REAL,
        mem_pct REAL,
        gpu_avg_util REAL,
        gpu_avg_mem_pct REAL,
        gpu_max_temp REAL,
        gpu_total_power REAL,
        gpus_json TEXT,
        PRIMARY KEY (node_id, ts)
      );
      CREATE INDEX IF NOT EXISTS idx_rollup_ts ON telemetry_rollup(ts);

      CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts INTEGER NOT NULL,
        level TEXT NOT NULL,
        source TEXT NOT NULL,
        node_id TEXT,
        message TEXT NOT NULL,
        meta_json TEXT
      );
      CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts DESC);

      CREATE TABLE IF NOT EXISTS plugin_kv (
        plugin_id TEXT NOT NULL,
        k TEXT NOT NULL,
        v_json TEXT NOT NULL,
        updated_at INTEGER NOT NULL,
        PRIMARY KEY (plugin_id, k)
      );
    `);
  }

  startRollup() {
    if (this.#rollupTimer) return;
    this.#rollupTimer = setInterval(() => this.persistRollup(), this.rollupIntervalMs);
    this.#rollupTimer.unref?.();
  }

  close() {
    if (this.#rollupTimer) {
      clearInterval(this.#rollupTimer);
      this.#rollupTimer = null;
    }
    try {
      this.db.close();
    } catch {}
  }

  // ---------- Nodes ----------
  upsertNode(node) {
    const prev = this.nodes.get(node.id);
    this.nodes.set(node.id, node);
    if (!this.runtime.has(node.id)) {
      this.runtime.set(node.id, {
        gpus: [],
        processes: [],
        cpu: null,
        channels: {},
        health: null,
        updatedAt: 0,
      });
    }
    this.eventBus?.emit("node:upsert", { node, isNew: !prev });
  }

  removeNode(nodeId) {
    const prev = this.nodes.get(nodeId);
    if (!prev) return;
    this.nodes.delete(nodeId);
    this.runtime.delete(nodeId);
    this.history.delete(nodeId);
    for (const key of [...this.idleTracker.keys()]) {
      if (key.startsWith(`${nodeId}:`)) this.idleTracker.delete(key);
    }
    this.eventBus?.emit("node:remove", { nodeId, node: prev });
  }

  getNode(nodeId) {
    return this.nodes.get(nodeId) ?? null;
  }

  listNodes() {
    return [...this.nodes.values()];
  }

  // ---------- Runtime telemetry updates ----------
  setChannelStatus(nodeId, channel, patch) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    rt.channels[channel] = {
      ...(rt.channels[channel] ?? { state: "idle", error: "", at: 0 }),
      ...patch,
    };
    this.eventBus?.emit("telemetry:channel", { nodeId, channel, status: rt.channels[channel] });
  }

  updateGpus(nodeId, gpus, { idleUtilThreshold = 5, idleMemMiBThreshold = 500 } = {}) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    const now = Date.now();
    const procsByUuid = new Map();
    for (const p of rt.processes ?? []) {
      const list = procsByUuid.get(p.gpuUuid) ?? [];
      list.push(p);
      procsByUuid.set(p.gpuUuid, list);
    }

    rt.gpus = gpus.map((g) => {
      const procs = g.uuid ? (procsByUuid.get(g.uuid) ?? []) : [];
      const isIdle = (g.util ?? 0) <= idleUtilThreshold && (g.memUsedMiB ?? 0) <= idleMemMiBThreshold && procs.length === 0;
      const key = `${nodeId}:${g.index}`;
      if (isIdle) {
        if (!this.idleTracker.has(key)) this.idleTracker.set(key, now);
      } else {
        this.idleTracker.delete(key);
      }
      return {
        ...g,
        processes: procs,
        idleSince: this.idleTracker.get(key) ?? null,
      };
    });
    rt.updatedAt = now;
    this.#appendHistoryPoint(nodeId, now);
    this.eventBus?.emit("telemetry:gpu", { nodeId, gpus: rt.gpus, ts: now });
  }

  updateProcesses(nodeId, processes) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    rt.processes = processes;
    if (rt.gpus.length) {
      const procsByUuid = new Map();
      for (const p of processes) {
        const list = procsByUuid.get(p.gpuUuid) ?? [];
        list.push(p);
        procsByUuid.set(p.gpuUuid, list);
      }
      rt.gpus = rt.gpus.map((g) => ({
        ...g,
        processes: g.uuid ? (procsByUuid.get(g.uuid) ?? []) : [],
      }));
    }
    this.eventBus?.emit("telemetry:processes", { nodeId, processes, ts: Date.now() });
  }

  updateCpu(nodeId, cpu) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    const now = Date.now();
    rt.cpu = cpu;
    rt.updatedAt = now;
    this.#appendHistoryPoint(nodeId, now);
    this.eventBus?.emit("telemetry:cpu", { nodeId, cpu, ts: now });
  }

  updateHealth(nodeId, report) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    rt.health = report;
    this.eventBus?.emit("health:update", { nodeId, report });
  }

  #appendHistoryPoint(nodeId, now) {
    const rt = this.runtime.get(nodeId);
    if (!rt) return;
    let buf = this.history.get(nodeId);
    if (!buf) {
      buf = [];
      this.history.set(nodeId, buf);
    }
    const last = buf.at(-1);
    const point = {
      ts: now,
      cpuPct: rt.cpu?.cores ? Number(((rt.cpu.usedCores / rt.cpu.cores) * 100).toFixed(1)) : null,
      memPct: rt.cpu?.memTotalBytes ? Number(((rt.cpu.memUsedBytes / rt.cpu.memTotalBytes) * 100).toFixed(1)) : null,
      gpus: rt.gpus.map((g) => ({
        index: g.index,
        util: g.util ?? 0,
        memPct: g.memTotalMiB ? Number(((g.memUsedMiB / g.memTotalMiB) * 100).toFixed(1)) : 0,
        temp: g.tempC ?? null,
        power: g.powerW ?? null,
      })),
    };
    // Merge GPU+CPU arriving within 800ms into one sample point
    if (last && now - last.ts < 800) {
      buf[buf.length - 1] = point;
    } else {
      buf.push(point);
      if (buf.length > this.ringLimit) {
        buf.splice(0, buf.length - this.ringLimit);
      }
    }
  }

  getRecentHistory(nodeId, limit = 60) {
    const buf = this.history.get(nodeId) ?? [];
    return buf.slice(-limit);
  }

  getRolledUpHistory(nodeId, hours = 24) {
    const since = Date.now() - hours * 3600 * 1000;
    const rows = this.db
      .prepare(`SELECT ts, cpu_pct, mem_pct, gpu_avg_util, gpu_avg_mem_pct, gpu_max_temp, gpu_total_power, gpus_json
                FROM telemetry_rollup WHERE node_id = ? AND ts >= ? ORDER BY ts ASC`)
      .all(nodeId, since);
    return rows.map((r) => ({
      ts: r.ts,
      cpuPct: r.cpu_pct,
      memPct: r.mem_pct,
      gpuAvgUtil: r.gpu_avg_util,
      gpuAvgMemPct: r.gpu_avg_mem_pct,
      gpuMaxTemp: r.gpu_max_temp,
      gpuTotalPower: r.gpu_total_power,
      gpus: r.gpus_json ? JSON.parse(r.gpus_json) : [],
    }));
  }

  persistRollup() {
    const now = Date.now();
    const stmt = this.db.prepare(`
      INSERT OR REPLACE INTO telemetry_rollup
      (ts, node_id, cpu_pct, mem_pct, gpu_avg_util, gpu_avg_mem_pct, gpu_max_temp, gpu_total_power, gpus_json)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    for (const [nodeId, rt] of this.runtime.entries()) {
      if (!rt.updatedAt || now - rt.updatedAt > this.rollupIntervalMs * 2) continue;
      const cpuPct = rt.cpu?.cores ? Number(((rt.cpu.usedCores / rt.cpu.cores) * 100).toFixed(1)) : null;
      const memPct = rt.cpu?.memTotalBytes ? Number(((rt.cpu.memUsedBytes / rt.cpu.memTotalBytes) * 100).toFixed(1)) : null;
      const gs = rt.gpus ?? [];
      const gpuAvgUtil = gs.length ? Number((gs.reduce((a, g) => a + (g.util ?? 0), 0) / gs.length).toFixed(1)) : null;
      const gpuAvgMemPct = gs.length
        ? Number((gs.reduce((a, g) => a + (g.memTotalMiB ? (g.memUsedMiB / g.memTotalMiB) * 100 : 0), 0) / gs.length).toFixed(1))
        : null;
      const temps = gs.map((g) => g.tempC).filter((t) => t !== null && t !== undefined);
      const gpuMaxTemp = temps.length ? Math.max(...temps) : null;
      const gpuTotalPower = gs.length ? Number(gs.reduce((a, g) => a + (g.powerW ?? 0), 0).toFixed(1)) : null;
      const compactGpus = gs.map((g) => ({
        index: g.index,
        util: g.util ?? 0,
        memPct: g.memTotalMiB ? Number(((g.memUsedMiB / g.memTotalMiB) * 100).toFixed(1)) : 0,
        temp: g.tempC ?? null,
        power: g.powerW ?? null,
      }));
      stmt.run(now, nodeId, cpuPct, memPct, gpuAvgUtil, gpuAvgMemPct, gpuMaxTemp, gpuTotalPower, JSON.stringify(compactGpus));
    }

    const cutoff = now - this.retentionDays * 86400 * 1000;
    this.db.prepare("DELETE FROM telemetry_rollup WHERE ts < ?").run(cutoff);
    this.db.prepare("DELETE FROM events WHERE ts < ?").run(cutoff);
  }

  // ---------- Events & Plugin KV ----------
  recordEvent({ level = "info", source = "core", nodeId = null, message, meta = null }) {
    const ts = Date.now();
    this.db
      .prepare("INSERT INTO events (ts, level, source, node_id, message, meta_json) VALUES (?, ?, ?, ?, ?, ?)")
      .run(ts, level, source, nodeId, message, meta ? JSON.stringify(meta) : null);
    this.eventBus?.emit("event:logged", { ts, level, source, nodeId, message, meta });
  }

  recentEvents(limit = 50) {
    return this.db
      .prepare("SELECT id, ts, level, source, node_id, message, meta_json FROM events ORDER BY ts DESC LIMIT ?")
      .all(limit)
      .map((r) => ({
        id: r.id,
        ts: r.ts,
        level: r.level,
        source: r.source,
        nodeId: r.node_id,
        message: r.message,
        meta: r.meta_json ? JSON.parse(r.meta_json) : null,
      }));
  }

  getPluginKv(pluginId, key) {
    const row = this.db.prepare("SELECT v_json FROM plugin_kv WHERE plugin_id = ? AND k = ?").get(pluginId, key);
    return row ? JSON.parse(row.v_json) : null;
  }

  setPluginKv(pluginId, key, value) {
    this.db
      .prepare("INSERT OR REPLACE INTO plugin_kv (plugin_id, k, v_json, updated_at) VALUES (?, ?, ?, ?)")
      .run(pluginId, key, JSON.stringify(value), Date.now());
  }

  setMonitoringState(state) {
    this.monitoringState = { ...this.monitoringState, ...state };
    this.eventBus?.emit("monitoring:changed", this.monitoringState);
  }

  // ---------- Client Snapshot ----------
  buildSnapshot({ sparklinePoints = 40 } = {}) {
    const nodes = [];
    for (const [id, desc] of this.nodes.entries()) {
      const rt = this.runtime.get(id) ?? { gpus: [], processes: [], cpu: null, channels: {}, health: null, updatedAt: 0 };
      nodes.push({
        ...sanitizeNodeForClient(desc),
        gpus: rt.gpus,
        cpu: rt.cpu,
        channels: rt.channels,
        health: rt.health,
        updatedAt: rt.updatedAt,
        sparkline: this.getRecentHistory(id, sparklinePoints),
      });
    }
    return {
      ts: Date.now(),
      nodes,
      summary: this.computeSummary(nodes),
      monitoring: { ...this.monitoringState },
    };
  }

  computeSummary(nodes) {
    const allGpus = nodes.flatMap((n) => n.gpus.map((g) => ({ ...g, node: n })));
    const activeGpus = allGpus.filter((g) => (g.util ?? 0) >= 30 || (g.processes?.length ?? 0) > 0);
    const idleGpus = allGpus.filter((g) => g.idleSince !== null);
    const totalVramMiB = allGpus.reduce((a, g) => a + (g.memTotalMiB ?? 0), 0);
    const usedVramMiB = allGpus.reduce((a, g) => a + (g.memUsedMiB ?? 0), 0);
    const totalPowerW = allGpus.reduce((a, g) => a + (g.powerW ?? 0), 0);
    const totalPowerLimitW = allGpus.reduce((a, g) => a + (g.powerLimitW ?? 0), 0);
    const maxTempC = allGpus.reduce((m, g) => (g.tempC !== null && g.tempC > m ? g.tempC : m), 0);
    const cpus = nodes.map((n) => n.cpu).filter(Boolean);
    const usedCores = cpus.reduce((a, c) => a + (c.usedCores ?? 0), 0);
    const totalCores = cpus.reduce((a, c) => a + (c.cores ?? 0), 0);
    const usedMemBytes = cpus.reduce((a, c) => a + (c.memUsedBytes ?? 0), 0);
    const totalMemBytes = cpus.reduce((a, c) => a + (c.memTotalBytes ?? 0), 0);
    const hourlyCost = nodes.reduce((a, n) => {
      if (n.pricing?.unit === "hour") return a + (n.pricing.amount ?? 0);
      if (n.pricing?.unit === "day") return a + (n.pricing.amount ?? 0) / 24;
      return a;
    }, 0);
    const onlineNodes = nodes.filter((n) =>
      Object.values(n.channels ?? {}).some((c) => c.state === "connected")
    ).length;

    return {
      totalNodes: nodes.length,
      onlineNodes,
      totalGpus: allGpus.length,
      activeGpus: activeGpus.length,
      idleGpus: idleGpus.length,
      usedVramMiB,
      totalVramMiB,
      totalPowerW: Number(totalPowerW.toFixed(1)),
      totalPowerLimitW: Number(totalPowerLimitW.toFixed(1)),
      maxTempC: maxTempC || null,
      usedCores: Number(usedCores.toFixed(2)),
      totalCores: Number(totalCores.toFixed(2)),
      usedMemBytes,
      totalMemBytes,
      hourlyCost: Number(hourlyCost.toFixed(3)),
    };
  }
}
