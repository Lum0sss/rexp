// PluginHost: lifecycle orchestration, fault isolation, collector attachment, and route mounting.
import { normalizeCapabilities, normalizeNode } from "./types.mjs";

export class PluginHost {
  constructor({ configManager, eventBus, store, sshRunner }) {
    this.configManager = configManager;
    this.eventBus = eventBus;
    this.store = store;
    this.sshRunner = sshRunner;

    this.authPlugins = new Map();      // id -> entry
    this.providerPlugins = new Map();  // id -> entry
    this.collectorPlugins = new Map(); // id -> entry
    this.modulePlugins = new Map();    // id -> entry

    this.activeAuth = null;
    this.collectorHandles = new Map(); // `${nodeId}:${collectorId}` -> { stop() }
    this.moduleRoutes = [];            // { pluginId, mount(router, ctx) }

    const monCfg = configManager.get().monitoring ?? {};
    this.monitoringMode = monCfg.mode === "always" ? "always" : "on-demand";
    this.standbyGraceMs = Math.max(0, Number(monCfg.standbyGraceMs ?? 15000));
    this.activeViewers = 0;
    this.monitoringActive = this.monitoringMode === "always";
    this.standbyTimer = null;
    this.standbyAt = null;
    this.store.setMonitoringState(this.getMonitoringState());

    this.#bindCollectorLifecycle();
  }

  getMonitoringState() {
    return {
      mode: this.monitoringMode,
      active: this.monitoringActive,
      viewers: this.activeViewers,
      standbyGraceMs: this.standbyGraceMs,
      standbyAt: this.standbyAt,
    };
  }

  setViewerCount(count) {
    const next = Math.max(0, Number(count) || 0);
    const prevViewers = this.activeViewers;
    this.activeViewers = next;

    if (this.monitoringMode === "always") {
      if (prevViewers !== next) {
        this.store.setMonitoringState(this.getMonitoringState());
      }
      return;
    }

    if (next > 0) {
      if (this.standbyTimer) {
        clearTimeout(this.standbyTimer);
        this.standbyTimer = null;
      }
      this.standbyAt = null;
      const wasActive = this.monitoringActive;
      this.monitoringActive = true;
      if (!wasActive) {
        this.#syncAllCollectors();
        this.store.recordEvent({
          level: "info",
          source: "core:monitoring",
          message: `页面访客上线 (${next})，已按需唤醒 GPU 实时遥测`,
        });
      }
      this.store.setMonitoringState(this.getMonitoringState());
      return;
    }

    // next === 0 in on-demand mode
    if (!this.monitoringActive) {
      if (prevViewers !== next) {
        this.store.setMonitoringState(this.getMonitoringState());
      }
      return;
    }

    if (this.standbyTimer) clearTimeout(this.standbyTimer);
    if (this.standbyGraceMs <= 0) {
      this.#enterStandby();
      return;
    }

    this.standbyAt = Date.now() + this.standbyGraceMs;
    this.store.setMonitoringState(this.getMonitoringState());
    this.standbyTimer = setTimeout(() => {
      this.standbyTimer = null;
      if (this.activeViewers === 0 && this.monitoringMode === "on-demand") {
        this.#enterStandby();
      }
    }, this.standbyGraceMs);
    this.standbyTimer.unref?.();
  }

  #enterStandby() {
    this.monitoringActive = false;
    this.standbyAt = null;
    for (const [key, item] of [...this.collectorHandles.entries()]) {
      item.handle.stop?.();
      this.collectorHandles.delete(key);
    }
    const now = Date.now();
    for (const node of this.store.listNodes()) {
      for (const entry of this.collectorPlugins.values()) {
        if (entry.enabled && entry.plugin.supports?.(node)) {
          this.store.setChannelStatus(node.id, entry.plugin.channel ?? entry.id, {
            state: "idle",
            error: "",
            at: now,
          });
        }
      }
    }
    this.store.recordEvent({
      level: "info",
      source: "core:monitoring",
      message: "无活跃页面访客，已自动进入待机节能模式并释放所有 SSH 采集连接",
    });
    this.store.setMonitoringState(this.getMonitoringState());
  }

  #syncAllCollectors() {
    for (const node of this.store.listNodes()) {
      this.#syncCollectorsForNode(node);
    }
  }

  #makeEntry(kind, plugin, enabled = true) {
    return {
      id: plugin.id,
      kind,
      name: plugin.name ?? plugin.id,
      version: plugin.version ?? "0.1.0",
      description: plugin.description ?? "",
      capabilities: normalizeCapabilities(plugin.capabilities),
      enabled,
      status: enabled ? "registered" : "disabled", // registered | running | degraded | error | disabled | stopped
      error: null,
      startedAt: null,
      plugin,
    };
  }

  registerAuth(plugin) {
    this.authPlugins.set(plugin.id, this.#makeEntry("auth", plugin, true));
  }

  registerProvider(plugin, enabled = true) {
    this.providerPlugins.set(plugin.id, this.#makeEntry("provider", plugin, enabled));
  }

  registerCollector(plugin, enabled = true) {
    this.collectorPlugins.set(plugin.id, this.#makeEntry("collector", plugin, enabled));
  }

  registerModule(plugin, enabled = true) {
    this.modulePlugins.set(plugin.id, this.#makeEntry("module", plugin, enabled));
  }

  #pluginContext(entry) {
    const config = this.configManager.get();
    const bucket =
      entry.kind === "provider" ? config.plugins.providers?.[entry.id]
      : entry.kind === "collector" ? config.plugins.collectors?.[entry.id]
      : entry.kind === "module" ? config.plugins.modules?.[entry.id]
      : config.auth;

    return {
      pluginId: entry.id,
      pluginConfig: bucket ?? {},
      getPluginConfig: () => {
        const cur = this.configManager.get();
        if (entry.kind === "provider") return cur.plugins.providers?.[entry.id] ?? {};
        if (entry.kind === "collector") return cur.plugins.collectors?.[entry.id] ?? {};
        if (entry.kind === "module") return cur.plugins.modules?.[entry.id] ?? {};
        return cur.auth;
      },
      configManager: this.configManager,
      eventBus: this.eventBus,
      store: this.store,
      sshRunner: this.sshRunner,
      host: this,
      upsertNode: (raw) => this.store.upsertNode(normalizeNode({ ...raw, provider: raw.provider ?? entry.id })),
      removeNode: (nodeId) => this.store.removeNode(nodeId),
      setDegraded: (msg) => {
        entry.status = "degraded";
        entry.error = msg;
        this.eventBus.emit("plugin:status", this.getPluginStatuses());
      },
      setHealthy: () => {
        if (entry.status !== "running" || entry.error) {
          entry.status = "running";
          entry.error = null;
          this.eventBus.emit("plugin:status", this.getPluginStatuses());
        }
      },
      log: (level, message, meta) => {
        this.store.recordEvent({ level, source: `${entry.kind}:${entry.id}`, message, meta });
      },
    };
  }

  #bindCollectorLifecycle() {
    this.eventBus.on("node:upsert", ({ node }) => {
      this.#syncCollectorsForNode(node);
    });
    this.eventBus.on("node:remove", ({ nodeId }) => {
      this.#detachAllCollectorsForNode(nodeId);
    });
  }

  #syncCollectorsForNode(node) {
    for (const entry of this.collectorPlugins.values()) {
      const key = `${node.id}:${entry.id}`;
      const shouldAttach =
        this.monitoringActive &&
        entry.enabled &&
        entry.status === "running" &&
        node.status === "running" &&
        Boolean(entry.plugin.supports?.(node));

      const existing = this.collectorHandles.get(key);
      if (shouldAttach && !existing) {
        try {
          const handle = entry.plugin.attach(node, this.#pluginContext(entry));
          if (handle) this.collectorHandles.set(key, { handle, nodeKey: JSON.stringify(node.ssh) });
        } catch (err) {
          this.store.setChannelStatus(node.id, entry.plugin.channel ?? entry.id, {
            state: "error",
            error: err.message,
            at: Date.now(),
          });
        }
      } else if (shouldAttach && existing) {
        // Re-attach if SSH target changed
        const nextKey = JSON.stringify(node.ssh);
        if (existing.nodeKey !== nextKey) {
          existing.handle.stop?.();
          this.collectorHandles.delete(key);
          const handle = entry.plugin.attach(node, this.#pluginContext(entry));
          if (handle) this.collectorHandles.set(key, { handle, nodeKey: nextKey });
        }
      } else if (!shouldAttach && existing) {
        existing.handle.stop?.();
        this.collectorHandles.delete(key);
      }
    }
  }

  #detachAllCollectorsForNode(nodeId) {
    for (const [key, item] of [...this.collectorHandles.entries()]) {
      if (key.startsWith(`${nodeId}:`)) {
        item.handle.stop?.();
        this.collectorHandles.delete(key);
      }
    }
  }

  async startAll() {
    // 1. Activate configured Auth strategy
    const strategy = this.configManager.get().auth?.strategy ?? "none";
    const authEntry = this.authPlugins.get(strategy) ?? this.authPlugins.get("none");
    if (authEntry) {
      for (const e of this.authPlugins.values()) {
        e.enabled = e.id === authEntry.id;
        e.status = e.enabled ? "registered" : "disabled";
      }
      await this.#safeStart(authEntry);
      this.activeAuth = authEntry;
    }

    // 2. Start collectors first so they attach immediately when providers emit nodes
    for (const entry of this.collectorPlugins.values()) {
      if (entry.enabled) await this.#safeStart(entry);
    }

    // 3. Start providers (fault-isolated: one failing provider never blocks others)
    for (const entry of this.providerPlugins.values()) {
      if (entry.enabled) await this.#safeStart(entry);
    }

    // 4. Start feature modules
    for (const entry of this.modulePlugins.values()) {
      if (entry.enabled) await this.#safeStart(entry);
    }

    this.store.startRollup();
    this.eventBus.emit("plugin:status", this.getPluginStatuses());
  }

  async #safeStart(entry) {
    try {
      const ctx = this.#pluginContext(entry);
      await entry.plugin.start?.(ctx);
      entry.status = "running";
      entry.startedAt = Date.now();
      entry.error = null;
      if (entry.kind === "module" && typeof entry.plugin.registerRoutes === "function") {
        this.moduleRoutes.push({ pluginId: entry.id, register: (router) => entry.plugin.registerRoutes(router, ctx) });
      }
    } catch (err) {
      entry.status = "error";
      entry.error = err.message;
      this.store.recordEvent({
        level: "error",
        source: `${entry.kind}:${entry.id}`,
        message: `Plugin start failed: ${err.message}`,
      });
    }
  }

  async reloadProvider(providerId) {
    const entry = this.providerPlugins.get(providerId);
    if (!entry) throw new Error(`Unknown provider: ${providerId}`);
    const ctx = this.#pluginContext(entry);
    if (typeof entry.plugin.reload === "function") {
      await entry.plugin.reload(ctx);
      entry.status = "running";
      entry.error = null;
      this.eventBus.emit("plugin:status", this.getPluginStatuses());
      return;
    }
    await entry.plugin.stop?.(ctx);
    await this.#safeStart(entry);
  }

  mountModuleRoutes(router) {
    for (const item of this.moduleRoutes) {
      item.register(router);
    }
  }

  authenticate(req) {
    if (!this.activeAuth?.plugin?.authenticate) {
      return { ok: true, user: { id: "local", name: "Local Admin", role: "admin", strategy: "none" } };
    }
    return this.activeAuth.plugin.authenticate(req, this.#pluginContext(this.activeAuth));
  }

  getPluginStatuses() {
    const serialize = (map) =>
      [...map.values()].map((e) => ({
        id: e.id,
        kind: e.kind,
        name: e.name,
        version: e.version,
        description: e.description,
        enabled: e.enabled,
        status: e.status,
        error: e.error,
        startedAt: e.startedAt,
        capabilities: e.capabilities,
      }));
    return {
      auth: serialize(this.authPlugins),
      providers: serialize(this.providerPlugins),
      collectors: serialize(this.collectorPlugins),
      modules: serialize(this.modulePlugins),
    };
  }

  async stopAll() {
    if (this.standbyTimer) {
      clearTimeout(this.standbyTimer);
      this.standbyTimer = null;
    }
    for (const item of this.collectorHandles.values()) {
      item.handle.stop?.();
    }
    this.collectorHandles.clear();

    for (const map of [this.modulePlugins, this.providerPlugins, this.collectorPlugins, this.authPlugins]) {
      for (const entry of map.values()) {
        if (entry.status === "running" || entry.status === "degraded") {
          try {
            await entry.plugin.stop?.(this.#pluginContext(entry));
          } catch {}
          entry.status = "stopped";
        }
      }
    }
    this.sshRunner.closeAll();
    this.store.close();
  }
}
