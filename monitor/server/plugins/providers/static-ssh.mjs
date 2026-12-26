// Static SSH LAN/ET host provider.
// Reads configured hosts from config.json and supports hot reload without server restart.
const STATIC_SSH_CAPS = {
  listInstances: true,
  telemetryGpu: true,
  telemetryCpu: true,
  healthCheck: true,
  market: false,
  billing: false,
  create: false,
  power: false,
  release: false,
  nonGpu: false,
};

export function createStaticSshProvider() {
  const registeredIds = new Set();

  function sync(ctx) {
    const cfg = ctx.getPluginConfig();
    const hosts = Array.isArray(cfg?.hosts) ? cfg.hosts : [];
    const nextIds = new Set();

    for (const h of hosts) {
      if (h.enabled === false) continue;
      const id = String(h.id ?? h.alias ?? h.host);
      if (!id) continue;
      nextIds.add(id);
      registeredIds.add(id);

      const ssh = h.local
        ? {
            local: true,
            commandHint: h.commandHint || (h.alias ? `ssh ${h.alias}` : "local"),
          }
        : h.alias
          ? {
              alias: h.alias,
              jumpHost: h.jumpHost || undefined,
              configFile: h.configFile || undefined,
              commandHint: `ssh ${h.alias}`,
            }
          : {
              host: h.host,
              port: h.port ?? 22,
              user: h.user ?? "root",
              keyFile: h.keyFile || undefined,
              jumpHost: h.jumpHost || undefined,
              configFile: h.configFile || undefined,
            };

      ctx.upsertNode({
        id,
        provider: "static-ssh",
        name: h.name ?? id,
        group: h.group ?? "局域网 / ET",
        region: h.region ?? (h.tags?.includes("ET") ? "ET Mesh" : "LAN"),
        status: "running",
        os: h.os ?? "linux",
        accelerator: h.accelerator ?? (h.noGpu ? "none" : "nvidia"),
        noGpu: Boolean(h.noGpu),
        protected: true,
        ssh,
        gpuFilter: h.gpuFilter ?? null,
        pricing: { amount: 0, unit: "free", currency: "CNY" },
        tags: h.tags ?? [],
        capabilities: STATIC_SSH_CAPS,
        meta: {
          note: h.note ?? "",
          source: "static-ssh",
        },
      });
    }

    for (const oldId of [...registeredIds]) {
      if (!nextIds.has(oldId)) {
        ctx.removeNode(oldId);
        registeredIds.delete(oldId);
      }
    }
    ctx.setHealthy();
  }

  return {
    id: "static-ssh",
    name: "LAN / ET SSH Hosts",
    version: "0.1.0",
    description: "局域网与 EasyTier 内网自有机器发现插件（基于配置文件，支持热重载与在线增删）。",
    capabilities: STATIC_SSH_CAPS,
    start(ctx) {
      sync(ctx);
      ctx.log("info", `Loaded ${registeredIds.size} static SSH host(s)`);
    },
    reload(ctx) {
      sync(ctx);
      ctx.log("info", `Reloaded static SSH hosts (${registeredIds.size} active)`);
    },
    stop(ctx) {
      for (const id of [...registeredIds]) {
        ctx.removeNode(id);
        registeredIds.delete(id);
      }
    },
  };
}
