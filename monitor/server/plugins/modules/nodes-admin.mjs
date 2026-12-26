// Node & Provider management module for static LAN/ET hosts & runtime plugin diagnostics.
import { FUTURE_PROVIDER_BLUEPRINTS } from "../providers/stubs.mjs";

function requireAdmin(req, res) {
  if (req.user?.role !== "admin") {
    res.status(403).json({ error: "Admin role required" });
    return false;
  }
  return true;
}

export const nodesAdminModulePlugin = {
  id: "nodes-admin",
  name: "Nodes & Plugins Admin",
  version: "0.1.0",
  description: "管理静态局域网/ET 机器列表、重载算力源插件并查看系统插件能力矩阵。",
  registerRoutes(router, ctx) {
    router.get("/api/plugins/nodes-admin/hosts", (_req, res) => {
      const hosts = ctx.configManager.get().plugins.providers?.["static-ssh"]?.hosts ?? [];
      res.json({
        hosts: hosts.map((h) => ({
          id: h.id,
          name: h.name,
          group: h.group ?? "局域网 / ET",
          local: Boolean(h.local),
          alias: h.alias ?? "",
          host: h.host ?? "",
          port: h.port ?? 22,
          user: h.user ?? "",
          jumpHost: h.jumpHost ?? "",
          os: h.os ?? "linux",
          accelerator: h.accelerator ?? "nvidia",
          gpuFilter: h.gpuFilter ?? "",
          tags: h.tags ?? [],
          note: h.note ?? "",
          enabled: h.enabled !== false,
        })),
        futureProviders: FUTURE_PROVIDER_BLUEPRINTS,
      });
    });

    router.post("/api/plugins/nodes-admin/hosts", async (req, res) => {
      if (!requireAdmin(req, res)) return;
      const body = req.body ?? {};
      const id = String(body.id ?? "").trim();
      const name = String(body.name ?? id).trim();
      const alias = String(body.alias ?? "").trim();
      const host = String(body.host ?? "").trim();

      const local = Boolean(body.local);

      if (!id || !/^[a-zA-Z0-9._-]+$/.test(id)) {
        return res.status(400).json({ error: "节点 ID 必填，仅允许字母、数字、点、横线和下划线" });
      }
      if (!local && !alias && !host) {
        return res.status(400).json({ error: "SSH alias、host 或 local 至少填写一项" });
      }

      const entry = {
        id,
        name: name || id,
        group: String(body.group ?? "局域网 / ET").trim() || "局域网 / ET",
        ...(local
          ? { local: true }
          : alias
            ? { alias }
            : { host, port: Number(body.port) || 22, user: String(body.user ?? "root").trim() || "root" }),
        ...(body.jumpHost ? { jumpHost: String(body.jumpHost).trim() } : {}),
        os: body.os === "windows" ? "windows" : "linux",
        accelerator: ["nvidia", "dcu", "rocm", "none"].includes(body.accelerator) ? body.accelerator : "nvidia",
        ...(body.gpuFilter ? { gpuFilter: String(body.gpuFilter).trim() } : {}),
        tags: Array.isArray(body.tags)
          ? body.tags.map((t) => String(t).trim()).filter(Boolean)
          : String(body.tags ?? "").split(/[,，]/).map((t) => t.trim()).filter(Boolean),
        ...(body.note ? { note: String(body.note).trim() } : {}),
        enabled: body.enabled !== false,
      };

      ctx.configManager.update((cfg) => {
        cfg.plugins.providers["static-ssh"] ??= { enabled: true, hosts: [] };
        const list = cfg.plugins.providers["static-ssh"].hosts ?? [];
        const idx = list.findIndex((h) => h.id === id);
        if (idx >= 0) list[idx] = entry;
        else list.push(entry);
        cfg.plugins.providers["static-ssh"].hosts = list;
      });

      await ctx.host.reloadProvider("static-ssh");
      res.json({ ok: true, host: entry });
    });

    router.delete("/api/plugins/nodes-admin/hosts/:id", async (req, res) => {
      if (!requireAdmin(req, res)) return;
      const targetId = req.params.id;
      let removed = false;
      ctx.configManager.update((cfg) => {
        const list = cfg.plugins.providers?.["static-ssh"]?.hosts ?? [];
        const next = list.filter((h) => h.id !== targetId);
        removed = next.length !== list.length;
        if (cfg.plugins.providers?.["static-ssh"]) {
          cfg.plugins.providers["static-ssh"].hosts = next;
        }
      });
      if (!removed) return res.status(404).json({ error: `Host not found: ${targetId}` });
      await ctx.host.reloadProvider("static-ssh");
      res.json({ ok: true, id: targetId });
    });

    router.post("/api/plugins/nodes-admin/providers/:id/reload", async (req, res) => {
      if (!requireAdmin(req, res)) return;
      try {
        await ctx.host.reloadProvider(req.params.id);
        res.json({ ok: true, plugins: ctx.host.getPluginStatuses() });
      } catch (err) {
        res.status(400).json({ error: err.message });
      }
    });
  },
};
