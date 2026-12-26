// Module 1: GPU/CPU Real-Time Resource Monitor API.
export const monitorModulePlugin = {
  id: "monitor",
  name: "GPU Resource Monitor",
  version: "0.1.0",
  description: "实时 GPU/CPU 资源看板接口（快照、多时间窗历史趋势、事件日志）。",
  registerRoutes(router, ctx) {
    router.get("/api/plugins/monitor/snapshot", (_req, res) => {
      res.json(ctx.store.buildSnapshot());
    });

    router.get("/api/plugins/monitor/status", (_req, res) => {
      res.json(ctx.host.getMonitoringState());
    });

    router.get("/api/plugins/monitor/nodes/:id/history", (req, res) => {
      const nodeId = req.params.id;
      const node = ctx.store.getNode(nodeId);
      if (!node) return res.status(404).json({ error: `Node not found: ${nodeId}` });

      const range = req.query.get("range") ?? "30m";
      if (range === "15m" || range === "30m" || range === "1h") {
        const limit = range === "15m" ? 450 : range === "30m" ? 900 : 1800;
        return res.json({
          nodeId,
          range,
          resolution: "2s",
          points: ctx.store.getRecentHistory(nodeId, limit),
        });
      }

      const hours = range === "6h" ? 6 : range === "24h" ? 24 : 168;
      return res.json({
        nodeId,
        range,
        resolution: "1m",
        points: ctx.store.getRolledUpHistory(nodeId, hours),
      });
    });

    router.get("/api/plugins/monitor/events", (req, res) => {
      const limit = Math.min(200, Math.max(1, Number(req.query.get("limit") ?? 50)));
      res.json({ events: ctx.store.recentEvents(limit) });
    });
  },
};
