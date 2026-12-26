// Core HTTP server & application assembly.
import http from "node:http";
import { resolve } from "node:path";
import { ConfigManager, ROOT_DIR } from "../core/config.mjs";
import { EventBus } from "../core/event-bus.mjs";
import { PluginHost } from "../core/plugin-host.mjs";
import { SshRunner } from "../core/ssh-runner.mjs";
import { TelemetryStore } from "../core/store.mjs";
import { forwardAuthPlugin } from "../plugins/auth/forward-auth.mjs";
import { noneAuthPlugin } from "../plugins/auth/none.mjs";
import { oidcAuthPlugin } from "../plugins/auth/oidc.mjs";
import { linuxCpuCollector } from "../plugins/collectors/linux-cpu.mjs";
import { nvidiaSmiCollector } from "../plugins/collectors/nvidia-smi.mjs";
import { winCpuCollector } from "../plugins/collectors/win-cpu.mjs";
import { healthModulePlugin } from "../plugins/modules/health.mjs";
import { monitorModulePlugin } from "../plugins/modules/monitor.mjs";
import { nodesAdminModulePlugin } from "../plugins/modules/nodes-admin.mjs";
import { createMockProvider } from "../plugins/providers/mock.mjs";
import { createStaticSshProvider } from "../plugins/providers/static-ssh.mjs";
import { decorateResponse, Router, tryServeStatic } from "./router.mjs";
import { SseHub } from "./sse-hub.mjs";

export async function createApp({ configPath, configMutator } = {}) {
  const configManager = new ConfigManager(configPath);
  if (typeof configMutator === "function") {
    configMutator(configManager.get());
  }
  const config = configManager.get();

  const eventBus = new EventBus();
  const sshRunner = new SshRunner(config.ssh);
  const store = new TelemetryStore(config.storage, eventBus);
  const pluginHost = new PluginHost({ configManager, eventBus, store, sshRunner });

  // Register built-in Auth plugins
  pluginHost.registerAuth(noneAuthPlugin);
  pluginHost.registerAuth(forwardAuthPlugin);
  pluginHost.registerAuth(oidcAuthPlugin);

  // Register built-in Provider plugins
  pluginHost.registerProvider(createStaticSshProvider(), config.plugins.providers?.["static-ssh"]?.enabled !== false);
  pluginHost.registerProvider(createMockProvider(), Boolean(config.plugins.providers?.mock?.enabled));

  // Register built-in Collector plugins
  pluginHost.registerCollector(nvidiaSmiCollector, config.plugins.collectors?.["nvidia-smi"]?.enabled !== false);
  pluginHost.registerCollector(linuxCpuCollector, config.plugins.collectors?.["linux-cpu"]?.enabled !== false);
  pluginHost.registerCollector(winCpuCollector, config.plugins.collectors?.["win-cpu"]?.enabled !== false);

  // Register built-in Feature Module plugins
  pluginHost.registerModule(monitorModulePlugin, config.plugins.modules?.monitor?.enabled !== false);
  pluginHost.registerModule(healthModulePlugin, config.plugins.modules?.health?.enabled !== false);
  pluginHost.registerModule(nodesAdminModulePlugin, config.plugins.modules?.["nodes-admin"]?.enabled !== false);

  await pluginHost.startAll();

  const sseHub = new SseHub({ eventBus, store, pluginHost });
  const router = new Router();

  // Core platform endpoints
  router.get("/api/me", (req, res) => {
    res.json({ user: req.user, authStrategy: configManager.get().auth.strategy });
  });

  router.get("/api/plugins", (_req, res) => {
    res.json(pluginHost.getPluginStatuses());
  });

  router.get("/api/config/public", (_req, res) => {
    res.json(configManager.publicSummary());
  });

  router.get("/api/stream", (req, res) => {
    sseHub.handleRequest(req, res);
  });

  // Mount feature module routes
  pluginHost.mountModuleRoutes(router);

  const staticRoot = config.server.staticDir ? resolve(ROOT_DIR, config.server.staticDir) : "";

  const server = http.createServer(async (req, res) => {
    decorateResponse(res);
    const corsOrigin = configManager.get().server.corsOrigin;
    if (corsOrigin) {
      res.setHeader("Access-Control-Allow-Origin", corsOrigin);
      res.setHeader("Access-Control-Allow-Credentials", "true");
      res.setHeader("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type,Authorization");
      if (req.method === "OPTIONS") {
        res.writeHead(204);
        return res.end();
      }
    }

    const url = new URL(req.url ?? "/", `http://${req.headers.host ?? "localhost"}`);

    // Unauthenticated liveness probe for Nginx / systemd
    if (url.pathname === "/api/healthz") {
      return res.json({
        ok: true,
        uptimeSec: Math.round(process.uptime()),
        nodes: store.nodes.size,
        sseClients: sseHub.clientCount,
      });
    }

    if (url.pathname.startsWith("/api/")) {
      const auth = pluginHost.authenticate(req);
      if (!auth.ok) {
        return res.status(auth.status ?? 401).json({ error: auth.error ?? "Unauthorized" });
      }
      req.user = auth.user;

      try {
        const handled = await router.dispatch(req, res, url);
        if (!handled && !res.writableEnded) {
          res.status(404).json({ error: `Not found: ${req.method} ${url.pathname}` });
        }
      } catch (err) {
        if (!res.writableEnded) {
          res.status(err.statusCode ?? 500).json({ error: err.message ?? "Internal server error" });
        }
      }
      return;
    }

    if (!tryServeStatic(req, res, staticRoot, url.pathname)) {
      res.status(404).json({
        error: "WebUI static bundle not built yet. Run `npm run build` in gpu-hub/ or use `npm run dev:web`.",
      });
    }
  });

  async function listen(port = config.server.port, host = config.server.host) {
    await new Promise((resolveListen, rejectListen) => {
      server.once("error", rejectListen);
      server.listen(port, host, () => {
        server.off("error", rejectListen);
        resolveListen();
      });
    });
    const addr = server.address();
    return typeof addr === "object" && addr ? addr : { address: host, port };
  }

  async function close() {
    sseHub.close();
    await new Promise((r) => server.close(r));
    await pluginHost.stopAll();
  }

  return { server, configManager, eventBus, sshRunner, store, pluginHost, sseHub, listen, close };
}
