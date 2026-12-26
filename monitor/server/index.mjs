// GPU-Hub server entrypoint.
import { createApp } from "./http/server.mjs";

const app = await createApp();
const cfg = app.configManager.get();
const host = process.env.GPU_HUB_HOST || cfg.server.host;
const port = Number(process.env.GPU_HUB_PORT || cfg.server.port);

const addr = await app.listen(port, host);
const statuses = app.pluginHost.getPluginStatuses();
const runningProviders = statuses.providers.filter((p) => p.status === "running").map((p) => p.id).join(", ");
const runningModules = statuses.modules.filter((p) => p.status === "running").map((p) => p.id).join(", ");

console.log(`[gpu-hub] listening on http://${addr.address}:${addr.port}`);
console.log(`[gpu-hub] auth=${cfg.auth.strategy} | ssh=${app.sshRunner.binary} | providers=[${runningProviders}] | modules=[${runningModules}]`);
console.log(`[gpu-hub] config=${app.configManager.path}`);

let shuttingDown = false;
async function shutdown(sig) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log(`\n[gpu-hub] received ${sig}, shutting down...`);
  await app.close();
  process.exit(0);
}

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => shutdown(sig));
}
