// Canonical domain models, capability contracts, and plugin descriptors.
// Every provider (LAN static-ssh, AutoDL, SCNet, MornAI, ...) maps into these shapes
// so upper modules (monitor, health, market, billing, grab, actions) stay provider-agnostic.

export const DEFAULT_CAPABILITIES = Object.freeze({
  listInstances: false,
  telemetryGpu: false,
  telemetryCpu: false,
  healthCheck: false,
  market: false,
  billing: false,
  create: false,
  power: false,
  release: false,
  nonGpu: false,
});

export function normalizeCapabilities(partial = {}) {
  return { ...DEFAULT_CAPABILITIES, ...partial };
}

/**
 * Normalize a NodeDescriptor registered by any ProviderPlugin.
 */
export function normalizeNode(raw) {
  if (!raw?.id || !raw?.provider) {
    throw new Error("Node descriptor requires id and provider");
  }
  return {
    id: String(raw.id),
    provider: String(raw.provider),
    name: String(raw.name ?? raw.id),
    group: String(raw.group ?? raw.provider),
    region: raw.region ?? "",
    status: raw.status ?? "running", // running | starting | stopped | offline | unknown
    os: raw.os ?? "linux",           // linux | windows
    accelerator: raw.accelerator ?? "nvidia", // nvidia | dcu | rocm | none
    noGpu: Boolean(raw.noGpu || raw.accelerator === "none"),
    protected: Boolean(raw.protected),
    ssh: raw.ssh ?? null,            // { alias?, host?, port?, user?, keyFile?, jumpHost?, commandHint? }
    gpuFilter: raw.gpuFilter ?? null,// optional regex string to filter GPUs by model name
    pricing: raw.pricing ?? { amount: 0, unit: "free", currency: "CNY" },
    tags: Array.isArray(raw.tags) ? raw.tags.map(String) : [],
    capabilities: normalizeCapabilities(raw.capabilities),
    meta: raw.meta ?? {},
  };
}

/**
 * Strip any secret-like fields before exposing node info over HTTP/SSE.
 */
export function sanitizeNodeForClient(node) {
  const ssh = node.ssh
    ? {
        local: node.ssh.local ? true : undefined,
        alias: node.ssh.alias ?? undefined,
        host: node.ssh.host ?? undefined,
        port: node.ssh.port ?? undefined,
        user: node.ssh.user ?? undefined,
        jumpHost: node.ssh.jumpHost ?? undefined,
        commandHint:
          node.ssh.commandHint ??
          (node.ssh.local
            ? "local"
            : node.ssh.alias
              ? `ssh ${node.ssh.alias}`
              : node.ssh.host
                ? `ssh ${node.ssh.user ? `${node.ssh.user}@` : ""}${node.ssh.host}${node.ssh.port && node.ssh.port !== 22 ? ` -p ${node.ssh.port}` : ""}`
                : undefined),
      }
    : null;

  return {
    id: node.id,
    provider: node.provider,
    name: node.name,
    group: node.group,
    region: node.region,
    status: node.status,
    os: node.os,
    accelerator: node.accelerator,
    noGpu: node.noGpu,
    protected: node.protected,
    ssh,
    gpuFilter: node.gpuFilter,
    pricing: node.pricing,
    tags: node.tags,
    capabilities: node.capabilities,
    meta: node.meta,
  };
}

export function numOrNull(v) {
  if (v === null || v === undefined) return null;
  const s = String(v).trim();
  if (!s || /^\[.*\]$/.test(s) || /^n\/a$/i.test(s) || s === "-") return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}
