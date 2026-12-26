// Configuration loader, deep-merge defaults, and atomic persistence.
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(HERE, "../..");

export function resolveConfigPath(explicitPath) {
  if (explicitPath) return resolve(explicitPath);
  if (process.env.GPU_HUB_CONFIG) return resolve(process.env.GPU_HUB_CONFIG);
  return resolve(ROOT_DIR, "config.json");
}

function deepMerge(base, override) {
  if (!override || typeof override !== "object" || Array.isArray(override)) return override ?? base;
  const out = { ...base };
  for (const [k, v] of Object.entries(override)) {
    if (v && typeof v === "object" && !Array.isArray(v) && base?.[k] && typeof base[k] === "object" && !Array.isArray(base[k])) {
      out[k] = deepMerge(base[k], v);
    } else {
      out[k] = v;
    }
  }
  return out;
}

export class ConfigManager {
  constructor(configPath) {
    this.path = resolveConfigPath(configPath);
    this.examplePath = resolve(ROOT_DIR, "config.example.json");
    this.config = null;
    this.load();
  }

  load() {
    const defaults = JSON.parse(readFileSync(this.examplePath, "utf8"));
    if (!existsSync(this.path)) {
      mkdirSync(dirname(this.path), { recursive: true });
      copyFileSync(this.examplePath, this.path);
    }
    const raw = JSON.parse(readFileSync(this.path, "utf8"));
    this.config = deepMerge(defaults, raw);
    return this.config;
  }

  get() {
    return this.config;
  }

  /**
   * Mutate and atomically persist config.json (used e.g. when adding/editing static LAN hosts).
   */
  update(mutator) {
    const next = structuredClone(this.config);
    mutator(next);
    mkdirSync(dirname(this.path), { recursive: true });
    const tmp = `${this.path}.tmp-${process.pid}-${Date.now()}`;
    writeFileSync(tmp, JSON.stringify(next, null, 2) + "\n", "utf8");
    renameSync(tmp, this.path);
    this.config = next;
    return this.config;
  }

  /**
   * Safe redacted view of config for UI diagnostics (never leaks secrets).
   */
  publicSummary() {
    const c = this.config;
    return {
      server: {
        host: c.server.host,
        port: c.server.port,
        trustProxy: c.server.trustProxy,
      },
      auth: {
        strategy: c.auth.strategy,
        forwardAuth: c.auth.strategy === "forward-auth" ? {
          userHeader: c.auth.forwardAuth.userHeader,
          groupsHeader: c.auth.forwardAuth.groupsHeader,
        } : undefined,
        oidc: c.auth.strategy === "oidc" ? {
          issuer: c.auth.oidc.issuer,
          clientId: c.auth.oidc.clientId,
          configured: Boolean(c.auth.oidc.issuer && c.auth.oidc.clientId),
        } : undefined,
      },
      storage: c.storage,
    };
  }
}
