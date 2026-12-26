// Direct OIDC / OAuth2 plugin scaffold for future native intranet IdP integration.
// For bwh Nginx + OAuth2 Proxy / Authelia deployments, prefer "forward-auth".
export const oidcAuthPlugin = {
  id: "oidc",
  name: "Intranet OIDC (Native)",
  version: "0.1.0",
  description: "预留原生 OIDC / OAuth2 直连接口（当前推荐内网反代使用 forward-auth，后续接入原生 OIDC 会话校验）。",
  start(ctx) {
    const cfg = ctx.getPluginConfig()?.oidc ?? {};
    if (!cfg.issuer || !cfg.clientId) {
      ctx.setDegraded("OIDC issuer/clientId 未配置");
    }
  },
  authenticate(req, ctx) {
    const cfg = ctx.getPluginConfig()?.oidc ?? {};
    if (!cfg.issuer || !cfg.clientId) {
      return { ok: false, status: 503, error: "OIDC plugin not configured (set auth.oidc.issuer & clientId)" };
    }
    const auth = req.headers.authorization ?? "";
    if (!auth.startsWith("Bearer ")) {
      return { ok: false, status: 401, error: "OIDC Bearer token required" };
    }
    // Extension hook: verify JWT against JWKS from `${cfg.issuer}/.well-known/openid-configuration`
    return { ok: false, status: 501, error: "Native OIDC JWKS verification hook ready to wire to internal IdP" };
  },
};
