// Forward-Auth plugin for intranet OAuth2 Proxy / Authelia / Authentik / Nginx auth_request.
// Trusts identity headers injected by the bwh reverse proxy.
export const forwardAuthPlugin = {
  id: "forward-auth",
  name: "Intranet OAuth Forward-Auth",
  version: "0.1.0",
  description: "信任反代（Nginx auth_request / OAuth2 Proxy / Authelia / Authentik）透传的内网 OAuth 身份头。",
  authenticate(req, ctx) {
    const cfg = ctx.getPluginConfig()?.forwardAuth ?? {};
    const userHeader = (cfg.userHeader ?? "x-auth-request-user").toLowerCase();
    const fallbackHeader = (cfg.fallbackUserHeader ?? "x-forwarded-user").toLowerCase();
    const emailHeader = (cfg.emailHeader ?? "x-auth-request-email").toLowerCase();
    const groupsHeader = (cfg.groupsHeader ?? "x-auth-request-groups").toLowerCase();
    const adminGroups = new Set((cfg.adminGroups ?? ["admin"]).map((g) => String(g).toLowerCase()));

    const rawUser = req.headers[userHeader] || req.headers[fallbackHeader];
    const userStr = Array.isArray(rawUser) ? rawUser[0] : rawUser;
    if (!userStr || !String(userStr).trim()) {
      return {
        ok: false,
        status: 401,
        error: "Missing intranet OAuth identity header",
      };
    }

    const emailRaw = req.headers[emailHeader];
    const email = Array.isArray(emailRaw) ? emailRaw[0] : (emailRaw ?? "");
    const groupsRaw = req.headers[groupsHeader];
    const groups = String(Array.isArray(groupsRaw) ? groupsRaw.join(",") : (groupsRaw ?? ""))
      .split(/[,;\s]+/)
      .map((s) => s.trim())
      .filter(Boolean);

    const isAdmin =
      adminGroups.size === 0 ||
      groups.some((g) => adminGroups.has(g.toLowerCase()));

    return {
      ok: true,
      user: {
        id: String(userStr).trim(),
        name: String(userStr).trim(),
        email: String(email).trim(),
        groups,
        role: isAdmin ? "admin" : "viewer",
        strategy: "forward-auth",
      },
    };
  },
};
