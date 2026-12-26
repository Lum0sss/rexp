// Local development auth plugin (no login required).
export const noneAuthPlugin = {
  id: "none",
  name: "No Auth (Local Dev)",
  version: "0.1.0",
  description: "本地开发免登录模式，默认授予管理员权限。",
  authenticate() {
    return {
      ok: true,
      user: {
        id: "local-admin",
        name: "Local Admin",
        email: "",
        groups: ["admin"],
        role: "admin",
        strategy: "none",
      },
    };
  },
};
