/* ---------------- start ---------------- */
applyTheme(store.get('rexp_theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
if (S.token) boot(); else renderLogin();
