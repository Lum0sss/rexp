import { useCallback, useState } from "react";

export type ThemeMode = "dark" | "light";

const STORAGE_KEY = "gpu-hub-theme";
const THEME_COLOR: Record<ThemeMode, string> = { dark: "#09090b", light: "#fafafa" };

/** Current theme as applied on <html> (index.html sets it before first paint). */
export function readTheme(): ThemeMode {
  return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
}

/**
 * Apply + persist a theme. Colour transitions are suppressed for a single frame so the switch
 * is one instant repaint instead of hundreds of simultaneous 150 ms colour tweens.
 */
export function applyTheme(mode: ThemeMode): void {
  const root = document.documentElement;
  root.classList.add("gh-no-transitions");
  root.setAttribute("data-theme", mode);
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", THEME_COLOR[mode]);
  try {
    localStorage.setItem(STORAGE_KEY, mode);
  } catch {
    /* private mode — theme still applies for this session */
  }
  // Force a style flush with transitions disabled, then re-enable them.
  void window.getComputedStyle(root).color;
  window.requestAnimationFrame(() => root.classList.remove("gh-no-transitions"));
}

const themeListeners = new Set<() => void>();
let themeObserver: MutationObserver | null = null;

/**
 * Runs `cb` after every `data-theme` switch on <html> (one shared MutationObserver, attached only
 * while someone listens). For canvas charts, which cannot resolve `var(--gh-*)` by themselves.
 */
export function onThemeChange(cb: () => void): () => void {
  if (typeof document === "undefined" || typeof MutationObserver === "undefined") return () => {};
  themeListeners.add(cb);
  if (!themeObserver) {
    themeObserver = new MutationObserver(() => {
      for (const fn of [...themeListeners]) fn();
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
  return () => {
    themeListeners.delete(cb);
    if (themeListeners.size === 0 && themeObserver) {
      themeObserver.disconnect();
      themeObserver = null;
    }
  };
}

export function useTheme(): { theme: ThemeMode; toggle: () => void } {
  const [theme, setTheme] = useState<ThemeMode>(readTheme);
  const toggle = useCallback(() => {
    const next: ThemeMode = readTheme() === "dark" ? "light" : "dark";
    applyTheme(next);
    setTheme(next);
  }, []);
  return { theme, toggle };
}
