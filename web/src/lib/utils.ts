import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Compose Tailwind class names: conditional (clsx) + conflict-aware merge (tailwind-merge). */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/**
 * Copy text to the clipboard. Falls back to a hidden textarea for plain-HTTP intranet
 * deployments where `navigator.clipboard` is unavailable. Never rejects.
 */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to legacy path
  }
  try {
    const prev = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    // Inside an open modal dialog the textarea must live in it: the dialog's focus trap would
    // pull focus (and the selection) straight back out of a <body>-level textarea.
    const host = prev?.closest('[role="dialog"]') ?? document.body;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.setAttribute("aria-hidden", "true");
    ta.tabIndex = -1;
    ta.style.position = "fixed";
    ta.style.top = "0";
    ta.style.left = "0";
    ta.style.opacity = "0";
    ta.style.pointerEvents = "none";
    host.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    host.removeChild(ta);
    prev?.focus({ preventScroll: true });
    return ok;
  } catch {
    return false;
  }
}
