// Ref-counted <body> scroll lock for hand-rolled overlays (today: the node drawer).
// Each overlay saving / restoring `overflow` on its own breaks when they unmount together: React
// runs the drawer's cleanup before a nested overlay's, so the inner one "restores" the drawer's
// `hidden` and the page stays frozen. One counter, one saved value, restored by the last unlock.
// Modal dialogs (`components/ui/Dialog`, Radix) lock through react-remove-scroll instead — its
// `body[data-scroll-locked]` stylesheet is independent of this inline `overflow`, so a confirm
// dialog closing together with the drawer still releases both.

let locks = 0;
let savedOverflow = "";

/**
 * Locks page scrolling until the returned `unlock()` runs. `unlock` is idempotent: calling it
 * twice (StrictMode double cleanup, an early manual release) never releases another overlay's lock.
 */
export function lockBodyScroll(): () => void {
  if (typeof document === "undefined" || !document.body) return () => {};
  const body = document.body;
  if (locks === 0) {
    savedOverflow = body.style.overflow;
    body.style.overflow = "hidden";
  }
  locks += 1;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    locks = Math.max(0, locks - 1);
    if (locks === 0) body.style.overflow = savedOverflow;
  };
}

/** Number of overlays currently holding the lock (tests / diagnostics). */
export function bodyScrollLockCount(): number {
  return locks;
}
