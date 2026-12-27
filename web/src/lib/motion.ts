import type { Transition } from "motion/react";

/**
 * Spring presets for *interaction moments only* — navigation pills, drawer, dialog, hover peek,
 * chart crosshair. Live telemetry (GPU water levels, meters) never uses Motion: it is plain DOM
 * with a one-shot CSS transform transition, so an idle dashboard costs ~0 GPU.
 */
export const spring = {
  /** Shared-element indicator pills (nav tabs, filters, drawer tabs). */
  pill: { type: "spring", stiffness: 520, damping: 40, mass: 0.7 },
  /** Slide-over detail sheet. */
  sheet: { type: "spring", stiffness: 380, damping: 36, mass: 0.85 },
  /** Centered dialog. */
  modal: { type: "spring", stiffness: 520, damping: 38, mass: 0.75 },
  /** Small enter / exit (chips, banners, icon swaps). */
  pop: { type: "spring", stiffness: 560, damping: 36, mass: 0.6 },
  /** Hover peek gliding from one GPU cell to the next. */
  peek: { type: "spring", stiffness: 700, damping: 50, mass: 0.6 },
  /** Chart crosshair gliding between samples. */
  crosshair: { type: "spring", stiffness: 900, damping: 60, mass: 0.5 },
} as const satisfies Record<string, Transition>;

/** Collapsible panels (height auto) — tween keeps text from wobbling. */
export const collapse: Transition = { duration: 0.22, ease: [0.2, 0.8, 0.2, 1] };

/** Tactile micro-press for buttons and chips. */
export const press = { scale: 0.97 } as const;
