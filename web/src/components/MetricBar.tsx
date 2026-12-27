import { memo } from "react";
import { cn } from "../lib/utils";

export type MetricTone = "auto" | "load" | "neutral";

interface MetricBarProps {
  percent: number;
  /**
   * `auto`  — neutral ink, turns amber ≥ 85 % and red ≥ 95 % (host CPU / memory / VRAM);
   * `load`  — compute-load hue (same colour as the GPU VRAM bar fill);
   * `neutral` — plain ink, never changes colour.
   */
  tone?: MetricTone;
  /** Threshold overrides for `auto`. */
  warnAt?: number;
  critAt?: number;
  className?: string;
  /** Accessible name, e.g. "GPU 0 算力". */
  label?: string;
  /** Muted rendering for frozen (paused / standby) readings. */
  muted?: boolean;
}

function fillClass(tone: MetricTone, pct: number, warnAt: number, critAt: number): string {
  if (tone === "load") return "bg-load";
  if (tone === "auto") {
    if (pct >= critAt) return "bg-crit";
    if (pct >= warnAt) return "bg-warn";
  }
  return "bg-ink-3";
}

/**
 * Lightweight meter. The fill is a full-width bar shifted with `translateX` and a one-shot
 * 300 ms CSS transition — a compositor-only transform, no Motion springs, no width animation.
 * Memoised on primitive props, so an unchanged reading means zero DOM writes.
 */
export const MetricBar = memo(function MetricBar({
  percent,
  tone = "auto",
  warnAt = 85,
  critAt = 95,
  className,
  label,
  muted = false,
}: MetricBarProps) {
  const pct = Math.max(0, Math.min(100, Number.isFinite(percent) ? percent : 0));
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(pct)}
      className={cn("relative h-1 w-full overflow-hidden rounded-full bg-surface-4", className)}
    >
      <div
        className={cn(
          "absolute inset-0 rounded-full transition-[transform,background-color] duration-300 ease-out",
          fillClass(tone, pct, warnAt, critAt),
          muted && "opacity-50"
        )}
        style={{ transform: `translateX(${pct - 100}%)` }}
      />
    </div>
  );
});
