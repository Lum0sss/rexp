import { memo } from "react";
import { cn } from "../../lib/utils";

export type DotTone = "ok" | "warn" | "crit" | "standby" | "off";

const TONE: Record<DotTone, string> = {
  ok: "bg-ok ring-ok/20",
  warn: "bg-warn ring-warn/20",
  crit: "bg-crit ring-crit/25",
  standby: "bg-standby/70 ring-transparent",
  off: "bg-ink-4 ring-transparent",
};

/**
 * Static status dot with a quiet halo ring. No pulse, no keyframes: the colour cross-fades once
 * when the state actually changes, and costs nothing while it stays the same.
 */
export const StatusDot = memo(function StatusDot({
  tone,
  size = "sm",
  className,
  title,
}: {
  tone: DotTone;
  size?: "xs" | "sm";
  className?: string;
  title?: string;
}) {
  return (
    <span
      aria-hidden={title ? undefined : true}
      title={title}
      className={cn(
        "inline-block shrink-0 rounded-full ring-[3px] transition-colors duration-300",
        size === "xs" ? "size-1.5 ring-2" : "size-2",
        TONE[tone],
        className
      )}
    />
  );
});
