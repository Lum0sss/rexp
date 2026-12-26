import React from "react";
import { cn } from "../../lib/utils";

export type PillTone = "neutral" | "ok" | "warn" | "crit" | "standby" | "accent";

const TONE: Record<PillTone, string> = {
  neutral: "bg-surface-2 text-ink-2 ring-line-strong",
  ok: "bg-ok/8 text-ok ring-ok/25",
  warn: "bg-warn/8 text-warn ring-warn/25",
  crit: "bg-crit/8 text-crit ring-crit/30",
  standby: "bg-surface-2 text-ink-3 ring-line",
  accent: "bg-accent/8 text-accent ring-accent/25",
};

interface PillProps {
  tone?: PillTone;
  icon?: React.ComponentType<{ className?: string }>;
  iconClassName?: string;
  mono?: boolean;
  title?: string;
  className?: string;
  children: React.ReactNode;
}

/** Status / metadata pill. Status tones always carry an icon so colour is never the only cue. */
export function Pill({ tone = "neutral", icon: Icon, iconClassName, mono, title, className, children }: PillProps) {
  return (
    <span
      title={title}
      className={cn(
        "inline-flex h-5 max-w-full shrink-0 items-center gap-1 rounded-md px-1.5 text-[10.5px] font-medium leading-none ring-1 ring-inset",
        mono && "font-mono",
        TONE[tone],
        className
      )}
    >
      {Icon && <Icon className={cn("size-3 shrink-0", iconClassName)} />}
      <span className="truncate">{children}</span>
    </span>
  );
}
