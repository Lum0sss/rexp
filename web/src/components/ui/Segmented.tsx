import React, { memo } from "react";
import { motion } from "motion/react";
import { press, spring } from "../../lib/motion";
import { cn } from "../../lib/utils";

export interface SegmentedOption<T extends string> {
  value: T;
  label: React.ReactNode;
  icon?: React.ComponentType<{ className?: string }>;
  /** Optional leading mark (e.g. a legend swatch) rendered before the label. */
  mark?: React.ReactNode;
  /** Optional count shown after the label (tabular, muted). */
  count?: number | null;
  title?: string;
  /** Hide the text label below `sm` and keep only the icon (label stays as aria-label). */
  iconOnlyOnMobile?: boolean;
}

interface SegmentedProps<T extends string> {
  /** Unique id — namespaces the shared-element `layoutId` of the gliding pill. */
  id: string;
  value: T;
  onChange: (value: T) => void;
  options: ReadonlyArray<SegmentedOption<T>>;
  ariaLabel: string;
  size?: "sm" | "md";
  /**
   * Stretch segments to fill the container width (forms). `"mobile"` stretches only below `sm`
   * with tighter padding, so a 4-option filter fits a 390 px phone without clipping the last item.
   */
  stretch?: boolean | "mobile";
  className?: string;
}

/**
 * Segmented control with a spring-driven shared-element pill (`layoutId`). The spring only runs
 * when the user picks another option. Memoised: pass stable `options` (useMemo) so live SSE ticks
 * never re-render — and never re-measure — the control.
 */
function SegmentedInner<T extends string>({
  id,
  value,
  onChange,
  options,
  ariaLabel,
  size = "sm",
  stretch = false,
  className,
}: SegmentedProps<T>) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        "relative items-center gap-0.5 rounded-lg border border-line bg-surface-2 p-[3px]",
        stretch === "mobile" ? "flex w-full sm:inline-flex sm:w-auto" : stretch ? "flex w-full" : "inline-flex",
        className
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        const Icon = opt.icon;
        const labelText = typeof opt.label === "string" ? opt.label : undefined;
        const mobileFill = stretch === "mobile";
        return (
          <motion.button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            aria-label={opt.iconOnlyOnMobile ? labelText : undefined}
            title={opt.title}
            onClick={() => onChange(opt.value)}
            whileTap={press}
            className={cn(
              "relative inline-flex min-w-0 select-none items-center justify-center gap-1.5 whitespace-nowrap rounded-md font-medium transition-colors duration-150",
              size === "sm" ? "h-7 px-2.5 text-[12px]" : "h-8 px-3 text-[12.5px]",
              mobileFill && "flex-1 px-1.5 sm:flex-none sm:px-2.5",
              // Full-width forms on a phone: trim side padding so 3 icon + label segments fit 390 px untruncated.
              stretch === true && "flex-1 max-sm:px-2",
              active ? "text-ink" : "text-ink-3 hover:text-ink-2"
            )}
          >
            {active && (
              <motion.span
                layoutId={`${id}-pill`}
                transition={spring.pill}
                className="absolute inset-0 rounded-md bg-raised shadow-card ring-1 ring-line-strong"
              />
            )}
            <span className={cn("relative z-10 inline-flex min-w-0 items-center", mobileFill ? "gap-1 sm:gap-1.5" : stretch ? "gap-1.5 max-sm:gap-1" : "gap-1.5")}>
              {opt.mark}
              {Icon && <Icon className={cn("size-3.5 shrink-0", active ? "text-ink-2" : "text-ink-4")} />}
              <span className={cn("truncate", opt.iconOnlyOnMobile && "sr-only sm:not-sr-only")}>{opt.label}</span>
              {opt.count !== null && opt.count !== undefined && (
                <span className={cn("text-[11px] tabular-nums", active ? "text-ink-3" : "text-ink-4")}>{opt.count}</span>
              )}
            </span>
          </motion.button>
        );
      })}
    </div>
  );
}

// `memo` erases the generic parameter; re-assert the generic call signature for callers.
export const Segmented = memo(SegmentedInner) as unknown as typeof SegmentedInner;
