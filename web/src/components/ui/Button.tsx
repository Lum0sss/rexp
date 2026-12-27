import React from "react";
import { motion, type HTMLMotionProps } from "motion/react";
import { press } from "../../lib/motion";
import { cn } from "../../lib/utils";

type Variant = "primary" | "secondary" | "ghost" | "danger" | "live";
type Size = "xs" | "sm" | "md" | "icon" | "icon-sm";

const VARIANT: Record<Variant, string> = {
  // Inverted ink button (Vercel / Linear): white on graphite, black on paper.
  primary: "bg-ink text-canvas hover:bg-ink/88 disabled:bg-surface-4 disabled:text-ink-4",
  secondary:
    "bg-surface text-ink-2 ring-1 ring-inset ring-line-strong hover:bg-surface-2 hover:text-ink hover:ring-line-bright disabled:text-ink-4",
  ghost: "text-ink-3 hover:bg-surface-3 hover:text-ink disabled:text-ink-4 disabled:hover:bg-transparent",
  danger: "bg-crit/10 text-crit ring-1 ring-inset ring-crit/30 hover:bg-crit/16 disabled:opacity-50",
  live: "bg-ok/10 text-ok ring-1 ring-inset ring-ok/30 hover:bg-ok/16",
};

const SIZE: Record<Size, string> = {
  xs: "h-6 gap-1 rounded-md px-2 text-[11px]",
  sm: "h-8 gap-1.5 rounded-lg px-2.5 text-xs",
  md: "h-9 gap-2 rounded-lg px-3.5 text-[13px]",
  icon: "size-8 rounded-lg",
  "icon-sm": "size-7 rounded-md",
};

export interface ButtonProps extends Omit<HTMLMotionProps<"button">, "children"> {
  variant?: Variant;
  size?: Size;
  icon?: React.ComponentType<{ className?: string }>;
  iconClassName?: string;
  children?: React.ReactNode;
}

/** Tactile button: micro-press on tap (interaction-only motion), hairline ring, token colours. */
export function Button({
  variant = "secondary",
  size = "sm",
  icon: Icon,
  iconClassName,
  className,
  children,
  type = "button",
  disabled,
  ...rest
}: ButtonProps) {
  return (
    <motion.button
      type={type}
      disabled={disabled}
      whileTap={disabled ? undefined : press}
      className={cn(
        "inline-flex shrink-0 select-none items-center justify-center whitespace-nowrap font-medium transition-colors duration-150",
        VARIANT[variant],
        SIZE[size],
        className
      )}
      {...rest}
    >
      {Icon && <Icon className={cn(size === "xs" ? "size-3" : "size-3.5", "shrink-0", iconClassName)} />}
      {children}
    </motion.button>
  );
}
