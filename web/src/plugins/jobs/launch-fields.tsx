import React from "react";
import { CircleAlert } from "lucide-react";
import { cn } from "../../lib/utils";

// Shared form primitives of the Jobs launch panel and its container section: one look for every
// field, input, command box and on/off option (one-shot colour / transform transitions only).

export function Field({
  label,
  hint,
  error,
  children,
}: {
  label: string;
  hint?: string;
  error?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 flex items-baseline justify-between gap-2">
        <span className="shrink-0 text-[11.5px] font-medium text-ink-2">{label}</span>
        {hint && <span className="min-w-0 truncate text-[10.5px] text-ink-4">{hint}</span>}
      </span>
      {children}
      {error && (
        <span className="mt-1 flex items-start gap-1 text-[11px] text-crit">
          <CircleAlert className="mt-px size-3 shrink-0" />
          <span className="min-w-0 break-words">{error}</span>
        </span>
      )}
    </label>
  );
}

export function TextInput({
  value,
  onChange,
  placeholder,
  mono,
  invalid,
  ariaLabel,
  inputMode,
  testId,
  className,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  mono?: boolean;
  invalid?: boolean;
  ariaLabel?: string;
  inputMode?: "numeric" | "decimal" | "text";
  testId?: string;
  className?: string;
}) {
  return (
    <input
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      spellCheck={false}
      autoComplete="off"
      aria-label={ariaLabel}
      aria-invalid={invalid || undefined}
      inputMode={inputMode}
      data-testid={testId}
      className={cn(
        "h-8 w-full min-w-0 rounded-lg border bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 focus:border-accent/60",
        mono && "font-mono text-[12px]",
        invalid ? "border-crit/50" : "border-line-strong",
        className
      )}
    />
  );
}

export function CommandArea({
  value,
  onChange,
  invalid,
  rows = 3,
  ariaLabel,
  placeholder,
  testId,
}: {
  value: string;
  onChange: (v: string) => void;
  invalid?: boolean;
  rows?: number;
  ariaLabel?: string;
  placeholder?: string;
  testId?: string;
}) {
  return (
    <textarea
      value={value}
      onChange={(e) => onChange(e.target.value)}
      rows={rows}
      spellCheck={false}
      aria-label={ariaLabel}
      aria-invalid={invalid || undefined}
      placeholder={placeholder}
      data-testid={testId}
      className={cn(
        "w-full resize-y rounded-lg border bg-surface px-2.5 py-2 font-mono text-[12px] leading-relaxed text-ink outline-none transition-colors placeholder:text-ink-4 focus:border-accent/60",
        invalid ? "border-crit/50" : "border-line-strong"
      )}
    />
  );
}

/** One named on/off option of the launch form: icon, title + what it does, switch (one-shot transitions only). */
export function ToggleRow({
  on,
  onToggle,
  icon: Icon,
  title,
  subtitle,
  testId,
}: {
  on: boolean;
  onToggle: () => void;
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  subtitle: React.ReactNode;
  testId?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      onClick={onToggle}
      data-testid={testId}
      className={cn(
        "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left ring-1 ring-inset transition-colors",
        on ? "bg-accent/[0.06] ring-accent/30" : "ring-line hover:ring-line-strong"
      )}
    >
      <Icon className={cn("size-3.5 shrink-0", on ? "text-accent" : "text-ink-4")} />
      <span className="min-w-0 flex-1">
        <span className="block text-[12px] font-medium text-ink-2">{title}</span>
        <span className="block text-[10.5px] text-ink-4">{subtitle}</span>
      </span>
      <span
        aria-hidden="true"
        className={cn("relative h-4 w-7 shrink-0 rounded-full transition-colors", on ? "bg-accent" : "bg-surface-4")}
      >
        <span
          className={cn("absolute top-0.5 size-3 rounded-full bg-white shadow-card transition-transform duration-150", on ? "translate-x-3.5" : "translate-x-0.5")}
        />
      </span>
    </button>
  );
}
