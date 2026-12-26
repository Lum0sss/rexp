import { useEffect, useState } from "react";
import { Check, Copy } from "lucide-react";
import { cn, copyText } from "../../lib/utils";
import { Button } from "./Button";

/** Copy-to-clipboard button with a one-shot "已复制" confirmation. */
export function CopyButton({
  value,
  label = "复制",
  size = "xs",
  variant = "secondary",
  className,
  title,
}: {
  value: string;
  label?: string | null;
  size?: "xs" | "sm" | "icon-sm";
  variant?: "secondary" | "ghost";
  className?: string;
  title?: string;
}) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(t);
  }, [copied]);
  return (
    <Button
      size={size}
      variant={variant}
      icon={copied ? Check : Copy}
      iconClassName={copied ? "text-ok" : undefined}
      className={className}
      title={title ?? `复制：${value}`}
      aria-label={label ? undefined : "复制"}
      onClick={async (e) => {
        e.stopPropagation();
        if (await copyText(value)) setCopied(true);
      }}
    >
      {label === null ? null : copied ? "已复制" : label}
    </Button>
  );
}

/** A command line people copy all day: monospace, truncates, copy button attached. */
export function CopyField({
  value,
  label,
  className,
  copyLabel = "复制",
  codeClassName = "truncate",
}: {
  value: string;
  label?: string;
  className?: string;
  copyLabel?: string;
  /** Overflow behaviour of the code box (default `truncate`; e.g. `break-all sm:truncate` wraps on phones). */
  codeClassName?: string;
}) {
  return (
    <div className={cn("flex min-w-0 items-center gap-2", className)}>
      {label && <span className="shrink-0 text-[11px] text-ink-3">{label}</span>}
      <code
        className={cn("min-w-0 flex-1 rounded-md bg-surface-2 px-2 py-1 font-mono text-[11px] text-ink-2 ring-1 ring-inset ring-line", codeClassName)}
        title={value}
      >
        {value}
      </code>
      <CopyButton value={value} label={copyLabel} />
    </div>
  );
}
