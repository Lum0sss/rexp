import React from "react";
import { Check, Copy, RefreshCw, RotateCcw, TriangleAlert } from "lucide-react";
import { cn } from "../lib/utils";

export type ErrorBoundaryTier = "app" | "route" | "slot";

export interface ErrorBoundaryProps {
  /** Isolation tier: full-app shell, active route page, or compact plugin slot. */
  tier?: ErrorBoundaryTier;
  /** Human-readable scope name included in the fallback header and diagnostics. */
  scopeLabel?: string;
  /** Changing this key while in error state automatically resets the boundary (e.g. activeRoute). */
  resetKey?: string | number;
  /** Optional hook invoked when the user clicks retry / reset. */
  onReset?: () => void;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
  componentStack: string;
  copied: boolean;
}

function formatDiagnostics(
  tier: ErrorBoundaryTier,
  scopeLabel: string | undefined,
  error: Error,
  componentStack: string
): string {
  const lines = [
    `tier: ${tier}`,
    `scope: ${scopeLabel || "unknown"}`,
    `time: ${new Date().toISOString()}`,
    `url: ${typeof window !== "undefined" ? window.location.href : "n/a"}`,
    `error: ${error.name || "Error"}: ${error.message || String(error)}`,
  ];
  if (error.stack) {
    lines.push("", "stack:", error.stack.trim());
  }
  if (componentStack.trim()) {
    lines.push("", "componentStack:", componentStack.trim());
  }
  return lines.join("\n");
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fallback below */
  }
  if (typeof document === "undefined") return false;
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

/**
 * Three-tier React ErrorBoundary (app / route / slot).
 * Styled directly with theme CSS tokens so a crash in UI primitives never breaks the fallback.
 * Zero idle animations, no blur overlays, zero U+00B7 middle dots.
 */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  private copyTimer: number | null = null;
  private mounted = true;

  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { error: null, componentStack: "", copied: false };
  }

  componentDidMount(): void {
    this.mounted = true;
  }

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    const tier = this.props.tier ?? "route";
    const scope = this.props.scopeLabel ?? tier;
    this.setState({ componentStack: info.componentStack ?? "" });
    console.error(`[ErrorBoundary:${tier}:${scope}]`, error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.clearCopyTimer();
      this.setState({ error: null, componentStack: "", copied: false });
    }
  }

  componentWillUnmount(): void {
    this.mounted = false;
    this.clearCopyTimer();
  }

  private clearCopyTimer(): void {
    if (this.copyTimer !== null && typeof window !== "undefined") {
      window.clearTimeout(this.copyTimer);
      this.copyTimer = null;
    }
  }

  private handleReset = (): void => {
    this.clearCopyTimer();
    this.setState({ error: null, componentStack: "", copied: false });
    this.props.onReset?.();
  };

  private handleCopy = (): void => {
    const { error, componentStack } = this.state;
    if (!error) return;
    const tier = this.props.tier ?? "route";
    const payload = formatDiagnostics(tier, this.props.scopeLabel, error, componentStack);
    void copyText(payload).then((ok) => {
      if (!ok || !this.mounted) return;
      this.clearCopyTimer();
      this.setState({ copied: true });
      if (typeof window !== "undefined") {
        this.copyTimer = window.setTimeout(() => {
          this.copyTimer = null;
          if (!this.mounted) return;
          this.setState({ copied: false });
        }, 1600);
      }
    });
  };

  render(): React.ReactNode {
    const { error, copied } = this.state;
    if (!error) return this.props.children;

    const tier = this.props.tier ?? "route";
    const scope = this.props.scopeLabel;
    const message = error.message || "渲染过程中发生未捕获异常";

    if (tier === "slot") {
      return (
        <span
          role="alert"
          data-testid="slot-error-boundary"
          data-scope={scope || undefined}
          title={`${scope ? `${scope}: ` : ""}${message}`}
          className="inline-flex max-w-full items-center gap-1 rounded-md border border-crit/35 bg-crit/[0.06] px-1.5 py-0.5 text-[10.5px] text-crit"
        >
          <TriangleAlert className="size-3 shrink-0" aria-hidden="true" />
          <span className="truncate">组件异常</span>
          <button
            type="button"
            onClick={this.handleReset}
            title="重试渲染此插槽"
            className="shrink-0 rounded px-1 font-medium text-ink-2 transition-colors hover:bg-surface-3 hover:text-ink"
          >
            重试
          </button>
          <button
            type="button"
            onClick={this.handleCopy}
            title={copied ? "已复制诊断信息" : "复制诊断信息"}
            aria-label={copied ? "已复制诊断信息" : "复制诊断信息"}
            className="grid size-4 shrink-0 place-items-center rounded text-ink-3 transition-colors hover:bg-surface-3 hover:text-ink"
          >
            {copied ? <Check className="size-2.5 text-ok" /> : <Copy className="size-2.5" />}
          </button>
        </span>
      );
    }

    const isApp = tier === "app";
    return (
      <div
        role="alert"
        data-testid={isApp ? "app-error-boundary" : "route-error-boundary"}
        data-scope={scope || undefined}
        className={cn(
          "flex w-full items-center justify-center",
          isApp ? "min-h-dvh bg-canvas px-4 py-12 text-ink" : "py-8"
        )}
      >
        <section className="w-full max-w-[560px] rounded-xl border border-crit/30 bg-surface p-5 shadow-card">
          <div className="flex items-start gap-3">
            <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-crit/10 ring-1 ring-inset ring-crit/25">
              <TriangleAlert className="size-[18px] text-crit" aria-hidden="true" />
            </span>
            <div className="min-w-0 flex-1">
              <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
                {isApp ? "界面发生异常" : `${scope || "当前页面"}渲染异常`}
              </h2>
              <p className="mt-1 text-[12.5px] leading-relaxed text-ink-2">
                {isApp
                  ? "应用外壳遇到未捕获的渲染错误。可先尝试恢复，或复制诊断信息反馈排查。"
                  : "该页面模块发生未捕获错误，其余导航与监控状态不受影响。"}
              </p>
            </div>
          </div>

          <div className="mt-3.5 rounded-lg border border-line bg-surface-2 px-3 py-2 font-mono text-[11.5px] text-crit">
            <div className="break-words">{message}</div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={this.handleReset}
              data-testid="error-boundary-retry"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-ink px-3 text-[12.5px] font-medium text-canvas transition-colors hover:bg-ink/88"
            >
              <RotateCcw className="size-3.5" />
              重试恢复
            </button>
            {isApp && (
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line-strong bg-surface-2 px-3 text-[12.5px] font-medium text-ink transition-colors hover:bg-surface-3"
              >
                <RefreshCw className="size-3.5" />
                刷新页面
              </button>
            )}
            <button
              type="button"
              onClick={this.handleCopy}
              data-testid="error-boundary-copy"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line-strong bg-surface-2 px-3 text-[12.5px] font-medium text-ink-2 transition-colors hover:bg-surface-3 hover:text-ink"
            >
              {copied ? <Check className="size-3.5 text-ok" /> : <Copy className="size-3.5 text-ink-3" />}
              {copied ? "已复制诊断信息" : "复制诊断信息"}
            </button>
          </div>
        </section>
      </div>
    );
  }
}

export function AppErrorBoundary({ children, onReset }: { children: React.ReactNode; onReset?: () => void }) {
  return (
    <ErrorBoundary tier="app" scopeLabel="REXP Lab Hub" onReset={onReset}>
      {children}
    </ErrorBoundary>
  );
}

export function RouteErrorBoundary({
  resetKey,
  scopeLabel,
  onReset,
  children,
}: {
  resetKey: string | number;
  scopeLabel?: string;
  onReset?: () => void;
  children: React.ReactNode;
}) {
  return (
    <ErrorBoundary tier="route" resetKey={resetKey} scopeLabel={scopeLabel} onReset={onReset}>
      {children}
    </ErrorBoundary>
  );
}

export function SlotErrorBoundary({
  resetKey,
  scopeLabel,
  children,
}: {
  resetKey?: string | number;
  scopeLabel?: string;
  children: React.ReactNode;
}) {
  return (
    <ErrorBoundary tier="slot" resetKey={resetKey} scopeLabel={scopeLabel}>
      {children}
    </ErrorBoundary>
  );
}
