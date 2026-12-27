import React, { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "motion/react";
import { TriangleAlert, X } from "lucide-react";
import { lockBodyScroll } from "../../lib/body-scroll-lock";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import { Button } from "./Button";

/**
 * Centered dialog — spring scale/fade on open (an interaction moment), solid translucent overlay
 * (no backdrop blur). Portaled to <body> so no transformed ancestor can trap it.
 */
export function Dialog({
  open,
  onClose,
  labelledBy,
  className,
  children,
}: {
  open: boolean;
  onClose: () => void;
  labelledBy: string;
  className?: string;
  children: React.ReactNode;
}) {
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!open) return;
    // Ref-counted: a ConfirmDialog nested in the node drawer may unmount together with it.
    const unlockScroll = lockBodyScroll();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onCloseRef.current();
      }
    };
    // Capture phase: a dialog opened over the node drawer must swallow Esc before the drawer does.
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      unlockScroll();
    };
  }, [open]);

  return createPortal(
    <AnimatePresence>
      {open && (
        <motion.div key="dialog-root" className="fixed inset-0 z-[60]">
          <motion.div
            className="absolute inset-0"
            style={{ backgroundColor: "var(--gh-overlay)" }}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            aria-hidden="true"
          />
          <div
            className="absolute inset-0 flex items-start justify-center overflow-y-auto overscroll-contain px-3 py-6 sm:items-center sm:py-10"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) onClose();
            }}
          >
            <motion.div
              role="dialog"
              aria-modal="true"
              aria-labelledby={labelledBy}
              className={cn(
                "relative w-full max-w-[640px] rounded-2xl border border-line-strong bg-surface p-5 shadow-pop",
                className
              )}
              initial={{ opacity: 0, y: 14, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.98, transition: { duration: 0.14 } }}
              transition={spring.modal}
            >
              {children}
            </motion.div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>,
    document.body
  );
}

export interface ConfirmDialogProps {
  open: boolean;
  title: React.ReactNode;
  /** What exactly will happen — consequences in plain words. */
  consequence: React.ReactNode;
  confirmLabel: string;
  /** Typed confirmation for irreversible actions (e.g. the instance name). Compared trimmed. */
  requireText?: string;
  /** The action no longer applies (e.g. the job ended meanwhile): keep the dialog, block the button. */
  confirmDisabled?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onClose: () => void;
}

/**
 * Explicit second confirmation for irreversible / high-risk actions (cancel a running job,
 * release a cloud instance). Never used for reversible changes — those apply at once with undo.
 */
export function ConfirmDialog({
  open,
  title,
  consequence,
  confirmLabel,
  requireText,
  confirmDisabled = false,
  busy = false,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  const titleId = useId();
  const [typed, setTyped] = useState("");
  useEffect(() => {
    if (open) setTyped("");
  }, [open]);
  // Both sides trimmed: an instance name with a stray space must still be confirmable.
  const expected = requireText?.trim() ?? "";
  const ready = !busy && !confirmDisabled && (!expected || typed.trim() === expected);

  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} labelledBy={titleId} className="max-w-[460px]">
      <div className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-crit/10 ring-1 ring-inset ring-crit/25">
          <TriangleAlert className="size-[18px] text-crit" />
        </span>
        <div className="min-w-0 flex-1">
          <h3 id={titleId} className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
            {title}
          </h3>
          <div className="mt-1.5 text-[12.5px] leading-relaxed text-ink-2">{consequence}</div>
        </div>
        <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} disabled={busy} aria-label="关闭（Esc）" />
      </div>

      {expected && !confirmDisabled && (
        <label className="mt-4 block">
          <span className="mb-1 block text-[11.5px] text-ink-3">
            输入{" "}
            <code className="break-all rounded bg-surface-2 px-1 py-px font-mono text-[11px] text-ink ring-1 ring-inset ring-line">
              {expected}
            </code>{" "}
            以确认
          </span>
          <input
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
            autoFocus
            spellCheck={false}
            autoComplete="off"
            className="h-9 w-full rounded-lg border border-line-strong bg-surface px-2.5 font-mono text-[12.5px] text-ink outline-none transition-colors focus:border-crit/60"
          />
        </label>
      )}

      <div className="mt-5 flex flex-wrap items-center justify-end gap-2">
        <span className="mr-auto text-[11.5px] text-ink-3">此操作不可撤销</span>
        <Button variant="ghost" size="md" onClick={onClose} disabled={busy}>
          保留
        </Button>
        <Button variant="danger" size="md" onClick={onConfirm} disabled={!ready} autoFocus={!expected && !confirmDisabled}>
          {busy ? "处理中…" : confirmLabel}
        </Button>
      </div>
    </Dialog>
  );
}
