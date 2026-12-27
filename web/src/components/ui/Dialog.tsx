import React, { useEffect, useRef, useState } from "react";
import * as RadixDialog from "@radix-ui/react-dialog";
import { AnimatePresence, motion } from "motion/react";
import { TriangleAlert, X } from "lucide-react";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import { Button } from "./Button";

export interface DialogProps {
  open: boolean;
  onClose: () => void;
  className?: string;
  /** `data-testid` on the dialog panel (`role="dialog"`). */
  testId?: string;
  /** Must contain a `<DialogTitle>`: Radix wires it to the panel's `aria-labelledby`. */
  children: React.ReactNode;
}

/**
 * Centered modal dialog on `@radix-ui/react-dialog`: focus trap + focus restore, `aria-hidden` on
 * the rest of the page, Escape / outside-press dismissal and body scroll lock come from Radix.
 * Motion only animates the open / close moment (spring scale/fade); the overlay is a solid
 * translucent colour — never a backdrop blur.
 *
 * Layout: the overlay itself is the scroll container (Radix "scrollable overlay"), the panel is
 * `my-auto` inside an `items-start` flex column, so a panel taller than the viewport starts at the
 * top and scrolls instead of being clipped above the fold.
 */
export function Dialog({ open, onClose, className, testId, children }: DialogProps) {
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);
  const overlayRef = useRef<HTMLDivElement>(null);

  return (
    <RadixDialog.Root
      open={open}
      onOpenChange={(next) => {
        if (!next) onCloseRef.current();
      }}
    >
      <AnimatePresence>
        {open && (
          <RadixDialog.Portal forceMount key="dialog-portal">
            <RadixDialog.Overlay forceMount asChild>
              <div
                ref={overlayRef}
                className="fixed inset-0 z-[60] flex items-start justify-center overflow-y-auto overscroll-contain px-3 py-4 sm:py-8"
              >
                <motion.div
                  aria-hidden="true"
                  className="pointer-events-none fixed inset-0"
                  style={{ backgroundColor: "var(--gh-overlay)" }}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.18 }}
                />
                <DialogPanel overlayRef={overlayRef} className={className} testId={testId}>
                  {children}
                </DialogPanel>
              </div>
            </RadixDialog.Overlay>
          </RadixDialog.Portal>
        )}
      </AnimatePresence>
    </RadixDialog.Root>
  );
}

function DialogPanel({
  overlayRef,
  className,
  testId,
  children,
}: {
  overlayRef: React.RefObject<HTMLDivElement | null>;
  className?: string;
  testId?: string;
  children: React.ReactNode;
}) {
  // Read during the first render — before Radix's focus scope moves focus into the panel. Radix's
  // own restore targets `<Dialog.Trigger>`, which these controlled dialogs do not use.
  const [returnFocus] = useState<HTMLElement | null>(() => {
    if (typeof document === "undefined") return null;
    const el = document.activeElement;
    return el instanceof HTMLElement && el !== document.body ? el : null;
  });

  return (
    <RadixDialog.Content
      forceMount
      asChild
      aria-modal="true"
      // No `<Dialog.Description>`: the title + body text carry the meaning.
      aria-describedby={undefined}
      data-testid={testId}
      onEscapeKeyDown={(e) => {
        // A dialog opened over the node drawer swallows Esc: the drawer listens on window keydown.
        e.stopPropagation();
      }}
      onPointerDownOutside={(e) => {
        const original = e.detail.originalEvent;
        const target = original.target instanceof Element ? original.target : null;
        // Toasts (z-70, above the overlay) stay usable: copying or undoing must not dismiss.
        if (target?.closest("[data-toast-viewport]")) {
          e.preventDefault();
          return;
        }
        // Dragging the overlay's own scrollbar is not a "click outside".
        const overlay = overlayRef.current;
        if (overlay && target === overlay && original.clientX >= overlay.getBoundingClientRect().left + overlay.clientWidth) {
          e.preventDefault();
        }
      }}
      onCloseAutoFocus={(e) => {
        e.preventDefault();
        // Focus already moved on (e.g. the user clicked elsewhere during the exit): leave it there.
        const active = document.activeElement;
        if (active && active !== document.body) return;
        if (returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
      }}
    >
      <motion.div
        className={cn(
          "relative my-auto w-full max-w-[640px] rounded-2xl border border-line-strong bg-surface p-5 shadow-pop outline-none",
          className
        )}
        initial={{ opacity: 0, y: 14, scale: 0.97 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={{ opacity: 0, y: 8, scale: 0.98, transition: { duration: 0.14 } }}
        transition={spring.modal}
      >
        {children}
      </motion.div>
    </RadixDialog.Content>
  );
}

/** The dialog heading (`<h3>`); Radix links it to the panel via `aria-labelledby`. */
export function DialogTitle({ className, children }: { className?: string; children: React.ReactNode }) {
  return (
    <RadixDialog.Title asChild>
      <h3 className={className}>{children}</h3>
    </RadixDialog.Title>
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
  const [typed, setTyped] = useState("");
  useEffect(() => {
    if (open) setTyped("");
  }, [open]);
  // Both sides trimmed: an instance name with a stray space must still be confirmable.
  const expected = requireText?.trim() ?? "";
  const ready = !busy && !confirmDisabled && (!expected || typed.trim() === expected);

  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} className="max-w-[460px]" testId="confirm-dialog">
      <div className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-crit/10 ring-1 ring-inset ring-crit/25">
          <TriangleAlert className="size-[18px] text-crit" />
        </span>
        <div className="min-w-0 flex-1">
          <DialogTitle className="text-[15px] font-semibold tracking-[-0.01em] text-ink">{title}</DialogTitle>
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
