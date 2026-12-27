import { useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "motion/react";
import { CircleCheck, Info, TriangleAlert, Undo2, X } from "lucide-react";
import { spring } from "../../lib/motion";
import { Button } from "./Button";

// App-wide light feedback: "已应用" with an 撤销 action. A tiny external store so any page, drawer or dialog
// can push a toast without prop drilling; the single <ToastViewport/> lives in the shell.

export interface ToastItem {
  id: number;
  tone: "ok" | "crit" | "info";
  text: string;
  /** When the change takes effect, or why it failed — one short line. */
  detail?: string;
  action?: { label: string; run: () => void };
}

type Listener = () => void;
let items: ToastItem[] = [];
let seq = 0;
const listeners = new Set<Listener>();
const timers = new Map<number, number>();

function emit() {
  for (const fn of listeners) fn();
}

export const toast = {
  push(t: Omit<ToastItem, "id">): number {
    seq += 1;
    const id = seq;
    items = [...items.slice(-2), { ...t, id }];
    emit();
    const ttl = t.tone === "crit" ? 9000 : t.action ? 8000 : 5000;
    timers.set(id, window.setTimeout(() => toast.dismiss(id), ttl));
    return id;
  },
  dismiss(id: number) {
    const timer = timers.get(id);
    if (timer !== undefined) window.clearTimeout(timer);
    timers.delete(id);
    if (!items.some((t) => t.id === id)) return;
    items = items.filter((t) => t.id !== id);
    emit();
  },
  subscribe(fn: Listener) {
    listeners.add(fn);
    return () => {
      listeners.delete(fn);
    };
  },
  get(): ToastItem[] {
    return items;
  },
};

const ICON = { ok: CircleCheck, crit: TriangleAlert, info: Info } as const;
const ICON_TONE = { ok: "text-ok", crit: "text-crit", info: "text-ink-3" } as const;

/** Solid surface, no blur; portaled above drawers (z-70) so feedback is never trapped. */
export function ToastViewport() {
  const list = useSyncExternalStore(toast.subscribe, toast.get, toast.get);
  return createPortal(
    <div data-toast-viewport="" className="pointer-events-none fixed inset-x-0 bottom-4 z-[70] flex flex-col items-center gap-2 px-3">
      <AnimatePresence initial={false}>
        {list.map((t) => {
          const Icon = ICON[t.tone];
          return (
            <motion.div
              key={t.id}
              layout="position"
              initial={{ opacity: 0, y: 16, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.96 }}
              transition={spring.pop}
              role={t.tone === "crit" ? "alert" : "status"}
              className="pointer-events-auto flex w-full max-w-md items-start gap-2.5 rounded-xl border border-line-strong bg-raised px-3.5 py-2.5 text-[12.5px] text-ink shadow-pop"
            >
              <Icon className={`mt-px size-4 shrink-0 ${ICON_TONE[t.tone]}`} />
              <div className="min-w-0 flex-1">
                <div className="break-words">{t.text}</div>
                {t.detail && <div className="mt-0.5 break-words text-[11.5px] text-ink-3">{t.detail}</div>}
              </div>
              {t.action && (
                <Button
                  size="xs"
                  variant="secondary"
                  icon={Undo2}
                  onClick={() => {
                    t.action?.run();
                    toast.dismiss(t.id);
                  }}
                >
                  {t.action.label}
                </Button>
              )}
              <button
                type="button"
                onClick={() => toast.dismiss(t.id)}
                aria-label="关闭提示"
                className="grid size-6 shrink-0 place-items-center rounded-md text-ink-3 hover:bg-surface-3 hover:text-ink"
              >
                <X className="size-3.5" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>,
    document.body
  );
}
