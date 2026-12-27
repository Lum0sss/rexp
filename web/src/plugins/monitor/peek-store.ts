// Tiny external store for the GPU hover peek. Cells write to it directly, so hovering never
// re-renders the page or the cards — only the single <GpuPeek> overlay subscribes.

export interface PeekTarget {
  nodeId: string;
  index: number;
  rect: { left: number; top: number; width: number; bottom: number };
}

type Listener = () => void;

let current: PeekTarget | null = null;
let hideTimer: number | undefined;
const listeners = new Set<Listener>();

function emit() {
  for (const fn of listeners) fn();
}

export const peekStore = {
  get(): PeekTarget | null {
    return current;
  },
  subscribe(fn: Listener): () => void {
    listeners.add(fn);
    return () => {
      listeners.delete(fn);
    };
  },
  show(target: PeekTarget) {
    if (hideTimer !== undefined) {
      window.clearTimeout(hideTimer);
      hideTimer = undefined;
    }
    current = target;
    emit();
  },
  /** Short grace delay lets the pointer slide to a neighbouring cell without a flicker. */
  hide(immediate = false) {
    if (hideTimer !== undefined) window.clearTimeout(hideTimer);
    hideTimer = undefined;
    if (immediate) {
      if (current !== null) {
        current = null;
        emit();
      }
      return;
    }
    hideTimer = window.setTimeout(() => {
      hideTimer = undefined;
      current = null;
      emit();
    }, 90);
  },
};
