import { useEffect, useState } from "react";

/** True while the tab is visible; flips on `visibilitychange` (no polling). */
export function usePageVisible(): boolean {
  const [visible, setVisible] = useState(() => typeof document === "undefined" || document.visibilityState !== "hidden");
  useEffect(() => {
    const onVis = () => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);
  return visible;
}

/**
 * Coarse wall clock (browser ms) for elapsed / idle durations — not a render loop. Ticks every
 * `periodMs`, stops completely while the tab is hidden and catches up once it is visible again.
 * Map it onto the hub clock with `serverNow(offset, now)` before comparing with hub timestamps.
 */
export function useCoarseClock(periodMs = 30_000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    let timer: number | null = null;
    const start = () => {
      if (timer === null) timer = window.setInterval(() => setNow(Date.now()), periodMs);
    };
    const stop = () => {
      if (timer !== null) {
        window.clearInterval(timer);
        timer = null;
      }
    };
    const onVis = () => {
      if (document.visibilityState === "hidden") stop();
      else {
        setNow(Date.now());
        start();
      }
    };
    if (document.visibilityState !== "hidden") start();
    document.addEventListener("visibilitychange", onVis);
    return () => {
      stop();
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [periodMs]);
  return now;
}
