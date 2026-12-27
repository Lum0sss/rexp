import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { formatStamp, formatTick } from "../lib/format";
import { spring } from "../lib/motion";
import { CHART } from "../lib/palette";
import { onThemeChange } from "../lib/theme";
import { cn } from "../lib/utils";

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  unit?: string;
  values: Array<number | null>;
}

export interface ChartThreshold {
  value: number;
  label: string;
  tone: "warn" | "crit";
}

interface HistoryChartProps {
  timestamps: number[];
  series: ChartSeries[];
  max?: number;
  height?: number;
  title: string;
  /** Fallback unit for values when a series has none. */
  unit?: string;
  /** Explicit x-domain [start, end] (ms). Live mode passes [latest − window, latest] so the right edge is "now". */
  domain?: [number, number];
  /** Label for the right edge of the time axis (e.g. "现在"). */
  endLabel?: string;
  /** Rules drawn as lines on the value axis (e.g. 82 °C throttling). */
  thresholds?: ChartThreshold[];
  /** Hold the previous render at reduced opacity while refetching (no skeleton, no layout jump). */
  loading?: boolean;
  decimals?: number;
  emptyText?: string;
  className?: string;
}

/** Value-axis gutter (labels right-aligned 7 px left of the plot) and plot padding, in CSS px. */
const AXIS_W = 34;
const PAD_T = 10;
const PAD_R = 10;
const PAD_B = 20;
const TIP_W = 156;

function useElementWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(Math.round(el.getBoundingClientRect().width));
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w !== undefined) setWidth(Math.round(w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

function niceCeil(v: number): number {
  if (!Number.isFinite(v) || v <= 0) return 10;
  const exp = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
    if (v <= m * exp + 1e-9) return m * exp;
  }
  return 10 * exp;
}

function nearestIndex(sorted: ArrayLike<number>, target: number): number {
  if (!sorted.length) return -1;
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(sorted[lo - 1] - target) <= Math.abs(sorted[lo] - target)) return lo - 1;
  return lo;
}

function lastValue(values: Array<number | null>): number | null {
  for (let i = values.length - 1; i >= 0; i--) {
    const v = values[i];
    if (v !== null && v !== undefined && Number.isFinite(v)) return v;
  }
  return null;
}

function fmtValue(v: number | null | undefined, unit: string, decimals: number): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  const n = decimals > 0 ? v.toFixed(decimals) : String(Math.round(v));
  return `${n}${unit}`;
}

/** `#rgb` / `#rrggbb` → `rgba(…, a)`; anything else (CSS variables, named colours) → null. */
function withAlpha(color: string, alpha: number): string | null {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color.trim());
  if (!m) return null;
  const hex = m[1].length === 3 ? m[1].replace(/./g, (c) => c + c) : m[1];
  const n = parseInt(hex, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

/** Canvas cannot resolve `var(--gh-*)`: chart chrome colours are read from the computed theme. */
interface ChartTheme {
  grid: string;
  baseline: string;
  label: string;
  labelStrong: string;
  ruleLabel: string;
  surface: string;
  warn: string;
  crit: string;
  font: string;
}

function readChartTheme(el: Element): ChartTheme {
  const cs = getComputedStyle(el);
  const v = (token: string, fallback: string) => {
    const name = token.startsWith("var(") ? token.slice(4, -1).trim() : token;
    return cs.getPropertyValue(name).trim() || fallback;
  };
  return {
    grid: v(CHART.grid, "rgba(128, 128, 128, 0.12)"),
    baseline: v(CHART.baseline, "rgba(128, 128, 128, 0.3)"),
    label: v("--gh-ink-4", "#808080"),
    labelStrong: v("--gh-ink-2", "#a1a1aa"),
    ruleLabel: v(CHART.crosshair, "#80808a"),
    surface: v(CHART.surface, "#111113"),
    warn: v(CHART.warn, "#e5a93b"),
    crit: v(CHART.crit, "#ef5f68"),
    font: cs.fontFamily || "system-ui, sans-serif",
  };
}

type PxGaps = [from: number, to: number][];

/** Values read by uPlot callbacks; refreshed after every render (never captured stale). */
interface LiveProps {
  d0: number;
  d1: number;
  span: number;
  yMax: number;
  gapMs: number;
  width: number;
  height: number;
  thresholds: ChartThreshold[];
  endLabel?: string;
  colors: string[];
}

/**
 * Time-series chart on uPlot (Canvas 2D) with a snapping crosshair + all-series tooltip.
 * - x is real time (gaps break the line instead of being bridged);
 * - header always shows the latest value of every series (the "current" reading);
 * - pointer, touch (tap to inspect, vertical page scroll preserved) and keyboard (← →) inspection.
 * Zero idle cost: the canvas repaints only on new data, resize, hover or a theme switch — no
 * animation loop; the fixed-height frame reserves its box before uPlot mounts (no layout shift).
 */
export const HistoryChart: React.FC<HistoryChartProps> = ({
  timestamps,
  series,
  max,
  height = 156,
  title,
  unit = "",
  domain,
  endLabel,
  thresholds,
  loading = false,
  decimals = 0,
  emptyText = "采样积累中…（至少需要 2 个数据点）",
  className,
}) => {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const hostRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<uPlot | null>(null);
  // Hover is pinned to a timestamp, so live updates never move what the viewer is inspecting.
  const [hover, setHover] = useState<{ ts: number; x: number } | null>(null);
  const pinRef = useRef<number | null>(null);
  // Set right before setData / setSize: the next cursor refresh re-pins instead of re-snapping.
  const resyncRef = useRef(false);
  const hoverRef = useRef<{ ts: number; x: number } | null>(null);
  const themeRef = useRef<ChartTheme | null>(null);
  // What the live instance last received (data, domain, gap rule): skips no-op setData calls.
  const appliedRef = useRef<unknown[]>([]);

  const count = timestamps.length;
  const d0 = domain?.[0] ?? timestamps[0] ?? 0;
  const d1 = domain?.[1] ?? timestamps[count - 1] ?? 1;
  const span = Math.max(1, d1 - d0);

  const yMax = useMemo(() => {
    if (max !== undefined) return max;
    let m = 0;
    for (const s of series) for (const v of s.values) if (v !== null && Number.isFinite(v) && v > m) m = v;
    for (const t of thresholds ?? []) if (t.value > m) m = t.value;
    return niceCeil(m * 1.08);
  }, [max, series, thresholds]);

  // Gap threshold: 4× the median sample spacing (min 10 s).
  const gapMs = useMemo(() => {
    if (count < 3) return Infinity;
    const diffs: number[] = [];
    const step = Math.max(1, Math.floor(count / 200));
    for (let i = step; i < count; i += step) diffs.push(timestamps[i] - timestamps[i - step]);
    diffs.sort((a, b) => a - b);
    const med = (diffs[diffs.length >> 1] ?? 2000) / step;
    return Math.max(10_000, med * 4);
  }, [timestamps, count]);

  // Aligned columns, clamped to the value axis (as the plot frame shows them); nulls break lines.
  const data = useMemo(() => {
    const cols = series.map((s) => {
      const out: Array<number | null> = new Array(count);
      for (let i = 0; i < count; i++) {
        const v = s.values[i];
        out[i] = v === null || v === undefined || !Number.isFinite(v) ? null : Math.max(0, Math.min(yMax, v));
      }
      return out;
    });
    const aligned: uPlot.AlignedData = [timestamps, ...cols];
    return aligned;
  }, [timestamps, series, count, yMax]);

  const liveRef = useRef<LiveProps>({ d0, d1, span, yMax, gapMs, width, height, thresholds: [], colors: [] });
  const dataRef = useRef(data);
  useLayoutEffect(() => {
    liveRef.current = { d0, d1, span, yMax, gapMs, width, height, thresholds: thresholds ?? [], endLabel, colors: series.map((s) => s.color) };
    dataRef.current = data;
  });

  const canPlot = width > 0 && count >= 2;
  const structureKey = `${height}|${series.map((s) => `${s.id}:${s.color}`).join(",")}`;

  // ── Create / destroy (series identity or frame height changed) ─────────────
  useEffect(() => {
    const host = hostRef.current;
    if (!canPlot || !host) return;
    themeRef.current = readChartTheme(host);
    const u = new uPlot(buildOptions(liveRef, themeRef, pinRef, resyncRef, hoverRef, setHover), dataRef.current, host);
    plotRef.current = u;
    appliedRef.current = [dataRef.current, liveRef.current.d0, liveRef.current.d1, liveRef.current.gapMs];
    const offTheme = onThemeChange(() => {
      themeRef.current = readChartTheme(host);
      u.redraw(false);
    });
    return () => {
      offTheme();
      u.destroy();
      plotRef.current = null;
      pinRef.current = null;
      hoverRef.current = null;
      setHover(null);
    };
  }, [canPlot, structureKey]);

  // ── Data / domain / value-axis updates: one setData (scales re-range from liveRef) ──
  useEffect(() => {
    const u = plotRef.current;
    const next = [data, d0, d1, gapMs];
    if (!u || next.every((v, i) => Object.is(v, appliedRef.current[i]))) return;
    appliedRef.current = next;
    resyncRef.current = pinRef.current !== null && (u.cursor.left ?? -1) >= 0;
    try {
      u.setData(data);
    } finally {
      resyncRef.current = false;
    }
  }, [data, d0, d1, gapMs]);

  // ── Rules / end label only change chrome drawn in hooks ────────────────────
  const rulesKey = (thresholds ?? []).map((t) => `${t.value}:${t.tone}:${t.label}`).join("|");
  useEffect(() => {
    plotRef.current?.redraw(false);
  }, [rulesKey, endLabel]);

  // ── Width (ResizeObserver) ─────────────────────────────────────────────────
  useEffect(() => {
    const u = plotRef.current;
    if (!u || width <= 0 || u.width === width) return;
    resyncRef.current = pinRef.current !== null && (u.cursor.left ?? -1) >= 0;
    try {
      u.setSize({ width, height });
    } finally {
      resyncRef.current = false;
    }
  }, [width, height]);

  const hoverIdx = hover ? nearestIndex(timestamps, hover.ts) : -1;
  const hoverVisible = hoverIdx >= 0 && canPlot;
  const hx = hover?.x ?? 0;
  const tipPreferred = hx + 14 + TIP_W > width ? hx - 14 - TIP_W : hx + 14;
  const tipLeft = Math.max(0, Math.min(Math.max(0, width - TIP_W), tipPreferred));

  const moveCursorTo = (idx: number) => {
    const u = plotRef.current;
    if (!u) return;
    const ts = timestamps[idx];
    pinRef.current = ts;
    u.setCursor({ left: u.valToPos(ts, "x"), top: u.bbox.height / uPlot.pxRatio / 2 });
  };
  const hideCursor = () => {
    pinRef.current = null;
    plotRef.current?.setCursor({ left: -10, top: -10 });
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!count) return;
    if (e.key === "Escape") {
      hideCursor();
      return;
    }
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const base = hoverIdx >= 0 ? hoverIdx : count - 1;
    const stepSize = e.shiftKey ? Math.max(1, Math.round(count / 20)) : 1;
    moveCursorTo(Math.max(0, Math.min(count - 1, base + (e.key === "ArrowLeft" ? -stepSize : stepSize))));
  };

  return (
    <figure className={cn("min-w-0 rounded-xl border border-line bg-surface p-3 sm:p-3.5", className)}>
      {/* Header: title + always-visible latest readings */}
      <figcaption className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1.5">
        <span className="text-[12.5px] font-medium text-ink">{title}</span>
        {series.length === 1 ? (
          <span className="text-xs tabular-nums text-ink">
            <span className="mr-1.5 text-[11px] text-ink-3">当前</span>
            {fmtValue(lastValue(series[0].values), series[0].unit ?? unit, decimals)}
          </span>
        ) : (
          <ul className="flex flex-wrap items-center gap-x-3 gap-y-1">
            {series.map((s) => (
              <li key={s.id} className="inline-flex items-center gap-1.5 text-[11px]">
                <span className="h-0.5 w-3 rounded-full" style={{ backgroundColor: s.color }} />
                <span className="text-ink-3">{s.label}</span>
                <span className="tabular-nums text-ink">{fmtValue(lastValue(s.values), s.unit ?? unit, decimals)}</span>
              </li>
            ))}
          </ul>
        )}
      </figcaption>

      <div
        ref={wrapRef}
        role="img"
        aria-label={`${title}，← → 键逐点查看`}
        tabIndex={count >= 2 ? 0 : -1}
        onKeyDown={onKeyDown}
        onBlur={hideCursor}
        data-chart="uplot"
        className={cn(
          "gh-chart relative w-full select-none rounded-md outline-none transition-opacity duration-300 focus-visible:ring-1 focus-visible:ring-accent/50",
          loading && "opacity-45"
        )}
        style={{ height, touchAction: "pan-y" }}
      >
        {width === 0 ? null : count < 2 ? (
          <div className="flex h-full items-center justify-center rounded-md border border-dashed border-line px-4 text-center text-[11px] text-ink-3">
            {emptyText}
          </div>
        ) : (
          <>
            <div ref={hostRef} className="absolute inset-0" aria-hidden="true" />

            {/* Tooltip: values lead, labels follow, short line keys */}
            <AnimatePresence>
              {hoverVisible && (
                <motion.div
                  key="tip"
                  data-testid="chart-tooltip"
                  className="pointer-events-none absolute left-0 top-1 z-10 rounded-lg border border-line-strong bg-raised px-2.5 py-2 shadow-pop"
                  style={{ width: TIP_W }}
                  initial={{ opacity: 0, x: tipLeft }}
                  animate={{ opacity: 1, x: tipLeft }}
                  exit={{ opacity: 0 }}
                  transition={{ x: spring.crosshair, opacity: { duration: 0.12 } }}
                >
                  <div className="mb-1.5 text-[10.5px] tabular-nums text-ink-3">{formatStamp(timestamps[hoverIdx], span)}</div>
                  <ul className="space-y-1">
                    {series.map((s) => (
                      <li key={s.id} className="flex items-center gap-2 text-[11px]">
                        <span className="h-0.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: s.color }} />
                        <span className="font-semibold tabular-nums text-ink">
                          {fmtValue(s.values[hoverIdx], s.unit ?? unit, decimals)}
                        </span>
                        <span className="ml-auto truncate text-ink-3">{s.label}</span>
                      </li>
                    ))}
                  </ul>
                </motion.div>
              )}
            </AnimatePresence>
          </>
        )}
      </div>
    </figure>
  );
};

// ─────────────────────────────────────────────────────────────────────────────
// uPlot options — built once per instance; every callback reads the latest refs.
// ─────────────────────────────────────────────────────────────────────────────

function buildOptions(
  liveRef: React.RefObject<LiveProps>,
  themeRef: React.RefObject<ChartTheme | null>,
  pinRef: React.RefObject<number | null>,
  resyncRef: React.RefObject<boolean>,
  hoverRef: React.RefObject<{ ts: number; x: number } | null>,
  setHover: (h: { ts: number; x: number } | null) => void
): uPlot.Options {
  const live = liveRef.current;
  const theme = () => themeRef.current;
  const single = live.colors.length === 1;
  const font = (px: number) => `${px}px ${theme()?.font ?? "system-ui, sans-serif"}`;
  // Headroom so a 2 px line at 0 / max is not half-clipped by the plot edge (≈ 2 CSS px).
  const eps = () => (liveRef.current.yMax * 2) / Math.max(1, liveRef.current.height - PAD_T - PAD_B);

  // Series `gaps` refiner: canvas-px [from, to] ranges where the line is cut (nulls + time gaps).
  const gaps = (u: uPlot, _sidx: number, idx0: number, idx1: number, nullGaps: PxGaps): PxGaps => {
    const gapMs = liveRef.current.gapMs;
    if (!Number.isFinite(gapMs)) return nullGaps;
    const xs = u.data[0];
    const extra: PxGaps = [];
    for (let i = idx0 + 1; i <= idx1; i++) {
      if (xs[i] - xs[i - 1] > gapMs) {
        uPlot.addGap(extra, Math.round(u.valToPos(xs[i - 1], "x", true)), Math.round(u.valToPos(xs[i], "x", true)));
      }
    }
    if (!extra.length) return nullGaps;
    return [...nullGaps, ...extra].sort((a, b) => a[0] - b[0]);
  };

  const seriesOpts: uPlot.Series[] = [
    {},
    ...live.colors.map((color, i): uPlot.Series => {
      const top = withAlpha(color, 0.16);
      const bottom = withAlpha(color, 0.01);
      return {
        label: String(i),
        stroke: color,
        width: 2,
        points: { show: false },
        gaps,
        ...(single && top && bottom
          ? {
              fillTo: 0,
              fill: (u: uPlot) => {
                const g = u.ctx.createLinearGradient(0, u.bbox.top, 0, u.bbox.top + u.bbox.height);
                g.addColorStop(0, top);
                g.addColorStop(1, bottom);
                return g;
              },
            }
          : {}),
      };
    }),
  ];

  return {
    width: Math.max(1, live.width),
    height: live.height,
    padding: [PAD_T, PAD_R, PAD_B, 0],
    legend: { show: false },
    select: { show: false, left: 0, top: 0, width: 0, height: 0 },
    scales: {
      x: { time: false, auto: false, range: () => [liveRef.current.d0, liveRef.current.d1] },
      y: { auto: true, range: () => [-eps(), liveRef.current.yMax + eps()] },
    },
    axes: [
      { show: false },
      {
        side: 3,
        size: AXIS_W,
        gap: 7,
        font: font(10),
        stroke: () => theme()?.label ?? "#808080",
        grid: { show: true, stroke: () => theme()?.grid ?? "rgba(128,128,128,0.12)", width: 1 },
        ticks: { show: false },
        splits: () => [0, 0.25, 0.5, 0.75, 1].map((t) => t * liveRef.current.yMax),
        values: (_u, splits) => splits.map((v) => String(Math.round(v))),
      },
    ],
    series: seriesOpts,
    cursor: {
      x: true,
      y: false,
      drag: { x: false, y: false, setScale: false },
      points: {
        size: 10,
        width: 2,
        fill: (_u, sidx) => liveRef.current.colors[sidx - 1] ?? "#888",
        stroke: () => "var(--gh-surface)",
      },
      dataIdx: (_u, _sidx, closestIdx) => closestIdx,
      // Snap to the nearest sample; after setData / setSize re-pin the inspected timestamp.
      move: (u, left, top) => {
        const xs = u.data[0];
        const resync = resyncRef.current;
        resyncRef.current = false;
        if (!xs || xs.length === 0) return [-10, -10];
        const plotH = u.bbox.height / uPlot.pxRatio;
        const y = top >= 0 ? top : plotH / 2;
        if (resync || left < 0) {
          const pin = pinRef.current;
          if (left < 0 && !resync) pinRef.current = null;
          if (pin === null || (left < 0 && !resync)) return [-10, -10];
          const pos = u.valToPos(xs[nearestIndex(xs, pin)], "x");
          if (pos < -1 || pos > u.bbox.width / uPlot.pxRatio + 1) {
            pinRef.current = null;
            return [-10, y];
          }
          return [pos, y];
        }
        const idx = u.posToIdx(left);
        const ts = xs[idx];
        if (ts === undefined) return [-10, -10];
        pinRef.current = ts;
        return [u.valToPos(ts, "x"), y];
      },
    },
    hooks: {
      setCursor: [
        (u) => {
          const left = u.cursor.left ?? -1;
          const idx = u.cursor.idx;
          const ts = idx === null || idx === undefined || left < 0 ? null : u.data[0][idx];
          const next = ts === null || ts === undefined ? null : { ts, x: u.bbox.left / uPlot.pxRatio + left };
          const prev = hoverRef.current;
          if (prev?.ts === next?.ts && prev?.x === next?.x) return;
          const activeChanged = (prev === null) !== (next === null);
          hoverRef.current = next;
          setHover(next);
          // End dots hide while inspecting (the cursor points take over).
          if (activeChanged) u.redraw(false);
        },
      ],
      drawAxes: [
        (u) => {
          const t = theme();
          if (!t) return;
          const ctx = u.ctx;
          const pxr = uPlot.pxRatio;
          const { left, width } = u.bbox;
          const right = left + width;
          const yAt = (v: number) => Math.round(u.valToPos(v, "y", true)) + 0.5;
          ctx.save();
          ctx.lineWidth = 1;
          // Baseline at 0 (stronger than the grid).
          ctx.strokeStyle = t.baseline;
          ctx.beginPath();
          ctx.moveTo(left, yAt(0));
          ctx.lineTo(right, yAt(0));
          ctx.stroke();
          // Rules (thresholds): dashed, half opacity, end marker + label.
          ctx.font = font(9.5 * pxr);
          ctx.textAlign = "right";
          ctx.textBaseline = "alphabetic";
          for (const rule of liveRef.current.thresholds) {
            if (rule.value > liveRef.current.yMax) continue;
            const color = rule.tone === "crit" ? t.crit : t.warn;
            const y = yAt(rule.value);
            ctx.globalAlpha = 0.5;
            ctx.strokeStyle = color;
            ctx.setLineDash([4 * pxr, 3 * pxr]);
            ctx.beginPath();
            ctx.moveTo(left, y);
            ctx.lineTo(right, y);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.globalAlpha = 1;
            ctx.fillStyle = color;
            ctx.fillRect(right - 3 * pxr, y - 1.5 * pxr, 3 * pxr, 3 * pxr);
            ctx.fillStyle = t.ruleLabel;
            ctx.fillText(rule.label, right - 6 * pxr, y - 4 * pxr);
          }
          ctx.restore();
        },
      ],
      draw: [
        (u) => {
          const t = theme();
          if (!t) return;
          const ctx = u.ctx;
          const pxr = uPlot.pxRatio;
          const { d0, span, endLabel, colors } = liveRef.current;
          ctx.save();
          // Time axis labels (first / evenly spaced / last = endLabel).
          const n = u.width < 380 ? 3 : 4;
          ctx.font = font(10 * pxr);
          ctx.textBaseline = "alphabetic";
          const baseY = (u.height - 4) * pxr;
          for (let i = 0; i < n; i++) {
            const ts = d0 + (span * i) / (n - 1);
            const last = i === n - 1;
            ctx.textAlign = i === 0 ? "left" : last ? "right" : "center";
            ctx.fillStyle = last && endLabel ? t.labelStrong : t.label;
            ctx.fillText(last && endLabel ? endLabel : formatTick(ts, span), u.valToPos(ts, "x", true), baseY);
          }
          // Latest reading of every series as an end dot (hidden while the cursor inspects).
          if (hoverRef.current === null) {
            const xs = u.data[0];
            const { left, width } = u.bbox;
            for (let s = 1; s < u.data.length; s++) {
              const ys = u.data[s];
              let i = ys.length - 1;
              while (i >= 0 && (ys[i] === null || ys[i] === undefined)) i--;
              if (i < 0) continue;
              const cx = u.valToPos(xs[i], "x", true);
              if (cx < left - 1 || cx > left + width + 1) continue;
              const cy = u.valToPos(ys[i] as number, "y", true);
              ctx.beginPath();
              ctx.arc(cx, cy, 3.5 * pxr, 0, Math.PI * 2);
              ctx.fillStyle = colors[s - 1] ?? "#888";
              ctx.fill();
              ctx.lineWidth = 2 * pxr;
              ctx.strokeStyle = t.surface;
              ctx.stroke();
            }
          }
          ctx.restore();
        },
      ],
    },
  };
}
