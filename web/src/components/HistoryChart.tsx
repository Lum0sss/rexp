import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { formatStamp, formatTick } from "../lib/format";
import { spring } from "../lib/motion";
import { CHART } from "../lib/palette";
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

const PAD_L = 34;
const PAD_R = 10;
const PAD_T = 10;
const PAD_B = 20;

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

function nearestIndex(sorted: number[], target: number): number {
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

/**
 * Time-series chart with a snapping crosshair + all-series tooltip.
 * - x is real time (gaps break the line instead of being bridged);
 * - header always shows the latest value of every series (the "current" reading);
 * - pointer, touch (tap to inspect, vertical page scroll preserved) and keyboard (← →) inspection.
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
  const clipId = `clip-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  // Hover is pinned to a timestamp, so live updates never move what the viewer is inspecting.
  const [hoverTs, setHoverTs] = useState<number | null>(null);

  const count = timestamps.length;
  const d0 = domain?.[0] ?? timestamps[0] ?? 0;
  const d1 = domain?.[1] ?? timestamps[count - 1] ?? 1;
  const span = Math.max(1, d1 - d0);
  const innerW = Math.max(0, width - PAD_L - PAD_R);
  const innerH = height - PAD_T - PAD_B;

  const yMax = useMemo(() => {
    if (max !== undefined) return max;
    let m = 0;
    for (const s of series) for (const v of s.values) if (v !== null && Number.isFinite(v) && v > m) m = v;
    for (const t of thresholds ?? []) if (t.value > m) m = t.value;
    return niceCeil(m * 1.08);
  }, [max, series, thresholds]);

  const xOf = (ts: number) => PAD_L + ((ts - d0) / span) * innerW;
  const yOf = (v: number) => PAD_T + innerH - (Math.max(0, Math.min(yMax, v)) / yMax) * innerH;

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

  const paths = useMemo(() => {
    if (innerW <= 0 || count < 2) return [];
    const single = series.length === 1;
    return series.map((s) => {
      const segments: Array<Array<[number, number]>> = [];
      let current: Array<[number, number]> = [];
      let prevTs: number | null = null;
      for (let i = 0; i < count; i++) {
        const v = s.values[i];
        const ts = timestamps[i];
        if (v === null || v === undefined || !Number.isFinite(v)) {
          if (current.length) segments.push(current);
          current = [];
          prevTs = null;
          continue;
        }
        if (prevTs !== null && ts - prevTs > gapMs && current.length) {
          segments.push(current);
          current = [];
        }
        current.push([PAD_L + ((ts - d0) / span) * innerW, yOf(v)]);
        prevTs = ts;
      }
      if (current.length) segments.push(current);

      const line = segments
        .map((seg) => seg.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(""))
        .join("");
      const baseY = PAD_T + innerH;
      const area = single
        ? segments
            .filter((seg) => seg.length > 1)
            .map(
              (seg) =>
                `M${seg[0][0].toFixed(1)},${baseY}` +
                seg.map(([x, y]) => `L${x.toFixed(1)},${y.toFixed(1)}`).join("") +
                `L${seg[seg.length - 1][0].toFixed(1)},${baseY}Z`
            )
            .join("")
        : "";
      const lastSeg = segments[segments.length - 1];
      const end = lastSeg ? lastSeg[lastSeg.length - 1] : null;
      return { id: s.id, color: s.color, line, area, end };
    });
    // yOf is derived from yMax / innerH, both listed below.
  }, [series, timestamps, count, innerW, innerH, d0, span, yMax, gapMs]);

  const hoverIdx = hoverTs !== null ? nearestIndex(timestamps, hoverTs) : -1;
  const hx = hoverIdx >= 0 ? xOf(timestamps[hoverIdx]) : 0;
  const hoverVisible = hoverIdx >= 0 && hx >= PAD_L - 1 && hx <= PAD_L + innerW + 1;

  const tsFromClientX = (el: HTMLElement, clientX: number): number => {
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left - PAD_L) / Math.max(1, innerW)));
    return d0 + ratio * span;
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" && e.buttons === 0) return;
    setHoverTs(timestamps[nearestIndex(timestamps, tsFromClientX(e.currentTarget, e.clientX))] ?? null);
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    setHoverTs(timestamps[nearestIndex(timestamps, tsFromClientX(e.currentTarget, e.clientX))] ?? null);
  };
  const onPointerLeave = (e: React.PointerEvent<HTMLDivElement>) => {
    // Touch has no hover: keep the tapped sample pinned until the next tap.
    if (e.pointerType === "mouse") setHoverTs(null);
  };
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!count) return;
    if (e.key === "Escape") {
      setHoverTs(null);
      return;
    }
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const base = hoverIdx >= 0 ? hoverIdx : count - 1;
    const stepSize = e.shiftKey ? Math.max(1, Math.round(count / 20)) : 1;
    const next = Math.max(0, Math.min(count - 1, base + (e.key === "ArrowLeft" ? -stepSize : stepSize)));
    setHoverTs(timestamps[next]);
  };

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * yMax);
  const xTickCount = width < 380 ? 3 : 4;
  const xTicks = Array.from({ length: xTickCount }, (_, i) => d0 + (span * i) / (xTickCount - 1));

  const TIP_W = 156;
  const tipPreferred = hx + 14 + TIP_W > width ? hx - 14 - TIP_W : hx + 14;
  const tipLeft = Math.max(0, Math.min(Math.max(0, width - TIP_W), tipPreferred));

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
        onPointerMove={onPointerMove}
        onPointerDown={onPointerDown}
        onPointerLeave={onPointerLeave}
        onKeyDown={onKeyDown}
        onBlur={() => setHoverTs(null)}
        className={cn(
          "relative w-full select-none rounded-md outline-none transition-opacity duration-300 focus-visible:ring-1 focus-visible:ring-accent/50",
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
            <svg width={width} height={height} className="block overflow-visible" aria-hidden="true">
              <defs>
                <clipPath id={clipId}>
                  <rect x={PAD_L} y={PAD_T - 6} width={innerW} height={innerH + 12} />
                </clipPath>
                {paths.length === 1 && (
                  <linearGradient id={`${clipId}-area`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={paths[0].color} stopOpacity={0.16} />
                    <stop offset="100%" stopColor={paths[0].color} stopOpacity={0.01} />
                  </linearGradient>
                )}
              </defs>

              {/* Recessive hairline grid + value ticks */}
              {yTicks.map((v, i) => {
                const y = yOf(v);
                return (
                  <g key={i}>
                    <line
                      x1={PAD_L}
                      x2={PAD_L + innerW}
                      y1={y}
                      y2={y}
                      style={{ stroke: i === 0 ? CHART.baseline : CHART.grid }}
                      strokeWidth={1}
                      shapeRendering="crispEdges"
                    />
                    <text
                      x={PAD_L - 7}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-ink-4 text-[10px] tabular-nums"
                    >
                      {Math.round(v)}
                    </text>
                  </g>
                );
              })}

              {/* Rules (thresholds) */}
              {(thresholds ?? [])
                .filter((t) => t.value <= yMax)
                .map((t) => {
                  const y = yOf(t.value);
                  const color = t.tone === "crit" ? CHART.crit : CHART.warn;
                  return (
                    <g key={`${t.label}-${t.value}`}>
                      <line
                        x1={PAD_L}
                        x2={PAD_L + innerW}
                        y1={y}
                        y2={y}
                        style={{ stroke: color }}
                        strokeOpacity={0.5}
                        strokeWidth={1}
                        strokeDasharray="4 3"
                        shapeRendering="crispEdges"
                      />
                      <rect x={PAD_L + innerW - 3} y={y - 1.5} width={3} height={3} style={{ fill: color }} />
                      <text
                        x={PAD_L + innerW - 6}
                        y={y - 4}
                        textAnchor="end"
                        className="fill-ink-3 text-[9.5px]"
                      >
                        {t.label}
                      </text>
                    </g>
                  );
                })}

              {/* Series */}
              <g clipPath={`url(#${clipId})`}>
                {paths.map((p) =>
                  p.area ? <path key={`${p.id}-area`} d={p.area} fill={`url(#${clipId}-area)`} /> : null
                )}
                {paths.map((p) => (
                  <path
                    key={p.id}
                    d={p.line}
                    fill="none"
                    stroke={p.color}
                    strokeWidth={2}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    opacity={hoverVisible ? 0.9 : 1}
                  />
                ))}
                {!hoverVisible &&
                  paths.map((p) =>
                    p.end ? (
                      <circle
                        key={`${p.id}-end`}
                        cx={p.end[0]}
                        cy={p.end[1]}
                        r={3.5}
                        fill={p.color}
                        style={{ stroke: CHART.surface }}
                        strokeWidth={2}
                      />
                    ) : null
                  )}
              </g>

              {/* Time axis */}
              {xTicks.map((ts, i) => {
                const isLast = i === xTicks.length - 1;
                return (
                  <text
                    key={i}
                    x={xOf(ts)}
                    y={height - 4}
                    textAnchor={i === 0 ? "start" : isLast ? "end" : "middle"}
                    className={cn("text-[10px] tabular-nums", isLast && endLabel ? "fill-ink-2" : "fill-ink-4")}
                  >
                    {isLast && endLabel ? endLabel : formatTick(ts, span)}
                  </text>
                );
              })}

              {/* Crosshair — glides between samples on a stiff spring */}
              <AnimatePresence>
                {hoverVisible && (
                  <motion.g
                    key="crosshair"
                    initial={{ opacity: 0, x: hx }}
                    animate={{ opacity: 1, x: hx }}
                    exit={{ opacity: 0 }}
                    transition={{ x: spring.crosshair, opacity: { duration: 0.12 } }}
                  >
                    <line
                      x1={0}
                      x2={0}
                      y1={PAD_T}
                      y2={PAD_T + innerH}
                      style={{ stroke: CHART.crosshair }}
                      strokeOpacity={0.6}
                      strokeWidth={1}
                    />
                    {series.map((s) => {
                      const v = s.values[hoverIdx];
                      if (v === null || v === undefined || !Number.isFinite(v)) return null;
                      return (
                        <motion.g
                          key={s.id}
                          initial={{ y: yOf(v) }}
                          animate={{ y: yOf(v) }}
                          transition={spring.crosshair}
                        >
                          <circle cx={0} cy={0} r={4} fill={s.color} style={{ stroke: CHART.surface }} strokeWidth={2} />
                        </motion.g>
                      );
                    })}
                  </motion.g>
                )}
              </AnimatePresence>
            </svg>

            {/* Tooltip: values lead, labels follow, short line keys */}
            <AnimatePresence>
              {hoverVisible && (
                <motion.div
                  key="tip"
                  className="pointer-events-none absolute left-0 top-1 z-10 rounded-lg border border-line-strong bg-raised px-2.5 py-2 shadow-pop"
                  style={{ width: TIP_W }}
                  initial={{ opacity: 0, x: tipLeft }}
                  animate={{ opacity: 1, x: tipLeft }}
                  exit={{ opacity: 0 }}
                  transition={{ x: spring.crosshair, opacity: { duration: 0.12 } }}
                >
                  <div className="mb-1.5 text-[10.5px] tabular-nums text-ink-3">
                    {formatStamp(timestamps[hoverIdx], span)}
                  </div>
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
