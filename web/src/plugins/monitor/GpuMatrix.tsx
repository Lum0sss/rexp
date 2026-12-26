import React, { memo } from "react";
import { Flame } from "lucide-react";
import { formatMiB } from "../../lib/format";
import { cn } from "../../lib/utils";
import { peekStore } from "./peek-store";
import type { GpuView, WaterLevel } from "./node-state";

// ─────────────────────────────────────────────────────────────────────────────
// Encoding (shared by card matrix, list strip, drawer rows and the legend):
//   water level = VRAM occupancy · water colour depth = compute load (5 steps)
//   dashed green outline = idle · amber outline + surface = VRAM ≥ 90 % · flame / red = ≥ 82 °C
//
// Performance: plain DOM. The water is a full-height block moved with translateY and a one-shot
// 300 ms CSS transition (compositor-only). Cells are memoised on primitive props, so an
// unchanged reading produces zero DOM writes and zero repaints between SSE ticks.
// ─────────────────────────────────────────────────────────────────────────────

export const WATER: Record<WaterLevel, string> = {
  0: "bg-water-0",
  1: "bg-water-1",
  2: "bg-water-2",
  3: "bg-water-3",
  4: "bg-water-4",
};

function clampPct(v: number): number {
  return Math.max(0, Math.min(100, Number.isFinite(v) ? v : 0));
}

interface GpuTankProps {
  memPct: number;
  level: WaterLevel;
  idle: boolean;
  vramFull: boolean;
  hot: boolean;
  offline?: boolean;
  className?: string;
}

/** The tank itself: outline = state, water height = VRAM, water depth = compute load. */
export const GpuTank = memo(function GpuTank({
  memPct,
  level,
  idle,
  vramFull,
  hot,
  offline = false,
  className,
}: GpuTankProps) {
  const border = offline
    ? "border-line-strong"
    : hot
      ? "border-crit/85"
      : vramFull
        ? "border-warn/80"
        : idle
          ? "border-dashed border-ok/65"
          : "border-line-strong";
  const surfaceLine = vramFull ? "border-t-warn" : level === 0 ? "border-t-ink-3/60" : "border-t-load";
  return (
    <span
      className={cn(
        "relative block overflow-hidden rounded-[5px] border transition-colors duration-300",
        offline ? "hatch bg-surface-2" : idle ? "bg-ok/[0.06]" : "bg-surface-2",
        border,
        className
      )}
    >
      {!offline && (
        <span
          aria-hidden="true"
          className={cn(
            "absolute inset-0 border-t-[1.5px] transition-[transform,background-color] duration-300 ease-out",
            WATER[level],
            surfaceLine
          )}
          style={{ transform: `translateY(${100 - clampPct(memPct)}%)` }}
        />
      )}
    </span>
  );
});

function peekHandlers(nodeId: string, index: number) {
  return {
    onPointerEnter: (e: React.PointerEvent<HTMLElement>) => {
      if (e.pointerType === "touch") return;
      const r = e.currentTarget.getBoundingClientRect();
      peekStore.show({ nodeId, index, rect: { left: r.left, top: r.top, width: r.width, bottom: r.bottom } });
    },
    onPointerLeave: (e: React.PointerEvent<HTMLElement>) => {
      if (e.pointerType === "touch") return;
      peekStore.hide();
    },
  };
}

function cellAria(v: CellProps): string {
  const state = v.offline ? "无当前读数" : v.idle ? "空闲" : `算力 ${v.util}%`;
  return `GPU ${v.index} ${v.model}：${state}，显存 ${Math.round(v.memPct)}%${v.vramFull ? "（将满）" : ""}${
    v.tempC !== null ? `，${v.tempC}°C${v.hot ? " 过热" : ""}` : ""
  }`;
}

interface CellProps {
  nodeId: string;
  index: number;
  model: string;
  util: number;
  memPct: number;
  memUsedMiB: number;
  memTotalMiB: number;
  tempC: number | null;
  level: WaterLevel;
  idle: boolean;
  vramFull: boolean;
  hot: boolean;
  warm: boolean;
  offline: boolean;
  /** > 8 GPUs: two rows of tanks, labels move to the hover peek. */
  compact: boolean;
}

/**
 * One GPU column inside a node card: index row · tank · value row. Information density follows
 * the cell's own width (container queries): 8-GPU nodes show index + load, 4-GPU nodes add the
 * model and VRAM, 1–2-GPU nodes spell everything out — the card height never changes.
 */
const GpuCell = memo(function GpuCell(props: CellProps) {
  const { nodeId, index, model, util, memPct, memUsedMiB, memTotalMiB, tempC, level, idle, vramFull, hot, warm, offline, compact } =
    props;
  const tempTone = hot ? "text-crit" : warm ? "text-warn" : "text-ink-3";

  return (
    <div
      role="img"
      aria-label={cellAria(props)}
      className="group/cell @container/cell flex min-h-0 min-w-0 flex-col gap-[3px]"
      {...peekHandlers(nodeId, index)}
    >
      {!compact && (
        <div className="flex h-3 min-w-0 items-center justify-center gap-1 text-[10px] leading-3 @min-[68px]/cell:justify-between">
          <span className="min-w-0 truncate tabular-nums text-ink-4">
            <span className="@min-[150px]/cell:hidden">{index}</span>
            <span className="hidden @min-[150px]/cell:inline">GPU {index}</span>
            <span className="hidden text-ink-3 @min-[68px]/cell:inline"> · {model}</span>
          </span>
          {tempC !== null && (
            <span className={cn("hidden shrink-0 tabular-nums @min-[150px]/cell:inline", tempTone)}>{tempC}°C</span>
          )}
          {hot && <Flame aria-hidden="true" className="size-2.5 shrink-0 text-crit @min-[150px]/cell:hidden" />}
        </div>
      )}

      <GpuTank
        memPct={memPct}
        level={level}
        idle={idle}
        vramFull={vramFull}
        hot={hot}
        offline={offline}
        className="min-h-0 flex-1 outline outline-1 outline-offset-2 outline-transparent transition-[outline-color,border-color] duration-150 group-hover/cell:outline-line-bright"
      />

      {!compact && (
        <div className="flex h-3.5 min-w-0 items-center justify-center gap-1 text-[10.5px] leading-[14px] @min-[68px]/cell:justify-between">
          {offline ? (
            <span className="text-ink-4">—</span>
          ) : idle ? (
            <span className="font-medium text-ok">空闲</span>
          ) : (
            <span className="tabular-nums text-ink-2">
              <span className="hidden text-ink-4 @min-[150px]/cell:inline">算力 </span>
              {util}%
            </span>
          )}
          {!offline && (
            <span className={cn("hidden min-w-0 truncate tabular-nums @min-[68px]/cell:inline", vramFull ? "text-warn" : "text-ink-3")}>
              <span className="@min-[150px]/cell:hidden">
                {formatMiB(memUsedMiB, 0)}/{formatMiB(memTotalMiB, 0)}G
              </span>
              <span className="hidden @min-[150px]/cell:inline">
                <span className="text-ink-4">显存 </span>
                {formatMiB(memUsedMiB)} / {formatMiB(memTotalMiB, 0)} GiB
              </span>
            </span>
          )}
        </div>
      )}
    </div>
  );
});

function cellProps(nodeId: string, g: GpuView, offline: boolean, compact: boolean): CellProps {
  return {
    nodeId,
    index: g.index,
    model: g.model,
    util: g.util,
    memPct: g.memPct,
    memUsedMiB: g.memUsedMiB,
    memTotalMiB: g.memTotalMiB,
    tempC: g.tempC,
    level: g.level,
    idle: g.idle,
    vramFull: g.vramFull,
    hot: g.hot,
    warm: g.warm,
    offline,
    compact,
  };
}

/**
 * Equal-height GPU matrix for a node card: 1, 2, 4 or 8 GPUs all fill the same 72 px band
 * (cells widen instead of the card growing taller). 9+ GPUs fold into two rows.
 */
export function GpuMatrix({
  nodeId,
  gpus,
  offline,
  muted,
}: {
  nodeId: string;
  gpus: GpuView[];
  offline: boolean;
  muted: boolean;
}) {
  const compact = gpus.length > 8;
  const cols = compact ? Math.ceil(gpus.length / 2) : Math.max(1, gpus.length);
  return (
    <div
      className={cn("grid h-full gap-x-[5px] gap-y-1 transition-opacity duration-300", muted && "opacity-55")}
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
    >
      {gpus.map((g) => (
        <GpuCell key={g.index} {...cellProps(nodeId, g, offline, compact)} />
      ))}
    </div>
  );
}

const StripCell = memo(function StripCell(props: CellProps) {
  return (
    <span role="img" aria-label={cellAria(props)} className="group/cell flex" {...peekHandlers(props.nodeId, props.index)}>
      <GpuTank
        memPct={props.memPct}
        level={props.level}
        idle={props.idle}
        vramFull={props.vramFull}
        hot={props.hot}
        offline={props.offline}
        className="h-full w-3.5 outline outline-1 outline-offset-1 outline-transparent transition-[outline-color] duration-150 group-hover/cell:outline-line-bright"
      />
    </span>
  );
});

/** Inline strip of mini tanks for the list view — same encoding, no labels. */
export function GpuStrip({
  nodeId,
  gpus,
  offline,
  muted,
}: {
  nodeId: string;
  gpus: GpuView[];
  offline: boolean;
  muted: boolean;
}) {
  return (
    <div className={cn("flex h-6 flex-wrap items-stretch gap-[3px] transition-opacity duration-300", muted && "opacity-55")}>
      {gpus.map((g) => (
        <StripCell key={g.index} {...cellProps(nodeId, g, offline, true)} />
      ))}
    </div>
  );
}

/** Legend: every mark used by the matrix, with the same shapes (never colour alone). */
export function MatrixLegend({ className }: { className?: string }) {
  return (
    <ul className={cn("flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11.5px] text-ink-3", className)}>
      <li className="inline-flex items-center gap-1.5" title="水位越高，显存占用越多">
        <GpuTank memPct={62} level={3} idle={false} vramFull={false} hot={false} className="h-4 w-3" />
        水位 = 显存
      </li>
      <li className="inline-flex items-center gap-1.5" title="颜色越深，算力利用率越高（灰色 = 占着显存但没在计算）">
        <span className="flex items-center gap-[2px]" aria-hidden="true">
          {([0, 1, 2, 3, 4] as const).map((l) => (
            <span key={l} className={cn("h-3 w-1.5 rounded-[2px]", WATER[l])} />
          ))}
        </span>
        颜色越深 = 算力越高
      </li>
      <li className="inline-flex items-center gap-1.5" title="无进程、算力 ≤ 5%、显存 ≤ 500 MiB，可直接使用">
        <GpuTank memPct={0} level={0} idle vramFull={false} hot={false} className="h-4 w-3" />
        空闲
      </li>
      <li className="inline-flex items-center gap-1.5" title="显存占用 ≥ 90%，新任务可能 OOM">
        <GpuTank memPct={94} level={2} idle={false} vramFull hot={false} className="h-4 w-3" />
        显存 ≥ 90%
      </li>
      <li className="inline-flex items-center gap-1.5" title="核心温度 ≥ 82°C，可能触发降频">
        <Flame className="size-3.5 text-crit" aria-hidden="true" />
        ≥ 82°C
      </li>
    </ul>
  );
}
