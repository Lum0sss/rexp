import React, { memo } from "react";
import { ArrowRightLeft, Ban, Flame, Ghost, Undo2, UserX, Wrench } from "lucide-react";
import type { GpuMask } from "../../lib/fleet";
import { formatMiB } from "../../lib/format";
import { cn } from "../../lib/utils";
import type { GpuBorrowKind } from "../jobs/preemption-model";
import { peekStore } from "./peek-store";
import type { GpuView, WaterLevel } from "./node-state";

// ─────────────────────────────────────────────────────────────────────────────
// Encoding (shared by card matrix, list strip, drawer rows, hover peek and the legend):
//   water level = VRAM occupancy · water colour depth = compute load (5 steps)
//   dashed green outline          = idle (free for new work)
//   plain outline + water         = Slurm job (job name + user in the peek / drawer)
//   amber outline + 👤✕ badge      = 野进程 (process started outside Slurm)
//   amber outline + ghost badge   = 僵尸卡 (VRAM held, ~0 % compute ≥ 30 min)
//   accent outline + ⇄ / ↶ badge  = 借卡 / 归还中 (low-priority borrower on an idle card; static mark)
//   ink stripes + ⊘               = 已排除 (operator took it out of scheduling)
//   red cross-hatch + wrench, dry = 故障屏蔽 (broken card — never looks like an idle tank)
//   amber outline = VRAM ≥ 90 % · flame / red outline = ≥ 82 °C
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
  mask?: GpuMask;
  rogue?: boolean;
  zombie?: boolean;
  /** Borrowed by a low-priority job / being returned to its owner (event-driven GPU borrowing). */
  borrow?: GpuBorrowKind | null;
  /** Draw the state glyphs inside the tank (needs ≥ ~20 px width). */
  marks?: boolean;
  className?: string;
}

function TankBadge({
  icon: Icon,
  tone = "warn",
  className,
}: {
  icon: React.ComponentType<{ className?: string }>;
  /** warn = needs attention (rogue / zombie); accent = informational (borrowed). */
  tone?: "warn" | "accent";
  className?: string;
}) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        "absolute top-[2px] z-[1] grid size-3.5 place-items-center rounded-[3px] bg-surface ring-1 ring-inset",
        tone === "accent" ? "ring-accent/55" : "ring-warn/55",
        className
      )}
    >
      <Icon className={cn("size-2.5", tone === "accent" ? "text-accent" : "text-warn")} />
    </span>
  );
}

/** The tank itself: outline = state, water height = VRAM, water depth = compute load. */
export const GpuTank = memo(function GpuTank({
  memPct,
  level,
  idle,
  vramFull,
  hot,
  offline = false,
  mask = null,
  rogue = false,
  zombie = false,
  borrow = null,
  marks = false,
  className,
}: GpuTankProps) {
  const faulty = mask === "fault";
  const manual = mask === "manual";
  const border = offline
    ? "border-line-strong"
    : faulty
      ? "border-crit/50"
      : hot
        ? "border-crit/85"
        : rogue || zombie
          ? "border-warn/85"
          : vramFull
            ? "border-warn/80"
            : borrow
              ? "border-accent/70"
              : manual
                ? "border-ink-3/70"
                : idle
                  ? "border-dashed border-ok/65"
                  : "border-line-strong";
  const surfaceLine = vramFull ? "border-t-warn" : level === 0 ? "border-t-ink-3/60" : "border-t-load";
  return (
    <span
      className={cn(
        "relative block overflow-hidden rounded-[5px] border transition-colors duration-300",
        offline ? "hatch bg-surface-2" : faulty ? "hatch-crit" : idle ? "bg-ok/[0.06]" : "bg-surface-2",
        border,
        className
      )}
    >
      {!offline && !faulty && (
        <span
          aria-hidden="true"
          className={cn(
            "absolute inset-0 border-t-[1.5px] transition-[transform,background-color] duration-300 ease-out",
            WATER[level],
            surfaceLine,
            manual && "opacity-45"
          )}
          style={{ transform: `translateY(${100 - clampPct(memPct)}%)` }}
        />
      )}
      {manual && !offline && <span aria-hidden="true" className="hatch-strong absolute inset-0 opacity-60" />}
      {marks && !offline && (
        <>
          {faulty && (
            <span aria-hidden="true" className="absolute inset-0 grid place-items-center">
              <span className="grid size-4 place-items-center rounded-full bg-surface ring-1 ring-crit/50">
                <Wrench className="size-2.5 text-crit" />
              </span>
            </span>
          )}
          {manual && (
            <span aria-hidden="true" className="absolute inset-0 grid place-items-center">
              <span className="grid size-4 place-items-center rounded-full bg-surface ring-1 ring-line-bright">
                <Ban className="size-2.5 text-ink-2" />
              </span>
            </span>
          )}
          {rogue && <TankBadge icon={UserX} className="right-[2px]" />}
          {zombie && <TankBadge icon={Ghost} className={rogue ? "left-[2px]" : "right-[2px]"} />}
          {borrow && !faulty && (
            <TankBadge
              icon={borrow === "reclaiming" ? Undo2 : ArrowRightLeft}
              tone="accent"
              // Top-left, unless rogue + zombie already hold both top corners.
              className={rogue && zombie ? "bottom-[2px] left-[2px] top-auto" : "left-[2px]"}
            />
          )}
        </>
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
  const state = v.offline
    ? "无当前读数"
    : v.mask === "fault"
      ? "故障屏蔽，不参与调度"
      : v.mask === "manual"
        ? "已手动排除"
        : v.zombie
          ? `僵尸卡，已 ${v.stalledMinutes} 分钟无算力`
          : v.rogue
            ? `野进程占用，算力 ${v.util}%`
            : v.borrow === "reclaiming"
              ? "正在归还原任务"
              : v.borrow === "borrowed"
                ? `借卡运行中，算力 ${v.util}%`
                : v.idle
                  ? "空闲"
                  : `算力 ${v.util}%`;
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
  mask: GpuMask;
  rogue: boolean;
  zombie: boolean;
  stalledMinutes: number;
  borrow: GpuBorrowKind | null;
  preemptState: string | null;
  offline: boolean;
  /** > 8 GPUs: two rows of tanks, labels move to the hover peek. */
  compact: boolean;
}

/** Primary value word under a tank. Narrow cells (8-GPU nodes) get the short form. */
function CellState({ p }: { p: CellProps }) {
  if (p.offline) return <span className="text-ink-4">—</span>;
  if (p.mask === "fault")
    return (
      <span className="whitespace-nowrap font-medium text-crit">
        故障<span className="hidden @min-[68px]/cell:inline">屏蔽</span>
      </span>
    );
  if (p.mask === "manual")
    return (
      <span className="whitespace-nowrap font-medium text-ink-2">
        <span className="hidden @min-[68px]/cell:inline">已</span>排除
      </span>
    );
  if (p.zombie)
    return (
      <span className="whitespace-nowrap font-medium text-warn">
        僵尸<span className="hidden @min-[68px]/cell:inline">卡 {p.stalledMinutes}m</span>
      </span>
    );
  if (p.rogue)
    return (
      <span className="whitespace-nowrap font-medium tracking-tight text-warn">
        野进程<span className="hidden tabular-nums text-ink-2 @min-[150px]/cell:inline"> {p.util}%</span>
      </span>
    );
  if (p.borrow === "reclaiming") return <span className="whitespace-nowrap font-medium text-accent">归还中</span>;
  if (p.borrow === "borrowed")
    return (
      <span className="whitespace-nowrap font-medium text-accent">
        借卡<span className="hidden tabular-nums text-ink-2 @min-[150px]/cell:inline"> {p.util}%</span>
      </span>
    );
  if (p.idle) return <span className="font-medium text-ok">空闲</span>;
  return (
    <span className="tabular-nums text-ink-2">
      <span className="hidden text-ink-4 @min-[150px]/cell:inline">算力 </span>
      {p.util}%
    </span>
  );
}

/**
 * One GPU column inside a node card: index row · tank · value row. Information density follows
 * the cell's own width (container queries): 8-GPU nodes show index + state, 4-GPU nodes add the
 * model and VRAM, 1–2-GPU nodes spell everything out — the card height never changes.
 */
const GpuCell = memo(function GpuCell(props: CellProps) {
  const { nodeId, index, model, memUsedMiB, memTotalMiB, tempC, hot, warm, vramFull, offline, compact, mask } = props;
  const tempTone = hot ? "text-crit" : warm ? "text-warn" : "text-ink-3";
  const faulty = mask === "fault";

  return (
    <div
      role="img"
      aria-label={cellAria(props)}
      data-gpu-state={faulty ? "fault" : mask === "manual" ? "excluded" : props.zombie ? "zombie" : props.rogue ? "rogue" : props.idle ? "idle" : "busy"}
      data-preemption-state={props.preemptState ?? undefined}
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
          {tempC !== null && !faulty && (
            <span className={cn("hidden shrink-0 tabular-nums @min-[150px]/cell:inline", tempTone)}>{tempC}°C</span>
          )}
          {hot && <Flame aria-hidden="true" className="size-2.5 shrink-0 text-crit @min-[150px]/cell:hidden" />}
        </div>
      )}

      <GpuTank
        memPct={props.memPct}
        level={props.level}
        idle={props.idle}
        vramFull={vramFull}
        hot={hot}
        offline={offline}
        mask={mask}
        rogue={props.rogue}
        zombie={props.zombie}
        borrow={props.borrow}
        marks={!compact}
        className="min-h-0 flex-1 outline outline-1 outline-offset-2 outline-transparent transition-[outline-color,border-color] duration-150 group-hover/cell:outline-line-bright"
      />

      {!compact && (
        <div className="flex h-3.5 min-w-0 items-center justify-center gap-1 text-[10.5px] leading-[14px] @min-[68px]/cell:justify-between">
          <CellState p={props} />
          {!offline && !faulty && (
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
          {faulty && <span className="hidden truncate text-ink-4 @min-[150px]/cell:inline">不参与调度</span>}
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
    mask: g.mask,
    rogue: g.rogue,
    zombie: g.zombie,
    stalledMinutes: g.stalledMinutes,
    borrow: g.borrow,
    preemptState: g.preemptState,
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
    <span
      role="img"
      aria-label={cellAria(props)}
      data-preemption-state={props.preemptState ?? undefined}
      className="group/cell flex"
      {...peekHandlers(props.nodeId, props.index)}
    >
      <GpuTank
        memPct={props.memPct}
        level={props.level}
        idle={props.idle}
        vramFull={props.vramFull}
        hot={props.hot}
        offline={props.offline}
        mask={props.mask}
        rogue={props.rogue}
        zombie={props.zombie}
        borrow={props.borrow}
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

function LegendItem({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <li className="inline-flex items-center gap-1.5 whitespace-nowrap" title={title}>
      {children}
    </li>
  );
}

const MINI = "h-4 w-3";

/**
 * Legend: every mark used by the matrix, drawn with the same shapes (never colour alone).
 * `showBorrow`: the cluster runs event-driven GPU borrowing — explain the 借卡 / 归还中 mark.
 */
export function MatrixLegend({ className, showBorrow = false }: { className?: string; showBorrow?: boolean }) {
  return (
    <ul
      data-testid="matrix-legend"
      className={cn("flex flex-wrap items-center gap-x-3.5 gap-y-1.5 text-[11.5px] text-ink-3", className)}
    >
      <LegendItem title="水位越高，显存占用越多">
        <GpuTank memPct={62} level={3} idle={false} vramFull={false} hot={false} className={MINI} />
        水位 = 显存
      </LegendItem>
      <LegendItem title="颜色越深，算力利用率越高（灰色 = 占着显存但没在计算）">
        <span className="flex items-center gap-[2px]" aria-hidden="true">
          {([0, 1, 2, 3, 4] as const).map((l) => (
            <span key={l} className={cn("h-3 w-1.5 rounded-[2px]", WATER[l])} />
          ))}
        </span>
        颜色越深 = 算力越高
      </LegendItem>
      <li aria-hidden="true" className="hidden h-3 w-px bg-line-strong sm:block" />
      <LegendItem title="无进程、算力 ≤ 5%、显存 ≤ 500 MiB 且未被排除，可直接使用">
        <GpuTank memPct={0} level={0} idle vramFull={false} hot={false} className={MINI} />
        空闲
      </LegendItem>
      <LegendItem title="由 Slurm 分配给作业使用；悬停或打开主机可看作业名与用户">
        <GpuTank memPct={80} level={4} idle={false} vramFull={false} hot={false} className={MINI} />
        Slurm 作业
      </LegendItem>
      <LegendItem title="不经过 Slurm 直接启动的进程占用了这张卡；Drain Guard 已暂停向它分配作业，进程退出后自动恢复">
        <GpuTank memPct={70} level={3} idle={false} vramFull={false} hot={false} rogue className={MINI} />
        <UserX aria-hidden="true" className="-ml-1 size-3 text-warn" />
        野进程
      </LegendItem>
      <LegendItem title="显存被占用但算力持续 30 分钟以上为 0%，可能是忘记释放的进程">
        <GpuTank memPct={88} level={0} idle={false} vramFull={false} hot={false} zombie className={MINI} />
        <Ghost aria-hidden="true" className="-ml-1 size-3 text-warn" />
        僵尸卡
      </LegendItem>
      {showBorrow && (
        <LegendItem title="空闲或原作业空载时被低优先级任务借用；原任务调用 CUDA 或新 Slurm 作业到达时，借用者显存被冻结到内存并归还（短暂显示“归还中”）">
          <GpuTank memPct={45} level={2} idle={false} vramFull={false} hot={false} borrow="borrowed" className={MINI} />
          <ArrowRightLeft aria-hidden="true" className="-ml-1 size-3 text-accent" />
          借卡
        </LegendItem>
      )}
      <LegendItem title="管理员手动排除：Slurm 不再向它分配新作业，直到在主机详情中恢复调度">
        <GpuTank memPct={0} level={0} idle={false} vramFull={false} hot={false} mask="manual" className={MINI} />
        <Ban aria-hidden="true" className="-ml-1 size-3 text-ink-2" />
        已排除
      </LegendItem>
      <LegendItem title="已确认损坏并静态屏蔽：不参与调度与告警，不会自动恢复">
        <GpuTank memPct={0} level={0} idle={false} vramFull={false} hot={false} mask="fault" className={MINI} />
        <Wrench aria-hidden="true" className="-ml-1 size-3 text-crit" />
        故障屏蔽
      </LegendItem>
      <li aria-hidden="true" className="hidden h-3 w-px bg-line-strong sm:block" />
      <LegendItem title="显存占用 ≥ 90%，新任务可能 OOM">
        <GpuTank memPct={94} level={2} idle={false} vramFull hot={false} className={MINI} />
        显存 ≥ 90%
      </LegendItem>
      <LegendItem title="核心温度 ≥ 82°C，可能触发降频">
        <Flame className="size-3.5 text-crit" aria-hidden="true" />
        ≥ 82°C
      </LegendItem>
    </ul>
  );
}
