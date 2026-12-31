import React, { memo } from "react";
import {
  ChevronRight,
  CircleDashed,
  CircuitBoard,
  Flame,
  Laptop,
  Monitor,
  Moon,
  Server,
  Thermometer,
  ThermometerSun,
  TriangleAlert,
  Zap,
} from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { formatWatts, percentOf, tempLevel } from "../../lib/format";
import { PluginSlot, type AppRuntimeContext, type NodeSlotProps } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import type { NodeSnapshot } from "../../types";
import { GpuMatrix } from "./GpuMatrix";
import {
  gpuView,
  hostMetricsFallback,
  isMuted,
  isOffline,
  modelSummary,
  nodeAgg,
  sameStatus,
  slurmEmptyGpuText,
  slurmModelSummary,
  sortedGpus,
  type NodeAgg,
  type NodeStatus,
} from "./node-state";

export const TONE_TEXT: Record<DotTone, string> = {
  ok: "text-ok",
  warn: "text-warn",
  crit: "text-crit",
  standby: "text-ink-3",
  off: "text-ink-3",
};

export interface NodeItemProps {
  node: NodeSnapshot;
  status: NodeStatus;
  ctx: AppRuntimeContext;
  onSelect: (nodeId: string) => void;
  className?: string;
  style?: React.CSSProperties;
}

function sameStringArray(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function sameNumberRecord(a: Record<string, number> | undefined, b: Record<string, number> | undefined): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (const k of ka) {
    if (!Object.prototype.hasOwnProperty.call(b, k) || a[k] !== b[k]) return false;
  }
  return true;
}

/**
 * True when two `NodeSnapshot` objects render identically on a `NodeCard` / `NodeRow`.
 * `snapshot-merge` reuses the whole `NodeSnapshot` when identical, and reuses `gpus` / `cpu` /
 * `health` subtrees when only heartbeat timestamps advanced (staleness is already reflected in
 * `status`), so unchanged cards skip re-rendering across 1.5s SSE ticks.
 */
export function sameNodeCardPayload(a: NodeSnapshot, b: NodeSnapshot): boolean {
  if (a === b) return true;
  return (
    a.id === b.id &&
    a.name === b.name &&
    a.status === b.status &&
    a.os === b.os &&
    a.noGpu === b.noGpu &&
    a.provider === b.provider &&
    a.zone === b.zone &&
    a.gpus === b.gpus &&
    a.cpu === b.cpu &&
    a.health === b.health &&
    Boolean(a.ssh) === Boolean(b.ssh) &&
    a.ssh?.local === b.ssh?.local &&
    a.capabilities?.telemetryCpu === b.capabilities?.telemetryCpu &&
    a.slurmReason === b.slurmReason &&
    a.slurmGpusTotal === b.slurmGpusTotal &&
    a.slurmCpusTotal === b.slurmCpusTotal &&
    a.slurmCpusAlloc === b.slurmCpusAlloc &&
    a.slurmMemTotalMiB === b.slurmMemTotalMiB &&
    a.slurmMemFreeMiB === b.slurmMemFreeMiB &&
    sameStringArray(a.features, b.features) &&
    sameNumberRecord(a.slurmGpuTypes, b.slurmGpuTypes) &&
    a.channels?.gpu?.error === b.channels?.gpu?.error &&
    a.channels?.cpu?.error === b.channels?.cpu?.error
  );
}

/**
 * Memo equality for node cards / rows: a clock tick that recomputes an identical status, a fresh
 * stagger style object, a heartbeat-only SSE frame, or a filter change elsewhere must not
 * re-render (and re-layout) an unchanged card.
 */
export function sameNodeItemProps(a: NodeItemProps, b: NodeItemProps): boolean {
  return (
    sameNodeCardPayload(a.node, b.node) &&
    sameStatus(a.status, b.status) &&
    a.ctx === b.ctx &&
    a.onSelect === b.onSelect &&
    a.className === b.className &&
    a.style?.animationDelay === b.style?.animationDelay
  );
}

/**
 * Compact, equal-height node card. Every card has the same five bands whatever the GPU count:
 *   name + availability, model summary, GPU matrix (72 px), temp / power / host CPU & memory.
 * Fine detail (clocks, fans, PIDs, curves, health, SSH) lives in the hover peek and the drawer.
 */
export const NodeCard = memo(function NodeCard({ node, status, ctx, onSelect, className, style }: NodeItemProps) {
  const gpus = sortedGpus(node);
  const views = gpus.map(gpuView);
  const agg = nodeAgg(gpus);
  const muted = isMuted(status);
  const offline = isOffline(status);
  const OsIcon = node.os === "windows" ? Monitor : Server;
  const models = modelSummary(gpus) || slurmModelSummary(node);

  return (
    <article
      data-testid="node-card"
      data-node-id={node.id}
      data-state={status.state}
      onClick={() => onSelect(node.id)}
      style={style}
      className={cn(
        "group @container/card relative flex cursor-pointer flex-col rounded-xl border border-line bg-surface p-3.5 shadow-card transition-colors duration-150 hover:border-line-bright",
        className
      )}
    >
      {/* Node-level problem: a quiet edge stripe on the object itself (not a page banner) */}
      {status.alert && (
        <span
          aria-hidden="true"
          className={cn("absolute inset-y-3 left-0 w-0.5 rounded-r-full", status.tone === "crit" ? "bg-crit" : "bg-warn")}
        />
      )}

      {/* ── Name + availability ───────────────────────────── */}
      <header className="flex h-5 min-w-0 items-center gap-2">
        <StatusDot tone={status.tone} title={status.detail || status.label} />
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onSelect(node.id);
          }}
          title={`查看 ${node.name} 的详情`}
          className="flex min-w-0 items-center gap-0.5 rounded text-left text-[13.5px] font-semibold tracking-[-0.01em] text-ink outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
        >
          <span className="truncate">{node.name}</span>
          <ChevronRight className="size-3.5 shrink-0 -translate-x-1 text-ink-4 opacity-0 transition-[opacity,transform] duration-150 group-hover:translate-x-0 group-hover:opacity-100" />
        </button>
        {(status.state !== "live" || status.alert) && (
          <span
            data-testid="node-state-label"
            className={cn("shrink-0 whitespace-nowrap text-[11px] font-medium", TONE_TEXT[status.tone])}
            title={status.detail}
          >
            {status.label}
          </span>
        )}
        <div className="ml-auto flex shrink-0 items-center gap-1.5">
          {/* Plugin slot: power / restart / release actions — revealed on hover, always on touch */}
          <span
            className="flex items-center opacity-0 transition-opacity duration-150 focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100"
            onClick={(e) => e.stopPropagation()}
          >
            <PluginSlot<NodeSlotProps> name="node-card-actions" ctx={ctx} props={{ node }} />
          </span>
          {!offline && <IdleChip idle={agg.idle} light={agg.light} total={agg.usable} faulty={agg.faulty} />}
        </div>
      </header>

      {/* ── Model summary + plugin badges ─────────────────── */}
      <div className="mt-1 flex h-5 min-w-0 items-center gap-1.5 text-[11.5px] text-ink-3">
        <span className="min-w-0 truncate" title={models || undefined}>
          {models || (node.noGpu ? "无 GPU" : "GPU 型号待识别")}
        </span>
        <span className="h-3 w-px shrink-0 bg-line-strong" aria-hidden="true" />
        <span className="inline-flex shrink-0 items-center gap-1" title={node.os === "windows" ? "Windows" : "Linux"}>
          <OsIcon className="size-3 text-ink-4" />
          {node.ssh?.local && <Laptop className="size-3 text-ink-4" aria-label="本机直采" />}
        </span>
        <span className="ml-auto flex min-w-0 shrink items-center gap-1 overflow-hidden">
          <PluginSlot<NodeSlotProps> name="node-card-badges" ctx={ctx} props={{ node }} />
        </span>
      </div>

      {/* ── GPU matrix: same 72 px band for 1 / 2 / 4 / 8 GPUs ─ */}
      <div className="mt-3 h-[72px]">
        {views.length > 0 ? (
          <GpuMatrix nodeId={node.id} gpus={views} offline={offline} muted={muted} />
        ) : (
          <MatrixPlaceholder node={node} status={status} />
        )}
      </div>

      {/* ── Vitals ────────────────────────────────────────── */}
      <CardVitals node={node} agg={agg} muted={muted} />
    </article>
  );
}, sameNodeItemProps);

/**
 * "2/8 空闲" — the answer to "can I start a job here?". Hollow green square mirrors the idle GPU cell.
 * `total` counts usable cards only: a fault-masked GPU is never offered as capacity.
 * `light` = light-occupied cards (external process within the availability threshold): still
 * schedulable, so a node with no idle card but a light one says "1/8 轻占用", never "无空闲".
 */
export function IdleChip({ idle, light = 0, total, faulty = 0 }: { idle: number; light?: number; total: number; faulty?: number }) {
  if (total === 0 && faulty === 0) return null;
  const maskNote = faulty > 0 ? `（另有 ${faulty} 张故障屏蔽，不计入）` : "";
  const lightNote = light > 0 ? `；另有 ${light} 张轻占用（外部进程未超可用阈值，Slurm 仍可调度）` : "";
  if (idle === 0 && light > 0) {
    return (
      <span
        className="inline-flex items-center gap-1 whitespace-nowrap text-[11px]"
        title={`没有完全空闲的 GPU；${light} 张轻占用：外部进程未超可用阈值，Slurm 仍可调度${maskNote}`}
      >
        <span aria-hidden="true" className="size-2 rounded-[2px] border border-dashed border-ink-3/70" />
        <span className="font-semibold tabular-nums text-ink-2">{light}</span>
        <span className="tabular-nums text-ink-3">/{total} 轻占用</span>
      </span>
    );
  }
  if (idle === 0) {
    return (
      <span className="whitespace-nowrap text-[11px] text-ink-3" title={`所有可用 GPU 均被占用或已排除${maskNote}`}>
        无空闲
      </span>
    );
  }
  return (
    <span
      className="inline-flex items-center gap-1 whitespace-nowrap text-[11px]"
      title={`无进程、低负载、显存几乎未用且未被排除的 GPU 数量${maskNote}${lightNote}`}
    >
      <span aria-hidden="true" className="size-2 rounded-[2px] border border-dashed border-ok/80 bg-ok/10" />
      <span className="font-semibold tabular-nums text-ok">{idle}</span>
      <span className="tabular-nums text-ink-3">/{total} 空闲</span>
    </span>
  );
}

export function TempReadout({ tempC, title, className }: { tempC: number | null; title?: string; className?: string }) {
  const level = tempLevel(tempC);
  const Icon = level === "hot" ? Flame : level === "warm" ? ThermometerSun : Thermometer;
  return (
    <span
      title={title}
      className={cn(
        "inline-flex items-center gap-1 tabular-nums",
        level === "hot" ? "font-medium text-crit" : level === "warm" ? "text-warn" : "text-ink-2",
        className
      )}
    >
      <Icon className={cn("size-3.5 shrink-0", level === "hot" ? "text-crit" : level === "warm" ? "text-warn" : "text-ink-4")} />
      {tempC !== null ? `${Math.round(tempC)}°C` : "-"}
      {level === "hot" && <span className="sr-only">过热</span>}
    </span>
  );
}

const HostMeter = memo(function HostMeter({
  label,
  pct,
  title,
  muted,
}: {
  label: string;
  pct: number;
  title: string;
  muted: boolean;
}) {
  const rounded = Math.round(pct);
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap" title={title}>
      <span className="text-ink-4">{label}</span>
      {/* Meter only when the footer has room for every number on one line (≥ 340 px content). */}
      <MetricBar percent={pct} tone="auto" muted={muted} label={label} className="hidden w-7 @min-[340px]/card:block" />
      <span
        className={cn(
          "w-7 text-right tabular-nums",
          rounded >= 95 ? "text-crit" : rounded >= 85 ? "text-warn" : "text-ink-2"
        )}
      >
        {rounded}%
      </span>
    </span>
  );
});

function CardVitals({ node, agg, muted }: { node: NodeSnapshot; agg: NodeAgg; muted: boolean }) {
  const cpu = node.cpu;
  return (
    <footer
      className={cn(
        "mt-3 flex h-[29px] min-w-0 items-center gap-3 border-t border-line pt-2.5 text-[11.5px] transition-opacity duration-300",
        muted && "opacity-70"
      )}
    >
      {agg.total > 0 && (
        <TempReadout
          tempC={agg.maxTempC}
          className="shrink-0 whitespace-nowrap"
          title={agg.hottestIndex !== null ? `GPU 最高温度（GPU ${agg.hottestIndex}）` : "GPU 最高温度"}
        />
      )}
      {agg.hasPower && (
        <span
          data-testid="card-power"
          className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap tabular-nums text-ink-2"
          title={`GPU 总功耗 ${Math.round(agg.powerW)} W${agg.powerLimitW ? ` / 上限 ${Math.round(agg.powerLimitW)} W` : ""}`}
        >
          <Zap className="size-3.5 shrink-0 text-ink-4" />
          {formatWatts(agg.powerW)}
        </span>
      )}
      <span className="ml-auto flex min-w-0 shrink items-center gap-3">
        {cpu ? (
          <>
            <HostMeter
              label="CPU"
              pct={percentOf(cpu.usedCores, cpu.cores)}
              title={`主机 CPU ${cpu.usedCores.toFixed(1)} / ${Number(cpu.cores.toFixed(1))} 核，1 分钟负载 ${cpu.load1}`}
              muted={muted}
            />
            <HostMeter
              label="内存"
              pct={percentOf(cpu.memUsedBytes, cpu.memTotalBytes)}
              title={`主机内存 ${(cpu.memUsedBytes / 2 ** 30).toFixed(1)} / ${(cpu.memTotalBytes / 2 ** 30).toFixed(0)} GiB`}
              muted={muted}
            />
          </>
        ) : (
          (() => {
            const fb = hostMetricsFallback(node);
            return (
              <span className="truncate text-ink-4" title={fb.title}>
                {fb.text}
              </span>
            );
          })()
        )}
      </span>
    </footer>
  );
}

function MatrixPlaceholder({ node, status }: { node: NodeSnapshot; status: NodeStatus }) {
  const gpuErr = node.channels?.gpu?.error;
  let icon: React.ComponentType<{ className?: string }> = CircleDashed;
  let text: string = gpuErr || "等待 GPU 遥测数据接入…";
  let tone: "crit" | "plain" = "plain";
  if (node.noGpu) {
    icon = CircuitBoard;
    text = "无 GPU 节点，仅采集 CPU / 内存";
  } else if (status.state === "error") {
    icon = TriangleAlert;
    text = gpuErr || status.detail;
    tone = "crit";
  } else if (status.state === "standby" || status.state === "frozen") {
    icon = Moon;
    text = "待机中，恢复采集后自动刷新 GPU 读数";
  } else if (status.state === "slurm") {
    icon = Server;
    text = slurmEmptyGpuText(node, status);
    tone = status.tone === "crit" ? "crit" : "plain";
  }
  const Icon = icon;
  return (
    <div
      className={cn(
        "flex h-full items-center justify-center gap-2 rounded-lg border border-dashed px-3 text-[11.5px]",
        tone === "crit" ? "border-crit/40 bg-crit/[0.04] text-crit" : "border-line-strong text-ink-3"
      )}
    >
      <Icon className="size-3.5 shrink-0" />
      <span className={cn("line-clamp-2 min-w-0 break-all", tone === "crit" && "font-mono text-[11px]")}>{text}</span>
    </div>
  );
}
