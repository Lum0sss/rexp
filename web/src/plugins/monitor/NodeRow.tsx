import React, { memo } from "react";
import { Cpu, Grid2x2, MemoryStick, Server, Thermometer, Zap } from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { StatusDot } from "../../components/ui/StatusDot";
import { formatWatts, percentOf } from "../../lib/format";
import { PluginSlot, type NodeSlotProps } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import { GpuStrip } from "./GpuMatrix";
import { IdleChip, sameNodeItemProps, TempReadout, TONE_TEXT, type NodeItemProps } from "./NodeCard";
import {
  gpuView,
  hasSshCpuTelemetry,
  isMuted,
  isOffline,
  modelSummary,
  nodeAgg,
  slurmEmptyGpuText,
  slurmModelSummary,
  sortedGpus,
} from "./node-state";

/** Column template shared by the header and every row (md and up). */
const LIST_GRID =
  "md:grid-cols-[minmax(12rem,1.5fr)_minmax(8.5rem,1.2fr)_5.5rem_5rem_5.5rem_minmax(6.5rem,0.6fr)_minmax(6.5rem,0.6fr)]";

function H({ icon: Icon, children }: { icon: React.ComponentType<{ className?: string }>; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <Icon className="size-3.5 text-ink-4" />
      {children}
    </span>
  );
}

export function NodeListHeader() {
  return (
    <div
      className={cn(
        "hidden items-center gap-x-4 border-b border-line bg-surface-2/50 px-4 py-2 text-[11.5px] font-medium text-ink-3 md:grid",
        LIST_GRID
      )}
    >
      <H icon={Server}>节点</H>
      <H icon={Grid2x2}>GPU</H>
      <span>空闲</span>
      <H icon={Thermometer}>最高温度</H>
      <H icon={Zap}>功耗</H>
      <H icon={Cpu}>CPU</H>
      <H icon={MemoryStick}>内存</H>
    </div>
  );
}

function RowMeter({ pct, label, muted }: { pct: number; label: string; muted: boolean }) {
  const rounded = Math.round(pct);
  return (
    <span className="flex min-w-0 items-center gap-2">
      <span
        className={cn(
          "w-8 shrink-0 tabular-nums",
          rounded >= 95 ? "text-crit" : rounded >= 85 ? "text-warn" : "text-ink-2"
        )}
      >
        {rounded}%
      </span>
      <MetricBar percent={pct} tone="auto" muted={muted} label={label} className="min-w-0 flex-1" />
    </span>
  );
}

/** Dense list row (Beszel-style table): one line per node, same GPU encoding as the cards. */
export const NodeRow = memo(function NodeRow({ node, status, ctx, onSelect, className, style }: NodeItemProps) {
  const gpus = sortedGpus(node);
  const views = gpus.map(gpuView);
  const agg = nodeAgg(gpus);
  const muted = isMuted(status);
  const offline = isOffline(status);
  const cpu = node.cpu;
  const models = modelSummary(gpus) || slurmModelSummary(node);

  return (
    <li
      data-testid="node-row"
      data-node-id={node.id}
      data-state={status.state}
      onClick={() => onSelect(node.id)}
      style={style}
      className={cn(
        "group relative grid cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-2 px-4 py-3 text-[12px] transition-colors duration-150 hover:bg-surface-2",
        LIST_GRID,
        className
      )}
    >
      {status.alert && (
        <span
          aria-hidden="true"
          className={cn("absolute inset-y-2 left-0 w-0.5 rounded-r-full", status.tone === "crit" ? "bg-crit" : "bg-warn")}
        />
      )}

      {/* Node */}
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-2">
          <StatusDot tone={status.tone} title={status.detail || status.label} />
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onSelect(node.id);
            }}
            className="min-w-0 truncate rounded text-left text-[13px] font-semibold text-ink outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            {node.name}
          </button>
          {(status.state !== "live" || status.alert) && (
            <span className={cn("min-w-0 shrink truncate text-[11px] font-medium", TONE_TEXT[status.tone])} title={status.detail}>
              {status.label}
            </span>
          )}
          <span
            className="flex items-center opacity-0 transition-opacity duration-150 focus-within:opacity-100 group-hover:opacity-100 [@media(hover:none)]:opacity-100"
            onClick={(e) => e.stopPropagation()}
          >
            <PluginSlot<NodeSlotProps> name="node-card-actions" ctx={ctx} props={{ node }} />
          </span>
        </div>
        <div className="mt-0.5 flex min-w-0 items-center gap-1.5 pl-4 text-[11.5px] text-ink-3">
          <span className="min-w-0 truncate" title={models || undefined}>
            {models || (node.noGpu ? "无 GPU" : "GPU 型号待识别")}
          </span>
          <span className="flex shrink-0 items-center gap-1">
            <PluginSlot<NodeSlotProps> name="node-card-badges" ctx={ctx} props={{ node }} />
          </span>
        </div>
      </div>

      {/* GPU strip (mobile: second line, with the temperature beside it) */}
      <div className="order-last col-span-2 flex min-w-0 items-center gap-3 pl-4 md:order-none md:col-span-1 md:pl-0">
        {views.length > 0 ? (
          <GpuStrip nodeId={node.id} gpus={views} offline={offline} muted={muted} />
        ) : (
          <span
            className={cn(
              "truncate text-[11.5px]",
              status.state === "error" || (status.state === "slurm" && status.tone === "crit") ? "text-crit" : "text-ink-4"
            )}
          >
            {node.noGpu
              ? "无 GPU"
              : status.state === "error"
                ? status.detail
                : status.state === "slurm"
                  ? slurmEmptyGpuText(node, status)
                  : status.state === "standby" || status.state === "frozen"
                    ? "待机中"
                    : "等待数据…"}
          </span>
        )}
        {agg.total > 0 && <TempReadout tempC={agg.maxTempC} className="text-[11.5px] md:hidden" />}
      </div>

      <div className="justify-self-end md:justify-self-start">
        {!offline && <IdleChip idle={agg.idle} light={agg.light} total={agg.usable} faulty={agg.faulty} />}
      </div>
      <div className="hidden md:block">
        {agg.total > 0 ? <TempReadout tempC={agg.maxTempC} /> : <span className="text-ink-4">-</span>}
      </div>
      <div className="hidden tabular-nums text-ink-2 md:block">{agg.hasPower ? formatWatts(agg.powerW) : "-"}</div>
      <div className="hidden min-w-0 md:block">
        {cpu ? (
          <RowMeter pct={percentOf(cpu.usedCores, cpu.cores)} label="CPU 占用" muted={muted} />
        ) : !hasSshCpuTelemetry(node) && typeof node.slurmCpusTotal === "number" && node.slurmCpusTotal > 0 ? (
          <span className="tabular-nums text-ink-3" title="Slurm 静态上报 CPU 核数（未配置 SSH 遥测）">
            {typeof node.slurmCpusAlloc === "number" && Number.isFinite(node.slurmCpusAlloc)
              ? `${Math.round(node.slurmCpusAlloc)}/${Math.round(node.slurmCpusTotal)} 核`
              : `${Math.round(node.slurmCpusTotal)} 核`}
          </span>
        ) : (
          <span className="text-ink-4">-</span>
        )}
      </div>
      <div className="hidden min-w-0 md:block">
        {cpu ? (
          <RowMeter pct={percentOf(cpu.memUsedBytes, cpu.memTotalBytes)} label="内存占用" muted={muted} />
        ) : !hasSshCpuTelemetry(node) && typeof node.slurmMemTotalMiB === "number" && node.slurmMemTotalMiB > 0 ? (
          <span className="tabular-nums text-ink-3" title="Slurm 静态上报物理内存（未配置 SSH 遥测）">
            {Math.round(node.slurmMemTotalMiB / 1024)} GiB
          </span>
        ) : (
          <span className="text-ink-4">-</span>
        )}
      </div>
    </li>
  );
}, sameNodeItemProps);
