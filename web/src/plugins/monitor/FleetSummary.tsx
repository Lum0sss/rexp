import React, { memo, useMemo } from "react";
import { Activity, Flame, HardDrive, Server, Thermometer, Zap } from "lucide-react";
import { formatMiB, percentOf, TEMP_HOT_C, TEMP_WARM_C, tempLevel } from "../../lib/format";
import { cn } from "../../lib/utils";
import type { ClusterSummary, NodeSnapshot } from "../../types";
import { nodeAgg, sortedGpus, VRAM_FULL_PCT } from "./node-state";

interface StatProps {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: React.ReactNode;
  unit?: React.ReactNode;
  caption: React.ReactNode;
  captionClass?: string;
  title?: string;
}

function Stat({ icon: Icon, label, value, unit, caption, captionClass, title }: StatProps) {
  return (
    <div className="min-w-0 bg-surface px-3 py-3 sm:px-4" title={title}>
      <div className="flex items-center gap-1.5 text-[11.5px] text-ink-3">
        <Icon className="size-3.5 shrink-0 text-ink-4" />
        <span className="truncate">{label}</span>
      </div>
      <div className="mt-1.5 flex min-w-0 items-baseline gap-1 tabular-nums">
        <span className="text-[20px] font-semibold leading-none tracking-[-0.02em] text-ink sm:text-[22px]">{value}</span>
        {unit && <span className="truncate text-[11.5px] text-ink-3">{unit}</span>}
      </div>
      <div className={cn("mt-1.5 truncate text-[11.5px]", captionClass ?? "text-ink-3")}>{caption}</div>
    </div>
  );
}

/** Dashed square mirrors the idle GPU cell, so the summary and the matrix share one visual word. */
function IdleGlyph({ className }: { className?: string }) {
  return <span className={cn("inline-block size-3 rounded-[3px] border border-dashed border-ok/80 bg-ok/10", className)} />;
}

function splitWatts(w: number): { value: string; unit: string } {
  if (w >= 1000) return { value: (w / 1000).toFixed(w >= 10_000 ? 1 : 2), unit: "kW" };
  return { value: String(Math.round(w)), unit: "W" };
}

interface FleetSummaryProps {
  nodes: NodeSnapshot[];
  summary: ClusterSummary | undefined;
}

function sameFleetSummaryProps(a: FleetSummaryProps, b: FleetSummaryProps): boolean {
  if (a.summary !== b.summary) return false;
  if (a.nodes === b.nodes) return true;
  if (a.nodes.length !== b.nodes.length) return false;
  for (let i = 0; i < a.nodes.length; i += 1) {
    const na = a.nodes[i];
    const nb = b.nodes[i];
    if (na === nb) continue;
    if (na.id !== nb.id || na.name !== nb.name || na.gpus !== nb.gpus) return false;
  }
  return true;
}

/**
 * Fleet summary — one slim band of six readouts. Each answers a question in plain words
 * ("可立即分配", "全部低于 70°C") rather than showing a bare number on its own card.
 */
export const FleetSummary = memo(function FleetSummary({ nodes, summary }: FleetSummaryProps) {
  // One aggregation for the whole fleet — the exact `nodeAgg` the cards, rows and drawer use, so
  // "空闲 / 总数 / 故障屏蔽" can never disagree between the band and the cards below it. Busy and
  // average compute use the Hub's pmon-aware rule (lib/fleet `isGpuBusy` / `effectiveGpuUtil`),
  // so `busy` equals the Hub's `summary.activeGpus` for the same cards.
  const derived = useMemo(() => {
    let utilSum = 0;
    let count = 0;
    let usable = 0;
    let idle = 0;
    let busy = 0;
    let faulty = 0;
    let rogue = 0;
    let zombie = 0;
    let hottest: { node: string; index: number; temp: number } | null = null;
    for (const n of nodes) {
      const agg = nodeAgg(sortedGpus(n));
      usable += agg.usable;
      idle += agg.idle;
      busy += agg.busy;
      faulty += agg.faulty;
      rogue += agg.rogue;
      zombie += agg.zombie;
      utilSum += agg.avgUtil * agg.usable;
      count += agg.usable;
      if (agg.maxTempC !== null && agg.hottestIndex !== null && (hottest === null || agg.maxTempC > hottest.temp)) {
        hottest = { node: n.name, index: agg.hottestIndex, temp: agg.maxTempC };
      }
    }
    return { avgUtil: count ? utilSum / count : 0, hottest, usable, idle, busy, faulty, rogue, zombie };
  }, [nodes]);

  // Per-card telemetry when there is any; the hub's counters only while every host is in standby.
  const hasTelemetry = derived.usable + derived.faulty > 0;
  const excludedCount = hasTelemetry ? derived.faulty : (summary?.excludedGpus ?? 0);
  const total = hasTelemetry ? derived.usable : (summary?.totalGpus ?? 0);
  const idle = hasTelemetry ? derived.idle : (summary?.idleGpus ?? 0);
  const active = hasTelemetry ? derived.busy : (summary?.activeGpus ?? 0);
  const vramPct = percentOf(summary?.usedVramMiB, summary?.totalVramMiB);
  const powerW = summary?.totalPowerW ?? 0;
  const powerLimitW = summary?.totalPowerLimitW ?? 0;
  const powerPct = percentOf(powerW, powerLimitW);
  const pw = splitWatts(powerW);
  const pl = splitWatts(powerLimitW);
  const hot = derived.hottest;
  const tLevel = tempLevel(hot?.temp ?? null);
  const cpuPct = percentOf(summary?.usedCores, summary?.totalCores);
  const memPct = percentOf(summary?.usedMemBytes, summary?.totalMemBytes);

  return (
    <section
      aria-label="集群概览"
      className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line shadow-card sm:grid-cols-3 xl:grid-cols-6"
    >
      <Stat
        icon={IdleGlyph}
        label="空闲 GPU"
        value={<span className={idle > 0 ? "text-ok" : undefined}>{idle}</span>}
        unit={`/ ${total} 张`}
        caption={
          total === 0
            ? "暂无 GPU"
            : `${idle > 0 ? "可立即分配" : "可用卡均已占用"}${excludedCount > 0 ? `，${excludedCount} 张故障屏蔽` : ""}`
        }
        title="无计算进程、进程级 SM/显存带宽 ≤ 5%、显存 ≤ 500 MiB 且未被排除的 GPU；故障屏蔽卡不计入总数"
      />
      <Stat
        icon={Activity}
        label="平均算力"
        value={Math.round(derived.avgUtil)}
        unit="%"
        caption={
          derived.zombie + derived.rogue > 0
            ? `${active}/${total} 忙碌${derived.zombie ? `，${derived.zombie} 僵尸` : ""}${derived.rogue ? `，${derived.rogue} 野进程` : ""}`
            : `${active} / ${total} 张忙碌`
        }
        captionClass={derived.zombie + derived.rogue > 0 ? "text-warn" : undefined}
        title="可用 GPU 的平均算力（取进程级 SM/显存带宽，无 pmon 时取设备利用率）；忙碌 = 有计算进程或进程 SM/显存带宽 ≥ 30%；僵尸 = 占显存但 30 分钟无算力；野进程 = 未经 Slurm 占卡"
      />
      <Stat
        icon={HardDrive}
        label="显存"
        value={formatMiB(summary?.usedVramMiB ?? 0, 0)}
        unit={`/ ${formatMiB(summary?.totalVramMiB ?? 0, 0)} GiB`}
        caption={`已占用 ${Math.round(vramPct)}%`}
        captionClass={vramPct >= VRAM_FULL_PCT ? "text-warn" : undefined}
      />
      <Stat
        icon={Zap}
        label="GPU 功耗"
        value={pw.value}
        unit={pw.unit}
        caption={powerLimitW > 0 ? `上限 ${pl.value} ${pl.unit}（${Math.round(powerPct)}%）` : "无功耗读数"}
        captionClass={powerPct >= 90 ? "text-warn" : undefined}
      />
      <Stat
        icon={tLevel === "hot" ? Flame : Thermometer}
        label="最高温度"
        value={
          <span className={tLevel === "hot" ? "text-crit" : tLevel === "warm" ? "text-warn" : undefined}>
            {hot ? Math.round(hot.temp) : "-"}
          </span>
        }
        unit="°C"
        caption={
          !hot
            ? "暂无温度读数"
            : tLevel === "hot"
              ? `${hot.node} GPU ${hot.index} 过热`
              : tLevel === "warm"
                ? `${hot.node} GPU ${hot.index}`
                : `全部低于 ${TEMP_WARM_C}°C`
        }
        captionClass={tLevel === "hot" ? "text-crit" : tLevel === "warm" ? "text-warn" : undefined}
        title={`≥ ${TEMP_WARM_C}°C 偏高，≥ ${TEMP_HOT_C}°C 过热（可能降频）`}
      />
      <Stat
        icon={Server}
        label="在线主机"
        value={summary?.onlineNodes ?? 0}
        unit={`/ ${summary?.totalNodes ?? 0} 台`}
        caption={`CPU ${Math.round(cpuPct)}% / 内存 ${Math.round(memPct)}%`}
        title="宿主机 CPU 与内存的整体占用"
      />
    </section>
  );
}, sameFleetSummaryProps);
