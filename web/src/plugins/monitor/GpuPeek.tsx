import { useEffect, useSyncExternalStore, type ComponentType, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "motion/react";
import { Fan, Flame, Gauge, Hourglass, Terminal, Thermometer, Zap } from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { formatDuration, formatMiB } from "../../lib/format";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { NodeSnapshot } from "../../types";
import { GpuTank } from "./GpuMatrix";
import { gpuView, LEVEL_LABEL, VRAM_CRIT_PCT, VRAM_FULL_PCT } from "./node-state";
import { peekStore } from "./peek-store";

const PEEK_W = 256;

/**
 * Hover peek for a GPU cell — where the fine detail lives (clocks, fan, power cap, processes,
 * idle duration). One overlay for the whole page; it glides between cells on a spring only
 * while the pointer is moving across the matrix. Touch devices use the drawer instead.
 */
export function GpuPeek({ nodes, now }: { nodes: NodeSnapshot[]; now: number }) {
  const target = useSyncExternalStore(peekStore.subscribe, peekStore.get, peekStore.get);

  // Anchors are viewport coordinates: any scroll invalidates them.
  useEffect(() => {
    if (!target) return;
    const hide = () => peekStore.hide(true);
    window.addEventListener("scroll", hide, { passive: true, capture: true });
    window.addEventListener("resize", hide);
    return () => {
      window.removeEventListener("scroll", hide, { capture: true });
      window.removeEventListener("resize", hide);
    };
  }, [target]);

  const node = target ? nodes.find((n) => n.id === target.nodeId) : undefined;
  const gpu = node && target ? node.gpus.find((g) => g.index === target.index) : undefined;

  let x = 0;
  let y = 0;
  let below = false;
  if (target) {
    const vw = window.innerWidth;
    x = Math.max(PEEK_W / 2 + 8, Math.min(vw - PEEK_W / 2 - 8, target.rect.left + target.rect.width / 2));
    below = target.rect.top < 250;
    y = below ? target.rect.bottom + 8 : target.rect.top - 8;
  }

  const v = gpu ? gpuView(gpu) : null;
  const procs = gpu?.processes ?? [];
  const idleMs = gpu?.idleSince ? Math.max(0, now - gpu.idleSince) : 0;
  const stateText = v ? (v.idle ? "空闲" : LEVEL_LABEL[v.level]) : "";

  return createPortal(
    <AnimatePresence>
      {target && node && gpu && v && (
        <motion.div
          key="gpu-peek"
          className="pointer-events-none fixed left-0 top-0 z-[35]"
          initial={{ opacity: 0, x, y, scale: 0.97 }}
          animate={{ opacity: 1, x, y, scale: 1 }}
          exit={{ opacity: 0, scale: 0.97, transition: { duration: 0.1 } }}
          transition={{ x: spring.peek, y: spring.peek, scale: spring.pop, opacity: { duration: 0.12 } }}
        >
          <div
            role="tooltip"
            className={cn(
              "-translate-x-1/2 rounded-xl border border-line-strong bg-raised p-3 text-[11.5px] shadow-pop",
              !below && "-translate-y-full"
            )}
            style={{ width: PEEK_W }}
          >
            {/* Identity */}
            <div className="flex items-start gap-2.5">
              <GpuTank
                memPct={v.memPct}
                level={v.level}
                idle={v.idle}
                vramFull={v.vramFull}
                hot={v.hot}
                className="h-9 w-6 shrink-0"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="truncate text-[12.5px] font-semibold text-ink">
                    GPU {gpu.index} · {v.model}
                  </span>
                  <span className={cn("shrink-0 text-[11px] font-medium", v.idle ? "text-ok" : "text-ink-2")}>{stateText}</span>
                </div>
                <div className="mt-0.5 truncate text-[11px] text-ink-3">{node.name}</div>
              </div>
            </div>

            {/* Load + memory */}
            <div className="mt-3 space-y-2">
              <div>
                <div className="mb-1 flex items-baseline justify-between">
                  <span className="text-ink-3">算力</span>
                  <span className="font-medium tabular-nums text-ink">{v.util}%</span>
                </div>
                <MetricBar percent={v.util} tone="load" label="算力利用率" />
              </div>
              <div>
                <div className="mb-1 flex items-baseline justify-between">
                  <span className="text-ink-3">显存</span>
                  <span className={cn("tabular-nums", v.vramFull ? "text-warn" : "text-ink")}>
                    {formatMiB(gpu.memUsedMiB)} / {formatMiB(gpu.memTotalMiB, 0)} GiB
                    <span className="ml-1 text-ink-3">{Math.round(v.memPct)}%</span>
                  </span>
                </div>
                <MetricBar percent={v.memPct} tone="auto" warnAt={VRAM_FULL_PCT} critAt={VRAM_CRIT_PCT} label="显存占用" />
              </div>
            </div>

            {/* Vitals grid */}
            <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-line pt-2.5">
              <Vital icon={v.hot ? Flame : Thermometer} label="温度" tone={v.hot ? "crit" : v.warm ? "warn" : undefined}>
                {v.tempC !== null ? `${v.tempC}°C` : "-"}
              </Vital>
              <Vital icon={Zap} label="功耗">
                {gpu.powerW !== null ? Math.round(gpu.powerW) : "-"}
                {gpu.powerLimitW ? <span className="text-ink-4">/{Math.round(gpu.powerLimitW)}W</span> : "W"}
              </Vital>
              <Vital icon={Gauge} label="核心频率">
                {gpu.clockGrMHz !== null ? `${Math.round(gpu.clockGrMHz)} MHz` : "-"}
              </Vital>
              <Vital icon={Fan} label="风扇">
                {gpu.fanPct !== null ? `${Math.round(gpu.fanPct)}%` : "-"}
              </Vital>
            </dl>

            {/* Who is using it */}
            {procs.length > 0 ? (
              <ul className="mt-2.5 space-y-1 border-t border-line pt-2.5">
                {procs.slice(0, 3).map((p) => (
                  <li key={`${p.pid}-${p.name}`} className="flex items-center gap-1.5">
                    <Terminal className="size-3 shrink-0 text-ink-4" />
                    <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-ink-2">{p.name}</span>
                    <span className="shrink-0 tabular-nums text-ink-3">{formatMiB(p.usedMiB)} GiB</span>
                  </li>
                ))}
                {procs.length > 3 && <li className="text-ink-4">另有 {procs.length - 3} 个进程 · 点击卡片查看</li>}
              </ul>
            ) : v.idle ? (
              <div className="mt-2.5 flex items-center gap-1.5 border-t border-line pt-2.5 text-ok">
                <Hourglass className="size-3 shrink-0" />
                已空闲 <span className="tabular-nums">{formatDuration(idleMs)}</span> · 可直接使用
              </div>
            ) : (
              <div className="mt-2.5 border-t border-line pt-2.5 text-ink-4">未检测到计算进程</div>
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>,
    document.body
  );
}

function Vital({
  icon: Icon,
  label,
  tone,
  children,
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  tone?: "warn" | "crit";
  children: ReactNode;
}) {
  return (
    <div className="flex min-w-0 items-center gap-1.5" title={label}>
      <dt className="sr-only">{label}</dt>
      <Icon className={cn("size-3 shrink-0", tone === "crit" ? "text-crit" : tone === "warn" ? "text-warn" : "text-ink-4")} />
      <dd className={cn("truncate tabular-nums", tone === "crit" ? "text-crit" : tone === "warn" ? "text-warn" : "text-ink-2")}>
        {children}
      </dd>
    </div>
  );
}
