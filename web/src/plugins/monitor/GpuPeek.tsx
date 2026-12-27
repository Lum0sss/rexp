import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ComponentType, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowRightLeft,
  Ban,
  Fan,
  Flame,
  Gauge,
  Ghost,
  Hourglass,
  Layers,
  Terminal,
  Thermometer,
  Undo2,
  User,
  UserX,
  Wrench,
  Zap,
} from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { gpuRole, slurmIndexText, type GpuRole } from "../../lib/fleet";
import { formatDuration, formatMiB } from "../../lib/format";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { ExternalThreshold, GpuPreemptionOverlay, NodeSnapshot } from "../../types";
import { describeGpuBorrow } from "../jobs/preemption-model";
import { GpuVramBar } from "./GpuMatrix";
import {
  externalThresholdText,
  gpuStateWord,
  gpuView,
  sortedGpus,
  VRAM_CRIT_PCT,
  VRAM_FULL_PCT,
  type GpuView,
} from "./node-state";
import { peekStore } from "./peek-store";

const PEEK_W = 268;
/** Viewport margin the peek never crosses. */
const EDGE = 8;

/**
 * Hover peek for a GPU cell — where the fine detail lives (who holds it, clocks, fan, power cap,
 * processes, idle duration). One overlay for the whole page; it glides between cells on a spring
 * only while the pointer is moving across the matrix. Touch devices use the drawer instead.
 */
export function GpuPeek({
  nodes,
  now,
  externalThreshold,
}: {
  nodes: NodeSnapshot[];
  now: number;
  /** Hub's external-process availability threshold (`MonitorSnapshot.externalThreshold`). */
  externalThreshold?: ExternalThreshold;
}) {
  const target = useSyncExternalStore(peekStore.subscribe, peekStore.get, peekStore.get);
  const boxRef = useRef<HTMLDivElement>(null);
  const [boxH, setBoxH] = useState(0);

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
  // sortedGpus: a shielded placeholder cell (masked card the hub left out) has a peek too.
  const gpu = node && target ? sortedGpus(node).find((g) => g.index === target.index) : undefined;

  const v = gpu ? gpuView(gpu) : null;
  const role = gpu ? gpuRole(gpu) : null;
  const procs = gpu?.processes ?? [];
  const idleMs = gpu?.idleSince ? Math.max(0, now - gpu.idleSince) : 0;
  const faulty = v?.mask === "fault";

  // Measure the real height after each render (content varies: fault card vs process list) so
  // the placement below can clamp it inside the viewport. Converges in one extra pass at most.
  useLayoutEffect(() => {
    const h = boxRef.current?.offsetHeight ?? 0;
    if (h > 0 && Math.abs(h - boxH) > 1) setBoxH(h);
  });

  let x = 0;
  let y = 0;
  let below = false;
  if (target) {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const h = boxH || (faulty ? 170 : 330);
    x = Math.max(PEEK_W / 2 + EDGE, Math.min(vw - PEEK_W / 2 - EDGE, target.rect.left + target.rect.width / 2));
    const spaceAbove = target.rect.top - EDGE * 2;
    const spaceBelow = vh - target.rect.bottom - EDGE * 2;
    // Prefer above (the pointer comes from below the matrix header); flip only when it does not fit.
    below = spaceAbove < h && spaceBelow > spaceAbove;
    if (below) {
      // y = top edge: never past the bottom of the viewport, never above its top.
      y = Math.max(EDGE, Math.min(target.rect.bottom + EDGE, vh - EDGE - h));
    } else {
      // y = bottom edge (the box is shifted up by its own height): keep the top edge on screen.
      y = Math.min(vh - EDGE, Math.max(target.rect.top - EDGE, h + EDGE));
    }
  }

  return createPortal(
    <AnimatePresence>
      {target && node && gpu && v && role && (
        <motion.div
          key="gpu-peek"
          className="pointer-events-none fixed left-0 top-0 z-[35]"
          initial={{ opacity: 0, x, y, scale: 0.97 }}
          animate={{ opacity: 1, x, y, scale: 1 }}
          exit={{ opacity: 0, scale: 0.97, transition: { duration: 0.1 } }}
          transition={{ x: spring.peek, y: spring.peek, scale: spring.pop, opacity: { duration: 0.12 } }}
        >
          <div
            ref={boxRef}
            role="tooltip"
            data-testid="gpu-peek"
            className={cn(
              "-translate-x-1/2 rounded-xl border border-line-strong bg-raised p-3 text-[11.5px] shadow-pop",
              !below && "-translate-y-full"
            )}
            style={{ width: PEEK_W }}
          >
            {/* Identity */}
            <div className="flex items-start gap-2.5">
              <GpuVramBar
                memPct={v.memPct}
                level={v.level}
                idle={v.idle}
                light={v.light}
                vramFull={v.vramFull}
                hot={v.hot}
                mask={v.mask}
                rogue={v.rogue}
                zombie={v.zombie}
                borrow={v.borrow}
                marks
                className="h-10 w-7 shrink-0"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="truncate text-[12.5px] font-semibold text-ink">
                    GPU {gpu.index}<span className="ml-1.5 font-medium text-ink-2">{v.model}</span>
                  </span>
                  <span className={cn("shrink-0 text-[11px] font-medium", stateTone(v))}>{gpuStateWord(v)}</span>
                </div>
                <div className="mt-0.5 flex min-w-0 items-center gap-1.5 text-[11px] text-ink-3">
                  <span className="truncate">{node.name}</span>
                  <span className="shrink-0 tabular-nums text-ink-4" title="物理序号 / Slurm GRES 序号">
                    物理 #{gpu.index} / Slurm {slurmIndexText(gpu)}
                  </span>
                </div>
              </div>
            </div>

            <OwnerBlock role={role} v={v} preemption={gpu.preemption} thresholdText={externalThresholdText(externalThreshold)} />

            {!faulty && (
              <>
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
                    {gpu.pstate ? <span className="text-ink-4"> / {gpu.pstate}</span> : null}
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
                        <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-ink-2">
                          {p.name}
                          {p.user ? <span className="text-ink-4"> / {p.user}</span> : null}
                        </span>
                        <span className="shrink-0 tabular-nums text-ink-3">{formatMiB(p.usedMiB)} GiB</span>
                      </li>
                    ))}
                    {procs.length > 3 && <li className="text-ink-4">另有 {procs.length - 3} 个进程，点击卡片查看</li>}
                  </ul>
                ) : v.idle ? (
                  <div className="mt-2.5 flex items-center gap-1.5 border-t border-line pt-2.5 text-ok">
                    <Hourglass className="size-3 shrink-0" />
                    已空闲 <span className="tabular-nums">{formatDuration(idleMs)}</span>，可直接使用
                  </div>
                ) : (
                  <div className="mt-2.5 border-t border-line pt-2.5 text-ink-4">未检测到计算进程</div>
                )}
              </>
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>,
    document.body
  );
}

function stateTone(v: GpuView): string {
  if (v.mask === "fault") return "text-crit";
  if (v.mask === "manual") return "text-ink-2";
  if (v.zombie || v.rogue) return "text-warn";
  if (v.borrow) return "text-accent";
  if (v.light) return "text-ink-2";
  if (v.idle) return "text-ok";
  return "text-ink-2";
}

/** Ownership / scheduling line: the answer to "who holds this card and can I get it?". */
function OwnerBlock({
  role,
  v,
  preemption,
  thresholdText,
}: {
  role: GpuRole;
  v: GpuView;
  preemption?: GpuPreemptionOverlay | null;
  thresholdText: string;
}) {
  const rows: Array<{ key: string; icon: ComponentType<{ className?: string }>; tone: string; text: ReactNode }> = [];
  // A fault-masked card never shows a (stale) borrow overlay — same rule as the matrix cell mark.
  const borrow = v.borrow ? describeGpuBorrow(preemption) : null;
  if (role.mask === "fault") {
    rows.push({
      key: "fault",
      icon: Wrench,
      tone: "text-crit",
      text: (
        <>
          故障屏蔽 <span className="font-mono text-ink-3">{role.reasonText}</span>，不参与调度与告警，不会自动恢复
        </>
      ),
    });
  } else if (role.mask === "manual") {
    rows.push({
      key: "manual",
      icon: Ban,
      tone: "text-ink-2",
      text: (
        <>
          已手动排除{role.reasonText ? <>（<span className="font-mono text-ink-3">{role.reasonText}</span>）</> : null}，在主机详情中恢复调度
        </>
      ),
    });
  }
  if (role.job) {
    rows.push({
      key: "job",
      icon: Layers,
      tone: "text-ink",
      text: (
        <>
          Slurm 作业 <span className="font-mono">#{role.job.id}</span> <span className="font-medium">{role.job.name}</span>
          {role.job.user ? <span className="text-ink-3">（{role.job.user}）</span> : null}
        </>
      ),
    });
  }
  if (role.rogue) {
    rows.push({
      key: "rogue",
      icon: UserX,
      tone: "text-warn",
      text: (
        <>
          野进程{role.rogueUser ? <span className="text-ink-2">（{role.rogueUser}）</span> : null}
          {role.roguePids.length ? <>，<span className="font-mono text-ink-3">PID {role.roguePids.join(", ")}</span></> : null}
          <span className="block text-ink-3">未经 Slurm 占卡，退出后自动恢复调度</span>
        </>
      ),
    });
  }
  if (role.lightOccupied) {
    // Neutral information, not a warning: the card stays schedulable.
    rows.push({
      key: "light",
      icon: User,
      tone: "text-ink-3",
      text: (
        <span data-testid="peek-light" title={`可用阈值：${thresholdText}`}>
          <span className="font-medium text-ink-2">轻占用</span>
          {role.freeMiB !== null ? (
            <>
              {"，剩 "}
              <span className="tabular-nums text-ink-2">{formatMiB(role.freeMiB)}</span> GiB
            </>
          ) : null}
          {role.lightProcess || role.lightPids.length ? (
            <span className="font-mono text-ink-3">
              {"，"}
              {role.lightProcess ?? "进程"}
              {role.lightPids.length ? ` (PID ${role.lightPids.join(", ")})` : ""}
            </span>
          ) : null}
          {role.lightUser ? <span className="text-ink-3"> / {role.lightUser}</span> : null}
          <span className="block text-ink-3">达可用阈值，允许 Slurm 调度（不触发无感借卡）</span>
        </span>
      ),
    });
  }
  if (v.zombie) {
    rows.push({
      key: "zombie",
      icon: Ghost,
      tone: "text-warn",
      text: (
        <>
          僵尸卡：算力 0% 已 <span className="tabular-nums">{v.stalledMinutes}</span> 分钟，显存仍被占用
        </>
      ),
    });
  }
  if (borrow) {
    const returning = borrow.badge.kind === "reclaiming";
    rows.push({
      key: "borrow",
      icon: returning ? Undo2 : ArrowRightLeft,
      tone: "text-accent",
      text: (
        <span data-testid="peek-borrow">
          {returning ? "正在归还：冻结借卡任务 " : "借卡运行："}
          <span className="font-medium text-ink">{borrow.borrower}</span>
          {borrow.borrowerId && borrow.borrowerId !== borrow.borrower ? (
            <span className="whitespace-nowrap font-mono text-ink-3"> {borrow.borrowerId}</span>
          ) : null}
          <span className="block text-ink-3">
            {borrow.ownerJobId ? (
              <>
                原作业 <span className="font-mono text-ink-2">#{borrow.ownerJobId}</span>
                {borrow.idle ? <> 已空载 <span className="tabular-nums text-ink-2">{borrow.idle}</span></> : null}
              </>
            ) : (
              "借用空闲卡"
            )}
            {borrow.lastReclaim ? (
              <>
                {"，上次归还 "}
                <span className="tabular-nums text-ink-2">{borrow.lastReclaim}</span>
              </>
            ) : null}
          </span>
          <span className="block text-ink-4">原任务调用 CUDA 或新 Slurm 作业到达时自动冻结归还</span>
        </span>
      ),
    });
  }
  if (!rows.length) return null;
  return (
    <ul className="mt-2.5 space-y-1 rounded-lg bg-surface-2 px-2 py-1.5 ring-1 ring-inset ring-line">
      {rows.map((r) => (
        <li key={r.key} className="flex items-start gap-1.5 leading-snug">
          <r.icon className={cn("mt-[2px] size-3 shrink-0", r.tone)} />
          <span className="min-w-0 text-ink-2">{r.text}</span>
        </li>
      ))}
    </ul>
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
