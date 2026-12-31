import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  CircleCheck,
  Info,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  ShieldX,
  Moon,
  Stethoscope,
  TriangleAlert,
  Wrench,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { Pill } from "../../components/ui/Pill";
import { api } from "../../lib/api";
import { formatTime } from "../../lib/format";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { HealthFinding, HealthGpuInfo, HealthReport, NodeSnapshot } from "../../types";

// Shares the app tokens: text stays ink (legible in dark and light); colour lives on icons,
// hairlines and a faint tint — never on body text alone.
const STATUS_META: Record<
  HealthReport["status"],
  { label: (n: number) => string; icon: React.ComponentType<{ className?: string }>; box: string; iconCls: string }
> = {
  healthy: {
    label: () => "全部检查通过：显存、链路与降频标记正常",
    icon: ShieldCheck,
    box: "border-ok/25 bg-ok/[0.05]",
    iconCls: "text-ok",
  },
  warn: {
    label: (n) => `发现 ${n} 项警告，建议关注`,
    icon: ShieldAlert,
    box: "border-warn/30 bg-warn/[0.05]",
    iconCls: "text-warn",
  },
  critical: {
    label: (n) => `发现严重硬件异常，共 ${n} 项`,
    icon: ShieldX,
    box: "border-crit/35 bg-crit/[0.05]",
    iconCls: "text-crit",
  },
};

const FINDING_META: Record<
  HealthFinding["severity"],
  { label: string; icon: React.ComponentType<{ className?: string }>; cls: string; iconCls: string }
> = {
  critical: { label: "严重", icon: ShieldX, cls: "border-crit/30 bg-crit/[0.04]", iconCls: "text-crit" },
  warn: { label: "警告", icon: TriangleAlert, cls: "border-warn/25 bg-warn/[0.04]", iconCls: "text-warn" },
  info: { label: "提示", icon: Info, cls: "border-line bg-surface-2", iconCls: "text-ink-3" },
};

/** Unknown status / severity from a newer hub: render as the cautious middle tier, never crash. */
function statusMeta(status: string) {
  return STATUS_META[status as HealthReport["status"]] ?? STATUS_META.warn;
}
function findingMeta(severity: string) {
  return FINDING_META[severity as HealthFinding["severity"]] ?? FINDING_META.info;
}

/**
 * Same rule as the hub (health_probe.py `_THROTTLE_WARN_MASK = 0xE8`): only hardware slowdown,
 * thermal slowdown and power-brake bits warn. GPU idle (0x01), application clocks (0x02) and the
 * everyday software power cap (0x04) are normal operation — never a yellow badge.
 */
export const THROTTLE_WARN_MASK = 0xe8;
const THROTTLE_BITS: Array<[number, string]> = [
  [0x01, "GPU 空闲"],
  [0x02, "应用时钟设定"],
  [0x04, "软件功耗墙"],
  [0x08, "硬件降速"],
  [0x10, "同步加速"],
  [0x20, "软件温控降频"],
  [0x40, "硬件温控降频"],
  [0x80, "硬件功耗制动"],
];

/** Low 16 bits of an nvidia-smi `clocks_throttle_reasons.active` hex mask (null = not a hex mask). */
export function throttleBits(hex: string | null | undefined): number | null {
  const m = /^0x([0-9a-f]+)$/i.exec(String(hex ?? "").trim());
  return m ? parseInt(m[1].slice(-4), 16) : null;
}

function throttleText(bits: number | null): string {
  if (bits === null) return "无降频读数";
  const names = THROTTLE_BITS.filter(([b]) => (bits & b) !== 0).map(([, n]) => n);
  return names.length ? names.join(" / ") : "无降频";
}

/** Concise human label for the primary throttle pill (full hex mask stays in tooltip / subtext). */
export function throttleLabel(bits: number | null, hex?: string | null): string {
  if (bits === null) return hex?.trim() || "-";
  if ((bits & THROTTLE_WARN_MASK) !== 0) return "降频告警";
  if (bits === 0) return "无降频";
  if (bits === 0x01) return "空载正常";
  const nonIdle = THROTTLE_BITS.filter(([b]) => b !== 0x01 && (bits & b) !== 0).map(([, n]) => n);
  return nonIdle.length ? nonIdle.join(" / ") : "运行正常";
}

/** PCIe link drawn as filled / total segments: degradation is visible without reading numbers. */
function LinkGauge({
  label,
  cur,
  max,
  powerSaving = false,
}: {
  label: "gen" | "x";
  cur: number | null;
  max: number | null;
  /** Link trained down because the card idles (P8) — expected; drawn neutral, never as a warning. */
  powerSaving?: boolean;
}) {
  const total = Math.max(1, Math.min(16, max ?? cur ?? 1));
  const filled = Math.max(0, Math.min(total, cur ?? 0));
  const lower = cur !== null && max !== null && cur < max;
  const degraded = lower && !powerSaving;
  const segments = label === "x" ? Math.min(total, 8) : total;
  const filledSegs = label === "x" ? Math.round((filled / total) * segments) : filled;
  return (
    <div className="min-w-0" data-pcie-state={degraded ? "degraded" : lower ? "power-saving" : "optimal"}>
      <div className="flex items-baseline gap-1 text-[12px] tabular-nums">
        <span className={cn("font-medium", degraded ? "text-warn" : lower ? "text-ink-2" : "text-ink")}>
          {label === "x" ? "x" : "Gen"}
          {cur ?? "?"}
        </span>
        <span className="text-ink-4">/ {max ?? "?"}</span>
        {degraded && <TriangleAlert className="size-3 self-center text-warn" aria-label="低于最大协商速率" />}
      </div>
      <div className="mt-1 flex gap-[2px]">
        {Array.from({ length: segments }, (_, i) => (
          <span
            key={i}
            className={cn(
              "h-1.5 flex-1 rounded-[2px]",
              i < filledSegs ? (degraded ? "bg-warn" : lower ? "bg-ink-3" : "bg-load") : "bg-surface-4"
            )}
          />
        ))}
      </div>
    </div>
  );
}

function isPowerSaving(g: HealthGpuInfo): boolean {
  return Boolean(g.pciePowerSaving) || g.pcieStatus === "idle_power_saving";
}

function GpuHealthRow({ g }: { g: HealthGpuInfo }) {
  const bits = throttleBits(g.throttleHex);
  const throttled = bits !== null && (bits & THROTTLE_WARN_MASK) !== 0;
  const ecc = Boolean(g.eccMode && /enabled/i.test(g.eccMode));
  const powerSaving = isPowerSaving(g);
  const reason = g.excludedReason || "hardware_fault";
  return (
    <li
      data-gpu-index={g.index}
      data-excluded={g.excluded ? "true" : undefined}
      className="grid grid-cols-2 gap-x-4 gap-y-3 py-3 sm:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] sm:items-center"
    >
      <div className={cn("col-span-2 min-w-0 sm:col-span-1", g.excluded && "opacity-60")}>
        <div className="flex items-center gap-2">
          <span className="shrink-0 text-[12.5px] font-medium text-ink">GPU {g.index}</span>
          <span className="truncate text-[12px] text-ink-3" title={g.name}>
            {g.name}
          </span>
        </div>
        <div className="mt-1 flex min-w-0 items-center gap-2 font-mono text-[10.5px] text-ink-4">
          <span className="truncate">{g.pciBusId}</span>
          {g.pstate && <span className="shrink-0">{g.pstate}</span>}
        </div>
      </div>

      {g.excluded ? (
        <div className="col-span-2 flex min-w-0 items-start gap-2.5 rounded-lg bg-crit/[0.04] px-3 py-2 ring-1 ring-inset ring-crit/20 sm:col-span-3">
          <Wrench className="mt-px size-3.5 shrink-0 text-crit" />
          <div className="min-w-0 text-[12px]">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <span className="font-medium text-crit">故障屏蔽</span>
              <span className="font-mono text-[11px] text-ink-3">{reason}</span>
            </div>
            <p className="mt-0.5 text-[11.5px] leading-relaxed text-ink-3">
              已在主机配置中屏蔽：不参与 Slurm 调度、空闲统计与健康告警，链路与 ECC 读数不作判定；修复后在「插件与节点」中取消屏蔽。
            </p>
          </div>
        </div>
      ) : (
        <>
          <div className="min-w-0">
            <div className="mb-1 flex items-center gap-1.5 text-[11px] text-ink-3">
              PCIe 代数
              {powerSaving && (
                <Pill
                  tone="standby"
                  icon={Moon}
                  className="h-[18px]"
                  title="空载时 GPU 进入 P8 节能，PCIe 自动降到低速代数；一有负载就会回到最高速率，属正常现象"
                >
                  {g.pstate || "P8"} 空载节能
                </Pill>
              )}
            </div>
            <LinkGauge label="gen" cur={g.pcieGenCur} max={g.pcieGenMax} powerSaving={powerSaving} />
          </div>
          <div className="min-w-0">
            <div className="mb-1 text-[11px] text-ink-3">链路宽度</div>
            <LinkGauge label="x" cur={g.pcieWidthCur} max={g.pcieWidthMax} />
          </div>
          <div className="col-span-2 flex flex-wrap items-center gap-1.5 sm:col-span-1 sm:flex-col sm:items-start">
            <Pill tone={ecc ? "ok" : "neutral"} icon={ecc ? CircleCheck : Info}>
              ECC {g.eccMode || "-"}
            </Pill>
            <Pill
              tone={throttled ? "warn" : "neutral"}
              icon={throttled ? TriangleAlert : CircleCheck}
              mono={bits === null}
              title={`${throttled ? "存在硬件 / 温控降频标记" : "无需关注"}：${throttleText(bits)}${g.throttleHex ? ` (${g.throttleHex})` : ""}`}
            >
              {throttleLabel(bits, g.throttleHex)}
            </Pill>
            {throttled && g.throttleHex && (
              <span className="max-w-full truncate font-mono text-[10px] text-ink-4" title={g.throttleHex}>
                {g.throttleHex}
              </span>
            )}
          </div>
        </>
      )}
    </li>
  );
}

export const HealthTab: React.FC<{ node: NodeSnapshot; onChecked?: () => void }> = ({ node, onChecked }) => {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [localReport, setLocalReport] = useState<HealthReport | null>(null);
  // The drawer can switch to another node while a check is in flight (or close entirely):
  // a result may only land on the node it was requested for, and never after unmount.
  const nodeIdRef = useRef(node.id);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    nodeIdRef.current = node.id;
    setLocalReport(null);
    setError(null);
    setRunning(false);
  }, [node.id]);

  // The newer of "what I just ran" and "what the hub has": a refreshed snapshot supersedes a stale local copy.
  const hubReport = node.health ?? null;
  const report = localReport && (!hubReport || (localReport.checkedAt ?? 0) >= (hubReport.checkedAt ?? 0)) ? localReport : hubReport;
  const reportGpus = report?.gpus ?? [];
  const findings = report?.findings ?? [];
  // Mock nodes have no SSH channel but the hub synthesises a read-only report for them.
  const supported = Boolean((node.ssh || node.provider === "mock") && !node.noGpu && node.accelerator === "nvidia");
  const masked = reportGpus.filter((g) => g.excluded).length;
  const idleLinks = reportGpus.filter((g) => !g.excluded && isPowerSaving(g)).length;

  const runCheck = async () => {
    const requestedFor = node.id;
    const current = () => mountedRef.current && nodeIdRef.current === requestedFor;
    setRunning(true);
    setError(null);
    try {
      const res = await api.runHealthCheck(requestedFor);
      if (current()) setLocalReport(res.report);
      // The card badge and the "需关注" filter read node.health from the snapshot: refresh it now.
      if (mountedRef.current) onChecked?.();
    } catch (err) {
      if (current()) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (current()) setRunning(false);
    }
  };

  const meta = report ? statusMeta(report.status) : null;

  return (
    <div className="space-y-4" data-testid="health-tab">
      {/* What it does + the one action */}
      <section className="flex flex-col gap-3 rounded-xl border border-line p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <h3 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <Stethoscope className="size-4 text-ink-3" />
            GPU 硬件体检
          </h3>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-3">
            只读检查 ECC、显存行重映射、退役页、PCIe 链路与硬件 / 温控降频标记，约数秒完成，不影响正在运行的任务。
          </p>
        </div>
        <Button
          variant="primary"
          size="md"
          icon={RefreshCw}
          iconClassName={running ? "opacity-40" : undefined}
          onClick={runCheck}
          disabled={!supported || running}
          className="w-full sm:w-auto"
        >
          {running ? "体检中…" : report ? "重新体检" : "立即体检"}
        </Button>
      </section>

      {!supported && (
        <div className="flex items-start gap-2 rounded-lg border border-line bg-surface-2 px-3.5 py-3 text-[12px] text-ink-3">
          <Info className="mt-px size-4 shrink-0 text-ink-4" />
          该节点没有可用的 NVIDIA SSH 采集通道（无卡节点、仅 Slurm 纳管的节点或非 NVIDIA 加速器），无法执行硬件体检。
        </div>
      )}

      <AnimatePresence initial={false}>
        {error && (
          <motion.div
            key="err"
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={spring.pop}
            className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-3 text-[12px] text-ink-2"
          >
            <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
            <span className="min-w-0 break-words">体检执行失败：{error}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {report && meta ? (
        <motion.div
          key={report.checkedAt}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={spring.pop}
          className="space-y-3"
        >
          <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border px-3.5 py-3 text-[12.5px] text-ink", meta.box)}>
            <meta.icon className={cn("size-[18px] shrink-0", meta.iconCls)} />
            <span className="min-w-0 flex-1">
              <span className="font-medium">{meta.label(findings.filter((f) => f.severity !== "info").length)}</span>
              {(masked > 0 || idleLinks > 0) && (
                <span className="block text-[11.5px] text-ink-3 sm:inline">
                  {masked > 0 && <span className="sm:ml-2">{masked} 张故障屏蔽卡不参与判定</span>}
                  {idleLinks > 0 && (
                    <span className={masked > 0 ? "ml-2" : "sm:ml-2"}>{idleLinks} 张 P8 空载节能（PCIe 降速属正常）</span>
                  )}
                </span>
              )}
            </span>
            <span className="text-[11.5px] tabular-nums text-ink-3">检测于 {formatTime(report.checkedAt)}</span>
          </div>

          {findings.length > 0 && (
            <ul className="space-y-1.5">
              {findings.map((f, i) => {
                const fm = findingMeta(f.severity);
                return (
                  <li key={i} className={cn("flex items-start gap-2.5 rounded-lg border px-3 py-2", fm.cls)}>
                    <fm.icon className={cn("mt-0.5 size-3.5 shrink-0", fm.iconCls)} />
                    <div className="min-w-0 text-[12px]">
                      <span className="mr-2 font-medium text-ink">{fm.label}</span>
                      {f.gpu && <span className="mr-2 font-mono text-[11px] text-ink-3">{f.gpu}</span>}
                      <span className="break-words text-ink-2">{f.message}</span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}

          {reportGpus.length > 0 && (
            <section className="rounded-xl border border-line px-3.5">
              <ul className="divide-y divide-line">
                {reportGpus.map((g) => (
                  <GpuHealthRow key={g.uuid || g.index} g={g} />
                ))}
              </ul>
            </section>
          )}
        </motion.div>
      ) : (
        supported && (
          <div className="rounded-xl border border-dashed border-line-strong py-10 text-center text-[12px] text-ink-3">
            尚未对该节点体检。点击「立即体检」，结果会显示在这里。
          </div>
        )
      )}
    </div>
  );
};
