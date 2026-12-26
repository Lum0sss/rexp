import React, { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  CircleCheck,
  Info,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  ShieldX,
  Stethoscope,
  TriangleAlert,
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
    label: () => "全部检查通过 · 显存、链路与降频标记正常",
    icon: ShieldCheck,
    box: "border-ok/25 bg-ok/[0.05]",
    iconCls: "text-ok",
  },
  warn: {
    label: (n) => `发现 ${n} 项警告 · 建议关注`,
    icon: ShieldAlert,
    box: "border-warn/30 bg-warn/[0.05]",
    iconCls: "text-warn",
  },
  critical: {
    label: (n) => `发现严重硬件异常 · 共 ${n} 项`,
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

/** Throttle masks that mean "nothing is throttling" (none / GPU idle). */
const BENIGN_THROTTLE = new Set(["", "-", "0x0", "0x0000000000000000", "0x0000000000000001", "0x1"]);

/** PCIe link drawn as filled / total segments: degradation is visible without reading numbers. */
function LinkGauge({ label, cur, max }: { label: string; cur: number | null; max: number | null }) {
  const total = Math.max(1, Math.min(16, max ?? cur ?? 1));
  const filled = Math.max(0, Math.min(total, cur ?? 0));
  const degraded = cur !== null && max !== null && cur < max;
  const segments = label === "x" ? Math.min(total, 8) : total;
  const filledSegs = label === "x" ? Math.round((filled / total) * segments) : filled;
  return (
    <div className="min-w-0">
      <div className="flex items-baseline gap-1 text-[12px] tabular-nums">
        <span className={cn("font-medium", degraded ? "text-warn" : "text-ink")}>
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
            className={cn("h-1.5 flex-1 rounded-[2px]", i < filledSegs ? (degraded ? "bg-warn" : "bg-load") : "bg-surface-4")}
          />
        ))}
      </div>
    </div>
  );
}

function GpuHealthRow({ g }: { g: HealthGpuInfo }) {
  const throttle = (g.throttleHex || "").toLowerCase();
  const throttled = !BENIGN_THROTTLE.has(throttle);
  const ecc = Boolean(g.eccMode && /enabled/i.test(g.eccMode));
  return (
    <li className="grid grid-cols-2 gap-x-4 gap-y-3 py-3 sm:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] sm:items-center">
      <div className="col-span-2 min-w-0 sm:col-span-1">
        <div className="flex items-center gap-2">
          <span className="shrink-0 text-[12.5px] font-medium text-ink">GPU {g.index}</span>
          <span className="truncate text-[12px] text-ink-3" title={g.name}>
            {g.name}
          </span>
        </div>
        <div className="mt-1 truncate font-mono text-[10.5px] text-ink-4">{g.pciBusId}</div>
      </div>
      <div className="min-w-0">
        <div className="mb-1 text-[11px] text-ink-3">PCIe 代数</div>
        <LinkGauge label="gen" cur={g.pcieGenCur} max={g.pcieGenMax} />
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
          mono
          title={throttled ? "存在降频原因标记" : "无降频"}
        >
          {g.throttleHex || "-"}
        </Pill>
      </div>
    </li>
  );
}

export const HealthTab: React.FC<{ node: NodeSnapshot }> = ({ node }) => {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [localReport, setLocalReport] = useState<HealthReport | null>(null);

  const report = localReport ?? node.health;
  const supported = Boolean(node.ssh && !node.noGpu && node.accelerator === "nvidia");

  const runCheck = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runHealthCheck(node.id);
      setLocalReport(res.report);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const meta = report ? STATUS_META[report.status] : null;

  return (
    <div className="space-y-4">
      {/* What it does + the one action */}
      <section className="flex flex-col gap-3 rounded-xl border border-line p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <h3 className="flex items-center gap-2 text-[13px] font-semibold text-ink">
            <Stethoscope className="size-4 text-ink-3" />
            GPU 硬件体检
          </h3>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-3">
            只读检查 ECC、显存行重映射、页退役、PCIe 链路与降频标记，约数秒完成，不影响正在运行的任务。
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
          该节点没有 NVIDIA 采集通道（无卡节点或模拟节点），无法执行硬件体检。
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
            <span className="min-w-0 flex-1 font-medium">{meta.label(report.findings.length)}</span>
            <span className="text-[11.5px] tabular-nums text-ink-3">检测于 {formatTime(report.checkedAt)}</span>
          </div>

          {report.findings.length > 0 && (
            <ul className="space-y-1.5">
              {report.findings.map((f, i) => {
                const fm = FINDING_META[f.severity];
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

          {report.gpus.length > 0 && (
            <section className="rounded-xl border border-line px-3.5">
              <ul className="divide-y divide-line">
                {report.gpus.map((g) => (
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
