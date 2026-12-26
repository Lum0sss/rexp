import { memo } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Pause, Play } from "lucide-react";
import { Button } from "../components/ui/Button";
import { StatusDot, type DotTone } from "../components/ui/StatusDot";
import { spring } from "../lib/motion";
import type { StreamStatus } from "../lib/plugin-registry";
import type { MonitoringState } from "../types";

interface MonitoringControlProps {
  status: StreamStatus;
  mode: MonitoringState["mode"] | undefined;
  viewers: number;
  standbyGraceMs: number;
  onPause: () => void;
  onResume: () => void;
}

interface Presentation {
  tone: DotTone;
  text: string;
  short: string;
  active: boolean;
}

function present(status: StreamStatus, always: boolean, viewers: number): Presentation {
  switch (status) {
    case "live":
      return {
        tone: "ok",
        text: `${always ? "常驻采集" : "实时采集"} · ${viewers} 人在看`,
        short: `实时 · ${viewers}`,
        active: true,
      };
    case "connecting":
      return { tone: "warn", text: "正在连接实时推送…", short: "连接中", active: true };
    case "reconnecting":
      return { tone: "warn", text: "推送中断 · 自动重连中", short: "重连中", active: true };
    case "paused":
    case "standby":
      return {
        tone: "standby",
        text: always ? "已暂停刷新 · 服务端常驻采集" : "待机节能 · 无人查看不刷新",
        short: "待机节能",
        active: false,
      };
  }
}

/**
 * Topbar control for on-demand monitoring: says what is happening right now and offers the one
 * action that changes it (pause ↔ resume), with the effect timing in the tooltip. The status dot
 * is static — no pulse — and the label swap is a one-shot transition on state change only.
 * Memoised on primitives so live ticks don't re-render it.
 */
export const MonitoringControl = memo(function MonitoringControl({
  status,
  mode,
  viewers,
  standbyGraceMs,
  onPause,
  onResume,
}: MonitoringControlProps) {
  const always = mode === "always";
  const p = present(status, always, Math.max(1, viewers));
  const graceSec = Math.round(standbyGraceMs / 1000);
  const pauseHint = always
    ? "断开本页实时推送（服务端为常驻采集模式，不会停止）"
    : `断开本页实时推送；若没有其他人在看，约 ${graceSec} 秒后服务端停止 SSH 采集`;

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex h-8 items-center gap-2 rounded-lg border border-line bg-surface pl-2.5 pr-1 transition-colors duration-300"
    >
      <StatusDot tone={p.tone} />
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span
          key={p.text}
          initial={{ opacity: 0, y: 5 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -5 }}
          transition={spring.pop}
          className="whitespace-nowrap text-[12px] font-medium text-ink-2"
        >
          <span className="hidden sm:inline">{p.text}</span>
          <span className="sm:hidden">{p.short}</span>
        </motion.span>
      </AnimatePresence>
      {p.active ? (
        <Button size="xs" variant="ghost" icon={Pause} onClick={onPause} title={pauseHint} aria-label="暂停采集" className="h-6 px-1.5">
          <span className="hidden md:inline">暂停</span>
        </Button>
      ) : (
        <Button
          size="xs"
          variant="live"
          icon={Play}
          onClick={onResume}
          title="重新连接推送并唤醒采集，数秒内恢复刷新"
          aria-label="恢复采集"
          className="h-6 px-1.5"
        >
          <span className="hidden min-[420px]:inline">恢复采集</span>
        </Button>
      )}
    </div>
  );
});
