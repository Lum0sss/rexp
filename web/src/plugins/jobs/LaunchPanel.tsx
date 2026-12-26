import React, { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  BellRing,
  CircleAlert,
  Code2,
  FlaskConical,
  Hourglass,
  Laptop,
  LoaderCircle,
  Rocket,
  Terminal,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyField } from "../../components/ui/CopyButton";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { gpuTypeLabel } from "../../lib/fleet";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { InteractiveSession, JobKind, SubmitJobPayload } from "../../types";
import type { PickResult } from "./CandidateChart";
import {
  CONFIG_PATH_RE,
  effectiveGpuCount,
  IDENT_RE,
  slurmFlags,
  validateName,
  validateWorkdir,
  type PickerState,
} from "./picker";

const MODE_OPTIONS: SegmentedOption<JobKind>[] = [
  { value: "command", label: "任意命令", icon: Terminal, title: "sbatch --wrap 运行一条命令" },
  { value: "interactive", label: "交互开发卡", icon: Laptop, title: "占一张卡给 VS Code Remote-SSH / 终端调试" },
  { value: "experiment", label: "规范实验", icon: FlaskConical, title: "rexp submit 提交登记过的实验版本" },
];

const CPU_OPTIONS: SegmentedOption<string>[] = ["2", "4", "8", "16", "32"].map((v) => ({ value: v, label: v }));
const MEM_OPTIONS: SegmentedOption<string>[] = ["8", "16", "32", "64", "128"].map((v) => ({ value: v, label: `${v}G` }));
const TIME_OPTIONS: SegmentedOption<string>[] = [
  { value: "01:00:00", label: "1h" },
  { value: "04:00:00", label: "4h" },
  { value: "12:00:00", label: "12h" },
  { value: "1-00:00:00", label: "1d" },
  { value: "3-00:00:00", label: "3d" },
];
const DEV_TIME_OPTIONS: SegmentedOption<string>[] = [
  { value: "02:00:00", label: "2h" },
  { value: "04:00:00", label: "4h" },
  { value: "08:00:00", label: "8h" },
  { value: "1-00:00:00", label: "1d" },
];
const DEV_CPU_OPTIONS: SegmentedOption<string>[] = ["2", "4", "8"].map((v) => ({ value: v, label: v }));
const DEV_MEM_OPTIONS: SegmentedOption<string>[] = ["8", "16", "32"].map((v) => ({ value: v, label: `${v}G` }));

const SIGNAL = "B:USR1@120";

const SUBMIT_LABEL: Record<JobKind, string> = { command: "提交作业", interactive: "申请开发卡", experiment: "提交实验" };

interface LaunchPanelProps {
  pick: PickerState;
  result: PickResult;
  isAdmin: boolean;
  schedulerReady: boolean;
  onSubmitted: () => void;
}

/**
 * Launch: mode (segmented) → a few fields → one explicit submit. Resources are preset segments,
 * not free-form dropdowns; the selection summary repeats exactly what the picker will request.
 */
export function LaunchPanel({ pick, result, isAdmin, schedulerReady, onSubmitted }: LaunchPanelProps) {
  const [mode, setMode] = useState<JobKind>("command");
  const [name, setName] = useState("train-job");
  const [command, setCommand] = useState("python train.py --config configs/base.yaml");
  const [workdir, setWorkdir] = useState("");
  const [cpus, setCpus] = useState("8");
  const [mem, setMem] = useState("32");
  const [time, setTime] = useState("12:00:00");
  const [signal, setSignal] = useState(true);
  const [devName, setDevName] = useState("gpu-dev");
  const [devTime, setDevTime] = useState("04:00:00");
  const [devCpus, setDevCpus] = useState("4");
  const [devMem, setDevMem] = useState("16");
  const [project, setProject] = useState("");
  const [version, setVersion] = useState("");
  const [config, setConfig] = useState("configs/base.yaml");
  const [busy, setBusy] = useState(false);
  const [session, setSession] = useState<InteractiveSession | null>(null);

  const need = effectiveGpuCount(pick);
  const flags = slurmFlags(pick);
  const eligible = result.hits.length + result.waiting.length;

  const expCommand = `rexp submit ${project.trim() || "<project>"} ${version.trim() || "<version>"} --config ${config.trim() || "<config.yaml>"}`;
  const expName = project.trim() && version.trim() ? `${project.trim()}-${version.trim()}`.slice(0, 64) : "";

  const errors = useMemo(() => {
    const e: Partial<Record<"name" | "command" | "workdir" | "project" | "version" | "config", string>> = {};
    if (mode === "command") {
      const n = validateName(name);
      if (n) e.name = n;
      if (!command.trim()) e.command = "请填写要运行的命令";
      const w = validateWorkdir(workdir);
      if (w) e.workdir = w;
    } else if (mode === "interactive") {
      const n = validateName(devName);
      if (n) e.name = n;
    } else {
      if (!IDENT_RE.test(project.trim())) e.project = "项目名：字母数字开头，只含 _ . -";
      if (!IDENT_RE.test(version.trim())) e.version = "版本号：字母数字开头，只含 _ . -";
      const c = config.trim();
      if (!c || c.includes("..") || !CONFIG_PATH_RE.test(c)) e.config = "配置路径只含字母数字和 _ . / + -，不含 ..";
      const n = validateName(expName || "x");
      if (n && expName) e.name = n;
    }
    return e;
  }, [mode, name, command, workdir, devName, project, version, config, expName]);

  const blocker = !schedulerReady
    ? "调度器未就绪"
    : !isAdmin
      ? "提交作业需要管理员权限"
      : eligible === 0
        ? "没有任何机器满足选卡条件，提交后永远不会开始"
        : Object.values(errors)[0] ?? null;

  const submit = async () => {
    if (blocker) return;
    setBusy(true);
    setSession(null);
    const base: Omit<SubmitJobPayload, "jobKind" | "name"> = {
      partition: pick.partition,
      nodelist: pick.pin ? [pick.pin] : [],
      excludeNodes: pick.excludeNodes,
      gpuType: pick.gpuType,
      gpuCount: need,
      features: pick.features,
      excludeFeatures: pick.excludeFeatures,
    };
    try {
      if (mode === "interactive") {
        const res = await api.createInteractive({
          ...base,
          name: devName.trim(),
          timeLimit: devTime,
          cpus: Number(devCpus),
          memMb: Number(devMem) * 1024,
        });
        if (res.ok === false) throw new Error(res.message || "申请失败");
        const s = res.details?.interactive ?? null;
        setSession(s);
        toast.push({
          tone: "ok",
          text: `开发卡已申请 · 作业 #${res.jobId ?? "?"}`,
          detail: s?.node ? `分配到 ${s.node}，连接方式见右侧卡片` : "排队中，分配后在作业队列中可见",
        });
      } else {
        const payload: SubmitJobPayload =
          mode === "command"
            ? {
                ...base,
                jobKind: "command",
                name: name.trim(),
                command: command.trim(),
                workdir: workdir.trim() || null,
                cpus: Number(cpus),
                memMb: Number(mem) * 1024,
                timeLimit: time,
                signalBeforeEnd: signal ? SIGNAL : null,
              }
            : {
                ...base,
                jobKind: "experiment",
                name: expName,
                command: expCommand,
                cpus: Number(cpus),
                memMb: Number(mem) * 1024,
                timeLimit: time,
                signalBeforeEnd: signal ? SIGNAL : null,
              };
        const res = await api.submitJob(payload);
        if (res.ok === false) throw new Error(res.message || "提交失败");
        toast.push({
          tone: "ok",
          text: `已提交作业 #${res.jobId ?? "?"}`,
          detail: res.details?.assignedNode ? `Slurm 分配到 ${res.details.assignedNode}` : "已进入队列",
        });
      }
      onSubmitted();
    } catch (err) {
      toast.push({ tone: "crit", text: "提交失败", detail: errorText(err) });
    } finally {
      setBusy(false);
    }
  };

  const best = result.hits[0];

  return (
    <section
      aria-label="发起作业"
      data-testid="launch-panel"
      className="flex min-w-0 flex-col gap-3.5 rounded-xl border border-line bg-surface p-4 shadow-card xl:sticky xl:top-[68px] xl:self-start"
    >
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-[13px] font-semibold text-ink">发起</h2>
        <span className="text-[11px] text-ink-4">条件取自左侧选卡</span>
      </div>
      <Segmented<JobKind> id="launch-mode" ariaLabel="作业类型" value={mode} onChange={setMode} options={MODE_OPTIONS} stretch size="md" />

      {/* What the picker will request — repeated here so the submit is never a surprise. */}
      <div className="rounded-lg bg-surface-2 px-3 py-2.5 ring-1 ring-inset ring-line">
        <div className="flex items-center justify-between gap-2 text-[12px]">
          <span className="text-ink-2">
            <b className="font-semibold text-ink">{need}</b> 张{pick.gpuType ? ` ${gpuTypeLabel(pick.gpuType)}` : " GPU"}
            {pick.features.length > 0 && <span className="text-ink-3"> · 需 {pick.features.join(" + ")}</span>}
          </span>
          <span
            className={cn(
              "shrink-0 text-[11.5px] tabular-nums",
              result.hits.length ? "text-ok" : eligible ? "text-warn" : "text-crit"
            )}
          >
            {result.hits.length ? `${result.hits.length} 台可立即开始` : eligible ? `${eligible} 台需排队` : "无机器满足"}
          </span>
        </div>
        <div className="mt-1 truncate font-mono text-[10.5px] text-ink-3" title={flags.join(" ")}>
          {flags.length ? flags.join(" ") : "无调度约束"}
        </div>
        {best && (
          <div className="mt-1 text-[11px] text-ink-3">
            空闲最多：<span className="text-ink-2">{best.displayName}</span>（{best.available} 张）· 最终由 Slurm 决定落点
          </div>
        )}
      </div>

      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={mode}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -3 }}
          transition={{ duration: 0.14, ease: "easeOut" }}
          className="space-y-3"
        >
          {mode === "command" && (
            <>
              <Field label="作业名" error={errors.name}>
                <TextInput value={name} onChange={setName} placeholder="train-job" invalid={!!errors.name} />
              </Field>
              <Field label="命令" error={errors.command} hint="sbatch --wrap 执行；产物请写到 PLATFORM_ROOT/runs">
                <textarea
                  value={command}
                  onChange={(e) => setCommand(e.target.value)}
                  rows={3}
                  spellCheck={false}
                  className={cn(
                    "w-full resize-y rounded-lg border bg-surface px-2.5 py-2 font-mono text-[12px] leading-relaxed text-ink outline-none transition-colors placeholder:text-ink-4 focus:border-accent/60",
                    errors.command ? "border-crit/50" : "border-line-strong"
                  )}
                />
              </Field>
              <Resources
                cpus={cpus}
                setCpus={setCpus}
                mem={mem}
                setMem={setMem}
                time={time}
                setTime={setTime}
                cpuOptions={CPU_OPTIONS}
                memOptions={MEM_OPTIONS}
                timeOptions={TIME_OPTIONS}
                idPrefix="cmd"
              />
              <SignalToggle on={signal} onToggle={() => setSignal((v) => !v)} />
              <Field label="工作目录" hint="可选 · 绝对路径" error={errors.workdir}>
                <TextInput value={workdir} onChange={setWorkdir} placeholder="/srv/rexp/projects/demo" mono invalid={!!errors.workdir} />
              </Field>
            </>
          )}

          {mode === "interactive" && (
            <>
              <Field label="会话名" error={errors.name}>
                <TextInput value={devName} onChange={setDevName} placeholder="gpu-dev" invalid={!!errors.name} />
              </Field>
              <Resources
                cpus={devCpus}
                setCpus={setDevCpus}
                mem={devMem}
                setMem={setDevMem}
                time={devTime}
                setTime={setDevTime}
                cpuOptions={DEV_CPU_OPTIONS}
                memOptions={DEV_MEM_OPTIONS}
                timeOptions={DEV_TIME_OPTIONS}
                idPrefix="dev"
              />
              <p className="flex items-start gap-1.5 text-[11.5px] leading-relaxed text-ink-3">
                <Hourglass className="mt-0.5 size-3.5 shrink-0 text-ink-4" />
                以占位作业保留所选的卡，到时自动释放；分配成功后给出 VS Code Remote-SSH 与终端连接命令。
              </p>
            </>
          )}

          {mode === "experiment" && (
            <>
              <div className="grid grid-cols-2 gap-2">
                <Field label="项目" error={errors.project}>
                  <TextInput value={project} onChange={setProject} placeholder="qwen3" mono invalid={!!errors.project} />
                </Field>
                <Field label="版本" error={errors.version}>
                  <TextInput value={version} onChange={setVersion} placeholder="v3-sft" mono invalid={!!errors.version} />
                </Field>
              </div>
              <Field label="配置" error={errors.config}>
                <TextInput value={config} onChange={setConfig} placeholder="configs/base.yaml" mono invalid={!!errors.config} />
              </Field>
              <div className="rounded-lg bg-surface-2 px-2.5 py-2 ring-1 ring-inset ring-line">
                <div className="mb-0.5 text-[10.5px] text-ink-4">将执行</div>
                <code className="block truncate font-mono text-[11.5px] text-ink" title={expCommand}>
                  {expCommand}
                </code>
              </div>
              <Resources
                cpus={cpus}
                setCpus={setCpus}
                mem={mem}
                setMem={setMem}
                time={time}
                setTime={setTime}
                cpuOptions={CPU_OPTIONS}
                memOptions={MEM_OPTIONS}
                timeOptions={TIME_OPTIONS}
                idPrefix="exp"
              />
              <SignalToggle on={signal} onToggle={() => setSignal((v) => !v)} />
            </>
          )}
        </motion.div>
      </AnimatePresence>

      <div className="space-y-1.5 border-t border-line pt-3.5">
        <Button
          variant="primary"
          size="md"
          icon={busy ? LoaderCircle : mode === "interactive" ? Code2 : Rocket}
          iconClassName={busy ? "animate-spin" : undefined}
          className="w-full"
          disabled={busy || blocker !== null}
          onClick={() => void submit()}
          data-testid="launch-submit"
        >
          {busy ? "提交中…" : SUBMIT_LABEL[mode]}
        </Button>
        {blocker ? (
          <p className="flex items-center justify-center gap-1 text-[11.5px] text-ink-3">
            <CircleAlert className="size-3.5 shrink-0 text-warn" />
            {blocker}
          </p>
        ) : (
          <p className="text-center text-[11px] text-ink-4">
            {result.hits.length ? "满足条件的空闲卡充足，提交后会立即开始" : "当前没有足够空闲卡，提交后排队等待"}
          </p>
        )}
      </div>

      <AnimatePresence initial={false}>
        {session && (
          <motion.div
            key={session.jobId}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 4 }}
            transition={spring.pop}
            className="space-y-2 rounded-lg border border-ok/30 bg-ok/[0.05] p-3"
            data-testid="interactive-session"
          >
            <div className="flex items-center gap-2">
              <Laptop className="size-4 shrink-0 text-ok" />
              <span className="min-w-0 flex-1 text-[12.5px] font-medium text-ink">
                开发卡 #{session.jobId}
                {session.node && <span className="font-normal text-ink-3"> · {session.node}</span>}
              </span>
              <Button size="icon-sm" variant="ghost" icon={X} onClick={() => setSession(null)} aria-label="收起" />
            </div>
            <a
              href={session.vscodeUri}
              className="flex h-8 items-center justify-center gap-1.5 rounded-lg bg-ink text-[12px] font-medium text-canvas transition-colors hover:bg-ink/88"
            >
              <Code2 className="size-3.5" />
              在 VS Code 中打开（Remote-SSH）
            </a>
            <CopyField label="SSH" value={session.sshCommand} />
            <CopyField label="附着" value={session.srunAttachCommand} />
            <p className="text-[10.5px] text-ink-4">工作目录 {session.workdir} · 结束开发请在作业队列中取消，立即释放卡</p>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

function Field({
  label,
  hint,
  error,
  children,
}: {
  label: string;
  hint?: string;
  error?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 flex items-baseline justify-between gap-2">
        <span className="text-[11.5px] font-medium text-ink-2">{label}</span>
        {hint && <span className="truncate text-[10.5px] text-ink-4">{hint}</span>}
      </span>
      {children}
      {error && (
        <span className="mt-1 flex items-center gap-1 text-[11px] text-crit">
          <CircleAlert className="size-3 shrink-0" />
          {error}
        </span>
      )}
    </label>
  );
}

function TextInput({
  value,
  onChange,
  placeholder,
  mono,
  invalid,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  mono?: boolean;
  invalid?: boolean;
}) {
  return (
    <input
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      spellCheck={false}
      autoComplete="off"
      className={cn(
        "h-8 w-full rounded-lg border bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 focus:border-accent/60",
        mono && "font-mono text-[12px]",
        invalid ? "border-crit/50" : "border-line-strong"
      )}
    />
  );
}

function Resources({
  cpus,
  setCpus,
  mem,
  setMem,
  time,
  setTime,
  cpuOptions,
  memOptions,
  timeOptions,
  idPrefix,
}: {
  cpus: string;
  setCpus: (v: string) => void;
  mem: string;
  setMem: (v: string) => void;
  time: string;
  setTime: (v: string) => void;
  cpuOptions: SegmentedOption<string>[];
  memOptions: SegmentedOption<string>[];
  timeOptions: SegmentedOption<string>[];
  idPrefix: string;
}) {
  return (
    <div className="space-y-2">
      <ResourceRow label="CPU 核">
        <Segmented<string> id={`${idPrefix}-cpu`} ariaLabel="CPU 核数" value={cpus} onChange={setCpus} options={cpuOptions} stretch />
      </ResourceRow>
      <ResourceRow label="内存">
        <Segmented<string> id={`${idPrefix}-mem`} ariaLabel="内存" value={mem} onChange={setMem} options={memOptions} stretch />
      </ResourceRow>
      <ResourceRow label="时限">
        <Segmented<string> id={`${idPrefix}-time`} ariaLabel="时限" value={time} onChange={setTime} options={timeOptions} stretch />
      </ResourceRow>
    </div>
  );
}

function ResourceRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[3.25rem_minmax(0,1fr)] items-center gap-2">
      <span className="text-[11.5px] font-medium text-ink-2">{label}</span>
      {children}
    </div>
  );
}

function SignalToggle({ on, onToggle }: { on: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      onClick={onToggle}
      className={cn(
        "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left ring-1 ring-inset transition-colors",
        on ? "bg-accent/[0.06] ring-accent/30" : "ring-line hover:ring-line-strong"
      )}
    >
      <BellRing className={cn("size-3.5 shrink-0", on ? "text-accent" : "text-ink-4")} />
      <span className="min-w-0 flex-1">
        <span className="block text-[12px] font-medium text-ink-2">到时前 2 分钟发 USR1</span>
        <span className="block text-[10.5px] text-ink-4">程序收到信号后保存 checkpoint · --signal={SIGNAL}</span>
      </span>
      <span
        aria-hidden="true"
        className={cn("relative h-4 w-7 shrink-0 rounded-full transition-colors", on ? "bg-accent" : "bg-surface-4")}
      >
        <span
          className={cn("absolute top-0.5 size-3 rounded-full bg-white shadow-card transition-transform duration-150", on ? "translate-x-3.5" : "translate-x-0.5")}
        />
      </span>
    </button>
  );
}
