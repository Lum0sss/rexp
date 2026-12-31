import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowRightLeft,
  BellRing,
  Box,
  CircleAlert,
  Code2,
  FlaskConical,
  Hourglass,
  Laptop,
  PenLine,
  Rocket,
  RotateCcw,
  Snowflake,
  Terminal,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyField } from "../../components/ui/CopyButton";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { toast } from "../../components/ui/Toast";
import { api, ApiError, errorText } from "../../lib/api";
import { featureLabel, gibText, gpuTypeLabel } from "../../lib/fleet";
import { spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { ContainerImageItem, InteractiveSession, JobKind, PreemptionClusterStatus, SlurmJob, SubmitJobPayload } from "../../types";
import type { PickResult } from "./CandidateChart";
import {
  containerCompat,
  containerErrors,
  containerPayload,
  containerPool,
  EMPTY_CONTAINER,
  isLocalImage,
  shortImageName,
  type ContainerDraft,
  type ContainerErrors,
  type ContainerSupport,
} from "./container-model";
import { ContainerSection } from "./ContainerSection";
import { resolveInteractiveSession } from "./job-lanes";
import { CommandArea, Field, TextInput, ToggleRow } from "./launch-fields";
import { borrowableGpuCount, borrowPlacementText, buildBorrowPayload, findPreemptNode } from "./preemption-model";
import {
  effectiveExcludeNodes,
  effectiveGpuCount,
  freeVramExcludes,
  IDENT_RE,
  slurmFlags,
  TIME_RE,
  validateConfigPath,
  validateName,
  validateWorkdir,
  type PickerState,
} from "./picker";

const MODE_OPTIONS: SegmentedOption<JobKind>[] = [
  { value: "command", label: "任意命令", icon: Terminal, title: "sbatch --wrap 运行一条命令" },
  { value: "interactive", label: "交互开发卡", icon: Laptop, title: "占一张卡给 VS Code Remote-SSH / 终端调试" },
  { value: "experiment", label: "规范实验", icon: FlaskConical, title: "rexp exec 在分配到的节点上前台运行登记过的实验版本" },
];

const opts = (values: string[], suffix = ""): SegmentedOption<string>[] => values.map((v) => ({ value: v, label: `${v}${suffix}` }));

const CPU_OPTIONS = opts(["4", "8", "16", "32", "64"]);
const MEM_OPTIONS = opts(["16", "32", "64", "128", "256"], "G");
const TIME_OPTIONS: SegmentedOption<string>[] = [
  { value: "04:00:00", label: "4h" },
  { value: "12:00:00", label: "12h" },
  { value: "1-00:00:00", label: "1d" },
  { value: "3-00:00:00", label: "3d" },
  { value: "7-00:00:00", label: "7d" },
];
const DEV_TIME_OPTIONS: SegmentedOption<string>[] = [
  { value: "02:00:00", label: "2h" },
  { value: "04:00:00", label: "4h" },
  { value: "08:00:00", label: "8h" },
  { value: "1-00:00:00", label: "1d" },
  { value: "3-00:00:00", label: "3d" },
];
const DEV_CPU_OPTIONS = opts(["2", "4", "8", "16"]);
const DEV_MEM_OPTIONS = opts(["8", "16", "32", "64"], "G");

/** Backend bounds (SubmitJobSpec.validate): 1..1024 cores, 64 MiB..8 TiB. */
const MAX_CPUS = 1024;
const MAX_MEM_GB = 8192;

const SIGNAL = "B:USR1@120";

const SUBMIT_LABEL: Record<JobKind, string> = { command: "提交作业", interactive: "申请开发卡", experiment: "提交实验" };

type FieldKey = "name" | "command" | "workdir" | "project" | "version" | "config" | "cpus" | "mem" | "time";

function cpuError(v: string): string | null {
  const n = Number(v);
  return /^\d+$/.test(v.trim()) && n >= 1 && n <= MAX_CPUS ? null : `CPU 核数须为 1–${MAX_CPUS} 的整数`;
}

function memError(v: string): string | null {
  const n = Number(v);
  return v.trim() !== "" && Number.isFinite(n) && n >= 0.0625 && n <= MAX_MEM_GB ? null : `内存须在 0.0625–${MAX_MEM_GB} GB 之间`;
}

function timeError(v: string): string | null {
  return TIME_RE.test(v.trim()) ? null : "时限格式：分钟数、HH:MM:SS 或 D-HH:MM:SS";
}

const memMb = (gb: string) => Math.max(64, Math.round(Number(gb) * 1024));

interface LaunchPanelProps {
  pick: PickerState;
  result: PickResult;
  /** Any non-viewer may submit (the hub's `_require_writer`). */
  canWrite: boolean;
  /** Admin-only destructive actions such as deleting cached `.sqsh` images. */
  isAdmin?: boolean;
  schedulerReady: boolean;
  /** Live squeue jobs — an interactive session's node is resolved from here once Slurm places it. */
  active: SlurmJob[];
  /** Recent sacct history — lets inline container import jobs report terminal states (completed / failed). */
  history?: SlurmJob[];
  /** Event-driven GPU borrowing status; null / absent (older Hub) hides the borrow toggle. */
  preemption?: PreemptionClusterStatus | null;
  /**
   * Enroot + Pyxis support per Slurm node (from the capabilities). null / absent = a Hub without
   * container execution: the 容器环境 section is hidden so a job never silently runs on the host.
   */
  containerSupport?: ContainerSupport | null;
  onSubmitted: () => void;
  /** Re-read the Slurm capabilities now (after a live Enroot / Pyxis re-probe changed node support). */
  onRefreshCaps?: () => void;
}

const BORROW_HINT =
  "单卡低优先级：利用空闲/空载 GPU 自动运行，原任务调 CUDA 或新 Slurm 任务到达时自动将显存冻结至内存并秒级归还";

const EXPERIMENT_CONTAINER_NOTE = "实验命令在容器内前台执行，镜像里需装有 rexp 与项目依赖";

/**
 * Launch: mode (segmented) → a few fields → one explicit submit. Resources are preset segments
 * with a custom escape hatch; the selection summary repeats exactly what the picker will request.
 */
export function LaunchPanel({
  pick,
  result,
  canWrite,
  isAdmin = false,
  schedulerReady,
  active,
  history = [],
  preemption = null,
  containerSupport = null,
  onSubmitted,
  onRefreshCaps,
}: LaunchPanelProps) {
  const [mode, setMode] = useState<JobKind>("command");
  /** User's borrow choice; it only applies while borrowing is offered (command mode, exactly 1 GPU). */
  const [borrow, setBorrow] = useState(false);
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
  const [devWorkdir, setDevWorkdir] = useState("");
  const [project, setProject] = useState("");
  const [version, setVersion] = useState("");
  const [config, setConfig] = useState("configs/base.yaml");
  const [expWorkdir, setExpWorkdir] = useState("");
  /** null = follow the generated `rexp exec …` line; a string = the user edited it. */
  const [expCmdOverride, setExpCmdOverride] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [session, setSession] = useState<InteractiveSession | null>(null);
  const [sessionSeen, setSessionSeen] = useState(false);
  /** Enroot + Pyxis options; kept across modes, sent only where a container is offered. */
  const [ct, setCt] = useState<ContainerDraft>(EMPTY_CONTAINER);
  /** Cached local `.sqsh` entries reported by ContainerSection so per-node availability scopes scheduling. */
  const [localImages, setLocalImages] = useState<ReadonlyArray<ContainerImageItem>>([]);

  const need = effectiveGpuCount(pick);
  // Slurm has no free-VRAM flag: machines the 实时显存 condition rules out become `--exclude`.
  const vramExcludes = useMemo(() => freeVramExcludes(pick, result.stash), [pick, result.stash]);
  /** Machines the picker conditions allow at all (a zero here blocks the submit). */
  const eligible = result.hits.length + result.waiting.length;
  const minVram = typeof pick.minFreeVramGiB === "number" && pick.minFreeVramGiB > 0 ? pick.minFreeVramGiB : null;

  // Borrowing bypasses Slurm: one card, picked by the node daemon among free / idle-phase GPUs.
  const borrowOffered = mode === "command" && need === 1 && Boolean(preemption?.enabled);
  const borrowing = borrowOffered && borrow;
  const pinnedPreempt = pick.pin ? findPreemptNode(preemption, pick.pin) : null;
  const borrowTarget = pinnedPreempt?.nodeId ?? null;
  const borrowFree = borrowableGpuCount(preemption, borrowTarget);
  const borrowNodesOnline = Boolean(preemption?.nodes.some((n) => n.available));
  const borrowIgnores =
    Boolean(pick.gpuType) || pick.features.length > 0 || pick.excludeFeatures.length > 0 || (pick.minFreeVramGiB ?? 0) > 0;

  // Enroot + Pyxis: offered for Slurm batch jobs (command / experiment), never for a borrow or a dev card.
  const containerOffered = containerSupport !== null && ((mode === "command" && !borrowing) || mode === "experiment");
  const ctImage = containerOffered ? ct.image.trim() : "";
  const ctErrors = useMemo<ContainerErrors>(() => (containerOffered ? containerErrors(ct) : {}), [containerOffered, ct]);
  const candidateNames = useMemo(() => [...result.hits, ...result.waiting].map((c) => c.name), [result.hits, result.waiting]);
  const selectedImageNodes = useMemo(() => {
    if (!ctImage || !isLocalImage(ctImage)) return null;
    const match = localImages.find((img) => img.path === ctImage);
    return match?.nodes?.length ? match.nodes : null;
  }, [ctImage, localImages]);
  // Where the image can run: a pinned node must support it (and have the local `.sqsh`);
  // otherwise unsupported candidates and Enroot nodes missing the `.sqsh` are auto-excluded.
  const ctCompat = useMemo(
    () => (containerSupport && ctImage ? containerCompat(containerSupport, pick.pin, candidateNames, selectedImageNodes) : null),
    [containerSupport, ctImage, pick.pin, candidateNames, selectedImageNodes]
  );
  // Enroot-capable candidates that lack the selected local `.sqsh` must be passed in `--exclude`
  // on submit (the Hub auto-excludes Enroot-unsupported nodes, not per-zone `.sqsh` absence).
  const imageExcludes = useMemo(() => {
    if (!containerOffered || !ctImage || pick.pin || !selectedImageNodes) return [];
    const allowed = new Set(selectedImageNodes);
    const unsupported = new Set(containerSupport?.unsupported ?? []);
    return [...new Set(candidateNames.filter((n) => !unsupported.has(n) && !allowed.has(n)))].sort();
  }, [containerOffered, ctImage, pick.pin, selectedImageNodes, containerSupport, candidateNames]);
  const submitExcludes = useMemo(
    () => (imageExcludes.length ? [...vramExcludes, ...imageExcludes] : vramExcludes),
    [vramExcludes, imageExcludes]
  );
  const flags = slurmFlags(pick, submitExcludes);
  const containerBlocker = containerOffered ? (Object.values(ctErrors)[0] ?? ctCompat?.blocker ?? null) : null;
  // Where this job can really start: a container job never lands on a candidate the Hub
  // auto-excludes, so the summary count, 空闲最多 and the submit hint use that pool (the picker's
  // own result otherwise).
  const runHits = useMemo(() => (ctImage ? containerPool(result.hits, ctCompat) : result.hits), [ctImage, result.hits, ctCompat]);
  const runWaiting = useMemo(() => (ctImage ? containerPool(result.waiting, ctCompat) : result.waiting), [ctImage, result.waiting, ctCompat]);
  const runEligible = runHits.length + runWaiting.length;
  // Honest limit of a node-level exclude: a hit machine may still hand Slurm a light-occupied card
  // whose free VRAM is below the threshold (Slurm picks the card, not us).
  const lightRisk = minVram !== null && need > 0 ? runHits.filter((c) => c.lightBelow > 0) : [];

  const autoExpCommand = `rexp exec ${project.trim() || "<project>"} ${version.trim() || "<version>"} --config ${config.trim() || "<config.yaml>"}`;
  const expCommand = expCmdOverride ?? autoExpCommand;
  const expName = project.trim() && version.trim() ? `${project.trim()}-${version.trim()}`.slice(0, 64) : "";

  // The submitted dev card, kept in sync with the live queue (node appears once Slurm places it).
  const sessionJob = useMemo(() => (session ? active.find((j) => j.jobId === session.jobId) : undefined), [session, active]);
  useEffect(() => {
    if (sessionJob) setSessionSeen(true);
  }, [sessionJob]);
  const live = useMemo(() => (session ? resolveInteractiveSession(session, sessionJob) : null), [session, sessionJob]);
  const sessionEnded = Boolean(session && sessionSeen && !sessionJob);

  const errors = useMemo(() => {
    const e: Partial<Record<FieldKey, string>> = {};
    const res = (c: string, m: string, t: string) => {
      const ce = cpuError(c);
      if (ce) e.cpus = ce;
      const me = memError(m);
      if (me) e.mem = me;
      const te = timeError(t);
      if (te) e.time = te;
    };
    if (mode === "command") {
      const n = validateName(name);
      if (n) e.name = n;
      if (!command.trim()) e.command = "请填写要运行的命令";
      const w = validateWorkdir(workdir);
      if (w) e.workdir = w;
      // A borrow job carries no Slurm CPU / memory / time limit: those presets are hidden, not checked.
      if (!borrowing) res(cpus, mem, time);
    } else if (mode === "interactive") {
      const n = validateName(devName);
      if (n) e.name = n;
      const w = validateWorkdir(devWorkdir);
      if (w) e.workdir = w;
      res(devCpus, devMem, devTime);
    } else {
      if (!IDENT_RE.test(project.trim())) e.project = "项目名：字母数字开头，只含 _ . -";
      if (!IDENT_RE.test(version.trim())) e.version = "版本号：字母数字开头，只含 _ . -";
      // Also rejects a leading "-": the path is an argv token (`--config <path>`), never an option.
      const configErr = validateConfigPath(config);
      if (configErr) e.config = configErr;
      if (!expCommand.trim()) e.command = "请填写要运行的命令";
      const w = validateWorkdir(expWorkdir);
      if (w) e.workdir = w;
      const n = validateName(expName || "x");
      if (n && expName) e.name = n;
      res(cpus, mem, time);
    }
    return e;
  }, [mode, borrowing, name, command, workdir, devName, devWorkdir, project, version, config, expCommand, expWorkdir, expName, cpus, mem, time, devCpus, devMem, devTime]);

  const borrowBlocker = !borrowing
    ? null
    : pick.pin && !pinnedPreempt
      ? "所选节点未启用无感借卡，取消固定节点即可自动选卡"
      : pinnedPreempt && !pinnedPreempt.available
        ? "所选节点的借卡守护进程离线"
        : !borrowNodesOnline
          ? "没有在线的借卡节点"
          : null;

  const blocker = !schedulerReady
    ? "调度器未就绪"
    : !canWrite
      ? "当前账号为只读（viewer），不能提交作业"
      : borrowing
        ? (borrowBlocker ?? Object.values(errors)[0] ?? null)
        : eligible === 0
          ? "没有任何机器满足选卡条件，提交后永远不会开始"
          : (Object.values(errors)[0] ?? containerBlocker ?? null);

  const submitBorrow = async () => {
    const res = await api.submitBorrowJob(
      buildBorrowPayload({ name, command, workdir, node: borrowTarget, autoRequeue: true })
    );
    const queued = res.state === "QUEUED";
    toast.push({
      tone: "ok",
      text: `已提交借卡任务 ${res.name || name.trim()}`,
      detail: queued
        ? "暂无空闲卡，已排队；有卡空出后自动开始"
        : `在 ${borrowPlacementText({ node: res.node, gpuIndex: res.gpuIndex })} 上借卡运行，原任务要用卡时自动冻结归还`,
    });
  };

  const submit = async () => {
    if (blocker) return;
    setBusy(true);
    setSession(null);
    setSessionSeen(false);
    if (borrowing) {
      try {
        await submitBorrow();
        onSubmitted();
      } catch (err) {
        toast.push({ tone: "crit", text: "借卡提交失败", detail: errorText(err) });
      } finally {
        setBusy(false);
      }
      return;
    }
    const base: Omit<SubmitJobPayload, "jobKind" | "name"> = {
      partition: pick.partition,
      nodelist: pick.pin ? [pick.pin] : [],
      excludeNodes: effectiveExcludeNodes(pick, submitExcludes),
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
          timeLimit: devTime.trim(),
          cpus: Number(devCpus),
          memMb: memMb(devMem),
          workdir: devWorkdir.trim() || null,
        });
        if (res.ok === false) throw new Error(res.message || "申请失败");
        const s = res.details?.interactive ?? null;
        setSession(s);
        toast.push({
          tone: "ok",
          text: `开发卡已申请：作业 #${res.jobId ?? "?"}`,
          detail: s?.node ? `分配到 ${s.node}，连接方式见右侧卡片` : "等待 Slurm 分配节点，分配后右侧卡片自动给出连接方式",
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
                memMb: memMb(mem),
                timeLimit: time.trim(),
                signalBeforeEnd: signal ? SIGNAL : null,
              }
            : {
                ...base,
                jobKind: "experiment",
                name: expName,
                // Foreground run inside the allocation (`rexp exec`), never the queue-only `rexp submit`.
                command: expCommand.trim(),
                project: project.trim(),
                version: version.trim(),
                config: config.trim(),
                workdir: expWorkdir.trim() || null,
                cpus: Number(cpus),
                memMb: memMb(mem),
                timeLimit: time.trim(),
                signalBeforeEnd: signal ? SIGNAL : null,
              };
        // Container fields only where offered, and only the non-default ones (none without an image).
        const res = await api.submitJob(containerOffered ? { ...payload, ...containerPayload(ct) } : payload);
        if (res.ok === false) throw new Error(res.message || "提交失败");
        toast.push({
          tone: "ok",
          text: `已提交作业 #${res.jobId ?? "?"}`,
          detail: res.details?.assignedNode ? `Slurm 分配到 ${res.details.assignedNode}` : "已进入队列",
        });
      }
      onSubmitted();
    } catch (err) {
      const ctRefused = err instanceof ApiError && err.code === "CONTAINER_UNSUPPORTED_ON_NODE";
      toast.push({ tone: "crit", text: ctRefused ? "提交失败：所选节点不支持容器运行" : "提交失败", detail: errorText(err) });
    } finally {
      setBusy(false);
    }
  };

  const best = runHits[0];

  return (
    // Desktop: sticky beside the picker and never taller than the viewport below the 52px top bar
    // (68px top + 16px bottom), so 提交 stays reachable while the left column scrolls; a long form
    // (容器环境 fully open) scrolls inside the panel instead of running off-screen.
    <section
      aria-label="发起作业"
      data-testid="launch-panel"
      className="flex min-w-0 flex-col gap-3.5 rounded-xl border border-line bg-surface p-4 shadow-card xl:sticky xl:top-[68px] xl:max-h-[calc(100vh-84px)] xl:self-start xl:overflow-y-auto"
    >
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-[13px] font-semibold text-ink">发起</h2>
        <span className="text-[11px] text-ink-4">条件取自左侧选卡</span>
      </div>
      <Segmented<JobKind> id="launch-mode" ariaLabel="作业类型" value={mode} onChange={setMode} options={MODE_OPTIONS} stretch size="md" />

      {/* What the picker will request — repeated here so the submit is never a surprise. */}
      <div className="rounded-lg bg-surface-2 px-3 py-2.5 ring-1 ring-inset ring-line">
        {borrowing ? (
          <>
            <div className="flex items-center justify-between gap-2 text-[12px]">
              <span className="min-w-0 text-ink-2">
                <b className="font-semibold text-ink">1</b> 张 GPU<span className="text-ink-3">（无感借卡）</span>
              </span>
              <span className={cn("shrink-0 text-[11.5px] tabular-nums", borrowFree ? "text-ok" : "text-warn")}>
                {borrowFree ? `${borrowFree} 张空闲可借` : "需排队等空闲"}
              </span>
            </div>
            <div
              data-testid="borrow-target"
              className="mt-1 min-w-0 break-words text-[10.5px] text-ink-3"
              title={borrowIgnores ? "借卡由节点守护进程在空闲 / 空载的卡中挑选，型号、特性与实时显存条件不参与" : undefined}
            >
              借卡目标：{pinnedPreempt?.nodeId ?? "自动选择可借节点"}
              {borrowIgnores ? "，不按型号 / 特性 / 实时显存筛选" : ""}
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center justify-between gap-2 text-[12px]">
              <span className="min-w-0 text-ink-2">
                <b className="font-semibold text-ink">{need}</b> 张{pick.gpuType ? ` ${gpuTypeLabel(pick.gpuType)}` : " GPU"}
                {pick.features.length > 0 && <span className="text-ink-3">，需 {pick.features.map(featureLabel).join(" + ")}</span>}
                {minVram !== null && need > 0 && <span className="text-ink-3">，单卡实时剩余 ≥ {gibText(minVram)} GiB</span>}
              </span>
              <span
                data-testid="launch-availability"
                data-hits={runHits.length}
                className={cn("shrink-0 text-[11.5px] tabular-nums", runHits.length ? "text-ok" : runEligible ? "text-warn" : "text-crit")}
              >
                {runHits.length ? `${runHits.length} 台可立即开始` : runEligible ? `${runEligible} 台需排队` : "无机器满足"}
              </span>
            </div>
            <div className="mt-1 truncate font-mono text-[10.5px] text-ink-3" title={flags.join(" ")}>
              {flags.length ? flags.join(" ") : "无调度约束"}
            </div>
            {lightRisk.length > 0 && (
              <div
                data-testid="vram-light-note"
                data-nodes={lightRisk.map((c) => c.name).join(",")}
                className="mt-1 truncate text-[10.5px] text-ink-3"
                title={`实时显存条件只能按机器排除：${lightRisk
                  .map((c) => `${c.displayName} 有 ${c.lightBelow} 张轻占用卡剩余不足 ${gibText(minVram ?? 0)} GiB`)
                  .join("；")}，Slurm 仍可能把作业分到这些卡上`}
              >
                注意：{lightRisk[0].displayName}
                {lightRisk.length > 1 ? ` 等 ${lightRisk.length} 台` : ""} 另有轻占用卡剩余不足 {gibText(minVram ?? 0)} GiB，Slurm 仍可能分到它
              </div>
            )}
          </>
        )}
        {best && !borrowing && (
          <div data-testid="launch-best" data-node={best.name} className="mt-1 text-[11px] text-ink-3">
            空闲最多：<span className="text-ink-2">{best.displayName}</span>（{best.available} 张），最终由 Slurm 决定落点
          </div>
        )}
        {ctImage && (
          <div data-testid="launch-container-summary" className="mt-1 flex min-w-0 items-center gap-1 text-[10.5px] text-ink-3" title={ctImage}>
            <Box className="size-3 shrink-0 text-accent" />
            <span className="shrink-0">在容器中运行</span>
            <span className="min-w-0 truncate font-mono text-ink-2">{shortImageName(ctImage)}</span>
            {ct.writable && <span className="shrink-0 font-medium text-accent">RW</span>}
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
              <Field
                label="命令"
                error={errors.command}
                hint={borrowing ? "节点借卡守护进程直接执行；产物请写到 PLATFORM_ROOT/runs" : "sbatch --wrap 执行；产物请写到 PLATFORM_ROOT/runs"}
              >
                <CommandArea value={command} onChange={setCommand} invalid={!!errors.command} />
              </Field>
              {borrowOffered && (
                <ToggleRow
                  on={borrow}
                  onToggle={() => setBorrow((v) => !v)}
                  icon={ArrowRightLeft}
                  title="无感借卡（空闲借用，遇需冻结）"
                  subtitle="不进 Slurm 队列，无需 CPU / 内存 / 时限"
                  testId="borrow-mode-toggle"
                />
              )}
              {borrowing ? (
                <p data-testid="borrow-mode-hint" className="flex items-start gap-1.5 text-[11.5px] leading-relaxed text-ink-3">
                  <Snowflake className="mt-0.5 size-3.5 shrink-0 text-accent" />
                  <span className="min-w-0">{BORROW_HINT}</span>
                </p>
              ) : (
                <>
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
                    defaults={{ cpus: "8", mem: "32", time: "12:00:00" }}
                    errors={errors}
                    idPrefix="cmd"
                  />
                  <SignalToggle on={signal} onToggle={() => setSignal((v) => !v)} />
                </>
              )}
              <Field label="工作目录" hint="可选，绝对路径" error={errors.workdir}>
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
                defaults={{ cpus: "4", mem: "16", time: "04:00:00" }}
                errors={errors}
                idPrefix="dev"
              />
              <Field label="工作目录" hint="可选，VS Code 打开的目录" error={errors.workdir}>
                <TextInput value={devWorkdir} onChange={setDevWorkdir} placeholder="/srv/rexp/projects/demo" mono invalid={!!errors.workdir} />
              </Field>
              <p className="flex items-start gap-1.5 text-[11.5px] leading-relaxed text-ink-3">
                <Hourglass className="mt-0.5 size-3.5 shrink-0 text-ink-4" />
                以占位作业保留所选的卡，到时自动释放；Slurm 分配节点后给出 VS Code Remote-SSH 与终端连接命令。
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
              <Field label="工作目录" hint="可选，配置路径相对于此目录" error={errors.workdir}>
                <TextInput value={expWorkdir} onChange={setExpWorkdir} placeholder="/srv/rexp/projects/qwen3" mono invalid={!!errors.workdir} />
              </Field>
              <div data-testid="experiment-command" className="space-y-1">
                <span className="flex items-baseline justify-between gap-2">
                  <span className="text-[11.5px] font-medium text-ink-2">将在分配到的节点上前台执行</span>
                  {expCmdOverride !== null ? (
                    <button
                      type="button"
                      onClick={() => setExpCmdOverride(null)}
                      className="inline-flex shrink-0 items-center gap-1 text-[10.5px] text-ink-3 hover:text-ink"
                    >
                      <RotateCcw className="size-3" />
                      恢复自动生成
                    </button>
                  ) : (
                    <span className="truncate text-[10.5px] text-ink-4">可直接修改</span>
                  )}
                </span>
                <CommandArea
                  value={expCommand}
                  onChange={(v) => setExpCmdOverride(v)}
                  invalid={!!errors.command}
                  rows={2}
                  ariaLabel="实验执行命令"
                />
                {errors.command && <span className="block text-[11px] text-crit">{errors.command}</span>}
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
                defaults={{ cpus: "8", mem: "32", time: "12:00:00" }}
                errors={errors}
                idPrefix="exp"
              />
              <SignalToggle on={signal} onToggle={() => setSignal((v) => !v)} />
            </>
          )}
        </motion.div>
      </AnimatePresence>

      {containerOffered && containerSupport && (
        <ContainerSection
          draft={ct}
          onChange={setCt}
          support={containerSupport}
          compat={ctCompat}
          errors={ctErrors}
          canWrite={canWrite}
          isAdmin={isAdmin}
          activeJobs={active}
          historyJobs={history}
          partition={pick.partition}
          note={mode === "experiment" ? EXPERIMENT_CONTAINER_NOTE : undefined}
          onImported={onSubmitted}
          onRefreshed={onRefreshCaps}
          onCatalogChange={setLocalImages}
        />
      )}

      <div className="space-y-1.5 border-t border-line pt-3.5">
        <Button
          variant="primary"
          size="md"
          icon={mode === "interactive" ? Code2 : borrowing ? ArrowRightLeft : Rocket}
          iconClassName={busy ? "opacity-40" : undefined}
          className="w-full"
          disabled={busy || blocker !== null}
          onClick={() => void submit()}
          data-testid="launch-submit"
          data-borrow={borrowing ? "true" : undefined}
        >
          {busy ? "提交中…" : borrowing ? "提交借卡" : SUBMIT_LABEL[mode]}
        </Button>
        {blocker ? (
          <p className="flex items-center justify-center gap-1 text-center text-[11.5px] text-ink-3">
            <CircleAlert className="size-3.5 shrink-0 text-warn" />
            {blocker}
          </p>
        ) : (
          <p className="text-center text-[11px] text-ink-4">
            {borrowing
              ? borrowFree
                ? "有空闲卡可借，提交后立即开始"
                : "暂无空闲卡可借，提交后排队，有卡空出自动开始"
              : runHits.length
                ? "满足条件的空闲卡充足，提交后会立即开始"
                : "当前没有足够空闲卡，提交后排队等待"}
          </p>
        )}
      </div>

      <AnimatePresence initial={false}>
        {session && live && (
          <motion.div
            key={session.jobId}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 4 }}
            transition={spring.pop}
            className={cn(
              "space-y-2 rounded-lg border p-3",
              sessionEnded ? "border-line bg-surface-2/60" : live.pending ? "border-warn/30 bg-warn/[0.04]" : "border-ok/30 bg-ok/[0.05]"
            )}
            data-testid="interactive-session"
            data-status={sessionEnded ? "ended" : live.pending ? "pending_allocation" : "ready"}
          >
            <div className="flex items-center gap-2">
              <Laptop className={cn("size-4 shrink-0", sessionEnded ? "text-ink-4" : live.pending ? "text-warn" : "text-ok")} />
              <span className="min-w-0 flex-1 truncate text-[12.5px] font-medium text-ink">
                开发卡 #{session.jobId}
                <span className="ml-1.5 font-normal text-ink-3">
                  {sessionEnded ? "会话已结束" : live.node ? live.node : "等待分配节点…"}
                </span>
              </span>
              <Button size="icon-sm" variant="ghost" icon={X} onClick={() => setSession(null)} aria-label="收起" />
            </div>
            {!sessionEnded && live.vscodeUri && !live.pending ? (
              <a
                href={live.vscodeUri}
                className="flex h-8 items-center justify-center gap-1.5 rounded-lg bg-ink text-[12px] font-medium text-canvas transition-colors hover:bg-ink/88"
              >
                <Code2 className="size-3.5" />
                在 VS Code 中打开（Remote-SSH）
              </a>
            ) : (
              <Button
                variant="secondary"
                size="sm"
                icon={Code2}
                disabled
                className="w-full"
                title={sessionEnded ? "作业已不在队列中" : "Slurm 分配节点后即可打开"}
              >
                {sessionEnded ? "会话已结束" : "等待分配节点…"}
              </Button>
            )}
            {!sessionEnded && live.sshCommand && <CopyField label="SSH" value={live.sshCommand} />}
            {!sessionEnded && <CopyField label="附着" value={live.srunAttachCommand} />}
            <p className="text-[10.5px] text-ink-4">
              {live.workdir ? `工作目录 ${live.workdir}；` : ""}结束开发请在作业队列中取消，立即释放卡
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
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
  defaults,
  errors,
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
  defaults: { cpus: string; mem: string; time: string };
  errors: Partial<Record<FieldKey, string>>;
  idPrefix: string;
}) {
  return (
    <div className="space-y-2.5">
      <ResourceRow
        id={`${idPrefix}-cpu`}
        label="CPU 核"
        ariaLabel="CPU 核数"
        value={cpus}
        onChange={setCpus}
        options={cpuOptions}
        fallback={defaults.cpus}
        placeholder={`1–${MAX_CPUS}`}
        unit="核"
        inputMode="numeric"
        error={errors.cpus}
      />
      <ResourceRow
        id={`${idPrefix}-mem`}
        label="内存"
        ariaLabel="内存"
        value={mem}
        onChange={setMem}
        options={memOptions}
        fallback={defaults.mem}
        placeholder="例如 384"
        unit="GB"
        inputMode="decimal"
        error={errors.mem}
      />
      <ResourceRow
        id={`${idPrefix}-time`}
        label="时限"
        ariaLabel="时限"
        value={time}
        onChange={setTime}
        options={timeOptions}
        fallback={defaults.time}
        placeholder="D-HH:MM:SS"
        mono
        error={errors.time}
      />
    </div>
  );
}

/** Preset segments + a "自定义" escape hatch (free value, validated against the hub's bounds). */
function ResourceRow({
  id,
  label,
  ariaLabel,
  value,
  onChange,
  options,
  fallback,
  placeholder,
  unit,
  mono,
  inputMode,
  error,
}: {
  id: string;
  label: string;
  ariaLabel: string;
  value: string;
  onChange: (v: string) => void;
  options: SegmentedOption<string>[];
  fallback: string;
  placeholder: string;
  unit?: string;
  mono?: boolean;
  inputMode?: "numeric" | "decimal" | "text";
  error?: string;
}) {
  const [custom, setCustom] = useState(() => !options.some((o) => o.value === value));
  const toggle = () => {
    if (custom && !options.some((o) => o.value === value)) onChange(fallback);
    setCustom((v) => !v);
  };
  return (
    <div>
      {/* Label stacked above at every width: the 5 presets + pencil get the full row, so `128G` / `256G` never truncate. */}
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1">
        <span className="col-span-2 text-[11.5px] font-medium text-ink-2">{label}</span>
        {custom ? (
          <span className="flex min-w-0 items-center gap-1.5">
            <TextInput value={value} onChange={onChange} placeholder={placeholder} mono={mono} invalid={!!error} ariaLabel={`${ariaLabel}（自定义）`} inputMode={inputMode} />
            {unit && <span className="shrink-0 text-[11px] text-ink-3">{unit}</span>}
          </span>
        ) : (
          <Segmented<string> id={id} ariaLabel={ariaLabel} value={value} onChange={onChange} options={options} stretch />
        )}
        <Button
          size="icon-sm"
          variant={custom ? "secondary" : "ghost"}
          icon={custom ? X : PenLine}
          onClick={toggle}
          aria-pressed={custom}
          aria-label={custom ? `${ariaLabel}：回到预设` : `${ariaLabel}：自定义`}
          title={custom ? "回到预设" : "自定义数值"}
        />
      </div>
      {custom && error && <span className="mt-1 block text-[11px] text-crit">{error}</span>}
    </div>
  );
}

function SignalToggle({ on, onToggle }: { on: boolean; onToggle: () => void }) {
  return (
    <ToggleRow
      on={on}
      onToggle={onToggle}
      icon={BellRing}
      title="到时前 2 分钟发 USR1"
      subtitle={
        <>
          程序收到信号后保存 checkpoint，<span className="whitespace-nowrap">--signal={SIGNAL}</span>
        </>
      }
    />
  );
}

