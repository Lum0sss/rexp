import React from "react";
import {
  Ban,
  Box,
  CircleCheck,
  Cpu,
  Hourglass,
  Layers,
  MapPin,
  MemoryStick,
  Pin,
  PinOff,
  PowerOff,
  Puzzle,
  Undo2,
  WifiOff,
  Wrench,
} from "lucide-react";
import { CopyButton } from "../../components/ui/CopyButton";
import { featureLabel, gibText, gpuTypeLabel, isPerTypeFeature, zoneLabel, type ZoneLabels } from "../../lib/fleet";
import { formatMiB } from "../../lib/format";
import { cn } from "../../lib/utils";
import {
  cellQualifies,
  effectiveGpuCount,
  freeVramExcludes,
  MAX_PICK_GPUS,
  minFreeMiB,
  slurmFlags,
  type Candidate,
  type CandidateCell,
  type PickerState,
  type StashKind,
} from "./picker";

export interface PickResult {
  hits: Candidate[];
  waiting: Candidate[];
  stash: Candidate[];
}

interface CandidateChartProps {
  result: PickResult;
  pick: PickerState;
  onChange: (next: PickerState) => void;
  loading: boolean;
  /** Deployment zone names from the Hub (`snapshot.zoneLabels`). */
  zoneLabels?: ZoneLabels;
}

const CELL_ORDER: Record<CandidateCell["state"], number> = { idle: 0, light: 1, busy: 2, rogue: 3, drained: 4 };

const CELL_CLASS: Record<CandidateCell["state"], string> = {
  idle: "border border-dashed border-ok/70 bg-ok/[0.08]",
  // 轻占用: schedulable, neutral — a calm dashed grey outline, never a warning colour.
  light: "border border-dashed border-ink-3/65 bg-ink-3/[0.10]",
  busy: "bg-util-3",
  rogue: "border border-warn/80 bg-warn/[0.14]",
  drained: "hatch-strong border border-line-strong",
};

const STASH_ICON: Record<StashKind, React.ComponentType<{ className?: string }>> = {
  excludedNode: Ban,
  notPinned: Pin,
  partition: MapPin,
  missingFeature: Puzzle,
  forbiddenFeature: Ban,
  gpuType: Cpu,
  typeFeature: Puzzle,
  capacity: Layers,
  down: PowerOff,
  noTelemetry: WifiOff,
  freeVram: MemoryStick,
};

/**
 * Candidate competition: every machine is one row on a shared GPU axis. Free cards are packed to
 * the left, so "how many can I get here" reads as bar length; the demand line marks the requested
 * count — rows reaching past it can start now, rows short of it would queue. Machines that fail a
 * hard condition drop into the stash below with the reason, one click to relax it.
 */
export function CandidateChart({ result, pick, onChange, loading, zoneLabels }: CandidateChartProps) {
  const need = effectiveGpuCount(pick);
  const rows = [...result.hits, ...result.waiting];
  const units = Math.max(MAX_PICK_GPUS, ...rows.map((r) => r.total), need);
  const needPct = (need / units) * 100;
  const minMiB = minFreeMiB(pick);
  const flags = slurmFlags(pick, freeVramExcludes(pick, result.stash));
  const flagText = flags.join(" ");
  const tagsText = pick.features.filter(isPerTypeFeature).map(featureLabel).join(" + ");

  const togglePin = (c: Candidate) =>
    onChange({ ...pick, pin: pick.pin === c.name ? null : c.name, excludeNodes: pick.excludeNodes.filter((n) => n !== c.name) });
  // Heterogeneous host, no model chosen: pin the request to the one model that meets the tags.
  const chooseType = (t: string) => onChange({ ...pick, gpuType: t, gpuCount: pick.gpuCount === 0 ? 1 : pick.gpuCount });
  const excludeNode = (c: Candidate) =>
    onChange({
      ...pick,
      excludeNodes: pick.excludeNodes.includes(c.name) ? pick.excludeNodes : [...pick.excludeNodes, c.name],
      pin: pick.pin === c.name ? null : pick.pin,
    });

  const relax = (c: Candidate) => {
    const r = c.reasons[0];
    if (!r) return;
    switch (r.kind) {
      case "excludedNode":
        onChange({ ...pick, excludeNodes: pick.excludeNodes.filter((n) => n !== c.name) });
        break;
      case "notPinned":
        onChange({ ...pick, pin: null });
        break;
      case "partition":
        onChange({ ...pick, partition: null });
        break;
      case "missingFeature":
        onChange({ ...pick, features: pick.features.filter((f) => c.features.includes(f)) });
        break;
      case "forbiddenFeature":
        onChange({ ...pick, excludeFeatures: pick.excludeFeatures.filter((f) => !c.features.includes(f)) });
        break;
      case "gpuType":
        onChange({ ...pick, gpuType: null });
        break;
      case "typeFeature":
        // Drop only the per-card tags no model on this host can meet together.
        onChange({ ...pick, features: r.relaxFeatures ?? pick.features.filter((f) => !isPerTypeFeature(f)) });
        break;
      case "capacity": {
        // A host with no cards of this kind relaxes to a CPU-only request (no type, 0 cards).
        const n = Math.max(0, c.total);
        onChange({ ...pick, gpuCount: n, gpuType: n === 0 ? null : pick.gpuType });
        break;
      }
      case "noTelemetry":
      case "freeVram":
        onChange({ ...pick, minFreeVramGiB: null });
        break;
      case "down":
        break;
    }
  };

  return (
    <div className="space-y-3" data-testid="candidate-chart">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h3 className="text-[13px] font-semibold text-ink">
          候选机器
          <span className="ml-2 text-[11.5px] font-normal text-ink-3">
            <span className={cn("tabular-nums", result.hits.length ? "text-ok" : "text-ink-3")}>{result.hits.length}</span> 台立即可用，
            <span className="tabular-nums">{result.waiting.length}</span> 台需排队，<span className="tabular-nums">{result.stash.length}</span> 台不满足
          </span>
        </h3>
        <CellLegend />
      </div>

      {/* Axis: one tick per GPU; click a tick to set the count (the number's natural position). */}
      <div className="grid grid-cols-[minmax(0,1fr)] sm:grid-cols-[10.5rem_minmax(0,1fr)_4.75rem_3.75rem] lg:grid-cols-[18rem_minmax(0,1fr)_4.75rem_3.75rem] sm:gap-x-3">
        <span className="hidden text-[10.5px] text-ink-4 sm:block sm:self-end">机器 / 分区</span>
        <div className="relative h-9" aria-label="需求卡数轴">
          <div className="absolute inset-x-0 bottom-0 flex">
            {Array.from({ length: units + 1 }, (_, i) => {
              // Edge ticks hug the track (0 left-aligned, max right-aligned) so a 390 px phone never
              // gets half a tick hanging outside the card.
              const edge = i === 0 ? "start" : i === units ? "end" : "mid";
              return (
                <button
                  key={i}
                  type="button"
                  onClick={() => {
                    const n = Math.min(i, MAX_PICK_GPUS);
                    onChange({ ...pick, gpuCount: n, gpuType: n === 0 ? null : pick.gpuType });
                  }}
                  disabled={i > MAX_PICK_GPUS}
                  title={i > MAX_PICK_GPUS ? undefined : i === 0 ? "仅 CPU（不占 GPU）" : `需要 ${i} 张 GPU`}
                  data-tick={i}
                  className={cn(
                    "group absolute bottom-0 flex h-4 w-5 flex-col justify-end disabled:pointer-events-none",
                    edge === "start" ? "items-start" : edge === "end" ? "-translate-x-full items-end" : "-translate-x-1/2 items-center"
                  )}
                  style={{ left: `${(i / units) * 100}%` }}
                >
                  <span className={cn("text-[10px] tabular-nums leading-none", i === need ? "font-semibold text-ink" : "text-ink-4 group-hover:text-ink-2")}>
                    {i}
                  </span>
                  <span className={cn("mt-0.5 h-1 w-px", i === need ? "bg-ink" : "bg-line-bright")} />
                </button>
              );
            })}
          </div>
          {/* left = P %, shifted by −P % of its own width: always inside the track, at 0 and at max. */}
          <span
            data-testid="demand-label"
            className="pointer-events-none absolute top-0 inline-flex h-[18px] items-center whitespace-nowrap rounded-md bg-ink px-1.5 text-[10.5px] font-medium text-canvas transition-[left,transform] duration-200"
            style={{ left: `${needPct}%`, transform: `translateX(-${needPct}%)` }}
          >
            {need === 0 ? "仅 CPU，不占 GPU" : `需 ${need} 张${pick.gpuType ? ` ${gpuTypeLabel(pick.gpuType)}` : ""}`}
          </span>
        </div>
        <span className="hidden text-right text-[10.5px] text-ink-4 sm:block sm:self-end">立即可用</span>
        <span className="hidden sm:block" />
      </div>

      {loading && rows.length === 0 && result.stash.length === 0 ? (
        <div className="rounded-lg border border-dashed border-line-strong py-8 text-center text-[12px] text-ink-3">正在读取 Slurm 节点…</div>
      ) : rows.length === 0 ? (
        <div className="rounded-lg border border-dashed border-crit/35 bg-crit/[0.03] px-4 py-6 text-center text-[12px] text-ink-2">
          没有任何机器满足这些条件 —— 在下方收纳区点「放宽」恢复某台机器。
        </div>
      ) : (
        <ul className="divide-y divide-line border-y border-line">
          {result.hits.map((c) => (
            <CandidateRow
              key={c.name}
              c={c}
              need={need}
              needPct={needPct}
              units={units}
              minMiB={minMiB}
              onPin={togglePin}
              onExclude={excludeNode}
              onChooseType={chooseType}
              tagsText={tagsText}
              zoneLabels={zoneLabels}
            />
          ))}
          {result.waiting.length > 0 && (
            <li className="flex items-center gap-2 bg-surface-2/60 px-1 py-1.5 text-[11px] text-ink-3">
              <Hourglass className="size-3 shrink-0 text-ink-4" />
              以下机器满足条件，但当前{minMiB > 0 ? `实时剩余显存 ≥ ${gibText(minMiB / 1024)} GiB 的` : "空闲"}卡不足 {need} 张，提交后会排队等待
            </li>
          )}
          {result.waiting.map((c) => (
            <CandidateRow
              key={c.name}
              c={c}
              need={need}
              needPct={needPct}
              units={units}
              minMiB={minMiB}
              onPin={togglePin}
              onExclude={excludeNode}
              onChooseType={chooseType}
              tagsText={tagsText}
              zoneLabels={zoneLabels}
            />
          ))}
        </ul>
      )}

      {/* Stash: filtered-out machines, with the reason and a one-click relax */}
      {result.stash.length > 0 && (
        <div className="rounded-lg border border-dashed border-line-strong bg-surface-2/40 p-2.5" data-testid="candidate-stash">
          <div className="mb-2 flex items-center gap-2 text-[11.5px] text-ink-3">
            <span className="font-medium text-ink-2">已排除 / 不满足</span>
            <span className="tabular-nums">{result.stash.length} 台</span>
            <span className="hidden text-ink-4 sm:inline">点击「放宽」去掉挡住它的那一个条件</span>
          </div>
          <ul className="flex flex-wrap gap-1.5">
            {result.stash.map((c) => {
              const r = c.reasons[0];
              const Icon = r ? STASH_ICON[r.kind] : Ban;
              const canRelax = r !== undefined && r.kind !== "down";
              return (
                <li
                  key={c.name}
                  data-testid="stash-item"
                  data-node={c.name}
                  data-stash-kind={r?.kind}
                  className="inline-flex h-7 max-w-full items-center gap-1.5 rounded-md bg-surface pl-2 pr-1 text-[11.5px] ring-1 ring-inset ring-line"
                  title={c.reasons.map((x) => x.text).join("；")}
                >
                  <Icon className={cn("size-3.5 shrink-0", r?.kind === "down" ? "text-crit" : "text-ink-4")} />
                  <span className="shrink-0 font-medium text-ink-2">{c.displayName}</span>
                  <span className="min-w-0 truncate text-ink-3">{r?.text}</span>
                  {c.reasons.length > 1 && <span className="shrink-0 text-[10.5px] text-ink-4">+{c.reasons.length - 1}</span>}
                  {canRelax && (
                    <button
                      type="button"
                      onClick={() => relax(c)}
                      title={r?.kind === "noTelemetry" || r?.kind === "freeVram" ? "去掉实时显存条件" : undefined}
                      className="ml-0.5 inline-flex h-5 shrink-0 items-center gap-0.5 rounded px-1.5 text-[11px] text-ink-2 ring-1 ring-inset ring-line hover:bg-surface-3 hover:text-ink"
                    >
                      <Undo2 className="size-3" />
                      放宽
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}

      {/* The exact scheduling flags this selection produces (same builder as the backend). */}
      <div className="flex min-w-0 items-center gap-2 rounded-lg bg-surface-2 px-2.5 py-2 ring-1 ring-inset ring-line" data-testid="slurm-flags">
        <span className="shrink-0 text-[11px] text-ink-3">等价 Slurm</span>
        <code className="min-w-0 flex-1 truncate font-mono text-[11.5px] text-ink" title={flagText || "无约束"}>
          {flagText ? (
            <>
              <span className="text-ink-4">sbatch </span>
              {flags.map((f, i) => (
                <span key={f}>
                  {i > 0 && " "}
                  <FlagToken flag={f} />
                </span>
              ))}
            </>
          ) : (
            <span className="text-ink-3">sbatch（无 GPU、无约束，仅 CPU）</span>
          )}
        </code>
        {flagText && <CopyButton value={flagText} label="复制" />}
      </div>
    </div>
  );
}

function FlagToken({ flag }: { flag: string }) {
  const eq = flag.indexOf("=");
  if (eq < 0) return <>{flag}</>;
  return (
    <>
      <span className="text-ink-3">{flag.slice(0, eq + 1)}</span>
      <span className="text-accent">{flag.slice(eq + 1)}</span>
    </>
  );
}

function CandidateRow({
  c,
  need,
  needPct,
  units,
  minMiB,
  onPin,
  onExclude,
  onChooseType,
  tagsText,
  zoneLabels,
}: {
  c: Candidate;
  need: number;
  needPct: number;
  units: number;
  /** Free-VRAM threshold (MiB, 0 = off): schedulable cards below it are drawn faded and not counted. */
  minMiB: number;
  onPin: (c: Candidate) => void;
  onExclude: (c: Candidate) => void;
  onChooseType: (t: string) => void;
  /** Requested per-card tags ("FP4 + 32G 显存") for the heterogeneous-host hint. */
  tagsText: string;
  zoneLabels?: ZoneLabels;
}) {
  const cells = [...c.cells].sort((a, b) => CELL_ORDER[a.state] - CELL_ORDER[b.state] || a.physical - b.physical);
  // "将分配" preview: idle cards first, then light-occupied ones (CELL_ORDER), enough free VRAM when filtered.
  const takeIdx = new Set(c.fits ? cells.filter((x) => cellQualifies(x, minMiB)).slice(0, need).map((x) => x.physical) : []);
  const belowVram =
    minMiB > 0 ? cells.filter((x) => (x.state === "idle" || x.state === "light") && !cellQualifies(x, minMiB)).length : 0;
  const minText = minMiB > 0 ? gibText(minMiB / 1024) : "";
  // Slurm can over-state "free" only where telemetry really sees a rogue process on a card of the
  // requested type; any other gap (a process just starting, a busy-but-unowned card) is no rogue.
  const gap = Math.max(0, c.slurmAvailable - c.available);
  const rogueShort = Math.min(c.rogue, gap);
  const types = Object.entries(c.gpuTypes)
    .map(([t, n]) => `${n}× ${gpuTypeLabel(t)}`)
    .join(" + ");
  const readoutTitle =
    belowVram > 0
      ? `${c.available} 张可调度且实时剩余显存 ≥ ${minText} GiB；另有 ${belowVram} 张可调度但剩余不足`
      : rogueShort > 0
        ? `Slurm 认为 ${c.slurmAvailable} 张未分配，其中 ${rogueShort} 张被野进程占用`
        : gap > 0
          ? `Slurm 认为 ${c.slurmAvailable} 张未分配，遥测显示其中 ${gap} 张正在使用`
          : `${c.available} 张可调度（空闲${c.light ? ` / ${c.light} 张轻占用` : ""}）/ 共 ${c.total} 张${c.masked ? `（另有 ${c.masked} 张故障屏蔽）` : ""}${c.telemetry ? "" : "；无逐卡遥测，按 Slurm 计数"}`;

  return (
    <li
      data-testid="candidate-row"
      data-node={c.name}
      data-fits={c.fits ? "true" : "false"}
      data-available={c.available}
      data-rogue={rogueShort}
      data-max-free-mib={c.maxFreeMiB ?? undefined}
      data-container={c.container === true ? "enroot" : c.container === false ? "none" : undefined}
      className={cn(
        "grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 py-2 sm:grid-cols-[10.5rem_minmax(0,1fr)_4.75rem_3.75rem] lg:grid-cols-[18rem_minmax(0,1fr)_4.75rem_3.75rem]",
        !c.fits && "opacity-75"
      )}
    >
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-1.5">
          {c.fits ? <CircleCheck className="size-3.5 shrink-0 text-ok" /> : <Hourglass className="size-3.5 shrink-0 text-ink-4" />}
          <span className={cn("truncate text-[12.5px]", c.fits ? "font-semibold text-ink" : "font-medium text-ink-2")} title={c.displayName} data-testid="candidate-name">
            {c.displayName}
          </span>
          {c.pinned && <Pin className="size-3 shrink-0 text-accent" aria-label="已固定" />}
          {c.reservation && (
            <span
              data-testid="candidate-reserved"
              data-project={c.reservation.project}
              title={c.reservation.title}
              className="inline-flex h-4 min-w-0 max-w-[60%] items-center gap-1 rounded bg-warn/10 px-1 text-[10px] text-warn ring-1 ring-inset ring-warn/30"
            >
              <span className="shrink-0">预留</span>
              <span className="min-w-0 truncate">{c.reservation.project}</span>
            </span>
          )}
        </div>
        <div className="mt-0.5 flex min-w-0 items-center gap-1.5 pl-5 text-[10.5px] text-ink-4">
          <span className="min-w-0 truncate" title={`${types || "无 GPU"} / 分区 ${c.partitions.join(", ")}`}>
            {zoneLabel(c.zone, zoneLabels)} / {types || "无 GPU"}
            {!c.telemetry && c.total > 0 && "，按 Slurm 计数"}
            {minMiB > 0 && c.maxFreeMiB !== null && `，单卡最多剩 ${formatMiB(c.maxFreeMiB)} GiB`}
          </span>
          {/* Capability, not state: a quiet outline tag, the zone / model text truncates first. */}
          {c.container === true && (
            <span
              data-testid="candidate-enroot"
              title="支持 Enroot + Pyxis 容器作业"
              className="inline-flex h-3.5 shrink-0 items-center gap-0.5 rounded-[3px] px-1 text-[9.5px] font-medium leading-none text-ink-3 ring-1 ring-inset ring-line"
            >
              <Box className="size-2.5 shrink-0" aria-hidden="true" />
              Enroot
            </span>
          )}
        </div>
        {c.typeHint && c.typeHint.length > 0 && (
          <div
            data-testid="type-hint"
            className="mt-0.5 flex min-w-0 flex-wrap items-center gap-x-1.5 pl-5 text-[10.5px] text-warn"
            title={`Slurm 的 --constraint 按整机匹配：不选卡型时，作业仍可能落到本机的其他型号上（${tagsText}）`}
          >
            <span className="min-w-0 truncate">仅 {c.typeHint.map(gpuTypeLabel).join(" / ")} 满足{tagsText ? ` ${tagsText}` : ""}</span>
            {c.typeHint.length === 1 && (
              <button
                type="button"
                onClick={() => onChooseType(c.typeHint![0])}
                className="shrink-0 rounded px-1 text-ink-2 underline decoration-dotted underline-offset-2 hover:text-ink"
              >
                只用 {gpuTypeLabel(c.typeHint[0])}
              </button>
            )}
          </div>
        )}
      </div>

      {/* Bar: one cell per Slurm card of the requested type, free cards packed left */}
      <div className="relative order-last col-span-2 h-[18px] sm:order-none sm:col-span-1">
        <div className="absolute inset-0 grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${units}, minmax(0, 1fr))` }}>
          {cells.map((cell) => (
            <span
              key={cell.physical}
              data-cell-state={cell.state}
              data-free-mib={cell.freeMiB ?? undefined}
              title={
                cell.synthetic
                  ? `${gpuTypeLabel(cell.type)}：${cell.note}`
                  : `物理 #${cell.physical}${cell.slurm !== null ? ` / Slurm #${cell.slurm}` : ""} ${gpuTypeLabel(cell.type)}：${cell.note}${
                      cell.freeMiB !== null && cell.state !== "light" ? `，剩 ${formatMiB(cell.freeMiB)} GiB` : ""
                    }${minMiB > 0 && (cell.state === "idle" || cell.state === "light") && !cellQualifies(cell, minMiB) ? `（不足 ${minText} GiB，不计入）` : ""}`
              }
              className={cn(
                "rounded-[3px] transition-[background-color,border-color,opacity] duration-200",
                takeIdx.has(cell.physical) ? "border border-ok bg-ok/45" : CELL_CLASS[cell.state],
                minMiB > 0 && (cell.state === "idle" || cell.state === "light") && !cellQualifies(cell, minMiB) && "opacity-40"
              )}
            />
          ))}
        </div>
        {/* demand line: continuous across rows; a CPU-only request (0 cards) has no GPU demand to mark */}
        {need > 0 && (
          <span
            aria-hidden="true"
            data-testid="demand-line"
            className="pointer-events-none absolute -inset-y-[9px] w-px bg-ink/70 transition-[left] duration-200"
            style={{ left: `clamp(0px, calc(${needPct}% - 1px), calc(100% - 1px))` }}
          />
        )}
      </div>

      <div className="flex items-center justify-end gap-2 sm:contents">
        <div className="text-right tabular-nums" title={readoutTitle}>
          <span className={cn("text-[15px] font-semibold leading-none", c.fits ? "text-ok" : "text-ink-3")}>{c.available}</span>
          <span className="text-[11px] text-ink-4"> / {c.total}</span>
          {rogueShort > 0 && (
            <div className="whitespace-nowrap text-[10px] leading-tight text-warn" data-testid="rogue-deduction">
              野进程 −{rogueShort}
            </div>
          )}
        </div>
        <div className="flex items-center justify-end gap-0.5">
          <button
            type="button"
            onClick={() => onPin(c)}
            aria-pressed={c.pinned}
            title={c.pinned ? "取消固定" : `只在 ${c.name} 上运行（--nodelist）`}
            className={cn(
              "grid size-7 place-items-center rounded-md transition-colors",
              c.pinned ? "bg-accent/12 text-accent ring-1 ring-inset ring-accent/35" : "text-ink-4 hover:bg-surface-3 hover:text-ink"
            )}
          >
            {c.pinned ? <PinOff className="size-3.5" /> : <Pin className="size-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => onExclude(c)}
            title={`不要用 ${c.name}（--exclude）`}
            aria-label={`排除 ${c.name}`}
            className="grid size-7 place-items-center rounded-md text-ink-4 transition-colors hover:bg-surface-3 hover:text-crit"
          >
            <Ban className="size-3.5" />
          </button>
        </div>
      </div>
    </li>
  );
}

function CellLegend() {
  const item = (cls: string, label: string, Icon?: React.ComponentType<{ className?: string }>) => (
    <span className="inline-flex items-center gap-1.5">
      <span className={cn("h-2.5 w-3.5 shrink-0 rounded-[2px]", cls)} />
      {Icon && <Icon className="size-3 text-ink-4" />}
      {label}
    </span>
  );
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] text-ink-3">
      {item("border border-ok bg-ok/45", "将分配")}
      {item(CELL_CLASS.idle, "空闲")}
      {item(CELL_CLASS.light, "轻占用")}
      {item(CELL_CLASS.busy, "作业占用")}
      {item(CELL_CLASS.rogue, "野进程")}
      {item(CELL_CLASS.drained, "已撤下")}
      <span className="inline-flex items-center gap-1 text-ink-4">
        <Wrench className="size-3" />
        故障卡不计入
      </span>
    </div>
  );
}
