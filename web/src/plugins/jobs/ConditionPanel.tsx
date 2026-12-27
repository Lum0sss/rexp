import React, { memo, useState } from "react";
import { Ban, Check, Minus, Plus, RotateCcw, X } from "lucide-react";
import { Button } from "../../components/ui/Button";
import {
  CAPABILITY_FEATURES,
  featureLabel,
  featureTitle,
  gibText,
  gpuTypeLabel,
  parseFreeVramGiB,
  zoneLabel,
  type ZoneLabels,
} from "../../lib/fleet";
import { cn } from "../../lib/utils";
import type { JobCapabilities } from "../../types";
import {
  dropConstraint,
  EMPTY_PICK,
  FREE_VRAM_PRESETS,
  MAX_PICK_GPUS,
  offeredGpuTypes,
  vanishedConstraints,
  type PickerState,
  type VanishedConstraint,
} from "./picker";

const VANISHED_LABEL: Record<VanishedConstraint["kind"], string> = {
  feature: "必须",
  excludeFeature: "排除",
  gpuType: "卡型",
  partition: "分区",
  pin: "固定",
  excludeNode: "排除机器",
};

function vanishedText(c: VanishedConstraint, zoneLabels?: ZoneLabels): string {
  if (c.kind === "feature" || c.kind === "excludeFeature") return featureLabel(c.value);
  if (c.kind === "gpuType") return gpuTypeLabel(c.value);
  if (c.kind === "partition") return zoneLabel(c.value, zoneLabels);
  return c.value;
}

interface ConditionPanelProps {
  caps: JobCapabilities | null;
  pick: PickerState;
  onChange: (next: PickerState) => void;
  /** Machines carrying each feature. */
  featureCounts: Record<string, number>;
  /** Deployment zone names from the Hub (`snapshot.zoneLabels`, stable identity via `useZoneLabels`). */
  zoneLabels?: ZoneLabels;
}

function samePick(a: PickerState, b: PickerState): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/**
 * Conditions live outside the chart in labelled rows (what / why / effect), each row a set of
 * chips — never dropdowns. Every change applies immediately: the candidate chart re-ranks live.
 */
export const ConditionPanel = memo(function ConditionPanel({ caps, pick, onChange, featureCounts, zoneLabels }: ConditionPanelProps) {
  const extra = [...(caps?.features.precision ?? []), ...(caps?.features.interconnect ?? [])].filter(
    (f) => !(CAPABILITY_FEATURES as readonly string[]).includes(f)
  );
  const capFeatures = [...CAPABILITY_FEATURES, ...extra];
  const vramFeatures = caps?.features.vram ?? [];
  // Broken-hardware GRES types (`v100_faulty`…) are never offered as a model to ask for.
  const gpuTypes = offeredGpuTypes(caps);
  const partitions = caps?.partitions ?? [];
  // Conditions still shaping the request whose option disappeared (caps reload, node left Slurm).
  const vanished = vanishedConstraints(caps, pick);

  const toggleRequire = (f: string) => {
    const required = pick.features.includes(f);
    onChange({
      ...pick,
      features: required ? pick.features.filter((x) => x !== f) : [...pick.features, f],
      excludeFeatures: pick.excludeFeatures.filter((x) => x !== f),
    });
  };
  const toggleExclude = (f: string) => {
    const excluded = pick.excludeFeatures.includes(f);
    onChange({
      ...pick,
      excludeFeatures: excluded ? pick.excludeFeatures.filter((x) => x !== f) : [...pick.excludeFeatures, f],
      features: pick.features.filter((x) => x !== f),
    });
  };
  // 0 cards = a CPU-only job: drop the model too, otherwise the backend rule "a type with 0 cards
  // means one card" would quietly turn the request back into a 1-GPU job.
  const setCount = (n: number) => {
    const count = Math.max(0, Math.min(MAX_PICK_GPUS, n));
    onChange({ ...pick, gpuCount: count, gpuType: count === 0 ? null : pick.gpuType });
  };
  // Picking a model on a CPU-only request asks for one card of it.
  const setType = (t: string | null) =>
    onChange({ ...pick, gpuType: t, gpuCount: t !== null && pick.gpuCount === 0 ? 1 : pick.gpuCount });
  const dirty = !samePick(pick, EMPTY_PICK);

  return (
    <div className="space-y-2.5" data-testid="picker-conditions">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-[13px] font-semibold text-ink">选卡条件</h2>
        <Button
          size="xs"
          variant="ghost"
          icon={RotateCcw}
          onClick={() => onChange(EMPTY_PICK)}
          disabled={!dirty}
          title="清空所有条件（1 张任意 GPU）"
        >
          重置
        </Button>
      </div>

      {vanished.length > 0 && (
        <Row label="已失效" hint="集群已不再提供">
          {vanished.map((c) => (
            <button
              key={`${c.kind}:${c.value}`}
              type="button"
              data-testid="vanished-constraint"
              data-kind={c.kind}
              onClick={() => onChange(dropConstraint(pick, c))}
              title={`「${vanishedText(c, zoneLabels)}」已不在当前 Slurm 能力中，但仍在约束本次请求，点击移除`}
              className="inline-flex h-7 max-w-full items-center gap-1 rounded-md bg-warn/[0.07] pl-2 pr-1.5 text-[12px] font-medium text-ink-2 ring-1 ring-inset ring-warn/40 hover:bg-warn/[0.12]"
            >
              <span className="shrink-0 text-[10.5px] font-normal text-warn">{VANISHED_LABEL[c.kind]}</span>
              <span className="min-w-0 truncate">{vanishedText(c, zoneLabels)}</span>
              <X className="size-3 shrink-0 text-ink-3" aria-hidden="true" />
            </button>
          ))}
        </Row>
      )}

      <Row
        label="精度 / 互联"
        hint={
          // Two whole phrases: stacked in the narrow desktop label column, inline on phones.
          <>
            <span className="whitespace-nowrap sm:block">点击 = 必须具备</span>
            <span className="sm:hidden">，</span>
            <span className="whitespace-nowrap sm:block">⊘ = 排除</span>
          </>
        }
      >
        {capFeatures.map((f) => (
          <FeatureChip
            key={f}
            feature={f}
            count={featureCounts[f] ?? 0}
            state={pick.features.includes(f) ? "require" : pick.excludeFeatures.includes(f) ? "exclude" : "any"}
            onRequire={() => toggleRequire(f)}
            onExclude={() => toggleExclude(f)}
          />
        ))}
      </Row>

      {vramFeatures.length > 0 && (
        <Row label="显存档位">
          {vramFeatures.map((f) => (
            <FeatureChip
              key={f}
              feature={f}
              count={featureCounts[f] ?? 0}
              state={pick.features.includes(f) ? "require" : pick.excludeFeatures.includes(f) ? "exclude" : "any"}
              onRequire={() => toggleRequire(f)}
              onExclude={() => toggleExclude(f)}
            />
          ))}
        </Row>
      )}

      <FreeVramRow value={pick.minFreeVramGiB} onChange={(v) => onChange({ ...pick, minFreeVramGiB: v })} />

      <Row label="卡型">
        <ChoiceChip active={pick.gpuType === null} onClick={() => setType(null)}>
          不限
        </ChoiceChip>
        {gpuTypes.map((t) => (
          <ChoiceChip
            key={t.name}
            active={pick.gpuType === t.name}
            onClick={() => setType(pick.gpuType === t.name ? null : t.name)}
            title={`集群共 ${t.total} 张 ${gpuTypeLabel(t.name)}（Slurm 纳管）${typeof t.available === "number" ? `，当前 ${t.available} 张未分配` : ""}`}
            dataAttr={t.name}
          >
            {gpuTypeLabel(t.name)}
            <span className="tabular-nums text-ink-4">×{t.total}</span>
          </ChoiceChip>
        ))}
      </Row>

      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-[auto_minmax(0,1fr)] md:gap-x-6">
        <Row label="卡数" hint={pick.gpuCount === 0 ? "仅 CPU 作业" : undefined}>
          <div className="inline-flex h-7 items-center rounded-md ring-1 ring-inset ring-line-strong" role="group" aria-label="GPU 卡数">
            <button
              type="button"
              onClick={() => setCount(pick.gpuCount - 1)}
              disabled={pick.gpuCount <= 0}
              aria-label="减少一张"
              className="grid h-full w-7 place-items-center rounded-l-md text-ink-3 hover:bg-surface-3 hover:text-ink disabled:text-ink-4 disabled:hover:bg-transparent"
            >
              <Minus className="size-3.5" />
            </button>
            <span className="min-w-[4.5rem] border-x border-line px-2 text-center text-[12px] tabular-nums text-ink" aria-live="polite">
              <b className="font-semibold">{pick.gpuCount}</b> 张 GPU
            </span>
            <button
              type="button"
              onClick={() => setCount(pick.gpuCount + 1)}
              disabled={pick.gpuCount >= MAX_PICK_GPUS}
              aria-label="增加一张"
              className="grid h-full w-7 place-items-center rounded-r-md text-ink-3 hover:bg-surface-3 hover:text-ink disabled:text-ink-4 disabled:hover:bg-transparent"
            >
              <Plus className="size-3.5" />
            </button>
          </div>
        </Row>

        <Row label="分区">
          <ChoiceChip active={pick.partition === null} onClick={() => onChange({ ...pick, partition: null })}>
            不限
          </ChoiceChip>
          {partitions.map((p) => (
            <ChoiceChip
              key={p}
              active={pick.partition === p}
              onClick={() => onChange({ ...pick, partition: pick.partition === p ? null : p })}
              title={`Slurm 分区 ${p}`}
            >
              {zoneLabel(p, zoneLabels)}
            </ChoiceChip>
          ))}
        </Row>
      </div>
    </div>
  );
});

/**
 * 实时显存: the free VRAM one card must have right now. Presets + a custom GiB box; the box keeps
 * only the half-typed text, the committed value lives in the pick (null = no filter). Standby
 * machines without live readings and machines whose cards are all smaller drop into the stash.
 */
function FreeVramRow({ value, onChange }: { value: number | null; onChange: (v: number | null) => void }) {
  const [draft, setDraft] = useState("");
  const active = typeof value === "number" && value > 0 ? value : null;
  const draftValue = parseFreeVramGiB(draft);
  // A preset click, 重置 or 放宽 replaces the value: a draft that no longer matches it is dropped.
  const shownDraft = draft !== "" && (draftValue === (active ?? 0) || Number.isNaN(draftValue)) ? draft : "";
  const invalid = shownDraft !== "" && Number.isNaN(draftValue);
  const custom = active !== null && !FREE_VRAM_PRESETS.includes(active);
  const pickPreset = (v: number | null) => {
    setDraft("");
    onChange(v);
  };
  return (
    <Row label="实时显存" hint="单卡剩余 ≥">
      <ChoiceChip active={active === null} onClick={() => pickPreset(null)} dataVram="0" title="不按实时剩余显存筛选">
        不限
      </ChoiceChip>
      {FREE_VRAM_PRESETS.map((g) => (
        <ChoiceChip
          key={g}
          active={active === g}
          onClick={() => pickPreset(active === g ? null : g)}
          dataVram={String(g)}
          title={`至少一张可调度 GPU 实时剩余显存 ≥ ${g} GiB；待机 / 无实时遥测的机器进入收纳区，提交时按 --exclude 排除`}
        >
          ≥{g}G
        </ChoiceChip>
      ))}
      <label className="relative inline-flex shrink-0" title="自定义：单卡实时剩余显存下限（GiB，0–1024）">
        <span className="sr-only">自定义实时剩余显存下限（GiB）</span>
        <input
          data-testid="free-vram-custom"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          value={shownDraft}
          placeholder={custom && active !== null ? gibText(active) : "自定义"}
          aria-invalid={invalid || undefined}
          onChange={(e) => {
            const raw = e.target.value;
            setDraft(raw);
            const v = parseFreeVramGiB(raw);
            if (v === null) {
              if (draft !== "" || custom) onChange(null);
            } else if (!Number.isNaN(v)) {
              onChange(v > 0 ? v : null);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setDraft("");
              if (shownDraft !== "" || custom) onChange(null);
              e.currentTarget.blur();
            }
          }}
          className={cn(
            "h-7 w-[4.5rem] rounded-md bg-transparent pl-2 pr-5 text-[12px] tabular-nums text-ink outline-none ring-1 ring-inset transition-colors placeholder:text-ink-4 focus:ring-accent/60",
            invalid ? "ring-crit/60" : custom ? "bg-raised ring-line-bright" : "ring-line hover:ring-line-strong"
          )}
        />
        <span aria-hidden="true" className="pointer-events-none absolute right-1.5 top-1/2 -translate-y-1/2 text-[11px] text-ink-4">
          G
        </span>
      </label>
    </Row>
  );
}

function Row({ label, hint, children }: { label: string; hint?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5 sm:flex-row sm:items-start sm:gap-3">
      <div className="flex shrink-0 items-baseline gap-2 sm:w-[5.5rem] sm:flex-col sm:gap-0 sm:pt-1.5">
        <span className="text-[11.5px] font-medium text-ink-2">{label}</span>
        {hint && <span className="text-[10.5px] leading-tight text-ink-4">{hint}</span>}
      </div>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">{children}</div>
    </div>
  );
}

function ChoiceChip({
  active,
  onClick,
  title,
  dataAttr,
  dataVram,
  children,
}: {
  active: boolean;
  onClick: () => void;
  title?: string;
  /** GPU model key, exposed as `data-gpu-type` for the UI smoke test. */
  dataAttr?: string;
  /** Free-VRAM preset (GiB, "0" = 不限), exposed as `data-vram-preset` for the UI smoke test. */
  dataVram?: string;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      title={title}
      data-gpu-type={dataAttr}
      data-vram-preset={dataVram}
      className={cn(
        "inline-flex h-7 items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 text-[12px] font-medium ring-1 ring-inset transition-colors duration-150",
        active ? "bg-raised text-ink shadow-card ring-line-bright" : "text-ink-3 ring-line hover:text-ink-2 hover:ring-line-strong"
      )}
    >
      {children}
    </button>
  );
}

type FeatureState = "any" | "require" | "exclude";

/**
 * Two-part chip: the label toggles "must have" (accent fill + check); the attached ⊘ toggles
 * "must not have" (crit outline, struck label). The machine count says how many hosts qualify.
 */
function FeatureChip({
  feature,
  count,
  state,
  onRequire,
  onExclude,
}: {
  feature: string;
  count: number;
  state: FeatureState;
  onRequire: () => void;
  onExclude: () => void;
}) {
  const label = featureLabel(feature);
  const none = count === 0;
  return (
    <span
      data-feature={feature}
      data-state={state}
      className={cn(
        "inline-flex h-7 items-stretch overflow-hidden rounded-md ring-1 ring-inset transition-colors duration-150",
        state === "require" ? "bg-accent/10 ring-accent/45" : state === "exclude" ? "bg-crit/[0.06] ring-crit/40" : "ring-line"
      )}
    >
      <button
        type="button"
        aria-pressed={state === "require"}
        onClick={onRequire}
        title={`${featureTitle(feature) ?? label}：${count} 台机器具备${state === "require" ? "，再次点击取消" : "，点击设为必须"}`}
        className={cn(
          "inline-flex items-center gap-1.5 whitespace-nowrap pl-2.5 pr-2 text-[12px] font-medium",
          state === "require" ? "text-accent" : state === "exclude" ? "text-crit line-through decoration-crit/60" : none ? "text-ink-4" : "text-ink-2 hover:text-ink"
        )}
      >
        {state === "require" && <Check className="size-3.5 shrink-0" />}
        {label}
        <span className={cn("text-[10.5px] tabular-nums", state === "require" ? "text-accent/80" : "text-ink-4")}>{count}</span>
      </button>
      <button
        type="button"
        aria-pressed={state === "exclude"}
        onClick={onExclude}
        aria-label={`排除 ${label}`}
        title={state === "exclude" ? `取消排除 ${label}` : `排除带 ${label} 的机器`}
        className={cn(
          "grid w-6 place-items-center border-l transition-colors",
          state === "exclude"
            ? "border-crit/30 bg-crit/10 text-crit"
            : state === "require"
              ? "border-accent/25 text-accent/50 hover:text-crit"
              : "border-line text-ink-4 hover:bg-surface-3 hover:text-crit"
        )}
      >
        <Ban className="size-3" />
      </button>
    </span>
  );
}
