import React, { useId, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Check, ChevronDown, ChevronRight, Laptop, Monitor, Network, Plus, Save, Server, TriangleAlert, Wrench, X } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { DialogTitle } from "../../components/ui/Dialog";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import {
  ACCELERATOR_CHOICES,
  acceleratorCollected,
  acceleratorLabel,
  CAPABILITY_FEATURES,
  featureLabel,
  featureTitle,
  isZoneId,
  sortFeatures,
  zoneDisplayTier,
  ZONES,
  type ZoneLabels,
} from "../../lib/fleet";
import { collapse, spring } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { StaticHostConfig, ZoneId } from "../../types";
import { jumpHostError, maskReasonsPayload, SSH_ALIAS_RE, SSH_USER_RE, validPort, validSshHost } from "./host-form";

/** Matches the backend default group for static-ssh hosts. */
export const DEFAULT_GROUP = "局域网 / ET";

interface FormState {
  id: string;
  name: string;
  group: string;
  local: boolean;
  alias: string;
  host: string;
  port: string;
  user: string;
  jumpHost: string;
  os: StaticHostConfig["os"];
  accelerator: StaticHostConfig["accelerator"];
  gpuFilter: string;
  tags: string;
  note: string;
  enabled: boolean;
  zone: ZoneId;
  slurmNode: string;
  features: string[];
  excludedGpus: number[];
  /** Why each masked card is out, keyed by physical index (`hardware_fault[:detail]`). */
  excludedGpuReasons: Record<string, string>;
  /**
   * Preserved while the mask is unchanged; reset to `{}` as soon as excludedGpus changes, so the hub
   * re-derives the physical → Slurm GRES index map instead of keeping one built for the old mask.
   */
  physicalToSlurmIndex: Record<string, number>;
}

const FEATURE_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$/;
const SUGGESTED_FEATURES = [...CAPABILITY_FEATURES, "vram16g", "vram24g", "vram32g", "vram48g", "vram80g"];
/** At least one 8-GPU board is offered; more appear for bigger nodes (hub caps indices at 128). */
const MIN_GPU_SLOTS = 8;
const MAX_GPU_INDEX = 128;
const REASON_RE = /^[A-Za-z0-9_.:-]{1,64}$/;
const REASON_SUGGESTIONS = [
  "hardware_fault",
  "hardware_fault:ecc",
  "hardware_fault:xid",
  "hardware_fault:pcie",
  "hardware_fault:thermal",
  "hardware_fault:fan",
];

function asZone(z: string | undefined): ZoneId {
  return isZoneId(z) ? z : "zone-a";
}

function sameIndexSet(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  const sb = new Set(b);
  return a.every((x) => sb.has(x));
}

function toForm(h: StaticHostConfig | null): FormState {
  return {
    id: h?.id ?? "",
    name: h?.name ?? "",
    group: h?.group ?? DEFAULT_GROUP,
    local: Boolean(h?.local),
    alias: h?.alias ?? "",
    host: h?.host ?? "",
    port: String(h?.port || 22),
    user: h?.user || "root",
    jumpHost: h?.jumpHost ?? "",
    os: h?.os ?? "linux",
    // The hub reads an empty accelerator as NVIDIA: show (and save) it as such.
    accelerator: h?.accelerator || "nvidia",
    gpuFilter: h?.gpuFilter ?? "",
    tags: (h?.tags ?? []).join(", "),
    note: h?.note ?? "",
    enabled: h?.enabled ?? true,
    zone: asZone(h?.zone),
    slurmNode: h?.slurmNode && h.slurmNode !== h.id ? h.slurmNode : "",
    features: (h?.features ?? []).filter((f) => !f.startsWith("zone-")),
    excludedGpus: [...(h?.excludedGpus ?? [])].sort((a, b) => a - b),
    excludedGpuReasons: { ...(h?.excludedGpuReasons ?? {}) },
    physicalToSlurmIndex: { ...(h?.physicalToSlurmIndex ?? {}) },
  };
}

export function toPayload(f: FormState): Partial<StaticHostConfig> {
  const id = f.id.trim();
  const excluded = [...f.excludedGpus].sort((a, b) => a - b);
  // Every masked card gets a reason; a cleared field resets to hardware_fault on the hub.
  const reasons = maskReasonsPayload(excluded, f.excludedGpuReasons);
  return {
    id,
    name: f.name.trim() || id,
    group: f.group.trim() || DEFAULT_GROUP,
    local: f.local,
    alias: f.local ? "" : f.alias.trim(),
    host: f.local ? "" : f.host.trim(),
    port: Number(f.port) || 22,
    user: f.user.trim() || "root",
    jumpHost: f.local ? "" : f.jumpHost.trim(),
    os: f.os,
    accelerator: f.accelerator,
    gpuFilter: f.gpuFilter.trim(),
    tags: f.tags
      .split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean),
    note: f.note.trim(),
    enabled: f.enabled,
    zone: f.zone,
    slurmNode: f.slurmNode.trim() || id,
    features: sortFeatures(f.features),
    excludedGpus: excluded,
    excludedGpuReasons: reasons,
    physicalToSlurmIndex: f.physicalToSlurmIndex,
  };
}

/** Same rule as the hub (`nodes_admin._HOST_ID_RE`). */
const HOST_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;

function validate(f: FormState): string | null {
  const id = f.id.trim();
  if (!id) return "请填写节点 ID";
  if (!HOST_ID_RE.test(id)) return "节点 ID 须以字母或数字开头，仅允许字母、数字、点、横线和下划线，最长 80 个字符";
  if (!f.local && !f.alias.trim() && !f.host.trim()) return "SSH 别名或主机地址至少填写一项（或改用本机直采）";
  if (!f.local) {
    const alias = f.alias.trim();
    if (alias) {
      if (alias.startsWith("-") || !SSH_ALIAS_RE.test(alias)) return "SSH 别名须以字母或数字开头，仅允许字母、数字、点、横线和下划线";
    } else {
      if (!validSshHost(f.host.trim())) return "主机地址须为主机名、IPv4 或 IPv6 地址，不能包含空格、@ 或以 - 开头";
      if (!validPort(f.port.trim())) return "SSH 端口须在 1–65535 之间";
      const user = f.user.trim();
      if (user && (user.startsWith("-") || !SSH_USER_RE.test(user))) return "SSH 用户名仅允许字母、数字、点、横线和下划线";
    }
    const jump = f.jumpHost.trim();
    if (jump) {
      const jumpErr = jumpHostError(jump);
      if (jumpErr) return jumpErr;
    }
  }
  if (f.slurmNode.trim() && !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(f.slurmNode.trim())) {
    return "Slurm 节点名仅允许字母、数字、点、横线和下划线，且以字母或数字开头";
  }
  if (f.gpuFilter.trim()) {
    try {
      new RegExp(f.gpuFilter.trim());
    } catch {
      return "GPU 型号过滤不是有效的正则表达式";
    }
  }
  for (const i of f.excludedGpus) {
    const r = (f.excludedGpuReasons[String(i)] ?? "").trim();
    if (r && !REASON_RE.test(r)) return `GPU ${i} 的屏蔽原因仅允许字母、数字及 _ . : -，最长 64 个字符`;
  }
  return null;
}

const INPUT =
  "h-9 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

function Field({
  label,
  hint,
  required,
  className,
  children,
}: {
  label: string;
  hint?: React.ReactNode;
  required?: boolean;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <label className={cn("block min-w-0", className)}>
      <span className="mb-1 flex items-center gap-1 text-[11.5px] font-medium text-ink-2">
        {label}
        {required && <span className="text-crit">*</span>}
      </span>
      {children}
      {hint && <span className="mt-1 block text-[11px] leading-snug text-ink-3">{hint}</span>}
    </label>
  );
}

/** Group of buttons — must NOT be a <label> (a label would forward clicks to the first button). */
function ChoiceField({ label, hint, children }: { label: string; hint?: React.ReactNode; children: React.ReactNode }) {
  const labelId = useId();
  return (
    <div role="group" aria-labelledby={labelId} className="min-w-0">
      <div id={labelId} className="mb-1 text-[11.5px] font-medium text-ink-2">
        {label}
      </div>
      {children}
      {hint && <div className="mt-1.5 text-[11px] leading-snug text-ink-3">{hint}</div>}
    </div>
  );
}

function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={cn(
        "relative h-5 w-9 shrink-0 rounded-full ring-1 ring-inset transition-colors duration-200",
        checked ? "bg-ok ring-ok/40" : "bg-surface-4 ring-line-strong"
      )}
    >
      <motion.span
        className="absolute left-0.5 top-0.5 size-4 rounded-full bg-white shadow-[0_1px_2px_rgb(0_0_0/0.3)]"
        initial={false}
        animate={{ x: checked ? 16 : 0 }}
        transition={spring.pill}
      />
    </button>
  );
}

const MODE_OPTIONS: SegmentedOption<"ssh" | "local">[] = [
  { value: "ssh", label: "SSH 远程", icon: Network },
  { value: "local", label: "本机直采", icon: Laptop },
];

/**
 * static-ssh hosts live in Zone A / B / C; "云端" is for cloud-provider instances and is only offered
 * when a legacy host config already carries it (so opening the editor never silently rewrites it).
 * Below `sm` the tier suffix is dropped so four segments still fit a 390px dialog.
 */
function zoneOptions(current: ZoneId, zoneLabels?: ZoneLabels): SegmentedOption<ZoneId>[] {
  return ZONES.filter((z) => z.id !== "cloud" || current === "cloud").map((z) => {
    // Hub-configured name (snapshot.zoneLabels) first, else the built-in tier; none → just the label.
    const tier = zoneDisplayTier(z.id, zoneLabels);
    const full = tier ? `${z.label}（${tier}）` : z.label;
    return {
      value: z.id,
      label: (
        <>
          <span className="sm:hidden">{z.label}</span>
          <span className="hidden sm:inline">{full}</span>
        </>
      ),
      title: z.id === "cloud" ? `${z.title}（static-ssh 主机建议改为 Zone A / B / C）` : tier ? `${full}：${z.title}` : z.title,
    };
  });
}

const OS_OPTIONS: SegmentedOption<StaticHostConfig["os"]>[] = [
  { value: "linux", label: "Linux", icon: Server },
  { value: "windows", label: "Windows", icon: Monitor },
];

interface HostEditorProps {
  /** Host being edited, or null for a new host. Remount (key) to reset. */
  initial: StaticHostConfig | null;
  existingIds: string[];
  saving: boolean;
  onSubmit: (payload: Partial<StaticHostConfig>) => void;
  onCancel: () => void;
  /** GPUs the live node reports (max physical index + 1): the mask board offers at least this many slots. */
  gpuSlots?: number;
  /** Deployment zone names from the Hub (`snapshot.zoneLabels`), shown after Zone A / B / C. */
  zoneLabels?: ZoneLabels;
}

/** Rendered inside a `<Dialog>`: the heading is its `DialogTitle` (Radix wires `aria-labelledby`). */
export const HostEditor: React.FC<HostEditorProps> = ({ initial, existingIds, saving, onSubmit, onCancel, gpuSlots, zoneLabels }) => {
  const [form, setForm] = useState<FormState>(() => toForm(initial));
  const [touched, setTouched] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(() =>
    Boolean(
      initial &&
        (initial.gpuFilter ||
          (initial.tags && initial.tags.length > 0) ||
          initial.note ||
          (initial.features && initial.features.filter((f) => !f.startsWith("zone-")).length > 0) ||
          (initial.excludedGpus && initial.excludedGpus.length > 0) ||
          (initial.slurmNode && initial.slurmNode !== initial.id) ||
          (initial.zone && initial.zone !== "zone-a"))
    )
  );
  const set = (patch: Partial<FormState>) => setForm((f) => ({ ...f, ...patch }));

  const error = validate(form);
  const editing = initial !== null;
  const originalId = initial?.id ?? "";
  const trimmedId = form.id.trim();
  const idChanged = editing && trimmedId !== "" && trimmedId !== originalId;
  const overwrites = !editing && existingIds.includes(trimmedId);

  // Five-plus vendor kinds never fit a half-width segmented control at 390 px: a native select.
  // Legacy kinds (`rocm`, …) are only listed when the host already carries them.
  const acceleratorOptions = useMemo<ReadonlyArray<StaticHostConfig["accelerator"]>>(
    () => (ACCELERATOR_CHOICES.includes(form.accelerator) ? ACCELERATOR_CHOICES : [...ACCELERATOR_CHOICES, form.accelerator]),
    [form.accelerator]
  );

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        setTouched(true);
        if (!error) onSubmit(toPayload(form));
      }}
      className="space-y-4"
      noValidate
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <DialogTitle className="text-[15px] font-semibold tracking-[-0.01em] text-ink">
            {editing ? (
              <>
                编辑主机 <span className="font-mono text-[13px] font-normal text-ink-3">{originalId}</span>
              </>
            ) : (
              "新增主机"
            )}
          </DialogTitle>
          <p className="mt-0.5 text-[12px] text-ink-3">保存后当前会话立即热重载生效，采集连接即时重建。</p>
        </div>
        <Button size="icon-sm" variant="ghost" icon={X} onClick={onCancel} aria-label="关闭（Esc）" title="关闭（Esc）" />
      </div>

      {/* Collection mode first: it decides which fields matter */}
      <ChoiceField
        label="采集方式"
        hint={
          form.local
            ? "本机直采，免 SSH：由 Hub 所在主机直接执行 nvidia-smi 等采集命令。"
            : "通过 ~/.ssh/config 中的别名，或 用户@地址 连接；支持跳板机。"
        }
      >
        <Segmented<"ssh" | "local">
          id="collect-mode"
          ariaLabel="采集方式"
          value={form.local ? "local" : "ssh"}
          onChange={(v) => set({ local: v === "local" })}
          stretch
          size="md"
          options={MODE_OPTIONS}
        />
      </ChoiceField>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Field
          label="节点 ID"
          required
          hint={
            idChanged ? (
              <span className="text-warn">修改 ID 会另存为新主机，原主机保留</span>
            ) : overwrites ? (
              <span className="text-warn">该 ID 已存在，保存将覆盖原配置</span>
            ) : (
              "字母或数字开头；可用字母、数字、点、横线、下划线；≤ 80 字符"
            )
          }
        >
          <input
            value={form.id}
            onChange={(e) => set({ id: e.target.value })}
            placeholder="gpu-node-01"
            autoComplete="off"
            spellCheck={false}
            autoFocus={!editing}
            className={cn(INPUT, "font-mono")}
          />
        </Field>
        <Field label="显示名称">
          <input value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="GPU Node 01" className={INPUT} />
        </Field>
      </div>

      <AnimatePresence initial={false}>
        {!form.local && (
          <motion.div
            key="ssh-fields"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={collapse}
            className="overflow-hidden"
          >
            <div className="grid grid-cols-1 gap-3 rounded-xl border border-line bg-surface-2 p-3 sm:grid-cols-2">
              <Field label="SSH 别名（优先）" hint="填写后忽略下方地址、端口与用户">
                <input
                  value={form.alias}
                  onChange={(e) => set({ alias: e.target.value })}
                  placeholder="gpu-node-01"
                  autoComplete="off"
                  spellCheck={false}
                  className={cn(INPUT, "font-mono")}
                />
              </Field>
              <Field label="跳板机（可选）" hint="等同 ssh -J">
                <input
                  value={form.jumpHost}
                  onChange={(e) => set({ jumpHost: e.target.value })}
                  placeholder="bastion"
                  autoComplete="off"
                  spellCheck={false}
                  className={cn(INPUT, "font-mono")}
                />
              </Field>
              <Field label="主机地址">
                <input
                  value={form.host}
                  onChange={(e) => set({ host: e.target.value })}
                  placeholder="gpu-01.example.com"
                  disabled={Boolean(form.alias.trim())}
                  autoComplete="off"
                  spellCheck={false}
                  className={cn(INPUT, "font-mono")}
                />
              </Field>
              <div className="grid grid-cols-[5.5rem_minmax(0,1fr)] gap-3">
                <Field label="端口">
                  <input
                    value={form.port}
                    onChange={(e) => set({ port: e.target.value.replace(/[^\d]/g, "") })}
                    inputMode="numeric"
                    placeholder="22"
                    disabled={Boolean(form.alias.trim())}
                    className={cn(INPUT, "font-mono")}
                  />
                </Field>
                <Field label="用户">
                  <input
                    value={form.user}
                    onChange={(e) => set({ user: e.target.value })}
                    placeholder="root"
                    disabled={Boolean(form.alias.trim())}
                    autoComplete="off"
                    spellCheck={false}
                    className={cn(INPUT, "font-mono")}
                  />
                </Field>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <ChoiceField label="操作系统">
          <Segmented<StaticHostConfig["os"]>
            id="host-os"
            ariaLabel="操作系统"
            value={form.os}
            onChange={(v) => set({ os: v })}
            stretch
            options={OS_OPTIONS}
          />
        </ChoiceField>
        <Field
          label="加速卡"
          hint={
            acceleratorCollected(form.accelerator) ? undefined : (
              <span className="text-warn">预留：暂未实现该加速卡的 GPU 采集，仅采集 CPU / 内存</span>
            )
          }
        >
          <span className="relative block">
            <select
              value={form.accelerator}
              onChange={(e) => set({ accelerator: e.target.value as StaticHostConfig["accelerator"] })}
              aria-label="加速卡类型"
              data-testid="host-accelerator"
              className={cn(INPUT, "cursor-pointer appearance-none pr-8")}
            >
              {acceleratorOptions.map((a) => (
                <option key={a} value={a}>
                  {acceleratorLabel(a)}
                  {ACCELERATOR_CHOICES.includes(a) ? "" : "（当前配置）"}
                </option>
              ))}
            </select>
            <ChevronDown aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-3" />
          </span>
        </Field>
      </div>

      <div className="rounded-xl border border-line bg-surface-2/60">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          aria-expanded={showAdvanced}
          className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left text-[12px] font-medium text-ink-2 transition-colors hover:text-ink"
        >
          <span className="flex items-center gap-1.5">
            {showAdvanced ? <ChevronDown className="size-3.5 text-ink-3" /> : <ChevronRight className="size-3.5 text-ink-3" />}
            高级配置（分组、区域、Slurm 能力标签、故障卡屏蔽与备注）
          </span>
          <span className="font-mono text-[11px] text-ink-4">
            {ZONES.find((z) => z.id === form.zone)?.label ?? "Zone A"}
            {form.features.length ? ` / ${form.features.length} 标签` : ""}
            {form.excludedGpus.length ? ` / 屏蔽 ${form.excludedGpus.length} 卡` : ""}
          </span>
        </button>

        <AnimatePresence initial={false}>
          {showAdvanced && (
            <motion.div
              key="host-advanced"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={collapse}
              className="overflow-hidden"
            >
              <div className="space-y-3 border-t border-line p-3">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <Field label="分组">
                    <input value={form.group} onChange={(e) => set({ group: e.target.value })} placeholder={DEFAULT_GROUP} className={INPUT} />
                  </Field>
                  <Field label="GPU 型号过滤（可选）" hint="按型号名正则匹配，留空采集全部 GPU">
                    <input
                      value={form.gpuFilter}
                      onChange={(e) => set({ gpuFilter: e.target.value })}
                      placeholder="4090|5090"
                      spellCheck={false}
                      className={cn(INPUT, "font-mono")}
                    />
                  </Field>
                  <Field label="标签" hint="逗号分隔">
                    <input value={form.tags} onChange={(e) => set({ tags: e.target.value })} placeholder="Mesh, 4090" className={INPUT} />
                  </Field>
                  <Field label="备注">
                    <input value={form.note} onChange={(e) => set({ note: e.target.value })} className={INPUT} />
                  </Field>
                </div>

                <SchedulingSection
                  form={form}
                  set={set}
                  gpuSlots={gpuSlots ?? 0}
                  maskChanged={!sameIndexSet(form.excludedGpus, initial?.excludedGpus ?? [])}
                  zoneLabels={zoneLabels}
                />
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <div className="flex items-center gap-3 rounded-xl border border-line bg-surface-2 px-3 py-2.5">
        <Switch checked={form.enabled} onChange={(v) => set({ enabled: v })} label="启用采集" />
        <div className="min-w-0 text-[12px]">
          <div className="font-medium text-ink">{form.enabled ? "启用采集" : "暂不采集"}</div>
          <div className="text-ink-3">{form.enabled ? "保存后立即连接并出现在资源看板" : "保留配置，但不建立连接"}</div>
        </div>
      </div>

      <AnimatePresence initial={false}>
        {touched && error && (
          <motion.div
            key="err"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={collapse}
            className="overflow-hidden"
          >
            <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3 py-2 text-[12px] text-ink-2">
              <TriangleAlert className="mt-px size-3.5 shrink-0 text-crit" />
              {error}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-wrap items-center justify-end gap-2 border-t border-line pt-4">
        <span className="mr-auto text-[11.5px] text-ink-3">立即生效，删除后可撤销</span>
        <Button variant="ghost" size="md" onClick={onCancel}>
          取消
        </Button>
        <Button type="submit" variant="primary" size="md" icon={Save} disabled={saving}>
          {saving ? "保存中…" : "保存并热重载"}
        </Button>
      </div>
    </form>
  );
};

/**
 * Zone, Slurm node name, capability tags (`--constraint` features) and fault-masked GPUs. Tags and
 * masks are chips — the same vocabulary as the dashboard and the jobs picker.
 */
function SchedulingSection({
  form,
  set,
  gpuSlots,
  maskChanged,
  zoneLabels,
}: {
  form: FormState;
  set: (patch: Partial<FormState>) => void;
  gpuSlots: number;
  maskChanged: boolean;
  /** Deployment zone names from the Hub, appended to the Zone A / B / C choices. */
  zoneLabels?: ZoneLabels;
}) {
  const [extra, setExtra] = useState("");
  const [extraSlots, setExtraSlots] = useState(0);
  const reasonListId = useId();
  const extraClean = extra.trim().toLowerCase();
  const extraInvalid = extraClean !== "" && !FEATURE_RE.test(extraClean);
  const options = sortFeatures([...SUGGESTED_FEATURES, ...form.features]);
  const zoneOpts = useMemo(() => zoneOptions(form.zone, zoneLabels), [form.zone, zoneLabels]);
  const maxMasked = form.excludedGpus.length ? Math.max(...form.excludedGpus) + 1 : 0;
  const slotCount = Math.min(MAX_GPU_INDEX + 1, Math.max(MIN_GPU_SLOTS, gpuSlots, maxMasked) + extraSlots);
  const slots = Array.from({ length: slotCount }, (_, i) => i);
  const masked = [...form.excludedGpus].sort((a, b) => a - b);

  const toggleFeature = (f: string) =>
    set({ features: form.features.includes(f) ? form.features.filter((x) => x !== f) : [...form.features, f] });
  // A new mask invalidates the stored physical → Slurm index map: send {} and let the hub re-derive it.
  const toggleGpu = (i: number) => {
    const on = form.excludedGpus.includes(i);
    const reasons = { ...form.excludedGpuReasons };
    if (on) delete reasons[String(i)];
    set({
      excludedGpus: on ? form.excludedGpus.filter((x) => x !== i) : [...form.excludedGpus, i],
      excludedGpuReasons: reasons,
      physicalToSlurmIndex: {},
    });
  };
  const setReason = (i: number, value: string) =>
    set({ excludedGpuReasons: { ...form.excludedGpuReasons, [String(i)]: value } });
  const addExtra = () => {
    if (!extraClean || extraInvalid) return;
    if (!form.features.includes(extraClean)) set({ features: [...form.features, extraClean] });
    setExtra("");
  };

  return (
    <div className="space-y-3 rounded-xl border border-line p-3" data-testid="host-scheduling">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[12.5px] font-semibold text-ink">调度与区域</span>
        <span className="text-[11px] text-ink-4">与 Slurm 节点特征一致，作业页按这些条件选卡</span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <ChoiceField label="区域">
          <Segmented<ZoneId> id="host-zone" ariaLabel="调度区域" value={form.zone} onChange={(v) => set({ zone: v })} stretch options={zoneOpts} />
        </ChoiceField>
        <Field label="Slurm 节点名" hint="留空 = 与节点 ID 相同">
          <input
            value={form.slurmNode}
            onChange={(e) => set({ slurmNode: e.target.value })}
            placeholder={form.id.trim() || "gpu-node-01"}
            autoComplete="off"
            spellCheck={false}
            className={cn(INPUT, "font-mono")}
          />
        </Field>
      </div>

      <ChoiceField label="能力标签" hint="精度 / 互联 / 显存档位，写入 Slurm Features 供 --constraint 使用">
        <div className="flex flex-wrap items-center gap-1.5">
          {options.map((f) => {
            const on = form.features.includes(f);
            return (
              <button
                key={f}
                type="button"
                aria-pressed={on}
                onClick={() => toggleFeature(f)}
                title={featureTitle(f) ?? f}
                className={cn(
                  "inline-flex h-7 items-center gap-1 rounded-md px-2 text-[12px] font-medium ring-1 ring-inset transition-colors",
                  on ? "bg-accent/10 text-accent ring-accent/45" : "text-ink-3 ring-line hover:text-ink-2 hover:ring-line-strong"
                )}
              >
                {on && <Check className="size-3.5" />}
                {featureLabel(f)}
              </button>
            );
          })}
          <span className="inline-flex h-7 items-center rounded-md ring-1 ring-inset ring-line focus-within:ring-accent/50">
            <input
              value={extra}
              onChange={(e) => setExtra(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  addExtra();
                }
              }}
              placeholder="自定义标签"
              aria-label="自定义能力标签"
              spellCheck={false}
              className={cn("h-full w-24 bg-transparent px-2 font-mono text-[11.5px] text-ink outline-none placeholder:text-ink-4", extraInvalid && "text-crit")}
            />
            <button
              type="button"
              onClick={addExtra}
              disabled={!extraClean || extraInvalid}
              aria-label="添加标签"
              className="grid h-full w-6 place-items-center border-l border-line text-ink-3 hover:text-ink disabled:text-ink-4"
            >
              <Plus className="size-3.5" />
            </button>
          </span>
        </div>
      </ChoiceField>

      <ChoiceField
        label="故障屏蔽的 GPU"
        hint={
          <>
            {masked.length
              ? `物理序号 ${masked.join(", ")} 不参与调度、空闲统计与告警，不会被自动恢复`
              : "按 nvidia-smi 物理序号点选坏卡；被屏蔽的卡在看板上显示为红色斜纹"}
            {maskChanged && (
              <span className="mt-0.5 block text-warn" data-testid="mask-remap-note">
                屏蔽列表已变更：保存后 Hub 将按新列表重新推导 Slurm GRES 序号映射
              </span>
            )}
          </>
        }
      >
        <div className="flex flex-wrap gap-1.5" data-testid="gpu-mask-slots">
          {slots.map((i) => {
            const on = form.excludedGpus.includes(i);
            return (
              <button
                key={i}
                type="button"
                aria-pressed={on}
                onClick={() => toggleGpu(i)}
                title={on ? `取消屏蔽 GPU ${i}` : `把 GPU ${i} 标记为故障屏蔽`}
                className={cn(
                  "relative grid h-9 w-8 place-items-center overflow-hidden rounded-md text-[11.5px] font-medium tabular-nums ring-1 ring-inset transition-colors",
                  on ? "hatch-crit text-crit ring-crit/50" : "bg-surface-2 text-ink-3 ring-line hover:text-ink-2 hover:ring-line-strong"
                )}
              >
                {on ? <Wrench className="size-3.5" /> : i}
                {on && <span className="absolute bottom-0.5 text-[9px] leading-none">{i}</span>}
              </button>
            );
          })}
          {slotCount <= MAX_GPU_INDEX && (
            <button
              type="button"
              onClick={() => setExtraSlots((n) => n + 1)}
              aria-label="增加一个 GPU 槽位"
              title="节点超过当前槽位数时，增加一个 GPU 序号"
              className="grid h-9 w-8 place-items-center rounded-md border border-dashed border-line-strong text-ink-3 hover:text-ink-2"
            >
              <Plus className="size-3.5" />
            </button>
          )}
        </div>
        {masked.length > 0 && (
          <div className="mt-2.5 space-y-1.5" data-testid="gpu-mask-reasons">
            {masked.map((i) => (
              <label key={i} className="flex min-w-0 items-center gap-2">
                <span className="w-12 shrink-0 text-[11.5px] font-medium tabular-nums text-crit">GPU {i}</span>
                <input
                  value={form.excludedGpuReasons[String(i)] ?? ""}
                  onChange={(e) => setReason(i, e.target.value)}
                  placeholder="hardware_fault"
                  list={reasonListId}
                  aria-label={`GPU ${i} 屏蔽原因`}
                  autoComplete="off"
                  spellCheck={false}
                  className={cn(INPUT, "h-8 font-mono text-[11.5px]")}
                />
              </label>
            ))}
            <datalist id={reasonListId}>
              {REASON_SUGGESTIONS.map((r) => (
                <option key={r} value={r} />
              ))}
            </datalist>
          </div>
        )}
      </ChoiceField>
    </div>
  );
}
