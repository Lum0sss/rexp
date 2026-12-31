import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Box,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  CircleSlash,
  Download,
  FileText,
  HardDrive,
  Hourglass,
  Info,
  Layers,
  PenLine,
  RefreshCw,
  ShieldAlert,
  Trash2,
  TriangleAlert,
  UserRound,
  Wrench,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill, type PillTone } from "../../components/ui/Pill";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { formatBytes } from "../../lib/format";
import { collapse } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { ContainerImageItem, ImportContainerResponse, JobsContainersResponse, SlurmJob } from "../../types";
import {
  advancedSummary,
  deriveSqshFilename,
  hasAdvanced,
  importErrors,
  isLocalImage,
  shortImageName,
  supportBadge,
  type ContainerCompat,
  type ContainerDraft,
  type ContainerErrors,
  type ContainerSupport,
  type SupportTone,
} from "./container-model";
import { JobLogsDialog } from "./JobLogsDialog";
import { CommandArea, Field, TextInput, ToggleRow } from "./launch-fields";

/** Cached images shown before 显示全部 (a big image directory must not push 提交 off the panel). */
const LOCAL_PREVIEW = 6;

const BADGE_TONE: Record<SupportTone, { tone: PillTone; icon: React.ComponentType<{ className?: string }> }> = {
  ok: { tone: "ok", icon: CircleCheck },
  unknown: { tone: "neutral", icon: CircleDashed },
  off: { tone: "standby", icon: CircleSlash },
};

const COMPAT_META: Record<ContainerCompat["tone"], { icon: React.ComponentType<{ className?: string }>; text: string; icon2: string }> = {
  ok: { icon: CircleCheck, text: "text-ink-3", icon2: "text-ok" },
  warn: { icon: TriangleAlert, text: "text-warn", icon2: "" },
  crit: { icon: CircleAlert, text: "text-crit", icon2: "" },
};

interface ContainerSectionProps {
  draft: ContainerDraft;
  onChange: (next: ContainerDraft) => void;
  /** Node support from the Slurm capabilities (always present: the panel hides the section otherwise). */
  support: ContainerSupport;
  /** Where the job can land with this image (null = no image). */
  compat: ContainerCompat | null;
  errors: ContainerErrors;
  canWrite: boolean;
  /** Admin-only destructive actions such as deleting cached `.sqsh` files. */
  isAdmin?: boolean;
  /** Live active queue jobs for tracking submitted import job state. */
  activeJobs?: SlurmJob[];
  /** Recent history jobs for detecting completed / failed import jobs. */
  historyJobs?: SlurmJob[];
  /** Picker partition: an import job lands on that partition's nodes (and their shared disk). */
  partition: string | null;
  /** Mode-specific line, e.g. an experiment needs rexp inside the image. */
  note?: string;
  /** An import job was submitted: refresh the queue so it shows up at once. */
  onImported: () => void;
  /**
   * 重新探测 succeeded: the Hub's per-node support changed, so the capabilities behind the support
   * badge, the compat line / submit blocker and the candidates' Enroot tags are re-read at once.
   */
  onRefreshed?: () => void;
  /** Called when the local `.sqsh` catalog loads or updates so the launch panel knows per-node availability. */
  onCatalogChange?: (localImages: ReadonlyArray<ContainerImageItem>) => void;
}

/**
 * 容器环境 of the launch panel: one folded row (status badge + chosen image) that opens into the
 * image field, the cached `.sqsh` / preset quick picks, where the image can run, an inline import
 * and the advanced Pyxis options. The catalog is read the first time the section opens.
 */
export function ContainerSection({
  draft,
  onChange,
  support,
  compat,
  errors,
  canWrite,
  isAdmin = false,
  activeJobs = [],
  historyJobs = [],
  partition,
  note,
  onImported,
  onRefreshed,
  onCatalogChange,
}: ContainerSectionProps) {
  const [open, setOpen] = useState(() => draft.image.trim() !== "");
  const [advancedOpen, setAdvancedOpen] = useState(() => hasAdvanced(draft));
  /** undefined = not read yet; null = this Hub has no catalog route. */
  const [catalog, setCatalog] = useState<JobsContainersResponse | null | undefined>(undefined);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [showAllLocal, setShowAllLocal] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<ContainerImageItem | null>(null);
  const [deleting, setDeleting] = useState(false);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  /** A catalog answer arrived (a failed read leaves it false, so the next open reads again). */
  const loadedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /** Resolves true only when this (still current) read stored an answer. */
  const load = useCallback(async (refresh: boolean): Promise<boolean> => {
    const seq = ++seqRef.current;
    setLoading(true);
    setLoadError(null);
    try {
      const res = await api.fetchJobsContainers(refresh);
      if (!mountedRef.current || seq !== seqRef.current) return false;
      setCatalog(res);
      loadedRef.current = true;
      return true;
    } catch (err) {
      if (!mountedRef.current || seq !== seqRef.current) return false;
      setLoadError(errorText(err));
      return false;
    } finally {
      if (mountedRef.current && seq === seqRef.current) setLoading(false);
    }
  }, []);

  // Read the cached catalog when the section opens until one read succeeds (never polled);
  // 重新探测 is the explicit, expensive live re-probe.
  useEffect(() => {
    if (!open || loadedRef.current) return;
    void load(false);
  }, [open, load]);

  useEffect(() => {
    onCatalogChange?.(catalog?.localImages ?? []);
  }, [catalog, onCatalogChange]);

  const reprobe = async () => {
    if (await load(true)) onRefreshed?.();
  };

  const handleImportCompleted = useCallback(() => {
    void load(true);
  }, [load]);

  const confirmDeleteImage = async () => {
    const target = deleteTarget;
    if (!target || deleting) return;
    setDeleting(true);
    try {
      await api.deleteContainerImage(target.path, target.nodes?.[0]);
      if (!mountedRef.current) return;
      setCatalog((prev) =>
        prev ? { ...prev, localImages: prev.localImages.filter((item) => item.path !== target.path) } : prev
      );
      if (draft.image.trim() === target.path) {
        onChange({ ...draft, image: "" });
      }
      setDeleteTarget(null);
      toast.push({ tone: "ok", text: `已删除镜像 ${target.name}`, detail: target.path });
      void load(true);
    } catch (err) {
      toast.push({ tone: "crit", text: `删除镜像 ${target.name} 失败`, detail: errorText(err) });
    } finally {
      if (mountedRef.current) setDeleting(false);
    }
  };

  const set = (patch: Partial<ContainerDraft>) => onChange({ ...draft, ...patch });
  const image = draft.image.trim();
  const active = image !== "";
  const badge = supportBadge(support);
  const badgeMeta = BADGE_TONE[badge.tone];
  const locals = catalog?.localImages ?? [];
  const presets = catalog?.presets ?? [];
  const shownLocals = showAllLocal ? locals : locals.slice(0, LOCAL_PREVIEW);
  const compatMeta = compat ? COMPAT_META[compat.tone] : null;
  const CompatIcon = compatMeta?.icon ?? CircleCheck;
  // Errors inside a folded part must stay visible on its header (the submit blocker names them too).
  const advancedError = errors.workdir ?? errors.mounts ?? errors.name ?? errors.save ?? null;
  const sectionError = errors.image ?? advancedError;

  return (
    <section
      aria-label="容器环境"
      data-testid="container-section"
      data-open={open ? "true" : "false"}
      data-image={image || undefined}
      className={cn(
        "min-w-0 rounded-lg ring-1 ring-inset transition-colors",
        !open && sectionError ? "bg-crit/[0.03] ring-crit/35" : active ? "bg-accent/[0.04] ring-accent/30" : "ring-line"
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        data-testid="container-toggle"
        data-error={sectionError ? "true" : undefined}
        className="flex w-full min-w-0 items-center gap-2.5 rounded-lg px-2.5 py-2 text-left"
      >
        <Box className={cn("size-3.5 shrink-0", active ? "text-accent" : "text-ink-4")} />
        <span className="min-w-0 flex-1">
          <span className="flex min-w-0 items-baseline gap-1.5">
            <span className="shrink-0 text-[12px] font-medium text-ink-2">容器环境</span>
            <span className="min-w-0 truncate text-[10.5px] text-ink-4">Enroot / Pyxis</span>
          </span>
          <span data-testid="container-summary" className="block min-w-0 truncate text-[10.5px] text-ink-4" title={image || undefined}>
            {active ? (
              <>
                <span className="font-mono text-ink-2">{shortImageName(image)}</span>
                {draft.writable && <span className="ml-1.5 font-medium text-accent">RW</span>}
              </>
            ) : (
              "未启用，宿主环境直接运行"
            )}
          </span>
        </span>
        {!open && sectionError && (
          <span data-testid="container-error-flag" className="flex shrink-0">
            <Pill tone="crit" icon={CircleAlert} title={sectionError}>
              需修正
            </Pill>
          </span>
        )}
        <span data-testid="container-support" data-tone={badge.tone} className="flex shrink-0">
          <Pill tone={badgeMeta.tone} icon={badgeMeta.icon} title={badge.title}>
            {badge.text}
          </Pill>
        </span>
        {open ? <ChevronDown className="size-3.5 shrink-0 text-ink-3" /> : <ChevronRight className="size-3.5 shrink-0 text-ink-3" />}
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="container-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={collapse}
            className="overflow-hidden"
          >
            <div className="space-y-3 border-t border-line p-2.5" data-testid="container-body">
              {note && (
                <p className="flex items-start gap-1.5 text-[11px] leading-relaxed text-ink-3">
                  <Info className="mt-0.5 size-3.5 shrink-0 text-ink-4" />
                  <span className="min-w-0">{note}</span>
                </p>
              )}

              <Field label="镜像" hint="OCI 镜像 URI 或本地 .sqsh 路径" error={errors.image}>
                <span className="relative block">
                  <TextInput
                    value={draft.image}
                    onChange={(v) => set({ image: v })}
                    placeholder="nvcr.io/nvidia/pytorch:25.01-py3"
                    mono
                    invalid={!!errors.image}
                    ariaLabel="容器镜像"
                    testId="container-image-input"
                    className="pr-8"
                  />
                  {draft.image !== "" && (
                    <button
                      type="button"
                      onClick={() => set({ image: "" })}
                      aria-label="清空镜像"
                      title="清空镜像，改回宿主环境运行"
                      data-testid="container-image-clear"
                      className="absolute right-1 top-1/2 grid size-6 -translate-y-1/2 place-items-center rounded-md text-ink-4 transition-colors hover:bg-surface-3 hover:text-ink"
                    >
                      <X className="size-3.5" />
                    </button>
                  )}
                </span>
              </Field>

              {compat && compatMeta && (
                <p
                  data-testid="container-compat"
                  data-tone={compat.tone}
                  data-excluded={compat.autoExcluded.join(",") || undefined}
                  className={cn("flex items-start gap-1.5 text-[11px] leading-relaxed", compatMeta.text)}
                >
                  <CompatIcon className={cn("mt-0.5 size-3.5 shrink-0", compatMeta.icon2)} />
                  <span className="min-w-0 break-words">{compat.text}</span>
                </p>
              )}

              <div data-testid="container-catalog" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex min-w-0 items-baseline gap-1.5 text-[11.5px] font-medium text-ink-2">
                    本地缓存
                    <span className="font-mono text-[10.5px] font-normal text-ink-4">.sqsh</span>
                    {catalog && <span className="text-[10.5px] font-normal tabular-nums text-ink-4">{locals.length}</span>}
                  </span>
                  <Button
                    size="xs"
                    variant="ghost"
                    icon={RefreshCw}
                    iconClassName={loading ? "opacity-40" : undefined}
                    onClick={() => void reprobe()}
                    disabled={loading}
                    title="重新探测各节点的 Enroot / Pyxis 与镜像目录（逐台 SSH，可能需要几秒）"
                    data-testid="container-refresh"
                    className="-my-1 px-1.5"
                  >
                    重新探测
                  </Button>
                </div>
                {loadError && (
                  <div data-testid="container-catalog-error" className="flex min-w-0 items-start gap-1.5 text-[11px] text-crit">
                    <CircleAlert className="mt-px size-3.5 shrink-0" />
                    <span className="min-w-0 flex-1 break-words">镜像目录读取失败：{loadError}</span>
                    {/* Retry reads the Hub's cached catalog again, never the per-node SSH re-probe. */}
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => void load(false)}
                      disabled={loading}
                      title="重新读取镜像目录（Hub 缓存，不逐台 SSH）"
                      data-testid="container-catalog-retry"
                      className="h-5 px-1.5"
                    >
                      重试
                    </Button>
                  </div>
                )}
                {catalog === undefined ? (
                  loading && <p className="text-[11px] text-ink-4">读取镜像目录…</p>
                ) : catalog === null ? (
                  <p className="text-[11px] text-ink-4">当前 Hub 不提供镜像目录，可直接填写镜像地址</p>
                ) : locals.length === 0 ? (
                  <p data-testid="container-local-empty" className="text-[11px] leading-relaxed text-ink-4">
                    镜像目录里还没有 .sqsh，可用下方「拉取镜像到共享盘」预先导入
                  </p>
                ) : (
                  <div className="flex min-w-0 flex-wrap gap-1.5">
                    {shownLocals.map((img) => {
                      const imgNodes = img.nodes ?? [];
                      const totalSupported = catalog?.supportedNodes?.length || support.supported.length;
                      const showNodeScope = imgNodes.length > 0 && totalSupported > 0 && imgNodes.length < totalSupported;
                      return (
                        <span key={img.path} className="inline-flex max-w-full items-center gap-0.5">
                          <PickChip
                            active={image === img.path}
                            onClick={() => set({ image: img.path })}
                            icon={HardDrive}
                            testId="container-local-image"
                            dataPath={img.path}
                            title={[img.path, img.sizeBytes > 0 ? formatBytes(img.sizeBytes) : "", imgNodes.length ? `节点 ${imgNodes.join(", ")}` : ""]
                              .filter(Boolean)
                              .join("\n")}
                          >
                            <span className="min-w-0 truncate font-mono">{img.name}</span>
                            {img.sizeBytes > 0 && (
                              <span data-testid="container-local-size" className={cn("shrink-0 tabular-nums", image === img.path ? "text-accent/75" : "text-ink-4")}>
                                {formatBytes(img.sizeBytes)}
                              </span>
                            )}
                            {showNodeScope && (
                              <span
                                data-testid="container-local-nodes"
                                className={cn(
                                  "shrink-0 rounded px-1 py-px font-mono text-[10px] leading-tight",
                                  image === img.path ? "bg-accent/15 text-accent" : "bg-surface-3 text-ink-3"
                                )}
                              >
                                {imgNodes.join(", ")}
                              </span>
                            )}
                          </PickChip>
                          {isAdmin && (
                            <button
                              type="button"
                              onClick={() => setDeleteTarget(img)}
                              aria-label={`删除镜像 ${img.name}`}
                              title={`删除缓存镜像 ${img.path}（仅管理员）`}
                              data-testid="container-local-delete"
                              data-path={img.path}
                              className="grid size-7 shrink-0 place-items-center rounded-md text-ink-4 transition-colors hover:bg-crit/10 hover:text-crit"
                            >
                              <Trash2 className="size-3.5" />
                            </button>
                          )}
                        </span>
                      );
                    })}
                    {locals.length > LOCAL_PREVIEW && (
                      <button
                        type="button"
                        onClick={() => setShowAllLocal((v) => !v)}
                        className="inline-flex h-7 items-center rounded-md px-2 text-[11px] text-ink-3 hover:bg-surface-3 hover:text-ink"
                      >
                        {showAllLocal ? "收起" : `显示全部 ${locals.length} 个`}
                      </button>
                    )}
                  </div>
                )}

                {presets.length > 0 && (
                  <>
                    <span className="block pt-0.5 text-[11.5px] font-medium text-ink-2">常用预设</span>
                    <div className="flex min-w-0 flex-wrap gap-1.5">
                      {presets.map((p) => (
                        <PickChip
                          key={p.id}
                          active={image === p.image}
                          onClick={() => set({ image: p.image })}
                          icon={Layers}
                          testId="container-preset"
                          dataImage={p.image}
                          title={[p.label, p.image, p.tags.join(", ")].filter(Boolean).join("\n")}
                        >
                          <span className="min-w-0 truncate font-mono">{shortImageName(p.image)}</span>
                        </PickChip>
                      ))}
                    </div>
                  </>
                )}
              </div>

              <ImportImage
                seed={draft.image}
                targetDir={catalog?.imageDirs[0] ?? null}
                partition={partition}
                canWrite={canWrite}
                activeJobs={activeJobs}
                historyJobs={historyJobs}
                onUse={(path) => set({ image: path })}
                onImported={onImported}
                onImportCompleted={handleImportCompleted}
              />

              <Fold
                open={advancedOpen}
                onToggle={() => setAdvancedOpen((v) => !v)}
                icon={Wrench}
                title="高级选项"
                aside={active ? advancedSummary(draft) : "选择镜像后生效"}
                alert={advancedError}
                testId="container-advanced-toggle"
              >
                <div className="space-y-2.5" data-testid="container-advanced">
                  <div className="grid grid-cols-2 gap-2">
                    <Field label="容器内工作目录" error={errors.workdir}>
                      <TextInput
                        value={draft.workdir}
                        onChange={(v) => set({ workdir: v })}
                        placeholder="/workspace"
                        mono
                        invalid={!!errors.workdir}
                        ariaLabel="容器内工作目录"
                        testId="container-workdir"
                      />
                    </Field>
                    <Field label="持久容器名" hint="可选" error={errors.name}>
                      <TextInput
                        value={draft.name}
                        onChange={(v) => set({ name: v })}
                        placeholder="my-env"
                        mono
                        invalid={!!errors.name}
                        ariaLabel="持久容器名"
                        testId="container-name"
                      />
                    </Field>
                  </div>
                  <Field label="绑定挂载" hint="每行一条 宿主机路径:容器路径[:ro|rw]" error={errors.mounts}>
                    <CommandArea
                      value={draft.mounts}
                      onChange={(v) => set({ mounts: v })}
                      rows={2}
                      placeholder="/mnt/zone-shared:/data:ro"
                      invalid={!!errors.mounts}
                      ariaLabel="绑定挂载"
                      testId="container-mounts"
                    />
                  </Field>
                  <ToggleRow
                    on={draft.writable}
                    onToggle={() => set({ writable: !draft.writable })}
                    icon={PenLine}
                    title="可写层"
                    subtitle={<FlagSubtitle text="容器内可装包、改文件" flag="--container-writable" />}
                    testId="container-writable"
                  />
                  <ToggleRow
                    on={draft.remapRoot}
                    onToggle={() => set({ remapRoot: !draft.remapRoot })}
                    icon={ShieldAlert}
                    title="容器内 root 映射"
                    subtitle={<FlagSubtitle text="用户命名空间内的 root，不提升宿主权限" flag="--container-remap-root" />}
                    testId="container-remap-root"
                  />
                  <ToggleRow
                    on={draft.mountHome}
                    onToggle={() => set({ mountHome: !draft.mountHome })}
                    icon={UserRound}
                    title="挂载宿主 Home"
                    subtitle={draft.mountHome ? "默认开启，容器内直接读写你的 Home" : <span className="font-mono">--no-container-mount-home</span>}
                    testId="container-mount-home"
                  />
                  <Field label="退出时保存为 .sqsh" hint="可选，镜像目录或工作目录内" error={errors.save}>
                    <TextInput
                      value={draft.save}
                      onChange={(v) => set({ save: v })}
                      placeholder="/mnt/zone-shared/images/my-env.sqsh"
                      mono
                      invalid={!!errors.save}
                      ariaLabel="退出时保存为 .sqsh"
                      testId="container-save"
                    />
                  </Field>
                </div>
              </Fold>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <ConfirmDialog
        open={deleteTarget !== null}
        title={deleteTarget ? `删除缓存镜像 ${deleteTarget.name}？` : ""}
        consequence={
          deleteTarget ? (
            <>
              将永久删除共享盘上的 <code className="break-words font-mono text-[11.5px] text-ink">{deleteTarget.path}</code>
              ，后续引用该路径的作业将无法启动。
            </>
          ) : null
        }
        confirmLabel="删除镜像"
        busy={deleting}
        onConfirm={() => void confirmDeleteImage()}
        onClose={() => setDeleteTarget(null)}
      />
    </section>
  );
}

function importStateMeta(state: string): {
  label: string;
  tone: PillTone;
  icon: React.ComponentType<{ className?: string }>;
  iconClass: string;
  boxClass: string;
} {
  const s = String(state || "").toLowerCase();
  if (s === "completed") {
    return { label: "已完成", tone: "ok", icon: CircleCheck, iconClass: "text-ok", boxClass: "bg-ok/[0.05] ring-ok/25" };
  }
  if (s === "running" || s === "preparing" || s === "verifying") {
    return { label: "导入中", tone: "accent", icon: Download, iconClass: "text-accent", boxClass: "bg-accent/[0.05] ring-accent/25" };
  }
  if (s === "failed") {
    return { label: "导入失败", tone: "crit", icon: CircleAlert, iconClass: "text-crit", boxClass: "bg-crit/[0.05] ring-crit/25" };
  }
  if (s === "cancelled" || s === "cancelling") {
    return { label: "已取消", tone: "standby", icon: CircleSlash, iconClass: "text-ink-3", boxClass: "bg-surface-2 ring-line-strong" };
  }
  if (s === "orphaned") {
    return { label: "已失联", tone: "warn", icon: TriangleAlert, iconClass: "text-warn", boxClass: "bg-warn/[0.05] ring-warn/25" };
  }
  return { label: "排队中", tone: "standby", icon: Hourglass, iconClass: "text-ink-3", boxClass: "bg-surface-2 ring-line-strong" };
}

/** Inline import: OCI image (+ optional `.sqsh` name) → a CPU Slurm job running `enroot import`. */
function ImportImage({
  seed,
  targetDir,
  partition,
  canWrite,
  activeJobs,
  historyJobs,
  onUse,
  onImported,
  onImportCompleted,
}: {
  /** The section's current image: prefilled when it is an OCI URI. */
  seed: string;
  targetDir: string | null;
  partition: string | null;
  canWrite: boolean;
  activeJobs: SlurmJob[];
  historyJobs: SlurmJob[];
  onUse: (path: string) => void;
  onImported: () => void;
  onImportCompleted: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [image, setImage] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ImportContainerResponse | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);
  const completedRefreshedRef = useRef<string | null>(null);
  const errs = importErrors(image, name);
  const typed = image.trim() !== "";
  const derived = typed && !errs.image ? deriveSqshFilename(image) : "";
  const blocked = canWrite ? null : "当前账号为只读（viewer），不能导入镜像";

  const liveJob = useMemo(() => {
    if (!result?.jobId) return null;
    return (
      activeJobs.find((j) => j.jobId === result.jobId) ??
      historyJobs.find((j) => j.jobId === result.jobId) ??
      null
    );
  }, [result?.jobId, activeJobs, historyJobs]);

  const liveState = String(liveJob?.state ?? result?.state ?? "queued").toLowerCase();
  const stateInfo = importStateMeta(liveState);
  const StateIcon = stateInfo.icon;

  const logsJob = useMemo<SlurmJob | null>(() => {
    if (liveJob) return liveJob;
    if (!result?.jobId) return null;
    return {
      jobId: result.jobId,
      name: `enroot-import-${shortImageName(result.image)}`,
      user: "",
      partition: partition ?? undefined,
      state: liveState,
      nodes: result.node || undefined,
      batchHost: result.node || undefined,
    };
  }, [liveJob, result, partition, liveState]);

  useEffect(() => {
    if (!result?.jobId || liveState !== "completed") return;
    if (completedRefreshedRef.current === result.jobId) return;
    completedRefreshedRef.current = result.jobId;
    onImportCompleted();
  }, [result?.jobId, liveState, onImportCompleted]);

  const toggle = () => {
    if (!open && !typed && seed.trim() && !isLocalImage(seed)) setImage(seed.trim());
    setOpen((v) => !v);
  };

  const submit = async () => {
    if (busy || blocked || errs.image || errs.name) return;
    setBusy(true);
    // A new attempt drops the previous answer: a failed retry must never leave an old success up.
    setResult(null);
    completedRefreshedRef.current = null;
    try {
      const res = await api.importContainerImage({ image, name, partition: partition ?? undefined });
      setResult(res);
      toast.push({
        tone: "ok",
        text: `已提交镜像导入作业 #${res.jobId || "?"}`,
        detail: `${res.node ? `在 ${res.node} 上` : ""}导入到 ${res.outputPath || "镜像目录"}，进度见作业队列`,
      });
      onImported();
    } catch (err) {
      toast.push({ tone: "crit", text: "镜像导入提交失败", detail: errorText(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Fold open={open} onToggle={toggle} icon={Download} title="拉取镜像到共享盘" aside="后台 CPU 作业" testId="container-import-toggle">
      <div className="space-y-2" data-testid="container-import-form">
        <Field label="OCI 镜像" error={typed ? errs.image : undefined}>
          <TextInput
            value={image}
            onChange={setImage}
            placeholder="nvcr.io/nvidia/pytorch:25.01-py3"
            mono
            invalid={typed && Boolean(errs.image)}
            ariaLabel="要导入的 OCI 镜像"
            testId="container-import-image"
          />
        </Field>
        <Field label=".sqsh 文件名" hint="可选" error={errs.name}>
          <TextInput
            value={name}
            onChange={setName}
            placeholder={derived || "按镜像名自动生成"}
            mono
            invalid={Boolean(errs.name)}
            ariaLabel=".sqsh 文件名"
            testId="container-import-name"
          />
        </Field>
        <p className="text-[10.5px] leading-relaxed text-ink-4">
          写入 <span className="break-all font-mono text-ink-3">{targetDir ?? "Hub 配置的镜像目录"}</span>
          ，在支持 Enroot 的节点上以 CPU 作业运行 enroot import（不占 GPU）{partition ? `，分区 ${partition}` : ""}
        </p>
        <Button
          variant="secondary"
          size="sm"
          icon={Download}
          iconClassName={busy ? "opacity-40" : undefined}
          className="w-full"
          disabled={busy || Boolean(blocked || errs.image || errs.name)}
          onClick={() => void submit()}
          title={blocked ?? undefined}
          data-testid="container-import-submit"
        >
          {busy ? "提交中…" : "提交导入作业"}
        </Button>
        {result && (
          <div
            data-testid="container-import-result"
            data-job-id={result.jobId}
            data-state={liveState}
            className={cn("space-y-1.5 rounded-md px-2.5 py-2 text-[11px] text-ink-2 ring-1 ring-inset", stateInfo.boxClass)}
          >
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <StateIcon className={cn("size-3.5 shrink-0", stateInfo.iconClass)} />
              <span className="min-w-0 flex-1 break-words">
                导入作业 <b className="font-mono font-medium">#{result.jobId || "?"}</b>
                {result.node ? `（${result.node}）` : ""}
              </span>
              <Pill tone={stateInfo.tone}>{stateInfo.label}</Pill>
            </div>
            {result.outputPath && (
              <code className="block min-w-0 break-words pl-5 font-mono text-[10.5px] text-ink-3">{result.outputPath}</code>
            )}
            <div className="flex flex-wrap items-center justify-end gap-1.5 pl-5">
              {result.jobId && (
                <Button
                  size="xs"
                  variant="ghost"
                  icon={FileText}
                  onClick={() => setLogsOpen(true)}
                  data-testid="container-import-logs"
                  title="查看该导入作业的实时输出日志"
                  className="-my-1 px-1.5"
                >
                  查看日志
                </Button>
              )}
              {result.outputPath && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={() => onUse(result.outputPath)}
                  data-testid="container-import-use"
                  title="导入完成后作业即可使用这个 .sqsh"
                  className="-my-1 px-1.5"
                >
                  使用此路径
                </Button>
              )}
            </div>
          </div>
        )}
      </div>

      <JobLogsDialog
        job={logsJob}
        open={logsOpen}
        placement={[]}
        stateLabel={stateInfo.label}
        onClose={() => setLogsOpen(false)}
      />
    </Fold>
  );
}

/** A toggle's subtitle: what it does, then the Pyxis flag on its own line (never an orphan wrap). */
function FlagSubtitle({ text, flag }: { text: string; flag: string }) {
  return (
    <>
      <span className="block text-pretty">{text}</span>
      <span className="block break-all font-mono">{flag}</span>
    </>
  );
}

/** A named fold inside the section (import / advanced): one-shot height tween on click, nothing idle. */
function Fold({
  open,
  onToggle,
  icon: Icon,
  title,
  aside,
  alert = null,
  testId,
  children,
}: {
  open: boolean;
  onToggle: () => void;
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  aside: string;
  /** A field inside has an error: while folded, the header shows it in place of the summary. */
  alert?: string | null;
  testId: string;
  children: React.ReactNode;
}) {
  const flagged = !open && Boolean(alert);
  return (
    <div className={cn("min-w-0 rounded-lg ring-1 ring-inset transition-colors", flagged ? "ring-crit/35" : "ring-line")}>
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        data-testid={testId}
        data-error={alert ? "true" : undefined}
        className="flex w-full min-w-0 items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-[11.5px] font-medium text-ink-2 transition-colors hover:text-ink"
      >
        <Icon className={cn("size-3.5 shrink-0", flagged ? "text-crit" : "text-ink-4")} />
        <span className="shrink-0">{title}</span>
        {flagged ? (
          <span data-testid={`${testId}-error`} className="flex min-w-0 flex-1 items-center justify-end gap-1 text-[10.5px] font-normal text-crit" title={alert ?? undefined}>
            <CircleAlert className="size-3 shrink-0" />
            <span className="min-w-0 truncate">{alert}</span>
          </span>
        ) : (
          <span className="min-w-0 flex-1 truncate text-right text-[10.5px] font-normal text-ink-4" title={aside}>
            {aside}
          </span>
        )}
        {open ? <ChevronDown className="size-3.5 shrink-0 text-ink-3" /> : <ChevronRight className="size-3.5 shrink-0 text-ink-3" />}
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="fold-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={collapse}
            className="overflow-hidden"
          >
            <div className="border-t border-line p-2.5">{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

/** Quick pick of the image field (cached `.sqsh` or preset); pressed = the current image. */
function PickChip({
  active,
  onClick,
  icon: Icon,
  title,
  testId,
  dataPath,
  dataImage,
  children,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ComponentType<{ className?: string }>;
  title?: string;
  testId: string;
  dataPath?: string;
  dataImage?: string;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      title={title}
      data-testid={testId}
      data-path={dataPath}
      data-image={dataImage}
      className={cn(
        "inline-flex h-7 min-w-0 max-w-full items-center gap-1.5 rounded-md px-2 text-[11.5px] ring-1 ring-inset transition-colors duration-150",
        active ? "bg-accent/10 text-accent ring-accent/45" : "text-ink-2 ring-line hover:text-ink hover:ring-line-strong"
      )}
    >
      {active ? <Check className="size-3.5 shrink-0" /> : <Icon className="size-3.5 shrink-0 text-ink-4" />}
      {children}
    </button>
  );
}
