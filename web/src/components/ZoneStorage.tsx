import React, { memo, useMemo } from "react";
import {
  CircleAlert,
  CircleCheck,
  CircleX,
  File as FileIcon,
  Folder,
  FolderOpen,
  FolderSymlink,
  HardDrive,
  RefreshCw,
  Wrench,
} from "lucide-react";
import { formatTime } from "../lib/format";
import { cn, copyText } from "../lib/utils";
import { refreshZoneStorage, useZoneStorage } from "../lib/zone-storage";
import {
  entryPath,
  offlineEnvLine,
  sortZoneStorage,
  visibleEntries,
  zoneHealthMeta,
  zoneStorageForNode,
  zoneStorageLabel,
  type ZoneHealthTone,
} from "../lib/zone-storage-model";
import type { ZoneLabels } from "../lib/fleet";
import type { NodeSnapshot, ZoneStorageDirEntry, ZoneStorageEntry } from "../types";
import { Button } from "./ui/Button";
import { CopyButton } from "./ui/CopyButton";
import { Pill } from "./ui/Pill";
import { toast } from "./ui/Toast";

// Zone 公共目录 — each Zone's shared folder (auto-mounted on every node of the Zone), its live
// mount health and its top-level folders, so a job can load models / datasets offline
// (`HF_HUB_OFFLINE=1`) instead of downloading them at runtime. Read-only; no polling.

const HEALTH_ICON: Record<ZoneHealthTone, React.ComponentType<{ className?: string }>> = {
  ok: CircleCheck,
  neutral: FolderOpen,
  warn: CircleAlert,
  crit: CircleX,
};

const KIND_ICON: Record<string, React.ComponentType<{ className?: string }>> = {
  dir: Folder,
  symlink: FolderSymlink,
  file: FileIcon,
};

function copyEntry(path: string): void {
  void copyText(path).then((ok) =>
    toast.push(ok ? { tone: "ok", text: "已复制路径", detail: path } : { tone: "crit", text: "复制失败", detail: path })
  );
}

/** Health badge of a Zone folder: icon + label (colour is never the only cue); shared with the 共享存储 page. */
export function HealthPill({ health }: { health: string }) {
  const meta = zoneHealthMeta(health);
  return (
    <Pill tone={meta.tone} icon={HEALTH_ICON[meta.tone]} title={meta.title}>
      {meta.label}
    </Pill>
  );
}

export { HEALTH_ICON as ZONE_HEALTH_ICON };

/**
 * Deep link to the 共享存储 page (`#/storage`, or `#/storage/<zone>` for one Zone): a plain anchor,
 * so Back returns here and the shell's hash routing does the navigation.
 */
function ManageLink({ zone }: { zone?: string | null }) {
  const href = zone ? `#/storage/${encodeURIComponent(zone)}` : "#/storage";
  return (
    <a
      href={href}
      data-testid="zone-storage-manage"
      title="在共享存储页查看容量、逐级浏览目录与修改挂载配置"
      className="inline-flex h-6 shrink-0 select-none items-center gap-1 whitespace-nowrap rounded-md bg-surface px-2 text-[11px] font-medium text-ink-2 ring-1 ring-inset ring-line-strong transition-colors duration-150 hover:bg-surface-2 hover:text-ink hover:ring-line-bright"
    >
      <Wrench className="size-3 shrink-0" />
      打开管理
    </a>
  );
}

function emptyLine(entry: ZoneStorageEntry): { text: string; crit: boolean } {
  if (entry.health === "error") return { text: `探测失败：${entry.error || "未知错误"}`, crit: true };
  if (entry.health === "unmounted" || !entry.exists) {
    return { text: `探测节点${entry.probeNode ? ` ${entry.probeNode} ` : ""}上不存在该目录，挂载后作业即可离线读取`, crit: false };
  }
  return { text: "目录为空", crit: false };
}

/** Top-level folders as copy chips (click = copy the full path) + "+N" for the rest. */
function EntryChips({ entry, limit, label }: { entry: ZoneStorageEntry; limit: number; label: string }) {
  const { shown, more } = visibleEntries(entry, limit);
  if (shown.length === 0) {
    const empty = emptyLine(entry);
    return <p className={cn("min-w-0 break-words text-[11px]", empty.crit ? "text-crit" : "text-ink-3")}>{empty.text}</p>;
  }
  return (
    <ul aria-label={`${label} 顶层目录`} className="flex min-w-0 flex-wrap gap-1" data-testid="zone-entries">
      {shown.map((e: ZoneStorageDirEntry) => {
        const Icon = KIND_ICON[e.kind] ?? FileIcon;
        const path = entryPath(entry.mountPath, e.name);
        return (
          <li key={e.name} className="min-w-0 max-w-full">
            <button
              type="button"
              onClick={() => copyEntry(path)}
              title={`复制：${path}`}
              className="inline-flex h-6 max-w-full items-center gap-1 rounded-md bg-surface px-1.5 text-[11px] text-ink-2 ring-1 ring-inset ring-line transition-colors hover:bg-surface-2 hover:text-ink"
            >
              <Icon className="size-3 shrink-0 text-ink-4" />
              <span className="truncate font-mono">{e.name}</span>
            </button>
          </li>
        );
      })}
      {more > 0 && (
        <li className="inline-flex h-6 items-center px-1 text-[11px] tabular-nums text-ink-4" title={`共 ${shown.length + more} 项`}>
          +{more}
        </li>
      )}
    </ul>
  );
}

function MountPath({ path }: { path: string }) {
  return (
    <span className="flex min-w-0 items-center gap-1">
      <code
        data-testid="zone-mount-path"
        title={path}
        className="min-w-0 truncate rounded-md bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] text-ink-2 ring-1 ring-inset ring-line"
      >
        {path}
      </code>
      <CopyButton value={path} label={null} size="icon-sm" variant="ghost" title={`复制路径：${path}`} />
    </span>
  );
}

function OfflineEnvCopy({ entry }: { entry: ZoneStorageEntry }) {
  const env = offlineEnvLine(entry);
  return <CopyButton value={env} label="复制离线变量" title={`复制：${env}`} />;
}

/** One Zone row of the Jobs strip; memoised on the (stable) report entry. */
const ZoneRow = memo(function ZoneRow({
  entry,
  candidate,
  zoneLabels,
}: {
  entry: ZoneStorageEntry;
  candidate: boolean;
  zoneLabels?: ZoneLabels;
}) {
  const label = zoneStorageLabel(entry, zoneLabels);
  return (
    <li
      data-zone={entry.zone}
      data-health={entry.health}
      className="grid min-w-0 grid-cols-1 gap-x-3 gap-y-1.5 px-3 py-2.5 sm:grid-cols-[minmax(7rem,auto)_minmax(0,1fr)_auto] sm:items-start"
    >
      <div className="flex min-w-0 items-center gap-1.5 sm:pt-0.5">
        <span className="truncate text-[12px] font-medium text-ink">{label}</span>
        <HealthPill health={entry.health} />
        {candidate && (
          <span className="shrink-0 text-[10.5px] text-accent" title="当前选卡条件的候选节点位于此 Zone">
            候选
          </span>
        )}
      </div>
      <div className="min-w-0 space-y-1.5">
        <MountPath path={entry.mountPath} />
        <EntryChips entry={entry} limit={6} label={label} />
      </div>
      <div className="flex items-center sm:justify-end sm:pt-0.5">
        <OfflineEnvCopy entry={entry} />
      </div>
    </li>
  );
});

function RefreshButton({ loading }: { loading: boolean }) {
  return (
    <Button
      size="xs"
      variant="ghost"
      icon={RefreshCw}
      iconClassName={loading ? "opacity-40" : undefined}
      onClick={() => void refreshZoneStorage()}
      disabled={loading}
      title="重新探测挂载状态与目录（绕过 Hub 缓存）"
      data-testid="zone-storage-refresh"
    >
      刷新
    </Button>
  );
}

/**
 * Jobs page strip: every Zone's shared folder. Renders nothing on a Hub without the zones module.
 * `candidateZones` marks the Zones holding the current picker's candidate nodes.
 */
export function ZoneStoragePanel({
  candidateZones,
  className,
  zoneLabels,
}: {
  candidateZones?: ReadonlySet<string>;
  className?: string;
  /** Deployment zone names from the Hub (`snapshot.zoneLabels`, stable identity via `useZoneLabels`). */
  zoneLabels?: ZoneLabels;
}) {
  const { status, data, error, loading } = useZoneStorage();
  const zones = useMemo(() => sortZoneStorage(data?.zones ?? []), [data]);
  if (status === "absent" || status === "idle") return null;
  const checkedAt = data?.checkedAt ?? 0;

  return (
    <section aria-label="Zone 公共目录" data-testid="zone-storage" className={cn("min-w-0", className)}>
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <HardDrive className="size-3.5 shrink-0 text-ink-4" />
        <h3 className="text-[12.5px] font-semibold text-ink">Zone 公共目录</h3>
        <span className="min-w-0 text-[11px] text-ink-3">
          作业内离线读取模型与数据集：
          <code className="rounded bg-surface-2 px-1 py-px font-mono text-[10.5px] text-ink-2 ring-1 ring-inset ring-line">HF_HUB_OFFLINE=1</code>
        </span>
        <span className="ml-auto flex shrink-0 items-center gap-1.5">
          {checkedAt > 0 && <span className="text-[10.5px] tabular-nums text-ink-4">探测于 {formatTime(checkedAt)}</span>}
          <RefreshButton loading={loading} />
          <ManageLink />
        </span>
      </header>

      {error && (
        <p data-testid="zone-storage-error" className="mt-1 min-w-0 break-words text-[11px] text-crit">
          {data ? `刷新失败（${error}），显示上一次的结果` : `读取失败：${error}`}
        </p>
      )}

      {data ? (
        zones.length > 0 ? (
          <ul className="mt-2 divide-y divide-line rounded-lg ring-1 ring-inset ring-line">
            {zones.map((z) => (
              <ZoneRow key={z.zone} entry={z} candidate={Boolean(candidateZones?.has(z.zone))} zoneLabels={zoneLabels} />
            ))}
          </ul>
        ) : (
          <p className="mt-2 text-[11.5px] text-ink-3">Hub 尚未发现任何 Zone（节点未标注 zone 字段，也无 zone-* 调度特征）。</p>
        )
      ) : (
        !error && <p className="mt-2 text-[11.5px] text-ink-3">读取中…</p>
      )}
    </section>
  );
}

/** Node drawer section: the shared folder of the node's Zone, its full top-level listing, copy actions. */
export function NodeZoneStorage({
  node,
  zoneLabels,
}: {
  node: Pick<NodeSnapshot, "id" | "zone" | "features">;
  zoneLabels?: ZoneLabels;
}) {
  const { status, data, error, loading } = useZoneStorage();
  const entry = zoneStorageForNode(data, node);
  const label = entry ? zoneStorageLabel(entry, zoneLabels) : "";
  // Older Hub, or a node outside every Zone with a shared folder (e.g. cloud instances): no section.
  if (status === "absent" || status === "idle" || (data && !entry && !error)) return null;

  return (
    <section aria-label="Zone 公共目录" data-testid="node-zone-storage" className="rounded-xl border border-line">
      <header className="flex min-w-0 items-center justify-between gap-2 border-b border-line px-3.5 py-2.5">
        <h3 className="flex min-w-0 items-center gap-1.5 text-[12.5px] font-semibold text-ink">
          <HardDrive className="size-3.5 shrink-0 text-ink-4" />
          <span className="truncate">Zone 公共目录</span>
          {entry && <span className="shrink-0 font-normal text-ink-3">{label}</span>}
        </h3>
        <span className="flex shrink-0 items-center gap-1.5">
          <RefreshButton loading={loading} />
          <ManageLink zone={entry?.zone} />
        </span>
      </header>
      <div className="space-y-2 px-3.5 py-3" data-zone={entry?.zone} data-health={entry?.health}>
        {error && (
          <p data-testid="zone-storage-error" className="min-w-0 break-words text-[11px] text-crit">
            {data ? `刷新失败（${error}）` : `读取失败：${error}`}
          </p>
        )}
        {!data || !entry ? (
          !error && <p className="text-[11.5px] text-ink-3">读取中…</p>
        ) : (
          <>
            <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5">
              <HealthPill health={entry.health} />
              <span className="min-w-0 flex-1">
                <MountPath path={entry.mountPath} />
              </span>
              <OfflineEnvCopy entry={entry} />
            </div>
            <EntryChips entry={entry} limit={24} label={label} />
            <p className="flex min-w-0 flex-wrap gap-x-2 gap-y-0.5 text-[11px] text-ink-4">
              {entry.probeNode && <span>探测节点 {entry.probeNode}</span>}
              {entry.mountCheckMethod && <span className="font-mono">{entry.mountCheckMethod}</span>}
              {entry.checkedAt > 0 && (
                <span className="tabular-nums">
                  {formatTime(entry.checkedAt)}
                  {entry.cached ? "（Hub 缓存）" : ""}
                </span>
              )}
              <span>作业环境：HF_HUB_OFFLINE=1 时从此目录加载，不再在线下载</span>
            </p>
          </>
        )}
      </div>
    </section>
  );
}
