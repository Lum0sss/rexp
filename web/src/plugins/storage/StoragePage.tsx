import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleX,
  Code2,
  File as FileIcon,
  FileText,
  Folder,
  FolderOpen,
  FolderSymlink,
  HardDrive,
  Info,
  Layers,
  Lock,
  MapPin,
  Monitor,
  Network,
  RefreshCw,
  RotateCcw,
  Rows3,
  Save,
  Search,
  SearchX,
  Server,
  TriangleAlert,
  Wrench,
  X,
} from "lucide-react";
import { MetricBar } from "../../components/MetricBar";
import { HealthPill, ZONE_HEALTH_ICON } from "../../components/ZoneStorage";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog, Dialog, DialogTitle } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { toast } from "../../components/ui/Toast";
import { api, ApiError } from "../../lib/api";
import type { ZoneLabels } from "../../lib/fleet";
import { formatTime } from "../../lib/format";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import { useTelemetryZoneLabels } from "../../lib/telemetry-store";
import { useZoneLabels } from "../../lib/zone-labels";
import { loadZoneStorage, refreshZoneStorage, replaceZoneStorageEntry, useZoneStorage } from "../../lib/zone-storage";
import { sortZoneStorage, zoneHealthMeta, zoneStorageLabel } from "../../lib/zone-storage-model";
import type { ZoneStorageConfig, ZoneStorageDirEntry, ZoneStorageEntry } from "../../types";
import {
  breadcrumbs,
  browseState,
  buildZoneConfigPayload,
  CAPACITY_CRIT_PCT,
  CAPACITY_WARN_PCT,
  capacityOf,
  configChanged,
  configFormOf,
  filterEntries,
  fullPath,
  groupHfEntries,
  HF_GROUP_LABEL,
  hasHfRepos,
  isNavigable,
  joinSubpath,
  kindLabel,
  NOTE_MAX,
  parentSubpath,
  probeModeText,
  SNIPPET_KINDS,
  SNIPPET_LABEL,
  snippetFor,
  storageErrorText,
  storageHash,
  undoPlan,
  validateZoneConfig,
  zoneEditBlock,
  zoneFromHash,
  type BrowseState,
  type CapacityReadout,
  type HfGroups,
  type SnippetKind,
  type ZoneConfigForm,
} from "./storage-model";

// 共享存储 — every Zone's auto-mounted shared folder: mount topology, capacity, copyable job
// snippets for the browsed folder and a read-only multi-level browser (HuggingFace cache aware);
// admins edit the mount path / probe node / note in place, with undo. No polling: every probe can
// cost the Hub an SSH round-trip, so reads happen on open, on navigation and on 刷新 only.

const INPUT =
  "h-9 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

const KIND_ICON: Record<string, React.ComponentType<{ className?: string }>> = {
  dir: Folder,
  symlink: FolderSymlink,
  file: FileIcon,
};

const HF_GROUP_ICON: Record<Exclude<keyof HfGroups, "other">, React.ComponentType<{ className?: string }>> = {
  models: Layers,
  datasets: FileText,
  spaces: Monitor,
};

type ViewMode = "hf" | "raw";

const VIEW_OPTIONS: ReadonlyArray<SegmentedOption<ViewMode>> = [
  { value: "hf", label: "HF 缓存", icon: Layers, title: "按 HuggingFace 仓库分组（models--org--name / datasets--org--name）" },
  { value: "raw", label: "原始目录", icon: Rows3, title: "按目录原样列出" },
];

const SNIPPET_OPTIONS: ReadonlyArray<SegmentedOption<SnippetKind>> = SNIPPET_KINDS.map((k) => ({ value: k, label: SNIPPET_LABEL[k] }));

const nodeCountText = (n: number) => (n > 0 ? `${n} 个节点` : "无节点");

/** Re-probe one Zone (Hub cache bypassed) and put its root listing into the shared report. */
async function reprobeZone(zone: string): Promise<ZoneStorageEntry | null> {
  const res = await api.refreshZoneStorageProbe(zone);
  const root = res.zone ?? res.zones.find((z) => z.zone === zone) ?? null;
  if (root) replaceZoneStorageEntry(root);
  return root;
}

/** The toast's 撤销: re-store the previous override, or drop the new one if there was none. */
async function undoConfig(zone: string, label: string, prev: ZoneStorageConfig | null): Promise<void> {
  const plan = undoPlan(prev);
  try {
    if (plan.kind === "put") {
      const res = await api.updateZoneStorage(zone, plan.payload);
      replaceZoneStorageEntry(res.zone);
    } else {
      await api.resetZoneStorage(zone);
      await reprobeZone(zone);
    }
    toast.push({ tone: "info", text: `已撤销 ${label} 的配置修改`, detail: "已恢复原配置并重新探测，各节点本机挂载未改动" });
  } catch (err) {
    toast.push({ tone: "crit", text: `撤销 ${label} 的配置失败`, detail: storageErrorText(err) });
  }
}

// ── Page ─────────────────────────────────────────────────────────────────────

interface Listing {
  key: string;
  entry: ZoneStorageEntry | null;
  error: string | null;
  loading: boolean;
}

export function StoragePage({ ctx }: { ctx: AppRuntimeContext }) {
  const { status, data, error, loading } = useZoneStorage();
  const rawZoneLabels = useTelemetryZoneLabels();
  const zoneLabels = useZoneLabels(rawZoneLabels ?? ctx.snapshot?.zoneLabels);
  const zones = useMemo(() => sortZoneStorage(data?.zones ?? []), [data]);
  const isAdmin = ctx.user?.role === "admin";

  const [selected, setSelected] = useState<string | null>(() => zoneFromHash(window.location.hash));
  const active = zones.find((z) => z.zone === selected) ?? zones[0] ?? null;
  const activeId = active?.zone ?? null;
  // A new mount path invalidates any sub-folder being browsed under the old one.
  const mountKey = active ? `${active.zone}\n${active.mountPath}` : "";

  const [loc, setLoc] = useState<{ key: string; subpath: string }>({ key: "", subpath: "" });
  const subpath = loc.key === mountKey ? loc.subpath : "";
  const [query, setQuery] = useState("");
  const [view, setView] = useState<ViewMode>("hf");
  const [snippet, setSnippet] = useState<SnippetKind>("env");
  const [refreshing, setRefreshing] = useState(false);
  const [configOpen, setConfigOpen] = useState(false);
  const [resetOpen, setResetOpen] = useState(false);
  const [resetBusy, setResetBusy] = useState(false);
  const [listing, setListing] = useState<Listing>({ key: "", entry: null, error: null, loading: false });
  const mountedRef = useRef(true);
  const seqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Deep links while the page is open (`#/storage/zone-b` from the drawer, Back / Forward).
  useEffect(() => {
    const sync = () => {
      const z = zoneFromHash(window.location.hash);
      if (z) setSelected(z);
    };
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, []);

  const selectZone = useCallback((zone: string) => {
    setSelected(zone);
    setQuery("");
    // replaceState: one history entry for the page, not one per Zone click.
    const want = storageHash(zone);
    if (window.location.hash !== want) window.history.replaceState(null, "", want);
  }, []);

  const navigate = useCallback(
    (next: string) => {
      setLoc({ key: mountKey, subpath: next });
      setQuery("");
    },
    [mountKey]
  );

  const loadListing = useCallback(async (zone: string, sub: string, refresh: boolean) => {
    const seq = ++seqRef.current;
    const key = `${zone}\n${sub}`;
    setListing((prev) => ({ key, entry: prev.key === key ? prev.entry : null, error: null, loading: true }));
    try {
      const entry = await api.browseZoneStorage(zone, sub, { refresh });
      if (!mountedRef.current || seq !== seqRef.current) return;
      setListing({ key, entry, error: null, loading: false });
    } catch (err) {
      if (!mountedRef.current || seq !== seqRef.current) return;
      setListing((prev) => ({ key, entry: prev.key === key ? prev.entry : null, error: storageErrorText(err), loading: false }));
    }
  }, []);

  // The root listing comes with the shared report; sub-folders are read on navigation.
  useEffect(() => {
    if (!activeId || !subpath) return;
    void loadListing(activeId, subpath, false);
  }, [activeId, subpath, mountKey, loadListing]);

  const listingKey = activeId ? `${activeId}\n${subpath}` : "";
  const current: Listing = subpath
    ? listing.key === listingKey
      ? listing
      : { key: listingKey, entry: null, error: null, loading: true }
    : { key: listingKey, entry: active, error: null, loading: !active && loading };
  // The folder on screen right now, for async work that started on another one.
  const listingKeyRef = useRef(listingKey);
  useEffect(() => {
    listingKeyRef.current = listingKey;
  }, [listingKey]);

  const refresh = async () => {
    if (!activeId || refreshing) return;
    const zone = activeId;
    const sub = subpath;
    const startedOn = listingKey;
    setRefreshing(true);
    try {
      await reprobeZone(zone);
      // Switched Zone / folder (or the mount path changed) while the probe ran: skip the stale
      // re-read, otherwise it would take the sequence guard and cancel the listing now on screen.
      if (sub && mountedRef.current && listingKeyRef.current === startedOn) await loadListing(zone, sub, true);
    } catch (err) {
      toast.push({ tone: "crit", text: "重新探测失败", detail: storageErrorText(err) });
    } finally {
      if (mountedRef.current) setRefreshing(false);
    }
  };

  const confirmReset = async () => {
    if (!active) return;
    const label = zoneStorageLabel(active, zoneLabels);
    const zone = active.zone;
    setResetBusy(true);
    try {
      const res = await api.resetZoneStorage(zone);
      let removed = false;
      try {
        await reprobeZone(zone);
      } catch (err) {
        // A Zone that existed only in the Hub config (no node carries it) is gone once its override
        // is dropped: the reset succeeded, so re-read the whole report instead of reporting a failure.
        if (!(err instanceof ApiError && err.code === "ZONE_NOT_FOUND")) throw err;
        removed = true;
        await refreshZoneStorage();
        if (mountedRef.current) setSelected((cur) => (cur === zone ? null : cur));
        if (window.location.hash === storageHash(zone)) window.history.replaceState(null, "", storageHash());
      }
      const where = res.persisted ? "已写入 Hub 配置" : "已在 Hub 生效但未能写入配置文件（Hub 重启后恢复原配置）";
      toast.push({
        tone: "ok",
        text: `${label} 已恢复默认配置`,
        detail: removed
          ? `${where}；该 Zone 只存在于 Hub 配置中，已从列表移除，各节点本机挂载未改动`
          : res.persisted
            ? "已写入 Hub 配置并重新探测，各节点本机挂载未改动"
            : "已在 Hub 生效并重新探测，但未能写入配置文件：Hub 重启后恢复原配置",
      });
      if (mountedRef.current) setResetOpen(false);
    } catch (err) {
      toast.push({ tone: "crit", text: "恢复默认配置失败", detail: storageErrorText(err) });
    } finally {
      if (mountedRef.current) setResetBusy(false);
    }
  };

  // Hub without the zones module: say so instead of an empty page.
  if (status === "absent") {
    return (
      <div data-testid="storage-page" data-state="absent" className="rounded-xl border border-line bg-surface px-5 py-8 text-center shadow-card">
        <HardDrive className="mx-auto size-6 text-ink-4" />
        <p className="mt-2 text-[13px] font-medium text-ink-2">此 Hub 未启用共享存储模块</p>
        <p className="mt-1 text-[11.5px] text-ink-3">
          在 <code className="font-mono">plugins.yaml</code> 中启用 <code className="font-mono">plugins.modules.zones</code> 后重启 Hub 即可使用。
        </p>
      </div>
    );
  }

  const label = active ? zoneStorageLabel(active, zoneLabels) : "";
  const editBlock = active ? zoneEditBlock(active.zone, ctx.user) : "无 Zone";

  return (
    <div data-testid="storage-page" data-zone={activeId ?? ""} data-state={data ? "ready" : error ? "error" : "loading"} className="space-y-4">
      {/* A failed refresh over a good report; a failed first read is told (with 重试) in the main pane. */}
      {error && data && (
        <div data-testid="storage-error" className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
          <span className="min-w-0 break-words">{`刷新失败（${error}），显示上一次的结果`}</span>
        </div>
      )}

      {data && zones.length === 0 ? (
        <div className="rounded-xl border border-line bg-surface px-5 py-8 text-center shadow-card">
          <HardDrive className="mx-auto size-6 text-ink-4" />
          <p className="mt-2 text-[13px] font-medium text-ink-2">Hub 尚未发现任何 Zone</p>
          <p className="mt-1 text-[11.5px] text-ink-3">节点未标注 zone 字段，也没有 zone-* 调度特征。</p>
        </div>
      ) : (
        <div className="grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-[17.5rem_minmax(0,1fr)]">
          <ZoneRail zones={zones} activeId={activeId} zoneLabels={zoneLabels} onSelect={selectZone} loading={loading} />
          <ZoneStrip zones={zones} activeId={activeId} zoneLabels={zoneLabels} onSelect={selectZone} />

          <div className="min-w-0 space-y-4">
            {active ? (
              <>
                <TopologyHeader
                  entry={active}
                  label={label}
                  isAdmin={isAdmin}
                  editBlock={editBlock}
                  refreshing={refreshing}
                  onRefresh={() => void refresh()}
                  onConfigure={() => setConfigOpen(true)}
                />
                <SnippetStrip
                  entry={active}
                  subpath={subpath}
                  entries={current.entry?.entries ?? []}
                  kind={snippet}
                  onKind={setSnippet}
                />
                <DirectoryBrowser
                  root={active}
                  subpath={subpath}
                  listing={current}
                  view={view}
                  onView={setView}
                  query={query}
                  onQuery={setQuery}
                  onNavigate={navigate}
                  onRetry={() => (subpath ? void loadListing(active.zone, subpath, true) : void refresh())}
                  canConfigure={isAdmin && !editBlock}
                  onConfigure={() => setConfigOpen(true)}
                />
              </>
            ) : !data && error && !loading ? (
              <div
                data-testid="storage-load-error"
                className="flex min-w-0 flex-col items-center rounded-xl border border-line bg-surface px-4 py-8 text-center shadow-card"
              >
                <TriangleAlert className="size-6 text-crit" />
                <p className="mt-2 text-[12.5px] font-medium text-ink-2">未能读取共享存储</p>
                <p className="mt-1 max-w-md break-words text-[11.5px] leading-relaxed text-ink-3">{error}</p>
                <Button size="xs" variant="secondary" icon={RefreshCw} onClick={() => void loadZoneStorage()} className="mt-3" data-testid="storage-retry">
                  重试
                </Button>
              </div>
            ) : (
              <p className="rounded-xl border border-line bg-surface px-4 py-6 text-center text-[12px] text-ink-3 shadow-card">读取中…</p>
            )}
          </div>
        </div>
      )}

      {active && isAdmin && !editBlock && (
        <ConfigDialog
          open={configOpen}
          entry={active}
          label={label}
          onClose={() => setConfigOpen(false)}
          onSaved={(fresh) => {
            replaceZoneStorageEntry(fresh);
            navigate("");
          }}
          onRequestReset={() => {
            setConfigOpen(false);
            setResetOpen(true);
          }}
        />
      )}
      <ConfirmDialog
        open={resetOpen && Boolean(active)}
        title={`恢复 ${label} 的默认配置？`}
        consequence={
          <>
            删除该 Zone 在 Hub 配置中的自定义挂载路径、探测节点与备注，回到默认挂载路径
            {data?.defaultMountPath ? (
              <>
                {" "}
                <code className="font-mono text-[11.5px]">{data.defaultMountPath}</code>
              </>
            ) : null}
            并立即重新探测。不修改各节点本机挂载。
          </>
        }
        confirmLabel="恢复默认"
        busy={resetBusy}
        onConfirm={() => void confirmReset()}
        onClose={() => setResetOpen(false)}
      />
    </div>
  );
}

// ── Zone rail (desktop) + Zone strip (phone) ─────────────────────────────────

function CapacityLine({ cap }: { cap: CapacityReadout | null }) {
  if (!cap) {
    return (
      <span className="block">
        <span aria-hidden="true" className="block h-1 w-full rounded-full border border-dashed border-line-strong" />
        <span className="mt-1 block text-[10.5px] text-ink-4">容量未上报</span>
      </span>
    );
  }
  return (
    <span className="block">
      <MetricBar percent={cap.pct} tone="auto" warnAt={CAPACITY_WARN_PCT} critAt={CAPACITY_CRIT_PCT} label="已用容量" />
      <span className="mt-1 flex items-baseline justify-between gap-2 text-[10.5px] tabular-nums text-ink-3">
        <span className="min-w-0 truncate">
          已用 <b className="font-medium text-ink-2">{cap.used}</b> / {cap.total}
        </span>
        <span className={cn("shrink-0 font-medium", cap.tone === "crit" ? "text-crit" : cap.tone === "warn" ? "text-warn" : "text-ink-2")}>
          {Math.round(cap.pct)}%
        </span>
      </span>
    </span>
  );
}

const ZoneCard = memo(function ZoneCard({
  entry,
  label,
  active,
  onSelect,
}: {
  entry: ZoneStorageEntry;
  label: string;
  active: boolean;
  onSelect: (zone: string) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onSelect(entry.zone)}
      aria-current={active ? "true" : undefined}
      data-testid="storage-zone-card"
      data-zone={entry.zone}
      data-health={entry.health}
      className={cn(
        "flex h-full min-w-0 flex-col gap-2 rounded-xl border bg-surface px-3.5 py-3 text-left shadow-card transition-colors duration-150",
        active ? "border-accent/50 ring-1 ring-inset ring-accent/30" : "border-line hover:border-line-strong"
      )}
    >
      <span className="flex min-w-0 items-center gap-2">
        <HardDrive className={cn("size-3.5 shrink-0", active ? "text-accent" : "text-ink-4")} />
        <span className="min-w-0 flex-1 truncate text-[13px] font-semibold text-ink">{label}</span>
        <HealthPill health={entry.health} />
      </span>
      <span className="flex min-w-0 items-center gap-2 text-[11px] text-ink-3">
        <code className="min-w-0 truncate font-mono">{entry.mountPath}</code>
        <span className="ml-auto shrink-0 tabular-nums">{nodeCountText(entry.nodes.length)}</span>
      </span>
      <CapacityLine cap={capacityOf(entry.diskUsage)} />
    </button>
  );
});

const ZoneRail = memo(function ZoneRail({
  zones,
  activeId,
  zoneLabels,
  onSelect,
  loading,
}: {
  zones: ZoneStorageEntry[];
  activeId: string | null;
  zoneLabels?: ZoneLabels;
  onSelect: (zone: string) => void;
  loading: boolean;
}) {
  return (
    <nav aria-label="Zone 列表" data-testid="storage-zone-rail" className="hidden min-w-0 lg:block">
      {loading && zones.length === 0 ? (
        <p className="rounded-xl border border-line bg-surface px-3.5 py-4 text-[12px] text-ink-3 shadow-card">读取中…</p>
      ) : (
        // auto-rows-fr: every card as tall as the tallest one.
        <div className="grid auto-rows-fr gap-2">
          {zones.map((z) => (
            <ZoneCard key={z.zone} entry={z} label={zoneStorageLabel(z, zoneLabels)} active={z.zone === activeId} onSelect={onSelect} />
          ))}
        </div>
      )}
    </nav>
  );
});

const ZoneStrip = memo(function ZoneStrip({
  zones,
  activeId,
  zoneLabels,
  onSelect,
}: {
  zones: ZoneStorageEntry[];
  activeId: string | null;
  zoneLabels?: ZoneLabels;
  onSelect: (zone: string) => void;
}) {
  if (zones.length === 0) return null;
  return (
    <nav aria-label="Zone 列表" data-testid="storage-zone-strip" className="flex min-w-0 gap-2 overflow-x-auto pb-1 lg:hidden">
      {zones.map((z) => {
        const meta = zoneHealthMeta(z.health);
        const Icon = ZONE_HEALTH_ICON[meta.tone];
        const cap = capacityOf(z.diskUsage);
        const active = z.zone === activeId;
        return (
          <button
            key={z.zone}
            type="button"
            onClick={() => onSelect(z.zone)}
            aria-current={active ? "true" : undefined}
            data-testid="storage-zone-chip"
            data-zone={z.zone}
            data-health={z.health}
            title={meta.title}
            className={cn(
              "flex h-9 min-w-0 shrink-0 items-center gap-1.5 rounded-lg border bg-surface px-2.5 text-[12px] font-medium transition-colors duration-150",
              active ? "border-accent/50 text-ink ring-1 ring-inset ring-accent/30" : "border-line text-ink-2 hover:border-line-strong"
            )}
          >
            <Icon
              className={cn(
                "size-3.5 shrink-0",
                meta.tone === "ok" ? "text-ok" : meta.tone === "warn" ? "text-warn" : meta.tone === "crit" ? "text-crit" : "text-ink-3"
              )}
            />
            <span className="max-w-[9rem] truncate">{zoneStorageLabel(z, zoneLabels)}</span>
            <span className="shrink-0 text-[10.5px] font-normal text-ink-3">{meta.label}</span>
            {cap && <span className="shrink-0 text-[10.5px] tabular-nums text-ink-3">{Math.round(cap.pct)}%</span>}
          </button>
        );
      })}
    </nav>
  );
});

// ── Region B: topology, capacity, refresh / configure ────────────────────────

function FlowStep({
  icon: StepIcon,
  title,
  children,
  testId,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  children: React.ReactNode;
  testId: string;
}) {
  return (
    <li data-testid={testId} className="min-w-0 flex-1 rounded-lg border border-line bg-surface-2/40 px-3 py-2">
      <span className="flex items-center gap-1.5 text-[10.5px] font-medium text-ink-3">
        <StepIcon className="size-3 shrink-0 text-ink-4" />
        {title}
      </span>
      <div className="mt-1 min-w-0 space-y-0.5">{children}</div>
    </li>
  );
}

function FlowArrow() {
  return (
    <li aria-hidden="true" className="flex shrink-0 items-center justify-center text-ink-4 sm:px-1">
      <ChevronRight className="size-3.5 rotate-90 sm:rotate-0" />
    </li>
  );
}

function TopologyHeader({
  entry,
  label,
  isAdmin,
  editBlock,
  refreshing,
  onRefresh,
  onConfigure,
}: {
  entry: ZoneStorageEntry;
  label: string;
  isAdmin: boolean;
  editBlock: string | null;
  refreshing: boolean;
  onRefresh: () => void;
  onConfigure: () => void;
}) {
  const cap = capacityOf(entry.diskUsage);
  const meta = zoneHealthMeta(entry.health);
  const HealthIcon = ZONE_HEALTH_ICON[meta.tone];
  const shownNodes = entry.nodes.slice(0, 6);
  const moreNodes = entry.nodes.length - shownNodes.length;
  const probeHow = `${probeModeText(entry.probeMode)}${entry.config ? (entry.config.probeNode ? "（指定）" : "（自动选择）") : ""}`;

  return (
    <section aria-label={`${label} 挂载拓扑与容量`} data-testid="storage-topology" data-health={entry.health} className="rounded-xl border border-line bg-surface shadow-card">
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-2 border-b border-line px-4 py-2.5">
        <h2 className="min-w-0 truncate text-[14px] font-semibold text-ink">{label}</h2>
        {label !== entry.zone && <code className="shrink-0 font-mono text-[11px] text-ink-4">{entry.zone}</code>}
        <HealthPill health={entry.health} />
        {entry.config && (
          <Pill tone="neutral" icon={Wrench} title={entry.config.custom ? "Hub 配置中有该 Zone 的自定义项" : "使用 Hub 的默认挂载路径与自动探测"}>
            {entry.config.custom ? "自定义配置" : "默认配置"}
          </Pill>
        )}
        <span className="ml-auto flex shrink-0 flex-wrap items-center gap-1.5">
          {entry.checkedAt > 0 && (
            <span className="text-[10.5px] tabular-nums text-ink-4">
              探测于 {formatTime(entry.checkedAt)}
              {entry.cached ? "（Hub 缓存）" : ""}
            </span>
          )}
          <Button
            size="xs"
            variant="ghost"
            icon={RefreshCw}
            iconClassName={refreshing ? "opacity-40" : undefined}
            onClick={onRefresh}
            disabled={refreshing}
            title="绕过 Hub 缓存，重新探测挂载状态、容量与当前目录"
            data-testid="storage-refresh"
          >
            刷新
          </Button>
          {isAdmin && (
            <Button
              size="xs"
              variant="secondary"
              icon={Wrench}
              onClick={onConfigure}
              disabled={Boolean(editBlock)}
              title={editBlock ?? "修改该 Zone 的挂载路径、探测节点与备注"}
              data-testid="storage-configure"
            >
              配置
            </Button>
          )}
        </span>
      </header>

      {isAdmin && editBlock && <p className="border-b border-line px-4 py-1.5 text-[11px] text-ink-3">{editBlock}</p>}

      <div className="grid min-w-0 grid-cols-1 gap-3 px-4 py-3.5 xl:grid-cols-[minmax(0,1fr)_16rem]">
        <ol aria-label="挂载拓扑" data-testid="storage-flow" className="flex min-w-0 flex-col gap-1 sm:flex-row sm:items-stretch sm:gap-0">
          <FlowStep icon={MapPin} title="挂载路径" testId="storage-flow-mount">
            <span className="flex min-w-0 items-center gap-1">
              <code data-testid="storage-mount-path" className="min-w-0 break-all font-mono text-[12px] text-ink">
                {entry.mountPath}
              </code>
              <CopyButton value={entry.mountPath} label={null} size="icon-sm" variant="ghost" title={`复制挂载路径：${entry.mountPath}`} />
            </span>
            <span className={cn("flex items-center gap-1 text-[10.5px]", meta.tone === "crit" ? "text-crit" : meta.tone === "warn" ? "text-warn" : "text-ink-3")}>
              <HealthIcon className="size-3 shrink-0" />
              {/* Only an `unmounted` answer confirms absence; error / no_probe_node never checked it. */}
              {entry.health === "healthy"
                ? "独立挂载点"
                : entry.health === "unmounted"
                  ? "目录不存在"
                  : entry.health === "directory_only"
                    ? "目录存在，非独立挂载点"
                    : "挂载状态未确认"}
            </span>
          </FlowStep>
          <FlowArrow />
          <FlowStep icon={Server} title="探测节点" testId="storage-flow-probe">
            <span className="block truncate font-mono text-[12px] text-ink">{entry.probeNode ?? "未指定"}</span>
            <span className="block truncate text-[10.5px] text-ink-3">{probeHow}</span>
          </FlowStep>
          <FlowArrow />
          <FlowStep icon={Network} title={`挂载节点 ${entry.nodes.length}`} testId="storage-flow-nodes">
            {shownNodes.length > 0 ? (
              <span className="flex min-w-0 flex-wrap gap-1">
                {shownNodes.map((n) => (
                  <span
                    key={n}
                    className="inline-flex h-5 max-w-full items-center rounded bg-surface px-1.5 font-mono text-[10.5px] text-ink-2 ring-1 ring-inset ring-line"
                  >
                    <span className="truncate">{n}</span>
                  </span>
                ))}
                {moreNodes > 0 && <span className="inline-flex h-5 items-center px-1 text-[10.5px] tabular-nums text-ink-4">+{moreNodes}</span>}
              </span>
            ) : (
              <span className="text-[11px] text-ink-4">Hub 未把任何节点归入该 Zone</span>
            )}
          </FlowStep>
        </ol>

        <div data-testid="storage-capacity" data-pct={cap ? Math.round(cap.pct) : ""} className="min-w-0 rounded-lg border border-line px-3 py-2">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[10.5px] font-medium text-ink-3">容量</span>
            {cap ? (
              <span className={cn("text-[18px] font-semibold leading-none tabular-nums", cap.tone === "crit" ? "text-crit" : cap.tone === "warn" ? "text-warn" : "text-ink")}>
                {Math.round(cap.pct)}%
              </span>
            ) : (
              <span className="text-[11px] text-ink-4">未上报</span>
            )}
          </div>
          {cap ? (
            <>
              <MetricBar
                percent={cap.pct}
                tone="auto"
                warnAt={CAPACITY_WARN_PCT}
                critAt={CAPACITY_CRIT_PCT}
                label={`${label} 已用容量`}
                className="mt-2 h-1.5"
              />
              <dl className="mt-2 grid grid-cols-3 gap-2 text-[10.5px]">
                <div className="min-w-0">
                  <dt className="text-ink-4">已用</dt>
                  <dd className="truncate font-medium tabular-nums text-ink-2">{cap.used}</dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-ink-4">可用</dt>
                  <dd className="truncate font-medium tabular-nums text-ink-2">{cap.avail}</dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-ink-4">总量</dt>
                  <dd className="truncate font-medium tabular-nums text-ink-2">{cap.total}</dd>
                </div>
              </dl>
            </>
          ) : (
            <p className="mt-2 text-[10.5px] leading-snug text-ink-4">目录不存在或探测失败时，Hub 无法统计容量。</p>
          )}
        </div>
      </div>

      {entry.health === "error" && entry.error && (
        <p data-tone="crit" className="flex min-w-0 items-start gap-1.5 border-t border-line px-4 py-2 text-[11.5px] text-crit">
          <CircleX className="mt-px size-3.5 shrink-0" />
          <span className="min-w-0 break-words">探测失败：{entry.error}</span>
        </p>
      )}
      {entry.config?.note && (
        <p data-testid="storage-note" className="flex min-w-0 items-start gap-1.5 border-t border-line px-4 py-2 text-[11.5px] text-ink-3">
          <Info className="mt-px size-3.5 shrink-0 text-ink-4" />
          <span className="min-w-0 break-words">{entry.config.note}</span>
        </p>
      )}
    </section>
  );
}

// ── Region C: context-aware snippet strip ────────────────────────────────────

function SnippetStrip({
  entry,
  subpath,
  entries,
  kind,
  onKind,
}: {
  entry: ZoneStorageEntry;
  subpath: string;
  entries: ReadonlyArray<ZoneStorageDirEntry>;
  kind: SnippetKind;
  onKind: (k: SnippetKind) => void;
}) {
  const text = useMemo(
    () =>
      snippetFor(kind, {
        zone: entry.zone,
        mountPath: entry.mountPath,
        hfOffline: entry.hfOffline,
        envHints: entry.envHints,
        subpath,
        entries,
      }),
    [kind, entry.zone, entry.mountPath, entry.hfOffline, entry.envHints, subpath, entries]
  );
  const target = fullPath(entry.mountPath, subpath);
  return (
    <section aria-label="作业内使用" data-testid="storage-snippets" data-kind={kind} className="rounded-xl border border-line bg-surface shadow-card">
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-2 border-b border-line px-4 py-2.5">
        <Code2 className="size-3.5 shrink-0 text-ink-4" />
        <h3 className="shrink-0 text-[12.5px] font-semibold text-ink">在作业中使用</h3>
        <span className="min-w-0 flex-1 text-[11px] text-ink-3">
          随当前目录更新：<code className="break-all font-mono text-ink-2">{target}</code>
        </span>
        <Segmented<SnippetKind> id="storage-snippet" ariaLabel="代码片段类型" value={kind} onChange={onKind} options={SNIPPET_OPTIONS} stretch="mobile" />
      </header>
      <div className="flex min-w-0 items-start gap-2 px-4 py-3">
        <pre
          data-testid="storage-snippet"
          className="min-w-0 flex-1 whitespace-pre-wrap break-all rounded-lg bg-surface-2 px-3 py-2 font-mono text-[11.5px] leading-relaxed text-ink-2 ring-1 ring-inset ring-line"
        >
          {text}
        </pre>
        <CopyButton value={text} label="复制" title={`复制${SNIPPET_LABEL[kind]}片段`} />
      </div>
    </section>
  );
}

// ── Region D: read-only multi-level browser ──────────────────────────────────

function EntryRow({ entry, path, onOpen }: { entry: ZoneStorageDirEntry; path: string; onOpen?: () => void }) {
  const Icon = KIND_ICON[entry.kind] ?? FileIcon;
  return (
    <li data-testid="storage-entry" data-kind={entry.kind} data-name={entry.name} className="flex min-w-0 items-center gap-2 px-4 py-1.5">
      <Icon className={cn("size-3.5 shrink-0", entry.kind === "file" ? "text-ink-4" : "text-ink-3")} />
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          title={`打开 ${path}`}
          className="min-w-0 flex-1 truncate text-left font-mono text-[12px] text-ink hover:underline"
        >
          {entry.name}
        </button>
      ) : (
        <span title={path} className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink-2">
          {entry.name}
        </span>
      )}
      <span className="shrink-0 text-[10.5px] text-ink-4">{kindLabel(entry.kind)}</span>
      <CopyButton value={path} label={null} size="icon-sm" variant="ghost" title={`复制完整路径：${path}`} />
    </li>
  );
}

function HfView({
  groups,
  mountPath,
  subpath,
  onNavigate,
}: {
  groups: HfGroups;
  mountPath: string;
  subpath: string;
  onNavigate: (next: string) => void;
}) {
  return (
    <div data-testid="storage-hf" className="space-y-3 py-3">
      {(["models", "datasets", "spaces"] as const).map((g) => {
        const items = groups[g];
        if (items.length === 0) return null;
        const GroupIcon = HF_GROUP_ICON[g];
        return (
          <section key={g} data-testid="storage-hf-group" data-group={g} className="px-4">
            <h4 className="mb-1.5 flex items-center gap-1.5 text-[11.5px] font-medium text-ink-3">
              <GroupIcon className="size-3.5 shrink-0 text-ink-4" />
              {HF_GROUP_LABEL[g]}
              <span className="tabular-nums text-ink-4">{items.length}</span>
            </h4>
            <ul className="grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-2 2xl:grid-cols-3">
              {items.map(({ entry, repo }) => {
                const next = joinSubpath(subpath, entry.name);
                const path = fullPath(mountPath, subpath, entry.name);
                return (
                  <li
                    key={entry.name}
                    data-testid="storage-hf-repo"
                    data-repo={repo.repoId}
                    className="flex min-w-0 items-center gap-2 rounded-lg border border-line bg-surface-2/40 px-3 py-2"
                  >
                    <button
                      type="button"
                      onClick={() => next !== null && onNavigate(next)}
                      disabled={next === null}
                      title={`打开 ${path}`}
                      className="min-w-0 flex-1 text-left"
                    >
                      <span className="block truncate text-[12.5px] font-medium text-ink">{repo.repoId}</span>
                      <span className="block truncate font-mono text-[10.5px] text-ink-4">{entry.name}</span>
                    </button>
                    <CopyButton value={path} label={null} size="icon-sm" variant="ghost" title={`复制完整路径：${path}`} />
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
      {groups.other.length > 0 && (
        <section data-testid="storage-hf-group" data-group="other">
          <h4 className="mb-1 px-4 text-[11.5px] font-medium text-ink-3">其他</h4>
          <ul className="divide-y divide-line">
            {groups.other.map((e) => {
              const next = isNavigable(e) ? joinSubpath(subpath, e.name) : null;
              return (
                <EntryRow
                  key={e.name}
                  entry={e}
                  path={fullPath(mountPath, subpath, e.name)}
                  onOpen={next !== null ? () => onNavigate(next) : undefined}
                />
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}

function StateBlock({
  state,
  icon: StateIcon,
  tone,
  title,
  children,
}: {
  state: string;
  icon: React.ComponentType<{ className?: string }>;
  tone: "warn" | "crit" | "neutral";
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div data-testid="storage-browser-state" data-state={state} className="flex min-w-0 flex-col items-center px-4 py-8 text-center">
      <StateIcon className={cn("size-6", tone === "crit" ? "text-crit" : tone === "warn" ? "text-warn" : "text-ink-4")} />
      <p className="mt-2 text-[12.5px] font-medium text-ink-2">{title}</p>
      {children && <div className="mt-1 max-w-md break-words text-[11.5px] leading-relaxed text-ink-3">{children}</div>}
    </div>
  );
}

function DirectoryBrowser({
  root,
  subpath,
  listing,
  view,
  onView,
  query,
  onQuery,
  onNavigate,
  onRetry,
  canConfigure,
  onConfigure,
}: {
  root: ZoneStorageEntry;
  subpath: string;
  listing: Listing;
  view: ViewMode;
  onView: (v: ViewMode) => void;
  query: string;
  onQuery: (q: string) => void;
  onNavigate: (next: string) => void;
  onRetry: () => void;
  canConfigure: boolean;
  onConfigure: () => void;
}) {
  const crumbs = breadcrumbs(root.mountPath, subpath);
  const entry = listing.entry;
  const entries = useMemo(() => entry?.entries ?? [], [entry]);
  const hf = hasHfRepos(entries);
  const effView: ViewMode = hf ? view : "raw";
  const filtered = useMemo(() => filterEntries(entries, query), [entries, query]);
  const groups = useMemo(() => groupHfEntries(filtered), [filtered]);
  const state: BrowseState | "loading" | "failed" = entry ? browseState(entry) : listing.error ? "failed" : "loading";
  const here = fullPath(root.mountPath, subpath);
  const probe = root.probeNode ? ` ${root.probeNode} ` : "";

  let body: React.ReactNode;
  if (state === "loading") {
    body = (
      <StateBlock state="loading" icon={FolderOpen} tone="neutral" title="读取中…">
        正在读取 <code className="break-all font-mono">{here}</code>
      </StateBlock>
    );
  } else if (state === "failed") {
    body = (
      <StateBlock state="failed" icon={TriangleAlert} tone="warn" title="目录读取失败">
        <p>{listing.error}</p>
        <Button size="xs" variant="secondary" icon={RefreshCw} onClick={onRetry} className="mt-2">
          重试
        </Button>
      </StateBlock>
    );
  } else if (state === "unmounted" || state === "no-probe") {
    body = (
      <StateBlock
        state={state}
        icon={CircleAlert}
        tone="warn"
        title={state === "unmounted" ? "共享目录未挂载" : "没有可探测的节点"}
      >
        <p>
          {state === "unmounted" ? (
            <>
              探测节点{probe}上不存在 <code className="break-all font-mono">{root.mountPath}</code>：挂载后各节点上的作业即可离线读取。
            </>
          ) : (
            "Hub 找不到能在该 Zone 内执行探测的节点。"
          )}
        </p>
        {canConfigure ? (
          <Button size="xs" variant="secondary" icon={Wrench} onClick={onConfigure} className="mt-2" data-testid="storage-state-configure">
            修改挂载配置
          </Button>
        ) : (
          <p className="mt-1 text-ink-4">请联系管理员挂载共享目录或修改挂载配置。</p>
        )}
      </StateBlock>
    );
  } else if (state === "missing") {
    body = (
      <StateBlock state="missing" icon={SearchX} tone="neutral" title="该目录不存在或不是目录">
        <p className="break-all font-mono">{here}</p>
        <Button size="xs" variant="secondary" icon={FolderOpen} onClick={() => onNavigate(parentSubpath(subpath))} className="mt-2">
          返回上一级
        </Button>
      </StateBlock>
    );
  } else if (state === "error") {
    body = (
      <StateBlock state="error" icon={CircleX} tone="crit" title="探测失败">
        <p>{entry?.error || "Hub 无法读取该目录"}</p>
        <Button size="xs" variant="secondary" icon={RefreshCw} onClick={onRetry} className="mt-2">
          重试
        </Button>
      </StateBlock>
    );
  } else if (state === "empty") {
    body = <StateBlock state="empty" icon={Folder} tone="neutral" title="目录为空" />;
  } else if (filtered.length === 0) {
    body = (
      <StateBlock state="no-match" icon={SearchX} tone="neutral" title={`没有名称包含“${query.trim()}”的条目`}>
        <Button size="xs" variant="ghost" icon={X} onClick={() => onQuery("")} className="mt-1">
          清除筛选
        </Button>
      </StateBlock>
    );
  } else if (effView === "hf") {
    body = <HfView groups={groups} mountPath={root.mountPath} subpath={subpath} onNavigate={onNavigate} />;
  } else {
    body = (
      <ul data-testid="storage-entries" className="divide-y divide-line">
        {filtered.map((e) => {
          const next = isNavigable(e) ? joinSubpath(subpath, e.name) : null;
          return (
            <EntryRow key={e.name} entry={e} path={fullPath(root.mountPath, subpath, e.name)} onOpen={next !== null ? () => onNavigate(next) : undefined} />
          );
        })}
      </ul>
    );
  }

  return (
    <section
      aria-label="目录浏览"
      data-testid="storage-browser"
      data-subpath={subpath}
      data-state={state}
      data-view={effView}
      className="rounded-xl border border-line bg-surface shadow-card"
    >
      <header className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-2 border-b border-line px-4 py-2.5">
        <FolderOpen className="size-3.5 shrink-0 text-ink-4" />
        <h3 className="shrink-0 text-[12.5px] font-semibold text-ink">目录</h3>
        <span data-testid="storage-readonly" className="inline-flex shrink-0">
          <Pill tone="neutral" icon={Lock} title="只列出目录内容：不提供写入、删除或下载">
            只读浏览
          </Pill>
        </span>
        {hf && <Segmented<ViewMode> id="storage-view" ariaLabel="目录视图" value={effView} onChange={onView} options={VIEW_OPTIONS} />}
        <label className="relative ml-auto w-full min-w-0 sm:w-56">
          <span className="sr-only">筛选当前目录</span>
          <Search aria-hidden="true" className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-4" />
          <input
            type="search"
            value={query}
            onChange={(e) => onQuery(e.target.value)}
            placeholder="筛选当前目录"
            spellCheck={false}
            autoComplete="off"
            disabled={!entry || entries.length === 0}
            data-testid="storage-filter"
            className={cn(INPUT, "h-8 pl-8 text-[12px]")}
          />
        </label>
      </header>

      <nav aria-label="当前路径" data-testid="storage-breadcrumbs" className="flex min-w-0 items-start gap-2 border-b border-line px-4 py-2">
        <ol className="flex min-w-0 flex-1 flex-wrap items-center gap-x-0.5 gap-y-1 font-mono text-[11.5px]">
          {crumbs.map((c, i) => (
            <li key={c.subpath || "/"} className="flex min-w-0 items-center gap-x-0.5">
              {i > 0 && (
                <span aria-hidden="true" className="px-0.5 text-ink-4">
                  /
                </span>
              )}
              {c.current ? (
                <span aria-current="location" data-subpath={c.subpath} className="min-w-0 break-all rounded px-1 font-medium text-ink">
                  {c.label}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={() => onNavigate(c.subpath)}
                  data-subpath={c.subpath}
                  className="min-w-0 break-all rounded px-1 text-left text-ink-3 transition-colors hover:bg-surface-2 hover:text-ink"
                >
                  {c.label}
                </button>
              )}
            </li>
          ))}
        </ol>
        <CopyButton value={here} label={null} size="icon-sm" variant="ghost" title={`复制当前目录：${here}`} />
      </nav>

      <div className="min-w-0">{body}</div>

      {entry && (state === "ready" || state === "empty") && (
        <footer className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 border-t border-line px-4 py-2 text-[11px] text-ink-4">
          <span className="tabular-nums">{query.trim() ? `显示 ${filtered.length} / ${entries.length} 项` : `${entries.length} 项`}</span>
          {entry.truncated && (
            <span data-testid="storage-truncated" className="text-warn">
              只列出前 {entries.length} 项，目录共 {entry.entryCount} 项（Hub 列表上限）
            </span>
          )}
          <span>隐藏文件不显示</span>
        </footer>
      )}
    </section>
  );
}

// ── Admin: in-place config dialog ────────────────────────────────────────────

function Field({ label, hint, error, children }: { label: string; hint?: React.ReactNode; error?: string; children: React.ReactNode }) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 block text-[11.5px] font-medium text-ink-2">{label}</span>
      {children}
      {error ? (
        <span className="mt-1 block text-[11px] leading-snug text-crit">{error}</span>
      ) : hint ? (
        <span className="mt-1 block text-[11px] leading-snug text-ink-3">{hint}</span>
      ) : null}
    </label>
  );
}

function ConfigDialog({
  open,
  entry,
  label,
  onClose,
  onSaved,
  onRequestReset,
}: {
  open: boolean;
  entry: ZoneStorageEntry;
  label: string;
  onClose: () => void;
  onSaved: (fresh: ZoneStorageEntry) => void;
  onRequestReset: () => void;
}) {
  const [form, setForm] = useState<ZoneConfigForm>(() => configFormOf(entry));
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);

  // Each opening starts from what the Hub stores right now.
  useEffect(() => {
    if (!open) return;
    setForm(configFormOf(entry));
    setTouched(false);
    setBusy(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reset per opening, not on every reprobe
  }, [open, entry.zone]);

  const errors = validateZoneConfig(form);
  const valid = Object.keys(errors).length === 0;
  const changed = configChanged(form, entry);
  const set = (patch: Partial<ZoneConfigForm>) => setForm((f) => ({ ...f, ...patch }));
  // Live nodes of this Zone, plus a stored probe node that is no longer listed (kept selectable).
  const probeOptions = useMemo(() => {
    const ids = [...entry.nodes];
    const stored = entry.config?.probeNode;
    if (stored && !ids.includes(stored)) ids.push(stored);
    return ids;
  }, [entry.nodes, entry.config?.probeNode]);

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    setTouched(true);
    if (!valid || busy || !changed) return;
    setBusy(true);
    const prev = entry.config;
    const zone = entry.zone;
    try {
      const res = await api.updateZoneStorage(zone, buildZoneConfigPayload(form));
      onSaved(res.zone);
      onClose();
      toast.push({
        tone: "ok",
        text: `已保存 ${label} 的共享存储配置`,
        detail: res.persisted ? "已写入 Hub 配置并重新探测，各节点本机挂载未改动" : "已在 Hub 生效并重新探测，但未能写入配置文件：Hub 重启后恢复原配置",
        action: { label: "撤销", run: () => void undoConfig(zone, label, prev) },
      });
    } catch (err) {
      toast.push({ tone: "crit", text: `保存 ${label} 的配置失败`, detail: storageErrorText(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onClose={busy ? () => {} : onClose} className="max-w-[540px]" testId="storage-config-dialog">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <DialogTitle className="text-[15px] font-semibold tracking-[-0.01em] text-ink">配置 {label} 的共享存储</DialogTitle>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-3">挂载路径与探测节点决定 Hub 在哪里检查挂载、统计容量和列目录。</p>
        </div>
        <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} disabled={busy} aria-label="关闭（Esc）" />
      </div>

      <form onSubmit={(e) => void save(e)} className="mt-4 space-y-3">
        <Field label="挂载路径" error={touched ? errors.mountPath : undefined} hint="各节点上共享目录的绝对路径，例如 /mnt/zone-shared">
          <input
            value={form.mountPath}
            onChange={(e) => set({ mountPath: e.target.value })}
            spellCheck={false}
            autoComplete="off"
            data-testid="storage-config-mount"
            className={cn(INPUT, "font-mono")}
          />
        </Field>
        <Field label="探测节点" error={touched ? errors.probeNode : undefined} hint="Hub 在该节点上检查挂载、统计容量并列出目录">
          <span className="relative block">
            <select
              value={form.probeNode}
              onChange={(e) => set({ probeNode: e.target.value })}
              aria-label="探测节点"
              data-testid="storage-config-probe"
              className={cn(INPUT, "cursor-pointer appearance-none pr-8")}
            >
              <option value="">自动（优先本机节点，其次运行中的 SSH 节点）</option>
              {probeOptions.map((n) => (
                <option key={n} value={n}>
                  {n}
                  {entry.nodes.includes(n) ? "" : "（不在该 Zone）"}
                </option>
              ))}
            </select>
            <ChevronDown aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-3" />
          </span>
        </Field>
        <Field
          label="备注"
          error={touched ? errors.note : undefined}
          hint={`显示在共享存储页，例如数据来源或维护人（${form.note.trim().length}/${NOTE_MAX}）`}
        >
          <input
            value={form.note}
            onChange={(e) => set({ note: e.target.value })}
            maxLength={NOTE_MAX + 20}
            autoComplete="off"
            data-testid="storage-config-note"
            className={INPUT}
          />
        </Field>

        <p
          data-testid="storage-config-effect"
          className="flex items-start gap-1.5 rounded-lg bg-surface-2 px-2.5 py-2 text-[11.5px] leading-snug text-ink-2 ring-1 ring-inset ring-line"
        >
          <Info className="mt-px size-3.5 shrink-0 text-ink-3" />
          <span>保存后立即写入 Hub 配置并重新探测，不修改各节点本机挂载。保存后可在提示中撤销。</span>
        </p>

        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          {entry.config?.custom && (
            <Button
              variant="ghost"
              size="md"
              icon={RotateCcw}
              onClick={onRequestReset}
              disabled={busy}
              className="mr-auto"
              data-testid="storage-config-reset"
            >
              恢复默认
            </Button>
          )}
          <Button variant="ghost" size="md" onClick={onClose} disabled={busy}>
            取消
          </Button>
          <Button
            type="submit"
            variant="primary"
            size="md"
            icon={Save}
            disabled={busy || !changed || (touched && !valid)}
            title={changed ? undefined : "与当前配置相同"}
            data-testid="storage-config-save"
          >
            {busy ? "保存中…" : "保存"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
