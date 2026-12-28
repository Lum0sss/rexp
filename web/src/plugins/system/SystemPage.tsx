import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  CircleCheck,
  CircleMinus,
  CircleX,
  FileCog,
  Moon,
  Info,
  Laptop,
  MapPin,
  Monitor,
  Network,
  Pencil,
  Plus,
  Radio,
  RefreshCw,
  Server,
  ShieldAlert,
  ShieldCheck,
  Telescope,
  Trash2,
  TriangleAlert,
  Workflow,
  Wrench,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { Dialog } from "../../components/ui/Dialog";
import { Pill, type PillTone } from "../../components/ui/Pill";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import { acceleratorCollected, acceleratorLabel, featureKind, featureLabel, sortFeatures, zoneLabel, type ZoneLabels } from "../../lib/fleet";
import { serverNow } from "../../lib/format";
import { spring } from "../../lib/motion";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import { useZoneLabels } from "../../lib/zone-labels";
import type {
  Capabilities,
  FutureProviderBlueprint,
  NodeSnapshot,
  PluginEntry,
  PluginManifestStatus,
  PluginStatuses,
  StaticHostConfig,
} from "../../types";
import { isStreamFrozen } from "../monitor/node-state";
import { AiIntegrationCard } from "./AiIntegrationCard";
import { AccountBindingsCard } from "./AccountBindingsCard";
import { HostEditor } from "./HostEditor";
import {
  bindingNodeOptionsFromKey,
  bindingNodeOptionsKey,
  canManageStaticHosts,
  nodeOverview,
  nodeOverviewKey,
  resolveBindingNodeOptions,
  shouldFetchStaticHosts,
  staticHostsView,
  type OverviewZone,
} from "./system-model";

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

const CAPABILITY_LABEL: Record<keyof Capabilities, string> = {
  listInstances: "节点发现",
  telemetryGpu: "GPU 遥测",
  telemetryCpu: "CPU 遥测",
  healthCheck: "硬件体检",
  market: "算力市场",
  billing: "计费",
  create: "创建实例",
  power: "电源控制",
  release: "释放实例",
  nonGpu: "无卡节点",
};

function capabilityLabel(key: string): string {
  return (CAPABILITY_LABEL as Record<string, string>)[key] ?? key;
}

/** Running in either vocabulary the hub uses: `running` (providers / modules) or `active` (auth). */
function isPluginRunning(p: PluginEntry): boolean {
  return p.enabled && (p.status === "running" || p.status === "active");
}

function pluginStatusMeta(p: PluginEntry): { tone: PillTone; icon: React.ComponentType<{ className?: string }>; label: string } {
  if (!p.enabled || p.status === "disabled") return { tone: "standby", icon: CircleMinus, label: "未启用" };
  switch (p.status) {
    case "running":
    case "active":
      return { tone: "ok", icon: CircleCheck, label: "运行中" };
    case "standby":
      return { tone: "standby", icon: Moon, label: "待机节能" };
    case "registered":
      return { tone: "neutral", icon: Info, label: "已注册" };
    case "unavailable":
      return { tone: "warn", icon: TriangleAlert, label: "不可用" };
    case "degraded":
      return { tone: "warn", icon: TriangleAlert, label: "降级" };
    case "error":
    case "failed":
      return { tone: "crit", icon: CircleX, label: "故障" };
    case "stopped":
      return { tone: "standby", icon: CircleMinus, label: "已停止" };
    default:
      return { tone: "neutral", icon: Info, label: "未知状态" };
  }
}

/**
 * A string that changes whenever module `id` is toggled / restarted / upgraded (also by another
 * admin, via the SSE plugins frame) or after a manifest reload from this page. Primitive, so the
 * memoised cards that receive it skip the live ticks. `""` while the plugin list is not loaded yet:
 * the cards treat its arrival as "nothing changed", so a cold load fetches once, not twice.
 */
function pluginReloadKey(modules: PluginEntry[] | undefined, id: string, reloads: number): string {
  if (!modules) return "";
  const p = modules.find((m) => m.id === id);
  return `${p ? `${p.enabled}:${p.status}:${p.version}:${p.startedAt ?? ""}` : "-"}#${reloads}`;
}

/** Live state of a configured host, read from the snapshot (static-ssh node id == host id). */
function hostLive(host: StaticHostConfig, node: NodeSnapshot | undefined): { tone: DotTone; label: string } {
  if (!host.enabled) return { tone: "off", label: "已停用" };
  if (!node) return { tone: "off", label: "未注册" };
  const states = Object.values(node.channels ?? {}).map((c) => c.state);
  if (states.some((s) => s === "error" || s === "nvml-error")) return { tone: "crit", label: "采集异常" };
  if (states.some((s) => s === "reconnecting")) return { tone: "warn", label: "重连中" };
  if (states.some((s) => s === "connected")) return { tone: "ok", label: "采集中" };
  if (states.length > 0 && states.every((s) => s === "idle")) return { tone: "standby", label: "待机节能" };
  return { tone: "off", label: "连接中" };
}

// ─────────────────────────────────────────────────────────────────────────────
// Host list row
// ─────────────────────────────────────────────────────────────────────────────

function ConfirmDeleteButton({ onConfirm, name }: { onConfirm: () => void; name: string }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), 3000);
    return () => window.clearTimeout(t);
  }, [armed]);
  return (
    <Button
      size="sm"
      variant={armed ? "danger" : "ghost"}
      icon={Trash2}
      onClick={() => (armed ? onConfirm() : setArmed(true))}
      aria-label={armed ? `确认删除 ${name}` : `删除 ${name}`}
      title={armed ? "再次点击确认删除（可撤销）" : "删除主机"}
    >
      {armed ? "确认删除" : null}
    </Button>
  );
}

/** One configured host in the admin editor (the host config is admin-only, so are these rows). */
function HostRow({
  host,
  node,
  editing,
  onEdit,
  onDelete,
  zoneLabels,
}: {
  host: StaticHostConfig;
  node: NodeSnapshot | undefined;
  editing: boolean;
  onEdit: () => void;
  onDelete: () => void;
  zoneLabels?: ZoneLabels;
}) {
  const live = hostLive(host, node);
  const OsIcon = host.os === "windows" ? Monitor : Server;
  const accel = acceleratorLabel(host.accelerator);
  return (
    <motion.li
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, x: -12, transition: { duration: 0.16 } }}
      transition={spring.pop}
      className={cn(
        "flex flex-col gap-3 px-4 py-3 transition-colors sm:flex-row sm:items-center",
        editing ? "bg-surface-2" : "hover:bg-surface-2/60",
        !host.enabled && "opacity-70"
      )}
    >
      <div className="flex min-w-0 flex-1 items-start gap-3">
        <StatusDot tone={live.tone} title={live.label} className="mt-[5px]" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="truncate text-[13px] font-medium text-ink">{host.name || host.id}</span>
            <span className="text-[11.5px] text-ink-3">{live.label}</span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-ink-3">
            {host.local ? (
              <span className="inline-flex items-center gap-1" title="由 Hub 所在主机直接采集，无需 SSH">
                <Laptop className="size-3.5 text-ink-4" />
                本机直采
              </span>
            ) : (
              <span className="inline-flex min-w-0 items-center gap-1">
                <Network className="size-3.5 shrink-0 text-ink-4" />
                <span className="truncate font-mono text-[11px]">
                  {host.alias || `${host.user || "root"}@${host.host}:${host.port || 22}`}
                </span>
              </span>
            )}
            {!host.local && host.jumpHost && <span className="font-mono text-[11px]">via {host.jumpHost}</span>}
            <span className="inline-flex items-center gap-1">
              <OsIcon className="size-3.5 text-ink-4" />
              {host.os === "windows" ? "Windows" : "Linux"}
            </span>
            <span
              data-accelerator={host.accelerator}
              title={acceleratorCollected(host.accelerator) ? undefined : "暂未实现该加速卡的 GPU 采集，仅采集 CPU / 内存"}
            >
              {accel}
            </span>
            <span className="text-ink-4">{host.group}</span>
            {host.tags.map((t) => (
              <span key={t} className="rounded px-1.5 py-px text-[10.5px] ring-1 ring-inset ring-line">
                {t}
              </span>
            ))}
          </div>
          <HostScheduling host={host} zoneLabels={zoneLabels} />
          {(host.note || host.id !== host.name) && (
            <div className="mt-1 truncate font-mono text-[10.5px] text-ink-4">
              {host.id}
              {host.note ? `（${host.note}）` : ""}
            </div>
          )}
        </div>
      </div>
      <div className="flex shrink-0 items-center justify-end gap-1">
        <Button size="sm" variant="ghost" icon={Pencil} onClick={onEdit}>
          编辑
        </Button>
        <ConfirmDeleteButton name={host.name || host.id} onConfirm={onDelete} />
      </div>
    </motion.li>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Read-only node overview (viewer / writer): from the snapshot, never the host config
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Who is in the fleet, grouped by zone, with the Monitor's status dot. Names and Slurm node names
 * only: the SSH targets stay in the admin-only host config. Receives a key-stable `zones`, so the
 * SSE ticks that change nothing visible skip it.
 */
const NodeOverview = memo(function NodeOverview({ zones, zoneLabels }: { zones: OverviewZone[]; zoneLabels?: ZoneLabels }) {
  const total = zones.reduce((n, z) => n + z.nodes.length, 0);
  const trouble = zones.reduce((n, z) => n + z.nodes.filter((x) => x.tone === "crit" || x.tone === "warn").length, 0);
  return (
    <section data-testid="node-overview" aria-labelledby="node-overview-title" className="rounded-xl border border-line bg-surface shadow-card">
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-3.5">
        <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
          <Server className="size-4 text-ink-3" />
        </span>
        <h2 id="node-overview-title" className="flex min-w-0 flex-1 items-baseline gap-2 text-[14px] font-semibold text-ink">
          节点
          <span className="text-[12px] font-normal tabular-nums text-ink-3">{total} 台</span>
        </h2>
        {trouble > 0 && (
          <Pill tone="warn" icon={TriangleAlert}>
            {trouble} 台需关注
          </Pill>
        )}
        <Pill tone="neutral" icon={ShieldCheck} title="增删或修改节点需要管理员权限">
          只读
        </Pill>
      </header>
      {total === 0 ? (
        <div className="px-4 py-8 text-center text-[12px] text-ink-3">暂无可见节点</div>
      ) : (
        <div className="divide-y divide-line">
          {zones.map((z) => (
            <div key={z.zone} data-zone={z.zone} className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-start sm:gap-4">
              <div className="inline-flex shrink-0 items-center gap-1.5 text-[11.5px] text-ink-3 sm:w-36 sm:pt-1">
                <MapPin className="size-3.5 shrink-0 text-ink-4" />
                <span className="min-w-0 truncate">{zoneLabel(z.zone, zoneLabels)}</span>
                <span className="tabular-nums text-ink-4">{z.nodes.length}</span>
              </div>
              <ul className="flex min-w-0 flex-1 flex-wrap gap-1.5">
                {z.nodes.map((n) => (
                  <li
                    key={n.id}
                    data-testid="node-overview-item"
                    title={n.label}
                    className="inline-flex min-w-0 max-w-full items-center gap-1.5 rounded-lg bg-surface-2/60 px-2 py-1 ring-1 ring-inset ring-line"
                  >
                    <StatusDot tone={n.tone} title={n.label} />
                    <span className="min-w-0 truncate text-[12px] text-ink">{n.name}</span>
                    {n.slurmNode && <span className="shrink-0 font-mono text-[10.5px] text-ink-4">{n.slurmNode}</span>}
                    {n.note && <span className={cn("shrink-0 text-[11px]", n.tone === "crit" ? "text-crit" : n.tone === "warn" ? "text-warn" : "text-ink-3")}>{n.note}</span>}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      )}
    </section>
  );
});

/** Scheduling identity of a host: zone, Slurm node name, capability tags and masked cards. */
function HostScheduling({ host, zoneLabels }: { host: StaticHostConfig; zoneLabels?: ZoneLabels }) {
  const features = sortFeatures((host.features ?? []).filter((f) => featureKind(f) !== "zone"));
  const masked = host.excludedGpus ?? [];
  if (!host.zone && !host.slurmNode && features.length === 0 && masked.length === 0) return null;
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-1">
      {host.zone && (
        <Pill icon={MapPin} title="调度区域">
          {zoneLabel(host.zone, zoneLabels)}
        </Pill>
      )}
      {host.slurmNode && (
        <Pill icon={Workflow} mono title="对应的 Slurm 节点名">
          {host.slurmNode}
        </Pill>
      )}
      {features.map((f) => (
        <Pill key={f} tone={featureKind(f) === "capability" ? "accent" : "neutral"}>
          {featureLabel(f)}
        </Pill>
      ))}
      {masked.length > 0 && (
        <Pill tone="crit" icon={Wrench} title="故障屏蔽：不参与调度、空闲统计与告警，不会被自动恢复">
          屏蔽 GPU {masked.join(", ")}
        </Pill>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Plugin matrix
// ─────────────────────────────────────────────────────────────────────────────

type PluginGroupKey = "providers" | "schedulers" | "collectors" | "modules" | "auth";

const PLUGIN_GROUPS: Array<{ key: PluginGroupKey; title: string; sub: string }> = [
  { key: "providers", title: "算力来源", sub: "Providers — 发现节点" },
  { key: "schedulers", title: "调度器", sub: "Schedulers — Slurm 作业与单卡 Drain" },
  { key: "collectors", title: "指标采集", sub: "Collectors — 采集探针" },
  { key: "modules", title: "功能模块", sub: "Modules — 业务接口" },
  { key: "auth", title: "认证策略", sub: "Auth — 登录与权限" },
];

function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/** Declarative plugin manifest (plugins.yaml): validation state + one-click hot reload. */
function ManifestCard({
  plugins,
  isAdmin,
  reloading,
  onReload,
}: {
  plugins: PluginStatuses | null;
  isAdmin: boolean;
  reloading: boolean;
  onReload: () => void;
}) {
  const m: PluginManifestStatus | undefined = plugins?.manifest;
  const epErrors = plugins?.entryPointErrors ?? [];
  const failClosed = plugins?.authFailClosed ?? null;
  const errors = m?.errors ?? [];
  const all = plugins
    ? [...plugins.auth, ...plugins.providers, ...plugins.collectors, ...plugins.modules, ...(plugins.schedulers ?? [])]
    : [];
  const running = all.filter(isPluginRunning).length;
  const enabled = all.filter((p) => p.enabled).length;
  const ok = Boolean(m?.valid) && epErrors.length === 0 && !failClosed;

  return (
    <section data-testid="manifest-card" className="rounded-xl border border-line bg-surface shadow-card">
      <div className="flex flex-col gap-3 px-4 py-3.5 sm:flex-row sm:items-center">
        <div className="flex min-w-0 items-center gap-3">
          <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
            <FileCog className="size-4 text-ink-3" />
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] font-semibold text-ink">插件清单</span>
              {m ? (
                <Pill tone={ok ? "ok" : m.valid ? "warn" : "crit"} icon={ok ? CircleCheck : m.valid ? TriangleAlert : CircleX}>
                  {m.valid ? (ok ? "校验通过" : "部分插件加载失败") : `${errors.length} 处错误`}
                </Pill>
              ) : (
                <Pill tone="standby">读取中</Pill>
              )}
            </div>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-[11.5px] text-ink-3">
              {m && (
                <>
                  <span className="font-mono text-[11px]">{basename(m.configPath)}</span>
                  <span>schema v{m.schemaVersion}</span>
                  <span>{m.loadedFromFile ? "来自清单文件" : "未找到清单，使用内置默认"}</span>
                </>
              )}
              <span>
                <span className="tabular-nums text-ink-2">{running}</span>/{enabled} 个已启用插件运行中
              </span>
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2 sm:ml-auto">
          <span className="hidden text-[11.5px] text-ink-4 md:inline">改完 plugins.yaml 后热重载，启停即时生效，无需重启 Hub</span>
          {isAdmin && (
            <Button
              size="sm"
              variant="secondary"
              icon={RefreshCw}
              iconClassName={reloading ? "opacity-40" : undefined}
              onClick={onReload}
              disabled={reloading}
              data-testid="reload-plugins"
            >
              {reloading ? "重载中…" : "热重载插件"}
            </Button>
          )}
        </div>
      </div>
      {(errors.length > 0 || epErrors.length > 0 || failClosed) && (
        <ul className="space-y-1 border-t border-line px-4 py-2.5 text-[11.5px]">
          {failClosed && (
            <li className="flex items-start gap-1.5 text-crit">
              <ShieldAlert className="mt-px size-3.5 shrink-0" />
              <span className="min-w-0 break-words">认证已失败关闭（fail-closed）：{failClosed}</span>
            </li>
          )}
          {errors.map((e, i) => (
            <li key={`m${i}`} className="flex items-start gap-1.5 text-ink-2">
              <CircleX className="mt-px size-3.5 shrink-0 text-crit" />
              <span className="min-w-0 break-words">
                {e.path && <span className="mr-1.5 font-mono text-[11px] text-ink-3">{e.path}</span>}
                {e.message ?? e.code ?? "清单校验失败"}
              </span>
            </li>
          ))}
          {epErrors.map((e, i) => (
            <li key={`e${i}`} className="flex items-start gap-1.5 text-ink-2">
              <TriangleAlert className="mt-px size-3.5 shrink-0 text-warn" />
              <span className="min-w-0 break-words">
                <span className="mr-1.5 font-mono text-[11px] text-ink-3">{e.entryPoint ?? "entry-point"}</span>
                {e.error ?? "加载失败"}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function PluginGroup({ title, sub, items }: { title: string; sub: string; items: PluginEntry[] }) {
  const running = items.filter(isPluginRunning).length;
  return (
    <section data-testid="plugin-group" className="mb-3 break-inside-avoid rounded-xl border border-line bg-surface shadow-card">
      <header className="flex items-baseline justify-between gap-2 border-b border-line px-4 py-3">
        <div>
          <h3 className="text-[13px] font-semibold text-ink">{title}</h3>
          <div className="text-[11px] text-ink-4">{sub}</div>
        </div>
        <span className="text-[11.5px] tabular-nums text-ink-3">
          <span className="text-ink">{running}</span>/{items.length} 运行中
        </span>
      </header>
      {items.length === 0 ? (
        <div className="px-4 py-5 text-center text-[12px] text-ink-4">未加载</div>
      ) : (
        <ul className="divide-y divide-line px-4">
          {items.map((p) => {
            const st = pluginStatusMeta(p);
            const caps = Object.entries(p.capabilities ?? {}).filter(([, v]) => v);
            return (
              <li key={p.id} className="py-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
                    <span className="min-w-0 break-words text-[12.5px] font-medium text-ink">{p.name}</span>
                    <span className="shrink-0 font-mono text-[10.5px] text-ink-4">
                      {p.id}@{p.version}
                    </span>
                  </div>
                  <span data-status-raw={p.status} className="inline-flex shrink-0">
                    <Pill tone={st.tone} icon={st.icon} title={`状态：${p.status}`}>
                      {st.label}
                    </Pill>
                  </span>
                </div>
                {p.description && <p className="mt-1 text-[12px] leading-relaxed text-ink-3">{p.description}</p>}
                {p.error && (
                  <p className="mt-1 flex items-start gap-1.5 break-all font-mono text-[11px] text-crit">
                    <TriangleAlert className="mt-px size-3 shrink-0" />
                    {p.error}
                  </p>
                )}
                {p.kind === "provider" && caps.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {caps.map(([k]) => (
                      <span key={k} className="rounded bg-surface-2 px-1.5 py-0.5 text-[10.5px] text-ink-2 ring-1 ring-inset ring-line">
                        {capabilityLabel(k)}
                      </span>
                    ))}
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Page
// ─────────────────────────────────────────────────────────────────────────────

export const SystemPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [hosts, setHosts] = useState<StaticHostConfig[]>([]);
  const [hostsLoaded, setHostsLoaded] = useState(false);
  const [futureProviders, setFutureProviders] = useState<FutureProviderBlueprint[]>([]);
  const [editing, setEditing] = useState<StaticHostConfig | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [editorKey, setEditorKey] = useState(0);
  const [saving, setSaving] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [reloadingPlugins, setReloadingPlugins] = useState(false);
  const [pluginReloads, setPluginReloads] = useState(0);
  // A toast's 撤销 can fire after leaving the page: it may still restore the host, but must not
  // set state on (or refresh) an unmounted page.
  const mountedRef = useRef(true);
  const hostsSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const isAdmin = canManageStaticHosts(ctx.user);
  // The host config (SSH targets) is admin-only on the Hub: never request it for anyone else.
  const fetchHosts = shouldFetchStaticHosts(ctx.user);
  const hostsView = staticHostsView(ctx.user);
  const monitoring = ctx.snapshot?.monitoring;
  // Stable across SSE frames: only changes when the Hub's configured zone names change.
  const zoneLabels = useZoneLabels(ctx.snapshot?.zoneLabels);

  const pushToast = useCallback((t: { tone: "ok" | "crit"; text: string; action?: { label: string; run: () => void } }) => {
    toast.push(t);
  }, []);

  const loadHosts = useCallback(async () => {
    if (!mountedRef.current) return;
    // Save / delete / undo / reload can overlap: only the newest read may write the list.
    const seq = ++hostsSeqRef.current;
    if (!fetchHosts) {
      // Not an admin (or identity not known yet): nothing is sent, and the bumped sequence drops
      // any read still in flight from an earlier admin session.
      setHosts([]);
      setFutureProviders([]);
      setHostsLoaded(false);
      return;
    }
    const current = () => mountedRef.current && seq === hostsSeqRef.current;
    try {
      const res = await api.getStaticHosts();
      if (!current()) return;
      setHosts(res.hosts ?? []);
      setFutureProviders(res.futureProviders ?? []);
    } catch (e) {
      if (current()) pushToast({ tone: "crit", text: `读取主机列表失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      if (current()) setHostsLoaded(true);
    }
  }, [pushToast, fetchHosts]);

  useEffect(() => {
    void loadHosts();
  }, [loadHosts]);

  const openEditor = (h: StaticHostConfig | null) => {
    setEditing(h);
    setEditorKey((k) => k + 1);
    setEditorOpen(true);
  };
  const closeEditor = useCallback(() => setEditorOpen(false), []);

  const handleSave = async (payload: Partial<StaticHostConfig>) => {
    setSaving(true);
    try {
      const res = await api.saveStaticHost(payload);
      pushToast({ tone: "ok", text: `已保存「${res.host.name || res.host.id}」并热重载，采集连接即时生效。` });
      if (!mountedRef.current) return;
      setEditorOpen(false);
      await loadHosts();
      await ctx.refreshSnapshot();
    } catch (e) {
      pushToast({ tone: "crit", text: `保存失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      if (mountedRef.current) setSaving(false);
    }
  };

  const handleDelete = async (h: StaticHostConfig) => {
    try {
      await api.deleteStaticHost(h.id);
      if (!mountedRef.current) return;
      if (editing?.id === h.id) setEditorOpen(false);
      await loadHosts();
      pushToast({
        tone: "ok",
        text: `已移除「${h.name || h.id}」，采集连接已释放。`,
        action: {
          label: "撤销",
          run: () => {
            void (async () => {
              try {
                await api.saveStaticHost(h);
                pushToast({ tone: "ok", text: `已恢复「${h.name || h.id}」。` });
                if (!mountedRef.current) return;
                await loadHosts();
                await ctx.refreshSnapshot();
              } catch (e) {
                pushToast({ tone: "crit", text: `恢复失败：${e instanceof Error ? e.message : String(e)}` });
              }
            })();
          },
        },
      });
      if (mountedRef.current) await ctx.refreshSnapshot();
    } catch (e) {
      pushToast({ tone: "crit", text: `删除失败：${e instanceof Error ? e.message : String(e)}` });
    }
  };

  const handleReload = async () => {
    setReloading(true);
    try {
      await api.reloadProvider("static-ssh");
      pushToast({ tone: "ok", text: "已重新加载 static-ssh 主机列表。" });
      // The reload re-reads the config file: show what the hub now holds, not the pre-reload list.
      await Promise.all([loadHosts(), ctx.refreshSnapshot()]);
    } catch (e) {
      pushToast({ tone: "crit", text: `热重载失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      if (mountedRef.current) setReloading(false);
    }
  };

  const handleReloadPlugins = async () => {
    setReloadingPlugins(true);
    try {
      const res = await api.reloadPlugins();
      const m = res.manifest;
      toast.push({
        tone: m.valid ? "ok" : "crit",
        text: m.valid ? "插件清单已热重载" : `插件清单有 ${m.errors.length} 处错误，已保留上一次的有效配置`,
        detail: m.loadedFromFile ? `来自 ${basename(m.configPath)}` : "未找到清单文件，使用内置默认",
      });
      if (!mountedRef.current) return;
      setPluginReloads((n) => n + 1);
      // A manifest reload can enable / disable static-ssh or change its hosts.
      await Promise.all([loadHosts(), ctx.refreshSnapshot()]);
    } catch (e) {
      toast.push({ tone: "crit", text: "热重载插件失败", detail: errorText(e) });
    } finally {
      if (mountedRef.current) setReloadingPlugins(false);
    }
  };

  const snapshotNodes = ctx.snapshot?.nodes;
  // Binding targets: admin host config merged with the viewer+ snapshot (snapshot alone otherwise).
  // Rebuilt from a primitive key so the memoised bindings card skips SSE frames that change nothing.
  const bindingOptionsKey = bindingNodeOptionsKey(resolveBindingNodeOptions(hosts, snapshotNodes));
  const bindingOptions = useMemo(() => bindingNodeOptionsFromKey(bindingOptionsKey), [bindingOptionsKey]);
  // Read-only overview for non-admins, same status wording as the Monitor (Hub clock).
  const overviewKey =
    hostsView === "overview" ? nodeOverviewKey(nodeOverview(snapshotNodes, serverNow(ctx.serverOffsetMs), isStreamFrozen(ctx))) : "[]";
  const overviewZones = useMemo(() => JSON.parse(overviewKey) as OverviewZone[], [overviewKey]);

  const nodeById = new Map((snapshotNodes ?? []).map((n) => [n.id, n] as const));
  // Mask board size for the host being edited: what the live node reports (max physical index + 1).
  const editingNode = editing ? nodeById.get(editing.id) : undefined;
  const editingGpuSlots = (editingNode?.gpus ?? []).reduce((m, g) => Math.max(m, (Number.isFinite(g.index) ? g.index : -1) + 1), 0);
  const graceSec = Math.round((monitoring?.standbyGraceMs ?? 15000) / 1000);
  // The AI card refetches its config when ai-mcp is toggled / restarted (also by another admin,
  // via the SSE plugins frame) or after a reload from this page — no full-page refresh needed.
  const aiReloadKey = pluginReloadKey(ctx.plugins?.modules, "ai-mcp", pluginReloads);
  // Same for the API Keys band: enabling / disabling / restarting account-bindings re-reads the list.
  const accountBindingsReloadKey = pluginReloadKey(ctx.plugins?.modules, "account-bindings", pluginReloads);

  return (
    <div className="space-y-6" data-testid="system-page">
      {/* ── AI CLI integration: MCP endpoint, tool tiers, client snippets, live SKILL.md, API keys ── */}
      <AiIntegrationCard
        user={ctx.user}
        reloadKey={aiReloadKey}
        accountBindingsReloadKey={accountBindingsReloadKey}
        serverOffsetMs={ctx.serverOffsetMs}
      />

      {/* ── User ↔ node Linux account / UID bindings ──────────── */}
      <AccountBindingsCard user={ctx.user} nodeOptions={bindingOptions} reloadKey={accountBindingsReloadKey} />

      {/* ── Collection policy: make the standby rule visible ─────── */}
      {monitoring && (
        <section className="flex flex-col gap-3 rounded-xl border border-line bg-surface px-4 py-3.5 shadow-card sm:flex-row sm:items-center">
          <div className="flex items-center gap-3">
            <span className="grid size-8 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
              <Radio className="size-4 text-ink-3" />
            </span>
            <div>
              <div className="text-[13px] font-semibold text-ink">采集策略</div>
              <div className="text-[11.5px] text-ink-3">{monitoring.mode === "always" ? "常驻采集" : "按需采集"}</div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[12px] sm:ml-3">
            <span className="inline-flex items-center gap-1.5 text-ink-2">
              <StatusDot tone={monitoring.active ? "ok" : "standby"} />
              {monitoring.active ? "采集中" : "待机节能"}
            </span>
            <span className="tabular-nums text-ink-3">{monitoring.viewers} 人在看</span>
          </div>
          <p className="text-[12px] leading-relaxed text-ink-3 sm:ml-auto sm:max-w-md sm:text-right">
            {monitoring.mode === "always"
              ? "服务端持续采集，与是否有人查看无关。"
              : `没有人查看时，${graceSec} 秒后自动停止全部 SSH 采集；有人打开看板即自动唤醒。`}
          </p>
        </section>
      )}

      {/* ── Hosts: admin edits the static-ssh config; everyone else sees the snapshot ── */}
      {hostsView === "manage" && (
        <section data-testid="static-hosts" className="rounded-xl border border-line bg-surface shadow-card">
          <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-4 py-3.5">
            <div className="min-w-0">
              <h2 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
                主机节点
                <span className="font-mono text-[11px] font-normal text-ink-4">static-ssh</span>
                {hostsLoaded && <span className="text-[12px] font-normal tabular-nums text-ink-3">{hosts.length} 台</span>}
              </h2>
              <p className="mt-0.5 text-[12px] text-ink-3">保存后当前会话立即热重载生效，采集连接即时重建；Hub 重启后以配置文件为准。</p>
            </div>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="secondary"
                icon={RefreshCw}
                iconClassName={reloading ? "opacity-40" : undefined}
                onClick={handleReload}
                disabled={reloading}
                title="重新加载 static-ssh 主机并重建采集连接（当前会话立即生效）"
              >
                {reloading ? "重载中…" : "热重载"}
              </Button>
              <Button size="sm" variant="primary" icon={Plus} onClick={() => openEditor(null)}>
                新增主机
              </Button>
            </div>
          </header>

          {!hostsLoaded ? (
            <div className="px-4 py-8 text-center text-[12px] text-ink-3">正在读取主机列表…</div>
          ) : hosts.length === 0 ? (
            <div className="px-4 py-10 text-center">
              <div className="text-[13px] font-medium text-ink">还没有配置主机</div>
              <p className="mt-1 text-[12px] text-ink-3">
                <span className="inline-block">点击「新增主机」添加一台 SSH 主机，</span>
                <span className="inline-block">或选择「本机直采」。</span>
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-line">
              <AnimatePresence initial={false}>
                {hosts.map((h) => (
                  <HostRow
                    key={h.id}
                    host={h}
                    node={nodeById.get(h.id)}
                    editing={editorOpen && editing?.id === h.id}
                    onEdit={() => openEditor(h)}
                    onDelete={() => void handleDelete(h)}
                    zoneLabels={zoneLabels}
                  />
                ))}
              </AnimatePresence>
            </ul>
          )}
        </section>
      )}
      {hostsView === "overview" && <NodeOverview zones={overviewZones} zoneLabels={zoneLabels} />}

      {/* ── Plugin matrix ─────────────────────────────────────── */}
      <section>
        <h2 className="mb-3 flex items-baseline gap-2 text-[14px] font-semibold text-ink">
          插件运行状态
          <span className="text-[12px] font-normal text-ink-3">单个插件故障不影响其余功能</span>
        </h2>
        <div className="mb-3">
          <ManifestCard
            plugins={ctx.plugins}
            isAdmin={isAdmin}
            reloading={reloadingPlugins}
            onReload={() => void handleReloadPlugins()}
          />
        </div>
        {ctx.plugins ? (
          // Masonry columns (not a stretched grid): short groups no longer inherit a tall neighbour's
          // height as a big empty card; each group stays whole via break-inside-avoid.
          <div data-testid="plugin-columns" className="-mb-3 columns-1 gap-3 lg:columns-2">
            {PLUGIN_GROUPS.map((g) => (
              <PluginGroup key={g.key} title={g.title} sub={g.sub} items={ctx.plugins?.[g.key] ?? []} />
            ))}
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-line py-8 text-center text-[12px] text-ink-3">正在读取插件状态…</div>
        )}
      </section>

      {/* ── Roadmap ───────────────────────────────────────────── */}
      {futureProviders.length > 0 && (
        <section className="rounded-xl border border-dashed border-line-strong p-4">
          <h3 className="mb-3 flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-[13px] font-semibold text-ink-2">
            <span className="inline-flex items-center gap-2 self-center whitespace-nowrap">
              <Telescope className="size-4 text-ink-4" />
              规划中的算力来源
            </span>
            <span className="text-[12px] font-normal text-ink-4">以插件形式接入，无需改动看板</span>
          </h3>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            {futureProviders.map((fp) => (
              <div key={fp.id} className="rounded-lg border border-line bg-surface p-3">
                <div className="text-[12.5px] font-medium text-ink-2">{fp.name}</div>
                <p className="mt-1 text-[12px] leading-relaxed text-ink-3">{fp.description}</p>
                <div className="mt-2 flex flex-wrap gap-1">
                  {Object.keys(fp.plannedCapabilities).map((c) => (
                    <span key={c} className="rounded px-1.5 py-0.5 text-[10.5px] text-ink-3 ring-1 ring-inset ring-line">
                      {capabilityLabel(c)}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* ── Host editor dialog ────────────────────────────────── */}
      {isAdmin && (
        <Dialog open={editorOpen} onClose={closeEditor} testId="host-editor-dialog">
          <HostEditor
            key={editorKey}
            initial={editing}
            existingIds={hosts.map((h) => h.id)}
            gpuSlots={editingGpuSlots}
            zoneLabels={zoneLabels}
            saving={saving}
            onSubmit={(p) => void handleSave(p)}
            onCancel={closeEditor}
          />
        </Dialog>
      )}

    </div>
  );
};
