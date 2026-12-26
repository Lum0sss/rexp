import React, { useCallback, useEffect, useId, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "motion/react";
import {
  CircleCheck,
  CircleMinus,
  CircleX,
  Info,
  Laptop,
  Monitor,
  Network,
  Pencil,
  Plus,
  Radio,
  RefreshCw,
  Server,
  ShieldCheck,
  Telescope,
  Trash2,
  TriangleAlert,
  Undo2,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { Pill, type PillTone } from "../../components/ui/Pill";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { api } from "../../lib/api";
import { spring } from "../../lib/motion";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import type {
  Capabilities,
  FutureProviderBlueprint,
  NodeSnapshot,
  PluginEntry,
  PluginStatuses,
  StaticHostConfig,
} from "../../types";
import { HostEditor } from "./HostEditor";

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

function pluginStatusMeta(p: PluginEntry): { tone: PillTone; icon: React.ComponentType<{ className?: string }>; label: string } {
  if (!p.enabled || p.status === "disabled") return { tone: "standby", icon: CircleMinus, label: "未启用" };
  switch (p.status) {
    case "running":
      return { tone: "ok", icon: CircleCheck, label: "运行中" };
    case "degraded":
      return { tone: "warn", icon: TriangleAlert, label: "降级" };
    case "error":
    case "failed":
      return { tone: "crit", icon: CircleX, label: "故障" };
    case "stopped":
      return { tone: "standby", icon: CircleMinus, label: "已停止" };
    default:
      return { tone: "neutral", icon: Info, label: p.status };
  }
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
// Toasts (feedback + undo) — solid surface, no blur; portaled so nothing can trap them
// ─────────────────────────────────────────────────────────────────────────────

interface Toast {
  id: number;
  tone: "ok" | "crit";
  text: string;
  action?: { label: string; run: () => void };
}

function ToastViewport({ toasts, onDismiss }: { toasts: Toast[]; onDismiss: (id: number) => void }) {
  return createPortal(
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-[70] flex flex-col items-center gap-2 px-3">
      <AnimatePresence initial={false}>
        {toasts.map((t) => (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, y: 16, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.96 }}
            transition={spring.pop}
            role={t.tone === "crit" ? "alert" : "status"}
            className="pointer-events-auto flex w-full max-w-md items-center gap-2.5 rounded-xl border border-line-strong bg-raised px-3.5 py-2.5 text-[12.5px] text-ink shadow-pop"
          >
            {t.tone === "crit" ? (
              <TriangleAlert className="size-4 shrink-0 text-crit" />
            ) : (
              <CircleCheck className="size-4 shrink-0 text-ok" />
            )}
            <span className="min-w-0 flex-1 break-words">{t.text}</span>
            {t.action && (
              <Button
                size="xs"
                variant="secondary"
                icon={Undo2}
                onClick={() => {
                  t.action?.run();
                  onDismiss(t.id);
                }}
              >
                {t.action.label}
              </Button>
            )}
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              aria-label="关闭提示"
              className="grid size-6 place-items-center rounded-md text-ink-3 hover:bg-surface-3 hover:text-ink"
            >
              <X className="size-3.5" />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>,
    document.body
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Dialog — spring scale/fade in, solid overlay (no backdrop blur)
// ─────────────────────────────────────────────────────────────────────────────

function Dialog({
  open,
  onClose,
  labelledBy,
  children,
}: {
  open: boolean;
  onClose: () => void;
  labelledBy: string;
  children: React.ReactNode;
}) {
  useEffect(() => {
    if (!open) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = prevOverflow;
    };
  }, [open, onClose]);

  return createPortal(
    <AnimatePresence>
      {open && (
        <motion.div key="dialog-root" className="fixed inset-0 z-[60]">
          <motion.div
            className="absolute inset-0"
            style={{ backgroundColor: "var(--gh-overlay)" }}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            aria-hidden="true"
          />
          <div
            className="absolute inset-0 flex items-start justify-center overflow-y-auto overscroll-contain px-3 py-6 sm:items-center sm:py-10"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) onClose();
            }}
          >
            <motion.div
              role="dialog"
              aria-modal="true"
              aria-labelledby={labelledBy}
              className="relative w-full max-w-[640px] rounded-2xl border border-line-strong bg-surface p-5 shadow-pop"
              initial={{ opacity: 0, y: 14, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.98, transition: { duration: 0.14 } }}
              transition={spring.modal}
            >
              {children}
            </motion.div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>,
    document.body
  );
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

function HostRow({
  host,
  node,
  isAdmin,
  editing,
  onEdit,
  onDelete,
}: {
  host: StaticHostConfig;
  node: NodeSnapshot | undefined;
  isAdmin: boolean;
  editing: boolean;
  onEdit: () => void;
  onDelete: () => void;
}) {
  const live = hostLive(host, node);
  const OsIcon = host.os === "windows" ? Monitor : Server;
  const accel =
    host.accelerator === "nvidia" ? "NVIDIA" : host.accelerator === "none" ? "无卡" : host.accelerator === "rocm" ? "ROCm" : "未指定";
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
              <span className="inline-flex items-center gap-1" title="由 GPU-Hub 所在主机直接采集，无需 SSH">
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
            <span>{accel}</span>
            <span className="text-ink-4">{host.group}</span>
            {host.tags.map((t) => (
              <span key={t} className="rounded px-1.5 py-px text-[10.5px] ring-1 ring-inset ring-line">
                {t}
              </span>
            ))}
          </div>
          {(host.note || host.id !== host.name) && (
            <div className="mt-1 truncate font-mono text-[10.5px] text-ink-4">
              {host.id}
              {host.note ? ` · ${host.note}` : ""}
            </div>
          )}
        </div>
      </div>
      {isAdmin && (
        <div className="flex shrink-0 items-center justify-end gap-1">
          <Button size="sm" variant="ghost" icon={Pencil} onClick={onEdit}>
            编辑
          </Button>
          <ConfirmDeleteButton name={host.name || host.id} onConfirm={onDelete} />
        </div>
      )}
    </motion.li>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Plugin matrix
// ─────────────────────────────────────────────────────────────────────────────

const PLUGIN_GROUPS: Array<{ key: keyof PluginStatuses; title: string; sub: string }> = [
  { key: "providers", title: "算力来源", sub: "Providers · 发现节点" },
  { key: "collectors", title: "指标采集", sub: "Collectors · 采集探针" },
  { key: "modules", title: "功能模块", sub: "Modules · 业务接口" },
  { key: "auth", title: "认证策略", sub: "Auth · 登录与权限" },
];

function PluginGroup({ title, sub, items }: { title: string; sub: string; items: PluginEntry[] }) {
  const running = items.filter((p) => p.enabled && p.status === "running").length;
  return (
    <section className="rounded-xl border border-line bg-surface shadow-card">
      <header className="flex items-baseline justify-between gap-2 border-b border-line px-4 py-3">
        <div>
          <h3 className="text-[13px] font-semibold text-ink">{title}</h3>
          <div className="text-[11px] text-ink-4">{sub}</div>
        </div>
        <span className="text-[11.5px] tabular-nums text-ink-3">
          <span className="text-ink">{running}</span>/{items.length} 运行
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
                  <div className="flex min-w-0 items-baseline gap-2">
                    <span className="truncate text-[12.5px] font-medium text-ink">{p.name}</span>
                    <span className="shrink-0 font-mono text-[10.5px] text-ink-4">
                      {p.id}@{p.version}
                    </span>
                  </div>
                  <Pill tone={st.tone} icon={st.icon}>
                    {st.label}
                  </Pill>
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
  const [toasts, setToasts] = useState<Toast[]>([]);
  const dialogTitleId = useId();

  const isAdmin = ctx.user?.role === "admin";
  const monitoring = ctx.snapshot?.monitoring;

  const dismissToast = useCallback((id: number) => setToasts((ts) => ts.filter((t) => t.id !== id)), []);
  const pushToast = useCallback(
    (t: Omit<Toast, "id">) => {
      const id = Date.now() + Math.random();
      setToasts((ts) => [...ts.slice(-2), { ...t, id }]);
      window.setTimeout(() => dismissToast(id), t.tone === "crit" ? 8000 : 6000);
    },
    [dismissToast]
  );

  const loadHosts = useCallback(async () => {
    try {
      const res = await api.getStaticHosts();
      setHosts(res.hosts);
      setFutureProviders(res.futureProviders);
    } catch (e) {
      pushToast({ tone: "crit", text: `读取主机列表失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setHostsLoaded(true);
    }
  }, [pushToast]);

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
      setEditorOpen(false);
      await loadHosts();
      await ctx.refreshSnapshot();
    } catch (e) {
      pushToast({ tone: "crit", text: `保存失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (h: StaticHostConfig) => {
    try {
      await api.deleteStaticHost(h.id);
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
                await loadHosts();
                await ctx.refreshSnapshot();
              } catch (e) {
                pushToast({ tone: "crit", text: `恢复失败：${e instanceof Error ? e.message : String(e)}` });
              }
            })();
          },
        },
      });
      await ctx.refreshSnapshot();
    } catch (e) {
      pushToast({ tone: "crit", text: `删除失败：${e instanceof Error ? e.message : String(e)}` });
    }
  };

  const handleReload = async () => {
    setReloading(true);
    try {
      await api.reloadProvider("static-ssh");
      pushToast({ tone: "ok", text: "已重新加载 static-ssh 主机列表。" });
      await ctx.refreshSnapshot();
    } catch (e) {
      pushToast({ tone: "crit", text: `热重载失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setReloading(false);
    }
  };

  const nodeById = new Map((ctx.snapshot?.nodes ?? []).map((n) => [n.id, n] as const));
  const graceSec = Math.round((monitoring?.standbyGraceMs ?? 15000) / 1000);

  return (
    <div className="space-y-6">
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

      {/* ── Hosts ─────────────────────────────────────────────── */}
      <section className="rounded-xl border border-line bg-surface shadow-card">
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-4 py-3.5">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
              主机节点
              <span className="font-mono text-[11px] font-normal text-ink-4">static-ssh</span>
              {hostsLoaded && <span className="text-[12px] font-normal tabular-nums text-ink-3">{hosts.length} 台</span>}
            </h2>
            <p className="mt-0.5 text-[12px] text-ink-3">保存即写入 config.json 并热重载采集连接，无需重启服务。</p>
          </div>
          {isAdmin && (
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="secondary"
                icon={RefreshCw}
                iconClassName={reloading ? "opacity-40" : undefined}
                onClick={handleReload}
                disabled={reloading}
                title="按 config.json 重新加载主机并重建采集连接"
              >
                {reloading ? "重载中…" : "热重载"}
              </Button>
              <Button size="sm" variant="primary" icon={Plus} onClick={() => openEditor(null)}>
                新增主机
              </Button>
            </div>
          )}
        </header>

        {!hostsLoaded ? (
          <div className="px-4 py-8 text-center text-[12px] text-ink-3">正在读取主机列表…</div>
        ) : hosts.length === 0 ? (
          <div className="px-4 py-10 text-center">
            <div className="text-[13px] font-medium text-ink">还没有配置主机</div>
            <p className="mt-1 text-[12px] text-ink-3">
              {isAdmin ? "点击「新增主机」添加一台 SSH 主机，或选择「本机直采」。" : "请联系管理员添加主机。"}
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
                  isAdmin={isAdmin}
                  editing={editorOpen && editing?.id === h.id}
                  onEdit={() => openEditor(h)}
                  onDelete={() => void handleDelete(h)}
                />
              ))}
            </AnimatePresence>
          </ul>
        )}
        {!isAdmin && (
          <div className="flex items-center gap-2 border-t border-line px-4 py-2.5 text-[12px] text-ink-3">
            <ShieldCheck className="size-3.5 text-ink-4" />
            只读视图：修改主机需要管理员权限。
          </div>
        )}
      </section>

      {/* ── Plugin matrix ─────────────────────────────────────── */}
      <section>
        <h2 className="mb-3 flex items-baseline gap-2 text-[14px] font-semibold text-ink">
          插件运行状态
          <span className="text-[12px] font-normal text-ink-3">单个插件故障不影响其余功能</span>
        </h2>
        {ctx.plugins ? (
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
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
          <h3 className="mb-3 flex items-center gap-2 text-[13px] font-semibold text-ink-2">
            <Telescope className="size-4 text-ink-4" />
            规划中的算力来源
            <span className="font-normal text-ink-4">· 以插件形式接入，无需改动看板</span>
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
        <Dialog open={editorOpen} onClose={closeEditor} labelledBy={dialogTitleId}>
          <HostEditor
            key={editorKey}
            titleId={dialogTitleId}
            initial={editing}
            existingIds={hosts.map((h) => h.id)}
            saving={saving}
            onSubmit={(p) => void handleSave(p)}
            onCancel={closeEditor}
          />
        </Dialog>
      )}

      <ToastViewport toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
};
