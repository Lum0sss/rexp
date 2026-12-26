import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CircleDashed,
  CloudCog,
  Cpu,
  FlaskConical,
  MapPin,
  Play,
  Power,
  RefreshCw,
  Trash2,
  TriangleAlert,
  Wallet,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyField } from "../../components/ui/CopyButton";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { cn } from "../../lib/utils";
import type { Capabilities, CloudInstance, CloudPowerAction, CloudProviderStatus, CloudWallet } from "../../types";

const POLL_MS = 20_000;

const PROVIDER_SHORT: Record<string, string> = { autodl: "AutoDL", scnet: "SCNet", mornai: "MornAI" };

type Phase = "billing" | "transition" | "off";

function phaseOf(status: string): Phase {
  const s = status.trim().toLowerCase();
  if (s === "running") return "billing";
  if (/(start|boot|creat|pending|init|restart)/.test(s)) return "transition";
  return "off";
}

const PHASE_META: Record<Phase, { label: string; tone: DotTone }> = {
  billing: { label: "运行中", tone: "ok" },
  transition: { label: "切换中", tone: "warn" },
  off: { label: "已关机", tone: "off" },
};

function money(v: number | null | undefined, currency = "CNY"): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const sym = currency === "CNY" ? "¥" : currency === "USD" ? "$" : `${currency} `;
  return `${sym}${v.toFixed(2)}`;
}

const ACTION_TEXT: Record<CloudPowerAction, string> = { on: "开机", off: "关机", non_gpu: "无卡开机", release: "释放" };
const UNDO_OF: Partial<Record<CloudPowerAction, CloudPowerAction>> = { on: "off", off: "on", non_gpu: "off" };

/** Instance ids are only unique per provider: every busy flag / list key uses provider + id. */
function instKey(inst: Pick<CloudInstance, "provider" | "id">): string {
  return `${inst.provider}:${inst.id}`;
}

export const CloudPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [providers, setProviders] = useState<CloudProviderStatus[]>([]);
  const [instances, setInstances] = useState<CloudInstance[]>([]);
  const [wallets, setWallets] = useState<Record<string, CloudWallet>>({});
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [releaseTarget, setReleaseTarget] = useState<CloudInstance | null>(null);
  const isAdmin = ctx.user?.role === "admin";
  // Race guards: the 20 s poll, manual refresh and post-action refreshes overlap; only the newest
  // request may write state, and nothing (including a toast's 撤销) writes after unmount.
  const mountedRef = useRef(true);
  const reqSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async () => {
    if (!mountedRef.current) return;
    const seq = ++reqSeqRef.current;
    const current = () => mountedRef.current && seq === reqSeqRef.current;
    setRefreshing(true);
    try {
      const [p, inst] = await Promise.all([api.getCloudProviders(), api.getCloudInstances()]);
      if (!current()) return;
      setProviders(p.providers ?? []);
      setInstances(inst.instances ?? []);
      // Wallets only for configured accounts — an unconfigured provider has nothing to ask.
      const configured = (p.providers ?? []).filter((x) => x.configured && x.capabilities?.billing !== false);
      const entries = await Promise.all(
        configured.map((x) =>
          api
            .getCloudWallet(String(x.id))
            .then((w) => [String(x.id), w] as const)
            .catch(() => null)
        )
      );
      if (!current()) return;
      setWallets(Object.fromEntries(entries.filter((e): e is readonly [string, CloudWallet] => e !== null)));
      setError(null);
    } catch (err) {
      if (current()) setError(errorText(err));
    } finally {
      if (current()) {
        setLoaded(true);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    void load();
    const t = window.setInterval(() => {
      if (document.visibilityState !== "hidden") void load();
    }, POLL_MS);
    return () => window.clearInterval(t);
  }, [load]);

  const power = useCallback(
    async (inst: CloudInstance, action: CloudPowerAction, undo = false) => {
      const key = instKey(inst);
      if (mountedRef.current) setBusyId(key);
      try {
        const res = await api.cloudPower(String(inst.provider), inst.id, action, inst.clusterId);
        if (res.ok === false) throw new Error(res.message || `${ACTION_TEXT[action]}失败`);
        const inverse = UNDO_OF[action];
        toast.push({
          tone: "ok",
          text: undo ? `已撤销 · ${inst.name}` : `已${ACTION_TEXT[action]} ${inst.name}`,
          detail: undo || !inverse ? undefined : action === "off" ? "关机后停止 GPU 计费；数据盘仍保留" : "开始计费，几秒后可 SSH 连接",
          action: !undo && inverse ? { label: "撤销", run: () => void power(inst, inverse, true) } : undefined,
        });
        // A 撤销 clicked after leaving the page still reverts the instance, but must not refresh
        // (or touch) a component that no longer exists.
        if (mountedRef.current) await load();
      } catch (err) {
        toast.push({ tone: "crit", text: `${inst.name} ${ACTION_TEXT[action]}失败`, detail: errorText(err) });
      } finally {
        if (mountedRef.current) setBusyId((cur) => (cur === key ? null : cur));
      }
    },
    [load]
  );

  const confirmRelease = async () => {
    const inst = releaseTarget;
    if (!inst) return;
    const key = instKey(inst);
    setBusyId(key);
    try {
      const res = await api.cloudPower(String(inst.provider), inst.id, "release", inst.clusterId);
      if (res.ok === false) throw new Error(res.message || "释放失败");
      toast.push({ tone: "ok", text: `已释放 ${inst.name}`, detail: "实例与数据盘已销毁，停止一切计费" });
      if (!mountedRef.current) return;
      setReleaseTarget(null);
      await load();
    } catch (err) {
      toast.push({ tone: "crit", text: `释放 ${inst.name} 失败`, detail: errorText(err) });
    } finally {
      if (mountedRef.current) setBusyId((cur) => (cur === key ? null : cur));
    }
  };

  const lanes = useMemo(() => {
    const billing = instances.filter((i) => phaseOf(i.status) !== "off");
    const off = instances.filter((i) => phaseOf(i.status) === "off");
    return { billing, off };
  }, [instances]);

  const burn = lanes.billing.reduce((s, i) => s + (i.hourlyPrice ?? 0), 0);
  const currency = lanes.billing.find((i) => i.currency)?.currency ?? "CNY";

  return (
    <div className="space-y-5" data-testid="cloud-page">
      {/* ── Providers ────────────────────────────────────────── */}
      <section aria-label="云厂商" className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {(providers.length ? providers : loaded ? [] : PLACEHOLDER).map((p) => (
          <ProviderCard key={String(p.id)} p={p} wallet={wallets[String(p.id)]} instances={instances.filter((i) => i.provider === p.id)} />
        ))}
      </section>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
          <span className="min-w-0 break-words">云算力接口读取失败：{error}</span>
        </div>
      )}

      {/* ── Burn line ────────────────────────────────────────── */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-line bg-surface px-4 py-3 shadow-card">
        <div className="flex items-baseline gap-2">
          <span className="text-[11.5px] text-ink-3">当前计费</span>
          <span className={cn("text-[22px] font-semibold leading-none tabular-nums", burn > 0 ? "text-ink" : "text-ink-3")}>{money(burn, currency)}</span>
          <span className="text-[11.5px] text-ink-3">/ 小时</span>
        </div>
        <span className="h-6 w-px bg-line-strong" aria-hidden="true" />
        <div className="text-[12px] text-ink-3">
          <span className="tabular-nums text-ink-2">{lanes.billing.length}</span> 台计费中 · 照此运行 24 小时约{" "}
          <span className="tabular-nums text-ink-2">{money(burn * 24, currency)}</span>
        </div>
        <span className="ml-auto flex items-center gap-2">
          <span className="text-[11px] text-ink-4">每 20 秒刷新</span>
          <Button size="xs" variant="ghost" icon={RefreshCw} iconClassName={refreshing ? "opacity-40" : undefined} onClick={() => void load()} disabled={refreshing}>
            刷新
          </Button>
        </span>
      </div>

      {/* ── Lanes: billing vs stopped ─────────────────────────── */}
      <InstanceLane
        title="运行中"
        hint="计费中 · 关机即停止 GPU 计费"
        tone="billing"
        items={lanes.billing}
        empty={loaded ? "没有计费中的实例" : "正在读取实例…"}
        busyId={busyId}
        isAdmin={isAdmin}
        onPower={power}
        onRelease={setReleaseTarget}
      />
      <InstanceLane
        title="已关机 / 其他"
        hint="不计 GPU 费用 · 数据盘可能仍按量计费"
        tone="off"
        items={lanes.off}
        empty="没有已关机的实例"
        busyId={busyId}
        isAdmin={isAdmin}
        onPower={power}
        onRelease={setReleaseTarget}
      />

      <ConfirmDialog
        open={releaseTarget !== null}
        title={releaseTarget ? `释放实例 ${releaseTarget.name}？` : ""}
        consequence={
          releaseTarget ? (
            <>
              {PROVIDER_SHORT[String(releaseTarget.provider)] ?? releaseTarget.provider} 会销毁该实例及其系统盘 / 数据盘，
              <b className="font-medium text-ink">不可恢复</b>。请先把需要的数据拷回 PLATFORM_ROOT。
            </>
          ) : null
        }
        confirmLabel="永久释放"
        requireText={releaseTarget?.name}
        busy={releaseTarget !== null && busyId === instKey(releaseTarget)}
        onConfirm={() => void confirmRelease()}
        onClose={() => setReleaseTarget(null)}
      />
    </div>
  );
};

const PLACEHOLDER: CloudProviderStatus[] = [
  { id: "autodl", name: "AutoDL", configured: false, enabled: true },
  { id: "scnet", name: "SCNet", configured: false, enabled: true },
  { id: "mornai", name: "MornAI", configured: false, enabled: true },
];

function ProviderCard({ p, wallet, instances }: { p: CloudProviderStatus; wallet: CloudWallet | undefined; instances: CloudInstance[] }) {
  const running = instances.filter((i) => phaseOf(i.status) === "billing").length;
  const mock = instances.filter((i) => i.mock).length;
  const burn = instances.filter((i) => phaseOf(i.status) !== "off").reduce((s, i) => s + (i.hourlyPrice ?? 0), 0);
  const caps: Partial<Capabilities> = p.capabilities ?? {};
  const capTags = [
    caps.power ? "开关机" : null,
    caps.nonGpu ? "无卡开机" : null,
    caps.release ? "释放" : null,
    caps.billing ? "钱包 / 账单" : null,
  ].filter((x): x is string => x !== null);
  const statusTone: DotTone = !p.enabled ? "off" : p.configured ? "ok" : "standby";

  return (
    <article data-testid="provider-card" data-provider={String(p.id)} className="flex min-w-0 flex-col rounded-xl border border-line bg-surface p-3.5 shadow-card">
      <header className="flex min-w-0 items-center gap-2">
        <StatusDot tone={statusTone} />
        <span className="min-w-0 truncate text-[13.5px] font-semibold text-ink" title={p.name}>
          {PROVIDER_SHORT[String(p.id)] ?? p.name ?? String(p.id)}
        </span>
        <span className={cn("ml-auto shrink-0 text-[11px] font-medium", p.configured ? "text-ok" : "text-ink-3")}>
          {!p.enabled ? "已停用" : p.configured ? "已接入" : "未配置 · 待机"}
        </span>
      </header>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <Readout label="余额" icon={Wallet}>
          {p.configured && wallet?.balance !== null && wallet?.balance !== undefined ? money(wallet.balance, wallet.currency) : "—"}
        </Readout>
        <Readout label="实例">
          <span className="text-ink">{running}</span>
          <span className="text-ink-4"> / {instances.length}</span>
        </Readout>
        <Readout label="每小时">{burn > 0 ? money(burn) : "—"}</Readout>
      </div>

      <p className="mt-2.5 line-clamp-2 min-h-[2.4em] text-[11px] leading-[1.2] text-ink-3" title={p.message}>
        {p.configured ? (capTags.length ? `支持 ${capTags.join(" · ")}` : "已接入") : p.message || "未配置访问凭据，插件静默待机，不会发起任何请求"}
      </p>
      {mock > 0 && (
        <div className="mt-2">
          <Pill icon={FlaskConical} tone="standby" title="--mock 模式注入的演示实例，不会调用云厂商接口">
            含 {mock} 个模拟实例
          </Pill>
        </div>
      )}
    </article>
  );
}

function Readout({ label, icon: Icon, children }: { label: string; icon?: React.ComponentType<{ className?: string }>; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="flex items-center gap-1 text-[10.5px] text-ink-4">
        {Icon && <Icon className="size-3" />}
        {label}
      </div>
      <div className="mt-0.5 truncate text-[14px] font-semibold tabular-nums text-ink-2">{children}</div>
    </div>
  );
}

function InstanceLane({
  title,
  hint,
  tone,
  items,
  empty,
  busyId,
  isAdmin,
  onPower,
  onRelease,
}: {
  title: string;
  hint: string;
  tone: "billing" | "off";
  items: CloudInstance[];
  empty: string;
  busyId: string | null;
  isAdmin: boolean;
  onPower: (inst: CloudInstance, action: CloudPowerAction) => void;
  onRelease: (inst: CloudInstance) => void;
}) {
  return (
    <section
      aria-label={title}
      data-lane={tone}
      className="overflow-hidden rounded-xl border border-line bg-surface shadow-card"
    >
      {/* "Not billing" = a small hatched swatch beside the title — never a pattern under the hint text. */}
      <header className={cn("flex items-center gap-2 border-b border-line px-4 py-2.5", tone === "off" && "bg-surface-2/60")}>
        {tone === "billing" ? (
          <StatusDot tone="ok" />
        ) : (
          <span aria-hidden="true" data-testid="lane-off-swatch" className="hatch size-3 shrink-0 rounded-[3px] bg-surface-2 ring-1 ring-inset ring-line-strong" />
        )}
        <h2 className="text-[13px] font-semibold text-ink">{title}</h2>
        <span className="text-[11.5px] tabular-nums text-ink-3">{items.length}</span>
        <span className="ml-auto truncate text-[11px] text-ink-4">{hint}</span>
      </header>
      {items.length === 0 ? (
        <div className="m-3 rounded-lg border border-dashed border-line-strong py-6 text-center text-[12px] text-ink-4">{empty}</div>
      ) : (
        <ul className="divide-y divide-line">
          {items.map((inst) => (
            <InstanceRow
              key={instKey(inst)}
              inst={inst}
              busy={busyId === instKey(inst)}
              isAdmin={isAdmin}
              onPower={onPower}
              onRelease={onRelease}
            />
          ))}
        </ul>
      )}
    </section>
  );
}

const ROW_GRID = "lg:grid-cols-[minmax(13rem,1.4fr)_minmax(8rem,0.8fr)_6.5rem_minmax(14rem,1.3fr)_auto]";

function InstanceRow({
  inst,
  busy,
  isAdmin,
  onPower,
  onRelease,
}: {
  inst: CloudInstance;
  busy: boolean;
  isAdmin: boolean;
  onPower: (inst: CloudInstance, action: CloudPowerAction) => void;
  onRelease: (inst: CloudInstance) => void;
}) {
  const phase = phaseOf(inst.status);
  const meta = PHASE_META[phase];
  const provider = String(inst.provider);
  const ssh = inst.ssh?.commandHint ?? "";
  const sshIsCommand = ssh.startsWith("ssh ");
  const locked = Boolean(inst.mock);
  const gpu = `${(inst.gpuName ?? "GPU").trim()}${inst.gpuCount ? ` ×${inst.gpuCount}` : ""}`;

  return (
    <li data-testid="cloud-instance" data-instance-id={inst.id} className={cn("grid grid-cols-1 gap-x-4 gap-y-2 px-4 py-3 lg:items-center", ROW_GRID)}>
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-2">
          <span className="inline-flex h-5 shrink-0 items-center rounded bg-surface-2 px-1.5 text-[10.5px] font-semibold text-ink-2 ring-1 ring-inset ring-line">
            {PROVIDER_SHORT[provider] ?? provider}
          </span>
          <span className="min-w-0 truncate text-[13px] font-semibold text-ink" title={inst.name}>
            {inst.name}
          </span>
          {locked && (
            <Pill tone="standby" icon={FlaskConical} title="模拟数据：开关机与释放不会调用云厂商接口">
              模拟实例
            </Pill>
          )}
        </div>
        <div className="mt-0.5 truncate font-mono text-[10.5px] text-ink-4">{inst.id}</div>
      </div>

      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-ink-2 lg:block">
        <div className="flex items-center gap-1.5">
          <Cpu className="size-3.5 shrink-0 text-ink-4" />
          <span className="truncate">{gpu}</span>
        </div>
        {inst.region && (
          <div className="flex items-center gap-1.5 text-[11px] text-ink-3 lg:mt-0.5">
            <MapPin className="size-3 shrink-0 text-ink-4" />
            <span className="truncate">{inst.region}</span>
          </div>
        )}
      </div>

      <div className="flex items-center gap-3 lg:block">
        <div className="flex items-center gap-1.5 text-[12px]">
          <StatusDot tone={meta.tone} size="xs" />
          <span className={phase === "billing" ? "text-ok" : "text-ink-3"} title={inst.status}>
            {meta.label}
          </span>
        </div>
        <div className="text-[12px] tabular-nums text-ink-2 lg:mt-0.5">
          {inst.hourlyPrice ? (
            <>
              {money(inst.hourlyPrice, inst.currency)}
              <span className="text-ink-4"> /h</span>
            </>
          ) : (
            <span className="text-ink-4" title="按卡时 / 机时包计费，或价格未知">
              套餐计费
            </span>
          )}
        </div>
      </div>

      <div className="min-w-0">
        {ssh ? (
          sshIsCommand ? (
            <CopyField value={ssh} copyLabel="复制 SSH" />
          ) : (
            <span className="inline-flex items-center gap-1.5 text-[11.5px] text-ink-3" title="该实例不开放 SSH，请在厂商控制台的 Web 终端登录">
              <CloudCog className="size-3.5 text-ink-4" />
              仅 Web 终端（{ssh}）
            </span>
          )
        ) : (
          <span className="inline-flex items-center gap-1.5 text-[11.5px] text-ink-4">
            <CircleDashed className="size-3.5" />
            {phase === "billing" ? "SSH 信息待返回" : "开机后提供 SSH"}
          </span>
        )}
      </div>

      {isAdmin ? (
        <div className="flex flex-wrap items-center justify-start gap-1.5 lg:justify-end" aria-busy={busy || undefined}>
          {phase === "off" ? (
            <>
              <Button
                size="xs"
                variant="secondary"
                icon={Play}
                iconClassName={busy ? "opacity-40" : undefined}
                disabled={locked || busy}
                onClick={() => onPower(inst, "on")}
                title={locked ? "模拟实例不可操作" : busy ? "处理中…" : "开机（开始计费）"}
              >
                开机
              </Button>
              {provider === "autodl" && (
                <Button
                  size="xs"
                  variant="ghost"
                  icon={Cpu}
                  iconClassName={busy ? "opacity-40" : undefined}
                  disabled={locked || busy}
                  onClick={() => onPower(inst, "non_gpu")}
                  title={locked ? "模拟实例不可操作" : "无卡模式开机：只开 CPU，用于拷数据 / 装环境，几乎不计费"}
                  className="ring-1 ring-inset ring-line"
                >
                  无卡开机
                </Button>
              )}
            </>
          ) : (
            <Button
              size="xs"
              variant="secondary"
              icon={Power}
              iconClassName={busy ? "opacity-40" : undefined}
              disabled={locked || busy}
              onClick={() => onPower(inst, "off")}
              title={locked ? "模拟实例不可操作" : "关机（停止 GPU 计费，可撤销）"}
            >
              关机
            </Button>
          )}
          <Button
            size="xs"
            variant="danger"
            icon={Trash2}
            iconClassName={busy ? "opacity-40" : undefined}
            disabled={locked || busy}
            onClick={() => onRelease(inst)}
            title={locked ? "模拟实例不可操作" : "释放实例（需二次确认，不可恢复）"}
          >
            释放
          </Button>
        </div>
      ) : (
        <span className="text-[11px] text-ink-4">只读</span>
      )}
    </li>
  );
}
