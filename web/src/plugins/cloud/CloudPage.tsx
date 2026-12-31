import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  CircleDashed,
  CloudCog,
  Cpu,
  FlaskConical,
  KeyRound,
  MapPin,
  Network,
  Play,
  Power,
  RefreshCw,
  Trash2,
  TriangleAlert,
  Unplug,
  Wallet,
  X,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyField } from "../../components/ui/CopyButton";
import { ConfirmDialog, Dialog, DialogTitle } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { StatusDot, type DotTone } from "../../components/ui/StatusDot";
import { toast } from "../../components/ui/Toast";
import { api, errorText } from "../../lib/api";
import type { AppRuntimeContext } from "../../lib/plugin-registry";
import { usePageVisible } from "../../lib/use-clock";
import { usePolling } from "../../lib/use-polling";
import { cn } from "../../lib/utils";
import type {
  Capabilities,
  CloudInstance,
  CloudPowerAction,
  CloudProviderState,
  CloudProviderStatus,
  CloudSlurmAttachment,
  CloudSlurmAttachmentsResponse,
  CloudSlurmAttachPayload,
  CloudWallet,
} from "../../types";
import {
  burnByCurrency,
  canAttachToSlurm,
  canDetachFromSlurm,
  canNonGpuOf,
  inBillingLane,
  indexSlurmAttachments,
  instKey,
  money,
  moneyList,
  noGpuBurnByCurrency,
  noGpuHourlyOf,
  phaseOfInstance,
  PROVIDER_SHORT,
  providerStatusMeta,
  regionErrorList,
  scaleTotals,
  slurmAttachLabel,
  slurmAttachmentOf,
  slurmPartitionOf,
  slurmPortText,
  slurmStatusMeta,
  slurmSummary,
  sshCommandOf,
  undoActionOf,
  webTerminalHint,
  withSlurmAttachment,
  type Phase,
  type SlurmTone,
} from "./cloud-model";
import { ColabPanel } from "./ColabPanel";
import { ScnetHpcPanel } from "./ScnetHpcPanel";

const POLL_MS = 20_000;

const PHASE_META: Record<Phase, { label: string; tone: DotTone }> = {
  billing: { label: "运行中", tone: "ok" },
  nogpu: { label: "无卡运行", tone: "standby" },
  transition: { label: "切换中", tone: "warn" },
  failed: { label: "异常", tone: "crit" },
  off: { label: "已关机", tone: "off" },
};

const ACTION_TEXT: Record<CloudPowerAction, string> = { on: "开机", off: "关机", non_gpu: "无卡开机", release: "释放" };

/** On-demand `GET …/ssh` result per instance (SCNet often lists instances without SSH details). */
interface SshLookup {
  loading: boolean;
  cmd?: string | null;
  hint?: string | null;
  hasPassword?: boolean;
  error?: string;
}

type CapsById = Record<string, Partial<Capabilities> | undefined>;

/** The instance a 移出 Slurm confirmation is about, with the attachment as shown when it was asked. */
interface DetachTarget {
  inst: CloudInstance;
  att: CloudSlurmAttachment;
}

/** `prev` with `key` switched on / off; the same set back when nothing changes (no re-render). */
function toggled(prev: ReadonlySet<string>, key: string, on: boolean): ReadonlySet<string> {
  if (prev.has(key) === on) return prev;
  const next = new Set(prev);
  if (on) next.add(key);
  else next.delete(key);
  return next;
}

export const CloudPage: React.FC<{ ctx: AppRuntimeContext }> = ({ ctx }) => {
  const [providers, setProviders] = useState<CloudProviderStatus[]>([]);
  const [providerStates, setProviderStates] = useState<Record<string, CloudProviderState>>({});
  const [instances, setInstances] = useState<CloudInstance[]>([]);
  const [wallets, setWallets] = useState<Record<string, CloudWallet>>({});
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  // Several instances can be switching at once: one flag per provider:id, never a single slot.
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [sshLookups, setSshLookups] = useState<Record<string, SshLookup>>({});
  const [releaseTarget, setReleaseTarget] = useState<CloudInstance | null>(null);
  // Cloud → Slurm: null = the Hub has no such routes (older Hub), so no Slurm control is rendered.
  const [slurm, setSlurm] = useState<CloudSlurmAttachmentsResponse | null>(null);
  const [slurmBusyIds, setSlurmBusyIds] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [detachTarget, setDetachTarget] = useState<DetachTarget | null>(null);
  const isAdmin = ctx.user?.role === "admin";
  const refreshSnapshot = ctx.refreshSnapshot;
  const visible = usePageVisible();
  const manualPaused = Boolean(ctx.stream?.manualPaused);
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

  const setBusy = useCallback((key: string, on: boolean) => {
    if (!mountedRef.current) return;
    setBusyIds((prev) => toggled(prev, key, on));
  }, []);

  const setSlurmBusy = useCallback((key: string, on: boolean) => {
    if (!mountedRef.current) return;
    setSlurmBusyIds((prev) => toggled(prev, key, on));
  }, []);

  // Per-instance action mutex (provider:id), checked synchronously: power / release and 接入 /
  // 移出 Slurm never overlap on one instance. The row disables its buttons too, but a toast's 撤销
  // can fire while another action on the same instance is still running.
  const opsRef = useRef<Set<string>>(new Set());
  const beginOp = useCallback((inst: CloudInstance): boolean => {
    const key = instKey(inst);
    if (opsRef.current.has(key)) {
      toast.push({ tone: "info", text: `${inst.name} 有操作进行中`, detail: "请等当前操作完成后再试" });
      return false;
    }
    opsRef.current.add(key);
    return true;
  }, []);
  const endOp = useCallback((inst: CloudInstance) => {
    opsRef.current.delete(instKey(inst));
  }, []);

  const load = useCallback(async (): Promise<boolean> => {
    if (!mountedRef.current) return true;
    const seq = ++reqSeqRef.current;
    const current = () => mountedRef.current && seq === reqSeqRef.current;
    setRefreshing(true);
    try {
      const [p, inst, slurmRes] = await Promise.all([
        api.getCloudProviders(),
        api.getCloudInstances(),
        // Never fails the page: an older Hub resolves null, a transient error keeps the last list.
        api.listCloudSlurmAttachments().then(
          (r) => ({ ok: true as const, r }),
          () => ({ ok: false as const, r: null })
        ),
      ]);
      if (!current()) return true;
      const list = p.providers ?? [];
      const insts = inst.instances ?? [];
      setProviders(list);
      setProviderStates(inst.providers ?? {});
      setInstances(insts);
      if (slurmRes.ok) setSlurm(slurmRes.r);
      // A looked-up SSH endpoint is only valid while that instance stays up (ports change on restart).
      const live = new Set(insts.filter((i) => inBillingLane(phaseOfInstance(i))).map(instKey));
      setSshLookups((prev) => {
        const kept = Object.entries(prev).filter(([k]) => live.has(k));
        return kept.length === Object.keys(prev).length ? prev : Object.fromEntries(kept);
      });
      // Wallets only for configured VM billing providers (Colab renders its own CCU balance in ColabPanel).
      const withWallet = list.filter(
        (x) => String(x.id).toLowerCase() !== "colab" && x.configured && x.capabilities?.billing !== false
      );
      const activeWalletIds = new Set(withWallet.map((x) => String(x.id)));
      setWallets((prev) => {
        const kept = Object.entries(prev).filter(([k]) => activeWalletIds.has(k));
        return kept.length === Object.keys(prev).length ? prev : Object.fromEntries(kept);
      });
      // Update each provider wallet independently so one slow/hung upstream never blocks the rest.
      for (const x of withWallet) {
        const id = String(x.id);
        void api
          .getCloudWallet(id)
          .then((w) => {
            if (!current()) return;
            setWallets((prev) => ({ ...prev, [id]: w }));
          })
          .catch((err) => {
            if (!current()) return;
            setWallets((prev) => ({
              ...prev,
              [id]: { configured: true, provider: id, balance: null, error: errorText(err) },
            }));
          });
      }
      setError(null);
      return true;
    } catch (err) {
      if (current()) setError(errorText(err));
      return false;
    } finally {
      if (current()) {
        setLoaded(true);
        setRefreshing(false);
      }
    }
  }, []);

  // Shared polling honoring page visibility and manualPaused (no overlapping requests).
  usePolling(load, POLL_MS, { visible, manualPaused, immediate: true });

  const capsById = useMemo<CapsById>(
    () => Object.fromEntries(providers.map((p) => [String(p.id), p.capabilities])),
    [providers]
  );

  const power = useCallback(
    async (inst: CloudInstance, action: CloudPowerAction, undo = false) => {
      const key = instKey(inst);
      // `inst` is the row as it was when clicked: its phase is the pre-action phase the undo returns to.
      const prevPhase = phaseOfInstance(inst);
      if (!beginOp(inst)) return;
      setBusy(key, true);
      try {
        const res = await api.cloudPower(String(inst.provider), inst.id, action, { clusterId: inst.clusterId, tier: inst.tier });
        if (res.ok === false) throw new Error(res.message || `${ACTION_TEXT[action]}失败`);
        const inverse = undo ? null : undoActionOf(action, prevPhase, canNonGpuOf(capsById[String(inst.provider)], inst));
        toast.push({
          tone: "ok",
          text: undo ? `已撤销：${inst.name}` : `已${ACTION_TEXT[action]} ${inst.name}`,
          detail: undo
            ? undefined
            : action === "off"
              ? prevPhase === "nogpu"
                ? "关机后停止无卡计费；数据盘仍保留"
                : "关机后停止 GPU 计费；数据盘仍保留"
              : action === "non_gpu"
                ? "无卡模式只开 CPU，按厂商无卡价格计费"
                : "开始计费，几秒后可 SSH 连接",
          action: inverse ? { label: "撤销", run: () => void power(inst, inverse, true) } : undefined,
        });
        // A 撤销 clicked after leaving the page still reverts the instance, but must not refresh
        // (or touch) a component that no longer exists.
        if (mountedRef.current) await load();
      } catch (err) {
        toast.push({ tone: "crit", text: `${inst.name} ${ACTION_TEXT[action]}失败`, detail: errorText(err) });
      } finally {
        setBusy(key, false);
        endOp(inst);
      }
    },
    [beginOp, capsById, endOp, load, setBusy]
  );

  const confirmRelease = async () => {
    const inst = releaseTarget;
    if (!inst) return;
    const key = instKey(inst);
    if (!beginOp(inst)) return;
    setBusy(key, true);
    try {
      // Irreversible: the hub refuses release without an explicit confirm flag.
      const res = await api.cloudPower(String(inst.provider), inst.id, "release", {
        clusterId: inst.clusterId,
        tier: inst.tier,
        confirm: true,
      });
      if (res.ok === false) throw new Error(res.message || "释放失败");
      toast.push({ tone: "ok", text: `已释放 ${inst.name}`, detail: "实例与数据盘已销毁，停止一切计费" });
      if (!mountedRef.current) return;
      setReleaseTarget(null);
      await load();
    } catch (err) {
      toast.push({ tone: "crit", text: `释放 ${inst.name} 失败`, detail: errorText(err) });
    } finally {
      setBusy(key, false);
      endOp(inst);
    }
  };

  const lookupSsh = useCallback(async (inst: CloudInstance) => {
    const key = instKey(inst);
    setSshLookups((prev) => ({ ...prev, [key]: { loading: true } }));
    try {
      const res = await api.getCloudSsh(String(inst.provider), inst.id, inst.clusterId);
      if (!mountedRef.current) return;
      const cmd = sshCommandOf(res.ssh);
      const hint = cmd ? null : webTerminalHint(res.ssh);
      setSshLookups((prev) => ({
        ...prev,
        [key]: {
          loading: false,
          cmd,
          hint,
          hasPassword: Boolean(res.ssh?.hasPassword),
          error: cmd || hint ? undefined : res.message || "厂商未返回 SSH 地址",
        },
      }));
    } catch (err) {
      if (mountedRef.current) setSshLookups((prev) => ({ ...prev, [key]: { loading: false, error: errorText(err) } }));
    }
  }, []);

  /** The Hub's cloud partition (an admin may configure one other than `zone-cloud`). */
  const slurmDefaultPartition = slurm?.partition;

  /** Admin 接入 Slurm: the badge shows the Hub's answer at once, then the list + fleet snapshot reload. */
  const attachSlurm = useCallback(
    async (inst: CloudInstance, payload: CloudSlurmAttachPayload = {}) => {
      const key = instKey(inst);
      if (!beginOp(inst)) return;
      setSlurmBusy(key, true);
      try {
        const res = await api.attachCloudSlurm(String(inst.provider), inst.id, payload);
        const att = res.attachment;
        if (att && mountedRef.current) setSlurm((prev) => withSlurmAttachment(prev, att));
        const node = att?.nodeName || inst.name;
        const meta = slurmStatusMeta(att?.status ?? "attached");
        const port = att ? slurmPortText(att) : null;
        toast.push(
          att?.status === "error"
            ? { tone: "crit", text: `${inst.name} 接入 Slurm 未完成`, detail: att.lastError || "Hub 未返回原因，可稍后重新接入" }
            : {
                tone: "ok",
                text: `${meta.label}：${node}`,
                detail: `分区 ${slurmPartitionOf(att, payload.partition ?? slurmDefaultPartition)}${port ? `，隧道端口 ${port}` : ""}；立即可在作业选卡中选用`,
              }
        );
        // The new node card comes from the fleet snapshot: refresh it now instead of waiting for SSE.
        if (mountedRef.current) await Promise.all([load(), refreshSnapshot().catch(() => undefined)]);
      } catch (err) {
        toast.push({ tone: "crit", text: `${inst.name} 接入 Slurm 失败`, detail: errorText(err) });
      } finally {
        setSlurmBusy(key, false);
        endOp(inst);
      }
    },
    [beginOp, endOp, load, refreshSnapshot, setSlurmBusy, slurmDefaultPartition]
  );

  /** Only after the dialog's explicit confirmation: dismissing it never reaches this. */
  const confirmDetach = async () => {
    const target = detachTarget;
    if (!target) return;
    const { inst: asked, att } = target;
    const key = instKey(asked);
    // The row as listed now (it may have been shut down while the dialog was open).
    const inst = instances.find((i) => instKey(i) === key) ?? asked;
    // Undo = attach again under the same name and partition, offered only where 接入 Slurm itself
    // would be (same pure rule as the row button): never on an off / no-GPU / failed instance, nor
    // once the Hub stops allowing attaches.
    const canUndo = canAttachToSlurm(inst, null, slurm);
    if (!beginOp(inst)) return;
    setSlurmBusy(key, true);
    try {
      const res = await api.detachCloudSlurm(String(inst.provider), inst.id);
      const node = res.nodeName || att.nodeName || inst.name;
      if (mountedRef.current) {
        setSlurm((prev) => withSlurmAttachment(prev, { ...(res.attachment ?? att), status: "detached" }));
        setDetachTarget(null);
      }
      toast.push({
        tone: "ok",
        text: `已移出 Slurm：${node}`,
        detail: inBillingLane(phaseOfInstance(inst))
          ? "SSH 隧道已停止，节点已移除；云实例仍在运行并计费"
          : "SSH 隧道已停止，节点已移除；云实例的开关机状态不变",
        action: canUndo
          ? { label: "撤销", run: () => void attachSlurm(inst, { nodeName: att.nodeName, partition: att.partition }) }
          : undefined,
      });
      if (mountedRef.current) await Promise.all([load(), refreshSnapshot().catch(() => undefined)]);
    } catch (err) {
      toast.push({ tone: "crit", text: `${att.nodeName || inst.name} 移出 Slurm 失败`, detail: errorText(err) });
    } finally {
      setSlurmBusy(key, false);
      endOp(inst);
    }
  };

  const slurmIndex = useMemo(() => indexSlurmAttachments(slurm?.attachments), [slurm]);

  const configuredById = useMemo(
    () => Object.fromEntries(providers.map((p) => [String(p.id), p.configured])) as Record<string, boolean | undefined>,
    [providers]
  );

  const lanes = useMemo(() => {
    const billing = instances.filter((i) => inBillingLane(phaseOfInstance(i)));
    const off = instances.filter((i) => !inBillingLane(phaseOfInstance(i)));
    return { billing, off };
  }, [instances]);

  const burn = useMemo(() => burnByCurrency(lanes.billing), [lanes.billing]);
  const noGpuBurn = useMemo(() => noGpuBurnByCurrency(lanes.billing), [lanes.billing]);
  const burning = burn.some(([, v]) => v > 0);
  const noGpuCount = lanes.billing.filter((i) => phaseOfInstance(i) === "nogpu").length;

  const laneProps = {
    busyIds,
    isAdmin,
    capsById,
    configuredById,
    sshLookups,
    onPower: power,
    onRelease: setReleaseTarget,
    onLookupSsh: lookupSsh,
    slurm,
    slurmIndex,
    slurmBusyIds,
    onAttachSlurm: attachSlurm,
    onDetachSlurm: (inst: CloudInstance, att: CloudSlurmAttachment) => setDetachTarget({ inst, att }),
  };

  // Google Colab has its own dedicated ColabPanel below; keep the 3-column grid focused on VM billing providers.
  const billingProviders = useMemo(
    () => providers.filter((p) => String(p.id).toLowerCase() !== "colab"),
    [providers]
  );

  return (
    <div className="space-y-5" data-testid="cloud-page">
      {/* ── Providers ────────────────────────────────────────── */}
      <section aria-label="云厂商" className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {(billingProviders.length ? billingProviders : loaded ? [] : PLACEHOLDER).map((p) => (
          <ProviderCard
            key={String(p.id)}
            p={p}
            state={providerStates[String(p.id)]}
            wallet={wallets[String(p.id)]}
            instances={instances.filter((i) => i.provider === p.id)}
          />
        ))}
      </section>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
          <span className="min-w-0 break-words">云算力接口读取失败：{error}</span>
        </div>
      )}

      {/* ── Burn line ────────────────────────────────────────── */}
      <div
        data-testid="cloud-burn"
        className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-line bg-surface px-4 py-3 shadow-card"
      >
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-1">
          <span className="text-[11.5px] text-ink-3">当前 GPU 计费</span>
          <span
            className={cn(
              "min-w-0 break-words text-[22px] font-semibold leading-none tabular-nums",
              burning ? "text-ink" : "text-ink-3"
            )}
          >
            {moneyList(burn)}
          </span>
          <span className="text-[11.5px] text-ink-3">/ 小时</span>
        </div>
        <span className="hidden h-6 w-px bg-line-strong sm:block" aria-hidden="true" />
        <div className="min-w-0 text-[12px] text-ink-3">
          <span className="tabular-nums text-ink-2">{lanes.billing.length - noGpuCount}</span> 台计费中，照此运行 24 小时约{" "}
          <span className="tabular-nums text-ink-2">{moneyList(scaleTotals(burn, 24))}</span>
          {noGpuCount > 0 && (
            <span className="text-ink-4" data-testid="cloud-burn-nogpu">
              ；另有 <span className="tabular-nums text-ink-2">{noGpuCount}</span> 台无卡运行（
              {noGpuBurn.length > 0 && (
                <>
                  约 <span className="tabular-nums text-ink-2">{moneyList(noGpuBurn)}</span>/时，
                </>
              )}
              不计入 GPU 计费）
            </span>
          )}
        </div>
        <span className="ml-auto flex items-center gap-2">
          <span className="text-[11px] text-ink-4">每 20 秒刷新</span>
          <Button
            size="xs"
            variant="ghost"
            icon={RefreshCw}
            iconClassName={refreshing ? "opacity-40" : undefined}
            onClick={() => void load()}
            disabled={refreshing}
          >
            刷新
          </Button>
        </span>
      </div>

      {/* ── Lanes: billing vs stopped ─────────────────────────── */}
      <InstanceLane
        title="运行中"
        hint="计费中，关机即停止 GPU 计费"
        tone="billing"
        items={lanes.billing}
        empty={loaded ? "没有计费中的实例" : "正在读取实例…"}
        {...laneProps}
      />
      <InstanceLane
        title="已关机 / 其他"
        hint="不计 GPU 费用，数据盘可能仍按量计费"
        tone="off"
        items={lanes.off}
        empty="没有已关机的实例"
        {...laneProps}
      />

      {/* ── SCNet BW1000 HPC / Slurm + efile: own poll; nothing at all on a Hub without the routes ── */}
      <ScnetHpcPanel user={ctx.user} visible={visible} manualPaused={manualPaused} />

      {/* ── Google Colab: own poll, own sessions / jobs; nothing at all on a Hub without the module ── */}
      <ColabPanel user={ctx.user} serverOffsetMs={ctx.serverOffsetMs} visible={visible} manualPaused={manualPaused} />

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
        busy={releaseTarget !== null && busyIds.has(instKey(releaseTarget))}
        onConfirm={() => void confirmRelease()}
        onClose={() => setReleaseTarget(null)}
      />

      <SlurmDetachDialog
        target={detachTarget}
        fallbackPartition={slurm?.partition}
        busy={detachTarget !== null && slurmBusyIds.has(instKey(detachTarget.inst))}
        onConfirm={() => void confirmDetach()}
        onClose={() => setDetachTarget(null)}
      />
    </div>
  );
};

/**
 * 移出 Slurm asks first (shared Radix dialog): what stops, what is removed, and — the question every
 * admin has — that the cloud VM keeps running and billing. Dismissing (保留 / Esc / overlay / ✕)
 * sends nothing; only 移出 Slurm POSTs `{ confirm: true }`.
 */
function SlurmDetachDialog({
  target,
  fallbackPartition,
  busy,
  onConfirm,
  onClose,
}: {
  target: DetachTarget | null;
  fallbackPartition: string | undefined;
  busy: boolean;
  onConfirm: () => void;
  onClose: () => void;
}) {
  const att = target?.att;
  const partition = slurmPartitionOf(att, fallbackPartition);
  const port = att ? slurmPortText(att) : null;
  return (
    <Dialog open={target !== null} onClose={busy ? () => {} : onClose} className="max-w-[480px]" testId="cloud-slurm-detach-dialog">
      {target && att && (
        <>
          <div className="flex items-start gap-3">
            <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-warn/10 ring-1 ring-inset ring-warn/25">
              <Unplug className="size-[18px] text-warn" />
            </span>
            <div className="min-w-0 flex-1">
              <DialogTitle className="break-words text-[15px] font-semibold tracking-[-0.01em] text-ink [overflow-wrap:anywhere]">
                将 {target.inst.name} 移出 Slurm？
              </DialogTitle>
              <p className="mt-1 text-[12.5px] text-ink-3">确认后立即生效，之后可随时重新接入</p>
            </div>
            <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} disabled={busy} aria-label="关闭（Esc）" />
          </div>

          <ul className="mt-4 space-y-2.5 text-[12.5px] leading-snug text-ink-2" data-testid="cloud-slurm-detach-effects">
            <li className="flex min-w-0 items-start gap-2">
              <Unplug className="mt-px size-3.5 shrink-0 text-warn" />
              <span className="min-w-0">
                停止 Hub 到该实例的 SSH 隧道
                {port && (
                  <>
                    （端口 <span className="font-mono tabular-nums text-ink">{port}</span>）
                  </>
                )}
              </span>
            </li>
            <li className="flex min-w-0 items-start gap-2">
              <Network className="mt-px size-3.5 shrink-0 text-warn" />
              <span className="min-w-0 [overflow-wrap:anywhere]">
                从分区 <span className="font-mono text-ink">{partition}</span> 和节点监控中移除节点{" "}
                <span className="font-mono text-ink">{att.nodeName || "—"}</span>，移出前请确认该节点上没有正在运行的作业
              </span>
            </li>
            <li className="flex min-w-0 items-start gap-2">
              <Wallet className="mt-px size-3.5 shrink-0 text-ink-3" />
              <span className="min-w-0">
                <b className="font-medium text-ink">不会关机</b>：云实例继续运行并按量计费
              </span>
            </li>
          </ul>

          <div className="mt-5 flex flex-wrap items-center justify-end gap-2">
            <Button variant="ghost" size="md" onClick={onClose} disabled={busy} data-testid="cloud-slurm-detach-keep">
              保留
            </Button>
            <Button
              variant="danger"
              size="md"
              icon={Unplug}
              iconClassName={busy ? "opacity-40" : undefined}
              onClick={onConfirm}
              disabled={busy}
              data-testid="cloud-slurm-detach-confirm"
            >
              {busy ? "移出中…" : "移出 Slurm"}
            </Button>
          </div>
        </>
      )}
    </Dialog>
  );
}

const SLURM_TONE: Record<SlurmTone, { box: string; text: string }> = {
  accent: { box: "bg-accent/[0.05] ring-accent/20", text: "text-accent" },
  warn: { box: "bg-warn/[0.05] ring-warn/25", text: "text-warn" },
  crit: { box: "bg-crit/[0.05] ring-crit/25", text: "text-crit" },
  standby: { box: "bg-surface-2 ring-line", text: "text-ink-3" },
};

/**
 * The instance's Slurm membership, apart from billing: a tinted strip (status label + icon, then the
 * node name, partition and tunnel port as separate labelled tokens) so "which Slurm node is this VM"
 * reads at a glance. Spans the whole row on desktop; sits under the billing status on phones.
 */
function SlurmStrip({ att, fallbackPartition }: { att: CloudSlurmAttachment; fallbackPartition: string | undefined }) {
  const meta = slurmStatusMeta(att.status);
  const tone = SLURM_TONE[meta.tone];
  const partition = slurmPartitionOf(att, fallbackPartition);
  const port = slurmPortText(att);
  return (
    <div
      data-testid="cloud-slurm-badge"
      data-status={att.status}
      data-node={att.nodeName}
      title={`${meta.label}：${slurmSummary(att, fallbackPartition)}`}
      className={cn(
        "flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-2.5 py-1.5 text-[11.5px] ring-1 ring-inset lg:order-last lg:col-span-full",
        tone.box
      )}
    >
      <span className={cn("inline-flex shrink-0 items-center gap-1.5 font-medium", tone.text)}>
        <Network className="size-3.5 shrink-0" />
        {meta.label}
      </span>
      <span className="min-w-0 font-mono text-ink [overflow-wrap:anywhere]" data-testid="cloud-slurm-node">
        {att.nodeName || "—"}
      </span>
      <span className="inline-flex shrink-0 items-center gap-1 text-ink-3">
        分区
        <span className="font-mono text-ink-2" data-testid="cloud-slurm-partition">
          {partition}
        </span>
      </span>
      {port && (
        <span className="inline-flex shrink-0 items-center gap-1 text-ink-3">
          隧道端口
          <span className="font-mono tabular-nums text-ink-2" data-testid="cloud-slurm-port">
            {port}
          </span>
        </span>
      )}
      {att.status === "error" && att.lastError && (
        <span className="line-clamp-2 w-full min-w-0 break-words text-[11px] text-crit [overflow-wrap:anywhere]" title={att.lastError}>
          {att.lastError}
        </span>
      )}
    </div>
  );
}

const PLACEHOLDER: CloudProviderStatus[] = [
  { id: "autodl", name: "AutoDL", configured: false, enabled: true },
  { id: "scnet", name: "SCNet", configured: false, enabled: true },
  { id: "mornai", name: "MornAI", configured: false, enabled: true },
];

function ProviderCard({
  p,
  state,
  wallet,
  instances,
}: {
  p: CloudProviderStatus;
  state: CloudProviderState | undefined;
  wallet: CloudWallet | undefined;
  instances: CloudInstance[];
}) {
  const running = instances.filter((i) => inBillingLane(phaseOfInstance(i))).length;
  const mock = instances.filter((i) => i.mock).length;
  const burn = burnByCurrency(instances);
  const caps: Partial<Capabilities> = p.capabilities ?? {};
  // Only what the UI actually offers: there is no bill viewer, so no "账单" claim.
  const capTags = [
    caps.power ? "开关机" : null,
    caps.nonGpu ? "无卡开机" : null,
    caps.release ? "释放" : null,
    caps.billing ? "钱包余额" : null,
  ].filter((x): x is string => x !== null);
  const listError = state?.error?.trim() || "";
  const regionErrors = regionErrorList(state?.regionErrors);
  const walletError = (wallet?.error || "").trim();
  const status = providerStatusMeta(p);
  const statusTone: DotTone =
    status.state === "disabled" ? "off" : listError ? "crit" : regionErrors.length || walletError ? "warn" : status.state === "ready" ? "ok" : "standby";
  const balance =
    p.configured && wallet && !walletError && wallet.balance !== null && wallet.balance !== undefined
      ? money(wallet.balance, wallet.currency)
      : "—";

  return (
    <article
      data-testid="provider-card"
      data-provider={String(p.id)}
      className="flex min-w-0 flex-col rounded-xl border border-line bg-surface p-3.5 shadow-card"
    >
      <header className="flex min-w-0 items-center gap-2">
        <StatusDot tone={statusTone} />
        <span className="min-w-0 truncate text-[13.5px] font-semibold text-ink" title={p.name}>
          {PROVIDER_SHORT[String(p.id)] ?? p.name ?? String(p.id)}
        </span>
        <span
          data-testid="provider-state"
          data-state={status.state}
          className={cn("ml-auto shrink-0 text-[11px] font-medium", status.state === "ready" ? "text-ok" : "text-ink-3")}
        >
          {status.label}
        </span>
      </header>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <Readout label="余额" icon={Wallet} title={walletError ? `余额读取失败：${walletError}` : wallet?.message}>
          {balance}
        </Readout>
        <Readout label="实例">
          <span className="text-ink">{running}</span>
          <span className="text-ink-4"> / {instances.length}</span>
        </Readout>
        <Readout label="每小时" title={burn.length > 1 ? moneyList(burn) : undefined}>
          {moneyList(burn)}
        </Readout>
      </div>

      <p
        data-testid="provider-detail"
        className="mt-2.5 line-clamp-2 min-h-[2.4em] text-[11px] leading-[1.2] text-ink-3"
        title={status.title}
      >
        {status.state === "ready" && capTags.length ? `支持 ${capTags.join("、")}` : status.detail}
      </p>

      {(listError || regionErrors.length > 0 || walletError) && (
        <ul className="mt-2 space-y-1" data-testid="provider-issues">
          {listError && <Issue tone="crit" text={`实例读取失败：${listError}`} />}
          {regionErrors.length > 0 && (
            <Issue
              tone="warn"
              text={regionErrors.length === 1 ? `区域读取失败：${regionErrors[0]}` : `${regionErrors.length} 个区域读取失败：${regionErrors[0]} 等`}
              title={regionErrors.join("\n")}
            />
          )}
          {walletError && <Issue tone="warn" text={`余额读取失败：${walletError}`} />}
        </ul>
      )}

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

function Issue({ tone, text, title }: { tone: "crit" | "warn"; text: string; title?: string }) {
  return (
    <li data-testid="provider-issue" data-tone={tone} className="flex min-w-0 items-start gap-1.5 text-[11px] leading-snug text-ink-2" title={title ?? text}>
      <TriangleAlert className={cn("mt-px size-3 shrink-0", tone === "crit" ? "text-crit" : "text-warn")} />
      <span className="line-clamp-2 min-w-0 break-words [overflow-wrap:anywhere]">{text}</span>
    </li>
  );
}

function Readout({
  label,
  icon: Icon,
  title,
  children,
}: {
  label: string;
  icon?: React.ComponentType<{ className?: string }>;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="min-w-0" title={title}>
      <div className="flex items-center gap-1 text-[10.5px] text-ink-4">
        {Icon && <Icon className="size-3" />}
        {label}
      </div>
      <div className="mt-0.5 truncate text-[14px] font-semibold tabular-nums text-ink-2">{children}</div>
    </div>
  );
}

interface LaneSharedProps {
  busyIds: ReadonlySet<string>;
  isAdmin: boolean;
  capsById: CapsById;
  configuredById: Record<string, boolean | undefined>;
  sshLookups: Record<string, SshLookup>;
  onPower: (inst: CloudInstance, action: CloudPowerAction) => void;
  onRelease: (inst: CloudInstance) => void;
  onLookupSsh: (inst: CloudInstance) => void;
  /** null = a Hub without the cloud-to-Slurm routes: no badge, no button. */
  slurm: CloudSlurmAttachmentsResponse | null;
  slurmIndex: ReadonlyMap<string, CloudSlurmAttachment>;
  slurmBusyIds: ReadonlySet<string>;
  onAttachSlurm: (inst: CloudInstance) => void;
  onDetachSlurm: (inst: CloudInstance, att: CloudSlurmAttachment) => void;
}

const OFF_COLLAPSE_THRESHOLD = 6;
const OFF_PREVIEW_COUNT = 5;

function InstanceLane({
  title,
  hint,
  tone,
  items,
  empty,
  busyIds,
  isAdmin,
  capsById,
  configuredById,
  sshLookups,
  onPower,
  onRelease,
  onLookupSsh,
  slurm,
  slurmIndex,
  slurmBusyIds,
  onAttachSlurm,
  onDetachSlurm,
}: LaneSharedProps & {
  title: string;
  hint: string;
  tone: "billing" | "off";
  items: CloudInstance[];
  empty: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const collapsible = tone === "off" && items.length > OFF_COLLAPSE_THRESHOLD;
  const visibleItems = collapsible && !expanded ? items.slice(0, OFF_PREVIEW_COUNT) : items;
  const hiddenCount = items.length - visibleItems.length;

  return (
    <section aria-label={title} data-lane={tone} className="overflow-hidden rounded-xl border border-line bg-surface shadow-card">
      {/* "Not billing" = a small hatched swatch beside the title — never a pattern under the hint text. */}
      <header className={cn("flex items-center gap-2 border-b border-line px-4 py-2.5", tone === "off" && "bg-surface-2/60")}>
        {tone === "billing" ? (
          <StatusDot tone="ok" />
        ) : (
          <span
            aria-hidden="true"
            data-testid="lane-off-swatch"
            className="hatch size-3 shrink-0 rounded-[3px] bg-surface-2 ring-1 ring-inset ring-line-strong"
          />
        )}
        <h2 className="shrink-0 text-[13px] font-semibold text-ink">{title}</h2>
        <span className="text-[11.5px] tabular-nums text-ink-3">{items.length}</span>
        <span className="ml-auto min-w-0 truncate text-[11px] text-ink-4">{hint}</span>
      </header>
      {items.length === 0 ? (
        <div className="m-3 rounded-lg border border-dashed border-line-strong py-6 text-center text-[12px] text-ink-4">{empty}</div>
      ) : (
        <>
          <ul className="divide-y divide-line">
            {visibleItems.map((inst) => {
              const key = instKey(inst);
              const pid = String(inst.provider);
              const att = slurm ? slurmAttachmentOf(slurmIndex, inst) : null;
              return (
                <InstanceRow
                  key={key}
                  inst={inst}
                  busy={busyIds.has(key)}
                  isAdmin={isAdmin}
                  caps={capsById[pid]}
                  configured={configuredById[pid] !== false}
                  lookup={sshLookups[key]}
                  onPower={onPower}
                  onRelease={onRelease}
                  onLookupSsh={onLookupSsh}
                  slurmAtt={att}
                  slurmPartition={slurm?.partition}
                  canAttachSlurm={isAdmin && canAttachToSlurm(inst, att, slurm)}
                  canDetachSlurm={isAdmin && canDetachFromSlurm(att)}
                  slurmBusy={slurmBusyIds.has(key)}
                  onAttachSlurm={onAttachSlurm}
                  onDetachSlurm={onDetachSlurm}
                />
              );
            })}
          </ul>
          {collapsible && (
            <div className="border-t border-line bg-surface-2/40 px-4 py-2 text-center">
              <button
                type="button"
                data-testid="lane-off-toggle"
                onClick={() => setExpanded((v) => !v)}
                className="inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[12px] font-medium text-ink-2 transition-colors hover:bg-surface-3 hover:text-ink"
              >
                {expanded ? (
                  <>
                    <ChevronUp className="size-3.5" />
                    收起
                  </>
                ) : (
                  <>
                    <ChevronDown className="size-3.5" />
                    展开其余 {hiddenCount} 台
                  </>
                )}
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}

const ROW_GRID = "lg:grid-cols-[minmax(13rem,1.4fr)_minmax(8rem,0.8fr)_6.5rem_minmax(14rem,1.3fr)_auto]";

function InstanceRow({
  inst,
  busy,
  isAdmin,
  caps,
  configured,
  lookup,
  onPower,
  onRelease,
  onLookupSsh,
  slurmAtt,
  slurmPartition,
  canAttachSlurm,
  canDetachSlurm,
  slurmBusy,
  onAttachSlurm,
  onDetachSlurm,
}: {
  inst: CloudInstance;
  busy: boolean;
  isAdmin: boolean;
  /** Provider capabilities; undefined = unknown (provider list not loaded) → only the generic actions. */
  caps: Partial<Capabilities> | undefined;
  configured: boolean;
  lookup: SshLookup | undefined;
  onPower: (inst: CloudInstance, action: CloudPowerAction) => void;
  onRelease: (inst: CloudInstance) => void;
  onLookupSsh: (inst: CloudInstance) => void;
  /** Active Slurm attachment (attached / attaching / error), or null. */
  slurmAtt: CloudSlurmAttachment | null;
  slurmPartition: string | undefined;
  canAttachSlurm: boolean;
  canDetachSlurm: boolean;
  slurmBusy: boolean;
  onAttachSlurm: (inst: CloudInstance) => void;
  onDetachSlurm: (inst: CloudInstance, att: CloudSlurmAttachment) => void;
}) {
  const phase = phaseOfInstance(inst);
  const meta = PHASE_META[phase];
  const provider = String(inst.provider);
  const live = inBillingLane(phase);
  const listedCmd = sshCommandOf(inst.ssh ?? null);
  const listedHint = listedCmd ? null : webTerminalHint(inst.ssh ?? null);
  const locked = Boolean(inst.mock);
  const noGpu = phase === "nogpu";
  const noGpuPrice = noGpu ? noGpuHourlyOf(inst) : null;
  // No-GPU mode mounts no card: the spec must not read as N active GPUs.
  const gpu = `${(inst.gpuName || "GPU").trim()}${inst.gpuCount ? ` ×${inst.gpuCount}` : ""}${noGpu ? "（无卡）" : ""}`;

  const canPower = caps?.power !== false;
  // AutoDL Pro rejects `non_gpu` with HTTP 400: never offer it there.
  const canNonGpu = canNonGpuOf(caps, inst);
  const canRelease = caps?.release !== false;
  // One action at a time per instance: power / release never run alongside 接入 / 移出 Slurm.
  const rowBusy = busy || slurmBusy;
  const blockedWhy = locked
    ? "模拟实例不可操作"
    : !configured
      ? "未配置该厂商的访问凭据"
      : slurmBusy
        ? "Slurm 操作进行中…"
        : busy
          ? "处理中…"
          : null;
  const disabled = blockedWhy !== null;
  // A power / release in flight blocks the Slurm buttons too (their own in-flight text wins).
  const slurmBlockedWhy = busy && !slurmBusy ? "开关机 / 释放处理中，稍后再操作 Slurm" : null;
  const showLookup = live && !locked && !listedCmd && !lookup?.cmd;

  return (
    <li
      data-testid="cloud-instance"
      data-instance-id={inst.id}
      data-phase={phase}
      className={cn("grid grid-cols-1 gap-x-4 gap-y-2 px-4 py-3 lg:items-center", ROW_GRID)}
    >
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
        <div className="flex min-w-0 items-center gap-1.5">
          <Cpu className="size-3.5 shrink-0 text-ink-4" />
          <span className={cn("truncate", noGpu && "text-ink-3")} title={noGpu ? "无卡模式：只开 CPU，未挂载 GPU" : undefined}>
            {gpu}
          </span>
        </div>
        {inst.region && (
          <div className="flex min-w-0 items-center gap-1.5 text-[11px] text-ink-3 lg:mt-0.5">
            <MapPin className="size-3 shrink-0 text-ink-4" />
            <span className="truncate">{inst.region}</span>
          </div>
        )}
      </div>

      <div className="flex items-center gap-3 lg:block">
        <div className="flex items-center gap-1.5 text-[12px]">
          <StatusDot tone={meta.tone} size="xs" />
          <span className={phase === "billing" ? "text-ok" : phase === "failed" ? "text-crit" : "text-ink-3"} title={inst.status}>
            {meta.label}
          </span>
        </div>
        <div className="text-[12px] tabular-nums text-ink-2 lg:mt-0.5">
          {noGpu ? (
            noGpuPrice !== null ? (
              <span
                data-testid="cloud-nogpu-price"
                title={`无卡模式按厂商无卡价格计费${inst.gpuHourlyPrice ? `，有卡单价 ${money(inst.gpuHourlyPrice, inst.currency)}/h 不适用` : ""}`}
              >
                {money(noGpuPrice, inst.currency)}
                <span className="text-ink-4"> /h</span>
              </span>
            ) : (
              <span className="text-ink-4" title="无卡模式只开 CPU，按厂商无卡价格计费，不计 GPU 单价">
                无卡价
              </span>
            )
          ) : inst.hourlyPrice ? (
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

      {slurmAtt && <SlurmStrip att={slurmAtt} fallbackPartition={slurmPartition} />}

      <div className="min-w-0" data-testid="cloud-ssh">
        {listedCmd || lookup?.cmd ? (
          <div className="min-w-0">
            <CopyField value={(listedCmd || lookup?.cmd) as string} copyLabel="复制 SSH" />
            {!listedCmd && lookup?.hasPassword && <p className="mt-1 text-[11px] text-ink-4">该实例使用密码登录，密码请在厂商控制台查看</p>}
          </div>
        ) : (
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            {listedHint || lookup?.hint ? (
              <span
                className="inline-flex min-w-0 items-center gap-1.5 text-[11.5px] text-ink-3"
                title="该实例未返回 SSH 地址，可在厂商控制台的 Web 终端登录"
              >
                <CloudCog className="size-3.5 shrink-0 text-ink-4" />
                <span className="truncate">仅 Web 终端（{listedHint || lookup?.hint}）</span>
              </span>
            ) : !showLookup ? (
              <span className="inline-flex items-center gap-1.5 text-[11.5px] text-ink-4">
                <CircleDashed className="size-3.5" />
                {live ? "SSH 信息待返回" : "开机后提供 SSH"}
              </span>
            ) : null}
            {showLookup && (
              <Button
                size="xs"
                variant="ghost"
                icon={KeyRound}
                iconClassName={lookup?.loading ? "opacity-40" : undefined}
                disabled={lookup?.loading}
                onClick={() => onLookupSsh(inst)}
                data-testid="cloud-ssh-lookup"
                className="ring-1 ring-inset ring-line"
                title="向厂商查询该实例的 SSH 地址"
              >
                {lookup?.loading ? "查询中…" : lookup?.error ? "重新获取 SSH" : "获取 SSH"}
              </Button>
            )}
            {lookup?.error && (
              <span className="w-full min-w-0 break-words text-[11px] text-crit [overflow-wrap:anywhere]">{lookup.error}</span>
            )}
          </div>
        )}
      </div>

      {isAdmin ? (
        <div className="flex flex-wrap items-center justify-start gap-1.5 lg:justify-end" aria-busy={rowBusy || undefined}>
          {/* 接入 / 移出 Slurm toggle in one place; billing actions follow. */}
          {canAttachSlurm && (
            <Button
              size="xs"
              variant="secondary"
              icon={Network}
              iconClassName={rowBusy ? "opacity-40" : undefined}
              disabled={rowBusy}
              onClick={() => onAttachSlurm(inst)}
              data-testid="cloud-slurm-attach"
              title={
                slurmBusy
                  ? "正在接入 Slurm…"
                  : (slurmBlockedWhy ??
                    `注册为 Slurm 节点（分区 ${slurmPartitionOf(slurmAtt, slurmPartition)}）：立即出现在节点监控与作业选卡，云实例计费不变`)
              }
            >
              {slurmBusy ? "接入中…" : slurmAttachLabel(slurmAtt)}
            </Button>
          )}
          {canDetachSlurm && slurmAtt && (
            <Button
              size="xs"
              variant="ghost"
              icon={Unplug}
              iconClassName={rowBusy ? "opacity-40" : undefined}
              disabled={rowBusy}
              onClick={() => onDetachSlurm(inst, slurmAtt)}
              data-testid="cloud-slurm-detach"
              className="ring-1 ring-inset ring-line"
              title={
                slurmBusy ? "处理中…" : (slurmBlockedWhy ?? "停止 SSH 隧道，把节点移出 Slurm 与节点监控（需确认，不会关机）")
              }
            >
              {slurmBusy ? "处理中…" : "移出 Slurm"}
            </Button>
          )}
          {canPower &&
            (phase === "off" || phase === "failed" ? (
              <Button
                size="xs"
                variant="secondary"
                icon={Play}
                iconClassName={rowBusy ? "opacity-40" : undefined}
                disabled={disabled}
                onClick={() => onPower(inst, "on")}
                title={blockedWhy ?? "开机（开始计费）"}
              >
                开机
              </Button>
            ) : (
              <Button
                size="xs"
                variant="secondary"
                icon={Power}
                iconClassName={rowBusy ? "opacity-40" : undefined}
                disabled={disabled || phase === "transition"}
                onClick={() => onPower(inst, "off")}
                title={blockedWhy ?? (phase === "transition" ? "状态切换中，稍后再操作" : "关机（停止 GPU 计费，可撤销）")}
              >
                关机
              </Button>
            ))}
          {canNonGpu && (phase === "off" || phase === "failed") && (
            <Button
              size="xs"
              variant="ghost"
              icon={Cpu}
              iconClassName={rowBusy ? "opacity-40" : undefined}
              disabled={disabled}
              onClick={() => onPower(inst, "non_gpu")}
              title={blockedWhy ?? "无卡模式开机：只开 CPU，用于拷数据 / 装环境，按无卡价格计费"}
              className="ring-1 ring-inset ring-line"
            >
              无卡开机
            </Button>
          )}
          {canRelease && (
            <Button
              size="xs"
              variant="danger"
              icon={Trash2}
              iconClassName={rowBusy ? "opacity-40" : undefined}
              disabled={disabled}
              onClick={() => onRelease(inst)}
              title={blockedWhy ?? "释放实例（需二次确认，不可恢复）"}
            >
              释放
            </Button>
          )}
          {!canPower && !canNonGpu && !canRelease && <span className="text-[11px] text-ink-4">厂商不支持远程操作</span>}
        </div>
      ) : (
        <span className="text-[11px] text-ink-4">只读</span>
      )}
    </li>
  );
}
