import React, { memo, useCallback, useEffect, useRef, useState } from "react";
import {
  CircleCheck,
  CircleMinus,
  Plus,
  RefreshCw,
  Search,
  Server,
  ShieldCheck,
  Trash2,
  TriangleAlert,
  UserCheck,
  Users,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill, type PillTone } from "../../components/ui/Pill";
import { toast } from "../../components/ui/Toast";
import { api, ApiError, errorText } from "../../lib/api";
import type { AccountBinding, AuthUser, ProbeNodeUidResult } from "../../types";
import {
  ALL_NODES,
  BINDING_UID_HINT,
  bindingNodeName,
  bindingProbeNodeId,
  MIN_BINDING_UID,
  parseBindingUid,
  type BindingNodeOption,
} from "./system-model";

const NO_NODES: ReadonlyArray<BindingNodeOption> = Object.freeze([]);

type LoadState =
  | { kind: "loading" }
  | { kind: "ready"; bindings: AccountBinding[] }
  | { kind: "absent" }
  | { kind: "error"; message: string };

const ABSENT_STATUSES = new Set([404, 405, 501]);

const INPUT_CLS =
  "h-8 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

function hubBadge(b: Pick<AccountBinding, "hubStatus" | "hubLocalUser" | "uid">): {
  tone: PillTone;
  label: string;
  title: string;
} {
  switch (b.hubStatus) {
    case "ok":
      return {
        tone: "ok",
        label: b.hubLocalUser ? `Hub 已就绪 (${b.hubLocalUser})` : "Hub 已就绪",
        title: `Hub 主机上已存在对应非系统账号 ${b.hubLocalUser || ""}`,
      };
    case "missing":
      return {
        tone: "warn",
        label: "Hub 缺占位号",
        title: "Hub 主机尚未创建该 UID 的 nologin 占位号，请复制右侧命令由管理员在 Hub 主机执行",
      };
    case "conflict":
      return {
        tone: "crit",
        label: b.hubLocalUser ? `UID 冲突 (${b.hubLocalUser})` : "UID 冲突",
        title: "该 UID 与 Hub 本机系统/服务账号冲突，请将计算节点该账号迁移至 2000+ 空闲 UID",
      };
    default:
      return {
        tone: "neutral",
        label: b.uid ? "待核验" : "未填 UID",
        title: "可点击「探测 UID」从目标节点自动读取真实 UID 并校验 Hub 占位号",
      };
  }
}

export const AccountBindingsCard = memo(function AccountBindingsCard({
  user,
  nodeOptions = NO_NODES,
  reloadKey = "",
}: {
  user: AuthUser | null;
  /**
   * Bindable nodes from `resolveBindingNodeOptions` (admin host config merged with the viewer+
   * snapshot; snapshot alone for everyone else). Pass a stable reference: the card is memoised.
   */
  nodeOptions?: ReadonlyArray<BindingNodeOption>;
  reloadKey?: string;
}) {
  const isAdmin = user?.role === "admin";
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [username, setUsername] = useState("");
  const [nodeId, setNodeId] = useState("*");
  const [serverUsername, setServerUsername] = useState("");
  const [uidText, setUidText] = useState("");
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<ProbeNodeUidResult | null>(null);
  const [saving, setSaving] = useState(false);
  const [target, setTarget] = useState<AccountBinding | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const mountedRef = useRef(true);
  const seqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (nodeId !== ALL_NODES && !nodeOptions.some((o) => o.id === nodeId)) {
      setNodeId(ALL_NODES);
    }
  }, [nodeId, nodeOptions]);

  const load = useCallback(() => {
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    const req = isAdmin ? api.listAccountBindings().then((r) => r.bindings) : api.getMyBindings().then((r) => r.bindings);
    req
      .then((bindings) => {
        if (current()) setState({ kind: "ready", bindings });
      })
      .catch((err: unknown) => {
        if (!current()) return;
        if (err instanceof ApiError && ABSENT_STATUSES.has(err.status)) setState({ kind: "absent" });
        else setState({ kind: "error", message: errorText(err) });
      });
  }, [isAdmin]);

  useEffect(() => {
    load();
  }, [load, reloadKey, user?.id]);

  const handleProbe = async () => {
    const cleanNode = nodeId.trim();
    const cleanServer = serverUsername.trim();
    if (!cleanNode || cleanNode === ALL_NODES || !cleanServer || probing) return;
    setProbing(true);
    try {
      // The binding key may be a Slurm node name; the probe resolves the node by its Hub id.
      const res = await api.probeBindingUid({ nodeId: bindingProbeNodeId(cleanNode, nodeOptions), serverUsername: cleanServer });
      if (!mountedRef.current) return;
      setProbeResult(res);
      setUidText(String(res.uid));
      toast.push({
        tone: res.hubStatus === "conflict" ? "crit" : "ok",
        text: `节点 ${cleanNode} 上 ${cleanServer} 的 UID 为 ${res.uid}`,
        detail:
          res.hubStatus === "conflict"
            ? `与 Hub 本地账号 ${res.hubLocalUser || ""} 冲突，建议在计算节点迁移至 2000+`
            : res.hubStatus === "missing"
              ? "Hub 尚无该 UID 占位号，保存后可复制创建命令"
              : "Hub 占位号已就绪",
      });
    } catch (err) {
      if (mountedRef.current) toast.push({ tone: "crit", text: "探测节点 UID 失败", detail: errorText(err) });
    } finally {
      if (mountedRef.current) setProbing(false);
    }
  };

  const handleSave = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const cleanUser = username.trim();
    const cleanNode = nodeId.trim() || ALL_NODES;
    const cleanServer = serverUsername.trim();
    if (!cleanUser || !cleanServer || saving) return;

    const uidParse = parseBindingUid(uidText);
    if (!uidParse.ok) {
      toast.push({ tone: "crit", text: uidParse.error });
      return;
    }
    const parsedUid = uidParse.uid;

    setSaving(true);
    try {
      await api.upsertAccountBinding({
        username: cleanUser,
        nodeId: cleanNode,
        serverUsername: cleanServer,
        uid: parsedUid,
      });
      if (!mountedRef.current) return;
      toast.push({ tone: "ok", text: `已绑定 ${cleanUser} → ${cleanNode} (${cleanServer})` });
      setUsername("");
      setServerUsername("");
      setUidText("");
      setProbeResult(null);
      load();
    } catch (err) {
      if (mountedRef.current) toast.push({ tone: "crit", text: "保存账号绑定失败", detail: errorText(err) });
    } finally {
      if (mountedRef.current) setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!target || deleting) return;
    setDeleting(true);
    try {
      await api.deleteAccountBinding({
        username: target.username,
        nodeId: target.nodeId,
        serverUsername: target.serverUsername,
      });
      if (!mountedRef.current) return;
      setConfirmOpen(false);
      toast.push({ tone: "ok", text: `已解除绑定 ${target.username} → ${target.nodeId}` });
      load();
    } catch (err) {
      if (mountedRef.current) toast.push({ tone: "crit", text: "解除绑定失败", detail: errorText(err) });
    } finally {
      if (mountedRef.current) setDeleting(false);
    }
  };

  if (state.kind === "absent") return null;

  const bindings = state.kind === "ready" ? state.bindings : [];

  return (
    <section
      data-testid="account-bindings"
      aria-labelledby="account-bindings-title"
      className="rounded-xl border border-line bg-surface shadow-card"
    >
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-3.5">
        <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
          <Users className="size-4 text-ink-3" />
        </span>
        <div className="min-w-0 flex-1">
          <h2 id="account-bindings-title" className="text-[14px] font-semibold text-ink">
            {isAdmin ? "用户与节点 UID 绑定" : "我的节点账号绑定"}
          </h2>
          <p className="text-[11.5px] leading-snug text-ink-3">
            {isAdmin
              ? "将平台认证账号映射到各计算节点的 Linux 用户名与 UID，并检查 Hub 占位号状态（不自动提权）"
              : "提交 Slurm 实验时自动切换为以下对应的节点 Linux 身份运行"}
          </p>
        </div>
        {state.kind === "ready" && (
          <Pill tone="neutral" icon={UserCheck}>
            {bindings.length} 条映射
          </Pill>
        )}
      </header>

      {isAdmin && (
        <div className="border-b border-line p-4">
          <form onSubmit={(e) => void handleSave(e)} className="grid grid-cols-1 gap-2.5 sm:grid-cols-12 sm:items-end">
            <div className="sm:col-span-3">
              <label className="mb-1 block text-[11.5px] text-ink-3">平台账号（Authelia / Key）</label>
              <input
                data-testid="binding-username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="如 alice"
                spellCheck={false}
                autoComplete="off"
                className={INPUT_CLS}
              />
            </div>
            <div className="sm:col-span-3">
              <label className="mb-1 block text-[11.5px] text-ink-3">目标节点</label>
              <select
                data-testid="binding-node"
                value={nodeId}
                onChange={(e) => {
                  setNodeId(e.target.value);
                  setProbeResult(null);
                }}
                className={INPUT_CLS}
              >
                <option value={ALL_NODES}>*（全节点统一账号）</option>
                {nodeOptions.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="sm:col-span-3">
              <label className="mb-1 block text-[11.5px] text-ink-3">节点 Linux 用户名</label>
              <div className="flex items-center gap-1.5">
                <input
                  data-testid="binding-server-user"
                  value={serverUsername}
                  onChange={(e) => {
                    setServerUsername(e.target.value);
                    setProbeResult(null);
                  }}
                  placeholder="如 alice"
                  spellCheck={false}
                  autoComplete="off"
                  className={INPUT_CLS}
                />
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  icon={Search}
                  disabled={nodeId === ALL_NODES || !serverUsername.trim() || probing}
                  onClick={() => void handleProbe()}
                  title={nodeId === ALL_NODES ? "请选择具体节点后再探测 UID" : "通过 SSH 在目标节点执行 id -u 探测真实 UID"}
                  data-testid="binding-probe-uid"
                >
                  {probing ? "探测中" : "探测 UID"}
                </Button>
              </div>
            </div>
            <div className="sm:col-span-2">
              <label className="mb-1 block text-[11.5px] text-ink-3">UID（可选）</label>
              <input
                data-testid="binding-uid"
                type="number"
                min={MIN_BINDING_UID}
                step={1}
                value={uidText}
                onChange={(e) => setUidText(e.target.value)}
                placeholder={BINDING_UID_HINT}
                title={`服务端只接受非系统 UID（${BINDING_UID_HINT}）`}
                className={`${INPUT_CLS} tabular-nums`}
              />
            </div>
            <div className="sm:col-span-1">
              <Button
                type="submit"
                size="sm"
                variant="primary"
                icon={Plus}
                disabled={!username.trim() || !serverUsername.trim() || saving}
                className="w-full"
                data-testid="binding-save"
              >
                {saving ? "保存中" : "绑定"}
              </Button>
            </div>
          </form>

          {probeResult && (
            <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-line bg-surface-2/60 px-3 py-2 text-[12px]">
              <span className="font-mono text-ink">
                {probeResult.nodeId}:{probeResult.serverUsername} → UID {probeResult.uid}
              </span>
              <Pill tone={hubBadge(probeResult).tone}>{hubBadge(probeResult).label}</Pill>
              {probeResult.createCommand && (
                <div className="ml-auto flex min-w-0 items-center gap-2">
                  <code className="truncate font-mono text-[11px] text-ink-2">{probeResult.createCommand}</code>
                  <CopyButton value={probeResult.createCommand} label="复制建号命令" />
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="p-4">
        {state.kind === "loading" ? (
          <div className="py-6 text-center text-[12px] text-ink-3">正在读取节点账号绑定…</div>
        ) : state.kind === "error" ? (
          <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3 py-2.5 text-[12px] text-ink-2">
            <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
            <span className="min-w-0 flex-1 break-words">读取失败：{state.message}</span>
            <Button size="xs" variant="secondary" icon={RefreshCw} onClick={load}>
              重试
            </Button>
          </div>
        ) : bindings.length === 0 ? (
          <div className="flex items-start gap-2 rounded-lg border border-dashed border-line-strong px-3 py-3 text-[12px] text-ink-3">
            <CircleMinus className="mt-px size-4 shrink-0 text-ink-4" />
            <span>
              {isAdmin
                ? "还没有配置任何节点账号映射，在上方填写平台账号、目标节点与 Linux 用户名即可绑定"
                : "管理员尚未为你绑定节点 Linux 账号"}
            </span>
          </div>
        ) : (
          <ul data-testid="binding-list" className="divide-y divide-line overflow-hidden rounded-lg ring-1 ring-inset ring-line">
            {bindings.map((b) => {
              const badge = hubBadge(b);
              const allNodes = b.nodeId === ALL_NODES;
              const nodeName = bindingNodeName(b.nodeId, nodeOptions);
              return (
                <li
                  key={`${b.username}:${b.nodeId}`}
                  className="flex flex-col gap-2 px-3 py-2.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[12.5px]">
                      <span className="font-medium text-ink">{b.username}</span>
                      <span className="text-ink-4">→</span>
                      <span data-testid="binding-node-name" className="inline-flex min-w-0 items-center gap-1 text-[12px] text-ink-2">
                        <Server className="size-3.5 shrink-0 text-ink-4" />
                        {allNodes ? (
                          "全部节点"
                        ) : (
                          <>
                            {nodeName && <span className="min-w-0 break-words">{nodeName}</span>}
                            <span className={nodeName ? "font-mono text-[11px] text-ink-4" : "font-mono"}>{b.nodeId}</span>
                          </>
                        )}
                      </span>
                      <span className="rounded bg-surface-2 px-1.5 py-0.5 font-mono text-[11.5px] text-ink ring-1 ring-inset ring-line">
                        {b.serverUsername}
                        {b.uid ? ` (UID ${b.uid})` : ""}
                      </span>
                      {isAdmin && (
                        <Pill tone={badge.tone} title={badge.title} icon={b.hubStatus === "ok" ? CircleCheck : undefined}>
                          {badge.label}
                        </Pill>
                      )}
                    </div>
                    {isAdmin && b.createCommand && (
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-ink-3">
                        <span className="font-mono [overflow-wrap:anywhere]">{b.createCommand}</span>
                        <CopyButton value={b.createCommand} label="复制建号命令" />
                      </div>
                    )}
                  </div>
                  {isAdmin && (
                    <div className="flex shrink-0 items-center justify-end">
                      <Button
                        size="xs"
                        variant="ghost"
                        icon={Trash2}
                        className="hover:text-crit"
                        onClick={() => {
                          setTarget(b);
                          setConfirmOpen(true);
                        }}
                      >
                        解绑
                      </Button>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
        {!isAdmin && (
          <div className="mt-2.5 flex items-center gap-1.5 text-[11.5px] text-ink-3">
            <ShieldCheck className="size-3.5 text-ink-4" />
            如需新增或修改节点账号绑定，请联系管理员。
          </div>
        )}
      </div>

      <ConfirmDialog
        open={confirmOpen}
        title={target ? `解除 ${target.username} 在 ${target.nodeId} 的绑定？` : "解除绑定？"}
        consequence="解除后，该用户后续向该节点提交 Slurm 作业时将无法再解析到此 Linux 账号。"
        confirmLabel="解除绑定"
        busy={deleting}
        onConfirm={() => void handleDelete()}
        onClose={() => setConfirmOpen(false)}
      />
    </section>
  );
});
