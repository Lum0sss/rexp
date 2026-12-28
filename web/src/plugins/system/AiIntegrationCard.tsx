import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Ban,
  Bot,
  ChevronDown,
  CircleCheck,
  CircleMinus,
  CircleX,
  Eye,
  FileText,
  Info,
  KeyRound,
  PenLine,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  TriangleAlert,
  UserRound,
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { toast } from "../../components/ui/Toast";
import { api, ApiError, errorText } from "../../lib/api";
import { formatAgo, formatTime, serverNow } from "../../lib/format";
import { collapse } from "../../lib/motion";
import { useCoarseClock } from "../../lib/use-clock";
import { cn } from "../../lib/utils";
import type { AiConfig, AiSkill, AiToolAccess, AiToolInfo, ApiKeyInfo, AuthUser } from "../../types";
import {
  claudeMcpCommand,
  cleanKeyName,
  EXPIRY_DAYS,
  isoMs,
  KEY_NAME_COUNTER_AT,
  KEY_NAME_MAX,
  keyAccess,
  keyExpiry,
  keyNameValid,
  keyRole,
  keyRoleLabel,
  keyUsable,
  type ExpiryChoice,
  type KeyAccess,
  type KeyExpiry,
} from "./api-keys-model";

// ─────────────────────────────────────────────────────────────────────────────
// Permission tiers — the same three roles the hub enforces in ai_mcp._execute_tool
// ─────────────────────────────────────────────────────────────────────────────

interface TierMeta {
  key: AiToolAccess;
  label: string;
  rule: string;
  icon: React.ComponentType<{ className?: string }>;
  /** Cell / swatch fill — the risk level, always paired with the icon and the label. */
  fill: string;
  iconTone: string;
}

const TIERS: TierMeta[] = [
  { key: "read", label: "只读", rule: "查看者即可调用", icon: Eye, fill: "bg-ok/50", iconTone: "text-ok" },
  {
    key: "write",
    label: "写入需确认",
    rule: "writer / 管理员，取消作业须二次确认",
    icon: PenLine,
    fill: "bg-warn/60",
    iconTone: "text-warn",
  },
  {
    key: "admin",
    label: "管理员",
    rule: "仅管理员，单卡撤下 / 恢复调度、共享存储配置、云卡接入 / 移出 Slurm",
    icon: ShieldCheck,
    fill: "bg-crit/50",
    iconTone: "text-crit",
  },
];

/** Never reachable from MCP by design (cloud power / release are not registered as tools). */
const FORBIDDEN = ["释放云实例", "云实例开关机"];

function tierOf(t: AiToolInfo): AiToolAccess {
  return t.access === "write" || t.access === "admin" ? t.access : "read";
}

/** Mirrors the hub: write = `writer` or `admin`, admin = admin only. Unknown user = no dimming. */
function tierAllowed(tier: AiToolAccess, role: string | undefined): boolean | null {
  if (!role) return null;
  if (tier === "read") return true;
  if (tier === "write") return role === "writer" || role === "admin";
  return role === "admin";
}

function roleText(role: string | undefined): string {
  if (role === "admin") return "你的角色：管理员，三层工具均可调用";
  if (role === "viewer") return "你的角色：查看者，仅只读工具可用";
  if (role === "writer") return "你的角色：writer，只读与写入工具可用";
  if (role) return `你的角色：${role}，仅只读工具可用`;
  return "按 Hub 认证角色逐次校验";
}

// ─────────────────────────────────────────────────────────────────────────────
// Client snippets
// ─────────────────────────────────────────────────────────────────────────────

type ClientId = "claude" | "codex" | "agy" | "skill";

function ClientLabel({ short, full }: { short: string; full: string }) {
  return (
    <>
      <span className="sm:hidden">{short}</span>
      <span className="hidden sm:inline">{full}</span>
    </>
  );
}

const CLIENT_OPTIONS: SegmentedOption<ClientId>[] = [
  { value: "claude", label: <ClientLabel short="Claude" full="Claude Code" />, title: "Claude Code（claude mcp add）" },
  { value: "codex", label: <ClientLabel short="Codex" full="Codex CLI" />, title: "Codex CLI（codex mcp add）" },
  { value: "agy", label: <ClientLabel short="agy" full="Antigravity" />, title: "Antigravity（agy）：mcpServers JSON" },
  { value: "skill", label: <ClientLabel short="Skill" full="动态 Skill" />, title: "安装当前集群的 rexp-cluster SKILL.md" },
];

const CLIENT_META: Record<ClientId, { kind: string; hint: string; pick: (c: AiConfig) => string }> = {
  claude: {
    kind: "终端命令",
    hint: "在终端执行一次即可，之后在 Claude Code 中输入 /mcp 能看到 rexp 及其工具",
    pick: (c) => c.clients.claude,
  },
  codex: {
    kind: "终端命令",
    hint: "在终端执行一次即可，新开的 Codex CLI 会话即可调用 rexp 工具",
    pick: (c) => c.clients.codex,
  },
  agy: {
    kind: "JSON 配置片段",
    hint: "合并进 Antigravity 的 MCP 服务器配置（mcpServers），保存后重新加载即生效",
    pick: (c) => c.clients.agy,
  },
  skill: {
    kind: "终端命令",
    hint: "把当前集群的动态 SKILL.md 装进 Claude Code 技能目录，集群有变化时重跑一次即可更新",
    pick: (c) => c.clients.skillInstall,
  },
};

// ─────────────────────────────────────────────────────────────────────────────
// Card
// ─────────────────────────────────────────────────────────────────────────────

type LoadState =
  | { kind: "loading" }
  | { kind: "ready"; config: AiConfig }
  | { kind: "disabled" }
  | { kind: "error"; message: string };

/**
 * "AI CLI 集成": where AI clients connect (the MCP endpoint, copy-ready), what they may do (every
 * tool the hub reports — 26 today: 13 read / 7 write / 6 admin; read incl. `zone_storage_info` and the SCNet
 * `scnet_hpc_queues` / `scnet_hpc_jobs` / `scnet_efile_ls`, write incl. `scnet_hpc_submit` / `scnet_hpc_cancel`,
 * admin incl. `zone_storage_update` / `zone_storage_reset` and the cloud-to-Slurm `cloud_slurm_attach` /
 * `cloud_slurm_detach` — as one cell each, grouped into the hub's three permission tiers, plus the actions that
 * are deliberately out of reach), and how to wire up each client (one snippet per client, copy
 * button always visible). The live SKILL.md is a collapsed preview — fetched only when opened.
 * The bottom band manages the personal API keys (`Authorization: Bearer rexp_…`) those clients
 * authenticate with; it stays visible when ai-mcp is off because REST API callers use the same keys.
 */
export const AiIntegrationCard = memo(function AiIntegrationCard({
  user,
  reloadKey = "",
  accountBindingsReloadKey = "",
  serverOffsetMs = 0,
}: {
  user: AuthUser | null;
  /**
   * Changes when the ai-mcp plugin is toggled / restarted / hot-reloaded → refetch `/api/ai/config`.
   * `""` = plugin list not known yet (a change from it is not a reload).
   */
  reloadKey?: string;
  /** Same for the account-bindings module → the API Keys band re-reads its list. */
  accountBindingsReloadKey?: string;
  /** Hub clock − browser clock (ms): key ages / expiry are measured on the Hub clock. */
  serverOffsetMs?: number;
}) {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [client, setClient] = useState<ClientId>("claude");
  const [selected, setSelected] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const lastReloadRef = useRef<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Refetches keep the current content on screen until the answer lands (no loading flash);
  // only the newest request may write. The plugin list arriving after the first paint ("" → a
  // real key) is not a reload: the mount fetch already reads the current config.
  useEffect(() => {
    const prev = lastReloadRef.current;
    lastReloadRef.current = reloadKey;
    if (prev === "" && seqRef.current > 0) return;
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    api
      .getAiConfig()
      .then((config) => {
        if (current()) setState({ kind: "ready", config });
      })
      .catch((err: unknown) => {
        if (!current()) return;
        if (err instanceof ApiError && err.status === 404) setState({ kind: "disabled" });
        else setState({ kind: "error", message: errorText(err) });
      });
  }, [reloadKey]);

  const config = state.kind === "ready" ? state.config : null;
  const role = user?.role;
  // Where a freshly minted key's one-click Claude command points: the live endpoint once ai-mcp
  // answered, the Hub's default `/mcp` while that is loading / failed, nothing when ai-mcp is off.
  const mcpUrl = config ? config.mcpUrl : state.kind === "disabled" ? null : defaultMcpUrl();

  return (
    <section data-testid="ai-integration" aria-labelledby="ai-integration-title" className="rounded-xl border border-line bg-surface shadow-card">
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-3.5">
        <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
          <Bot className="size-4 text-ink-3" />
        </span>
        <div className="min-w-0 flex-1">
          <h2 id="ai-integration-title" className="text-[14px] font-semibold text-ink">
            AI CLI 集成
          </h2>
          {/* Wraps between whole phrases on phones instead of ellipsising the protocol version. */}
          <div className="flex flex-wrap gap-x-2 text-[11.5px] leading-snug text-ink-3">
            <span className="whitespace-nowrap">Streamable HTTP MCP</span>
            {config && (
              <>
                <span className="whitespace-nowrap">
                  协议 <span className="tabular-nums">{config.protocolVersion}</span>
                </span>
                {config.serverVersion && <span className="hidden whitespace-nowrap sm:inline">Hub v{config.serverVersion}</span>}
              </>
            )}
          </div>
        </div>
        {state.kind === "ready" ? (
          <Pill tone="ok" icon={CircleCheck} title="MCP 端点已注册，AI 客户端可立即接入">
            {state.config.toolsCount} 个工具可接入
          </Pill>
        ) : state.kind === "disabled" ? (
          <Pill tone="standby" icon={CircleMinus}>
            未启用
          </Pill>
        ) : state.kind === "error" ? (
          <Pill tone="crit" icon={TriangleAlert}>
            读取失败
          </Pill>
        ) : (
          <Pill tone="standby">读取中</Pill>
        )}
      </header>

      {state.kind === "loading" && <div className="px-4 py-8 text-center text-[12px] text-ink-3">正在读取 AI 接入配置…</div>}
      {state.kind === "disabled" && (
        <div className="px-4 py-8 text-center">
          <div className="text-[13px] font-medium text-ink">AI 集成模块（ai-mcp）未启用</div>
          <p className="mt-1 text-[12px] text-ink-3">在插件清单中启用 ai-mcp 后点「热重载插件」，此处即显示接入地址与命令。</p>
        </div>
      )}
      {state.kind === "error" && (
        <div className="m-4 flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3.5 py-2.5 text-[12px] text-ink-2">
          <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
          <span className="min-w-0 break-words">AI 接入配置读取失败：{state.message}</span>
        </div>
      )}

      {config && (
        <div className="grid grid-cols-1 divide-y divide-line lg:grid-cols-2 lg:divide-x lg:divide-y-0">
          <div className="min-w-0 space-y-5 p-4">
            <Endpoint url={config.mcpUrl} />
            <ToolTiers tools={config.tools} role={role} selected={selected} onSelect={setSelected} />
          </div>
          <div className="min-w-0 space-y-5 p-4">
            <ClientSnippets config={config} client={client} onClient={setClient} />
            <SkillPreview reloadKey={reloadKey} />
          </div>
        </div>
      )}

      <ApiKeys user={user} reloadKey={accountBindingsReloadKey} serverOffsetMs={serverOffsetMs} mcpUrl={mcpUrl} />
    </section>
  );
});

/** `<API base>/mcp` resolved against the page (same origin rule as the SSE stream URL). */
function defaultMcpUrl(): string | null {
  try {
    return new URL(api.streamUrl.replace(/\/api\/stream$/, "/mcp"), window.location.href).href;
  } catch {
    return null;
  }
}

function SectionLabel({ children, aside }: { children: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
      <span className="text-[12px] font-medium text-ink-2">{children}</span>
      {aside && <span className="text-[11px] text-ink-3">{aside}</span>}
    </div>
  );
}

function Endpoint({ url }: { url: string }) {
  return (
    <div>
      <SectionLabel aside="POST / JSON-RPC 2.0">MCP 接入地址</SectionLabel>
      <div className="flex min-w-0 items-center gap-2">
        <code
          data-testid="ai-mcp-url"
          className="min-w-0 flex-1 rounded-lg bg-surface-2 px-2.5 py-[7px] font-mono text-[12.5px] leading-snug text-ink ring-1 ring-inset ring-line-strong [overflow-wrap:anywhere]"
        >
          {url}
        </code>
        <CopyButton value={url} label="复制地址" size="sm" title="复制 MCP 接入地址" />
      </div>
      <p className="mt-1.5 text-[11.5px] leading-snug text-ink-3">每次工具调用都经过 Hub 同一套认证与角色校验；接入后立即可用，无需重启 Hub</p>
    </div>
  );
}

function ToolTiers({
  tools,
  role,
  selected,
  onSelect,
}: {
  tools: AiToolInfo[];
  role: string | undefined;
  selected: string | null;
  onSelect: (name: string | null) => void;
}) {
  const grouped = useMemo(
    () => TIERS.map((t) => ({ tier: t, items: tools.filter((x) => tierOf(x) === t.key) })),
    [tools]
  );
  const picked = tools.find((t) => t.name === selected) ?? null;
  const pickedTier = picked ? TIERS.find((t) => t.key === tierOf(picked)) : undefined;
  const summary = grouped.map((g) => `${g.items.length} 个${g.tier.label}`).join("、");

  return (
    <div data-testid="ai-tool-tiers">
      <SectionLabel aside={roleText(role)}>
        工具权限分层 <span className="font-normal tabular-nums text-ink-3">{tools.length} 个</span>
      </SectionLabel>

      {/* One cell per tool, grouped by tier: proportion at a glance; the selected tool lights up. */}
      <div className="flex gap-1.5" role="img" aria-label={`MCP 工具：${summary}`}>
        {grouped.map(({ tier, items }) =>
          items.length ? (
            <div key={tier.key} className="flex min-w-0 gap-[3px]" style={{ flexGrow: items.length, flexBasis: 0 }}>
              {items.map((t) => (
                <span
                  key={t.name}
                  data-tier={tier.key}
                  className={cn(
                    "h-3 min-w-0 flex-1 rounded-[3px] transition-shadow duration-150",
                    tier.fill,
                    selected === t.name && "ring-2 ring-ink ring-offset-1 ring-offset-surface"
                  )}
                />
              ))}
            </div>
          ) : null
        )}
      </div>

      <ul className="mt-3 divide-y divide-line overflow-hidden rounded-lg ring-1 ring-inset ring-line">
        {grouped.map(({ tier, items }) => {
          const allowed = tierAllowed(tier.key, role);
          const Icon = tier.icon;
          return (
            <li
              key={tier.key}
              data-tier-lane={tier.key}
              data-allowed={allowed === false ? "false" : "true"}
              className={cn(
                "grid grid-cols-1 gap-x-3 gap-y-1.5 px-3 py-2.5 sm:grid-cols-[10.5rem_minmax(0,1fr)]",
                allowed === false && "hatch bg-surface-2/70"
              )}
            >
              <div className="min-w-0">
                <div className="flex items-center gap-1.5 text-[12px] font-medium text-ink">
                  <span aria-hidden="true" className={cn("h-2.5 w-3 shrink-0 rounded-[2px]", tier.fill)} />
                  <Icon className={cn("size-3.5 shrink-0", tier.iconTone)} />
                  <span className="whitespace-nowrap">{tier.label}</span>
                  <span className="tabular-nums text-ink-3">{items.length}</span>
                </div>
                <div className="mt-0.5 text-[11px] leading-snug text-ink-3">
                  {tier.rule}
                  {allowed === false && <span className="text-ink-2">（当前账号不可用）</span>}
                </div>
              </div>
              <div className="flex min-w-0 flex-wrap content-start items-center gap-1">
                {items.map((t) => {
                  const on = selected === t.name;
                  return (
                    <button
                      key={t.name}
                      type="button"
                      aria-pressed={on}
                      onClick={() => onSelect(on ? null : t.name)}
                      title={t.description}
                      className={cn(
                        "inline-flex h-6 max-w-full items-center rounded-md px-1.5 font-mono text-[11px] ring-1 ring-inset transition-colors duration-150",
                        on ? "bg-raised text-ink shadow-card ring-line-bright" : "text-ink-2 ring-line hover:text-ink hover:ring-line-strong"
                      )}
                    >
                      <span className="truncate">{t.name}</span>
                    </button>
                  );
                })}
              </div>
            </li>
          );
        })}
        <li data-tier-lane="forbidden" className="grid grid-cols-1 gap-x-3 gap-y-1.5 bg-crit/[0.03] px-3 py-2.5 sm:grid-cols-[10.5rem_minmax(0,1fr)]">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 text-[12px] font-medium text-ink">
              <Ban className="size-3.5 shrink-0 text-crit" />
              <span className="whitespace-nowrap">已禁止 AI 触发</span>
            </div>
            <div className="mt-0.5 text-[11px] leading-snug text-ink-3">未注册为 MCP 工具</div>
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1">
              {FORBIDDEN.map((f) => (
                <span
                  key={f}
                  className="inline-flex h-6 items-center gap-1 rounded-md px-1.5 text-[11px] text-ink-3 line-through decoration-crit/60 ring-1 ring-inset ring-crit/30"
                >
                  {f}
                </span>
              ))}
            </div>
            <p className="mt-1 text-[11px] leading-snug text-ink-3">云实例不可逆释放已禁止 AI 触发：释放与开关机只能在「云算力」页由管理员手动确认</p>
          </div>
        </li>
      </ul>

      <div className="mt-2 flex min-h-[2.25rem] items-start gap-1.5 text-[11.5px] leading-snug" aria-live="polite">
        {picked && pickedTier ? (
          <>
            <pickedTier.icon className={cn("mt-px size-3.5 shrink-0", pickedTier.iconTone)} />
            <span className="min-w-0 break-words text-ink-2">
              <code className="font-mono text-[11px] text-ink">{picked.name}</code>：{picked.description}
            </span>
          </>
        ) : (
          <span className="text-ink-4">点按工具名查看它能做什么</span>
        )}
      </div>
    </div>
  );
}

function ClientSnippets({ config, client, onClient }: { config: AiConfig; client: ClientId; onClient: (c: ClientId) => void }) {
  const meta = CLIENT_META[client];
  const text = meta.pick(config) ?? "";
  return (
    <div>
      <SectionLabel aside="复制后粘贴即用">接入命令</SectionLabel>
      <Segmented<ClientId> id="ai-client" ariaLabel="AI 客户端" value={client} onChange={onClient} options={CLIENT_OPTIONS} stretch="mobile" />
      <div className="mt-2.5 overflow-hidden rounded-lg ring-1 ring-inset ring-line-strong" data-testid="ai-snippet" data-client={client}>
        <div className="flex items-center justify-between gap-2 border-b border-line bg-surface-2 py-1 pl-3 pr-1.5">
          <span className="truncate text-[11px] text-ink-3">{meta.kind}</span>
          <CopyButton value={text} label="复制" title={`复制${meta.kind}`} />
        </div>
        <pre className="max-h-56 overflow-auto whitespace-pre-wrap bg-surface-2/40 px-3 py-2.5 font-mono text-[11.5px] leading-relaxed text-ink [overflow-wrap:anywhere]">
          {text}
        </pre>
      </div>
      <p className="mt-1.5 text-[11.5px] leading-snug text-ink-3">{meta.hint}</p>
    </div>
  );
}

type SkillState = { kind: "idle" } | { kind: "loading" } | { kind: "ready"; skill: AiSkill } | { kind: "error"; message: string };

function SkillPreview({ reloadKey }: { reloadKey: string }) {
  const [open, setOpen] = useState(false);
  const [state, setState] = useState<SkillState>({ kind: "idle" });
  const [busy, setBusy] = useState(false);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const keyRef = useRef(reloadKey);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(() => {
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    setBusy(true);
    // A regenerate keeps the previous text on screen until the new one arrives.
    setState((prev) => (prev.kind === "ready" ? prev : { kind: "loading" }));
    api
      .getAiSkill()
      .then((skill) => {
        if (current()) setState({ kind: "ready", skill });
      })
      .catch((err: unknown) => {
        if (current()) setState({ kind: "error", message: errorText(err) });
      })
      .finally(() => {
        if (current()) setBusy(false);
      });
  }, []);

  // After a plugin hot reload the tool list may differ: regenerate an open preview, and drop a
  // collapsed one so the next expand fetches fresh text.
  useEffect(() => {
    if (keyRef.current === reloadKey) return;
    keyRef.current = reloadKey;
    if (open) {
      load();
    } else {
      seqRef.current += 1;
      setBusy(false);
      setState({ kind: "idle" });
    }
  }, [reloadKey, open, load]);

  const toggle = () => {
    const next = !open;
    setOpen(next);
    if (next && state.kind !== "ready" && !busy) load();
  };

  const skill = state.kind === "ready" ? state.skill : null;
  const s = skill?.capabilitiesSummary;
  const generatedMs = skill ? Date.parse(skill.generatedAt) : NaN;
  const facts = s
    ? [
        typeof s.nodeCount === "number" ? `${s.nodeCount} 台节点` : null,
        typeof s.totalGpus === "number" ? `${s.totalGpus} 张 GPU` : null,
        s.partitions?.length ? `${s.partitions.length} 个分区` : null,
      ].filter((x): x is string => x !== null)
    : [];

  return (
    <div data-testid="ai-skill" className="rounded-lg ring-1 ring-inset ring-line">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2.5">
        <FileText className="size-4 shrink-0 text-ink-4" />
        <div className="min-w-0 flex-1">
          <div className="truncate font-mono text-[12px] font-medium text-ink">rexp-cluster / SKILL.md</div>
          <div className="text-[11px] leading-snug text-ink-3">
            按当前 Slurm 能力动态生成，已脱敏私网地址{facts.length ? `；${facts.join(" / ")}` : ""}
          </div>
        </div>
        {/* Phones: actions get their own row under the text so the title and facts never get squeezed. */}
        <div className="flex basis-full items-center gap-1.5 pl-7 sm:basis-auto sm:pl-0">
          {skill && <CopyButton value={skill.markdown} label="复制全文" title="复制 SKILL.md 全文" />}
          <Button
            size="xs"
            variant="secondary"
            icon={ChevronDown}
            iconClassName={cn("transition-transform duration-200", open && "rotate-180")}
            onClick={toggle}
            aria-expanded={open}
            data-testid="ai-skill-toggle"
          >
            {open ? "收起" : "展开预览"}
          </Button>
        </div>
      </div>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="skill-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={collapse}
            className="overflow-hidden"
          >
            <div className="border-t border-line">
              {state.kind === "error" ? (
                <div className="flex items-start gap-2 px-3 py-3 text-[12px] text-ink-2">
                  <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
                  <span className="min-w-0 break-words">生成失败：{state.message}</span>
                </div>
              ) : !skill ? (
                <div className="px-3 py-6 text-center text-[12px] text-ink-3">正在按当前集群生成 SKILL.md…</div>
              ) : (
                <pre
                  data-testid="ai-skill-markdown"
                  className="max-h-80 overflow-auto whitespace-pre-wrap bg-surface-2/40 px-3 py-2.5 font-mono text-[11px] leading-relaxed text-ink-2 [overflow-wrap:anywhere]"
                >
                  {skill.markdown}
                </pre>
              )}
              <div className="flex items-center justify-between gap-2 border-t border-line px-3 py-1.5 text-[11px] text-ink-4">
                <span className="truncate">
                  {skill && Number.isFinite(generatedMs) ? `生成于 ${formatTime(generatedMs)}（v${skill.version}）` : "每次展开或重新生成都读取最新集群状态"}
                </span>
                <Button
                  size="xs"
                  variant="ghost"
                  icon={RefreshCw}
                  iconClassName={busy ? "opacity-40" : undefined}
                  disabled={busy}
                  onClick={load}
                  title="按当前集群重新生成 SKILL.md"
                >
                  重新生成
                </Button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Personal API keys — `Authorization: Bearer rexp_…` for MCP clients and REST API callers
// (the CLI login uses session tokens, not these keys)
// ─────────────────────────────────────────────────────────────────────────────

type KeyScope = "mine" | "all";

/** `owner` / `scope` say whose list this is: an answer for another identity or scope is never shown. */
type KeysState =
  | { kind: "loading" }
  | { kind: "ready"; keys: ApiKeyInfo[]; owner: string; scope: KeyScope }
  | { kind: "absent" }
  | { kind: "error"; message: string; owner: string; scope: KeyScope };

/** Plaintext of a key created in this view: memory only, shown once, gone on dismiss / unmount / identity change. */
interface FreshKey {
  id: string;
  name: string;
  secret: string;
  owner: string;
}

/** HTTP statuses meaning "this Hub has no API-key routes" (older Hub / account-bindings off). */
const KEYS_ABSENT = new Set([404, 405, 501]);

const KEY_INPUT =
  "h-8 w-full min-w-0 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

const EXPIRY_OPTIONS: SegmentedOption<ExpiryChoice>[] = [
  { value: "never", label: "永不过期", title: "直到手动吊销都有效" },
  { value: "30", label: "30 天", title: "30 天后自动失效" },
  { value: "90", label: "90 天", title: "90 天后自动失效" },
  { value: "365", label: "365 天", title: "365 天后自动失效" },
];

const SCOPE_OPTIONS: SegmentedOption<KeyScope>[] = [
  { value: "mine", label: "我的 Key", title: "只看自己生成的 Key" },
  { value: "all", label: "全员 Key", title: "管理员：查看并吊销所有成员的 Key（含已离开的成员）" },
];

/** Why the create form is off, in the user's words (what to do instead). */
const CREATE_BLOCKED: Record<NonNullable<KeyAccess["reason"]>, string> = {
  "no-user": "正在确认登录身份…",
  none: "免认证模式（none）下 Hub 不签发 API Key：客户端不带 Key 也能接入；启用 Forward-Auth 后在此生成",
  "api-key": "当前会话由 API Key 认证：Key 不能生成或吊销 Key，请在浏览器登录后操作",
};

function dateText(ms: number): string {
  if (!Number.isFinite(ms)) return "-";
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function expiryText(exp: KeyExpiry): string {
  if (exp.state === "never") return "永不过期";
  if (exp.state === "expired") return `已于 ${dateText(exp.at)} 过期`;
  if (exp.state === "soon") return `${exp.daysLeft} 天后到期`;
  return `到期 ${dateText(exp.at)}`;
}

/**
 * Create → the plaintext shows once (copy key / header / Claude MCP command) → the key joins the
 * list with its prefix, role, expiry and last use → revoke behind an explicit confirmation
 * (irreversible, immediate). Admins can switch to every member's keys. Same two-column split as
 * the card body so the divider lines up on desktop.
 */
function ApiKeys({
  user,
  reloadKey,
  serverOffsetMs,
  mcpUrl,
}: {
  user: AuthUser | null;
  /** account-bindings toggled / restarted / reloaded → re-read the list (`""` = not known yet). */
  reloadKey: string;
  serverOffsetMs: number;
  /** MCP endpoint for the one-click Claude command; null = ai-mcp is off (no command offered). */
  mcpUrl: string | null;
}) {
  // null = /api/me has not answered yet: no request until the identity is known (one fetch, right owner).
  const userKey = user ? String(user.id ?? "") : null;
  const isAdmin = user?.role === "admin";
  const access = keyAccess(user);
  // The 全员 choice belongs to the admin who made it: a re-login as someone else starts at 我的.
  const [scopePick, setScopePick] = useState<{ owner: string | null; scope: KeyScope }>({ owner: null, scope: "mine" });
  const scope: KeyScope = isAdmin && userKey !== null && scopePick.owner === userKey ? scopePick.scope : "mine";

  const [state, setState] = useState<KeysState>({ kind: "loading" });
  const [refreshing, setRefreshing] = useState(false);
  const [draft, setDraft] = useState("");
  const [stripped, setStripped] = useState(false);
  const [expiry, setExpiry] = useState<ExpiryChoice>("never");
  const [creating, setCreating] = useState(false);
  const [fresh, setFresh] = useState<FreshKey | null>(null);
  // `target` outlives `confirmOpen` so the dialog keeps its text during the exit animation.
  const [target, setTarget] = useState<ApiKeyInfo | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [revoking, setRevoking] = useState(false);

  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  /** Identity the async work belongs to; create / revoke / list answers for another one are dropped. */
  const userIdRef = useRef<string | null>(userKey);
  const lastReloadRef = useRef(reloadKey);
  const stateRef = useRef(state);
  stateRef.current = state;
  const scopeRef = useRef(scope);
  scopeRef.current = scope;

  // Key ages and expiry on the Hub clock, re-evaluated once a minute (stops while the tab is hidden);
  // `serverOffsetMs` only changes on a > 1 s drift, so SSE ticks never re-render this band.
  const browserNow = useCoarseClock(60_000);
  const now = serverNow(serverOffsetMs, browserNow);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback((which: KeyScope) => {
    const owner = userIdRef.current;
    if (owner === null) return;
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current && userIdRef.current === owner;
    setRefreshing(true);
    api
      .listApiKeys({ all: which === "all" })
      .then((keys) => {
        if (current()) setState({ kind: "ready", keys, owner, scope: which });
      })
      .catch((err: unknown) => {
        if (!current()) return;
        if (err instanceof ApiError && KEYS_ABSENT.has(err.status)) {
          setState({ kind: "absent" });
          setFresh(null);
          setConfirmOpen(false);
        } else {
          setState({ kind: "error", message: errorText(err), owner, scope: which });
        }
      })
      .finally(() => {
        if (current()) setRefreshing(false);
      });
  }, []);

  // Identity first (declared before the loads, so they already see the new owner). A real switch
  // drops everything of the previous identity: list, plaintext, an open revoke dialog, the draft.
  useEffect(() => {
    const prev = userIdRef.current;
    userIdRef.current = userKey;
    if (prev === userKey) return;
    seqRef.current += 1; // an answer still in flight belongs to the previous identity
    if (prev === null) return; // cold load: the identity just became known, nothing to reset
    setState({ kind: "loading" });
    setRefreshing(false);
    setFresh(null);
    setConfirmOpen(false);
    setTarget(null);
    setDraft("");
    setStripped(false);
    setExpiry("never");
  }, [userKey]);

  // Identity known / changed, or the admin switched 我的 ↔ 全员.
  useEffect(() => {
    if (userKey === null) return;
    load(scope);
  }, [userKey, scope, load]);

  // account-bindings hot reload: keep the current content until the answer lands. The plugin list
  // arriving after the first paint ("" → a real key) is not a reload.
  useEffect(() => {
    const prev = lastReloadRef.current;
    lastReloadRef.current = reloadKey;
    if (prev === reloadKey || prev === "" || userIdRef.current === null) return;
    load(scopeRef.current);
  }, [reloadKey, load]);

  const pickScope = useCallback((s: KeyScope) => setScopePick({ owner: userIdRef.current, scope: s }), []);

  const name = draft.trim();
  const nameOk = keyNameValid(name);
  const showCounter = draft.length >= KEY_NAME_COUNTER_AT;

  const create = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const owner = userIdRef.current;
    if (!access.canCreate || !nameOk || creating || owner === null) return;
    const days = EXPIRY_DAYS[expiry];
    setCreating(true);
    try {
      const { apiKey, ...info } = await api.createApiKey(name, { expiresInDays: days });
      // Minted for an identity no longer signed in here: never reveal it to this one.
      if (!mountedRef.current || userIdRef.current !== owner) return;
      const row: ApiKeyInfo = info.authSubject || !owner ? info : { ...info, authSubject: owner };
      const st = stateRef.current;
      if (st.kind === "ready" && st.owner === owner) {
        seqRef.current += 1; // a list request still in flight predates this key
        setRefreshing(false);
        setState((prev) =>
          prev.kind === "ready" && prev.owner === owner ? { ...prev, keys: [row, ...prev.keys.filter((k) => k.id !== row.id)] } : prev
        );
      } else {
        load(scopeRef.current);
      }
      setFresh({ id: row.id, name: row.name, secret: apiKey, owner });
      setDraft("");
      setStripped(false);
      if (days !== null && !row.expiresAt) {
        // An older Hub ignores `expiresInDays`: say so instead of letting the user trust an expiry.
        toast.push({ tone: "crit", text: "当前 Hub 不支持有效期：这个 Key 永不过期", detail: "不再需要时请手动吊销" });
      }
    } catch (err) {
      if (mountedRef.current && userIdRef.current === owner) toast.push({ tone: "crit", text: "生成 API Key 失败", detail: errorText(err) });
    } finally {
      if (mountedRef.current) setCreating(false);
    }
  };

  const askRevoke = useCallback((k: ApiKeyInfo) => {
    setTarget(k);
    setConfirmOpen(true);
  }, []);

  const revoke = async () => {
    const k = target;
    const owner = userIdRef.current;
    if (!k || revoking || !access.canRevoke || owner === null) return;
    setRevoking(true);
    try {
      await api.revokeApiKey(k.id);
      if (!mountedRef.current || userIdRef.current !== owner) return;
      seqRef.current += 1;
      setRefreshing(false);
      const at = new Date().toISOString();
      setState((prev) =>
        prev.kind === "ready" && prev.owner === owner
          ? { ...prev, keys: prev.keys.map((x) => (x.id === k.id ? { ...x, revokedAt: x.revokedAt || at } : x)) }
          : prev
      );
      setFresh((f) => (f && f.id === k.id ? null : f));
      setConfirmOpen(false);
      toast.push({ tone: "ok", text: `已吊销「${k.name}」`, detail: "立即生效，使用这个 Key 的 MCP 客户端与 REST API 调用需换用新 Key" });
    } catch (err) {
      if (!mountedRef.current || userIdRef.current !== owner) return;
      if (err instanceof ApiError && err.status === 404) {
        setConfirmOpen(false);
        load(scopeRef.current);
        toast.push({ tone: "crit", text: "这个 Key 已不存在", detail: "列表已重新读取" });
      } else {
        toast.push({ tone: "crit", text: "吊销失败", detail: errorText(err) });
      }
    } finally {
      if (mountedRef.current) setRevoking(false);
    }
  };

  // Never render an answer that belongs to another identity or scope (the frame before the
  // effects above have reset / refetched).
  const view: KeysState =
    (state.kind === "ready" || state.kind === "error") && (state.owner !== userKey || state.scope !== scope) ? { kind: "loading" } : state;
  const freshShown = fresh && fresh.owner === userKey ? fresh : null;
  const keys = view.kind === "ready" ? view.keys : [];
  const listed = keys.filter((k) => !k.revokedAt);
  const usableCount = listed.filter((k) => keyUsable(k, now)).length;
  const revokedCount = keys.length - listed.length;
  const blockedNote = access.reason ? CREATE_BLOCKED[access.reason] : null;
  const revokeNote = access.canRevoke ? null : CREATE_BLOCKED[access.reason ?? "no-user"];

  if (view.kind === "absent") {
    return (
      <div data-testid="api-keys" data-state="absent" className="border-t border-line p-4">
        <SectionLabel>个人 API Key</SectionLabel>
        <p className="flex items-start gap-1.5 text-[11.5px] leading-snug text-ink-3">
          <CircleMinus className="mt-px size-3.5 shrink-0 text-ink-4" />
          <span>当前 Hub 没有提供 API Key 接口（account-bindings 模块未启用或 Hub 版本较旧），启用后点「热重载插件」即显示</span>
        </p>
      </div>
    );
  }

  return (
    <div
      data-testid="api-keys"
      data-state={view.kind}
      data-scope={scope}
      className="grid grid-cols-1 divide-y divide-line border-t border-line lg:grid-cols-2 lg:divide-x lg:divide-y-0"
    >
      {/* ── Create + one-time plaintext ─────────────────────── */}
      <div className="min-w-0 p-4" data-testid="api-key-create" data-blocked={access.canCreate ? undefined : access.reason ?? "no-user"}>
        <SectionLabel aside="权限 = 创建时你的账号角色">个人 API Key</SectionLabel>
        <p className="mb-2.5 text-[11.5px] leading-snug text-ink-3">
          MCP 客户端与 REST API 调用在请求头携带{" "}
          <code className="font-mono text-[11px] text-ink-2 [overflow-wrap:anywhere]">Authorization: Bearer rexp_…</code> 认证，生成后立即可用
        </p>
        <form onSubmit={(e) => void create(e)} className="min-w-0 space-y-2">
          <div className="flex min-w-0 items-center gap-2">
            <div className="relative min-w-0 flex-1">
              <input
                data-testid="api-key-name"
                value={draft}
                onChange={(e) => {
                  const { value, stripped: dropped } = cleanKeyName(e.target.value);
                  setDraft(value);
                  setStripped((was) => dropped || (was && value !== ""));
                }}
                maxLength={KEY_NAME_MAX}
                placeholder="名称，如 laptop-claude"
                aria-label="新 API Key 的名称"
                aria-describedby={showCounter ? "api-key-name-count" : undefined}
                spellCheck={false}
                autoComplete="off"
                disabled={creating || !access.canCreate}
                className={cn(KEY_INPUT, showCounter && "pr-12")}
              />
              {showCounter && (
                <span
                  id="api-key-name-count"
                  data-testid="api-key-name-count"
                  className={cn(
                    "pointer-events-none absolute inset-y-0 right-2.5 flex items-center text-[10.5px] tabular-nums",
                    draft.length >= KEY_NAME_MAX ? "text-warn" : "text-ink-4"
                  )}
                >
                  {draft.length}/{KEY_NAME_MAX}
                </span>
              )}
            </div>
            <Button
              type="submit"
              variant="primary"
              size="sm"
              icon={Plus}
              disabled={!access.canCreate || !nameOk || creating}
              data-testid="api-key-create-submit"
            >
              {creating ? "生成中…" : "生成 Key"}
            </Button>
          </div>
          {access.canCreate && (
            <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5" data-testid="api-key-expiry-picker">
              <span className="shrink-0 text-[11.5px] text-ink-3">有效期</span>
              <Segmented<ExpiryChoice> id="api-key-expiry" ariaLabel="新 Key 的有效期" value={expiry} onChange={setExpiry} options={EXPIRY_OPTIONS} stretch="mobile" />
            </div>
          )}
        </form>
        {stripped && (
          <p className="mt-1.5 flex items-start gap-1.5 text-[11px] leading-snug text-ink-3" data-testid="api-key-name-stripped">
            <Info className="mt-px size-3.5 shrink-0 text-ink-4" />
            <span>已去掉名称中的控制字符 / 双向文本控制符（Hub 不接受）</span>
          </p>
        )}
        {blockedNote && (
          <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-snug text-ink-3" data-testid="api-key-blocked-note">
            <Info className="mt-px size-3.5 shrink-0 text-ink-4" />
            <span className="min-w-0">{blockedNote}</span>
          </p>
        )}
        {/* Screen readers hear that a key was made and that it shows once — never the plaintext itself. */}
        <p role="status" aria-live="polite" aria-atomic="true" className="sr-only" data-testid="api-key-reveal-status">
          {freshShown ? `已生成 API Key「${freshShown.name}」，明文只显示这一次，请立即复制保存` : ""}
        </p>
        <AnimatePresence initial={false}>
          {freshShown && (
            <motion.div
              key={freshShown.id}
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={collapse}
              className="overflow-hidden"
            >
              <FreshKeyBox fresh={freshShown} mcpUrl={mcpUrl} onDismiss={() => setFresh(null)} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* ── Existing keys ───────────────────────────────────── */}
      <div className="min-w-0 p-4">
        <div className="mb-2 flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
          <span className="text-[12px] font-medium text-ink-2">
            {scope === "all" ? "全员的 Key" : "已生成的 Key"}
            {view.kind === "ready" && <span className="font-normal tabular-nums text-ink-3">（{usableCount} 个有效）</span>}
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            {isAdmin && (
              <Segmented<KeyScope> id="api-key-scope" ariaLabel="API Key 范围" value={scope} onChange={pickScope} options={SCOPE_OPTIONS} />
            )}
            <Button
              size="icon-sm"
              variant="ghost"
              icon={RefreshCw}
              iconClassName={refreshing ? "opacity-40" : undefined}
              disabled={refreshing || userKey === null}
              onClick={() => load(scope)}
              aria-label="重新读取 API Key 列表"
              title="重新读取 API Key 列表"
              data-testid="api-key-refresh"
            />
          </div>
        </div>
        {view.kind === "loading" ? (
          <div className="rounded-lg px-3 py-5 text-center text-[12px] text-ink-3 ring-1 ring-inset ring-line">
            {userKey === null ? "正在确认登录身份…" : "正在读取 API Key…"}
          </div>
        ) : view.kind === "error" ? (
          <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3 py-2.5 text-[12px] text-ink-2">
            <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
            <span className="min-w-0 flex-1 break-words">API Key 列表读取失败：{view.message}</span>
            <Button
              size="xs"
              variant="secondary"
              icon={RefreshCw}
              onClick={() => {
                setState({ kind: "loading" });
                load(scope);
              }}
            >
              重试
            </Button>
          </div>
        ) : listed.length === 0 ? (
          <div data-testid="api-key-empty" className="flex items-start gap-2 rounded-lg border border-dashed border-line-strong px-3 py-3 text-[12px] text-ink-3">
            <KeyRound className="mt-px size-4 shrink-0 text-ink-4" />
            <span className="min-w-0">
              {scope === "all"
                ? "还没有成员生成 API Key"
                : access.reason === "none"
                  ? "还没有 API Key，免认证模式下客户端不带 Key 也能接入"
                  : "还没有有效的 API Key，生成后粘贴到 MCP 客户端或 REST 调用的请求头即可使用"}
            </span>
          </div>
        ) : (
          <ul data-testid="api-key-list" className="divide-y divide-line overflow-hidden rounded-lg ring-1 ring-inset ring-line">
            {listed.map((k) => (
              <KeyRow
                key={k.id}
                k={k}
                fresh={freshShown?.id === k.id}
                now={now}
                owner={scope === "all" ? (k.authSubject ?? null) : null}
                own={Boolean(userKey) && k.authSubject === userKey}
                revokeNote={revokeNote}
                onRevoke={askRevoke}
              />
            ))}
          </ul>
        )}
        {revokedCount > 0 && <p className="mt-1.5 text-[11px] text-ink-4">另有 {revokedCount} 个已吊销的 Key 不再列出（不可再用）</p>}
      </div>

      <ConfirmDialog
        open={confirmOpen && access.canRevoke}
        title={target ? `吊销「${target.name}」？` : "吊销 API Key？"}
        consequence={
          <>
            使用{" "}
            <code className="font-mono text-[11.5px] text-ink">{target?.keyPrefix ? `${target.keyPrefix}…` : "这个 Key"}</code>{" "}
            的 MCP 客户端与 REST API 调用，下一次请求即返回 401（未认证），需要换用新 Key。
            {target?.authSubject && target.authSubject !== userKey && (
              <>
                {" "}这个 Key 属于 <span className="font-mono text-[11.5px] text-ink">{target.authSubject}</span>。
              </>
            )}
          </>
        }
        confirmLabel="吊销"
        busy={revoking}
        onConfirm={() => void revoke()}
        onClose={() => setConfirmOpen(false)}
      />
    </div>
  );
}

function FreshKeyBox({ fresh, mcpUrl, onDismiss }: { fresh: FreshKey; mcpUrl: string | null; onDismiss: () => void }) {
  const command = mcpUrl ? claudeMcpCommand(fresh.secret, mcpUrl) : null;
  return (
    // The plaintext lives only in text content and in the copy buttons' clipboard values — never in a
    // title / aria-* / data-* attribute (tooltips and DOM dumps must not echo it).
    <div data-testid="api-key-reveal" className="mt-3 rounded-lg border border-ok/35 bg-ok/[0.05] p-3">
      <div className="flex items-start gap-2">
        <CircleCheck className="mt-px size-4 shrink-0 text-ok" />
        <div className="min-w-0 flex-1">
          <div className="truncate text-[12.5px] font-medium text-ink">已生成「{fresh.name}」，立即可用</div>
          <div className="mt-0.5 text-[11.5px] leading-snug text-ink-2">
            明文只显示这一次：Hub 只保存哈希，点「我已保存」或离开本页后无法再查看
          </div>
        </div>
      </div>
      <div className="mt-2.5 flex min-w-0 items-center gap-2">
        <code
          data-testid="api-key-secret"
          className="min-w-0 flex-1 select-all rounded-lg bg-surface px-2.5 py-[7px] font-mono text-[12px] leading-snug text-ink ring-1 ring-inset ring-line-strong [overflow-wrap:anywhere]"
        >
          {fresh.secret}
        </code>
        {/* Explicit titles: the default CopyButton title would echo the secret into a tooltip. */}
        <CopyButton value={fresh.secret} label="复制 Key" size="sm" title="复制 API Key 明文" />
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1.5">
        <CopyButton value={`Authorization: Bearer ${fresh.secret}`} label="复制请求头" title="复制含 Key 的 Authorization 请求头（REST API 调用）" />
        {command && (
          <CopyButton value={command} label="复制 Claude MCP 命令" title="复制含 Key 的 claude mcp add 命令，在终端执行一次即可" />
        )}
        <Button size="xs" variant="ghost" className="ml-auto" onClick={onDismiss} data-testid="api-key-dismiss">
          我已保存
        </Button>
      </div>
    </div>
  );
}

/** Which tool tiers the key unlocks: the same three cells (and fills) as the tier bar above. */
function KeyRole({ role }: { role: string }) {
  const r = keyRole(role);
  const allowed = TIERS.filter((t) => tierAllowed(t.key, r) !== false);
  return (
    <span
      className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap text-[11px] text-ink-2 sm:w-[4.75rem]"
      title={`可调用的工具：${allowed.map((t) => t.label).join("、")}`}
    >
      <span aria-hidden="true" className="flex gap-[2px]">
        {TIERS.map((t) => (
          <span
            key={t.key}
            className={cn("h-2.5 w-2 rounded-[2px]", tierAllowed(t.key, r) !== false ? t.fill : "ring-1 ring-inset ring-line-strong")}
          />
        ))}
      </span>
      {keyRoleLabel(r)}
    </span>
  );
}

const KeyRow = memo(function KeyRow({
  k,
  fresh,
  now,
  owner,
  own,
  revokeNote,
  onRevoke,
}: {
  k: ApiKeyInfo;
  fresh: boolean;
  /** Hub-clock ms, ticking once a minute (not per SSE frame). */
  now: number;
  /** Owner badge on the admin 全员 view; null hides it. */
  owner: string | null;
  own: boolean;
  /** Why revoking is off in this session; null = allowed. */
  revokeNote: string | null;
  onRevoke: (k: ApiKeyInfo) => void;
}) {
  const lastMs = isoMs(k.lastUsedAt);
  const used = Number.isFinite(lastMs);
  const exp = keyExpiry(k, now);
  return (
    // Phones: name + revoke on the first line, role and usage below. ≥ sm: one aligned row.
    <li
      data-testid="api-key-row"
      data-key-id={k.id}
      data-expiry={exp.state}
      className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 px-3 py-2.5 sm:grid-cols-[minmax(0,1fr)_auto_auto]"
    >
      <div className="min-w-0">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="truncate text-[12.5px] font-medium text-ink" title={k.name}>
            {k.name}
          </span>
          {fresh && (
            <Pill tone="ok" icon={CircleCheck}>
              刚生成
            </Pill>
          )}
          {exp.state === "expired" && (
            <Pill tone="crit" icon={CircleX} title="已过期：使用它的请求返回 401">
              已过期
            </Pill>
          )}
        </div>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="shrink-0 font-mono text-[11px] text-ink-3">{k.keyPrefix ? `${k.keyPrefix}…` : "rexp_…"}</span>
          {owner && (
            <Pill mono icon={UserRound} title={`所属成员：${owner}`} className="min-w-0 shrink">
              {own ? `${owner}（我）` : owner}
            </Pill>
          )}
        </div>
      </div>
      <div className="order-3 col-span-2 flex flex-wrap items-center gap-x-3 gap-y-1 sm:order-none sm:col-span-1 sm:flex-nowrap">
        <KeyRole role={k.role} />
        <div className="flex flex-wrap gap-x-2 text-[11px] leading-snug tabular-nums text-ink-3 sm:w-[8rem] sm:flex-col">
          <span
            className={used ? "text-ink-2" : undefined}
            title={used ? `最近一次认证：${new Date(lastMs).toLocaleString("zh-CN", { hour12: false })}` : "还没有客户端用它认证过"}
          >
            {used ? `最近使用 ${formatAgo(now - lastMs)}` : "从未使用"}
          </span>
          <span className="text-ink-4">创建于 {dateText(isoMs(k.createdAt))}</span>
          {exp.state !== "never" && (
            <span
              data-testid="api-key-expiry"
              className={exp.state === "expired" ? "text-crit" : exp.state === "soon" ? "text-warn" : "text-ink-4"}
            >
              {expiryText(exp)}
            </span>
          )}
        </div>
      </div>
      <Button
        size="xs"
        variant="ghost"
        icon={Trash2}
        className="order-2 hover:text-crit sm:order-none"
        onClick={() => onRevoke(k)}
        disabled={revokeNote !== null}
        aria-label={`吊销 ${k.name}`}
        title={revokeNote ?? "吊销这个 Key：立即失效，不可恢复"}
      >
        吊销
      </Button>
    </li>
  );
});
