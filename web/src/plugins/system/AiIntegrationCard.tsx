import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Ban,
  Bot,
  ChevronDown,
  CircleCheck,
  CircleMinus,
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
} from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { ConfirmDialog } from "../../components/ui/Dialog";
import { Pill } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { toast } from "../../components/ui/Toast";
import { api, ApiError, errorText } from "../../lib/api";
import { formatAgo, formatTime } from "../../lib/format";
import { collapse } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { AiConfig, AiSkill, AiToolAccess, AiToolInfo, ApiKeyInfo, AuthUser } from "../../types";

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
    rule: "非查看者 · 取消作业须二次确认",
    icon: PenLine,
    fill: "bg-warn/60",
    iconTone: "text-warn",
  },
  { key: "admin", label: "管理员", rule: "仅管理员 · 单卡撤下 / 恢复调度", icon: ShieldCheck, fill: "bg-crit/50", iconTone: "text-crit" },
];

/** Never reachable from MCP by design (cloud power / release are not registered as tools). */
const FORBIDDEN = ["释放云实例", "云实例开关机"];

function tierOf(t: AiToolInfo): AiToolAccess {
  return t.access === "write" || t.access === "admin" ? t.access : "read";
}

/** Mirrors the hub: write = any non-viewer role, admin = admin only. Unknown user = no dimming. */
function tierAllowed(tier: AiToolAccess, role: string | undefined): boolean | null {
  if (!role) return null;
  if (tier === "read") return true;
  if (tier === "write") return role !== "viewer";
  return role === "admin";
}

function roleText(role: string | undefined): string {
  if (role === "admin") return "你的角色：管理员 · 三层工具均可调用";
  if (role === "viewer") return "你的角色：查看者 · 仅只读工具可用";
  if (role) return `你的角色：${role} · 只读与写入工具可用`;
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
  { value: "agy", label: <ClientLabel short="agy" full="Antigravity" />, title: "Antigravity（agy）· mcpServers JSON" },
  { value: "skill", label: <ClientLabel short="Skill" full="动态 Skill" />, title: "安装当前集群的 rexp-cluster SKILL.md" },
];

const CLIENT_META: Record<ClientId, { kind: string; hint: string; pick: (c: AiConfig) => string }> = {
  claude: {
    kind: "终端命令",
    hint: "在终端执行一次即可 · 之后在 Claude Code 中输入 /mcp 能看到 rexp 及其工具",
    pick: (c) => c.clients.claude,
  },
  codex: {
    kind: "终端命令",
    hint: "在终端执行一次即可 · 新开的 Codex CLI 会话即可调用 rexp 工具",
    pick: (c) => c.clients.codex,
  },
  agy: {
    kind: "JSON 配置片段",
    hint: "合并进 Antigravity 的 MCP 服务器配置（mcpServers）· 保存后重新加载即生效",
    pick: (c) => c.clients.agy,
  },
  skill: {
    kind: "终端命令",
    hint: "把当前集群的动态 SKILL.md 装进 Claude Code 技能目录 · 集群有变化时重跑一次即可更新",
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
 * tool the hub reports — 17 today: 10 read (incl. `zone_storage_info`) / 5 write / 2 admin — as one cell each, grouped into the hub's three permission tiers, plus the actions that
 * are deliberately out of reach), and how to wire up each client (one snippet per client, copy
 * button always visible). The live SKILL.md is a collapsed preview — fetched only when opened.
 * The bottom band manages the personal API keys (`Authorization: Bearer rexp_…`) those clients
 * authenticate with; it stays visible when ai-mcp is off because the CLI uses the same keys.
 */
export const AiIntegrationCard = memo(function AiIntegrationCard({
  user,
  reloadKey = "",
}: {
  user: AuthUser | null;
  /** Changes when the ai-mcp plugin is toggled / restarted / hot-reloaded → refetch `/api/ai/config`. */
  reloadKey?: string;
}) {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [client, setClient] = useState<ClientId>("claude");
  const [selected, setSelected] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Refetches keep the current content on screen until the answer lands (no loading flash);
  // only the newest request may write.
  useEffect(() => {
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
          <div className="text-[11.5px] leading-snug text-ink-3">
            <span className="whitespace-nowrap">Streamable HTTP MCP</span>
            {config && (
              <>
                {" "}
                <span className="whitespace-nowrap">
                  · 协议 <span className="tabular-nums">{config.protocolVersion}</span>
                </span>
                {config.serverVersion && <span className="hidden whitespace-nowrap sm:inline"> · Hub v{config.serverVersion}</span>}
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

      <ApiKeys user={user} />
    </section>
  );
});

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
      <SectionLabel aside="POST · JSON-RPC 2.0">MCP 接入地址</SectionLabel>
      <div className="flex min-w-0 items-center gap-2">
        <code
          data-testid="ai-mcp-url"
          className="min-w-0 flex-1 rounded-lg bg-surface-2 px-2.5 py-[7px] font-mono text-[12.5px] leading-snug text-ink ring-1 ring-inset ring-line-strong [overflow-wrap:anywhere]"
        >
          {url}
        </code>
        <CopyButton value={url} label="复制地址" size="sm" title="复制 MCP 接入地址" />
      </div>
      <p className="mt-1.5 text-[11.5px] leading-snug text-ink-3">每次工具调用都经过 Hub 同一套认证与角色校验 · 接入后立即可用，无需重启 Hub</p>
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
        工具权限分层 <span className="font-normal tabular-nums text-ink-3">· {tools.length} 个</span>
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
                  {allowed === false && <span className="text-ink-2"> · 当前账号不可用</span>}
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
              <code className="font-mono text-[11px] text-ink">{picked.name}</code> · {picked.description}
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
          <div className="truncate font-mono text-[12px] font-medium text-ink">rexp-cluster · SKILL.md</div>
          <div className="text-[11px] leading-snug text-ink-3">
            按当前 Slurm 能力动态生成 · 已脱敏私网地址{facts.length ? ` · ${facts.join(" · ")}` : ""}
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
                  {skill && Number.isFinite(generatedMs) ? `生成于 ${formatTime(generatedMs)} · v${skill.version}` : "每次展开或重新生成都读取最新集群状态"}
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
// Personal API keys — `Authorization: Bearer rexp_…` for MCP clients and the CLI
// ─────────────────────────────────────────────────────────────────────────────

type KeysState =
  | { kind: "loading" }
  | { kind: "ready"; keys: ApiKeyInfo[] }
  | { kind: "absent" }
  | { kind: "error"; message: string };

/** Plaintext of a key created in this view: memory only, shown once, gone on dismiss / unmount. */
interface FreshKey {
  id: string;
  name: string;
  secret: string;
}

/** HTTP statuses meaning "this Hub has no API-key routes" (older Hub / account-bindings off). */
const KEYS_ABSENT = new Set([404, 405, 501]);
/** Same limit as `HubStore.create_api_key`. */
const KEY_NAME_MAX = 128;

const KEY_INPUT =
  "h-8 w-full min-w-0 flex-1 rounded-lg border border-line-strong bg-surface px-2.5 text-[12.5px] text-ink outline-none transition-colors placeholder:text-ink-4 hover:border-line-bright focus:border-accent/70 disabled:opacity-50";

function isoMs(s: string | null | undefined): number {
  const ms = s ? Date.parse(s) : NaN;
  return Number.isFinite(ms) ? ms : NaN;
}

function dateText(ms: number): string {
  if (!Number.isFinite(ms)) return "-";
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function keyRoleLabel(role: string): string {
  return role === "admin" ? "管理员" : role === "viewer" ? "只读" : "读写";
}

/**
 * Create → the plaintext shows once (copy key / copy header) → the key joins the list with its
 * prefix, role and last use → revoke behind an explicit confirmation (irreversible, immediate).
 * Same two-column split as the card body so the divider lines up on desktop.
 */
function ApiKeys({ user }: { user: AuthUser | null }) {
  const [state, setState] = useState<KeysState>({ kind: "loading" });
  const [draft, setDraft] = useState("");
  const [creating, setCreating] = useState(false);
  const [fresh, setFresh] = useState<FreshKey | null>(null);
  // `target` outlives `confirmOpen` so the dialog keeps its text during the exit animation.
  const [target, setTarget] = useState<ApiKeyInfo | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [revoking, setRevoking] = useState(false);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const userId = user?.id ?? "";

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(() => {
    const seq = ++seqRef.current;
    const current = () => mountedRef.current && seq === seqRef.current;
    api
      .listApiKeys()
      .then((keys) => {
        if (current()) setState({ kind: "ready", keys });
      })
      .catch((err: unknown) => {
        if (!current()) return;
        if (err instanceof ApiError && KEYS_ABSENT.has(err.status)) setState({ kind: "absent" });
        else setState({ kind: "error", message: errorText(err) });
      });
  }, []);

  // Keys belong to the signed-in identity: refetch when it changes; a shown plaintext never carries over.
  useEffect(() => {
    setFresh(null);
    load();
  }, [userId, load]);

  const create = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const name = draft.trim();
    if (!name || creating) return;
    setCreating(true);
    try {
      const { apiKey, ...info } = await api.createApiKey(name);
      if (!mountedRef.current) return;
      if (state.kind === "ready") {
        seqRef.current += 1; // a list request still in flight predates this key
        setState((prev) => (prev.kind === "ready" ? { kind: "ready", keys: [info, ...prev.keys.filter((k) => k.id !== info.id)] } : prev));
      } else {
        load();
      }
      setFresh({ id: info.id, name: info.name, secret: apiKey });
      setDraft("");
    } catch (err) {
      if (mountedRef.current) toast.push({ tone: "crit", text: "生成 API Key 失败", detail: errorText(err) });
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
    if (!k || revoking) return;
    setRevoking(true);
    try {
      await api.revokeApiKey(k.id);
      if (!mountedRef.current) return;
      seqRef.current += 1;
      const at = new Date().toISOString();
      setState((prev) =>
        prev.kind === "ready" ? { kind: "ready", keys: prev.keys.map((x) => (x.id === k.id ? { ...x, revokedAt: x.revokedAt || at } : x)) } : prev
      );
      setFresh((f) => (f && f.id === k.id ? null : f));
      setConfirmOpen(false);
      toast.push({ tone: "ok", text: `已吊销「${k.name}」`, detail: "立即生效 · 使用这个 Key 的客户端需换用新 Key" });
    } catch (err) {
      if (!mountedRef.current) return;
      if (err instanceof ApiError && err.status === 404) {
        setConfirmOpen(false);
        load();
        toast.push({ tone: "crit", text: "这个 Key 已不存在", detail: "列表已重新读取" });
      } else {
        toast.push({ tone: "crit", text: "吊销失败", detail: errorText(err) });
      }
    } finally {
      if (mountedRef.current) setRevoking(false);
    }
  };

  const keys = state.kind === "ready" ? state.keys : [];
  const active = keys.filter((k) => !k.revokedAt);
  const revokedCount = keys.length - active.length;

  if (state.kind === "absent") {
    return (
      <div data-testid="api-keys" data-state="absent" className="border-t border-line p-4">
        <SectionLabel>个人 API Key</SectionLabel>
        <p className="flex items-start gap-1.5 text-[11.5px] leading-snug text-ink-3">
          <CircleMinus className="mt-px size-3.5 shrink-0 text-ink-4" />
          <span>当前 Hub 没有提供 API Key 接口（account-bindings 模块未启用或 Hub 版本较旧）</span>
        </p>
      </div>
    );
  }

  return (
    <div
      data-testid="api-keys"
      data-state={state.kind}
      className="grid grid-cols-1 divide-y divide-line border-t border-line lg:grid-cols-2 lg:divide-x lg:divide-y-0"
    >
      {/* ── Create + one-time plaintext ─────────────────────── */}
      <div className="min-w-0 p-4">
        <SectionLabel aside="权限 = 创建时你的账号角色">个人 API Key</SectionLabel>
        <p className="mb-2.5 text-[11.5px] leading-snug text-ink-3">
          MCP 客户端与 CLI 在请求头携带{" "}
          <code className="font-mono text-[11px] text-ink-2 [overflow-wrap:anywhere]">Authorization: Bearer rexp_…</code> 认证 · 生成后立即可用
        </p>
        <form onSubmit={(e) => void create(e)} className="flex min-w-0 items-center gap-2">
          <input
            data-testid="api-key-name"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            maxLength={KEY_NAME_MAX}
            placeholder="名称，如 laptop-claude"
            aria-label="新 API Key 的名称"
            spellCheck={false}
            autoComplete="off"
            disabled={creating}
            className={KEY_INPUT}
          />
          <Button type="submit" variant="primary" size="sm" icon={Plus} disabled={!draft.trim() || creating} data-testid="api-key-create">
            {creating ? "生成中…" : "生成 Key"}
          </Button>
        </form>
        {user?.strategy === "none" && (
          <p className="mt-2 flex items-start gap-1.5 text-[11px] leading-snug text-ink-3">
            <Info className="mt-px size-3.5 shrink-0 text-ink-4" />
            <span>当前 Hub 为免认证模式（none）：客户端不带 Key 也能接入；切换到 Forward-Auth 后，非浏览器客户端必须携带 Key</span>
          </p>
        )}
        <AnimatePresence initial={false}>
          {fresh && (
            <motion.div
              key={fresh.id}
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={collapse}
              className="overflow-hidden"
            >
              <FreshKeyBox fresh={fresh} onDismiss={() => setFresh(null)} />
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* ── Existing keys ───────────────────────────────────── */}
      <div className="min-w-0 p-4">
        <SectionLabel aside="吊销后立即失效">
          已生成的 Key
          {state.kind === "ready" && <span className="font-normal tabular-nums text-ink-3"> · {active.length} 个有效</span>}
        </SectionLabel>
        {state.kind === "loading" ? (
          <div className="rounded-lg px-3 py-5 text-center text-[12px] text-ink-3 ring-1 ring-inset ring-line">正在读取 API Key…</div>
        ) : state.kind === "error" ? (
          <div className="flex items-start gap-2 rounded-lg border border-crit/30 bg-crit/[0.05] px-3 py-2.5 text-[12px] text-ink-2">
            <TriangleAlert className="mt-px size-4 shrink-0 text-crit" />
            <span className="min-w-0 flex-1 break-words">API Key 列表读取失败：{state.message}</span>
            <Button
              size="xs"
              variant="secondary"
              icon={RefreshCw}
              onClick={() => {
                setState({ kind: "loading" });
                load();
              }}
            >
              重试
            </Button>
          </div>
        ) : active.length === 0 ? (
          <div data-testid="api-key-empty" className="flex items-start gap-2 rounded-lg border border-dashed border-line-strong px-3 py-3 text-[12px] text-ink-3">
            <KeyRound className="mt-px size-4 shrink-0 text-ink-4" />
            <span className="min-w-0">还没有有效的 API Key · 生成一个后粘贴到 MCP 客户端或 CLI 即可使用</span>
          </div>
        ) : (
          <ul data-testid="api-key-list" className="divide-y divide-line overflow-hidden rounded-lg ring-1 ring-inset ring-line">
            {active.map((k) => (
              <KeyRow key={k.id} k={k} fresh={fresh?.id === k.id} onRevoke={askRevoke} />
            ))}
          </ul>
        )}
        {revokedCount > 0 && <p className="mt-1.5 text-[11px] text-ink-4">另有 {revokedCount} 个已吊销的 Key 不再列出（不可再用）</p>}
      </div>

      <ConfirmDialog
        open={confirmOpen}
        title={target ? `吊销「${target.name}」？` : "吊销 API Key？"}
        consequence={
          <>
            使用{" "}
            <code className="font-mono text-[11.5px] text-ink">{target?.keyPrefix ? `${target.keyPrefix}…` : "这个 Key"}</code>{" "}
            的 MCP 客户端与 CLI，下一次请求即返回 401（未认证），需要换用新 Key。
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

function FreshKeyBox({ fresh, onDismiss }: { fresh: FreshKey; onDismiss: () => void }) {
  return (
    <div data-testid="api-key-reveal" className="mt-3 rounded-lg border border-ok/35 bg-ok/[0.05] p-3">
      <div className="flex items-start gap-2">
        <CircleCheck className="mt-px size-4 shrink-0 text-ok" />
        <div className="min-w-0 flex-1">
          <div className="truncate text-[12.5px] font-medium text-ink">已生成「{fresh.name}」· 立即可用</div>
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
        <CopyButton value={`Authorization: Bearer ${fresh.secret}`} label="复制请求头" title="复制含 Key 的 Authorization 请求头" />
        <span className="min-w-0 truncate font-mono text-[11px] text-ink-3">Authorization: Bearer …</span>
        <Button size="xs" variant="ghost" className="ml-auto" onClick={onDismiss} data-testid="api-key-dismiss">
          我已保存
        </Button>
      </div>
    </div>
  );
}

/** Which tool tiers the key unlocks: the same three cells (and fills) as the tier bar above. */
function KeyRole({ role }: { role: string }) {
  const allowed = TIERS.filter((t) => tierAllowed(t.key, role) !== false);
  return (
    <span
      className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap text-[11px] text-ink-2 sm:w-[4.75rem]"
      title={`可调用的工具：${allowed.map((t) => t.label).join("、")}`}
    >
      <span aria-hidden="true" className="flex gap-[2px]">
        {TIERS.map((t) => (
          <span
            key={t.key}
            className={cn("h-2.5 w-2 rounded-[2px]", tierAllowed(t.key, role) !== false ? t.fill : "ring-1 ring-inset ring-line-strong")}
          />
        ))}
      </span>
      {keyRoleLabel(role)}
    </span>
  );
}

const KeyRow = memo(function KeyRow({ k, fresh, onRevoke }: { k: ApiKeyInfo; fresh: boolean; onRevoke: (k: ApiKeyInfo) => void }) {
  const lastMs = isoMs(k.lastUsedAt);
  const used = Number.isFinite(lastMs);
  return (
    // Phones: name + revoke on the first line, role and usage below. ≥ sm: one aligned row.
    <li
      data-testid="api-key-row"
      data-key-id={k.id}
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
        </div>
        <div className="truncate font-mono text-[11px] text-ink-3">{k.keyPrefix ? `${k.keyPrefix}…` : "rexp_…"}</div>
      </div>
      <div className="order-3 col-span-2 flex flex-wrap items-center gap-x-3 gap-y-1 sm:order-none sm:col-span-1 sm:flex-nowrap">
        <KeyRole role={k.role} />
        <div className="flex flex-wrap gap-x-2 text-[11px] leading-snug tabular-nums text-ink-3 sm:w-[7.5rem] sm:flex-col">
          <span
            className={used ? "text-ink-2" : undefined}
            title={used ? `最近一次认证：${new Date(lastMs).toLocaleString("zh-CN", { hour12: false })}` : "还没有客户端用它认证过"}
          >
            {used ? `最近使用 ${formatAgo(Date.now() - lastMs)}` : "从未使用"}
          </span>
          <span className="text-ink-4">创建于 {dateText(isoMs(k.createdAt))}</span>
        </div>
      </div>
      <Button
        size="xs"
        variant="ghost"
        icon={Trash2}
        className="order-2 hover:text-crit sm:order-none"
        onClick={() => onRevoke(k)}
        aria-label={`吊销 ${k.name}`}
        title="吊销这个 Key：立即失效，不可恢复"
      >
        吊销
      </Button>
    </li>
  );
});
