import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Ban, Bot, ChevronDown, CircleCheck, CircleMinus, Eye, FileText, PenLine, RefreshCw, ShieldCheck, TriangleAlert } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton } from "../../components/ui/CopyButton";
import { Pill } from "../../components/ui/Pill";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { api, ApiError, errorText } from "../../lib/api";
import { formatTime } from "../../lib/format";
import { collapse } from "../../lib/motion";
import { cn } from "../../lib/utils";
import type { AiConfig, AiSkill, AiToolAccess, AiToolInfo, AuthUser } from "../../types";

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
