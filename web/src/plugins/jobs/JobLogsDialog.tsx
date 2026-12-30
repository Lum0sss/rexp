import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Box, FileText, RefreshCw, Server, SquareTerminal, TriangleAlert, X } from "lucide-react";
import { Button } from "../../components/ui/Button";
import { CopyButton, CopyField } from "../../components/ui/CopyButton";
import { Dialog, DialogTitle } from "../../components/ui/Dialog";
import { Segmented, type SegmentedOption } from "../../components/ui/Segmented";
import { api, errorText } from "../../lib/api";
import { featureLabel } from "../../lib/fleet";
import { cn } from "../../lib/utils";
import type { JobLogResponse, SlurmJob } from "../../types";
import { containerFlags, jobContainer } from "./container-model";
import {
  cleanReason,
  isInteractiveJob,
  jobFailed,
  jobInteractiveSession,
  laneOf,
  safeVscodeUri,
  type GpuPlacement,
  type LiveInteractiveSession,
} from "./job-lanes";

export type LogStream = "stdout" | "stderr";
type Stream = LogStream;
type LineCount = "100" | "200" | "500";

/** Alternative log source (e.g. a borrow job's single log file) in the Slurm logs response shape. */
export type JobLogFetcher = (opts: { lines: number; stream: LogStream }) => Promise<JobLogResponse>;

const ALL_STREAMS: ReadonlyArray<LogStream> = ["stdout", "stderr"];

const STREAM_OPTIONS: ReadonlyArray<SegmentedOption<Stream>> = [
  { value: "stdout", label: "stdout", title: "标准输出（--output）" },
  { value: "stderr", label: "stderr", title: "标准错误（--error；未单独指定时与 stdout 同一文件）" },
];

const LINE_OPTIONS: ReadonlyArray<SegmentedOption<LineCount>> = [
  { value: "100", label: "100 行" },
  { value: "200", label: "200 行" },
  { value: "500", label: "500 行" },
];

export interface JobLogsDialogProps {
  /** Live job object (looked up by id on every queue refresh), kept after close for the exit animation. */
  job: SlurmJob | null;
  open: boolean;
  /** Physical GPU placement as the card shows it. */
  placement: GpuPlacement[];
  stateLabel: string;
  onClose: () => void;
  /** Custom log source; absent = the Slurm job logs route (`GET /api/plugins/jobs/:id/logs`). */
  fetchLog?: JobLogFetcher;
  /** Streams the source offers (default stdout + stderr); a single stream hides the switch. */
  streams?: ReadonlyArray<LogStream>;
}

/**
 * Job logs & details — a bounded tail of stdout / stderr (manual refresh, no polling) next to the
 * exact submission (command, sbatch line, workdir) and Slurm's own verdict for failed jobs.
 */
export function JobLogsDialog({ job, open, placement, stateLabel, onClose, fetchLog, streams = ALL_STREAMS }: JobLogsDialogProps) {
  return (
    <Dialog open={open && job !== null} onClose={onClose} className="max-w-[880px] max-sm:p-4">
      {job && (
        <LogsBody
          key={job.jobId}
          job={job}
          placement={placement}
          stateLabel={stateLabel}
          onClose={onClose}
          fetchLog={fetchLog}
          streams={streams}
        />
      )}
    </Dialog>
  );
}

function LogsBody({
  job,
  placement,
  stateLabel,
  onClose,
  fetchLog,
  streams,
}: {
  job: SlurmJob;
  placement: GpuPlacement[];
  stateLabel: string;
  onClose: () => void;
  fetchLog?: JobLogFetcher;
  streams: ReadonlyArray<LogStream>;
}) {
  const [stream, setStream] = useState<Stream>(streams[0] ?? "stdout");
  const [lines, setLines] = useState<LineCount>("200");
  const [log, setLog] = useState<JobLogResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const seqRef = useRef(0);
  const mountedRef = useRef(true);
  // Latest custom fetcher without making it a `load` dependency: a parent re-render (queue poll,
  // clock tick) passing a fresh closure must never re-read the log by itself.
  const fetchRef = useRef(fetchLog);
  const jobId = job.jobId;
  const streamOptions = useMemo(() => STREAM_OPTIONS.filter((o) => streams.includes(o.value)), [streams]);

  useEffect(() => {
    fetchRef.current = fetchLog;
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async () => {
    const seq = ++seqRef.current;
    setLoading(true);
    setError(null);
    try {
      const custom = fetchRef.current;
      const res = custom
        ? await custom({ lines: Number(lines), stream })
        : await api.getJobLogs(jobId, { lines: Number(lines), stream });
      if (!mountedRef.current || seq !== seqRef.current) return;
      setLog(res);
    } catch (err) {
      if (!mountedRef.current || seq !== seqRef.current) return;
      setLog(null);
      setError(errorText(err));
    } finally {
      if (mountedRef.current && seq === seqRef.current) setLoading(false);
    }
  }, [jobId, lines, stream]);

  useEffect(() => {
    void load();
  }, [load]);

  const lane = laneOf(job.state, true);
  const failed = jobFailed(job);
  const reason = cleanReason(job.stateReason);
  const description = cleanReason(job.stateDescription);
  const slurmStates = (job.slurmStates ?? []).filter(Boolean);
  const showVerdict = lane !== "running" && (failed || reason || description || (lane === "ended" && slurmStates.length > 0));
  const interactive = isInteractiveJob(job) && lane !== "ended";
  // Resolved against the live job: a null / pending `interactive` block still finds the placed node.
  const session = interactive ? jobInteractiveSession(job) : null;
  const nodeText = job.batchHost || job.nodes || session?.node || job.interactive?.node || "";
  const required = job.requiredFeatures ?? job.featureList ?? [];
  const excluded = job.excludedFeatures ?? [];
  const content = log?.content ?? "";
  const path = log?.path ?? (stream === "stderr" ? job.stderr : job.stdout) ?? null;
  const logNode = log?.node ?? (nodeText || null);
  const container = jobContainer(job);

  return (
    <div data-testid="job-logs-dialog" data-job-id={job.jobId} className="min-w-0">
      <header className="flex items-start gap-3">
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-surface-2 ring-1 ring-inset ring-line">
          <FileText className="size-[18px] text-ink-2" />
        </span>
        <div className="min-w-0 flex-1">
          <DialogTitle className="flex min-w-0 items-baseline gap-2 text-[15px] font-semibold tracking-[-0.01em] text-ink">
            <span className="min-w-0 truncate">{job.name}</span>
            <span className="shrink-0 font-mono text-[12px] font-normal text-ink-4">#{job.jobId}</span>
          </DialogTitle>
          <p className="mt-0.5 flex min-w-0 flex-wrap gap-x-2 text-[11.5px] text-ink-3">
            <span className={cn(failed ? "text-crit" : "text-ink-2")}>{stateLabel}</span>
            {slurmStates.length > 0 && <span className="font-mono text-[11px] text-ink-4">{slurmStates.join("+")}</span>}
            <span>{job.user}</span>
            {job.partition && <span>分区 {job.partition}</span>}
          </p>
        </div>
        <Button size="icon-sm" variant="ghost" icon={X} onClick={onClose} aria-label="关闭（Esc）" />
      </header>

      {showVerdict && (
        <div
          data-testid="job-diagnosis"
          className={cn(
            "mt-3 rounded-lg px-3 py-2 text-[12px] leading-relaxed ring-1 ring-inset",
            failed ? "bg-crit/[0.06] text-ink-2 ring-crit/25" : "bg-surface-2 text-ink-2 ring-line"
          )}
        >
          <div className="flex min-w-0 items-start gap-2">
            {failed && <TriangleAlert className="mt-0.5 size-3.5 shrink-0 text-crit" />}
            <div className="min-w-0 break-words">
              <div className="flex min-w-0 flex-wrap items-baseline gap-x-2">
                {slurmStates.length > 0 && <span className="font-mono text-[11.5px] text-ink">{slurmStates.join("+")}</span>}
                {reason && <span>原因 {reason}</span>}
                {typeof job.exitCode === "number" && <span>退出码 {job.exitCode}</span>}
              </div>
              {description && <div className="text-ink-3">{description}</div>}
            </div>
          </div>
        </div>
      )}

      {session && <InteractiveConnect session={session} />}

      <dl className="mt-3 grid min-w-0 grid-cols-1 gap-x-4 gap-y-2 text-[12px] sm:grid-cols-[88px_minmax(0,1fr)]">
        <Detail label="节点">
          {/* One baseline: `node-main GPU 0,1,2,3` — the node name is not repeated when the placement is on it. */}
          <span data-testid="job-log-node" className="flex min-w-0 flex-wrap items-baseline gap-x-1.5 text-ink-2">
            <Server className="size-3.5 shrink-0 self-center text-ink-4" />
            <span className="min-w-0 truncate">{nodeText || (lane === "queued" ? "尚未分配" : "—")}</span>
            {placement.map((p) => (
              <span key={p.node || "_"} className="shrink-0 font-mono text-[11.5px] text-ink-3">
                {p.node && p.node !== nodeText && p.node !== job.nodes ? `${p.node} ` : ""}GPU {p.physical.join(",")}
              </span>
            ))}
          </span>
        </Detail>
        <Detail label="工作目录">
          <span className="block min-w-0 break-all font-mono text-[11.5px] text-ink-2">{job.workdir || "—"}</span>
        </Detail>
        {container && (
          <Detail label="容器">
            <div data-testid="job-log-container" data-image={container.image} className="min-w-0 space-y-1">
              <span className="flex min-w-0 items-start gap-1.5">
                <Box className="mt-0.5 size-3.5 shrink-0 text-ink-4" />
                <code className="min-w-0 break-all font-mono text-[11.5px] text-ink-2">{container.image}</code>
              </span>
              {containerFlags(container).length > 0 && (
                <span className="flex min-w-0 flex-wrap gap-1">
                  {containerFlags(container).map((f) => (
                    <span
                      key={f}
                      data-testid="job-log-container-flag"
                      className="max-w-full break-all rounded bg-surface-2 px-1.5 py-px text-[11px] text-ink-2 ring-1 ring-inset ring-line"
                    >
                      {f}
                    </span>
                  ))}
                </span>
              )}
              {container.mounts.length > 0 && (
                <span data-testid="job-log-container-mounts" className="block min-w-0 break-all font-mono text-[11px] text-ink-3">
                  挂载 {container.mounts.join(", ")}
                </span>
              )}
            </div>
          </Detail>
        )}
        {job.command && (
          <Detail label="命令">
            <CopyField value={job.command} />
          </Detail>
        )}
        {job.submitLine && (
          <Detail label="提交行">
            {/* Phones cannot hover the title: wrap below `sm` so --gres / --constraint stay readable. */}
            <CopyField value={job.submitLine} codeClassName="break-all sm:truncate" />
          </Detail>
        )}
        {(required.length > 0 || excluded.length > 0) && (
          <Detail label="约束">
            <span className="flex min-w-0 flex-wrap gap-1">
              {required.map((f) => (
                <span key={`r-${f}`} className="rounded bg-surface-2 px-1.5 py-px text-[11px] text-ink-2 ring-1 ring-inset ring-line">
                  {featureLabel(f)}
                </span>
              ))}
              {excluded.map((f) => (
                <span key={`x-${f}`} className="rounded bg-crit/[0.06] px-1.5 py-px text-[11px] text-ink-3 line-through ring-1 ring-inset ring-crit/20">
                  {featureLabel(f)}
                </span>
              ))}
            </span>
          </Detail>
        )}
      </dl>

      <section aria-label="作业日志" className="mt-4 min-w-0 border-t border-line pt-3">
        <div className="flex flex-wrap items-center gap-2">
          {streamOptions.length > 1 && (
            <Segmented id={`logs-stream-${job.jobId}`} value={stream} onChange={setStream} options={streamOptions} ariaLabel="日志流" />
          )}
          <Segmented id={`logs-lines-${job.jobId}`} value={lines} onChange={setLines} options={LINE_OPTIONS} ariaLabel="日志行数" />
          <span className="ml-auto flex items-center gap-1.5">
            <Button
              size="xs"
              variant="secondary"
              icon={RefreshCw}
              iconClassName={loading ? "opacity-40" : undefined}
              onClick={() => void load()}
              disabled={loading}
              data-testid="job-log-refresh"
            >
              刷新
            </Button>
            <CopyButton value={content} label="复制" title="复制当前日志内容" />
          </span>
        </div>

        <p data-testid="job-log-meta" className="mt-2 flex min-w-0 flex-wrap gap-x-2 gap-y-0.5 text-[11px] text-ink-4">
          <span className="min-w-0 break-all font-mono">{path || "日志路径未知"}</span>
          {logNode && <span>@ {logNode}</span>}
          {log && (
            <span className="tabular-nums">
              最后 {log.lines} 行{log.truncated ? "（已截断，仅显示末尾）" : ""}
            </span>
          )}
        </p>
        {log?.warning && (
          <p className="mt-1 flex min-w-0 items-start gap-1.5 text-[11.5px] text-warn">
            <TriangleAlert className="mt-px size-3.5 shrink-0" />
            <span className="min-w-0 break-words">{log.warning}</span>
          </p>
        )}
        {error && (
          <p data-testid="job-log-error" className="mt-1 flex min-w-0 items-start gap-1.5 text-[11.5px] text-crit">
            <TriangleAlert className="mt-px size-3.5 shrink-0" />
            <span className="min-w-0 break-words">日志读取失败：{error}</span>
          </p>
        )}
        <pre
          data-testid="job-log-content"
          aria-busy={loading}
          className={cn(
            "mt-2 max-h-[50vh] min-h-[140px] w-full min-w-0 overflow-y-auto whitespace-pre-wrap rounded-lg bg-surface-2 p-3 font-mono text-[11.5px] leading-relaxed text-ink-2 ring-1 ring-inset ring-line [overflow-wrap:anywhere]",
            loading && "opacity-60"
          )}
        >
          {content || (loading ? "读取中…" : error ? "" : streamOptions.length > 1 ? `（${stream} 暂无输出）` : "（暂无输出）")}
        </pre>
      </section>
    </div>
  );
}

function Detail({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <>
      <dt className="text-[11.5px] text-ink-3 sm:pt-1">{label}</dt>
      <dd className="-mt-1.5 min-w-0 sm:mt-0 sm:pt-0.5">{children}</dd>
    </>
  );
}

/**
 * Live connect info of an interactive dev-card job (already resolved against the queue by
 * `jobInteractiveSession`); VS Code stays disabled until Slurm places it.
 */
export function InteractiveConnect({ session, compact = false }: { session: LiveInteractiveSession; compact?: boolean }) {
  const pending = session.pending;
  const srun = session.srunAttachCommand;
  const ssh = session.sshCommand;
  const vscode = safeVscodeUri(session.vscodeUri);
  if (compact) {
    return (
      <div data-testid="job-interactive" className="mt-1.5 flex min-w-0 flex-wrap items-center gap-1.5">
        {ssh ? <CopyButton value={ssh} label="SSH" title={`复制：${ssh}`} /> : null}
        <CopyButton value={srun} label="srun 接入" title={`复制：${srun}`} />
        {vscode && !pending ? (
          <a
            href={vscode}
            className="inline-flex h-6 items-center gap-1 rounded-md bg-surface px-2 text-[11px] font-medium text-ink-2 ring-1 ring-inset ring-line-strong hover:bg-surface-2 hover:text-ink"
          >
            <SquareTerminal className="size-3 shrink-0" />
            VS Code
          </a>
        ) : (
          <span className="text-[11px] text-ink-4">{pending ? "等待分配节点…" : "VS Code 链接不可用"}</span>
        )}
      </div>
    );
  }
  return (
    <div data-testid="job-interactive" className="mt-3 space-y-1.5 rounded-lg bg-surface-2/60 px-3 py-2.5 ring-1 ring-inset ring-line">
      <div className="flex min-w-0 items-center gap-2 text-[12px] font-medium text-ink">
        <SquareTerminal className="size-3.5 shrink-0 text-ink-3" />
        交互式开发卡
        <span className="ml-auto text-[11px] font-normal text-ink-3">{pending ? "等待分配节点…" : `已分配 ${session.node ?? ""}`}</span>
      </div>
      {ssh && <CopyField label="SSH" value={ssh} />}
      <CopyField label="接入" value={srun} />
      <div className="flex justify-end">
        {vscode && !pending ? (
          <a
            href={vscode}
            className="inline-flex h-7 items-center gap-1.5 rounded-md bg-ink px-2.5 text-[12px] font-medium text-canvas hover:bg-ink/88"
          >
            <SquareTerminal className="size-3.5 shrink-0" />
            在 VS Code 中打开
          </a>
        ) : (
          <Button size="sm" variant="secondary" disabled title="Slurm 尚未分配节点，分配后即可连接">
            {pending ? "等待分配节点…" : "VS Code 链接不可用"}
          </Button>
        )}
      </div>
    </div>
  );
}
