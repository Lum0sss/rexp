// NVIDIA GPU streaming collector (ported & enhanced from grab/watch.mjs).
// Streams GPU utilization/VRAM/power/temp/fan/clock via persistent `nvidia-smi -lms`,
// plus low-frequency compute-apps polling to surface active PIDs and accurate idle timers.
import { numOrNull } from "../../core/types.mjs";

const GPU_FIELDS = [
  "index",
  "uuid",
  "name",
  "utilization.gpu",
  "memory.used",
  "memory.total",
  "power.draw",
  "power.limit",
  "temperature.gpu",
  "fan.speed",
  "clocks.current.graphics",
].join(",");

export function parseNvidiaSmiLine(line) {
  const trimmed = line.trim();
  if (!trimmed) return null;
  if (/NVML|Unknown Error|Failed to initialize|NVIDIA-SMI has failed/i.test(trimmed)) {
    return { nvmlError: trimmed };
  }
  const cols = trimmed.split(",").map((s) => s.trim());
  if (cols.length < 9) return null;
  const idx = numOrNull(cols[0]);
  if (idx === null) return null;

  return {
    index: idx,
    uuid: cols[1] || `gpu-${idx}`,
    name: cols[2].replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, ""),
    util: numOrNull(cols[3]) ?? 0,
    memUsedMiB: numOrNull(cols[4]) ?? 0,
    memTotalMiB: numOrNull(cols[5]) ?? 0,
    powerW: numOrNull(cols[6]),
    powerLimitW: numOrNull(cols[7]),
    tempC: numOrNull(cols[8]),
    fanPct: numOrNull(cols[9]),
    clockGrMHz: numOrNull(cols[10]),
  };
}

export function parseComputeAppsOutput(stdout) {
  const procs = [];
  for (const rawLine of String(stdout ?? "").split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || /No running processes/i.test(line)) continue;
    const cols = line.split(",").map((s) => s.trim());
    if (cols.length < 4) continue;
    const pid = numOrNull(cols[1]);
    if (pid === null) continue;
    const fullPath = cols[2] ?? "";
    const shortName = fullPath.split(/[/\\]/).at(-1) || fullPath;
    procs.push({
      gpuUuid: cols[0],
      pid,
      name: shortName,
      fullName: fullPath,
      usedMiB: numOrNull(cols[3]) ?? 0,
    });
  }
  return procs;
}

export const nvidiaSmiCollector = {
  id: "nvidia-smi",
  name: "NVIDIA SMI Stream Collector",
  version: "0.1.0",
  channel: "gpu",
  description: "通过 SSH 长连接执行 nvidia-smi -lms 实时采集显卡指标，并低频轮询计算进程与空闲时长。",
  supports(node) {
    return Boolean(node.ssh && !node.noGpu && node.accelerator === "nvidia");
  },
  attach(node, ctx) {
    const cfg = ctx.getPluginConfig();
    const intervalMs = cfg.intervalMs ?? 2000;
    const processPollMs = cfg.processPollMs ?? 10000;
    const monCfg = ctx.configManager.get().plugins.modules?.monitor ?? {};
    const filterRe = node.gpuFilter ? new RegExp(node.gpuFilter) : null;

    const byIdx = new Map();
    let connected = false;
    let procRunning = false;
    let stopped = false;

    const cmd = `nvidia-smi --query-gpu=${GPU_FIELDS} --format=csv,noheader,nounits -lms ${intervalMs}`;
    const stream = ctx.sshRunner.stream(node.ssh, cmd, {
      onState: (state, detail) => {
        connected = state === "connected";
        ctx.store.setChannelStatus(node.id, "gpu", {
          state,
          error: state === "connected" ? "" : (detail?.retryInMs ? `重连中 (${Math.round(detail.retryInMs / 1000)}s)` : ""),
          at: Date.now(),
        });
      },
      onError: (err) => {
        ctx.store.setChannelStatus(node.id, "gpu", {
          state: "error",
          error: err,
          at: Date.now(),
        });
      },
      onLine: (line) => {
        const parsed = parseNvidiaSmiLine(line);
        if (!parsed) return;
        if (parsed.nvmlError) {
          ctx.store.setChannelStatus(node.id, "gpu", {
            state: "nvml-error",
            error: `NVML 异常：${parsed.nvmlError}`,
            at: Date.now(),
          });
          return;
        }
        if (filterRe && !filterRe.test(parsed.name)) return;
        byIdx.set(parsed.index, parsed);
        const sorted = [...byIdx.values()].sort((a, b) => a.index - b.index);
        ctx.store.updateGpus(node.id, sorted, {
          idleUtilThreshold: monCfg.idleUtilThreshold ?? 5,
          idleMemMiBThreshold: monCfg.idleMemMiBThreshold ?? 500,
        });
        ctx.store.setChannelStatus(node.id, "gpu", {
          state: "connected",
          error: "",
          at: Date.now(),
        });
      },
    });

    const pollProcesses = async () => {
      if (stopped || !connected || procRunning) return;
      procRunning = true;
      try {
        const { stdout } = await ctx.sshRunner.exec(
          node.ssh,
          "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader,nounits",
          { timeoutMs: 8000 }
        );
        if (!stopped) {
          ctx.store.updateProcesses(node.id, parseComputeAppsOutput(stdout));
        }
      } catch {
        // Non-fatal: process list is best-effort enrichment
      } finally {
        procRunning = false;
      }
    };

    const procTimer = setInterval(pollProcesses, processPollMs);
    procTimer.unref?.();
    const initialPoll = setTimeout(pollProcesses, 2500);
    initialPoll.unref?.();

    return {
      stop: () => {
        stopped = true;
        clearInterval(procTimer);
        clearTimeout(initialPoll);
        stream.stop();
      },
    };
  },
};
