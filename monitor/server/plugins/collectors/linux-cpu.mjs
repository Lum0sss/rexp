// Linux CPU & memory streaming collector (cgroup v1/v2 container-aware + bare-metal /proc).
// Ported from grab/watch.mjs with clean parser extraction.
import { numOrNull } from "../../core/types.mjs";

export function buildLinuxCpuScript(sec) {
  return `cg=/sys/fs/cgroup; v=0; q=0
if [ -r $cg/cpu.max ]; then v=2; read a b < $cg/cpu.max; [ "$a" != max ] && q=$(awk -v a=$a -v b=$b 'BEGIN{printf "%.2f", a/b}')
elif [ -r $cg/cpuacct/cpuacct.usage ]; then v=1; a=$(cat $cg/cpu/cpu.cfs_quota_us); b=$(cat $cg/cpu/cpu.cfs_period_us); [ "$a" -gt 0 ] && q=$(awk -v a=$a -v b=$b 'BEGIN{printf "%.2f", a/b}'); fi
if [ "$q" = 0 ]; then cores=$(nproc); isc=0; else cores=$q; isc=1; fi
busy() { case $v in 2) sed -n 's/^usage_usec //p' $cg/cpu.stat;; 1) echo $(( $(cat $cg/cpuacct/cpuacct.usage) / 1000 ));;
  *) awk '/^cpu /{printf "%.0f\\n", ($2+$3+$4+$7+$8+$9)*10000}' /proc/stat;; esac; }
mem() { if [ $v = 2 ] && [ "$(cat $cg/memory.max 2>/dev/null)" != max ] && [ -r $cg/memory.max ]; then
    echo $(( $(cat $cg/memory.current) - $(sed -n 's/^inactive_file //p' $cg/memory.stat) )) $(cat $cg/memory.max)
  elif [ $v = 1 ] && [ $(( $(cat $cg/memory/memory.limit_in_bytes) >> 50 )) = 0 ]; then
    echo $(( $(cat $cg/memory/memory.usage_in_bytes) - $(sed -n 's/^total_inactive_file //p' $cg/memory/memory.stat) )) $(cat $cg/memory/memory.limit_in_bytes)
  else awk '/^MemTotal/{t=$2} /^MemAvailable/{a=$2} END{printf "%.0f %.0f\\n", (t-a)*1024, t*1024}' /proc/meminfo; fi; }
load() { if [ "$q" = 0 ]; then cut -d' ' -f1 /proc/loadavg; else echo -; fi; }
p=$(busy); t=$(date +%s%N)
while sleep ${sec}; do b=$(busy); n=$(date +%s%N)
  echo "CPUSTAT $(awk -v b=$b -v p=$p -v n=$n -v t=$t 'BEGIN{printf "%.2f", (b-p)*1000/(n-t)}') $cores $(mem) $(load) $isc"; p=$b; t=$n; done`;
}

export function parseCpuStatLine(line) {
  const c = line.trim().split(/\s+/);
  if (c[0] !== "CPUSTAT" || c.length < 6) return null;
  const usedCores = numOrNull(c[1]);
  const cores = numOrNull(c[2]);
  const memUsedBytes = numOrNull(c[3]);
  const memTotalBytes = numOrNull(c[4]);
  if (usedCores === null || cores === null || memUsedBytes === null || memTotalBytes === null) return null;
  return {
    usedCores: Math.max(0, usedCores),
    cores,
    memUsedBytes: Math.max(0, memUsedBytes),
    memTotalBytes,
    load1: c[5] ?? "-",
    isContainer: c[6] === "1",
  };
}

export const linuxCpuCollector = {
  id: "linux-cpu",
  name: "Linux CPU & Memory Collector",
  version: "0.1.0",
  channel: "cpu",
  description: "容器 cgroup v1/v2 配额感知与裸机 /proc CPU/内存/负载实时采集。",
  supports(node) {
    return Boolean(node.ssh && node.os === "linux");
  },
  attach(node, ctx) {
    const intervalMs = ctx.getPluginConfig()?.intervalMs ?? 2000;
    const cmd = buildLinuxCpuScript(Math.max(1, intervalMs / 1000));
    return ctx.sshRunner.stream(node.ssh, cmd, {
      onState: (state, detail) => {
        ctx.store.setChannelStatus(node.id, "cpu", {
          state,
          error: state === "connected" ? "" : (detail?.retryInMs ? `重连中 (${Math.round(detail.retryInMs / 1000)}s)` : ""),
          at: Date.now(),
        });
      },
      onError: (err) => {
        ctx.store.setChannelStatus(node.id, "cpu", { state: "error", error: err, at: Date.now() });
      },
      onLine: (line) => {
        const parsed = parseCpuStatLine(line);
        if (!parsed) return;
        ctx.store.updateCpu(node.id, parsed);
        ctx.store.setChannelStatus(node.id, "cpu", { state: "connected", error: "", at: Date.now() });
      },
    });
  },
};
