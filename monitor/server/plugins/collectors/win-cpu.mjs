// Windows CPU & memory streaming collector via PowerShell CIM (ported from grab/watch.mjs).
import { parseCpuStatLine } from "./linux-cpu.mjs";

export function buildWinCpuCommand(ms) {
  const ps = `$n=[Environment]::ProcessorCount; $ic=[Globalization.CultureInfo]::InvariantCulture
while ($true) {
  $c=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
  $o=Get-CimInstance Win32_OperatingSystem
  [Console]::Out.WriteLine([string]::Format($ic, 'CPUSTAT {0:F2} {1} {2} {3} - 0', $c*$n/100, $n, ($o.TotalVisibleMemorySize-$o.FreePhysicalMemory)*1024, $o.TotalVisibleMemorySize*1024))
  [Console]::Out.Flush(); Start-Sleep -Milliseconds ${ms}
}`;
  const encoded = Buffer.from(ps, "utf16le").toString("base64");
  return `powershell -NoProfile -NonInteractive -EncodedCommand ${encoded}`;
}

export const winCpuCollector = {
  id: "win-cpu",
  name: "Windows CPU & Memory Collector",
  version: "0.1.0",
  channel: "cpu",
  description: "通过 PowerShell CIM 采集 Windows 宿主机 CPU 与物理内存占用。",
  supports(node) {
    return Boolean(node.ssh && node.os === "windows");
  },
  attach(node, ctx) {
    const intervalMs = ctx.getPluginConfig()?.intervalMs ?? 3000;
    const cmd = buildWinCpuCommand(Math.max(1000, intervalMs));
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
