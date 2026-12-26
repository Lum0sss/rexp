"""Zero-agent Windows CPU & memory streaming collector via PowerShell CIM."""
from __future__ import annotations

import base64
import time
from typing import Any, Mapping

from rexp.hub.plugins.collectors.linux_cpu import parse_cpu_stat_line


def build_win_cpu_command(interval_ms: int) -> str:
    ms = max(500, int(interval_ms))
    ps = (
        "$ic=[Globalization.CultureInfo]::InvariantCulture; $n=0.0\n"
        "while ($true) {\n"
        "  try {\n"
        "    $procs=Get-CimInstance Win32_Processor\n"
        "    if ($n -le 0) {\n"
        "      $n=[double](($procs | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum)\n"
        "      if ($n -le 0) { $n=[double][Environment]::ProcessorCount }\n"
        "    }\n"
        "    $c=($procs | Measure-Object -Property LoadPercentage -Average).Average\n"
        "    if ($null -eq $c) { $c=0.0 } else { $c=[double]$c }\n"
        "    $o=Get-CimInstance Win32_OperatingSystem\n"
        "    $tot=[double]$o.TotalVisibleMemorySize * 1024.0\n"
        "    $free=[double]$o.FreePhysicalMemory * 1024.0\n"
        "    $used=[Math]::Max(0.0, $tot - $free)\n"
        "    [Console]::Out.WriteLine([string]::Format($ic, 'CPUSTAT {0:F2} {1:F0} {2:F0} {3:F0} - 0', "
        "($c * $n / 100.0), $n, $used, $tot))\n"
        "    [Console]::Out.Flush()\n"
        "  } catch { }\n"
        f"  Start-Sleep -Milliseconds {ms}\n"
        "}"
    )
    encoded = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


class WinCpuCollector:
    id = "win-cpu"
    name = "Windows CPU & Memory Collector"
    version = "0.2.0"
    channel = "cpu"
    description = "通过 PowerShell CIM 采集 Windows 宿主机 CPU 与物理内存占用。"

    def supports(self, node: Mapping[str, Any]) -> bool:
        return bool(node.get("ssh") and node.get("os") == "windows")

    def attach(self, node: Mapping[str, Any], ctx: Any) -> Any:
        cfg = ctx.get_plugin_config() or {}
        interval_ms = max(1000, int(cfg.get("intervalMs", 2000)))
        node_id = str(node["id"])
        cmd = build_win_cpu_command(interval_ms)

        def _on_state(state: str, detail: dict[str, Any]) -> None:
            retry_ms = detail.get("retryInMs")
            err_msg = "" if state == "connected" else (f"重连中 ({round(retry_ms / 1000)}s)" if retry_ms else "")
            ctx.store.set_channel_status(
                node_id,
                "cpu",
                {"state": state, "error": err_msg, "at": int(time.time() * 1000)},
            )

        def _on_line(line: str) -> None:
            cpu = parse_cpu_stat_line(line)
            if cpu:
                ctx.store.update_cpu(node_id, cpu)

        def _on_error(msg: str) -> None:
            ctx.store.set_channel_status(
                node_id,
                "cpu",
                {"state": "error", "error": msg, "at": int(time.time() * 1000)},
            )

        return ctx.ssh_runner.stream(
            node["ssh"],
            cmd,
            on_line=_on_line,
            on_state=_on_state,
            on_error=_on_error,
        )
