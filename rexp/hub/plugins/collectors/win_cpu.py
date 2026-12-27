"""Zero-agent Windows CPU & memory streaming collector via Win32 kernel32 APIs (zero WMI, orphan-safe)."""
from __future__ import annotations

import base64
import time
from typing import Any, Mapping

from rexp.hub.plugins.collectors.linux_cpu import parse_cpu_stat_line


def build_win_cpu_command(interval_ms: int) -> str:
    """Build a compact encoded PowerShell command (<7.5 KB, safely under cmd.exe 8191-char limit).

    Safety guarantees:
    1. Zero WMI / CIM queries: uses native `kernel32.dll` (`GetSystemTimes` + `GlobalMemoryStatusEx`),
       avoiding `WmiPrvSE.exe` CPU spikes completely.
    2. Orphan-proof across Windows OpenSSH (`sshd.exe` / `sshd-session.exe` -> `cmd.exe` -> `powershell.exe`):
       - Walks up the ancestor chain (up to 4 hops) via `NtQueryInformationProcess` (no WMI)
         and probes `HasExited` before monitoring each ancestor so non-admin SSH accounts skip
         inaccessible `SYSTEM`-owned `sshd.exe` instead of exiting on tick 1; if ANY monitored
         ancestor exits, this collector exits immediately.
       - Writes each line via native Win32 `WriteFile(GetStdHandle(-11), ...)` so a broken pipe
         (`WriteFile == false`) exits immediately without waiting on .NET console buffering.
    """
    ms = max(500, int(interval_ms))
    cs = (
        "using System;using System.Collections.Generic;using System.Diagnostics;using System.Runtime.InteropServices;using System.Text;"
        "public static class S{"
        "[StructLayout(LayoutKind.Sequential)]public struct FT{public uint L,H;}"
        "[StructLayout(LayoutKind.Sequential)]public class MS{public uint l=(uint)Marshal.SizeOf(typeof(MS)),ld;"
        "public ulong tp,ap,tpf,apf,tv,av,aev;}"
        "[StructLayout(LayoutKind.Sequential)]struct PB{public IntPtr a,b,c,d,e,p;}"
        "[DllImport(\"kernel32.dll\")]public static extern bool GetSystemTimes(out FT i,out FT k,out FT u);"
        "[DllImport(\"kernel32.dll\")]public static extern bool GlobalMemoryStatusEx([In,Out]MS m);"
        "[DllImport(\"kernel32.dll\")]static extern IntPtr GetStdHandle(int n);"
        "[DllImport(\"kernel32.dll\",SetLastError=true)]static extern bool WriteFile(IntPtr h,byte[] b,uint n,out uint w,IntPtr o);"
        "[DllImport(\"ntdll.dll\")]static extern int NtQueryInformationProcess(IntPtr h,int c,ref PB b,int s,out int r);"
        "static ulong U(FT f){return((ulong)f.H<<32)|f.L;}"
        "static int PP(IntPtr h){try{var b=new PB();int r;if(NtQueryInformationProcess(h,0,ref b,Marshal.SizeOf(b),out r)==0)return b.p.ToInt32();}catch{}return -1;}"
        "public static Process[] Anc(){"
        "var ls=new List<Process>();int cur=PP(Process.GetCurrentProcess().Handle);"
        "for(int i=0;i<4&&cur>4;i++){try{var p=Process.GetProcessById(cur);"
        "var nm=p.ProcessName.ToLowerInvariant();"
        "try{bool _=p.HasExited;ls.Add(p);}catch{p.Dispose();break;}"
        "if(nm==\"sshd\"||nm==\"sshd-session\")break;cur=PP(p.Handle);}catch{break;}}"
        "return ls.ToArray();}"
        "public static bool Alive(Process[] a){foreach(var p in a){try{if(p.HasExited)return false;}catch{return false;}}return true;}"
        "public static bool Out(string s){var b=Encoding.UTF8.GetBytes(s+\"\\n\");uint w;return WriteFile(GetStdHandle(-11),b,(uint)b.Length,out w,IntPtr.Zero)&&w==b.Length;}"
        "public static ulong[] C(){FT i,k,u;GetSystemTimes(out i,out k,out u);return new[]{U(i),U(k),U(u)};}"
        "public static ulong[] M(){var m=new MS();if(!GlobalMemoryStatusEx(m))return new[]{0UL,0UL};return new[]{m.tp>=m.ap?m.tp-m.ap:0UL,m.tp};}"
        "}"
    )
    ps = (
        "$ErrorActionPreference='Stop';"
        f"Add-Type -TypeDefinition '{cs}';"
        "$ic=[Globalization.CultureInfo]::InvariantCulture;"
        "$n=[double][Environment]::ProcessorCount;"
        "$anc=[S]::Anc();"
        "$a=[S]::C();"
        "while($true){"
        f"Start-Sleep -Milliseconds {ms};"
        "if(-not [S]::Alive($anc)){break};"
        "$b=[S]::C();$di=[double]($b[0]-$a[0]);$t=[double](($b[1]-$a[1])+($b[2]-$a[2]));$a=$b;"
        "$pct=if($t -gt 0){[Math]::Max(0.0,[Math]::Min(100.0,(($t-$di)/$t)*100.0))}else{0.0};"
        "$m=[S]::M();"
        "$ln=[string]::Format($ic,'CPUSTAT {0:F2} {1:F0} {2:F0} {3:F0} - 0',($pct*$n/100.0),$n,[double]$m[0],[double]$m[1]);"
        "if(-not [S]::Out($ln)){break}"
        "}"
    )
    encoded = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


class WinCpuCollector:
    id = "win-cpu"
    name = "Windows CPU & Memory Collector"
    version = "0.3.0"
    channel = "cpu"
    description = "通过原生 Win32 内核 API 采集 Windows 宿主机 CPU 与物理内存占用（零 WMI，祖先链与断管双检测防孤儿）。"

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
