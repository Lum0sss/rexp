"""Zero-agent Linux CPU & memory streaming collector (cgroup v1/v2 + bare-metal /proc)."""
from __future__ import annotations

import time
from typing import Any, Mapping

from rexp.hub.kernel.contracts import num_or_null


def build_linux_cpu_script(sec: float) -> str:
    """Build a POSIX `env LC_ALL=C sh -c` CPU/memory telemetry script using monotonic `/proc/uptime`."""
    interval = max(0.5, float(sec))
    sleep_arg = str(int(interval)) if interval.is_integer() else f"{interval:g}"
    inner = (
        "cg=/sys/fs/cgroup; v=0; q=0\n"
        "if [ -r \"$cg/cpu.max\" ]; then v=2; read a b < \"$cg/cpu.max\"; "
        "[ -n \"$a\" ] && [ \"$a\" != max ] && [ -n \"$b\" ] && "
        "[ \"$a\" -gt 0 ] 2>/dev/null && [ \"$b\" -gt 0 ] 2>/dev/null && "
        "q=$(awk -v a=\"$a\" -v b=\"$b\" 'BEGIN{printf \"%.2f\", a/b}')\n"
        "elif [ -r \"$cg/cpuacct/cpuacct.usage\" ]; then v=1; "
        "if [ -r \"$cg/cpu/cpu.cfs_quota_us\" ] && [ -r \"$cg/cpu/cpu.cfs_period_us\" ]; then "
        "a=$(cat \"$cg/cpu/cpu.cfs_quota_us\" 2>/dev/null); b=$(cat \"$cg/cpu/cpu.cfs_period_us\" 2>/dev/null); "
        "[ -n \"$a\" ] && [ -n \"$b\" ] && [ \"$a\" -gt 0 ] 2>/dev/null && [ \"$b\" -gt 0 ] 2>/dev/null && "
        "q=$(awk -v a=\"$a\" -v b=\"$b\" 'BEGIN{printf \"%.2f\", a/b}'); fi; fi\n"
        "if [ \"$q\" = 0 ]; then cores=$(nproc 2>/dev/null || grep -c ^processor /proc/cpuinfo); isc=0; "
        "else cores=$q; isc=1; fi\n"
        "busy() { case $v in "
        "2) raw=$(sed -n 's/^usage_usec //p' \"$cg/cpu.stat\" 2>/dev/null); echo \"${raw:-0}\";; "
        "1) raw=$(cat \"$cg/cpuacct/cpuacct.usage\" 2>/dev/null); echo $(( ${raw:-0} / 1000 ));; "
        "*) awk '/^cpu /{printf \"%.0f\\n\", ($2+$3+$4+$7+$8+$9)*10000}' /proc/stat;; esac; }\n"
        "mem() { if [ \"$v\" = 2 ] && [ -r \"$cg/memory.max\" ] && [ -r \"$cg/memory.current\" ]; then\n"
        "    lim=$(cat \"$cg/memory.max\" 2>/dev/null)\n"
        "    if [ -n \"$lim\" ] && [ \"$lim\" != max ] && [ \"$lim\" -gt 0 ] 2>/dev/null; then\n"
        "      i=$(sed -n 's/^inactive_file //p' \"$cg/memory.stat\" 2>/dev/null); i=${i:-0}\n"
        "      cur=$(cat \"$cg/memory.current\" 2>/dev/null); cur=${cur:-0}\n"
        "      used=$(( cur - i )); [ \"$used\" -lt 0 ] && used=0; echo \"$used $lim\"; return; fi\n"
        "  elif [ \"$v\" = 1 ] && [ -r \"$cg/memory/memory.limit_in_bytes\" ] && [ -r \"$cg/memory/memory.usage_in_bytes\" ]; then\n"
        "    lim=$(cat \"$cg/memory/memory.limit_in_bytes\" 2>/dev/null)\n"
        "    if [ -n \"$lim\" ] && [ \"$lim\" -gt 0 ] 2>/dev/null && [ $(( lim >> 50 )) = 0 ]; then\n"
        "      i=$(sed -n 's/^total_inactive_file //p' \"$cg/memory/memory.stat\" 2>/dev/null); i=${i:-0}\n"
        "      cur=$(cat \"$cg/memory/memory.usage_in_bytes\" 2>/dev/null); cur=${cur:-0}\n"
        "      used=$(( cur - i )); [ \"$used\" -lt 0 ] && used=0; echo \"$used $lim\"; return; fi\n"
        "  fi\n"
        "  awk '/^MemTotal/{t=$2} /^MemAvailable/{a=$2} END{u=t-a; if(u<0) u=0; printf \"%.0f %.0f\\n\", u*1024, t*1024}' /proc/meminfo; }\n"
        "load() { if [ \"$q\" = 0 ]; then cut -d' ' -f1 /proc/loadavg; else echo -; fi; }\n"
        "mono_us() { awk '{printf \"%.0f\\n\", $1*1000000}' /proc/uptime; }\n"
        "p=$(busy); t=$(mono_us)\n"
        f"while sleep {sleep_arg}; do b=$(busy); n=$(mono_us)\n"
        "  u=$(awk -v b=\"${b:-0}\" -v p=\"${p:-0}\" -v n=\"${n:-0}\" -v t=\"${t:-0}\" "
        "'BEGIN{dt=n-t; db=b-p; if(dt>0 && db>=0) printf \"%.2f\", db/dt; else printf \"0.00\"}')\n"
        "  echo \"CPUSTAT $u $cores $(mem) $(load) $isc\"; p=$b; t=$n; done"
    )
    escaped = inner.replace("'", "'\"'\"'")
    return f"env LC_ALL=C sh -c '{escaped}'"


def parse_cpu_stat_line(line: str) -> dict[str, Any] | None:
    """Parse `CPUSTAT <usedCores> <cores> <memUsedBytes> <memTotalBytes> <load1> <isContainer>`."""
    parts = str(line or "").strip().split()
    if len(parts) < 7 or parts[0] != "CPUSTAT":
        return None
    used_cores = num_or_null(parts[1])
    cores = num_or_null(parts[2])
    mem_used = num_or_null(parts[3])
    mem_total = num_or_null(parts[4])
    if used_cores is None or cores is None or mem_used is None or mem_total is None:
        return None
    return {
        "usedCores": max(0.0, used_cores),
        "cores": max(0.0, cores),
        "memUsedBytes": max(0, int(mem_used)),
        "memTotalBytes": max(0, int(mem_total)),
        "load1": parts[5],
        "isContainer": parts[6] == "1",
    }


class LinuxCpuCollector:
    id = "linux-cpu"
    name = "Linux CPU & Memory Collector"
    version = "0.2.0"
    channel = "cpu"
    description = "通过 SSH（或本机）采集 Linux 宿主机及 cgroup v1/v2 容器 CPU 核数、负载与可用内存。"

    def supports(self, node: Mapping[str, Any]) -> bool:
        return bool(node.get("ssh") and node.get("os", "linux") == "linux")

    def attach(self, node: Mapping[str, Any], ctx: Any) -> Any:
        cfg = ctx.get_plugin_config() or {}
        sec = max(1.0, float(cfg.get("intervalMs", 2000)) / 1000.0)
        node_id = str(node["id"])
        script = build_linux_cpu_script(sec)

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
            script,
            on_line=_on_line,
            on_state=_on_state,
            on_error=_on_error,
        )
