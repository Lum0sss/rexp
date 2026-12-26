"""Zero-agent Linux CPU & memory streaming collector (cgroup v1/v2 + bare-metal /proc)."""
from __future__ import annotations

import time
from typing import Any, Mapping

from rexp.hub.kernel.contracts import num_or_null


def build_linux_cpu_script(sec: float) -> str:
    return (
        "cg=/sys/fs/cgroup; v=0; q=0\n"
        "if [ -r $cg/cpu.max ]; then v=2; read a b < $cg/cpu.max; "
        "[ \"$a\" != max ] && q=$(awk -v a=$a -v b=$b 'BEGIN{printf \"%.2f\", a/b}')\n"
        "elif [ -r $cg/cpuacct/cpuacct.usage ]; then v=1; "
        "a=$(cat $cg/cpu/cpu.cfs_quota_us); b=$(cat $cg/cpu/cpu.cfs_period_us); "
        "[ \"$a\" -gt 0 ] && q=$(awk -v a=$a -v b=$b 'BEGIN{printf \"%.2f\", a/b}'); fi\n"
        "if [ \"$q\" = 0 ]; then cores=$(nproc); isc=0; else cores=$q; isc=1; fi\n"
        "busy() { case $v in 2) sed -n 's/^usage_usec //p' $cg/cpu.stat;; "
        "1) echo $(( $(cat $cg/cpuacct/cpuacct.usage) / 1000 ));;\n"
        "  *) awk '/^cpu /{printf \"%.0f\\n\", ($2+$3+$4+$7+$8+$9)*10000}' /proc/stat;; esac; }\n"
        "mem() { if [ $v = 2 ] && [ \"$(cat $cg/memory.max 2>/dev/null)\" != max ] && [ -r $cg/memory.max ]; then\n"
        "    i=$(sed -n 's/^inactive_file //p' $cg/memory.stat 2>/dev/null); i=${i:-0}\n"
        "    echo $(( $(cat $cg/memory.current) - i )) $(cat $cg/memory.max)\n"
        "  elif [ $v = 1 ] && [ $(( $(cat $cg/memory/memory.limit_in_bytes) >> 50 )) = 0 ]; then\n"
        "    i=$(sed -n 's/^total_inactive_file //p' $cg/memory/memory.stat 2>/dev/null); i=${i:-0}\n"
        "    echo $(( $(cat $cg/memory/memory.usage_in_bytes) - i )) $(cat $cg/memory/memory.limit_in_bytes)\n"
        "  else awk '/^MemTotal/{t=$2} /^MemAvailable/{a=$2} END{printf \"%.0f %.0f\\n\", (t-a)*1024, t*1024}' /proc/meminfo; fi; }\n"
        "load() { if [ \"$q\" = 0 ]; then cut -d' ' -f1 /proc/loadavg; else echo -; fi; }\n"
        "p=$(busy); t=$(date +%s%N)\n"
        f"while sleep {sec}; do b=$(busy); n=$(date +%s%N)\n"
        "  echo \"CPUSTAT $(awk -v b=$b -v p=$p -v n=$n -v t=$t 'BEGIN{printf \"%.2f\", (b-p)*1000/(n-t)}') $cores $(mem) $(load) $isc\"; p=$b; t=$n; done"
    )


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
