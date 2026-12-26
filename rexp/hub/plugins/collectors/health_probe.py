"""Read-only GPU Health Inspection collector with 4080S P8 Gen1 power-saving fix.

Fixes the false-positive PCIe Gen1 yellow warning on idle GPUs (e.g. RTX 4080 SUPER
dropping to PCIe Gen1 at P8 idle power-saving state):
- Queries `pstate` alongside PCIe gen/width, temp, power, util, throttle reasons.
- When `pstate == "P8"` (or low-power idle `util <= 5` and `powerW <= 25`), PCIe
  Gen < GenMax is marked `pciePowerSaving=True` / `pcieStatus="idle_power_saving"`
  with NO warning finding.
- Under active load (e.g. `P2`/`P0` or `util > 5` / `powerW > 25`), PCIe Gen < GenMax
  accurately raises a `warn` finding.
- Respects node `excludedGpus` (e.g. known faulty V100) by tagging `excluded=True`
  and recording an informational note instead of polluting healthy GPU alerts.
"""
from __future__ import annotations

import re
import time
from typing import Any, Mapping, Sequence

from rexp.hub.kernel.contracts import num_or_null

HEALTH_CSV_FIELDS = ",".join(
    [
        "index",
        "uuid",
        "name",
        "pci.bus_id",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
        "temperature.gpu",
        "power.draw",
        "utilization.gpu",
        "clocks_throttle_reasons.active",
        "pstate",
    ]
)

_NVML_FAIL_RE = re.compile(r"NVML|Failed to initialize|NVIDIA-SMI has failed", re.IGNORECASE)


def parse_gpu_health_output(
    csv_out: str,
    detail_out: str = "",
    *,
    excluded_gpus: Sequence[int] | None = None,
    excluded_gpu_reasons: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse `nvidia-smi` CSV + `-q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC` output."""
    excluded_set = {int(i) for i in (excluded_gpus or [])}
    excl_reasons = dict(excluded_gpu_reasons or {})

    findings: list[dict[str, str]] = []
    gpus: list[dict[str, Any]] = []
    excluded_buses: set[str] = set()

    for raw in str(csv_out or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _NVML_FAIL_RE.search(line):
            findings.append({"severity": "critical", "gpu": "ALL", "message": f"NVML 打不开：{line}"})
            continue

        c = [x.strip() for x in line.split(",")]
        if len(c) < 12:
            continue
        idx_val = num_or_null(c[0])
        if idx_val is None:
            continue
        idx = int(idx_val)

        gen_cur = num_or_null(c[4])
        gen_max = num_or_null(c[5])
        width_cur = num_or_null(c[6])
        width_max = num_or_null(c[7])
        temp_c = num_or_null(c[8])
        power_w = num_or_null(c[9])
        util = num_or_null(c[10])
        throttle = c[11]
        pstate = c[12].strip().upper() if len(c) >= 13 and c[12].strip() else None

        is_excluded = idx in excluded_set
        excl_reason = excl_reasons.get(str(idx), "hardware_fault") if is_excluded else None
        bus_upper = c[3].upper()
        if is_excluded and bus_upper:
            excluded_buses.add(bus_upper)

        is_idle_power_saving = (pstate == "P8") or (
            util is not None and util <= 5 and power_w is not None and power_w <= 25
        )
        pcie_gen_lower = gen_cur is not None and gen_max is not None and gen_cur < gen_max
        pcie_power_saving = bool(pcie_gen_lower and is_idle_power_saving)
        if pcie_power_saving:
            pcie_status = "idle_power_saving"
        elif pcie_gen_lower:
            pcie_status = "degraded"
        else:
            pcie_status = "optimal"

        gpu_entry: dict[str, Any] = {
            "index": idx,
            "uuid": c[1],
            "name": c[2],
            "pciBusId": c[3],
            "pcieGenCur": int(gen_cur) if gen_cur is not None else None,
            "pcieGenMax": int(gen_max) if gen_max is not None else None,
            "pcieWidthCur": int(width_cur) if width_cur is not None else None,
            "pcieWidthMax": int(width_max) if width_max is not None else None,
            "pciePowerSaving": pcie_power_saving,
            "pcieStatus": pcie_status,
            "pstate": pstate,
            "tempC": temp_c,
            "powerW": power_w,
            "util": util,
            "throttleHex": throttle,
            "eccMode": "Unknown",
            "excluded": is_excluded,
            "excludedReason": excl_reason,
        }
        gpus.append(gpu_entry)

        if is_excluded:
            findings.append(
                {
                    "severity": "info",
                    "gpu": f"GPU{idx}",
                    "message": f"已按节点配置屏蔽（{excl_reason}），不参与调度与告警",
                }
            )
            continue

        if pcie_gen_lower and not pcie_power_saving:
            findings.append(
                {
                    "severity": "warn",
                    "gpu": f"GPU{idx}",
                    "message": (
                        f"PCIe 链路速率低于上限（{pstate or '负载中'}）："
                        f"Gen{int(gen_cur)}（最大 Gen{int(gen_max)}）"
                    ),
                }
            )

        if width_cur is not None and width_max is not None and width_cur < width_max:
            findings.append(
                {
                    "severity": "warn",
                    "gpu": f"GPU{idx}",
                    "message": f"PCIe 通道宽度低于上限：x{int(width_cur)}（最大 x{int(width_max)}）",
                }
            )

        # Ignore idle / sw_power_cap normal bits; warn on thermal/hw slowdown (bitmask 0x60)
        try:
            t_val = int(throttle, 16) if throttle.lower().startswith("0x") else 0
        except ValueError:
            t_val = 0
        if (t_val & 0x60) != 0:
            findings.append(
                {
                    "severity": "warn",
                    "gpu": f"GPU{idx}",
                    "message": f"存在硬件/温度降频标记 ({throttle})",
                }
            )

    # Parse `nvidia-smi -q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC`
    cur_gpu = "GPU?"
    ecc_by_bus: dict[str, str] = {}
    for raw in str(detail_out or "").splitlines():
        line = raw.strip()
        hdr = re.match(r"^GPU\s+(\S+)", line)
        if hdr:
            cur_gpu = hdr.group(1).upper()
            continue

        ecc_cur = re.match(r"^Current\s*:\s*(Enabled|Disabled)", line, re.IGNORECASE)
        if ecc_cur:
            ecc_by_bus[cur_gpu] = ecc_cur.group(1)
            continue

        if cur_gpu in excluded_buses:
            continue

        if re.search(r"Remapping Failure Occurred\s*:\s*Yes", line, re.IGNORECASE):
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": "行重映射失败 (Remapping Failure)"})
        if re.search(r"Pending\s*:\s*Yes", line, re.IGNORECASE):
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": "存在待处理的显存行重映射/退役页"})
        uncorr_remap = re.match(r"^Uncorrectable Error\s*:\s*(\d+)", line, re.IGNORECASE)
        if uncorr_remap and int(uncorr_remap.group(1)) > 0:
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": f"不可纠正重映射 {uncorr_remap.group(1)} 次"})
        corr_remap = re.match(r"^Correctable Error\s*:\s*(\d+)", line, re.IGNORECASE)
        if corr_remap and int(corr_remap.group(1)) > 0:
            findings.append({"severity": "warn", "gpu": cur_gpu, "message": f"可纠正重映射 {corr_remap.group(1)} 次"})
        db_ecc = re.search(r"Double Bit ECC\s*:\s*(\d+)", line, re.IGNORECASE)
        if db_ecc and int(db_ecc.group(1)) > 0:
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": f"双比特退役页 {db_ecc.group(1)}"})
        dram_uncorr = re.search(r"DRAM Uncorrectable\s*:\s*(\d+)", line, re.IGNORECASE)
        if dram_uncorr and int(dram_uncorr.group(1)) > 0:
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": f"显存不可纠正 ECC {dram_uncorr.group(1)}"})

    for g in gpus:
        bus = str(g.get("pciBusId") or "").upper()
        if bus in ecc_by_bus:
            g["eccMode"] = ecc_by_bus[bus]

    if any(f["severity"] == "critical" for f in findings):
        status = "critical"
    elif any(f["severity"] == "warn" for f in findings):
        status = "warn"
    else:
        status = "healthy"

    return {
        "checkedAt": int(time.time() * 1000),
        "status": status,
        "gpus": gpus,
        "findings": findings,
    }


class HealthProbeCollector:
    id = "health-probe"
    name = "Read-Only GPU Health Probe"
    version = "0.2.0"
    channel = "health"
    description = "按需只读显存/NVML/PCIe/P-state/ECC 健康体检（零负载，自动识别 P8 空载节能降速不误报）。"

    def supports(self, node: Mapping[str, Any]) -> bool:
        return bool(node.get("ssh") and not node.get("noGpu") and node.get("accelerator") == "nvidia")

    def attach(self, node: Mapping[str, Any], ctx: Any) -> None:
        # On-demand probe only; does not open any background SSH process!
        return None

    def probe_node(self, node: Mapping[str, Any], ssh_runner: Any) -> dict[str, Any]:
        """Run a one-shot read-only health check on `node`."""
        ssh = node.get("ssh")
        if not ssh:
            raise ValueError("Node does not expose SSH/local access for health probe")
        csv_cmd = f"nvidia-smi --query-gpu={HEALTH_CSV_FIELDS} --format=csv,noheader,nounits"
        detail_cmd = "nvidia-smi -q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC"
        csv_res = ssh_runner.exec(ssh, csv_cmd, timeout_s=20.0)
        if not csv_res.get("ok"):
            err_msg = (csv_res.get("stderr") or csv_res.get("stdout") or f"exit code {csv_res.get('returncode')}").strip()
            return {
                "checkedAt": int(time.time() * 1000),
                "status": "critical",
                "gpus": [],
                "findings": [
                    {
                        "severity": "critical",
                        "gpu": "ALL",
                        "message": f"GPU 健康采集失败 (rc={csv_res.get('returncode')}): {err_msg}",
                    }
                ],
            }

        detail_res = ssh_runner.exec(ssh, detail_cmd, timeout_s=20.0)
        csv_text = csv_res.get("stdout") or ""
        detail_text = detail_res.get("stdout") or "" if detail_res.get("ok") else ""
        report = parse_gpu_health_output(
            csv_text,
            detail_text,
            excluded_gpus=node.get("excludedGpus") or [],
            excluded_gpu_reasons=node.get("excludedGpuReasons") or {},
        )
        if not report["gpus"] and not node.get("noGpu"):
            report["status"] = "critical"
            report["findings"].append(
                {
                    "severity": "critical",
                    "gpu": "ALL",
                    "message": "未采集到任何有效 GPU 数据（nvidia-smi 返回空输出）",
                }
            )
        return report
