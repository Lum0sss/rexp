"""Read-only GPU Health Inspection collector with P8 Gen1 power-saving & faulty-GPU tolerance.

Features:
- Queries `pstate` alongside PCIe gen/width, temp, power, util, throttle reasons (`0xE8` thermal/hw mask).
- When `pstate == "P8"` (or low-power idle `util <= 5` and `powerW <= 25`), PCIe Gen < GenMax is marked
  `pciePowerSaving=True` / `pcieStatus="idle_power_saving"` with NO warning finding.
- Respects node `excludedGpus` BEFORE checking `_NVML_FAIL_RE`, so a broken excluded GPU printing
  `Unknown Error` does not pollute healthy GPU alerts or cause node-wide critical failure.
- Normalizes PCIe bus IDs (4-hex vs 8-hex domain) so ECC/remapper/retired-page matching is exact.
- Detects V100 `Pending Page Blacklist : Yes` and `SRAM Uncorrectable`.
"""
from __future__ import annotations

import csv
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

_NVML_FAIL_RE = re.compile(r"NVML|Unknown Error|Failed to initialize|NVIDIA-SMI has failed", re.IGNORECASE)
_PSTATE_RE = re.compile(r"^P\d+$")
_PCIE_BUS_RE = re.compile(r"^(?:([0-9A-Fa-f]{4,8}):)?([0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])$")
_DETAIL_GPU_HDR_RE = re.compile(
    r"^GPU\s+((?:[0-9A-Fa-f]{4,8}:)?[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])\s*$"
)
# Ignore gpu_idle (0x01) and sw_power_cap (0x04); warn on hw_slowdown (0x08),
# hw_thermal (0x20), sw_thermal (0x40), and hw_power_brake (0x80) -> 0xE8.
_THROTTLE_WARN_MASK = 0xE8


def _is_sentinel(val: str) -> bool:
    s = str(val or "").strip()
    if not s or (s.startswith("[") and s.endswith("]")):
        return True
    if s.upper() in ("N/A", "NOT SUPPORTED", "NONE", "-"):
        return True
    return bool(_NVML_FAIL_RE.search(s))


def normalize_pcie_bus_id(raw: str | None) -> str:
    """Normalize 4-hex (`0000:86:00.0`) and 8-hex (`00000000:86:00.0`) PCIe bus IDs to 8-hex uppercase."""
    text = str(raw or "").strip().upper()
    if not text or _is_sentinel(text):
        return ""
    m = _PCIE_BUS_RE.fullmatch(text)
    if not m:
        return ""
    domain = (m.group(1) or "00000000").zfill(8)
    return f"{domain}:{m.group(2)}"


def _parse_csv_row(line: str) -> list[str]:
    try:
        rows = list(csv.reader([line], skipinitialspace=True))
        if rows:
            return [x.strip() for x in rows[0]]
    except csv.Error:
        pass
    return [x.strip() for x in line.split(",")]


def parse_gpu_health_output(
    csv_out: str,
    detail_out: str = "",
    *,
    excluded_gpus: Sequence[int] | None = None,
    excluded_gpu_reasons: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse `nvidia-smi` CSV + `-q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC` output."""
    excluded_set = {int(i) for i in (excluded_gpus or []) if not isinstance(i, bool) and int(i) >= 0}
    excl_reasons = dict(excluded_gpu_reasons or {})

    findings: list[dict[str, str]] = []
    gpus: list[dict[str, Any]] = []
    excluded_buses: set[str] = set()

    for raw in str(csv_out or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        c = _parse_csv_row(line)

        # Check excluded_gpus BEFORE _NVML_FAIL_RE so a faulty excluded GPU printing
        # `0, [Unknown Error], ...` stays shielded instead of raising a node-wide critical!
        first_idx = num_or_null(c[0]) if len(c) >= 2 else None
        if first_idx is not None and int(first_idx) in excluded_set:
            idx = int(first_idx)
            excl_reason = excl_reasons.get(str(idx), "hardware_fault")
            bus_raw = c[3] if len(c) > 3 and not _is_sentinel(c[3]) else ""
            bus_norm = normalize_pcie_bus_id(bus_raw)
            if bus_norm:
                excluded_buses.add(bus_norm)
            raw_uuid = c[1] if len(c) > 1 and not _is_sentinel(c[1]) else f"excluded-gpu-{idx}"
            raw_name = c[2] if len(c) > 2 and not _is_sentinel(c[2]) else "Excluded GPU"
            gpus.append(
                {
                    "index": idx,
                    "uuid": raw_uuid,
                    "name": raw_name,
                    "pciBusId": bus_norm or bus_raw,
                    "pcieGenCur": None,
                    "pcieGenMax": None,
                    "pcieWidthCur": None,
                    "pcieWidthMax": None,
                    "pciePowerSaving": False,
                    "pcieStatus": "excluded",
                    "pstate": None,
                    "tempC": None,
                    "powerW": None,
                    "util": 0,
                    "throttleHex": "",
                    "eccMode": "Excluded",
                    "excluded": True,
                    "excludedReason": excl_reason,
                }
            )
            findings.append(
                {
                    "severity": "info",
                    "gpu": f"GPU{idx}",
                    "message": f"已按节点配置屏蔽（{excl_reason}），不参与调度与告警",
                }
            )
            continue

        if _NVML_FAIL_RE.search(line):
            findings.append({"severity": "critical", "gpu": "ALL", "message": f"NVML 打不开：{line}"})
            continue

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
        raw_pstate = c[12].strip().upper() if len(c) >= 13 and c[12].strip() else ""
        pstate = raw_pstate if _PSTATE_RE.fullmatch(raw_pstate) else None
        bus_norm = normalize_pcie_bus_id(c[3])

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
            "pciBusId": bus_norm or c[3],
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
            "excluded": False,
            "excludedReason": None,
        }
        gpus.append(gpu_entry)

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

        try:
            t_val = int(throttle, 16) if throttle.lower().startswith("0x") else 0
        except ValueError:
            t_val = 0
        if (t_val & _THROTTLE_WARN_MASK) != 0:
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
        hdr = _DETAIL_GPU_HDR_RE.match(line)
        if hdr:
            cur_gpu = normalize_pcie_bus_id(hdr.group(1)) or hdr.group(1).upper()
            continue

        if cur_gpu in excluded_buses:
            continue

        ecc_cur = re.match(r"^Current\s*:\s*(Enabled|Disabled)", line, re.IGNORECASE)
        if ecc_cur:
            ecc_by_bus[cur_gpu] = ecc_cur.group(1)
            continue

        if re.search(r"Remapping Failure Occurred\s*:\s*Yes", line, re.IGNORECASE):
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": "行重映射失败 (Remapping Failure)"})
        if re.search(r"Pending(?:\s+Page\s+Blacklist)?\s*:\s*Yes", line, re.IGNORECASE):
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
        sram_uncorr = re.search(r"SRAM Uncorrectable\s*:\s*(\d+)", line, re.IGNORECASE)
        if sram_uncorr and int(sram_uncorr.group(1)) > 0:
            findings.append({"severity": "critical", "gpu": cur_gpu, "message": f"SRAM 不可纠正 ECC {sram_uncorr.group(1)}"})

    for g in gpus:
        bus = normalize_pcie_bus_id(g.get("pciBusId"))
        if bus and bus in ecc_by_bus and not g.get("excluded"):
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
        return None

    def probe_node(self, node: Mapping[str, Any], ssh_runner: Any) -> dict[str, Any]:
        """Run a one-shot read-only health check on `node`."""
        ssh = node.get("ssh")
        if not ssh:
            raise ValueError("Node does not expose SSH/local access for health probe")
        excluded_gpus = list(node.get("excludedGpus") or [])
        excluded_reasons = dict(node.get("excludedGpuReasons") or {})
        csv_cmd = f"nvidia-smi --query-gpu={HEALTH_CSV_FIELDS} --format=csv,noheader,nounits"
        csv_res = ssh_runner.exec(ssh, csv_cmd, timeout_s=20.0)
        csv_text = str(csv_res.get("stdout") or "")

        # Pre-parse CSV to discover healthy indices so `-q` does not poke broken excluded GPUs
        pre_report = parse_gpu_health_output(
            csv_text,
            "",
            excluded_gpus=excluded_gpus,
            excluded_gpu_reasons=excluded_reasons,
        )
        healthy_idxs = sorted(int(g["index"]) for g in pre_report["gpus"] if not g.get("excluded"))
        if excluded_gpus and not healthy_idxs:
            detail_res: dict[str, Any] = {"ok": True, "returncode": 0, "stdout": "", "stderr": ""}
            detail_text = ""
        else:
            idx_flag = f" -i {','.join(str(i) for i in healthy_idxs)}" if (excluded_gpus and healthy_idxs) else ""
            detail_cmd = f"nvidia-smi{idx_flag} -q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC"
            detail_res = ssh_runner.exec(ssh, detail_cmd, timeout_s=20.0)
            detail_text = str(detail_res.get("stdout") or "")
        report = parse_gpu_health_output(
            csv_text,
            detail_text,
            excluded_gpus=excluded_gpus,
            excluded_gpu_reasons=excluded_reasons,
        )

        if not csv_res.get("ok") and not report["gpus"]:
            err_msg = (csv_res.get("stderr") or csv_text or f"exit code {csv_res.get('returncode')}").strip()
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

        if not detail_res.get("ok"):
            err_detail = (detail_res.get("stderr") or f"exit code {detail_res.get('returncode')}").strip()
            report["findings"].append(
                {
                    "severity": "warn",
                    "gpu": "ALL",
                    "message": f"ECC/行重映射详情查询部分或全部失败 ({err_detail[:120]})",
                }
            )
            if report["status"] == "healthy":
                report["status"] = "warn"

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
