// Read-only GPU Health Inspection module (ported from grab/dev/gpu_health.sh).
// Parses nvidia-smi output directly in Node.js so the exact same probe works on BOTH Linux & Windows!
import { numOrNull } from "../../core/types.mjs";

const HEALTH_CSV_FIELDS = [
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
].join(",");

export function parseGpuHealthOutput(csvOut, detailOut) {
  const findings = [];
  const gpus = [];

  for (const raw of String(csvOut ?? "").split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (/NVML|Failed to initialize|NVIDIA-SMI has failed/i.test(line)) {
      findings.push({ severity: "critical", gpu: "ALL", message: `NVML 打不开：${line}` });
      continue;
    }
    const c = line.split(",").map((x) => x.trim());
    if (c.length < 12) continue;
    const idx = numOrNull(c[0]);
    if (idx === null) continue;
    const genCur = numOrNull(c[4]);
    const genMax = numOrNull(c[5]);
    const widthCur = numOrNull(c[6]);
    const widthMax = numOrNull(c[7]);
    const throttle = c[11] ?? "";
    const gpu = {
      index: idx,
      uuid: c[1],
      name: c[2],
      pciBusId: c[3],
      pcieGenCur: genCur,
      pcieGenMax: genMax,
      pcieWidthCur: widthCur,
      pcieWidthMax: widthMax,
      tempC: numOrNull(c[8]),
      powerW: numOrNull(c[9]),
      util: numOrNull(c[10]),
      throttleHex: throttle,
      eccMode: "Unknown",
    };
    gpus.push(gpu);

    if (widthCur !== null && widthMax !== null && widthCur < widthMax) {
      findings.push({
        severity: "warn",
        gpu: `GPU${idx}`,
        message: `PCIe 通道宽度低于上限：x${widthCur}（最大 x${widthMax}）`,
      });
    }
    // Ignore idle / sw_power_cap normal bits; warn on thermal/hw slowdown (bitmask 0x40 / 0x20 / 0x80)
    const tVal = throttle.startsWith("0x") ? Number.parseInt(throttle, 16) : 0;
    if ((tVal & 0x60) !== 0) {
      findings.push({
        severity: "warn",
        gpu: `GPU${idx}`,
        message: `存在硬件/温度降频标记 (${throttle})`,
      });
    }
  }

  // Parse `nvidia-smi -q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC`
  let curGpu = "GPU?";
  const eccByBus = new Map();
  for (const raw of String(detailOut ?? "").split(/\r?\n/)) {
    const line = raw.trim();
    const hdr = line.match(/^GPU\s+(\S+)/);
    if (hdr) {
      curGpu = hdr[1];
      continue;
    }
    if (/Remapping Failure Occurred\s*:\s*Yes/i.test(line)) {
      findings.push({ severity: "critical", gpu: curGpu, message: "行重映射失败 (Remapping Failure)" });
    }
    if (/Pending\s*:\s*Yes/i.test(line)) {
      findings.push({ severity: "critical", gpu: curGpu, message: "存在待处理的显存行重映射/退役页" });
    }
    const uncorrRemap = line.match(/^Uncorrectable Error\s*:\s*(\d+)/i);
    if (uncorrRemap && Number(uncorrRemap[1]) > 0) {
      findings.push({ severity: "critical", gpu: curGpu, message: `不可纠正重映射 ${uncorrRemap[1]} 次` });
    }
    const corrRemap = line.match(/^Correctable Error\s*:\s*(\d+)/i);
    if (corrRemap && Number(corrRemap[1]) > 0) {
      findings.push({ severity: "warn", gpu: curGpu, message: `可纠正重映射 ${corrRemap[1]} 次` });
    }
    const dbEcc = line.match(/Double Bit ECC\s*:\s*(\d+)/i);
    if (dbEcc && Number(dbEcc[1]) > 0) {
      findings.push({ severity: "critical", gpu: curGpu, message: `双比特退役页 ${dbEcc[1]}` });
    }
    const dramUncorr = line.match(/DRAM Uncorrectable\s*:\s*(\d+)/i);
    if (dramUncorr && Number(dramUncorr[1]) > 0) {
      findings.push({ severity: "critical", gpu: curGpu, message: `显存不可纠正 ECC ${dramUncorr[1]}` });
    }
    const eccCur = line.match(/^Current\s*:\s*(Enabled|Disabled)/i);
    if (eccCur) {
      eccByBus.set(curGpu, eccCur[1]);
    }
  }

  for (const g of gpus) {
    if (eccByBus.has(g.pciBusId)) g.eccMode = eccByBus.get(g.pciBusId);
  }

  const status = findings.some((f) => f.severity === "critical")
    ? "critical"
    : findings.some((f) => f.severity === "warn")
      ? "warn"
      : "healthy";

  return {
    checkedAt: Date.now(),
    status,
    gpus,
    findings,
  };
}

export const healthModulePlugin = {
  id: "health",
  name: "GPU Health Inspector",
  version: "0.1.0",
  description: "只读显存/NVML/PCIe/ECC 健康检查（零负载，不触碰实验进程），支持 Linux 与 Windows 节点。",
  registerRoutes(router, ctx) {
    router.get("/api/plugins/health/report/:nodeId", (req, res) => {
      const rt = ctx.store.runtime.get(req.params.nodeId);
      if (!rt) return res.status(404).json({ error: "Node not found" });
      res.json({ nodeId: req.params.nodeId, report: rt.health ?? null });
    });

    router.post("/api/plugins/health/check/:nodeId", async (req, res) => {
      const node = ctx.store.getNode(req.params.nodeId);
      if (!node) return res.status(404).json({ error: "Node not found" });
      if (!node.ssh || node.noGpu || node.accelerator !== "nvidia") {
        return res.status(400).json({ error: "Node does not support NVIDIA SSH health inspection" });
      }

      try {
        const [csvRes, detailRes] = await Promise.all([
          ctx.sshRunner.exec(
            node.ssh,
            `nvidia-smi --query-gpu=${HEALTH_CSV_FIELDS} --format=csv,noheader`,
            { timeoutMs: 15000 }
          ),
          ctx.sshRunner.exec(
            node.ssh,
            "nvidia-smi -q -d ROW_REMAPPER,PAGE_RETIREMENT,ECC",
            { timeoutMs: 15000 }
          ).catch(() => ({ stdout: "" })),
        ]);

        const report = parseGpuHealthOutput(csvRes.stdout, detailRes.stdout);
        ctx.store.updateHealth(node.id, report);
        ctx.log(
          report.status === "critical" ? "error" : report.status === "warn" ? "warn" : "info",
          `Health check on ${node.name}: ${report.status} (${report.findings.length} findings)`,
          { nodeId: node.id }
        );
        return res.json({ nodeId: node.id, report });
      } catch (err) {
        return res.status(502).json({ error: `Health check SSH failed: ${err.message}` });
      }
    });
  },
};
