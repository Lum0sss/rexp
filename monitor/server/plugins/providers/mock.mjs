// Mock provider for offline UI development, visual QA, and plugin isolation testing.
// Mirrors a heterogeneous 1 / 2 / 4 / 8-GPU fleet so visual layout QA tests real card balance.
export function createMockProvider() {
  let timer = null;
  const ids = ["mock-8x3090", "mock-4x4090", "mock-2xmix", "mock-1xwin"];
  let tick = 0;

  return {
    id: "mock",
    name: "Mock Simulator",
    version: "0.2.0",
    description: "模拟异构 8/4/2/1 卡 Linux 与 Windows 节点实时遥测（仅用于离线演示与 CI 视觉验收）。",
    capabilities: {
      listInstances: true,
      telemetryGpu: true,
      telemetryCpu: true,
      healthCheck: false,
    },
    start(ctx) {
      const intervalMs = ctx.getPluginConfig()?.intervalMs ?? 2000;
      const defs = [
        {
          id: "mock-8x3090",
          name: "Node-01 · 8×3090 NVLink",
          group: "主力算力集群",
          region: "Mesh",
          os: "linux",
          accelerator: "nvidia",
          ssh: null,
          tags: ["Mock", "NVLink", "3090x8"],
        },
        {
          id: "mock-4x4090",
          name: "Node-02 · 2×4090 + 2×5090",
          group: "主力算力集群",
          region: "Mesh",
          os: "linux",
          accelerator: "nvidia",
          ssh: null,
          tags: ["Mock", "Ada", "Blackwell"],
        },
        {
          id: "mock-2xmix",
          name: "Node-03 · 4080S 32G + V100",
          group: "混合节点",
          region: "Mesh",
          os: "linux",
          accelerator: "nvidia",
          ssh: null,
          tags: ["Mock", "4080S", "V100"],
        },
        {
          id: "mock-1xwin",
          name: "Node-04 · Win11 3090",
          group: "工作站",
          region: "LAN",
          os: "windows",
          accelerator: "nvidia",
          ssh: null,
          tags: ["Mock", "Windows"],
        },
      ];

      for (const d of defs) {
        ctx.upsertNode({ ...d, provider: "mock", status: "running", capabilities: this.capabilities });
        ctx.store.setChannelStatus(d.id, "gpu", { state: "connected", error: "", at: Date.now() });
        ctx.store.setChannelStatus(d.id, "cpu", { state: "connected", error: "", at: Date.now() });
      }

      const emit = () => {
        tick += 1;
        const wave = (phase, base, amp) =>
          Math.max(0, Math.min(100, Math.round(base + Math.sin((tick + phase) * 0.35) * amp)));

        // Node 1: 8x RTX 3090 (6 busy, 2 idle, 1 hot @ 83C)
        ctx.store.updateProcesses("mock-8x3090", [
          { gpuUuid: "GPU-M8-0", pid: 10801, name: "python3", usedMiB: 21400 },
          { gpuUuid: "GPU-M8-1", pid: 10802, name: "python3", usedMiB: 21200 },
          { gpuUuid: "GPU-M8-2", pid: 10803, name: "python3", usedMiB: 19600 },
          { gpuUuid: "GPU-M8-3", pid: 10804, name: "python3", usedMiB: 19400 },
          { gpuUuid: "GPU-M8-5", pid: 10805, name: "torchrun", usedMiB: 23100 },
          { gpuUuid: "GPU-M8-7", pid: 10806, name: "torchrun", usedMiB: 18500 },
        ]);
        const n1Specs = [
          { idx: 0, base: 94, vram: 21400, temp: 83, pwr: 342, clk: 1680, fan: 92 },
          { idx: 1, base: 92, vram: 21200, temp: 71, pwr: 334, clk: 1710, fan: 100 },
          { idx: 2, base: 86, vram: 19600, temp: 69, pwr: 325, clk: 1695, fan: 100 },
          { idx: 3, base: 88, vram: 19400, temp: 74, pwr: 331, clk: 1680, fan: 100 },
          { idx: 4, base: 0, vram: 18, temp: 31, pwr: 24, clk: 210, fan: 100 },
          { idx: 5, base: 98, vram: 23100, temp: 79, pwr: 348, clk: 1665, fan: 100 },
          { idx: 6, base: 0, vram: 18, temp: 29, pwr: 22, clk: 210, fan: 100 },
          { idx: 7, base: 78, vram: 18500, temp: 67, pwr: 318, clk: 1740, fan: 100 },
        ];
        ctx.store.updateGpus(
          "mock-8x3090",
          n1Specs.map((s) => ({
            index: s.idx,
            uuid: `GPU-M8-${s.idx}`,
            name: "RTX 3090",
            util: s.base === 0 ? 0 : wave(s.idx, s.base, 5),
            memUsedMiB: s.vram,
            memTotalMiB: 24576,
            powerW: s.pwr,
            powerLimitW: 350,
            tempC: s.temp,
            fanPct: s.fan,
            clockGrMHz: s.clk,
          }))
        );
        ctx.store.updateCpu("mock-8x3090", {
          usedCores: 14.2,
          cores: 88,
          memUsedBytes: 42.4 * 2 ** 30,
          memTotalBytes: 256 * 2 ** 30,
          load1: "14.6",
          isContainer: false,
        });

        // Node 2: 2x RTX 4090 + 2x RTX 5090 (all active)
        ctx.store.updateProcesses("mock-4x4090", [
          { gpuUuid: "GPU-M4-0", pid: 41820, name: "python3", usedMiB: 18400 },
          { gpuUuid: "GPU-M4-1", pid: 41821, name: "vllm.worker", usedMiB: 28900 },
          { gpuUuid: "GPU-M4-2", pid: 41822, name: "python3", usedMiB: 17800 },
          { gpuUuid: "GPU-M4-3", pid: 41823, name: "vllm.worker", usedMiB: 29400 },
        ]);
        ctx.store.updateGpus("mock-4x4090", [
          { index: 0, uuid: "GPU-M4-0", name: "RTX 4090", util: wave(0, 88, 7), memUsedMiB: 18400, memTotalMiB: 23028, powerW: 368, powerLimitW: 450, tempC: 58, fanPct: 96, clockGrMHz: 2745 },
          { index: 1, uuid: "GPU-M4-1", name: "RTX 5090", util: wave(2, 95, 4), memUsedMiB: 28900, memTotalMiB: 32607, powerW: 462, powerLimitW: 510, tempC: 69, fanPct: 100, clockGrMHz: 2850 },
          { index: 2, uuid: "GPU-M4-2", name: "RTX 4090", util: wave(4, 84, 8), memUsedMiB: 17800, memTotalMiB: 23028, powerW: 352, powerLimitW: 450, tempC: 56, fanPct: 99, clockGrMHz: 2760 },
          { index: 3, uuid: "GPU-M4-3", name: "RTX 5090", util: wave(6, 91, 6), memUsedMiB: 29400, memTotalMiB: 32607, powerW: 478, powerLimitW: 510, tempC: 72, fanPct: 100, clockGrMHz: 2820 },
        ]);
        ctx.store.updateCpu("mock-4x4090", {
          usedCores: 8.6,
          cores: 48,
          memUsedBytes: 38.2 * 2 ** 30,
          memTotalBytes: 256 * 2 ** 30,
          load1: "8.4",
          isContainer: false,
        });

        // Node 3: 4080S 32G + V100 16G (1 idle, 1 active)
        ctx.store.updateProcesses("mock-2xmix", [
          { gpuUuid: "GPU-M2-1", pid: 9921, name: "sglang", usedMiB: 24200 },
        ]);
        ctx.store.updateGpus("mock-2xmix", [
          { index: 0, uuid: "GPU-M2-0", name: "Tesla V100-SXM2-16GB", util: 0, memUsedMiB: 0, memTotalMiB: 16384, powerW: 25, powerLimitW: 300, tempC: 37, fanPct: null, clockGrMHz: 135 },
          { index: 1, uuid: "GPU-M2-1", name: "RTX 4080 SUPER", util: wave(3, 64, 14), memUsedMiB: 24200, memTotalMiB: 32760, powerW: 268, powerLimitW: 320, tempC: 61, fanPct: 100, clockGrMHz: 2415 },
        ]);
        ctx.store.updateCpu("mock-2xmix", {
          usedCores: 4.1,
          cores: 32,
          memUsedBytes: 22.8 * 2 ** 30,
          memTotalBytes: 512 * 2 ** 30,
          load1: "3.9",
          isContainer: false,
        });

        // Node 4: Single GPU Windows workstation (idle)
        ctx.store.updateProcesses("mock-1xwin", []);
        ctx.store.updateGpus("mock-1xwin", [
          { index: 0, uuid: "GPU-M1-0", name: "RTX 3090", util: 0, memUsedMiB: 412, memTotalMiB: 24576, powerW: 48, powerLimitW: 350, tempC: 44, fanPct: 52, clockGrMHz: 1695 },
        ]);
        ctx.store.updateCpu("mock-1xwin", {
          usedCores: 2.4,
          cores: 16,
          memUsedBytes: 14.6 * 2 ** 30,
          memTotalBytes: 32 * 2 ** 30,
          load1: "-",
          isContainer: false,
        });
      };

      emit();
      timer = setInterval(emit, intervalMs);
      timer.unref?.();
      ctx.setHealthy();
    },
    stop(ctx) {
      if (timer) clearInterval(timer);
      timer = null;
      for (const id of ids) ctx.removeNode(id);
    },
  };
}
