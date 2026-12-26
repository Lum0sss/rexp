// Reference capability contracts for future cloud compute providers.
// Kept disabled/unregistered until enabled in later phases so Phase 1 stays focused on LAN hosts.
export const FUTURE_PROVIDER_BLUEPRINTS = [
  {
    id: "autodl",
    name: "AutoDL (Pro & Standard)",
    description: "复用 ~/.autodl 或 autodl-api-cli / autodl-helper 的云端实例、行情、账单与抢卡。",
    plannedCapabilities: {
      listInstances: true,
      telemetryGpu: true,
      telemetryCpu: true,
      healthCheck: true,
      market: true,
      billing: true,
      create: true,
      power: true,
      release: true,
      nonGpu: true,
    },
  },
  {
    id: "scnet",
    name: "SCNet (BW-1 DCU)",
    description: "国家超算互联网异构加速卡（AK/SK），配套 dcu-smi/hy-smi Collector。",
    plannedCapabilities: {
      listInstances: true,
      telemetryGpu: true,
      telemetryCpu: true,
      market: true,
      create: true,
      power: true,
    },
  },
  {
    id: "mornai",
    name: "MornAI (晨涧云)",
    description: "支持按天/按小时双价格口径、refreshToken 自动续期与独立限流退避。",
    plannedCapabilities: {
      listInstances: true,
      telemetryGpu: true,
      telemetryCpu: true,
      market: true,
      power: true,
    },
  },
];
