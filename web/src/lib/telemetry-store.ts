import { useCallback, useSyncExternalStore } from "react";
import type { ClusterSummary, MonitorSnapshot, MonitoringState, NodeSnapshot } from "../types";
import {
  createTelemetryStore,
  OFFSET_EPSILON_MS,
  telemetryStore,
  type TelemetryState,
  type TelemetryStore,
} from "./telemetry-core";

export { createTelemetryStore, OFFSET_EPSILON_MS, telemetryStore, type TelemetryState, type TelemetryStore };

const EMPTY_NODES: NodeSnapshot[] = [];

export function useTelemetrySnapshot(store: TelemetryStore = telemetryStore): MonitorSnapshot | null {
  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
}

export function useServerOffsetMs(store: TelemetryStore = telemetryStore): number {
  return useSyncExternalStore(store.subscribe, store.getServerOffsetMs, store.getServerOffsetMs);
}

export function useTelemetryNodes(store: TelemetryStore = telemetryStore): NodeSnapshot[] {
  const getNodes = useCallback(() => store.getSnapshot()?.nodes ?? EMPTY_NODES, [store]);
  return useSyncExternalStore(store.subscribe, getNodes, getNodes);
}

export function useTelemetrySummary(store: TelemetryStore = telemetryStore): ClusterSummary | undefined {
  const getSummary = useCallback(() => store.getSnapshot()?.summary, [store]);
  return useSyncExternalStore(store.subscribe, getSummary, getSummary);
}

export function useTelemetryMonitoring(store: TelemetryStore = telemetryStore): MonitoringState | undefined {
  const getMonitoring = useCallback(() => store.getSnapshot()?.monitoring, [store]);
  return useSyncExternalStore(store.subscribe, getMonitoring, getMonitoring);
}

export function useTelemetryTs(store: TelemetryStore = telemetryStore): number | undefined {
  const getTs = useCallback(() => store.getSnapshot()?.ts, [store]);
  return useSyncExternalStore(store.subscribe, getTs, getTs);
}

export function useTelemetryZoneLabels(store: TelemetryStore = telemetryStore): Record<string, string> | undefined {
  const getZoneLabels = useCallback(() => store.getSnapshot()?.zoneLabels, [store]);
  return useSyncExternalStore(store.subscribe, getZoneLabels, getZoneLabels);
}
