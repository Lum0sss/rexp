import { useMemo } from "react";
import { zoneLabelsKey, type ZoneLabels } from "./fleet";

/**
 * Deployment zone names from the Hub (`snapshot.zoneLabels`) with a stable identity: the object
 * only changes when the configured names change, never on a 1.5 s SSE frame, so memoised chips,
 * filters and rows that receive it skip the live ticks. Undefined when the Hub sends none.
 */
export function useZoneLabels(raw: unknown): ZoneLabels | undefined {
  const key = zoneLabelsKey(raw);
  return useMemo(
    () => (key ? (Object.freeze(Object.fromEntries(JSON.parse(key) as Array<[string, string]>)) as ZoneLabels) : undefined),
    [key]
  );
}
