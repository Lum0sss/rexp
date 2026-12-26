import { CircleDashed, Moon, Radio, Snowflake, TimerOff, TriangleAlert, Unplug, Workflow, type LucideIcon } from "lucide-react";
import type { NodeState } from "./node-state";

/** Icon per node state (kept out of node-state.ts so that module stays pure and Node-testable). */
export const NODE_STATE_ICON: Record<NodeState, LucideIcon> = {
  live: Radio,
  standby: Moon,
  frozen: Snowflake,
  stale: TimerOff,
  connecting: CircleDashed,
  reconnecting: Unplug,
  error: TriangleAlert,
  slurm: Workflow,
};
