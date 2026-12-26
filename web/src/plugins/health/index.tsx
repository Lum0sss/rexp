import type { ComponentType } from "react";
import { ShieldAlert, ShieldCheck, ShieldX } from "lucide-react";
import { Pill, type PillTone } from "../../components/ui/Pill";
import type { NodeSlotProps, UiPlugin } from "../../lib/plugin-registry";
import type { HealthReport } from "../../types";
import { HealthTab } from "./HealthTab";

const BADGE: Record<HealthReport["status"], { tone: PillTone; label: string; icon: ComponentType<{ className?: string }> }> = {
  healthy: { tone: "ok", label: "体检通过", icon: ShieldCheck },
  warn: { tone: "warn", label: "体检警告", icon: ShieldAlert },
  critical: { tone: "crit", label: "硬件异常", icon: ShieldX },
};

// Demonstrates true plugin decoupling: registers into Monitor's UI slots with zero changes to Monitor.
export const healthUiPlugin: UiPlugin = {
  id: "health",
  name: "GPU Health Inspector",
  slots: [
    {
      id: "health-card-badge",
      slot: "node-card-badges",
      order: 20,
      render: ({ node }: NodeSlotProps) => {
        if (!node.health) return null;
        const b = BADGE[node.health.status];
        return (
          <Pill tone={b.tone} icon={b.icon} title={`硬件体检 · ${new Date(node.health.checkedAt).toLocaleString("zh-CN", { hour12: false })}`}>
            {b.label}
          </Pill>
        );
      },
    },
    {
      id: "health-detail-tab",
      slot: "node-detail-tabs",
      order: 20,
      tabLabel: "硬件体检",
      render: ({ node }: NodeSlotProps) => <HealthTab node={node} />,
    },
  ],
};
