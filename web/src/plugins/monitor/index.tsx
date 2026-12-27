import { Activity } from "lucide-react";
import type { UiPlugin } from "../../lib/plugin-registry";
import { MonitorPage } from "./MonitorPage";

export const monitorUiPlugin: UiPlugin = {
  id: "monitor",
  name: "GPU Resource Monitor",
  navItems: [
    {
      id: "monitor",
      label: "节点监控",
      shortLabel: "监控",
      icon: Activity,
      order: 10,
      badge: (ctx) => ctx.snapshot?.summary.totalGpus ?? null,
      renderPage: (ctx) => <MonitorPage ctx={ctx} />,
    },
  ],
};
