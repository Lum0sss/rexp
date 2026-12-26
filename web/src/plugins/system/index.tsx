import { Blocks } from "lucide-react";
import type { UiPlugin } from "../../lib/plugin-registry";
import { SystemPage } from "./SystemPage";

export const systemUiPlugin: UiPlugin = {
  id: "system",
  name: "Plugins & Nodes Admin",
  navItems: [
    {
      id: "system",
      label: "插件与节点",
      shortLabel: "节点",
      icon: Blocks,
      order: 90,
      renderPage: (ctx) => <SystemPage ctx={ctx} />,
    },
  ],
};
