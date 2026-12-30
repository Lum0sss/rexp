import { Cloud } from "lucide-react";
import type { UiPlugin } from "../../lib/plugin-registry";
import { CloudPage } from "./CloudPage";

/**
 * Cloud compute (AutoDL / SCNet / MornAI): wallet, instances, SSH, power on / off / release; plus
 * Google Colab (CCU, single-active-runtime pool, sessions, queued jobs).
 */
export const cloudUiPlugin: UiPlugin = {
  id: "cloud",
  name: "Cloud Compute",
  navItems: [
    {
      id: "cloud",
      label: "云算力",
      shortLabel: "云端",
      icon: Cloud,
      order: 30,
      readsSnapshot: false,
      renderPage: (ctx) => <CloudPage ctx={ctx} />,
    },
  ],
};
