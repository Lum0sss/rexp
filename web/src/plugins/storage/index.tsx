import { HardDrive } from "lucide-react";
import type { UiPlugin } from "../../lib/plugin-registry";
import { StoragePage } from "./StoragePage";

/** Shared storage: per-Zone mount topology, capacity, job snippets, read-only browsing, admin config. */
export const storageUiPlugin: UiPlugin = {
  id: "storage",
  name: "Shared Storage",
  navItems: [
    {
      id: "storage",
      label: "共享存储",
      shortLabel: "存储",
      icon: HardDrive,
      order: 25,
      readsSnapshot: false,
      renderPage: (ctx) => <StoragePage ctx={ctx} />,
    },
  ],
};
