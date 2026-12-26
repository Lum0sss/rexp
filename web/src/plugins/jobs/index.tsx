import { Workflow } from "lucide-react";
import type { UiPlugin } from "../../lib/plugin-registry";
import { JobsPage } from "./JobsPage";

/** Jobs & GPU picker: visual card selection → Slurm constraints → submit / interactive dev card / queue. */
export const jobsUiPlugin: UiPlugin = {
  id: "jobs",
  name: "Jobs & GPU Picker",
  navItems: [
    {
      id: "jobs",
      label: "作业与选卡",
      shortLabel: "作业",
      icon: Workflow,
      order: 20,
      renderPage: (ctx) => <JobsPage ctx={ctx} />,
    },
  ],
};
