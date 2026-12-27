import { uiRegistry } from "../lib/plugin-registry";
import { cloudUiPlugin } from "./cloud";
import { healthUiPlugin } from "./health";
import { jobsUiPlugin } from "./jobs";
import { monitorUiPlugin } from "./monitor";
import { storageUiPlugin } from "./storage";
import { systemUiPlugin } from "./system";

export function registerBuiltinUiPlugins() {
  uiRegistry.register(monitorUiPlugin);
  uiRegistry.register(healthUiPlugin);
  uiRegistry.register(jobsUiPlugin);
  uiRegistry.register(storageUiPlugin);
  uiRegistry.register(cloudUiPlugin);
  uiRegistry.register(systemUiPlugin);
}
