import { uiRegistry } from "../lib/plugin-registry";
import { healthUiPlugin } from "./health";
import { monitorUiPlugin } from "./monitor";
import { systemUiPlugin } from "./system";

export function registerBuiltinUiPlugins() {
  uiRegistry.register(monitorUiPlugin);
  uiRegistry.register(healthUiPlugin);
  uiRegistry.register(systemUiPlugin);
}
