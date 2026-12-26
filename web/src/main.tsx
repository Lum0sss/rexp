import React from "react";
import ReactDOM from "react-dom/client";
import { MotionConfig } from "motion/react";
import "./index.css";
import { registerBuiltinUiPlugins } from "./plugins/register";
import { AppShell } from "./shell/AppShell";

registerBuiltinUiPlugins();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {/* Respect the OS "reduce motion" setting for every Motion animation in the tree. */}
    <MotionConfig reducedMotion="user">
      <AppShell />
    </MotionConfig>
  </React.StrictMode>
);
