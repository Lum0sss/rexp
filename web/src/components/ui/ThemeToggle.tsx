import { AnimatePresence, motion } from "motion/react";
import { Moon, Sun } from "lucide-react";
import { press, spring } from "../../lib/motion";
import { useTheme } from "../../lib/theme";

/** One-click dark ↔ light switch (persisted in localStorage). The icon swap is a one-shot spring. */
export function ThemeToggle() {
  const { theme, toggle } = useTheme();
  const next = theme === "dark" ? "浅色" : "深色";
  return (
    <motion.button
      type="button"
      whileTap={press}
      onClick={toggle}
      aria-label={`切换到${next}模式`}
      title={`切换到${next}模式`}
      className="relative grid size-8 shrink-0 place-items-center overflow-hidden rounded-lg text-ink-3 transition-colors duration-150 hover:bg-surface-3 hover:text-ink"
    >
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span
          key={theme}
          initial={{ opacity: 0, rotate: -60, scale: 0.6 }}
          animate={{ opacity: 1, rotate: 0, scale: 1 }}
          exit={{ opacity: 0, rotate: 60, scale: 0.6 }}
          transition={spring.pop}
          className="grid place-items-center"
        >
          {theme === "dark" ? <Moon className="size-4" /> : <Sun className="size-4" />}
        </motion.span>
      </AnimatePresence>
    </motion.button>
  );
}
