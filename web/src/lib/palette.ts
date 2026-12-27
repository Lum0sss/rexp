// Data colors. GPU identity hues were validated with the dataviz palette checker (lightness band,
// chroma floor, adjacent CVD ΔE ≥ 10, contrast ≥ 3:1) and stay legible on both the graphite and
// the paper surface.
//
// Rules: GPU identity follows the GPU's position inside its node (fixed order, never cycled,
// never repainted by filters). Text never wears these colors — only marks (lines, swatches).

export const GPU_SERIES = [
  "#338ced", // blue
  "#e76624", // orange
  "#00a888", // aqua
  "#d28e05", // yellow
  "#e24d8b", // magenta
  "#0aac23", // green
  "#9887ef", // violet
  "#eb6263", // red
] as const;

/** Slot 9+ folds into a neutral; identity is then carried by the legend label + tooltip. */
export const OVERFLOW_SERIES = "#7b8597";

export function gpuColor(position: number): string {
  return position >= 0 && position < GPU_SERIES.length ? GPU_SERIES[position] : OVERFLOW_SERIES;
}

/** Measures (not identities): host CPU & memory lines. */
export const MEASURE = {
  cpu: "#338ced",
  mem: "#e76624",
} as const;

/** Chart chrome — theme-aware CSS variables (apply via `style`, not SVG presentation attributes). */
export const CHART = {
  surface: "var(--gh-surface)",
  grid: "var(--gh-line)",
  baseline: "var(--gh-line-bright)",
  crosshair: "var(--gh-ink-3)",
  warn: "var(--gh-warn)",
  crit: "var(--gh-crit)",
} as const;
