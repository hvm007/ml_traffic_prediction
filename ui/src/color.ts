import { interpolateRgb } from "d3-interpolate";
import { scaleLinear } from "d3-scale";

export type Layer = "flow" | "typical" | "error";

export interface Ramp {
  stops: [number, string][];
  color: (v: number) => string;
  label: string;
  unit: string;
  fmt: (v: number) => string;
}

function ramp(stops: [number, string][], label: string, unit: string, fmt: (v: number) => string): Ramp {
  const s = scaleLinear<string>()
    .domain(stops.map((x) => x[0]))
    .range(stops.map((x) => x[1]))
    .interpolate(interpolateRgb)
    .clamp(true);
  return { stops, color: (v) => s(v), label, unit, fmt };
}

// Flow per lane (veh/h/lane): steel blue -> teal -> sand -> orange -> red
export const FLOW = ramp(
  [[0, "#35597a"], [350, "#4f9a98"], [800, "#e4d38a"], [1250, "#f09a4b"], [1700, "#e5484d"]],
  "Flow per lane", "veh/h/lane", (v) => `${Math.round(v)}`,
);

// Actual or predicted flow relative to the usual flow for that weekday and hour: diverging
export const TYPICAL = ramp(
  [[0.4, "#2f6fd0"], [0.75, "#7fa8d1"], [1, "#98a1ad"], [1.25, "#f0b05c"], [1.6, "#e5484d"]],
  "Flow vs typical", "× usual", (v) => `${v.toFixed(2)}×`,
);

// Absolute error of the selected model (veh/h): calm grey -> sand -> orange -> red
export const ERROR = ramp(
  [[0, "#46515f"], [120, "#c9b458"], [350, "#f09a4b"], [900, "#e5484d"]],
  "Absolute error", "veh/h", (v) => `${Math.round(v)}`,
);

// Network-wide mean error per hour (the timeline strip): much lower than per-sensor error
export const STRIP = ramp(
  [[50, "#2a323c"], [150, "#4b5767"], [240, "#f09a4b"], [380, "#e5484d"]],
  "Network error", "veh/h", (v) => `${Math.round(v)}`,
);

export const RAMPS: Record<Layer, Ramp> = { flow: FLOW, typical: TYPICAL, error: ERROR };
export const NO_DATA = "#2b323b";

export const C = {
  actual: "#e6edf3",
  pred: "#ffb454",
  accent: "#4cc9f0",
  muted: "#7c8795",
  grid: "#1e2630",
};
