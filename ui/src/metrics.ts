import { typicalAt, valueAt, type Dataset } from "./data";
import type { Layer } from "./color";

/** Fallback row names in model_results.csv; precompute.py now writes the exact name into the manifest (resultName). */
export const RESULT_NAME: Record<string, string> = {
  persistence: "persistence (y=lag_0)",
  last_week: "same hour last week",
  hist_avg: "historical avg (train weekday-hour median)",
};

export function reported(d: Dataset, key: string, set: "test" | "test_holdout_sensors" | "val") {
  const name = [...d.m.models, ...d.m.baselines].find((x) => x.key === key)?.resultName ?? RESULT_NAME[key];
  return d.m.results.find((r) => r.model === name && r.set === set) ?? null;
}

export const labelOf = (d: Dataset, key: string) =>
  [...d.m.models, ...d.m.baselines].find((x) => x.key === key)?.label ?? key;

/** Predicted flow for sensor index s at hour h (forecast made at the start of hour h from the data up to then). Raw output is clamped at 0 for display only. */
export function predAt(d: Dataset, key: string, s: number, h: number): number | null {
  const v = valueAt(d, d.pred[key], s, h);
  return v == null ? null : Math.max(0, v);
}

export const actualAt = (d: Dataset, s: number, h: number) => valueAt(d, d.actual, s, h);

/** The number the map colours a sensor by. */
export function sensorValue(
  d: Dataset, s: number, h: number, layer: Layer, source: "actual" | "pred", model: string,
): number | null {
  const a = actualAt(d, s, h);
  const p = predAt(d, model, s, h);
  if (layer === "error") return a == null || p == null ? null : Math.abs(p - a);
  const v = source === "actual" ? a : p;
  if (v == null) return null;
  if (layer === "flow") return v / d.m.sensors[s].lanes;
  const t = typicalAt(d, s, h);
  return t > 0 ? v / t : null;
}

export interface NetStats {
  n: number;
  actual: number | null;
  pred: number | null;
  mae: number | null;
  vsTypical: number | null;
}

/** Network-wide numbers for one hour (all 120 sensors). */
export function networkAt(d: Dataset, model: string, h: number): NetStats {
  let n = 0, sa = 0, sp = 0, se = 0, st = 0;
  for (let s = 0; s < d.ns; s++) {
    const a = actualAt(d, s, h);
    const p = predAt(d, model, s, h);
    if (a == null || p == null) continue;
    n++; sa += a; sp += p; se += Math.abs(p - a); st += typicalAt(d, s, h);
  }
  if (!n) return { n: 0, actual: null, pred: null, mae: null, vsTypical: null };
  return { n, actual: sa / n, pred: sp / n, mae: se / n, vsTypical: st > 0 ? sa / st : null };
}

export const holidayAt = (d: Dataset, h: number) =>
  d.m.holidays.find((x) => h >= x.hour && h < x.hour + 24) ?? null;
