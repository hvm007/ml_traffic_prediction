// Data layer: loads the files written by scripts/precompute.py and exposes typed accessors.

export interface Sensor {
  id: number;
  lat: number;
  lng: number;
  fwy: string;
  dir: string;
  lanes: number;
  holdout: boolean;
}

export interface ResultRow {
  model: string;
  set: string;
  MAE: number;
  RMSE: number;
  "MAPE_%(y>100)": number;
  train_time_s: number | null;
}

export interface Manifest {
  t0: string;
  nHours: number;
  testOffset: number;
  nTest: number;
  missing: number;
  features: string[];
  featureGroups: Record<string, string[]>;
  models: { key: string; label: string; resultName?: string }[];
  baselines: { key: string; label: string; resultName?: string }[];
  sensors: Sensor[];
  sensorMae: Record<string, (number | null)[]>;
  holidays: { date: string; name: string; hour: number }[];
  results: ResultRow[];
}

export interface Dataset {
  m: Manifest;
  ns: number;
  nt: number;
  actual: Int16Array;
  typical: Int16Array;
  pred: Record<string, Int16Array>;
  /** mean actual flow over all sensors, per hour (for the timeline) */
  netActual: Float32Array;
  netMax: number;
}

const T0_UTC = Date.UTC(2019, 9, 25, 0);

async function bin(url: string): Promise<Int16Array> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Int16Array(await r.arrayBuffer());
}

export async function loadDataset(): Promise<Dataset> {
  const m: Manifest = await (await fetch("/data/manifest.json")).json();
  const keys = [...m.models, ...m.baselines].map((x) => x.key);
  const [actual, typical, ...preds] = await Promise.all([
    bin("/data/actual.bin"),
    bin("/data/typical.bin"),
    ...keys.map((k) => bin(`/data/pred_${k}.bin`)),
  ]);
  const pred: Record<string, Int16Array> = {};
  keys.forEach((k, i) => (pred[k] = preds[i]));
  const ns = m.sensors.length;
  const nt = m.nHours;

  const netActual = new Float32Array(nt);
  let netMax = 0;
  for (let h = 0; h < nt; h++) {
    let sum = 0;
    let n = 0;
    for (let s = 0; s < ns; s++) {
      const v = actual[s * nt + h];
      if (v !== m.missing) {
        sum += v;
        n++;
      }
    }
    netActual[h] = n ? sum / n : NaN;
    if (netActual[h] > netMax) netMax = netActual[h];
  }
  return { m, ns, nt, actual, typical, pred, netActual, netMax };
}

let shapCache: Int16Array | null = null;
export async function loadShap(d: Dataset): Promise<Int16Array> {
  if (!shapCache) {
    const a = await bin("/data/shap_lightgbm.bin");
    // the dev server answers a missing file with index.html, so check the size before trusting it
    if (a.length !== d.ns * d.m.nTest * (d.m.features.length + 1)) throw new Error("shap file missing or wrong size");
    shapCache = a;
  }
  return shapCache;
}

// ------------------------------------------------------------------ accessors
export function valueAt(d: Dataset, arr: Int16Array, s: number, h: number): number | null {
  if (h < 0 || h >= d.nt) return null;
  const v = arr[s * d.nt + h];
  return v === d.m.missing ? null : v;
}

/** Typical flow (median for this weekday and hour, Jan–Aug) at hour index h. */
export function typicalAt(d: Dataset, s: number, h: number): number {
  // 2019-10-25 is a Friday (Mon = 0), so hour-of-week of h = (4*24 + h) mod 168
  return d.typical[s * 168 + ((96 + h) % 168)];
}

/** Ids of the sensors in display order of the data arrays. */
export const sensorIndex = (d: Dataset, id: number) => d.m.sensors.findIndex((s) => s.id === id);

// ------------------------------------------------------------------ time helpers
const DOW = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function hourToDate(h: number): Date {
  return new Date(T0_UTC + h * 3600e3);
}

export function fmtDay(h: number): string {
  const t = hourToDate(h);
  return `${DOW[t.getUTCDay()]} ${t.getUTCDate()} ${MON[t.getUTCMonth()]}`;
}

export function fmtClock(h: number): string {
  return `${String(hourToDate(h).getUTCHours()).padStart(2, "0")}:00`;
}

export function fmtStamp(h: number): string {
  return `${fmtDay(h)} · ${fmtClock(h)}`;
}

export function dateToHour(iso: string): number {
  const [y, mo, da] = iso.split("-").map(Number);
  return Math.round((Date.UTC(y, mo - 1, da, 0) - T0_UTC) / 3600e3);
}

export const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
export const fmtInt = (v: number | null | undefined) => (v == null || Number.isNaN(v) ? "—" : nf0.format(Math.round(v)));
