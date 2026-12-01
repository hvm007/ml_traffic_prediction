// Client for the optional live prediction server (ui/server/serve.py). Without it the UI shows the stored replay.

/** Python inside the project's virtual environment, written the way this computer's terminal expects. */
export const VENV_PYTHON = navigator.userAgent.includes("Windows") ? ".venv\\Scripts\\python" : ".venv/bin/python";
const SEP = navigator.userAgent.includes("Windows") ? "\\" : "/";
export const SERVER_CMD = `${VENV_PYTHON} ${["ui", "server", "serve.py"].join(SEP)}`;
export const PRECOMPUTE_CMD = `${VENV_PYTHON} ${["ui", "scripts", "precompute.py"].join(SEP)}`;

export interface LiveResult {
  model: string;
  sensor: number;
  hour: number;
  actual: number;
  /** model output for the recorded inputs */
  baseline: number;
  /** model output for the request (differs from baseline only with a what-if) */
  prediction: number;
  latency_ms: number;
  what_if: { lag_0?: number; is_holiday?: number };
  changed: string[];
  approximate: string[];
  inputs: Record<string, number>;
}

export interface LiveRequest {
  sensor: number;
  hour: number;
  model: string;
  what_if?: { lag_0?: number; is_holiday?: number };
}

export async function liveHealth(): Promise<boolean> {
  try {
    const r = await fetch("/api/health", { signal: AbortSignal.timeout(2500) });
    if (!r.ok) return false;
    return (await r.json()).ok === true; // the dev server answers unknown paths with index.html, which fails json()
  } catch {
    return false;
  }
}

export async function livePredict(body: LiveRequest, signal: AbortSignal): Promise<LiveResult> {
  const r = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error ?? `server error ${r.status}`);
  return j;
}

export interface ShapResult {
  features: string[];
  /** contribution of each feature to the prediction, veh/h (same order as `features`) */
  values: number[];
  /** the model's average prediction; bias + sum(values) = prediction */
  bias: number;
  prediction: number;
}

export async function liveShap(body: { sensor: number; hour: number }, signal: AbortSignal): Promise<ShapResult> {
  const r = await fetch("/api/shap", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error ?? `server error ${r.status}`);
  return j;
}
