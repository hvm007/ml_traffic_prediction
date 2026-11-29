// Client for the optional live prediction server (ui/server/serve.py). Without it the UI shows the stored replay.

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
