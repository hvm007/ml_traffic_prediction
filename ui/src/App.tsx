import { useCallback, useEffect, useRef, useState } from "react";
import { dateToHour, fmtInt, loadDataset, type Dataset } from "./data";
import type { Layer } from "./color";
import { actualAt, predAt } from "./metrics";
import { PRECOMPUTE_CMD } from "./live";
import MapView from "./components/MapView";
import TopBar, { type Metric, type View } from "./components/TopBar";
import TimeBar from "./components/TimeBar";
import SidePanel from "./components/SidePanel";
import Legend from "./components/Legend";
import { stepSpeed } from "./components/SpeedControl";

export default function App() {
  const [d, setD] = useState<Dataset | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [h, setH] = useState(dateToHour("2019-11-18") + 7);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(6);
  const [view, setView] = useState<View>("actual");
  const [metric, setMetric] = useState<Metric>("flow");
  const [model, setModel] = useState("lightgbm");
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const [hint, setHint] = useState(true);

  const layer: Layer = view === "error" ? "error" : metric;
  const source = view === "pred" ? "pred" : "actual";

  useEffect(() => { loadDataset().then(setD).catch((e) => setErr(String(e))); }, []);

  // the first-use hint goes away on the first real interaction (or after a while)
  const dismiss = useCallback(() => setHint(false), []);
  useEffect(() => { const t = setTimeout(dismiss, 20000); return () => clearTimeout(t); }, [dismiss]);
  const seek = useCallback((x: number) => { dismiss(); setH(x); }, [dismiss]);
  const pick = useCallback((i: number | null) => { if (i != null) dismiss(); setSelected(i); }, [dismiss]);

  // playback
  const hRef = useRef(h);
  hRef.current = h;
  useEffect(() => {
    if (!playing || !d) return;
    const id = setInterval(() => {
      if (hRef.current >= d.nt - 1) { setPlaying(false); return; }
      setH(hRef.current + 1);
    }, 1000 / speed);
    return () => clearInterval(id);
  }, [playing, speed, d]);

  // keyboard
  useEffect(() => {
    if (!d) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "SELECT" || tag === "INPUT") return;
      const step = e.shiftKey ? 24 : 1;
      if (e.code === "Space") { e.preventDefault(); dismiss(); setPlaying((p) => !p); }
      else if (e.code === "ArrowRight") { dismiss(); setH((x) => Math.min(d.nt - 1, x + step)); }
      else if (e.code === "ArrowLeft") { dismiss(); setH((x) => Math.max(d.m.testOffset, x - step)); }
      else if (e.key === "[") setSpeed((v) => stepSpeed(v, -1));
      else if (e.key === "]") setSpeed((v) => stepSpeed(v, 1));
      else if (e.code === "Escape") setSelected(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [d, dismiss]);

  if (err) return <div className="err">Could not load data: {err}<br />Run <span className="num">{PRECOMPUTE_CMD}</span> from the repo root first.</div>;
  if (!d) return <div className="loading">Loading data</div>;

  const tip = hover ? d.m.sensors[hover.i] : null;
  const tipA = hover ? actualAt(d, hover.i, h) : null;
  const tipP = hover ? predAt(d, model, hover.i, h) : null;

  return (
    <div className="app">
      <TopBar d={d} view={view} setView={setView} metric={metric} setMetric={setMetric} model={model} setModel={setModel} />
      <MapView
        d={d} h={h} layer={layer} source={source} model={model} selected={selected}
        onSelect={pick}
        onHover={(i, x, y) => setHover(i == null ? null : { i, x, y })}
      />
      {hint && (
        <div className="hintpill" onClick={dismiss}>
          <span><kbd>Space</kbd> play</span>
          <span>drag the timeline</span>
          <span>click a sensor</span>
        </div>
      )}
      {hover && tip && (
        <div className="tip" style={{ left: hover.x, top: hover.y + 48 }}>
          <b>{tip.id}</b> <span>{tip.fwy} · {tip.lanes} lanes{tip.holdout ? " · holdout" : ""}</span>
          <div className="tiprow"><span>Actual</span><b>{fmtInt(tipA)}</b></div>
          <div className="tiprow"><span>Predicted</span><b>{fmtInt(tipP)}</b></div>
          <div className="tiprow"><span>Error</span><b>{tipA != null && tipP != null ? `${tipP - tipA > 0 ? "+" : tipP - tipA < 0 ? "−" : ""}${fmtInt(Math.abs(tipP - tipA))}` : "—"}</b></div>
        </div>
      )}
      <Legend layer={layer} source={source} />
      <TimeBar d={d} h={h} setH={seek} playing={playing} setPlaying={(p) => { dismiss(); setPlaying(p); }} speed={speed} setSpeed={setSpeed} model={model} />
      <SidePanel d={d} h={h} playing={playing} setH={seek} model={model} setModel={setModel} selected={selected} onSelect={pick} />
    </div>
  );
}
