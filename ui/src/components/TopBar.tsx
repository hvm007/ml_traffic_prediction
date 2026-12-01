import type { Dataset } from "../data";

export type View = "actual" | "pred" | "error";
export type Metric = "flow" | "typical";

interface Props {
  d: Dataset;
  view: View;
  setView: (v: View) => void;
  metric: Metric;
  setMetric: (m: Metric) => void;
  model: string;
  setModel: (m: string) => void;
}

export default function TopBar({ d, view, setView, metric, setMetric, model, setModel }: Props) {
  const nHold = d.m.sensors.filter((s) => s.holdout).length;
  const views: [View, string, string][] = [
    ["actual", "Actual", "What really happened"],
    ["pred", "Predicted", "What the selected model forecast for this hour, from the data up to the start of the hour"],
    ["error", "Error", "How far the forecast was from reality"],
  ];
  const metrics: [Metric, string, string][] = [
    ["flow", "Per lane", "Vehicles per hour per lane: how busy the road is"],
    ["typical", "vs Usual", "Compared with a normal weekday/weekend at this hour"],
  ];
  return (
    <header className="top">
      <div className="brand"><b>SD FLOW</b><span>1-hour-ahead freeway flow · San Diego</span></div>
      <span className="badge replay" title="Everything shown is recorded 2019 data (a backtest). The map and charts use stored model outputs for days that have already happened. The Run the model live panel calls the trained model on request.">Replay · recorded 2019 data</span>
      <div className="ctl">
        <span className="cap">Map shows</span>
        <div className="seg">
          {views.map(([k, label, tip]) => (
            <button key={k} title={tip} className={view === k ? "on" : ""} onClick={() => setView(k)}>{label}</button>
          ))}
        </div>
      </div>
      <div className="ctl">
        <span className="cap">Colour by</span>
        <div className="seg">
          {metrics.map(([k, label, tip]) => (
            <button
              key={k}
              title={view === "error" ? "Error is always shown in vehicles per hour" : tip}
              disabled={view === "error"}
              className={view !== "error" && metric === k ? "on" : ""}
              onClick={() => setMetric(k)}
            >{label}</button>
          ))}
        </div>
      </div>
      <div className="ctl">
        <span className="cap">Model</span>
        <select className="sel" value={model} onChange={(e) => setModel(e.target.value)} title="Model used for Predicted and Error">
          {d.m.models.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
        </select>
      </div>
      <div className="sp" />
      <div className="stat">Test year <b className="num">2019</b> (trained on 2017 – mid-2018) · {d.ns - nHold} sensors + {nHold} holdout</div>
    </header>
  );
}
