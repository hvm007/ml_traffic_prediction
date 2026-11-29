import { RAMPS, type Layer } from "../color";

const CAPTION: Record<string, string> = {
  "flow:actual": "How busy each sensor's lanes are right now. Red = packed, blue = quiet.",
  "flow:pred": "How busy the model expected each sensor to be, from the data up to the start of this hour.",
  "typical:actual": "Blue = quieter than a normal day at this hour. Orange/red = busier.",
  "typical:pred": "Forecast compared with a normal day at this hour. Blue = quieter than usual.",
  "error:actual": "Brighter = the forecast missed by more at this hour.",
  "error:pred": "Brighter = the forecast missed by more at this hour.",
};

export default function Legend({ layer, source }: { layer: Layer; source: "actual" | "pred" }) {
  const r = RAMPS[layer];
  const lo = r.stops[0][0];
  const hi = r.stops[r.stops.length - 1][0];
  const grad = r.stops.map(([v, c]) => `${c} ${((v - lo) / (hi - lo)) * 100}%`).join(", ");
  const mid = r.stops[Math.floor(r.stops.length / 2)][0];
  return (
    <div className="legend">
      <div className="cap">{r.label} <span style={{ textTransform: "none", letterSpacing: 0, color: "#566170" }}>· {r.unit}</span></div>
      <div className="bar" style={{ background: `linear-gradient(90deg, ${grad})` }} />
      <div className="tk"><span>{r.fmt(lo)}</span><span>{r.fmt(mid)}</span><span>{r.fmt(hi)}+</span></div>
      <div className="cap2">{CAPTION[`${layer}:${source}`]}</div>
      <div className="key">
        <span><i className="dotk" />Modelling sensor</span>
        <span><i className="dotk ring" />Holdout (unseen)</span>
      </div>
    </div>
  );
}
