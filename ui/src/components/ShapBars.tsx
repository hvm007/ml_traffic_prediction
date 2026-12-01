import { useEffect, useState } from "react";
import { fmtInt, type Dataset } from "../data";
import { liveShap, SERVER_CMD, type ShapResult } from "../live";

/** Top feature contributions (TreeSHAP, LightGBM) for one sensor-hour, computed by the live server. Bars start at the model's average prediction. */
export default function ShapBars({ d, s, h }: { d: Dataset; s: number; h: number }) {
  const sensorId = d.m.sensors[s].id;
  const [res, setRes] = useState<{ key: string; r: ShapResult } | null>(null);
  const [state, setState] = useState<"ok" | "offline" | string>("ok");
  const key = `${sensorId}|${h}`;

  useEffect(() => {
    if (h < 0 || h >= d.m.nTest) return;
    const ctl = new AbortController();
    const t = setTimeout(() => {   // wait a moment so that scrubbing the timeline does not send a request per frame
      liveShap({ sensor: sensorId, hour: h }, ctl.signal)
        .then((r) => { setRes({ key, r }); setState("ok"); })
        .catch((e) => {
          if (e.name === "AbortError") return;
          setState(e instanceof TypeError ? "offline" : String(e.message ?? e));
        });
    }, 200);
    return () => { clearTimeout(t); ctl.abort(); };
  }, [d, sensorId, h, key]);

  if (h < 0 || h >= d.m.nTest) return <div className="note">No prediction at this hour.</div>;
  if (state === "offline") {
    return <div className="note">The explanation is computed by the live model server. Start it from the repo root: <span className="num">{SERVER_CMD}</span></div>;
  }
  if (state !== "ok") return <div className="note">Could not explain this prediction: {state}</div>;
  if (!res) return <div className="note">Calculating explanation…</div>;

  const { features, values, bias } = res.r;
  const items = features.map((f, i) => ({ f, v: values[i] })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const top = items.slice(0, 7);
  const rest = items.slice(7).reduce((a, b) => a + b.v, 0);
  const all = [...top, { f: `${items.length - top.length} others`, v: rest }];
  const max = Math.max(...all.map((x) => Math.abs(x.v)), 1);
  const total = bias + values.reduce((a, b) => a + b, 0);
  const stale = res.key !== key;

  return (
    <>
      <div className="shap" style={{ opacity: stale ? 0.45 : 1 }}>
        {all.map((x) => {
          const wpct = (Math.abs(x.v) / max) * 34;
          const pos = x.v >= 0;
          return (
            <div key={x.f} style={{ display: "contents" }}>
              <div className="f" title={x.f}>{x.f}</div>
              <div className="t">
                <u style={{ left: "50%" }} />
                <i style={{ left: pos ? "50%" : `${50 - wpct}%`, width: `${wpct}%`, background: pos ? "#ffb454" : "#5b8bb0" }} />
                <s style={pos ? { left: `calc(${50 + wpct}% + 5px)` } : { right: `calc(${50 + wpct}% + 5px)` }}>
                  {x.v > 0 ? "+" : ""}{fmtInt(x.v)}
                </s>
              </div>
            </div>
          );
        })}
      </div>
      <div className="note">
        Model baseline {fmtInt(bias)} → this prediction ≈ {fmtInt(total)} veh/h (LightGBM, exact TreeSHAP computed live).
        Bars show how much each input pushed it up (amber) or down (blue).
      </div>
    </>
  );
}
