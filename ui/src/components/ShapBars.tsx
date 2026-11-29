import { useEffect, useState } from "react";
import { loadShap, type Dataset } from "../data";
import { fmtInt } from "../data";

const NICE: Record<string, string> = {};

/** Top feature contributions (TreeSHAP, LightGBM) for one sensor-hour. Bars start at the model's average prediction. */
export default function ShapBars({ d, s, h }: { d: Dataset; s: number; h: number }) {
  const [shap, setShap] = useState<Int16Array | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => { loadShap(d).then(setShap).catch(() => setFailed(true)); }, [d]);

  const t = h - d.m.testOffset;
  const nf = d.m.features.length;
  if (failed) return <div className="note">Explanation data not generated yet. Run <span className="num">precompute.py --shap-only</span>.</div>;
  if (!shap) return <div className="note">Loading explanation…</div>;
  if (t < 0 || t >= d.m.nTest) return <div className="note">No prediction at this hour.</div>;
  const base = (s * d.m.nTest + t) * (nf + 1);
  const row = Array.from(shap.subarray(base, base + nf + 1));
  const bias = row[nf];
  const items = d.m.features.map((f, i) => ({ f, v: row[i] })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const top = items.slice(0, 7);
  const rest = items.slice(7).reduce((a, b) => a + b.v, 0);
  const all = [...top, { f: `${items.length - top.length} others`, v: rest }];
  const max = Math.max(...all.map((x) => Math.abs(x.v)), 1);
  const total = bias + row.slice(0, nf).reduce((a, b) => a + b, 0);

  return (
    <>
      <div className="shap">
        {all.map((x) => {
          const wpct = (Math.abs(x.v) / max) * 34;
          const pos = x.v >= 0;
          return (
            <div key={x.f} style={{ display: "contents" }}>
              <div className="f" title={x.f}>{NICE[x.f] ?? x.f}</div>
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
        Model baseline {fmtInt(bias)} → this prediction ≈ {fmtInt(total)} veh/h (LightGBM; contributions are rounded to whole veh/h).
        Bars show how much each input pushed it up (amber) or down (blue).
      </div>
    </>
  );
}
