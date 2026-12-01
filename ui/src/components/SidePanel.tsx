import { useMemo } from "react";
import { fmtClock, fmtInt, fmtStamp, typicalAt, type Dataset } from "../data";
import { C } from "../color";
import { actualAt, holidayAt, labelOf, networkAt, predAt, reported } from "../metrics";
import LineChart, { type Series } from "./LineChart";
import ShapBars from "./ShapBars";
import LivePanel from "./LivePanel";

interface Props {
  d: Dataset;
  h: number;
  playing: boolean;
  setH: (h: number) => void;
  model: string;
  setModel: (m: string) => void;
  selected: number | null;
  onSelect: (i: number | null) => void;
}

const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${fmtInt(Math.abs(v))}`;

function ErrCell({ err, ref_ }: { err: number | null; ref_: number | null }) {
  if (err == null) return <div className="e">—</div>;
  const rel = ref_ && ref_ > 100 ? Math.abs(err) / ref_ : 0;
  return <div className={`e ${rel > 0.2 ? "hi" : ""}`}>{signed(err)}</div>;
}

// ------------------------------------------------------------------ network overview
function NetworkPanel({ d, h, model, setModel, onSelect }: Props) {
  const net = networkAt(d, model, h);
  const hol = holidayAt(d, h);

  const rows = useMemo(() => {
    const all = [...d.m.models.map((m) => ({ ...m, base: false })), ...d.m.baselines.map((m) => ({ ...m, base: true }))];
    return all
      .map((m) => ({ ...m, t: reported(d, m.key, "test")?.MAE ?? 0, ho: reported(d, m.key, "test_holdout_sensors")?.MAE ?? 0 }))
      .sort((a, b) => a.t - b.t);
  }, [d]);
  const maxT = Math.max(...rows.map((r) => r.t));

  const hardest = useMemo(() => {
    return d.m.sensors
      .map((s, i) => ({ s, i, mae: d.m.sensorMae[model][i] ?? 0 }))
      .sort((a, b) => b.mae - a.mae)
      .slice(0, 6);
  }, [d, model]);

  return (
    <>
      <div className="sec">
        <h3 className="cap">Network · {fmtStamp(h)} {hol && <span className="badge hol">{hol.name}</span>}</h3>
        <div className="kv big">
          <div className="k">Actual flow</div><div className="v">{fmtInt(net.actual)}</div><div className="e">veh/h / sensor</div>
          <div className="k"><span className="sw" style={{ background: C.pred }} />Predicted</div>
          <div className="v">{fmtInt(net.pred)}</div><div className="e">{labelOf(d, model).split(" ")[0]}</div>
        </div>
        <div className="hr" />
        <div className="kv">
          <div className="k">Mean absolute error</div><div className="v">{fmtInt(net.mae)}</div><div className="e">veh/h</div>
          <div className="k">Flow vs usual (weekday × hour)</div>
          <div className="v">{net.vsTypical == null ? "—" : `${(net.vsTypical * 100).toFixed(0)}%`}</div><div className="e" />
        </div>
        <div className="note">Averaged over the {net.n} sensors with a reading this hour. Click a sensor on the map for its detail.</div>
      </div>

      <div className="sec">
        <h3 className="cap">Accuracy · test year 2019<span className="hint">MAE, veh/h</span></h3>
        <table className="tbl">
          <thead><tr className="cap"><th>Model</th><th /><th>Seen</th><th>Unseen</th></tr></thead>
          <tbody>
            {rows.map((r, k) => (
              <tr
                key={r.key}
                className={`${r.base ? "base" : "pick"} ${r.key === model ? "cur" : ""} ${k > 0 && rows[k - 1].base !== r.base ? "divider" : ""}`}
                onClick={() => !r.base && setModel(r.key)}
              >
                <td>{r.label}</td>
                <td className="barcell"><span className="bar" style={{ width: `${(r.t / maxT) * 100}%` }} /></td>
                <td>{r.t.toFixed(1)}</td>
                <td>{r.ho.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="note">Seen = the 100 modelling sensors. Unseen = the 20 holdout sensors, never used for training or as neighbours, so that column measures new locations. Click a model to show it on the map.</div>
      </div>

      <div className="sec">
        <h3 className="cap">Hardest sensors<span className="hint">{labelOf(d, model)} · test MAE</span></h3>
        {hardest.map(({ s, i, mae }) => (
          <div key={s.id} className="list-row" onClick={() => onSelect(i)}>
            <span className="a">{s.id}</span>
            <span className="b">{s.fwy} · {s.lanes} lanes{s.holdout ? " · holdout" : ""}</span>
            <span className="c">{mae.toFixed(0)}</span>
          </div>
        ))}
      </div>
    </>
  );
}

// ------------------------------------------------------------------ plain-English verdict
function Verdict({ d, s, h, model }: { d: Dataset; s: number; h: number; model: string }) {
  const a = actualAt(d, s, h);
  const p = predAt(d, model, s, h);
  if (a == null || p == null) return <div className="verdict none">No forecast to judge at this hour.</div>;
  const err = Math.abs(p - a);
  const base = d.m.baselines
    .map((b) => ({ label: b.label, err: Math.abs((predAt(d, b.key, s, h) ?? NaN) - a) }))
    .filter((b) => !Number.isNaN(b.err))
    .sort((x, y) => x.err - y.err);
  const best = base[0];
  const pct = a > 100 ? ` (${((err / a) * 100).toFixed(0)}%)` : "";
  const wins = best && err <= best.err;
  return (
    <div className={`verdict ${wins ? "win" : "lose"}`}>
      <b>{labelOf(d, model)}</b> was {p >= a ? "over" : "under"} by <b>{fmtInt(err)}</b> veh/h{pct}.{" "}
      {best && (wins
        ? <>It beat all {d.m.baselines.length} baselines; the closest, <i>{best.label.toLowerCase()}</i>, was off by {fmtInt(best.err)}.</>
        : <>A simple rule, <i>{best.label.toLowerCase()}</i>, was closer here (off by {fmtInt(best.err)}).</>)}
    </div>
  );
}

// ------------------------------------------------------------------ one sensor
function SensorPanel({ d, h, setH, model, selected, onSelect, playing }: Props & { selected: number }) {
  const s = d.m.sensors[selected];
  const a = actualAt(d, selected, h);
  const p = predAt(d, model, selected, h);
  const typ = typicalAt(d, selected, h);
  const hol = holidayAt(d, h);

  const win = 73;
  const h0 = Math.min(Math.max(0, h - 36), d.nt - win);
  const series: Series[] = useMemo(() => {
    const idx = Array.from({ length: win }, (_, k) => h0 + k);
    return [
      { key: "typ", values: idx.map((x) => typicalAt(d, selected, x)), color: "#566170", width: 1, dash: "3 3" },
      { key: "act", values: idx.map((x) => actualAt(d, selected, x)), color: C.actual, width: 1.6 },
      { key: "pred", values: idx.map((x) => predAt(d, model, selected, x)), color: C.pred, width: 1.6 },
    ];
  }, [d, selected, model, h0]);

  const compare = [
    { key: model, label: labelOf(d, model), strong: true },
    ...d.m.baselines.map((b) => ({ key: b.key, label: b.label, strong: false })),
  ];

  return (
    <>
      <div className="sec">
        <button className="back" onClick={() => onSelect(null)}>← Network</button>
        <div className="sh-title">
          <span className="id">{s.id}</span>
          {s.holdout && <span className="badge hold">Holdout</span>}
          {hol && <span className="badge hol">{hol.name}</span>}
        </div>
        <div className="sh-sub">{s.fwy} · {s.lanes} lanes · {s.lat.toFixed(4)}, {s.lng.toFixed(4)}</div>
      </div>

      <div className="sec">
        <h3 className="cap">{fmtStamp(h)}<span className="hint">veh/h</span></h3>
        <div className="kv big">
          <div className="k"><span className="sw" style={{ background: C.actual }} />Actual</div><div className="v">{fmtInt(a)}</div><div className="e" />
          <div className="k"><span className="sw" style={{ background: C.pred }} />Predicted</div>
          <div className="v">{fmtInt(p)}</div>
          <ErrCell err={a != null && p != null ? p - a : null} ref_={a} />
        </div>
        <Verdict d={d} s={selected} h={h} model={model} />
        <div className="hr" />
        <div className="kv">
          {compare.slice(1).map((c) => {
            const v = predAt(d, c.key, selected, h);
            return (
              <div key={c.key} style={{ display: "contents" }}>
                <div className="k">{c.label}</div><div className="v">{fmtInt(v)}</div>
                <ErrCell err={a != null && v != null ? v - a : null} ref_={a} />
              </div>
            );
          })}
          <div className="k">Usual for this weekday and hour</div><div className="v">{fmtInt(typ)}</div><div className="e" />
        </div>
        <div className="note">Forecast of the average flow from {fmtClock(h)} to {fmtClock(h + 1)}, made at {fmtClock(h)} from the readings up to then. Error = predicted − actual; red when off by more than 20%.</div>
      </div>

      <LivePanel d={d} s={selected} h={h} model={model} playing={playing} />

      <div className="sec">
        <h3 className="cap">Three days around this hour</h3>
        <LineChart series={series} h0={h0} cursor={h} onSeek={(x) => setH(Math.max(d.m.testOffset, x))} holidayHours={d.m.holidays.map((x) => x.hour)} />
        <div className="kv" style={{ marginTop: 8, gridTemplateColumns: "auto auto auto 1fr", justifyContent: "start", gap: "0 18px" }}>
          <div className="k"><span className="sw" style={{ background: C.actual }} />Actual</div>
          <div className="k"><span className="sw" style={{ background: C.pred }} />{labelOf(d, model)}</div>
          <div className="k"><span className="sw" style={{ background: "#566170" }} />Usual</div>
          <div />
        </div>
      </div>

      <div className="sec">
        <h3 className="cap">Why this prediction<span className="hint">TreeSHAP · LightGBM · veh/h</span></h3>
        <ShapBars d={d} s={selected} h={h} />
      </div>

      <div className="sec">
        <h3 className="cap">This sensor, whole of 2019<span className="hint">MAE veh/h</span></h3>
        <table className="tbl">
          <tbody>
            {[...d.m.models, ...d.m.baselines]
              .map((m) => ({ ...m, mae: d.m.sensorMae[m.key][selected] ?? 0 }))
              .sort((x, y) => x.mae - y.mae)
              .map((m) => (
                <tr key={m.key} className={m.key === model ? "cur" : d.m.baselines.some((b) => b.key === m.key) ? "base" : ""}>
                  <td>{m.label}</td><td>{m.mae.toFixed(1)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export default function SidePanel(props: Props) {
  return (
    <aside className="side">
      <div className="fade" key={props.selected ?? "network"}>
        {props.selected == null ? <NetworkPanel {...props} /> : <SensorPanel {...props} selected={props.selected} />}
      </div>
    </aside>
  );
}
