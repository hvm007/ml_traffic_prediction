import { useCallback, useEffect, useState } from "react";
import { fmtInt, type Dataset } from "../data";
import { C } from "../color";
import { labelOf, predAt } from "../metrics";
import { liveHealth, livePredict, SERVER_CMD, type LiveResult } from "../live";

interface Props {
  d: Dataset;
  s: number;
  h: number;
  model: string;
  playing: boolean;
}

const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${fmtInt(Math.abs(v))}`;

/** Calls the trained model on the local server for the selected sensor and hour, with an optional "what if". */
export default function LivePanel({ d, s, h, model, playing }: Props) {
  const sensor = d.m.sensors[s];
  const [online, setOnline] = useState<boolean | null>(null);
  const [res, setRes] = useState<LiveResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  // what-if values belong to one (sensor, hour, model); a different pick starts again from the recorded inputs
  const key = `${sensor.id}|${h}|${model}`;
  const [wi, setWi] = useState<{ key: string; lag0: number | null; hol: boolean | null }>({ key: "", lag0: null, hol: null });
  const act = wi.key === key ? wi : { key, lag0: null, hol: null as boolean | null };

  const check = useCallback(() => { setOnline(null); liveHealth().then(setOnline); }, []);
  useEffect(check, [check]);

  useEffect(() => {
    if (!online || playing) return;
    const ctl = new AbortController();
    const what_if: { lag_0?: number; is_holiday?: number } = {};
    if (act.lag0 != null) what_if.lag_0 = act.lag0;
    if (act.hol != null) what_if.is_holiday = act.hol ? 1 : 0;
    const t = setTimeout(() => {
      livePredict({ sensor: sensor.id, hour: h, model, what_if }, ctl.signal)
        .then((r) => { setRes(r); setErr(null); })
        .catch((e) => {
          if (e.name === "AbortError") return;
          if (e instanceof TypeError) setOnline(false); // server went away
          else setErr(String(e.message ?? e));
        });
    }, 120);
    return () => { clearTimeout(t); ctl.abort(); };
  }, [online, playing, sensor.id, h, model, act.lag0, act.hol]);

  const name = labelOf(d, model);
  const head = (
    <h3 className="cap">
      Run the model live
      <span className="hint">{online ? <><i className="dot on" />local server</> : online === false ? <><i className="dot" />not running</> : "checking…"}</span>
    </h3>
  );

  if (online === false) {
    return (
      <div className="sec">
        {head}
        <div className="note" style={{ marginTop: 0 }}>
          The numbers above are the stored output of the same trained models. To call a model right now, start the server
          from the repo root:
        </div>
        <div className="cmd num">{SERVER_CMD}</div>
        <button className="chip retry" onClick={check}>Check again</button>
      </div>
    );
  }
  if (online === null) return <div className="sec">{head}</div>;

  const fresh = res && res.sensor === sensor.id && res.hour === h && res.model === model ? res : null;
  const recorded = fresh?.inputs.lag_0 ?? null;
  const maxLag = Math.min(20000, Math.ceil((sensor.lanes * 2400) / 100) * 100);
  const lag = act.lag0 ?? recorded ?? 0;
  const stored = predAt(d, model, s, h);
  const pred = fresh ? Math.max(0, fresh.prediction) : null;
  const base = fresh ? Math.max(0, fresh.baseline) : null;
  const edited = act.lag0 != null || act.hol != null;
  const recordedHol = fresh ? fresh.inputs.is_holiday === 1 : false;
  const holiday = act.hol ?? recordedHol;
  const identical = fresh && !edited && stored != null && Math.abs(base! - stored) < 1;
  const set = (lag0: number | null, hol: boolean | null) => setWi({ key, lag0, hol });

  return (
    <div className="sec">
      {head}
      {playing ? (
        <div className="note" style={{ marginTop: 0 }}>Pause playback to run the model on this hour.</div>
      ) : err ? (
        <div className="verdict lose">{err}</div>
      ) : (
        <>
          <div className="kv big">
            <div className="k"><span className="sw" style={{ background: C.pred }} />{edited ? "What-if" : "Live"}</div>
            <div className="v" style={{ opacity: fresh ? 1 : 0.4 }}>{fresh ? fmtInt(pred) : "…"}</div>
            <div className="e">{fresh && edited && base != null ? signed(pred! - base) : ""}</div>
          </div>
          <div className="note">
            {fresh
              ? <>{name} · {fresh.latency_ms < 1 ? "<1" : fresh.latency_ms.toFixed(fresh.latency_ms < 10 ? 1 : 0)} ms to predict.{" "}
                {edited
                  ? <>Change vs the recorded inputs ({fmtInt(base)}).</>
                  : identical ? <span className="okc">Identical to the stored replay.</span> : null}</>
              : "Calling the model…"}
          </div>

          <div className="hr" />
          <div className="whatif">
            <div className="wi-head">
              <span>What if the last hour had been different?</span>
              {edited && <button className="chip" onClick={() => set(null, null)}>Reset</button>}
            </div>
            <div className="wi-row">
              <span>Flow in the last hour</span>
              <b className="num">{fmtInt(lag)}</b>
              <span className="faint">veh/h{recorded != null && act.lag0 != null ? ` · recorded ${fmtInt(recorded)}` : ""}</span>
            </div>
            <div className="slide">
              <input
                type="range" min={0} max={maxLag} step={10} value={Math.min(lag, maxLag)}
                disabled={recorded == null}
                onChange={(e) => set(Number(e.target.value), act.hol)}
                aria-label="Flow in the last hour, vehicles per hour"
              />
              <div className="slide-ends"><span>0</span><span>{fmtInt(maxLag)}</span></div>
            </div>
            <label className="wi-check">
              <input type="checkbox" checked={holiday} disabled={!fresh} onChange={(e) => set(act.lag0, e.target.checked === recordedHol ? null : e.target.checked)} />
              The predicted hour is a public holiday
            </label>
            <div className="note">
              Everything else stays as recorded. Inputs built from the last hour (change, 3 h and 24 h averages and spread)
              are recomputed.{fresh?.approximate.length ? " The 24 h maximum is approximate here." : ""}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
