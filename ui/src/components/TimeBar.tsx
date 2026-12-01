import { useMemo, useRef } from "react";
import { line } from "d3-shape";
import { dateToHour, fmtClock, fmtDay, hourToDate, type Dataset } from "../data";
import { holidayAt, networkAt } from "../metrics";
import { STRIP } from "../color";
import { useSize } from "../hooks";
import SpeedControl from "./SpeedControl";

interface Props {
  d: Dataset;
  h: number;
  setH: (h: number) => void;
  playing: boolean;
  setPlaying: (p: boolean) => void;
  speed: number;
  setSpeed: (s: number) => void;
  model: string;
}

const PAD = { t: 16, b: 27 };
const STRIP_H = 6;

export default function TimeBar({ d, h, setH, playing, setPlaying, speed, setSpeed, model }: Props) {
  const [box, { w, h: H }] = useSize<HTMLDivElement>();
  const h0 = d.m.testOffset;
  const h1 = d.nt - 1;
  const dragging = useRef(false);
  const x = (hh: number) => ((hh - h0) / (h1 - h0)) * w;
  const hol = holidayAt(d, h);

  // network-wide mean error for every hour of the test period (re-computed when the model changes)
  const strip = useMemo(() => {
    const out: number[] = [];
    for (let k = h0; k <= h1; k++) out.push(networkAt(d, model, k).mae ?? NaN);
    return out;
  }, [d, model, h0, h1]);

  const geom = useMemo(() => {
    if (w < 10) return null;
    const ih = Math.max(10, H - PAD.t - PAD.b);
    const y = (v: number) => PAD.t + ih - (v / (d.netMax * 1.04)) * ih;
    const pts: [number, number][] = [];
    for (let k = h0; k <= h1; k++) if (!Number.isNaN(d.netActual[k])) pts.push([k, d.netActual[k]]);
        const l = line<[number, number]>().x((p) => x(p[0])).y((p) => y(p[1]))(pts);
    const days: { day: number; mean: number; weekend: boolean }[] = [];
    const ticks: { hh: number; label: string; major: boolean }[] = [];
    for (let day = Math.ceil(h0 / 24) * 24 - (h0 % 24 === 0 ? 0 : 0); day <= h1; day += 24) {
      const dt = hourToDate(day);
      if (day >= h0 && day + 23 <= h1) {
        let sum = 0, n = 0;
        for (let k = day; k < day + 24; k++) if (!Number.isNaN(d.netActual[k])) { sum += d.netActual[k]; n++; }
        if (n) days.push({ day, mean: sum / n, weekend: [0, 6].includes(dt.getUTCDay()) });
      }
      if (day >= h0 && dt.getUTCDay() === 1 && w / ((h1 - h0) / 24) > 9) ticks.push({ hh: day, label: String(dt.getUTCDate()), major: false });   // Monday numbers only when there is room
      if (day >= h0 && dt.getUTCDate() === 1) ticks.push({ hh: day, label: fmtDay(day).split(" ").slice(1).join(" "), major: true });
    }
    // a Monday label that sits right next to a month label would overprint it
    const majors = ticks.filter((t) => t.major).map((t) => x(t.hh));
    const shown = ticks.filter((t) => t.major || majors.every((m) => Math.abs(x(t.hh) - m) > 44));
    return { l, y, ih, days, ticks: shown };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d, w, H]);

  const seek = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const px = e.clientX - r.left - 14;
    setH(Math.min(h1, Math.max(h0, Math.round(h0 + (px / w) * (h1 - h0)))));
  };

  const jumps = [
    { label: "Normal Monday", hh: dateToHour("2019-11-18") + 7 },
    ...d.m.holidays.filter((x) => x.type === 1).map((x) => ({ label: x.name, hh: x.hour + 16 })),   // the four major holidays
  ];

  // holiday names along the top, skipping any that would overprint the previous one
  const holLabels = useMemo(() => {
    const out: { date: string; name: string; px: number; end: boolean }[] = [];
    let last = -1e9;
    for (const hol_ of d.m.holidays) {
      const px = x(hol_.hour) + 4, wd = hol_.name.length * 5.6;
      const end = px + wd > w - 2;
      const left = end ? px - 8 - wd : px;
      if (left < last + 6) continue;
      out.push({ date: hol_.date, name: hol_.name, px: end ? px - 8 : px, end });
      last = end ? px - 8 : left + wd;
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d, w]);

  return (
    <div className="timebar">
      <div className="tb-left">
        <div>
          <div className="tb-clock">{fmtClock(h)}</div>
          <div className="tb-day">
            {fmtDay(h)} 2019 {hol && <span className="badge hol">{hol.name}</span>}
          </div>
        </div>
        <div className="tb-btns">
          <button className="ib" title="Back 1 h (←)" onClick={() => setH(Math.max(h0, h - 1))}>
            <svg width="12" height="12" viewBox="0 0 12 12"><path d="M9 2 4 6l5 4M3 2v8" stroke="currentColor" fill="none" strokeWidth="1.4" /></svg>
          </button>
          <button className="ib play" title="Play / pause (space)" onClick={() => setPlaying(!playing)}>
            {playing ? (
              <svg width="12" height="12" viewBox="0 0 12 12"><path d="M3.5 2v8M8.5 2v8" stroke="currentColor" strokeWidth="2" /></svg>
            ) : (
              <svg width="12" height="12" viewBox="0 0 12 12"><path d="M3 1.5v9l7.5-4.5z" fill="currentColor" /></svg>
            )}
          </button>
          <button className="ib" title="Forward 1 h (→)" onClick={() => setH(Math.min(h1, h + 1))}>
            <svg width="12" height="12" viewBox="0 0 12 12"><path d="M3 2l5 4-5 4M9 2v8" stroke="currentColor" fill="none" strokeWidth="1.4" /></svg>
          </button>
          <SpeedControl speed={speed} setSpeed={setSpeed} />
        </div>
      </div>

      <div
        className="tb-track"
        ref={box}
        onPointerDown={(e) => { dragging.current = true; (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); seek(e); }}
        onPointerMove={(e) => dragging.current && seek(e)}
        onPointerUp={() => (dragging.current = false)}
      >
        <div className="chips" onPointerDown={(e) => e.stopPropagation()}>
          {jumps.map((j) => (
            <button key={j.label} className="chip" onClick={() => setH(j.hh)}>{j.label}</button>
          ))}
          <span className="chipnote">strip under the chart: forecast error per hour, brighter = worse</span>
        </div>
        {geom && (
          <svg viewBox={`0 0 ${w} ${H}`} width={w} height={H} style={{ marginLeft: 0 }}>
            {geom.days.map((b) => (
              <rect key={b.day} x={x(b.day) + 1} y={geom.y(b.mean)} width={Math.max(1, x(b.day + 24) - x(b.day) - 2)}
                height={PAD.t + geom.ih - geom.y(b.mean)} fill={b.weekend ? "#7c8795" : "#e6edf3"} opacity={b.weekend ? 0.2 : 0.16} />
            ))}
            <path d={geom.l ?? ""} fill="none" stroke="#e6edf3" strokeWidth="1" opacity="0.5" />
            {d.m.holidays.map((x_) => (
              <g key={x_.date}>
                <rect x={x(x_.hour)} y={PAD.t} width={x(x_.hour + 24) - x(x_.hour)} height={geom.ih} fill="#ffb454" opacity="0.12" />
                <line x1={x(x_.hour)} x2={x(x_.hour)} y1={PAD.t - 4} y2={PAD.t + geom.ih} stroke="#ffb454" strokeWidth="1" opacity="0.8" />
              </g>
            ))}
            {holLabels.map((l) => (
              <text key={l.date} x={l.px} y={PAD.t - 5} fill="#ffb454" fontSize="10.5" opacity="0.9" textAnchor={l.end ? "end" : "start"}>{l.name}</text>
            ))}
            {geom.ticks.map((t) => (
              <text key={t.hh + t.label} x={x(t.hh)} y={H - 3} fill={t.major ? "#a6b0bd" : "#566170"} fontSize="10" fontFamily="IBM Plex Mono" textAnchor={t.major ? "start" : "middle"}>
                {t.major ? t.label : t.label}
              </text>
            ))}
            {strip.map((v, k) => Number.isNaN(v) ? null : (
              <rect key={k} x={x(h0 + k)} y={PAD.t + geom.ih + 4} width={Math.max(0.8, x(h0 + k + 1) - x(h0 + k) + 0.4)} height={STRIP_H} fill={STRIP.color(v)} />
            ))}
            <line x1={x(h)} x2={x(h)} y1={PAD.t - 2} y2={PAD.t + geom.ih + 4 + STRIP_H} stroke="#4cc9f0" strokeWidth="1.5" />
            <circle cx={x(h)} cy={Number.isNaN(d.netActual[h]) ? PAD.t : geom.y(d.netActual[h])} r="3.5" fill="#4cc9f0" />
          </svg>
        )}
      </div>
    </div>
  );
}
