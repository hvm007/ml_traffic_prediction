import { useMemo } from "react";
import { line } from "d3-shape";
import { scaleLinear } from "d3-scale";
import { fmtInt, hourToDate } from "../data";
import { useSize } from "../hooks";

export interface Series {
  key: string;
  values: (number | null)[]; // one per hour starting at h0
  color: string;
  width?: number;
  dash?: string;
  opacity?: number;
}

interface Props {
  series: Series[];
  h0: number;
  cursor: number;
  height?: number;
  onSeek?: (h: number) => void;
  holidayHours?: number[];
}

const M = { l: 38, r: 6, t: 8, b: 18 };

export default function LineChart({ series, h0, cursor, height = 168, onSeek, holidayHours = [] }: Props) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const n = series[0]?.values.length ?? 0;

  const g = useMemo(() => {
    if (w < 10 || !n) return null;
    let max = 0;
    for (const s of series) for (const v of s.values) if (v != null && v > max) max = v;
    const top = Math.max(500, Math.ceil(max / 500) * 500);
    const x = scaleLinear().domain([h0, h0 + n - 1]).range([M.l, w - M.r]);
    const y = scaleLinear().domain([0, top]).range([height - M.b, M.t]);
    const mk = line<number | null>().defined((v) => v != null).x((_, i) => x(h0 + i)).y((v) => y(v as number));
    const yt = [0, top / 2, top];
    const days: { hh: number; label: string }[] = [];
    const first = Math.ceil(h0 / 24) * 24;
    for (let hh = first; hh < h0 + n; hh += 24) {
      const dt = hourToDate(hh);
      days.push({ hh, label: ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"][dt.getUTCDay()] + " " + dt.getUTCDate() });
    }
    return { x, y, paths: series.map((s) => mk(s.values) ?? ""), yt, days };
  }, [series, h0, n, w, height]);

  const seek = (e: React.PointerEvent) => {
    if (!onSeek || !g) return;
    const r = e.currentTarget.getBoundingClientRect();
    const hh = Math.round(g.x.invert(e.clientX - r.left));
    onSeek(Math.min(h0 + n - 1, Math.max(h0, hh)));
  };

  return (
    <div ref={ref} style={{ width: "100%", height }}>
      {g && (
        <svg width={w} height={height} onPointerDown={seek} style={{ cursor: onSeek ? "crosshair" : "default", display: "block" }}>
          {g.yt.map((v) => (
            <g key={v}>
              <line x1={M.l} x2={w - M.r} y1={g.y(v)} y2={g.y(v)} stroke="#1e2630" />
              <text x={M.l - 7} y={g.y(v) + 3.5} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#566170">{fmtInt(v)}</text>
            </g>
          ))}
          {g.days.map((t) => (
            <g key={t.hh}>
              <line x1={g.x(t.hh)} x2={g.x(t.hh)} y1={M.t} y2={height - M.b} stroke="#161d26" />
              {g.x(t.hh) < w - M.r - 34 && <text x={g.x(t.hh) + 3} y={height - 4} fontSize="10" fontFamily="IBM Plex Mono" fill="#566170">{t.label}</text>}
            </g>
          ))}
          {holidayHours.filter((hh) => hh >= h0 && hh < h0 + n).map((hh) => (
            <rect key={hh} x={g.x(hh)} y={M.t} width={g.x(Math.min(hh + 24, h0 + n - 1)) - g.x(hh)} height={height - M.b - M.t} fill="#ffb454" opacity="0.10" />
          ))}
          {series.map((s, i) => (
            <path key={s.key} d={g.paths[i]} fill="none" stroke={s.color} strokeWidth={s.width ?? 1.4} strokeDasharray={s.dash} opacity={s.opacity ?? 1} strokeLinejoin="round" />
          ))}
          <line x1={g.x(cursor)} x2={g.x(cursor)} y1={M.t} y2={height - M.b} stroke="#4cc9f0" strokeWidth="1.2" />
          {series.map((s) => {
            const v = s.values[cursor - h0];
            return v == null ? null : <circle key={s.key} cx={g.x(cursor)} cy={g.y(v)} r="3" fill={s.color} stroke="#0f1318" strokeWidth="1.2" />;
          })}
        </svg>
      )}
    </div>
  );
}
