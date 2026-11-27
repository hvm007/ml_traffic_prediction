import { useEffect, useRef, useState } from "react";

export const SPEED_MIN = 0.25;
export const SPEED_MAX = 72;
export const PRESETS = [1, 2, 6, 12, 24, 48];
const LADDER = [0.5, ...PRESETS];

const clamp = (v: number) => Math.min(SPEED_MAX, Math.max(SPEED_MIN, v));
export const fmtSpeed = (v: number) => `${Number.isInteger(v) ? v : +v.toFixed(2)}`;
/** one step along the preset ladder, for the [ and ] keys */
export function stepSpeed(v: number, dir: 1 | -1): number {
  if (dir > 0) return LADDER.find((x) => x > v + 1e-9) ?? LADDER[LADDER.length - 1];
  return [...LADDER].reverse().find((x) => x < v - 1e-9) ?? LADDER[0];
}

// slider position (0..1000) <-> speed, on a log scale so slow speeds get as much room as fast ones
const toPos = (v: number) => (Math.log(v / SPEED_MIN) / Math.log(SPEED_MAX / SPEED_MIN)) * 1000;
const fromPos = (p: number) => SPEED_MIN * Math.pow(SPEED_MAX / SPEED_MIN, p / 1000);

export default function SpeedControl({ speed, setSpeed }: { speed: number; setSpeed: (s: number) => void }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState(fmtSpeed(speed));
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => setText(fmtSpeed(speed)), [speed]);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); setOpen(false); } };
    window.addEventListener("pointerdown", away);
    window.addEventListener("keydown", esc, true);
    return () => { window.removeEventListener("pointerdown", away); window.removeEventListener("keydown", esc, true); };
  }, [open]);

  const commit = (s: string) => {
    const v = parseFloat(s);
    if (Number.isFinite(v) && v > 0) setSpeed(+clamp(v).toFixed(2));
    else setText(fmtSpeed(speed));
  };

  return (
    <div className="speed" ref={box}>
      <button className={`spdbtn ${open ? "on" : ""}`} onClick={() => setOpen(!open)} title="Playback speed ( [ slower · ] faster )">
        <span className="num">{fmtSpeed(speed)}</span> h/s <svg width="8" height="5" viewBox="0 0 8 5"><path d="M0 5l4-5 4 5z" fill="currentColor" /></svg>
      </button>
      {open && (
        <div className="pop">
          <div className="cap">Playback speed <span className="hint">hours of data per second</span></div>
          <div className="seg presets">
            {PRESETS.map((p) => (
              <button key={p} className={p === speed ? "on" : ""} onClick={() => setSpeed(p)}>{p}</button>
            ))}
          </div>
          <div className="slide">
            <input
              type="range" min={0} max={1000} value={toPos(speed)}
              onChange={(e) => setSpeed(+clamp(fromPos(+e.target.value)).toFixed(2))}
              aria-label="Playback speed"
            />
            <div className="slide-ends"><span>{SPEED_MIN}</span><span>{SPEED_MAX}</span></div>
          </div>
          <label className="typed">
            <span>Exact</span>
            <input
              className="num" inputMode="decimal" value={text}
              onChange={(e) => setText(e.target.value)}
              onBlur={(e) => commit(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") { commit(text); (e.target as HTMLInputElement).blur(); } }}
            />
            <span>h/s</span>
          </label>
        </div>
      )}
    </div>
  );
}
