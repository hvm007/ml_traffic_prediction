import { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import { interpolateRgb } from "d3-interpolate";
import type { Dataset } from "../data";
import { NO_DATA, RAMPS, type Layer } from "../color";
import { sensorValue } from "../metrics";

const STYLE_URL = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json";
// Used when the basemap cannot be reached (e.g. no internet at the demo): sensors still render on a plain dark canvas.
const FALLBACK: maplibregl.StyleSpecification = {
  version: 8,
  sources: {},
  layers: [{ id: "bg", type: "background", paint: { "background-color": "#0b0e12" } }],
};

async function resolveStyle(): Promise<maplibregl.StyleSpecification | string> {
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 3500);
    const r = await fetch(STYLE_URL, { signal: ctl.signal });
    clearTimeout(timer);
    if (!r.ok) throw new Error(String(r.status));
    return await r.json();
  } catch {
    return FALLBACK;
  }
}

interface Props {
  d: Dataset;
  h: number;
  layer: Layer;
  source: "actual" | "pred";
  model: string;
  selected: number | null;
  /** fromMap = the click happened on the map itself, so the camera should stay put */
  onSelect: (i: number | null, fromMap?: boolean) => void;
  onHover: (i: number | null, x: number, y: number) => void;
}

const SRC = "sensors";
const TWEEN_MS = 190;
const ease = (k: number) => 1 - Math.pow(1 - k, 3);

export default function MapView({ d, h, layer, source, model, selected, onSelect, onHover }: Props) {
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const ready = useRef(false);
  const cb = useRef({ onSelect, onHover });
  cb.current = { onSelect, onHover };
  const latest = useRef({ d, h, layer, source, model, selected });
  latest.current = { d, h, layer, source, model, selected };

  const shown = useRef<string[]>([]); // colours currently on screen (tweens run from these)
  const raf = useRef(0);
  const skipFly = useRef(false);

  const targetColors = (): string[] => {
    const { d, h, layer, source, model } = latest.current;
    const ramp = RAMPS[layer];
    return d.m.sensors.map((_, i) => {
      const v = sensorValue(d, i, h, layer, source, model);
      return v == null ? NO_DATA : ramp.color(v);
    });
  };

  const buildData = (colors: string[]): GeoJSON.FeatureCollection => {
    const { d, selected } = latest.current;
    const sel = selected == null ? null : d.m.sensors[selected];
    return {
      type: "FeatureCollection",
      features: d.m.sensors.map((s, i) => ({
        type: "Feature",
        geometry: { type: "Point", coordinates: [s.lng, s.lat] },
        properties: {
          i,
          r: 3.2 + s.lanes * 0.85,
          color: colors[i] ?? NO_DATA,
          hold: s.holdout ? 1 : 0,
          // with a sensor selected, everything off its freeway steps back
          dim: sel && !(s.fwy === sel.fwy && s.dir === sel.dir) ? 1 : 0,
        },
      })),
    };
  };

  const push = (colors: string[]) => {
    (map.current?.getSource(SRC) as maplibregl.GeoJSONSource | undefined)?.setData(buildData(colors));
  };

  // create the map once
  useEffect(() => {
    let dead = false;
    (async () => {
      const style = await resolveStyle();
      if (dead || !el.current) return;
      const lats = d.m.sensors.map((s) => s.lat);
      const lngs = d.m.sensors.map((s) => s.lng);
      const m = new maplibregl.Map({
        container: el.current,
        style,
        bounds: [[Math.min(...lngs), Math.min(...lats)], [Math.max(...lngs), Math.max(...lats)]],
        fitBoundsOptions: { padding: { top: 40, left: 40, right: 40, bottom: 150 } },
        attributionControl: false,
        dragRotate: false,
        pitchWithRotate: false,
        maxZoom: 15,
      });
      map.current = m;
      m.touchZoomRotate.disableRotation();
      m.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-left");
      m.on("load", () => {
        // quieten the basemap labels so they don't compete with the sensors
        for (const l of m.getStyle().layers ?? []) {
          if (l.type === "symbol") m.setPaintProperty(l.id, "text-opacity", 0.45);
        }
        // zoom must be the input of a top-level interpolate, so extra size goes inside each stop
        const radius = (extra: number): maplibregl.ExpressionSpecification => [
          "interpolate", ["linear"], ["zoom"],
          8, ["+", ["*", ["get", "r"], 0.75], extra],
          12, ["+", ["*", ["get", "r"], 1.35], extra],
          14, ["+", ["*", ["get", "r"], 1.9], extra],
        ];
        const colors = targetColors();
        shown.current = colors;
        m.addSource(SRC, { type: "geojson", data: buildData(colors) });
        m.addLayer({
          id: "sensors",
          type: "circle",
          source: SRC,
          paint: {
            "circle-radius": radius(0),
            "circle-color": ["get", "color"],
            "circle-opacity": ["case", ["==", ["get", "dim"], 1], 0.3, 0.95],
            "circle-stroke-width": ["case", ["==", ["get", "hold"], 1], 1.8, 0.7],
            "circle-stroke-color": ["case", ["==", ["get", "hold"], 1], "#ffffff", "#0b0e12"],
            "circle-stroke-opacity": ["case", ["==", ["get", "dim"], 1], 0.3, 1],
          },
        });
        for (const [id, extra, color, width, op] of [
          ["hover", 3, "#ffffff", 1.4, 0.85],
          ["selected", 5, "#4cc9f0", 2, 1],
        ] as const) {
          m.addLayer({
            id,
            type: "circle",
            source: SRC,
            filter: ["==", ["get", "i"], -1],
            paint: {
              "circle-radius": radius(extra),
              "circle-color": "rgba(0,0,0,0)",
              "circle-stroke-width": width,
              "circle-stroke-color": color,
              "circle-stroke-opacity": op,
            },
          });
        }
        ready.current = true;
        applySelection();
      });
      m.on("mousemove", "sensors", (e) => {
        m.getCanvas().style.cursor = "pointer";
        const f = e.features?.[0];
        if (!f) return;
        const i = Number(f.properties?.i);
        m.setFilter("hover", ["==", ["get", "i"], i]);
        cb.current.onHover(i, e.point.x, e.point.y);
      });
      m.on("mouseleave", "sensors", () => {
        m.getCanvas().style.cursor = "";
        m.setFilter("hover", ["==", ["get", "i"], -1]);
        cb.current.onHover(null, 0, 0);
      });
      m.on("click", (e) => {
        const f = m.queryRenderedFeatures(e.point, { layers: ["sensors"] })[0];
        const idx = f ? Number(f.properties?.i) : null;
        // only a change of selection reaches the effect below, so only then arm the flag
        skipFly.current = idx != null && idx !== latest.current.selected;
        cb.current.onSelect(idx, true);
      });
    })();
    return () => {
      dead = true;
      cancelAnimationFrame(raf.current);
      map.current?.remove();
      map.current = null;
      ready.current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const applySelection = () => {
    const m = map.current;
    if (!m || !ready.current) return;
    m.setFilter("selected", ["==", ["get", "i"], latest.current.selected ?? -1]);
  };

  // recolour on time / mode change: tween from what is on screen to the new colours
  useEffect(() => {
    if (!ready.current) return;
    const to = targetColors();
    const from = shown.current.length === to.length ? shown.current.slice() : to;
    cancelAnimationFrame(raf.current);
    const t0 = performance.now();
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const step = (now: number) => {
      const k = reduce ? 1 : Math.min(1, (now - t0) / TWEEN_MS);
      const e = ease(k);
      const cols = k >= 1 ? to : to.map((c, i) => (from[i] === c ? c : interpolateRgb(from[i], c)(e)));
      shown.current = cols;
      push(cols);
      if (k < 1) raf.current = requestAnimationFrame(step);
    };
    raf.current = requestAnimationFrame(step);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d, h, layer, source, model]);

  // selection: ring, dim the rest, and move the camera only when the pick came from the side panel
  useEffect(() => {
    applySelection();
    const m = map.current;
    if (!m || !ready.current) return;
    push(shown.current);
    const skip = skipFly.current;
    skipFly.current = false;
    if (selected == null || skip) return;
    const s = d.m.sensors[selected];
    m.flyTo({ center: [s.lng, s.lat], zoom: Math.max(m.getZoom(), 11), duration: 900, essential: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  return <div ref={el} className="map" />;
}
