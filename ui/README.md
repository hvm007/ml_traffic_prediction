# SD Flow – prediction explorer

Map-first UI for the traffic-flow models: scrub through the Nov–Dec 2019 test period, compare
actual vs predicted flow per sensor, switch models, and inspect single predictions.

## Run

The generated data (`ui/public/data/`, ~15 MB) is committed, so to just look at the UI skip to
`cd ui && npm install && npm run dev`. Regenerate it only if the models or features change.

To regenerate, from the repo root:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt     # pinned versions: the .joblib models need them
    .venv/bin/python ui/scripts/precompute.py              # ~15 s, writes ui/public/data/
    .venv/bin/python ui/scripts/precompute.py --shap-only  # optional, ~35 min, powers "Why this prediction"

Then:

    cd ui && npm install && npm run dev      # http://localhost:5173

`precompute.py` re-scores every model and refuses to write anything unless the numbers match
`model_results.csv`, so the UI always shows the same metrics as the report.

## Notes
- Needs internet only for the basemap tiles. Offline, sensors still render on a plain dark canvas.
- All six models are in the UI, including Random Forest (the shipped forest under 95 MB; see `PROJECT_NOTES.md` §17).
- Keys: Space play/pause, ←/→ ±1 h, Shift+←/→ ±1 day, `[` / `]` slower / faster, Esc deselect sensor.
- Playback speed: presets, a slider and an exact value (0.25–72 hours of data per second).
- This is a replay of recorded 2019 data. Predictions are stored model outputs for days that have
  already happened, not live forecasts.
