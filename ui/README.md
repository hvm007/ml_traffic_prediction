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

On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python` instead of `.venv/bin/...`.

Then:

    cd ui && npm install && npm run dev      # http://localhost:5173

### Live model (optional, recommended for the demo)
In a second terminal, from the repo root:

    .venv/bin/python ui/server/serve.py      # http://127.0.0.1:8000, or `npm run api` from ui/
    .venv\Scripts\python ui\server\serve.py   # the same on Windows (`npm run api` works only on macOS/Linux)

Select a sensor and the **Run the model live** panel calls the trained model right now through `/api/predict`
(Vite proxies `/api` to the server). It takes the model-ready feature row for that sensor and hour from
`preprocessed_outputs/features_*.parquet`, calls `.predict()`, and shows the result with the time it took.
For the recorded inputs it matches the stored replay (it says so). A *what if* control changes the latest
reading and the holiday flag; the inputs derived from them (change, 3 h and 24 h mean and spread, neighbour
difference) are recomputed, so you can see how the model reacts. Any of the six models can be used. Without the
server the panel explains how to start it and everything else keeps working from the stored data.

`precompute.py` re-scores every model and refuses to write anything unless the numbers match
`model_results.csv`, so the UI always shows the same metrics as the report.

## Notes
- Needs internet only for the basemap tiles. Offline, sensors still render on a plain dark canvas.
- All six models are in the UI, including Random Forest (the best forest under 95 MB; see section 7 of the report).
- Keys: Space play/pause, ←/→ ±1 h, Shift+←/→ ±1 day, `[` / `]` slower / faster, Esc deselect sensor.
- Playback speed: presets, a slider and an exact value (0.25–72 hours of data per second).
- This is a backtest on recorded 2019 data (Nov–Dec): predictions exist for days that have already happened, so the
  map and charts use stored model outputs, and the live panel runs the same models on the same recorded inputs.
  It is not a forecast of future traffic: there is no real-time sensor feed.
