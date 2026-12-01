"""
Live prediction server for the UI.

Run from the repo root (same environment as the experiments):
    .venv/bin/python ui/server/serve.py            # listens on http://127.0.0.1:8000

For one (sensor, hour) it takes the model-ready feature row from preprocessed_multiyear_outputs/features_*.parquet
(the same rows the models were benchmarked on), optionally applies a "what if" to the latest reading, and
calls the trained model's .predict() right now. Nothing here is cached or looked up: the number that
comes back is the model's output for that request.

    GET  /api/health
    POST /api/shap     {"sensor": 1123114, "hour": 1000}   TreeSHAP of the LightGBM prediction (why it predicts what it does)
    POST /api/predict  {"sensor": 1123114, "hour": 1000, "model": "lightgbm",
                        "what_if": {"lag_0": 3000, "is_holiday": 1}}      (what_if is optional)

Only the Python standard library is used for serving, so requirements.txt is unchanged.
"""
import json
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "preprocessed_multiyear_outputs"
HOST, PORT = "127.0.0.1", 8000

cfg = json.load(open(DATA / "config.json"))
FEATS, CATS = cfg["features"], cfg["cat_features"]
T0 = pd.Timestamp("2019-01-01 00:00")  # same time axis as the UI: hour 0 = 1 Jan 2019 00:00 (the test year)

MODELS = {  # key (as in the UI manifest) -> (file, needs categorical dtype)
    "lightgbm": ("model_lightgbm.joblib", True),
    "xgboost": ("model_xgboost.joblib", True),
    "hgb": ("model_hgb.joblib", True),
    "random_forest": ("model_random_forest.joblib", False),
    "decision_tree": ("model_decision_tree.joblib", False),
    "pca_lr": ("model_pca_lr.joblib", False),
}
_loaded: dict = {}
_lock = threading.Lock()


def get_model(key):
    with _lock:
        if key not in _loaded:
            t = time.time()
            _loaded[key] = joblib.load(DATA / MODELS[key][0])
            print(f"  loaded {key} in {time.time() - t:.1f}s", flush=True)
        return _loaded[key]


# ---------------------------------------------------------------- feature rows (test period, modelling + holdout sensors)
print("Loading feature rows ...", flush=True)
_tr = pd.read_parquet(DATA / "features_train.parquet", columns=CATS)
cat_dtype = {c: pd.CategoricalDtype(sorted(_tr[c].unique())) for c in CATS}
del _tr
test = pd.read_parquet(DATA / "features_test.parquet")
hold = pd.read_parquet(DATA / "features_holdout_sensors.parquet")
rows = pd.concat([test, hold[hold["split"] == "test"]], ignore_index=True)
rows["sensor"] = rows["sensor"].astype(int)
rows["h"] = ((pd.to_datetime(rows["target_time"]) - T0) / pd.Timedelta("1h")).astype(int)
rows = rows.set_index(["sensor", "h"]).sort_index()[FEATS + ["target"]]
H_MIN, H_MAX = int(rows.index.get_level_values("h").min()), int(rows.index.get_level_values("h").max())
print(f"  {len(rows):,} rows, hours {H_MIN}..{H_MAX}", flush=True)

# what-if limits
LAG0_MAX = 20000.0


def apply_what_if(row: pd.DataFrame, what_if: dict):
    """Change the latest reading and/or the holiday flag, and recompute every input that is derived from them.

    lag_0 feeds diff_1, roll_mean_3, roll_std_3, roll_mean_24, roll_std_24, roll_max_24, nbr_diff_0, anom_0 and
    prof_x_anom, so those are updated too (the 24 h mean and std exactly, from their definitions; anom_0 and
    prof_x_anom exactly, because the sensor's normal level is a column of the row). roll_max_24 is exact unless
    the old reading was the 24 h maximum and the new one is lower; then the best bound from the last four readings
    is used and the field is reported as approximate.

    The holiday switch sets is_holiday together with holiday_type (1 = major holiday when switched on, 0 when off) and
    clears holiday_adjacent, so the three holiday inputs stay consistent.
    """
    changed, approx = [], []
    r = row.iloc[0]
    if "lag_0" in what_if:
        new = float(what_if["lag_0"])
        old, l1, l2, l3 = (float(r[k]) for k in ("lag_0", "lag_1", "lag_2", "lag_3"))
        n = 24
        mean0, std0, max0 = float(r["roll_mean_24"]), float(r["roll_std_24"]), float(r["roll_max_24"])
        mean1 = mean0 + (new - old) / n
        s2 = (n - 1) * std0 ** 2 + n * mean0 ** 2 - old ** 2 + new ** 2
        row["lag_0"] = new
        row["diff_1"] = new - l1
        row["roll_mean_3"] = (new + l1 + l2) / 3
        row["roll_std_3"] = float(np.std([new, l1, l2], ddof=1))
        row["roll_mean_24"] = mean1
        row["roll_std_24"] = float(np.sqrt(max((s2 - n * mean1 ** 2) / (n - 1), 0.0)))
        if new >= max0 or old < max0:
            row["roll_max_24"] = max(max0, new)
        else:
            row["roll_max_24"] = max(new, l1, l2, l3)
            approx.append("roll_max_24")
        row["nbr_diff_0"] = float(r["nbr_0"]) - new
        row["anom_0"] = new / max(float(r["prof_now"]), 1.0) - 1.0
        row["prof_x_anom"] = float(r["prof_target"]) * (1.0 + float(row["anom_0"].iloc[0]))
        changed += ["lag_0", "diff_1", "roll_mean_3", "roll_std_3", "roll_mean_24", "roll_std_24", "roll_max_24", "nbr_diff_0",
                    "anom_0", "prof_x_anom"]
    if "is_holiday" in what_if:
        on = int(what_if["is_holiday"])
        row["is_holiday"] = on
        row["holiday_type"] = 1 if on else 0
        row["holiday_adjacent"] = 0
        changed += ["is_holiday", "holiday_type", "holiday_adjacent"]
    return changed, approx


def predict(key, row: pd.DataFrame):
    X = row[FEATS].copy()
    if MODELS[key][1]:
        for c in CATS:
            X[c] = X[c].astype(cat_dtype[c])
    model = get_model(key)
    t = time.perf_counter()
    with _lock:
        p = float(np.asarray(model.predict(X), dtype=float)[0])
    return p, (time.perf_counter() - t) * 1000


SHOW = ["lag_0", "lag_1", "lag_day", "lag_week", "roll_mean_24", "nbr_0", "is_holiday"]


def handle_predict(body: dict):
    key = body.get("model", "lightgbm")
    if key not in MODELS:
        return 400, {"error": f"unknown model '{key}'"}
    try:
        s, h = int(body["sensor"]), int(body["hour"])
    except (KeyError, TypeError, ValueError):
        return 400, {"error": "need integer 'sensor' and 'hour'"}
    if (s, h) not in rows.index:
        return 404, {"error": f"no model-ready row for sensor {s} at hour {h} (predictions exist for {H_MIN}..{H_MAX}, i.e. the whole of 2019)"}

    what_if = body.get("what_if") or {}
    clean = {}
    if "lag_0" in what_if:
        v = float(what_if["lag_0"])
        if not np.isfinite(v) or v < 0 or v > LAG0_MAX:
            return 400, {"error": f"lag_0 must be between 0 and {int(LAG0_MAX)}"}
        clean["lag_0"] = v
    if "is_holiday" in what_if:
        clean["is_holiday"] = 1 if int(what_if["is_holiday"]) else 0

    base_row = rows.loc[[(s, h)]].copy()
    base, ms = predict(key, base_row)
    out = {"model": key, "sensor": s, "hour": h, "actual": float(base_row["target"].iloc[0]), "baseline": base,
           "prediction": base, "latency_ms": round(ms, 2), "what_if": clean, "changed": [], "approximate": []}
    if clean:
        row = rows.loc[[(s, h)]].copy()
        changed, approx = apply_what_if(row, clean)
        out["prediction"], out["latency_ms"] = predict(key, row)
        out["latency_ms"] = round(out["latency_ms"], 2)
        out["changed"], out["approximate"] = changed, approx
    out["inputs"] = {k: float(base_row[k].iloc[0]) for k in SHOW}
    return 200, out


def handle_shap(body: dict):
    """TreeSHAP (exact, from LightGBM itself) for the recorded inputs of one sensor-hour: one contribution per feature
    in veh/h, plus the bias, so that bias + sum(contributions) equals the model's prediction."""
    try:
        s, h = int(body["sensor"]), int(body["hour"])
    except (KeyError, TypeError, ValueError):
        return 400, {"error": "need integer 'sensor' and 'hour'"}
    if (s, h) not in rows.index:
        return 404, {"error": f"no model-ready row for sensor {s} at hour {h}"}
    row = rows.loc[[(s, h)]]
    X = row[FEATS].copy()
    for c in CATS:
        X[c] = X[c].astype(cat_dtype[c])
    model = get_model("lightgbm")
    t = time.perf_counter()
    with _lock:
        c = np.asarray(model.predict(X, pred_contrib=True), dtype=float)[0]   # [n_features + 1], last = bias
    return 200, {"features": FEATS, "values": [float(v) for v in c[:-1]], "bias": float(c[-1]),
                 "prediction": float(c.sum()), "latency_ms": round((time.perf_counter() - t) * 1000, 2)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in (("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "Content-Type"),
                     ("Access-Control-Allow-Methods", "GET, POST, OPTIONS")):
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/api/health":
            self._send(200, {"ok": True, "models": list(MODELS), "loaded": list(_loaded), "hours": [H_MIN, H_MAX]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        route = self.path.split("?")[0]
        if route not in ("/api/predict", "/api/shap"):
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            code, obj = (handle_predict if route == "/api/predict" else handle_shap)(body)
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            code, obj = 400, {"error": f"bad request: {e}"}
        except Exception as e:  # keep the server alive; the UI shows the message
            code, obj = 500, {"error": f"{type(e).__name__}: {e}"}
        self._send(code, obj)

    def log_message(self, fmt, *args):  # quiet
        pass


if __name__ == "__main__":
    get_model("lightgbm")  # warm up: first call otherwise pays the load time
    predict("lightgbm", rows.iloc[[0]])
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Live prediction server on http://{HOST}:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
