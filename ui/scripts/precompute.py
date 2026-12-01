"""
Precompute everything the UI needs, so the browser never has to run a model.

Run from the repo root:
    .venv/bin/python ui/scripts/precompute.py

Writes to ui/public/data/:
    manifest.json      sensors, time axis, models, metrics, holidays, file layout
    actual.bin         Int16  [sensor][hour]   real flow (-32768 = missing)
    typical.bin        Int16  [sensor][168]    weekday x hour median over the training period (the historical-average baseline)
    pred_<name>.bin    Int16  [sensor][hour]   1-hour-ahead predictions, raw model output (can be slightly negative)

Time axis: hourly, hour h = 2019-01-01 00:00 + h hours (the whole test year, 8,760 hours). A value at hour h is the
flow in the hour *starting* at that time (same convention as `target_time` in the feature tables).
Predictions are stored at the hour they predict (target_time), i.e. the model ran one hour earlier.
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "preprocessed_multiyear_outputs"
OUT = ROOT / "ui" / "public" / "data"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DATA))
from evaluation import evaluate  # noqa: E402

cfg = json.load(open(DATA / "config.json"))
FEATS, CATS = cfg["features"], cfg["cat_features"]

T0 = pd.Timestamp("2019-01-01 00:00")
T_END = pd.Timestamp("2019-12-31 23:00")
HOURS = pd.date_range(T0, T_END, freq="h")
NT = len(HOURS)
TEST_START = T0                      # the whole of 2019 is the test period
TEST_HOURS = pd.date_range(TEST_START, T_END, freq="h")
NTEST = len(TEST_HOURS)
TEST_OFF = int((TEST_START - T0) / pd.Timedelta("1h"))

# ---------------------------------------------------------------- data
test = pd.read_parquet(DATA / "features_test.parquet")
hold = pd.read_parquet(DATA / "features_holdout_sensors.parquet")
hold_test = hold[hold["split"] == "test"]
train = pd.read_parquet(DATA / "features_train.parquet", columns=CATS)   # only for the category lists

model_sensors = [int(s) for s in cfg["model_sensors"]]
holdout_sensors = [int(s) for s in cfg["holdout_sensors"]]
sensors = model_sensors + holdout_sensors
sidx = {s: i for i, s in enumerate(sensors)}
NS = len(sensors)

rows = pd.concat([test.assign(is_holdout=False), hold_test.assign(is_holdout=True)], ignore_index=True)
rows["sensor"] = rows["sensor"].astype(int)
rows["s"] = rows["sensor"].map(sidx)
rows["t"] = ((pd.to_datetime(rows["target_time"]) - T0) / pd.Timedelta("1h")).astype(int)
assert rows["s"].notna().all()
assert not rows.duplicated(["s", "t"]).any()

# categorical dtype shared by every split (so category codes always line up)
cat_dtype = {c: pd.CategoricalDtype(sorted(train[c].unique())) for c in CATS}


def features(df, categorical):
    X = df[FEATS].copy()
    if categorical:
        for c in CATS:
            X[c] = X[c].astype(cat_dtype[c])
    return X

# ---------------------------------------------------------------- sensor metadata
meta = (rows.sort_values("target_time").groupby("sensor")
        .agg(lat=("Lat", "first"), lng=("Lng", "first"), fwy=("Fwy", "first"),
             dir=("Direction", "first"), lanes=("Lanes", "first"), holdout=("is_holdout", "first")))

# ---------------------------------------------------------------- actual flow
flow = pd.read_parquet(DATA / "flow_hourly_clean.parquet")
flow.index = pd.to_datetime(flow.index)
flow.columns = [int(c) for c in flow.columns]
flow = flow[sensors]

actual = flow.reindex(HOURS).to_numpy().T  # [sensor][hour]


MISSING = -32768  # sentinel for 'no value'


def to_i16(a):
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, MISSING, dtype=np.int16)
    ok = ~np.isnan(a)
    out[ok] = np.clip(np.rint(a[ok]), -32000, 32000).astype(np.int16)
    return out


# typical flow: weekday x hour median over the training period only (Jan 2017 - Jun 2018); the historical-average baseline
tr = flow.loc[cfg["train_start"]:cfg["train_end"]]
typical = np.zeros((NS, 168))
for k, s in enumerate(sensors):
    col = tr[s]
    g = col.groupby([col.index.dayofweek, col.index.hour]).median()
    for (d, h), v in g.items():
        typical[k, d * 24 + h] = v
# ---------------------------------------------------------------- predictions
MODELS = {  # key -> (file, label, categorical input?)
    "lightgbm": ("model_lightgbm.joblib", "LightGBM", True),
    "xgboost": ("model_xgboost.joblib", "XGBoost", True),
    "hgb": ("model_hgb.joblib", "HistGradientBoosting", True),
    "random_forest": ("model_random_forest.joblib", "Random Forest", False),
    "decision_tree": ("model_decision_tree.joblib", "Decision Tree", False),
    "pca_lr": ("model_pca_lr.joblib", "PCA + Linear Regression", False),
}
# Row names in model_results.csv, written by 02_models.ipynb into model_hparams.json (so they never go stale)
HP = json.load(open(DATA / "model_hparams.json"))
LABEL_IN_RESULTS = {k: HP["names"][k] for k in MODELS}
BASELINE_IN_RESULTS = {"persistence": "persistence (y=lag_0)", "last_week": "same hour last week",
                       "hist_avg": "historical avg (train weekday-hour median)",
                       "normal_dev": "normal level x current deviation"}

series = {}  # name -> float array [NS][NT]
y = rows["target"].to_numpy(float)
results = pd.read_csv(DATA / "model_results.csv")
check_ok = True


def scatter(values):
    a = np.full((NS, NT), np.nan)
    a[rows["s"].to_numpy(), rows["t"].to_numpy()] = values
    return a


def reported(label, set_name):
    r = results[(results["model"] == label) & (results["set"] == set_name)].iloc[0]
    return float(r["MAE"])


for key, (fname, label, categorical) in MODELS.items():
    model = joblib.load(DATA / fname)
    p = np.asarray(model.predict(features(rows, categorical)), dtype=float)
    series[key] = scatter(p)
    m_mask = ~rows["is_holdout"].to_numpy()
    mae_t = evaluate(y[m_mask], p[m_mask])["MAE"]
    mae_h = evaluate(y[~m_mask], p[~m_mask])["MAE"]
    rt, rh = reported(LABEL_IN_RESULTS[key], "test"), reported(LABEL_IN_RESULTS[key], "test_holdout_sensors")
    flag = "OK " if abs(mae_t - rt) < 0.15 and abs(mae_h - rh) < 0.15 else "BAD"
    check_ok &= flag == "OK "
    print(f"[{flag}] {label:28s} test MAE {mae_t:7.1f} (reported {rt:7.1f}) | holdout {mae_h:7.1f} (reported {rh:7.1f})")

# baselines, rebuilt from the inputs of each row
series["persistence"] = scatter(rows["lag_0"].to_numpy(float))
series["last_week"] = scatter(rows["lag_week"].to_numpy(float))
hist = typical[rows["s"].to_numpy(), (rows["dow"].to_numpy() * 24 + rows["hour"].to_numpy())]
series["hist_avg"] = scatter(hist)
series["normal_dev"] = scatter(rows["prof_x_anom"].to_numpy(float))
for key, label in BASELINE_IN_RESULTS.items():
    p = series[key][rows["s"].to_numpy(), rows["t"].to_numpy()]
    m_mask = ~rows["is_holdout"].to_numpy()
    mae_t = evaluate(y[m_mask], p[m_mask])["MAE"]
    rt = reported(label, "test")
    flag = "OK " if abs(mae_t - rt) < 0.15 else "BAD"
    check_ok &= flag == "OK "
    print(f"[{flag}] {label:42s} test MAE {mae_t:7.1f} (reported {rt:7.1f})")

if not check_ok:
    sys.exit("Reproduced metrics do not match model_results.csv - refusing to write data.")

# ---------------------------------------------------------------- per-sensor metrics (test period)
sensor_metrics = {}
for key in list(MODELS) + list(BASELINE_IN_RESULTS):
    a = series[key]
    mae = []
    for k in range(NS):
        m = ~np.isnan(a[k]) & ~np.isnan(actual[k])
        mae.append(round(float(np.abs(a[k][m] - actual[k][m]).mean()), 1) if m.any() else None)
    sensor_metrics[key] = mae

# ---------------------------------------------------------------- holidays (from the is_holiday column)
NAMES = {"2019-01-01": "New Year's Day", "2019-01-21": "MLK Day", "2019-02-18": "Presidents' Day", "2019-05-27": "Memorial Day",
         "2019-07-04": "Independence Day", "2019-09-02": "Labor Day", "2019-10-14": "Columbus Day", "2019-11-11": "Veterans Day",
         "2019-11-28": "Thanksgiving", "2019-12-25": "Christmas"}
hrows = rows[rows["is_holiday"] == 1].assign(day=pd.to_datetime(rows["target_time"]).dt.strftime("%Y-%m-%d"))
hol_type = hrows.groupby("day")["holiday_type"].agg(lambda x: int(x.mode().iloc[0]))   # 1 major, 2 long-weekend Monday, 3 minor
assert set(hol_type.index) == set(NAMES), f"holidays in the data differ from the name list: {sorted(set(hol_type.index) ^ set(NAMES))}"
holidays = [{"date": d, "name": NAMES[d], "type": int(hol_type[d]),
             "hour": int((pd.Timestamp(d) - T0) / pd.Timedelta("1h"))} for d in sorted(hol_type.index)]

# ---------------------------------------------------------------- write
(OUT / "actual.bin").write_bytes(to_i16(actual).tobytes())
(OUT / "typical.bin").write_bytes(to_i16(typical).tobytes())
for key in series:
    (OUT / f"pred_{key}.bin").write_bytes(to_i16(series[key]).tobytes())

headline = results[results["set"].isin(["test", "test_holdout_sensors", "val"])].copy()
manifest = {
    "t0": T0.strftime("%Y-%m-%dT%H:%M"),
    "nHours": NT,
    "testOffset": TEST_OFF,
    "nTest": NTEST,
    "missing": MISSING,
    "features": FEATS,
    "featureGroups": cfg["feature_groups"],
    "models": [{"key": k, "label": v[1], "resultName": LABEL_IN_RESULTS[k]} for k, v in MODELS.items()],
    "baselines": [{"key": "persistence", "label": "Persistence (next = now)", "resultName": BASELINE_IN_RESULTS["persistence"]},
                  {"key": "last_week", "label": "Same hour last week", "resultName": BASELINE_IN_RESULTS["last_week"]},
                  {"key": "hist_avg", "label": "Historical average", "resultName": BASELINE_IN_RESULTS["hist_avg"]},
                  {"key": "normal_dev", "label": "Usual level x current deviation", "resultName": BASELINE_IN_RESULTS["normal_dev"]}],
    "sensors": [{"id": s, "lat": round(float(meta.loc[s, "lat"]), 6), "lng": round(float(meta.loc[s, "lng"]), 6),
                 "fwy": str(meta.loc[s, "fwy"]), "dir": str(meta.loc[s, "dir"]),
                 "lanes": int(meta.loc[s, "lanes"]), "holdout": bool(meta.loc[s, "holdout"])} for s in sensors],
    "sensorMae": sensor_metrics,
    "holidays": holidays,
    "results": json.loads(headline.to_json(orient="records")),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
total = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
print(f"wrote {len(list(OUT.iterdir()))} files, {total:.1f} MB -> {OUT}")
