"""
Shared evaluation for the traffic prediction project.
Every model and baseline must be scored with evaluate() so results are comparable.

Metrics (all in vehicles/hour except MAPE):
  MAE   - mean absolute error
  RMSE  - root mean squared error (penalises large misses more)
  MAPE  - mean absolute percentage error, only where true flow > 100 veh/h
          (low night-time flows would otherwise inflate it)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

_CONFIG = json.load(open(Path(__file__).parent / "config.json"))
MAPE_MIN_FLOW = _CONFIG["mape_min_flow"]          # 100 veh/h


def evaluate(y_true, y_pred, min_flow=MAPE_MIN_FLOW):
    """Return {'MAE', 'RMSE', 'MAPE_%(y>100)'} for one set of predictions."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} vs y_pred {p.shape}")
    if np.isnan(p).any():
        raise ValueError("Predictions contain NaN")
    err = p - y
    mask = y > min_flow
    return {"MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "MAPE_%(y>100)": float(np.abs(err[mask] / y[mask]).mean() * 100)}


def results_row(model_name, set_name, y_true, y_pred):
    """One row for the results table: {'model', 'set', 'MAE', 'RMSE', 'MAPE_%(y>100)'}."""
    return {"model": model_name, "set": set_name, **evaluate(y_true, y_pred)}


def historical_average_baseline(df, flow_clean, train_end=_CONFIG["train_end"]):
    """Official 'historical avg' baseline (same rule as baselines.csv).

    Prediction = the sensor's median flow for the same weekday-hour slot of target_time,
    computed on clean hourly flow from 1 Jan up to train_end only. Falls back to lag_week
    where a slot has no training data. Reproduces baselines.csv exactly (test MAE 318.0).
    """
    slot = lambda idx: idx.dayofweek * 24 + idx.hour
    tr = flow_clean[flow_clean.index <= train_end]
    profile = tr.groupby(slot(tr.index)).median().stack()
    profile.index.names = ["slot", "sensor"]
    key = pd.MultiIndex.from_arrays([slot(pd.DatetimeIndex(df["target_time"])), df["sensor"].astype(str)])
    return pd.Series(profile.reindex(key).values, index=df.index).fillna(df["lag_week"]).to_numpy()


def day_bootstrap(y_true, preds, days, ref=None, n_boot=2000, seed=42):
    """Day-level block bootstrap of MAE (whole days are resampled, so the strong
    within-day correlation of errors is kept).

    preds : dict {name: predictions}
    days  : calendar day of each row (e.g. target_time.dt.normalize())
    ref   : optional name in preds; adds the paired MAE difference (model - ref) with its
            95% CI and the share of bootstrap samples where the model is better than ref.
    """
    y = np.asarray(y_true, dtype=float)
    d = pd.factorize(np.asarray(days))[0]
    n_days = d.max() + 1
    rows_per_day = np.bincount(d, minlength=n_days)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    W = np.stack([np.bincount(r, minlength=n_days) for r in draws])        # times each day is drawn
    denom = W @ rows_per_day
    boot = {name: (W @ np.bincount(d, weights=np.abs(np.asarray(p, float) - y), minlength=n_days)) / denom
            for name, p in preds.items()}
    out = []
    for name, p in preds.items():
        row = {"model": name, "MAE": float(np.abs(np.asarray(p, float) - y).mean()),
               "MAE_ci_low": float(np.percentile(boot[name], 2.5)),
               "MAE_ci_high": float(np.percentile(boot[name], 97.5))}
        if ref is not None:
            diff = boot[name] - boot[ref]
            row.update({f"diff_vs_{ref}": row["MAE"] - float(np.abs(np.asarray(preds[ref], float) - y).mean()),
                        "diff_ci_low": float(np.percentile(diff, 2.5)),
                        "diff_ci_high": float(np.percentile(diff, 97.5)),
                        "share_better": float((diff < 0).mean())})
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    # Self-check: persistence on test must give MAE 452.6, RMSE 666.4, MAPE 23.5
    test = pd.read_parquet(Path(__file__).parent / "features_test.parquet")
    r = evaluate(test["target"], test["lag_0"])
    print({k: round(v, 1) for k, v in r.items()})