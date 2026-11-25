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


if __name__ == "__main__":
    # Self-check: persistence on test must give MAE 452.6, RMSE 666.4, MAPE 23.5
    test = pd.read_parquet(Path(__file__).parent / "features_test.parquet")
    r = evaluate(test["target"], test["lag_0"])
    print({k: round(v, 1) for k, v in r.items()})