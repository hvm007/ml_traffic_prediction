# Guide: Training and Comparing the Models

This guide explains how to train the four required model types on the prepared data,
where to run them (your own laptop or Kaggle), and how to score them fairly.

| Model type | What we use |
|---|---|
| PCA | PCA on the features → linear regression on the components |
| Decision Tree | `sklearn` DecisionTreeRegressor |
| Random Forest | `sklearn` RandomForestRegressor |
| Boosting (≥ 2 variants) | LightGBM, XGBoost, `sklearn` HistGradientBoostingRegressor |

---

## 1. Rules for a fair comparison (important)

1. **Same data for every model:** `features_train / val / test.parquet` and the holdout file.
2. **Same features:** always `config["features"]` (31 features). The column `month` is in the files but must **not** be used.
3. **Same target:** the column `target` (flow in the next hour, vehicles/hour).
4. **Same scoring:** `evaluate()` from `evaluation.py` (MAE, RMSE, MAPE where true flow > 100).
5. **Tune on validation only.** Choose settings by validation score. Score on **test** only once, at the end.
6. **Report test + holdout sensors:** holdout = `features_holdout_sensors.parquet` rows with `split == "test"`.
7. **Fixed random seed:** `random_state=42` everywhere, so results can be reproduced.
8. **Compare with the baselines** in `baselines.csv`. A model is only useful if it beats them.

---

## 2. Where to run: local or Kaggle?

**Local (recommended).** The data is small (training ≈ 25 MB, 566k rows × 31 features).
All models run on a normal laptop. Random Forest may take a few minutes.

**Kaggle (if your laptop is slow or a library won't install).** Free, nothing to install,
and scikit-learn, LightGBM and XGBoost are already included. You need a Kaggle account.

The code in section 5 works in **both** places without changes: it detects where it is running.

---

## 3. Running locally

1. Download the repo: green **Code** button → **Download ZIP** (or `git clone` the repo).
2. Open the folder in VS Code.
3. Create an environment and install the libraries (VS Code terminal):
   ```
   uv venv
   .venv\Scripts\activate
   uv pip install pandas pyarrow numpy matplotlib scikit-learn lightgbm xgboost joblib ipykernel
   ```
   If LightGBM or XGBoost fails to install on Python 3.14, use a Python 3.12 environment
   (`uv venv --python 3.12`) or run on Kaggle.
4. Create the notebook **inside `preprocessed_outputs/`** (e.g. `02_models.ipynb`), so the data files and `evaluation.py` are in the same folder.
5. Select the environment as the notebook kernel (top right → Select Kernel → `.venv`).

---

## 4. Running on Kaggle

### 4a. Upload the data to Kaggle (once)
1. On kaggle.com: **Create → New Dataset**.
2. Drag in these files from `preprocessed_outputs/`:
   `features_train.parquet`, `features_val.parquet`, `features_test.parquet`,
   `features_holdout_sensors.parquet`, `config.json`, `evaluation.py`, `baselines.csv`.
3. Give it a title (e.g. `traffic-sd-preprocessed`), keep it **Private**, click **Create**.

### 4b. Create a notebook
1. **Create → New Notebook**.
2. Right panel → **Add Input** → **Your Datasets** → select the dataset from 4a.
3. Settings: Accelerator **None** (CPU is enough). Internet is not needed.
4. Paste the code from section 5. It finds the files automatically under `/kaggle/input/`.

### 4c. Get the results back to your device
- Everything the code saves goes to `/kaggle/working/`.
- **Download a file:** right panel → **Output** → `/kaggle/working` → click **⋮** next to the file → **Download**.
- **Permanent version:** **Save Version → Save & Run All**. When it finishes, open the version → **Output** tab → download.
- **Download the notebook:** **File → Download notebook** (`.ipynb`).
- Then upload the notebook and `model_results.csv` to the GitHub repo (`preprocessed_outputs/`).

Note: Kaggle input folders are read-only. Always save to `/kaggle/working/`.

---

## 5. Code template

### Cell 1: Find the data (works locally and on Kaggle)
```python
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd

kaggle_input = Path("/kaggle/input")
hits = list(kaggle_input.glob("**/config.json")) if kaggle_input.exists() else []
if hits:                                   # running on Kaggle
    DATA, OUT = hits[0].parent, Path("/kaggle/working")
else:                                      # running locally, notebook inside preprocessed_outputs/
    DATA, OUT = Path("."), Path(".")
sys.path.insert(0, str(DATA))              # so 'import evaluation' finds evaluation.py
from evaluation import evaluate
print("Data folder:", DATA.resolve())
```

### Cell 2: Load the data
```python
config = json.load(open(DATA / "config.json"))
FEATS, CATS = config["features"], config["cat_features"]     # 31 features, 2 categorical

train = pd.read_parquet(DATA / "features_train.parquet")
val   = pd.read_parquet(DATA / "features_val.parquet")
test  = pd.read_parquet(DATA / "features_test.parquet")
hold  = pd.read_parquet(DATA / "features_holdout_sensors.parquet")
hold_test = hold[hold["split"] == "test"]

def xy(df, categorical=False):
    """Features and target. categorical=True turns fwy_code/dir_code into 'category' type (for boosting)."""
    X = df[FEATS].copy()
    if categorical:
        X[CATS] = X[CATS].astype("category")
    return X, df["target"]

print(len(FEATS), "features | train", train.shape, "| val", val.shape, "| test", test.shape, "| holdout test", hold_test.shape)
```

### Cell 3: Helper to train and score a model
```python
results = []

def run(name, model, categorical=False, fit_kwargs=None):
    """Train on train, score on val, test and holdout-test. Records the training time."""
    Xtr, ytr = xy(train, categorical)
    t0 = time.time()
    model.fit(Xtr, ytr, **(fit_kwargs or {}))
    train_s = time.time() - t0
    for set_name, df in [("val", val), ("test", test), ("test_holdout_sensors", hold_test)]:
        X, y = xy(df, categorical)
        results.append({"model": name, "set": set_name, **evaluate(y, model.predict(X)),
                        "train_time_s": round(train_s, 1)})
    print(f"{name}: trained in {train_s:.1f}s")
    return model
```

### Cell 4: PCA + linear regression
Categorical codes are one-hot encoded and all features are scaled first, because PCA depends on the scale of the features.
```python
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

num = [f for f in FEATS if f not in CATS]
prep = ColumnTransformer([("num", StandardScaler(), num),
                          ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS)])
pca_model = run("PCA + LinearRegression",
                make_pipeline(prep, PCA(n_components=0.95, random_state=42), LinearRegression()))
print("PCA components kept:", pca_model.named_steps["pca"].n_components_)
```
`n_components=0.95` keeps enough components to explain 95% of the variance. Try other values (e.g. 5, 10, 20) and compare on validation.

### Cell 5: Decision Tree
```python
from sklearn.tree import DecisionTreeRegressor
dt = run("Decision Tree", DecisionTreeRegressor(max_depth=12, min_samples_leaf=20, random_state=42))
```
Tune `max_depth` (e.g. 6–20) on validation. Too deep = overfitting.

### Cell 6: Random Forest
```python
from sklearn.ensemble import RandomForestRegressor
rf = run("Random Forest", RandomForestRegressor(n_estimators=200, max_features=0.5, min_samples_leaf=5,
                                                n_jobs=-1, random_state=42))
```
`n_jobs=-1` uses all CPU cores. If it is slow, start with `n_estimators=100`.

### Cell 7: Boosting variants
```python
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import xgboost as xgb

Xva, yva = xy(val, categorical=True)

hgb = run("HistGradientBoosting (sklearn)",
          HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, categorical_features="from_dtype",
                                        early_stopping=True, random_state=42),
          categorical=True)

lgbm = run("LightGBM",
           lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1),
           categorical=True,
           fit_kwargs={"eval_set": [(Xva, yva)], "callbacks": [lgb.early_stopping(100, verbose=False)]})

xgbm = run("XGBoost",
           xgb.XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=8, tree_method="hist",
                            enable_categorical=True, early_stopping_rounds=100, random_state=42),
           categorical=True,
           fit_kwargs={"eval_set": [(Xva, yva)], "verbose": False})
```
Early stopping stops adding trees when the validation score stops improving.
Because validation is used for this, the **test** score is the fair final comparison.

### Cell 8: One results table with the baselines
```python
res = pd.DataFrame(results).round(1)
base = pd.read_csv(DATA / "baselines.csv").rename(columns={"baseline": "model"})
table = pd.concat([base, res], ignore_index=True)
for s in ["test", "test_holdout_sensors"]:
    print(f"\n=== {s} ===")
    print(table[table["set"] == s].sort_values("MAE").to_string(index=False))
table.to_csv(OUT / "model_results.csv", index=False)
```

### Cell 9 (optional): Save trained models for the UI
```python
import joblib
for name, m in [("lightgbm", lgbm), ("xgboost", xgbm), ("random_forest", rf)]:
    joblib.dump(m, OUT / f"model_{name}.joblib")
```
Model files can be large (Random Forest especially). **Do not upload files over 100 MB to GitHub.**
Share them via Google Drive / Kaggle instead.

---

## 6. Checklist before sharing results
- [ ] All models use `config["features"]` (31, no `month`)
- [ ] Settings chosen on **validation**, not test
- [ ] Results for **test** and **test_holdout_sensors** in one table, with the baselines
- [ ] `model_results.csv` and the notebook uploaded to the repo
- [ ] Training times kept (useful for comparing model cost)