# Traffic Flow Prediction — San Diego freeways

**PID 4: Traffic Prediction** · Team **TrafficIN**: Het Chavadia, Harshvardhan Mishra, Rudra Patel, Abhigjna Goru, Tanisha Deepak Balani

Report: [`report/PID4_TrafficIN.pdf`](report/PID4_TrafficIN.pdf)

Predict the **traffic flow in the next hour** (vehicles/hour) at freeway sensors in San Diego, using only
information that is available at the time of the prediction: the sensor's own recent readings, readings
from neighbouring sensors on the road network, calendar information and fixed sensor properties.

One global model is trained for 100 sensors; 20 further sensors are never used in training and test how
well the model works at new locations. The project follows the course brief:
EDA and preprocessing, benchmarking of PCA, Decision Tree, Random Forest and three boosting variants,
six additional analyses (A–F) and a user interface.

## Results

Test period Nov–Dec 2019 (100 sensors) and 20 sensors never seen in training. MAE in vehicles/hour; all models tuned on
validation (Sep–Oct) only. Full table, tuning log and confidence intervals: `preprocessed_outputs/model_results.csv`,
`model_tuning_log.csv`, `model_bootstrap_ci.csv`.

| Model | Test MAE | Test RMSE | Test MAPE % | Unseen-sensor MAE |
|---|---|---|---|---|
| **LightGBM** | **142.9** | **245.8** | **6.4** | 164.8 |
| HistGradientBoosting | 143.4 | 246.0 | 6.5 | **164.7** |
| XGBoost | 143.4 | 246.7 | 6.5 | 170.5 |
| Random Forest (shipped, 85 MB) | 158.6 | 266.9 | 7.5 | 175.0 |
| Decision Tree | 204.6 | 350.5 | 9.7 | 218.3 |
| PCA + Linear Regression | 253.1 | 388.4 | 14.7 | 255.5 |
| Best baseline: historical average for that weekday and hour | 318.0 | 626.6 | 15.8 | 371.7 |

- Boosting cuts the error of the best baseline by **55%** and beats it on every one of the 100 test sensors and 20 unseen sensors.
- The three boosting variants are statistically tied on test (day-level bootstrap); XGBoost is worse on unseen sensors.
- Largest remaining errors: hours where flow changes suddenly (top 10% of changes, MAE 287), the afternoon peak (211) and holidays (187);
  Thanksgiving and Christmas are much deeper than any holiday in the training months. Details: sections 8–9 of the report.


## Dataset

| | |
|---|---|
| Original source | **Caltrans Performance Measurement System (PeMS)**, District 11 (San Diego), loop detectors on freeway mainlines |
| Packaged as | **LargeST** benchmark — Liu et al., *LargeST: A Benchmark Dataset for Large-Scale Traffic Forecasting*, NeurIPS 2023 Datasets & Benchmarks |
| Download | Kaggle dataset [`liuxu77/largest`](https://www.kaggle.com/datasets/liuxu77/largest), San Diego 2019 extract |
| Files used | `sd_2019_5min.parquet` (vehicle counts every 5 min), `sd_meta.csv` (location, freeway, direction, lanes), `sd_rn_adj.npy` (road-network adjacency) |
| Coverage | 716 sensors, 1 Jan – 31 Dec 2019, 105,120 five-minute timestamps |

The raw files are not in this repository (size). The model-ready files built from them **are** included in
`preprocessed_outputs/`, so steps 3–4 below and the UI run without downloading anything. Steps 1–2 need the raw
files in a `data/` folder at the repository root.

## Setup

```bash
git clone --depth 1 https://github.com/hvm007/ml_traffic_prediction.git   # --depth 1: latest version only, much smaller download
cd ml_traffic_prediction
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use **Python 3.13** and the pinned versions in `requirements.txt`: the saved `model_*.joblib` files were written
with exactly these scikit-learn, LightGBM and XGBoost versions and may not load with others.

## Reproduce the experiments

Run the notebooks in this order (each one reads the outputs of the previous one):

| Step | Notebook | Run from | What it does |
|---|---|---|---|
| 1 (optional) | `traffic_eda_preprocessing_sd.ipynb` | repo root | Cleaning, sensor selection, gap filling, features, chronological split, baselines. Needs the raw files: put them in `./data/` (or set `DATA_DIR`). Writes to `outputs/`; copy its contents to `preprocessed_outputs/`. |
| 2 | `preprocessed_outputs/01_eda.ipynb` | `preprocessed_outputs/` | Exploratory analysis and leakage / consistency checks on the preprocessed files. Also reads `sd_2019_5min.parquet` and `sd_meta.csv` from `./data/`. |
| 3 | `preprocessed_outputs/02_models.ipynb` | `preprocessed_outputs/` | Tunes and benchmarks all models on validation, scores test and holdout sensors once, bootstrap CIs, saves `model_*.joblib` |
| 4 | `preprocessed_outputs/analysis_and_visualization/03_analyses.ipynb` | its own folder | Analyses A–F with figures |

On a 2-core machine step 3 takes about 65 minutes and step 4 about 50 minutes; a normal laptop is several times faster.


From the command line (steps 3 and 4 need no raw data):

```bash
cd preprocessed_outputs
jupyter nbconvert --to notebook --execute --inplace 02_models.ipynb
cd analysis_and_visualization
jupyter nbconvert --to notebook --execute --inplace 03_analyses.ipynb
```

Steps 3 and 4 also have a quick test mode on a small sample (`SMOKE=1` environment variable); its outputs go to a
temporary folder and are never used for reported results.

## Method in brief

- **Target:** hourly flow (veh/h) in the hour starting at `target_time = time + 1 h`, per sensor.
- **Features (31, all from the past):** recent lags and change, same hour yesterday and last week, rolling mean/std/max
  over 3 h and 24 h, calendar (hour, weekday, weekend, US federal holiday), road-network-weighted neighbour flow,
  static sensor properties, and flags for filled-in inputs. Full list and groups in `preprocessed_outputs/config.json`.
- **Cleaning:** negative, over-capacity, stuck and dead-detector readings and partial-outage days are removed;
  an hour is kept only with ≥ 9 of 12 valid readings. Input gaps are filled from the past only; targets are never filled.
- **Split (by `target_time`):** train Jan–Aug, validation Sep–Oct, test Nov–Dec; plus 20 holdout sensors that are also
  excluded as neighbours. Sensor selection and all thresholds use training months only.
- **Leakage checks:** every feature was rebuilt independently from the raw hourly flow and matched for all 566,104 training rows
  (report, section 5).
- **Evaluation:** one shared `evaluate()` (`preprocessed_outputs/evaluation.py`): MAE, RMSE, and MAPE where true flow > 100 veh/h.
  Hyperparameters are chosen on validation only; test and holdout sensors are scored once.

## Repository layout

```
requirements.txt                          pinned Python packages (needed to load the saved models)
traffic_eda_preprocessing_sd.ipynb        step 1: cleaning, features, split, baselines
preprocessed_outputs/                     data, models and results, plus the notebooks for steps 2-3
  01_eda.ipynb                            step 2: EDA and checks
  02_models.ipynb                         step 3: benchmarking
  config.json                             features, groups, split dates, sensor lists
  evaluation.py                           shared metrics, official baseline, day-level bootstrap
  features_{train,val,test,holdout_sensors}.parquet   model-ready data
  flow_hourly_clean.parquet / flow_hourly_filled.parquet   hourly flow (real values / gap-filled)
  model_*.joblib                          the six trained models (used by the analyses and the UI)
  model_results.csv                       consolidated results (val / test / holdout sensors)
  model_tuning_log.csv, model_hparams.json   every configuration tried, and the ones selected
  model_bootstrap_ci.csv, model_sensor_win_rates.csv, model_seed_consistency.csv   consistency checks
  baselines.csv                           baseline scores: persistence, same hour last week, historical average
  baselines_recomputed.csv                the same baselines recomputed independently in 01_eda (a check)
  sensor_quality.csv                      per sensor: role, flagged readings, missing %, lane check, road neighbours
  sensor_monthly_missing.csv              per sensor: missing % per month and the test for the September increase
  figures/                                01_*.png to 11_*.png from step 1, eda_*.png from step 2
  analysis_and_visualization/
    03_analyses.ipynb                     step 4: analyses A–F
    analysis_*.csv, figures/analysis_*.png
report/                                   project report: PID4_TrafficIN.pdf, LaTeX source (report.tex), figures
ui/                                       SD Flow: map-based prediction explorer (React) + live prediction server, see ui/README.md
```

## Using a trained model

```python
import json, joblib, pandas as pd
cfg = json.load(open("preprocessed_outputs/config.json"))
model = joblib.load("preprocessed_outputs/model_lightgbm.joblib")
rows = pd.read_parquet("preprocessed_outputs/features_test.parquet")
X = rows[cfg["features"]].copy()
X[cfg["cat_features"]] = X[cfg["cat_features"]].astype("category")   # HGB / LightGBM / XGBoost only
rows["predicted_flow"] = model.predict(X)
```

PCA + LR, Decision Tree and Random Forest take the same 31 columns without the `category` conversion.

## User interface

A map-based explorer for the trained models (`ui/`, React + MapLibre): scrub through the Nov–Dec 2019 test period, compare
actual and predicted flow per sensor, switch between the six models, see why a prediction was made (SHAP), and run
the model live for any sensor and hour, with a "what if" on the latest reading.

```bash
cd ui && npm install && npm run dev                # http://localhost:5173  (needs Node 18+)
.venv/bin/python ui/server/serve.py                # second terminal, from the repo root: live model server (optional)
                                                   # Windows: .venv\Scripts\python ui\server\serve.py
```

Details, shortcuts and how the data is produced: [`ui/README.md`](ui/README.md).

## Limitations

- No weather or incident data in the source dataset.
- Thanksgiving and Christmas (test period) reduce traffic far more than any holiday in the training months, so holiday
  errors are large; days around holidays are not flagged.
- Cleaning rules look at the whole day, so inputs are slightly cleaner than a real-time system would see.
- One year of data (one example of each holiday and season); 1-hour horizon only.
