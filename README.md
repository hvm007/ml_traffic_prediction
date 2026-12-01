# Traffic Flow Prediction — San Diego freeways

**PID 4: Traffic Prediction** · Team **TrafficIN**: Het Chavadia, Harshvardhan Mishra, Rudra Patel, Abhigjna Goru, Tanisha Deepak Balani

Report: [`report/PID4_TrafficIN.pdf`](report/PID4_TrafficIN.pdf) (8 pages) · with all six analyses A–F: [`report/PID4_TrafficIN_full.pdf`](report/PID4_TrafficIN_full.pdf) (10 pages)

Predict the **traffic flow in the next hour** (vehicles/hour) at freeway sensors in San Diego, using only
information that is available at the time of the prediction: the sensor's own recent readings and its usual level for that
weekday and hour, readings from neighbouring sensors on the road network, calendar information and fixed sensor properties.

Three years of data (2017–2019) are used with a chronological split: the models are trained on January 2017 – June 2018, tuned on
July – December 2018 and tested once on **all of 2019**, so every season and every holiday has been seen in training before it is tested.
One global model is trained for 100 sensors; 20 further sensors are never used in training and test how well the model works at new locations.
The project follows the course brief: EDA and preprocessing, benchmarking of PCA, Decision Tree, Random Forest and three boosting variants,
additional analyses (feature ablation, error analysis, interpretability) and a user interface.

## Results

Test = all of 2019 (100 sensors) and 20 sensors never seen in training. MAE and RMSE in vehicles/hour. All models are tuned on
validation (Jul–Dec 2018) only. Full table, tuning log and confidence intervals: `preprocessed_multiyear_outputs/model_results.csv`,
`model_tuning_log.csv`, `model_bootstrap_ci.csv`.

| Model | Test MAE | Test RMSE | Test MAPE % | Unseen-sensor MAE |
|---|---|---|---|---|
| **HistGradientBoosting** | **119.2** | **210.4** | 5.1 | **123.9** |
| LightGBM | 119.3 | 210.7 | **5.0** | 124.6 |
| XGBoost | 119.5 | 212.2 | **5.0** | 126.3 |
| Random Forest (shipped, 84 MB) | 122.7 | 217.2 | 5.2 | 124.8 |
| Decision Tree | 134.2 | 237.3 | 5.7 | 136.3 |
| Linear Regression, no PCA (reference) | 138.9 | 238.8 | 6.4 | 139.8 |
| PCA + Linear Regression | 176.0 | 297.4 | 9.2 | 178.6 |
| Best baseline: usual level × current deviation | 149.8 | 267.4 | 6.3 | 150.6 |
| Baseline: historical average for that weekday and hour | 260.4 | 491.1 | 11.4 | 267.0 |
| Baseline: same hour last week | 247.8 | 513.8 | 10.8 | 252.1 |
| Baseline: persistence (next hour = this hour) | 489.4 | 723.3 | 23.6 | 508.8 |

- The three boosting variants are practically tied on test (differences of 0.1–0.4 veh/h); XGBoost is slightly worse on unseen sensors.
  LightGBM is used in the interface (best validation score, fastest to train, native TreeSHAP).
- Boosting cuts the error of the strongest baseline by **20%** (and of the historical average by 54%); the shipped Random Forest beats the strongest baseline at all 100 test sensors and all 20 unseen sensors, LightGBM at 99 of 100 and 19 of 20.
- PCA + Linear Regression is worse than the strongest baseline, and plain linear regression without PCA is 37 veh/h better: PCA only loses information here.
- Analyses A–F (ablation, patterns, efficiency, robustness, error analysis, interpretability): `preprocessed_multiyear_outputs/analysis_and_visualization/03_analyses.ipynb` (about 40 min to run) and section 7 of the full report; `report/make_analysis_figures.py` is a quick version of E and F.

## Dataset

| | |
|---|---|
| Original source | **Caltrans Performance Measurement System (PeMS)**, District 11 (San Diego), loop detectors on freeway mainlines |
| Packaged as | **LargeST** benchmark — Liu et al., *LargeST: A Benchmark Dataset for Large-Scale Traffic Forecasting*, NeurIPS 2023 Datasets & Benchmarks |
| Download | Kaggle dataset [`liuxu77/largest`](https://www.kaggle.com/datasets/liuxu77/largest), San Diego extracts for 2017, 2018 and 2019 |
| Files used | `sd_2017_5min.parquet`, `sd_2018_5min.parquet`, `sd_2019_5min.parquet` (vehicle counts every 5 min), `sd_meta.csv` (location, freeway, direction, lanes), `sd_rn_adj.npy` (road-network adjacency) |
| Coverage | 716 sensors, 1 Jan 2017 – 31 Dec 2019, 315,360 five-minute timestamps (105,120 per year, none missing or duplicated) |

The raw files are not in this repository (size). The model-ready files built from them **are** included in
`preprocessed_multiyear_outputs/`, so steps 3–4 below and the UI run without downloading anything. Steps 1–2 need the raw
files in a `data/` folder at the repository root.

## Setup

```bash
git clone --depth 1 https://github.com/hvm007/ml_traffic_prediction.git   # --depth 1: latest version only, much smaller download
cd ml_traffic_prediction
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use **Python 3.13 or newer** and the pinned versions in `requirements.txt`: the saved `model_*.joblib` files were written
with exactly these scikit-learn, LightGBM and XGBoost versions (Python 3.14.8) and may not load with others.

## Reproduce the experiments

Run the notebooks in this order (each one reads the outputs of the previous one):

| Step | Notebook | Run from | What it does |
|---|---|---|---|
| 1 (optional) | `traffic_eda_preprocessing_multiyear.ipynb` | repo root | Cleaning, sensor selection, gap filling, features, chronological split, baselines. Needs the raw files in `./data/` (or set `DATA_DIR`). Writes to `outputs_multiyear/`; copy its contents to `preprocessed_multiyear_outputs/`. |
| 2 | `preprocessed_multiyear_outputs/01_eda.ipynb` | `preprocessed_multiyear_outputs/` | Exploratory analysis of the raw 2017–2019 data and checks of the engineered features against an independent rebuild. Needs the raw files in `../data/`. |
| 3 | `preprocessed_multiyear_outputs/02_models.ipynb` | `preprocessed_multiyear_outputs/` | Tunes and benchmarks all models on validation, scores test and holdout sensors once, bootstrap CIs, saves `model_*.joblib` |
| 4 | `report/make_analysis_figures.py` | repo root | Error analysis and SHAP importance figures and tables used in the report |

From the command line (steps 3 and 4 need no raw data):

```bash
cd preprocessed_multiyear_outputs
jupyter nbconvert --to notebook --execute --inplace 02_models.ipynb
cd ..
python report/make_analysis_figures.py
```

Step 3 also has a quick test mode on a small sample (`SMOKE=1` environment variable); its outputs go to a
temporary folder and are never used for reported results. Run times depend on the machine: step 3 took about 30 minutes of
model fitting on a 16-core PC.

## Method in brief

- **Target:** hourly flow (veh/h) in the hour starting at `target_time = time + 1 h`, per sensor.
- **Features (43, all from the past):** recent lags and change, same hour yesterday and last week, the sensor's usual flow for the
  weekday and hour (median of earlier weeks) and the current deviation from it, rolling mean/std/max over 3 h and 24 h, calendar
  (hour, weekday, month, weekend, US federal holiday with its type and the days around it), road-network-weighted neighbour flow
  and neighbour deviation, static sensor properties, and flags for filled-in inputs. Full list and groups in `preprocessed_multiyear_outputs/config.json`.
- **Cleaning:** negative, over-capacity, stuck and dead-detector readings and partial-outage days are removed;
  an hour is kept only with ≥ 9 of 12 valid readings. Input gaps are filled from the past only; targets are never filled.
- **Sensors:** 671 of 716 sensors are eligible (≤ 5% missing in the training months, plausible flow per lane); 100 are modelled
  (stratified by freeway-direction) and 20 are held out and also excluded as neighbours.
- **Split (by `target_time`):** train Jan 2017 – Jun 2018 (1,293,042 rows), validation Jul – Dec 2018 (441,454), test 2019 (863,814;
  holdout sensors 171,137). Sensor selection and all thresholds use the training period only.
- **Leakage checks:** every feature was rebuilt independently from the raw hourly flow and matched on all rows of all four tables;
  changing the data after a cut-off leaves every feature before it bit-for-bit identical; a real-time (causal) cleaning mask gives the same validation MAE (121.37 vs 121.23).
- **Evaluation:** one shared `evaluate()` (`preprocessed_multiyear_outputs/evaluation.py`): MAE, RMSE, and MAPE where true flow > 100 veh/h.
  Hyperparameters are chosen on validation only; test and holdout sensors are scored once.

## Repository layout

```
requirements.txt                          pinned Python packages (needed to load the saved models)
traffic_eda_preprocessing_multiyear.ipynb step 1: cleaning, features, split, baselines
preprocessed_multiyear_outputs/           data, models and results, plus the notebooks for steps 2-3
  01_eda.ipynb                            step 2: EDA and checks
  02_models.ipynb                         step 3: benchmarking
  config.json                             features, groups, split dates, sensor lists
  evaluation.py                           shared metrics, historical-average baseline, day-level bootstrap
  features_{train,val,test,holdout_sensors}.parquet   model-ready data
  flow_hourly_clean.parquet / flow_hourly_filled.parquet   hourly flow (real values / gap-filled)
  model_*.joblib                          the six trained models (used by the analyses and the UI)
  model_results.csv                       consolidated results (val / test / holdout sensors)
  model_tuning_log.csv, model_hparams.json   every configuration tried, and the ones selected
  model_bootstrap_ci.csv, model_sensor_win_rates.csv, model_seed_consistency.csv   consistency checks
  baselines.csv                           baseline scores: persistence, same hour last week, historical average, usual level x deviation
  feature_check_validation.csv            validation-only check of feature groups
  sensor_quality.csv, sensor_monthly_missing.csv, sd_meta.csv   per-sensor quality tables and metadata
  figures/                                01_*.png to 11_*.png from step 1, eda3y_*.png from step 2
report/                                   project report: PID4_TrafficIN.pdf, LaTeX source (report.tex), figures, make_*.py (figure scripts)
ui/                                       SD Flow: map-based prediction explorer (React) + live prediction server, see ui/README.md
```

## Using a trained model

```python
import json, joblib, pandas as pd
cfg = json.load(open("preprocessed_multiyear_outputs/config.json"))
model = joblib.load("preprocessed_multiyear_outputs/model_lightgbm.joblib")
rows = pd.read_parquet("preprocessed_multiyear_outputs/features_test.parquet")
X = rows[cfg["features"]].copy()
X[cfg["cat_features"]] = X[cfg["cat_features"]].astype("category")   # HGB / LightGBM / XGBoost only
rows["predicted_flow"] = model.predict(X)
```

PCA + LR, Decision Tree and Random Forest take the same 43 columns without the `category` conversion.

## User interface

A map-based explorer for the trained models (`ui/`, React + MapLibre): scrub through the 2019 test year, compare
actual and predicted flow per sensor, switch between the six models, compare with four baselines, see why a prediction was made (SHAP), and run
the model live for any sensor and hour, with a "what if" on the latest reading.

```bash
cd ui && npm install && npm run dev                # http://localhost:5173  (needs Node 18+)
.venv/bin/python ui/server/serve.py                # second terminal, from the repo root: live model server (optional)
                                                   # Windows: .venv\Scripts\python ui\server\serve.py
```

Details, shortcuts and how the data is produced: [`ui/README.md`](ui/README.md).

## Limitations

- No weather or incident data in the source dataset.
- Thanksgiving 2019 reduced traffic more (−42%) than in 2017 and 2018 (−31%, −32%), and the days around holidays are only partly flagged, so holiday errors remain the largest.
- Cleaning rules look at the whole day, so inputs are slightly cleaner than a real-time system would see (a causal cleaning mask changes validation MAE by only 0.14).
- Three years of data and one city; 1-hour horizon only. A few sensors go offline during 2019, so they have few test rows.
