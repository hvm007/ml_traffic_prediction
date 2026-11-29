# Traffic Flow Prediction – San Diego (2019)

Goal: predict **traffic flow for the next hour** at freeway sensors in San Diego, using only data
that would be available at the time of the prediction.

## Dataset
- **Original source:** Caltrans Performance Measurement System (PeMS), District 11 (San Diego).
- **Packaged as:** LargeST (Liu et al., NeurIPS 2023 Datasets & Benchmarks), available on Kaggle: `liuxu77/largest`.
- **What it contains:** 716 road sensors, vehicle counts every 5 minutes, for the year 2019,
  plus sensor information (location, freeway, direction, lanes) and a road-network map of which sensors are connected.
- **What we use:** hourly traffic flow in **vehicles per hour**.

## Progress so far

### 1. Data cleaning ✅
- Faulty readings removed: negative values, values above lane capacity, detectors stuck on one value, detectors reporting zero, and days where a sensor clearly failed.
- 5-minute counts converted to hourly flow. An hour is kept only if at least 9 of its 12 readings are valid.
- Sensors with too much missing data or clearly wrong counts were excluded (31 of 716). This was decided using training months only.

### 2. Sensor selection ✅
- **100 sensors** for training and testing the models, spread across all freeways and directions.
- **20 holdout sensors** at other locations, never used in training, to test how well the model works at new places.

### 3. Features ✅
For every sensor and hour, 31 input features, all built only from **past** data:
- recent traffic (last few hours), same hour yesterday and last week
- rolling averages and variability over the last 3 and 24 hours
- calendar: hour, weekday, weekend, public holiday
- traffic at neighbouring sensors on the road network
- sensor information: lanes, location, freeway, direction
- flags showing where missing inputs were filled in

### 4. Train / validation / test split ✅
Split by time, so the model is always tested on the future:

| Set | Months | Rows |
|---|---|---|
| Training | Jan – Aug | 566,104 |
| Validation | Sep – Oct | 146,315 |
| Test | Nov – Dec | 146,347 |

### 5. Exploratory data analysis ✅
Main findings:
- Weekdays have a morning peak at 07:00 and a long afternoon peak from 14:00 to 17:00. Weekends have one midday peak and about 83% of weekday traffic.
- Busyness varies about 10× between sensors. Half of the sensors are busiest in the morning, half in the afternoon (commuting in opposite directions).
- The used sensors are very complete: cleaning removed only 0.05% of their hours.
- Holidays differ a lot. Thanksgiving and Christmas (both in the test period) have only 54–57% of normal weekday traffic, much lower than any holiday in the training data. This makes the test period harder.

### 6. Baselines ✅
Simple prediction rules that every model must beat (test set, vehicles/hour):

| Baseline | MAE | RMSE | MAPE % |
|---|---|---|---|
| Next hour = this hour | 452.6 | 666.4 | 23.5 |
| Same hour last week | 339.9 | 692.1 | 16.1 |
| Typical value for this weekday and hour | 318.0 | 626.6 | 15.8 |

### 7. Checks ✅
- Every feature was rebuilt independently from the data and matched 100%. No feature uses future information.
- No missing or duplicate timestamps, and no duplicate rows.
- Baselines were recomputed independently and match exactly.
- A shared scoring file (`evaluation.py`) makes sure all models are measured the same way.

## Next steps
- [x] Train and compare models (`02_models.ipynb`, `model_results.csv`), all tuned on validation only.
  Test MAE: LightGBM 142.9, HGB 143.4, XGBoost 143.4 (tied), Random Forest 158.6 (shipped, 85 MB; val-best 157.7 at 134 MB),
  Decision Tree 204.6, PCA + Linear Regression 253.1. Best baseline 318.0 → **−55%**, better on 100/100 test and 20/20 unseen sensors.
  Consistency: day-level bootstrap CIs, per-sensor win rates, seed spread (see `PROJECT_NOTES.md` §17).
- [x] Analyses A–F (`preprocessed_outputs/analysis_and_visualization/03_analyses.ipynb`), with written interpretations.
- [x] README and pinned `requirements.txt`.
- [x] Build a user interface to view predictions (Het) — `ui/` (SD Flow map explorer); see `ui/README.md`.
- [x] Final PDF report: `report/Traffic_Prediction_Report.pdf` (source `report/report.html`).

## Files
| File / folder | What it is |
|---|---|
| `traffic_eda_preprocessing_sd.ipynb` | Cleaning, sensor selection and feature creation |
| `preprocessed_outputs/01_eda.ipynb` | Data exploration and checks |
| `preprocessed_outputs/02_models.ipynb` | Model training, tuning & benchmarking |
| `preprocessed_outputs/model_results.csv` | Consolidated model + baseline metrics |
| `preprocessed_outputs/model_*.joblib` | The six trained models (LightGBM is the one for the UI) |
| `preprocessed_outputs/model_tuning_log.csv`, `model_hparams.json` | Every configuration tried; the selected settings |
| `preprocessed_outputs/model_bootstrap_ci.csv`, `model_sensor_win_rates.csv`, `model_seed_consistency.csv` | Consistency checks |
| `preprocessed_outputs/analysis_and_visualization/` | All 6 Section 3.3 analyses (`03_analyses.ipynb`, CSVs, and `figures/`) |
| `preprocessed_outputs/features_*.parquet` | Model-ready data: training, validation, test and holdout sensors |
| `preprocessed_outputs/flow_hourly_clean.parquet` | Hourly flow, real readings only |
| `preprocessed_outputs/flow_hourly_filled.parquet` | Hourly flow with gaps filled |
| `preprocessed_outputs/config.json` | Settings: split dates, feature list, sensor lists |
| `preprocessed_outputs/evaluation.py` | Shared scoring (MAE, RMSE, MAPE), official baseline, day-level bootstrap |
| `preprocessed_outputs/baselines.csv` | Baseline results |
| `preprocessed_outputs/sensor_quality.csv` | Quality check per sensor and why some were excluded |
| `preprocessed_outputs/figures/` | All EDA figures |

**Raw data** is not included because of its size. Download it from Kaggle (`liuxu77/largest`, San Diego 2019).