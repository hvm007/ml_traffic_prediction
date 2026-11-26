# Project Notes – everything collected so far (for report, UI and viva)

All numbers below were computed or verified on the current preprocessed files.

---

## 1. Task definition
- Predict hourly traffic flow (vehicles/hour) **1 hour ahead**, per sensor.
- One **global model** for 100 sensors; 20 **holdout sensors** test unseen locations.
- Each row: features known at hour `time` → target = flow in the hour starting at `target_time = time + 1h`.
- Hourly flow = mean of the twelve 5-min counts × 12 (= their sum). (config.json text says "mean"; it is mean × 12.)

## 2. Dataset and source
- Original source: Caltrans PeMS, District 11 (San Diego). Packaged as LargeST (Liu et al., NeurIPS 2023 Datasets & Benchmarks). Kaggle: liuxu77/largest.
- Raw: 716 sensors, 5-min vehicle counts, 1 Jan – 31 Dec 2019: 105,120 timestamps, none missing or duplicated.
- Hourly: 8,760 hours; 2.31% of sensor-hours missing (all 716 sensors, after cleaning).
- Metadata: location (Lat/Lng), freeway, direction, lanes. Road-network matrix `sd_rn_adj.npy`: 716×716, 18,035 non-zero weights (0.01–1, higher = closer along the road).

## 3. Cleaning (5-min data; flagged readings set to missing)
| Rule | Threshold |
|---|---|
| Negative | < 0 |
| Over capacity | > 250 veh per lane per 5 min (3,000 veh/h/lane) |
| Stuck detector | same non-zero value ≥ 12 readings (1 h) |
| Dead detector | zero for ≥ 12 readings (1 h) |
| Partial-outage day | daily volume < 30% of the sensor's usual for that weekday (training data), adjusted for the network's level that day (so real holidays are not flagged) |
- 100,308 readings flagged (98,299 not already missing).
- An hour is kept only if ≥ 9 of its 12 readings are valid.
- Effect on the 120 used sensors: missing 0.014% → 0.068%; 567 sensor-hours removed (≈ 0.05%), incl. 16 daytime zeros and 1 stuck value.
- Max flow 2,382 veh/h/lane before AND after cleaning; no hour above 2,400 ever → high values are real, no cap applied.
- Rules are applied retrospectively (they use later readings of the same day) → see limitations.

## 4. Sensor selection (uses training months Jan–Aug only)
- Eligible if: ≤ 5% hourly values missing after cleaning (Jan–Aug) AND flow per lane ≥ 25% of same-direction road neighbours.
- 685 eligible, 31 excluded. Reasons: too much missing data (most), under-counting (4 sensors, ratio 0.08–0.22; next lowest sensor 0.34), many flagged readings (e.g. 1108333: 0.016% raw missing → 36.6% after cleaning).
- 100 modelling sensors: allocated to the 26 freeway-directions in proportion to their share of eligible sensors, random within each (seed 42).
- 20 holdout sensors: same method from remaining eligible sensors, excluding any within 100 m of a modelling sensor on the same freeway-direction (19 excluded for this). Holdout sensors are never used as neighbours.
- Used sensors are very complete: modelling sensors max 0.9% missing hours.

## 5. Gap filling (inputs only, past data only)
1. Gaps ≤ 3 h: forward-fill.
2. Longer gaps: sensor's median for the same weekday and hour over previous weeks only.
3. Last resort forward-fill: used 0 times for the 120 sensors.
- Targets are never filled; rows with a missing target are dropped.
- Imputed lag_0 in only 0.035% of training rows. Flags: `lag0_imputed`, `imputed_share_day`.

## 6. Features (31, in 7 groups)
| Group | Features |
|---|---|
| Recent lags | lag_0, lag_1, lag_2, lag_3, diff_1 (= lag_0 − lag_1) |
| Seasonal lags | lag_day (target_time − 24 h), lag_week (target_time − 168 h) |
| Rolling | roll_mean_3, roll_std_3, roll_mean_24, roll_std_24, roll_max_24 (windows end at `time`, std ddof=1) |
| Calendar | hour, dow, is_weekend, is_holiday, hour_sin/cos, dow_sin/cos |
| Spatial | nbr_0, nbr_1, nbr_diff_0, has_road_nbrs |
| Static | Lanes, Lat, Lng, fwy_code, dir_code (categorical: fwy_code, dir_code) |
| Quality | lag0_imputed, imputed_share_day |
- `month` removed: train has months 1–8 only, test is Nov–Dec; trees cannot extrapolate. (Column still in files; not in `config["features"]`.)
- nbr_0 = road-network-weighted average of eligible, non-holdout neighbours' hourly flow at hour t (any road/direction, median ≈ 20 neighbours); weights re-normalised over neighbours with data; neighbour gaps ≤ 3 h forward-filled; if no neighbour has data, own value is used (rare). nbr_1 = same one hour earlier. nbr_diff_0 = nbr_0 − lag_0.
- Sensor 1121724 (I5-N, far north, no road links): fallback = simple mean of the 3 nearest eligible I5-N sensors (1121731 at 4.1 km, 1121715 at 4.5 km, 1121737 at 5.8 km); has_road_nbrs = 0.
- is_holiday = US federal holiday calendar (verified exact match).
- Correlations (training): lag_0 vs target 0.945; nbr_0 vs target 0.821; nbr_1 vs target 0.712; nbr_diff_0 vs target −0.436; nbr_0 vs lag_0 0.866.

## 7. Split design
| Set | target_time | Hours | Rows | Rows dropped (missing target) |
|---|---|---|---|---|
| Train | 8 Jan – 31 Aug | 5,663 | 566,104 | 196 |
| Validation | Sep – Oct | 1,464 | 146,315 | 85 |
| Test | Nov – Dec | 1,464 | 146,347 | 53 |
| Holdout (20 sensors) | full year | 8,591 | 171,563 (train 113,214 / val 29,214 / test 29,135) | 257 |
- First week dropped: lag_week needs 168 h of history → first target 8 Jan 00:00. Hence 0% NaN in feature tables.
- Split by target_time → no target hour appears in two sets.
- Train hours 5,663 = 236 days × 24 − 1 (DST hour 10 Mar 02:00 does not exist).

## 8. Leakage prevention – verified (all 566,104 training rows)
| Check | Result |
|---|---|
| target = real (clean) flow at target_time, never imputed | 100% |
| lag_0, lag_1–3, diff_1 rebuilt from flow; windows end at `time` | 100% |
| lag_day / lag_week = flow at target_time − 24 h / − 168 h (still past) | 100% |
| rolling mean/std/max rebuilt (std ddof=1; ddof=0 matches ~0%) | 100% |
| nbr_0 / nbr_1 rebuilt from sd_rn_adj.npy with the documented rule | 100% |
| nbr_diff_0 = nbr_0 − lag_0 | 100% |
| duplicate (time, sensor) rows; missing/duplicate timestamps | none |
- Sensor selection and cleaning thresholds use training months only. Historical-average baseline uses 1 Jan – 31 Aug only.

## 9. EDA findings
### Temporal (100 modelling sensors)
- Weekday morning peak 07:00 (4,608 veh/h); afternoon plateau 14:00–17:00 (peak 4,927 at 14:00).
- Weekend: one midday peak at 13:00 (4,246); weekend daily total = 83% of a weekday.
- Quietest hour: 02:00 (431 veh/h). Weekend nights 00:00–02:00 busier than weekday nights.
- Friday: highest afternoon (~5,150 at 14:00). Saturday busier than Sunday.
- Weekday mornings very regular (narrow day-to-day band); afternoons and weekends vary more.
- Average daily volume per sensor: weekday 75,594 · weekend 62,337 · holiday 56,540.
- Weekday volume by month: highest June (77,958), lowest December (72,017) and January (72,793).

### Holidays (% of an average weekday)
| Holiday | % | Set |
|---|---|---|
| Christmas, 25 Dec | 54% | test |
| Thanksgiving, 28 Nov | 57% | test |
| New Year, 1 Jan | 61% | not in feature tables |
| 4 July | 71% | train |
| Memorial Day, 27 May | 72% | train |
| Labor Day, 2 Sep | 72% | val |
| Presidents' Day, 18 Feb | 86% | train |
| MLK Day, 21 Jan | 88% | train |
| Veterans Day, 11 Nov | 89% | test |
| Columbus Day, 14 Oct | 96% | val |
- Deepest training holiday ≈ 71% → Thanksgiving/Christmas are much deeper than anything seen in training. Days around holidays (day after Thanksgiving, Christmas week) also drop but are not flagged.

### Spatial
- Mean flow per sensor 610 – 5,891 veh/h (≈ 10×), median 2,991; per lane 228 – 1,064 (≈ 5×); lanes 2 – 8.
- Busiest: 1115838 (I15-S, 6 lanes, 5,891), 1123002 (I15-N, 7 lanes, 5,269), 1115608 (I8-W, 6 lanes, 5,104).
- Quietest: 1126526 (I905-W, 2 lanes, 610), 1125913 (I805-N, 2 lanes, 767), 1113218 (SR125-S, 4 lanes, 977).
- 49 sensors peak AM, 51 PM. By direction (AM/PM): N 20/15, W 13/7, S 11/19, E 5/10 → commuting in opposite directions.
- Holdout sensors spread over the whole network.

### Missing data
- DST hour 10 Mar 02:00 missing for all 716 sensors (hour does not exist in local time).
- 31 Dec 02:00–04:00: ~40 sensors missing together (network outage).
- All 716 sensors: ~1.8% missing until August, ~3.3% from September. 120 used sensors: near 0% throughout.

## 10. Baselines (MAE / RMSE / MAPE%, veh/h)
| Set | Persistence (lag_0) | Same hour last week | Historical avg (weekday × hour median, 1 Jan–31 Aug) |
|---|---|---|---|
| Validation | 489.4 / 717.0 / 23.8 | 193.6 / 421.0 / 8.5 | 188.0 / 370.5 / 8.4 |
| Test | 452.6 / 666.4 / 23.5 | 339.9 / 692.1 / 16.1 | 318.0 / 626.6 / 15.8 |
| Holdout test | 429.6 / 653.7 / 24.1 | 356.8 / 717.5 / 19.1 | 371.7 / 723.3 / 22.3 |
- Test is much harder than validation (holidays): historical-avg MAE 188 → 318.
- On test, "last week" has better MAE but worse RMSE than persistence: a few huge holiday errors dominate RMSE → why we report several metrics.
- MAPE only where true flow > 100 veh/h (avoids dividing by tiny night values).
- Independently recomputed (baselines_recomputed.csv): exact match. evaluation.py reproduces persistence exactly.

## 11. Figures
- Ours (`figures/eda_*`): 1 profile by weekday · 2 weekday vs weekend with spread · 3 sensor map · 4 flow by freeway · 5 profile-shape heatmap · 6 missing over time · 7 missing per sensor · 8 flow per lane distribution · 9 daily volume & holidays.
- Preprocessing (`figures/01_…` – `11_…`): sensors & distribution, missingness, missing by sensor-month, fault examples, daily profile, dow×hour heatmap, year overview, direction profiles, sensor variation, autocorrelation & spatial correlation, sensor selection, feature–target correlation.
- TODO: choose one set per topic for the report (avoid duplicates).

## 12. For the UI (what is available)
- Sensor list: `config.json` (model_sensors, holdout_sensors).
- Sensor info (Fwy, Direction, Lanes, Lat, Lng): columns in the feature tables (no raw file needed).
- Recent traffic trend: `flow_hourly_clean.parquet` (real values) or `flow_hourly_filled.parquet`.
- Inputs for a prediction: the row for (sensor, time) in the feature tables (test period Nov–Dec is the natural demo range).
- Model: saved trained model (see MODELS_GUIDE.md, joblib), applied to `config["features"]`.
- Useful extras: baseline predictions alongside, holiday flag, map of sensors, error per sensor.

## 13. Limitations
- No weather or incident data.
- is_holiday treats all holidays equally; Thanksgiving/Christmas (test) much stronger than training holidays; days around holidays not flagged.
- Cleaning is retrospective → inputs cleaner than in real-time use; a deployed system would need online fault detection.
- One year of data: only one example of each holiday and season.
- Only 1-hour horizon.

## 14. Viva preparation
- Why split by target_time? So no predicted hour appears in two sets; tested on the future only.
- Why drop the first week? lag_week needs 7 days of history.
- Why remove month? Train has 1–8, test 11–12; trees cannot extrapolate.
- EDA uses the whole year – leakage? No: EDA only describes; no feature, threshold or parameter was fitted on val/test.
- Why is lag_day relative to target_time? "Same hour yesterday" of the hour being predicted; still in the past.
- Why ddof=1? Sample standard deviation (pandas default); verified.
- Why MAPE only above 100 veh/h? Small night values would explode the percentage.
- Why are targets never filled? We must evaluate on real measurements only.
- Why holdout sensors not used as neighbours? Otherwise their data would enter training inputs.

## 15. Change log of preprocessed files
- v2: `month` removed (32 → 31 features); gap filling adjusted (244 imputed values changed, no real readings); holdout sensors removed as neighbours (nbr features changed for 54 sensors, correlation with v1 0.999); time_convention added to config. Target, clean flow, sensors and split dates unchanged.

## 16. Environment
Python 3.14 · pandas 3.1.1 · pyarrow 26.0.1 · numpy 2.5.5 · matplotlib 3.11.2 (model libraries: see MODELS_GUIDE.md)

---

## 17. Model Benchmarking Results (from `model_results.csv`, `02_models.ipynb`)
| Model | Val MAE / RMSE / MAPE% | Test MAE / RMSE / MAPE% | Holdout Test MAE / RMSE / MAPE% | Train Time (s) |
|---|---|---|---|---|
| PCA + LinearRegression (95% var) | 253.8 / 385.8 / 13.4 | 256.1 / 389.1 / 14.5 | 256.2 / 391.0 / 16.3 | 0.7 |
| Decision Tree (depth=16) | 156.4 / 269.5 / 6.8 | 204.6 / 350.5 / 9.7 | 218.3 / 374.8 / 12.1 | 10.9 |
| Random Forest | 123.4 / 218.4 / 5.3 | 156.9 / 265.8 / 7.4 | 173.8 / 292.8 / 9.6 | 110.1 |
| HistGradientBoosting (sklearn) | 129.9 / 218.1 / 5.8 | 160.7 / 263.9 / 7.7 | 171.5 / 282.7 / 9.6 | 29.5 |
| LightGBM | 118.6 / 203.8 / 5.2 | 145.1 / 245.6 / 6.7 | **163.6 / 277.3 / 8.9** | 30.2 |
| **XGBoost** | **117.0 / 203.5 / 5.0** | **143.0 / 245.6 / 6.5** | 166.5 / 284.6 / 8.9 | 47.9 |

- **XGBoost** and **LightGBM** cut Test MAE by ~55% vs the best baseline (Historical Avg MAE 318.0 -> 143.0 / 145.1).
- **LightGBM** generalises slightly better to unseen holdout sensors (163.6 vs 166.5 MAE).

## 18. Section 3.3 Analyses (A–F, `preprocessed_outputs/analysis_and_visualization/03_analyses.ipynb`)
- **A. Feature Analysis & Ablation (`analysis_A_ablation.csv`, `figures/analysis_A_ablation.png`):**
  - Leave-one-group-out on LightGBM (Full Test MAE 150.0, Holdout Test MAE 166.0):
  - Removing **calendar** hurts Test most (+14.7 MAE -> 164.7), followed by **recent_lags** (+7.1 -> 157.1) and **static** (+5.3 -> 155.3).
  - On **holdout sensors**, **recent_lags** hurts most (+17.2 -> 183.2), then **calendar** (+16.0 -> 182.0) and **seasonal_lags** (+10.9 -> 176.9).
  - Removing `seasonal_lags` slightly lowered Test MAE (150.0 -> 146.2) because `lag_week` carries Thanksgiving/Christmas anomalies into the next week, though it hurt Val (121.9 -> 132.2) and Holdout (166.0 -> 176.9).
  - Full 31-feature LightGBM (145.1 Test MAE) vastly outperforms linear PCA (95% var, 256.1 MAE), showing non-linear interactions matter.
- **B. Traffic Pattern & Prediction Visualization (`figures/analysis_B_actual_vs_pred.png`, `figures/analysis_B_profiles.png`):**
  - Actual vs predicted plots for AM-peak and PM-peak sensors across Normal Week vs Thanksgiving Week (Nov 18 – Dec 1) and Weekday vs Weekend hourly profiles.
  - XGBoost/LightGBM track sharp morning/afternoon peaks closely; Decision Tree is noisier and PCA+LR under-predicts peaks.
- **C. Model Efficiency (`analysis_C_efficiency.csv`, `figures/analysis_C_efficiency.png`):**
  - PCA+LR: 0.7s train, 0.132s batch (146k rows), 5.80 ms/row, 0.01 MB.
  - Decision Tree: 10.9s train, 0.055s batch, 1.00 ms/row, 1.05 MB.
  - HistGradientBoosting: 29.5s train, 3.456s batch, 65.90 ms/row, 3.60 MB.
  - LightGBM: 30.2s train, 15.493s batch, 8.98 ms/row, 15.74 MB.
  - XGBoost: 47.9s train, 4.601s batch, 11.27 ms/row, 42.77 MB.
  - Random Forest: 110.1s train, >100 MB (exceeded GitHub file limit). LightGBM/XGBoost dominate RF on both accuracy and size; LightGBM (15.7 MB, 9 ms/row) is ideal for real-time UI.
- **D. Robustness & Sensitivity (`analysis_D_robustness.csv`, `figures/analysis_D_robustness.png`):**
  - **Sensor noise (5% / 10% / 20% Gaussian on lags/rolling):** XGBoost degrades smoothly (143.0 -> 163.7 -> 210.1 -> 326.2 MAE); PCA+LR degrades severely (256.1 -> 623.4 MAE at 20%).
  - **Sensor dropout (10% / 25% / 50% `lag_0` & `nbr_0` fallback to `lag_1`):** XGBoost MAE rises to 167.5 / 202.6 / 264.5.
  - **Reduced training history (25% / 50% / 75% / 100%):** LightGBM Test MAE improves from 166.1 (25%) -> 158.9 (50%) -> 158.3 (75%) -> 149.7 (100%).
- **E. Error Analysis (`analysis_E_error_breakdown.csv`, `analysis_E_sensor_errors.csv`, `figures/analysis_E_error_analysis.png`):**
  - **Time of day (XGBoost Test MAE):** PM Peak 14–18 (211.0) > AM Peak 06–09 (188.5) > Midday 10–13 (151.3) > Off-Peak/Night 19–05 (92.6, though MAPE 7.9% due to low night flow).
  - **Day type (XGBoost Test MAE / MAPE%):** Holiday (188.9 / 13.1%) > Weekday (155.2 / 6.4%) > Weekend (108.4 / 5.6%).
  - **Worst sensors (XGBoost MAE):** `1123114` (I15-N, 432.7), `1116105` (SR163-S, 329.7).
- **F. Interpretability & Explainability (`analysis_F_importance.csv`, `figures/analysis_F_interpretability.png`):**
  - **Top Mean |TreeSHAP| (LightGBM, veh/h):** `lag_week` (935.7), `lag_0` (662.8), `lag_day` (115.5), `diff_1` (110.2), `hour` (67.7), `hour_cos` (67.4), `roll_mean_24` (55.5), `dow` (35.8), `nbr_0` (31.3), `nbr_1` (29.0).
  - **Top Permutation Importance (MAE increase):** `lag_0` (+1200.4), `lag_week` (+202.1), `lag_day` (+101.0), `diff_1` (+88.6), `hour` (+65.1).
  - Physically plausible: next-hour flow is governed by current flow (`lag_0`), weekly/daily periodicity, current ramp (`diff_1`), time of day, and upstream/downstream neighbours (`nbr_0`, `nbr_1`).
