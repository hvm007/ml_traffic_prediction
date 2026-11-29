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
- Model: `model_lightgbm.joblib` (best, ties with HGB/XGBoost), applied to `config["features"]` with `fwy_code`/`dir_code` as `category` dtype. Install `requirements.txt` first or the file may not load.
- Model metadata for display: `model_hparams.json` (names, settings), `model_results.csv` (scores).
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
- Why is the shipped Random Forest not the val-best one? The val-best (unlimited depth) is 134 MB, over GitHub's 100 MB limit; the best forest under 95 MB costs only 0.9 test MAE. Both are reported.
- Why 60 trees? Val MAE has converged (124.2 at 50 trees, 124.1 at 60).
- Is LightGBM better than XGBoost / HGB? No, tied on test (paired bootstrap CIs include 0; seed spread ±0.35). XGBoost is significantly worse on unseen sensors (+5.8).
- Why are validation scores lower than test? Validation was used for early stopping (slightly optimistic), and the test months contain Thanksgiving and Christmas, much deeper holidays than anything in training.
- Why does PCA hurt? It keeps directions of high input variance, not those that predict flow; plain linear regression on all features is better (242.8 vs 253.1 test).
- Why a day-level bootstrap? Errors within a day are correlated (a holiday is bad for every hour), so resampling single rows would give CIs that are far too narrow.

## 15. Change log of preprocessed files
- v2: `month` removed (32 → 31 features); gap filling adjusted (244 imputed values changed, no real readings); holdout sensors removed as neighbours (nbr features changed for 54 sensors, correlation with v1 0.999); time_convention added to config. Target, clean flow, sensors and split dates unchanged.

## 16. Environment
Preprocessing: Python 3.14 · pandas 3.1.1 · pyarrow 26.0.1 · numpy 2.5.5 · matplotlib 3.11.2.
Models and analyses (`requirements.txt`, the `.joblib` files need exactly these): Python 3.13 · scikit-learn 1.9.1 · LightGBM 4.6.0 · XGBoost 3.4.1 · pandas 3.0.5 · numpy 2.5.3 · pyarrow 26.0.1 · matplotlib 3.11.2.

---

## 17. Model Benchmarking Results (`02_models.ipynb`, `model_results.csv`)
Protocol: same 31 features, target and splits for all models; every hyperparameter chosen on **validation** only
(all configurations in `model_tuning_log.csv`, selected ones in `model_hparams.json`); test and holdout sensors scored once.
Boosting: learning rate 0.1, early stopping on the validation months in MAE (cap 5000, never reached by a selected model).
Training times on a 2-core machine.

| Model (selected on validation) | Val MAE | Test MAE / RMSE / MAPE% | Holdout-sensor Test MAE | Train (s) | File |
|---|---|---|---|---|---|
| **LightGBM (127 leaves, 2701 trees)** | **117.0** | **142.9** / 245.8 / 6.4 | 164.8 | 75 | 27 MB |
| HistGradientBoosting (127 leaves, 2212 iter) | 117.2 | 143.4 / 246.0 / 6.5 | **164.7** | 121 | 31 MB |
| XGBoost (depth 8, 2496 trees) | 117.3 | 143.4 / 246.7 / 6.5 | 170.5 | 123 | 37 MB |
| Random Forest (unlimited depth, leaf 5, 60 trees) — val-best, not shipped | 124.1 | 157.7 / 267.0 / 7.4 | 174.5 | 176 | 134 MB |
| Random Forest (depth 20, leaf 5, 60 trees) — best under 95 MB, **shipped** | 124.7 | 158.6 / 266.9 / 7.5 | 175.0 | 173 | 85 MB |
| Decision Tree (depth 16, leaf 20) | 156.4 | 204.6 / 350.5 / 9.7 | 218.3 | 18 | 1 MB |
| Linear Regression, no PCA (reference) | 198.7 | 242.8 / 406.7 / 13.0 | 248.5 | 4 | — |
| PCA (28 of 44 dims, 99% var) + Linear Regression | 234.7 | 253.1 / 388.4 / 14.7 | 255.5 | 2 | 0.02 MB |
| Historical avg baseline (best baseline) | 188.0 | 318.0 / 626.6 / 15.8 | 371.7 | — | — |

Tuning results worth knowing:
- **PCA:** val MAE falls as more components are kept (5 → 341.9, 20 → 251.3, 28 → 234.7); no PCA is better still (198.7).
  PCA is unsupervised (keeps input variance, not what predicts the target), so it only loses information here.
- **Decision Tree:** depth 16 / leaf 20 best; depth 20 / leaf 5 overfits (162.5), depth 8 underfits (185.9).
- **Random Forest:** depth matters most (depth 12: 138.5 → unlimited: 124.1); leaf 5 beats leaf 20 at every depth.
  Converged by ~50 trees (val MAE with 5/10/20/30/40/50/60 trees: 136.0/129.7/126.2/125.1/124.7/124.2/124.1).
  The 100 MB GitHub limit costs only 0.6 val / 0.9 test MAE (134 MB → 85 MB forest).
- **Boosting:** all nine configurations within 117.0–118.7 val MAE; capacity barely matters. Two selections sit at the edge of the grid (XGBoost depth 8 = smallest tried,
  HGB 127 leaves = largest tried); the spread is at most 1.4 val MAE, so the conclusion does not depend on it. Only HGB with 31 leaves hit the
  5000-iteration cap (worst HGB setting, does not change the selection).

**Consistency of the gains** (`model_bootstrap_ci.csv`, `model_sensor_win_rates.csv`, `model_seed_consistency.csv`):
- vs baseline: LightGBM −175.0 test MAE (−55%; day-bootstrap 95% CI −241.6 to −117.3); beats the historical average on
  **100/100 test sensors and 20/20 holdout sensors** (least-improved sensor still −31.9). True for every tree model.
- Boosting variants are **tied on test**: vs LightGBM, HGB +0.4 (CI −0.1 to +1.0), XGBoost +0.5 (−0.4 to +1.6); seed spread
  of LightGBM ±0.35 (RF ±0.45).
- **XGBoost generalises worse to unseen sensors:** +5.8 vs best on holdout (CI +4.1 to +7.6).
- RF (shipped) is significantly behind boosting: +15.6 test MAE (CI +11.2 to +20.3).
- Ranking of the tree models (LightGBM < HGB < XGBoost < RF < DT) is identical on val and test; on holdout only LightGBM/HGB swap (164.8 vs 164.7).
  The weaker rows do not keep their order: on validation the historical average (188.0) beats linear regression (198.7) and PCA + LR (234.7); on test both linear models beat it (242.8, 253.1 vs 318.0).
- **PCA + LR is not consistently better than the baselines:** better on test (253.1 vs 318.0, 84/100 sensors) but **worse on
  validation** (234.7 vs 188.0 historical avg and 193.6 last week). Test only looks better because the holidays hurt the baselines more.
- Absolute-MAE CIs are wide (≈ ±11) because holiday days are much harder; paired differences are the right comparison.
- Validation scores of boosting are slightly optimistic (validation chose the number of trees).
- **Model used by the UI: LightGBM** (ties for best, smallest and fastest to train of the three boosters).

## 18. Section 3.3 Analyses (A–F, `analysis_and_visualization/03_analyses.ipynb`)
All six done; interpretations are in the notebook under each analysis. Model compared against in A/D: the benchmark LightGBM
(test 142.9, unseen sensors 164.8). Differences carry day-level bootstrap 95% CIs. **For the report pick A, E, F** (strongest methodology),
B/C/D as extra material.

- **A. Ablation (`analysis_A_ablation.csv`)**: change in MAE when a group is removed, test / unseen sensors (95% CI):
  calendar +12.0 [6.7, 16.6] / +19.6; recent lags +6.2 / +18.5; static +6.6 / +2.9; seasonal lags −1.6 [−7.9, 4.5] (n.s.) / **+20.2**;
  rolling +0.5 (n.s.) / +4.2; spatial **+1.7 [0.8, 2.8] / −0.7 (n.s.)**; quality +0.5 [0.06, 1.2] (borderline) / +0.5 (n.s.).
  Reading the groups: removing a group understates its importance when other groups hold the same information. Recent lags cost only +6.2 because
  roll_mean_3, roll_max_24 and nbr_diff_0 still contain lag_0, whereas permuting lag_0 alone costs +1,199 (analysis F).
  No group qualifies for removal (rule: upper CI ≤ +1 on both sets) → keep all 31.
  PCA (28 comps) → LightGBM: +12.3 [8.9, 17.0] / +29.4 → PCA hurts tree models too (mixes the single variables trees split on).
- **B. Patterns & predictions (figures `analysis_B_*`)**: LightGBM follows the AM ramp/PM plateau; PCA+LR smooths peaks (mean error +164 at 08:00, −59 at 17:00 on non-holiday days, weekends included; weekdays only +187 / −57).
  Holidays: mean error LightGBM +10, RF ≈ +105, DT ≈ +99, PCA+LR +173, baseline +1038. Normal weekdays: all over-predict slightly (LightGBM +16).
- **C. Efficiency (`analysis_C_efficiency.csv`, 2-core machine)**: train / one prediction / 146k-row batch / file:
  LightGBM 75 s / 2.9 ms / 23.2 s / 27 MB; XGBoost 123 s / 8.3 ms / 7.0 s / 37 MB; HGB 121 s / 25.1 ms / 5.7 s / 31 MB;
  RF 173 s / 24.8 ms / 1.35 s / 85 MB (134 MB unrestricted); DT 18 s / 1.2 ms / 0.04 s / 1 MB; PCA+LR 2 s / 6.0 ms / 0.12 s / 0.02 MB.
  LightGBM: tied-best accuracy + fastest single prediction → UI. Slowest in batch → HGB/XGBoost for bulk scoring. Simpler models not worth it (DT +43% error).
- **D. Robustness (`analysis_D_robustness.csv`)**: noise 0/5/10/20% → LightGBM 142.9/171.0/231.7/378.0, RF 158.6/186.6/244.5/386.7, PCA+LR 253.1/…/528.0;
  boosting lead over RF shrinks with noise (LightGBM −15.6 vs RF at 0%, −8.7 at 20%: 378.0 vs 386.7; HGB 377.1) and is gone for XGBoost (387.3). Latest reading missing 10/25/50% → LightGBM 166.0/199.5/257.8, RF 178.9/208.0/258.8, XGBoost 254.1 at 50%.
  Training history 25/50/75/100% → test 165.3/155.2/152.7/142.9, unseen sensors 180.7/172.1/169.7/164.8 (biggest gain from the oldest quarter, the only winter data).
  New sensors: +15% error, still −56% vs baseline.
- **E. Errors (`analysis_E_error_breakdown.csv`, `analysis_E_sensor_errors.csv`)**: LightGBM MAE by period: PM peak 210.7, AM peak 187.5, midday 152.5,
  evening 126.8, night 63.8; by day: holiday 187.0, weekday 154.8, weekend 109.2; by actual change: stable 104.9, moderate 154.6, **sudden (top 10%) 287.0**.
  Sensor MAE ∝ volume (corr 0.79); worst 1123114 I15-N 432.5 (10.0% of flow), 1116105 SR163-S 323.8 (9.8%), 1114228 I5-S 232.3 (10.6%, worst relative).
  Do not call any sensor an "interchange" — not checked.
- **F. Interpretability (`analysis_F_importance.csv`)**: mean |SHAP| LightGBM / XGBoost: lag_week 975.6 / 992.0, lag_0 606.1 / 557.1, lag_day 107.2 / 94.8,
  diff_1 103.6 / 107.6, hour_cos 70.2, hour 66.3, roll_mean_24 56.2, nbr_1 41.6, nbr_0 35.1. Permutation (MAE increase) LightGBM / RF: lag_0 +1198.7 / +786.8,
  lag_week +248.0 / +293.5, lag_day +101.3 / +113.2, diff_1 +84.4 / +97.5. Rank agreement (Spearman): SHAP LGB vs XGB 0.96, SHAP vs permutation 0.96, RF 0.77–0.82.
  SHAP = how far a feature moves predictions (lag_week sets the sensor/hour level, SHAP linear in its value); permutation = how much accuracy depends on it
  (lag_0 holds today's deviation from normal; level info of lag_week is redundant with lag_day/roll_mean_24/hour).
