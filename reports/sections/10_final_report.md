## Abstract
We predict the PM2.5 of tomorrow at western Mediterranean stations from data available at the end of today. A small Transformer is compared with persistence, ElasticNet and XGBoost on identical samples, with nested temporal and spatial validation and one final test.

- **The Transformer has the lowest RMSE** on temporal folds (6.70 µg/m³), on new stations (6.92) and on the final test (5.24, 11% below persistence).
- **Its advantage over simple models is small:** on the test, 2.5% below XGBoost and 2.6% below ElasticNet. Against XGBoost the difference is statistically significant on RMSE; against ElasticNet it is not. Neither difference is large enough to matter in practice by our 5% rule.
- **Almost all the information comes from past PM2.5.** Removing satellite, gas or weather variables hardly changes the error.
- **All trained models underestimate polluted days.** On the final test, persistence has a lower RMSE above 25 µg/m³.
- **The advantage of the Transformer does not extend to longer horizons:** in temporal validation, XGBoost has the lowest RMSE at 3 days and ElasticNet at 7 days.
- **Recommendation:** for a region with few data, keep PM2.5 sensors and start with ElasticNet: almost the same quality at a much lower cost.

# 1. Introduction
Fine particles (PM2.5) are harmful to health, and a forecast for the next day helps to warn people and to plan measures. The objective is to build and honestly evaluate a Transformer that forecasts PM2.5 one day ahead at ground stations, using station history and satellite and weather data.

# 2. Problem statement
At the end of day t, predict the daily mean PM2.5 of day t+1 at the same station, using only data dated up to t. Only the calendar of t+1 is known in advance.

- **RQ1 Performance:** does the Transformer predict better than persistence and simpler models?
- **RQ2 Robustness:** do the results hold in later periods and at new stations?
- **RQ3 Explanations:** which variables matter, and is this ranking stable?
- **RQ4 Cost and benefit:** is the extra cost justified?

# 3. Related work
The Transformer [1] replaces recurrence by attention between all positions of a sequence. Informer [2] adapts it to long time series, and AirFormer [3] applies it to air quality in China with a very large station network. Zeng et al. [4] show that simple linear models can equal or beat Transformers in long-term time-series forecasting. This is why we include a linear model, and not only persistence. XGBoost [5] and ElasticNet [6] are strong and cheap references for tabular data. Roberts et al. [7] show that random cross-validation is too optimistic when data are dependent in time or space, so our main validation is by time and by station.

# 4. Assigned technique: the Transformer
Each day of the window becomes a vector. Self-attention lets each day weigh all other days, then a small network transforms the result.

- **Assumptions:** the useful information is inside the window, and enough examples exist to learn the attention weights.
- **Strengths:** handles missing days with a mask, learns interactions, processes the window in parallel.
- **Limitations:** needs much data, has many settings, costs more, and attention weights are not an explanation of importance.

# 5. Architecture and pipeline
Raw files → audit and cleaning → samples (station, t, t+1) → folds by date and by site → preparation fitted on training data only → inner search → refit → one score per outer fold.

Our Transformer is encoder-only: linear projection, positional encoding, pre-norm layers (GELU, feed-forward of 2 × d_model), the representation of day t, then the calendar of the target day and a small network that returns one value. Absent days are masked. It is trained with AdamW, squared error, batches of 256, gradient clipping at 1 and early stopping (patience 8). Final configuration: d_model = 32, num_heads = 4, num_layers = 1, dropout = 0.0, learning_rate = 0.001, 3 epochs, 12,161 weights, of which 10,689 are used with a 14-day window: the table of learned positions allows up to 60 days, so 46 positions are never used.

Figure 1 follows one sample through the model.

![Figure 1. Architecture of the final Transformer. The numbers above the arrows are the sizes of the data](../../figures/29_architecture.png)

ElasticNet and XGBoost receive tabular features from the same 14 days: PM2.5 lags, means, standard deviations and maxima, and recent values of the other variables.

# 6. Dataset and features
88,041 raw station-days become **77,242 valid ones at 108 stations** (November 2016 to April 2026). We removed duplicates, PM2.5 ≤ 0 or ≥ 500 µg/m³, stations without a satellite point within 0.25°, and stations with fewer than 30 days. PM2.5 is never imputed.

- Median PM2.5 is 7.9 µg/m³ and the distribution is very skewed. The level changes with the season and the year (Figure 2). The mean autocorrelation at one day is 0.59 and drops quickly, so persistence is a serious baseline.
- 39% of station-days have no satellite row, and gases start only in 2018. These days are kept, with training medians and missingness indicators, because removing them would hide pollution episodes.
- Of 54 values above 100 µg/m³, 45 look like sensor errors. They are kept and flagged, because this cannot be proven.
- 22 stations exist only in the test period. The origin of some predictors and the dataset licence could not be verified.

![Figure 2. PM2.5 seasonality and drift](../../figures/06_seasonality_drift.png)

# 7. Experimental protocol
| Element | Choice |
|---|---|
| Samples | 50,403 development, 20,456 test (target dates from 2024-12-13), 1-day gap |
| Temporal validation (main) | 5 expanding folds on dates, 1-day gap |
| Spatial validation | 5 folds on sites (devices less than 1 km apart stay together) |
| Random validation | 5 folds, diagnostic only |
| Search | inside each training fold: 25 grid points (ElasticNet), 15 trials (XGBoost random search, Transformer Optuna [8]) |
| Seeds | 42, 43, 44 for XGBoost and the Transformer |
| Metrics | RMSE (primary), MAE, R², relative MAE, sMAPE; MAPE is misleading here because many values are near zero |
| Final test | settings frozen and committed, then scored once |

**Relative MAE** is the MAE of the model divided by the MAE of persistence on the same evaluated samples; below 1 is better than persistence. It differs from the classical MASE [9], which divides by the error of the naive forecast on the training data. In our CSV files, this metric keeps the name `mase` required by the file specification (`metric` column of `results.csv`).

The planned 50 trials were reduced to 15 because only a CPU was available. Optuna also stopped weak Transformer trials early (median pruning): 37 of the 75 trials of the temporal folds ran to the end. The 14-day window was chosen on inner validation; 7 and 30 days gave almost the same error. Spatial folds measure transfer to a new *instrumented* station, because the station still provides its own past PM2.5.

# 8. Quantitative results
## Cross-validation
| validation | model | RMSE | 95% CI | CV % | MAE | R² | relative MAE | sMAPE |
|---|---|---|---|---|---|---|---|---|
| temporal (main) | Persistence | 7.75 ± 4.20 | 5.14 to 11.49 | 54 | 3.24 ± 0.50 | 0.21 | 1.000 | 36.0 |
| temporal (main) | ElasticNet | 6.82 ± 3.14 | 4.83 to 9.55 | 46 | 3.24 ± 0.43 | 0.39 | 1.004 | 40.3 |
| temporal (main) | XGBoost | 6.80 ± 2.83 | 5.03 to 9.21 | 42 | 3.23 ± 0.37 | 0.38 | 1.003 | 40.1 |
| temporal (main) | Transformer | 6.70 ± 2.77 | 4.94 to 9.09 | 41 | 3.21 ± 0.29 | 0.40 | 1.000 | 40.8 |
| spatial | Persistence | 8.26 ± 2.83 | 6.15 to 10.47 | 34 | 3.28 ± 0.14 | 0.10 | 1.000 | 35.2 |
| spatial | ElasticNet | 7.09 ± 1.95 | 5.62 to 8.61 | 27 | 3.23 ± 0.06 | 0.34 | 0.986 | 37.9 |
| spatial | XGBoost | 7.02 ± 1.91 | 5.62 to 8.51 | 27 | 3.00 ± 0.20 | 0.35 | 0.912 | 33.9 |
| spatial | Transformer | 6.92 ± 1.77 | 5.56 to 8.32 | 26 | 3.05 ± 0.12 | 0.37 | 0.929 | 35.0 |
| random (diagnostic) | Persistence | 8.57 ± 1.22 | 7.65 to 9.55 | 14 | 3.28 ± 0.06 | 0.04 | 1.000 | 35.2 |
| random (diagnostic) | ElasticNet | 7.26 ± 0.70 | 6.71 to 7.82 | 10 | 3.25 ± 0.12 | 0.31 | 0.990 | 38.2 |
| random (diagnostic) | XGBoost | 6.97 ± 0.70 | 6.41 to 7.52 | 10 | 2.87 ± 0.09 | 0.37 | 0.873 | 32.3 |
| random (diagnostic) | Transformer | 7.05 ± 0.57 | 6.64 to 7.53 | 8 | 3.03 ± 0.04 | 0.35 | 0.922 | 34.9 |


CI: bootstrap over the 5 folds. CV %: standard deviation divided by the mean.

![Figure 3. Temporal validation: RMSE by fold (left) and by observed PM2.5 level, folds pooled (right)](../../figures/20_cv_results.png)

- The three trained models are very close (Figure 3, left). The Transformer is best in 2 of the 5 temporal folds. Without fold 3, which contains most extreme values, ElasticNet is slightly better (5.48 against 5.53).
- The panel by pollution level (Figure 3, right) describes the **temporal validation, not the final test**. Between 25 and 50 µg/m³ the order is different: here the Transformer has the lowest RMSE and persistence the highest (13.9 against 16.4), while on the final test persistence has the lowest (12.6 against 13.1).
- On MAE, no model really improves on persistence in the temporal folds (relative MAE about 1).
- On new stations, all trained models clearly improve on persistence. XGBoost has the lowest MAE there.
- The random split does not look optimistic for RMSE against the temporal folds: the differences are positive (Persistence +0.82, ElasticNet +0.45, XGBoost +0.17, Transformer +0.34). The folds contain different days, so this does not prove that random validation is safe.

## Final test
| model | RMSE | MAE | R² | relative MAE | RMSE 2025 | RMSE without Gibraltar | RMSE <10 | 10-25 | 25-50 | >50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Persistence | 5.88 | 3.63 | 0.37 | 1.000 | 5.56 | 5.77 | 4.5 | 6.1 | 12.6 | 32.6 |
| ElasticNet | 5.37 | 3.52 | 0.48 | 0.970 | 4.98 | 5.29 | 3.7 | 4.7 | 14.9 | 38.1 |
| XGBoost | 5.37 | 3.50 | 0.48 | 0.965 | 4.91 | 5.21 | 3.7 | 4.5 | 14.9 | 41.7 |
| Transformer | 5.24 | 3.50 | 0.50 | 0.966 | 4.86 | 5.12 | 4.0 | 4.4 | 13.1 | 38.4 |


![Figure 4. Final test: RMSE of the four models for each month](../../figures/21_final_test_by_month.png)

For the mean RMSE, the order on the test confirms the cross-validation. The error changes much more between months than between models (Figure 4). The mean R² of 0.50 means that about half of the day-to-day variation remains unexplained.

## Training size and sensitivity
Figure 5 shows two checks: less training data, and small changes of the final settings.

![Figure 5. Training size (left) and sensitivity of the three best configurations (right)](../../figures/22_robustness.png)

- Figure 5 (left): with only 10% of the training dates, the Transformer is the worst trained model (7.02), while XGBoost already reaches 6.80. From 25% on, the Transformer is the best. By the 5% rule, all models are already on their plateau at 10%.
- Figure 5 (right): changing the seed, d_model or the learning rate moves the inner RMSE by at most 0.05 µg/m³. The result does not depend on a lucky setting.
- These inner scores (8.59 to 8.64) come from the inner validation set of the final search (7,561 samples, 7 July 2024 to 11 December 2024). It contains several extreme values, so they are only comparable with each other, not with the cross-validation mean (6.70). One value (485 µg/m³, a likely sensor error) accounts for about 28% of persistence's squared error on this set. Since this set was used to select the final settings, this is a limitation.

## Longer horizons (optional part)
Mean of the 5 temporal folds. The settings are those selected for one day ahead, without a new search, and the final test period was not used.

| horizon | Persistence, RMSE / MAE | ElasticNet, RMSE / MAE | XGBoost, RMSE / MAE | Transformer, RMSE / MAE | R² Transformer |
|---|---|---|---|---|---|
| 1 day | 7.75 / 3.24 | 6.82 / 3.24 | 6.80 / 3.23 | 6.70 / 3.21 | 0.40 |
| 3 days | 9.79 / 4.67 | 7.93 / 4.22 | 7.89 / 4.20 | 7.93 / 4.25 | 0.19 |
| 7 days | 10.73 / 5.26 | 8.35 / 4.57 | 8.52 / 4.63 | 8.52 / 4.80 | 0.09 |


![Figure 6. Error by horizon (left, centre) and mean absolute SHAP values (right)](../../figures/28_horizon_shap.png)

- The error grows with the horizon (Figure 6, left and centre). For the Transformer, the RMSE goes from 6.70 (1 day) to 7.93 (3 days) and 8.52 (7 days).
- Lowest mean RMSE: Transformer at 1 day, XGBoost at 3 days, ElasticNet at 7 days. As for one day, 5 folds are too few to prove a difference (`comparisons.csv`).
- Against persistence, the RMSE of the Transformer is 13%, 19% and 21% lower at 1, 3 and 7 days. All trained models gain more over persistence when the horizon grows.
- On MAE the Transformer is behind both simple models at 3 and 7 days (4.80 at 7 days, against 4.57 for ElasticNet). Settings chosen for one day may be less suitable here: we did not check this.

# 9. Statistical analysis
## Cross-validation: paired Wilcoxon test on 5 folds
| pair | Δ RMSE | 95% CI | r | p (Holm) | significant | ≥ 5% of mean PM2.5 |
|---|---|---|---|---|---|---|
| Transformer − Persistence | -1.046 | -2.39 to -0.19 | -0.90 | 0.375 | no | yes |
| Transformer − ElasticNet | -0.113 | -0.47 to +0.12 | -0.06 | 1.000 | no | no |
| Transformer − XGBoost | -0.093 | -0.28 to +0.09 | -0.30 | 1.000 | no | no |
| XGBoost − Persistence | -0.953 | -2.26 to -0.09 | -0.78 | 0.500 | no | yes |
| ElasticNet − Persistence | -0.933 | -1.93 to -0.30 | -0.90 | 0.375 | no | yes |
| XGBoost − ElasticNet | -0.020 | -0.33 to +0.28 | -0.18 | 1.000 | no | no |


**Limit of this test:** with 5 pairs, the smallest possible two-sided p-value is 0.0625. No result can be significant at 5%, whatever the models. "Not significant" does not mean "equivalent". The spatial folds lead to the same conclusion (`comparisons.csv`).

## Final test: daily loss differences
Diebold-Mariano test [10] with a variance robust to autocorrelation, and a permutation test by blocks of 7 days (10,000 draws). The unit is the day, because stations on the same day are not independent.

| pair | Δ RMSE | 95% CI | p DM (Holm) | p permutation (Holm) | significant | ≥ 5% of mean PM2.5 |
|---|---|---|---|---|---|---|
| Transformer − Persistence | -0.643 | -0.90 to -0.43 | < 0.001 | < 0.001 | yes | yes |
| Transformer − ElasticNet | -0.139 | -0.26 to -0.04 | 0.066 | 0.090 | no | no |
| Transformer − XGBoost | -0.136 | -0.25 to -0.05 | 0.039 | 0.022 | yes | no |
| XGBoost − Persistence | -0.506 | -0.77 to -0.25 | 0.004 | 0.001 | yes | yes |
| ElasticNet − Persistence | -0.504 | -0.75 to -0.25 | 0.003 | 0.002 | yes | no |
| XGBoost − ElasticNet | -0.002 | -0.08 to +0.07 | 0.888 | 0.884 | no | no |


- All three trained models have a significantly lower RMSE than persistence.
- Transformer against XGBoost: significant after correction (p = 0.039 and 0.022). Transformer against ElasticNet: not significant after correction (p = 0.066 and 0.090).
- The test RMSE is 5.235 for the Transformer, 5.372 for XGBoost and 5.374 for ElasticNet. Both gains are about 0.14 µg/m³, which is below our practical threshold of 0.505 µg/m³ (5% of the mean PM2.5 of the test; for the folds above, the threshold is 0.468).
- ElasticNet − Persistence is just below this threshold (0.5039 against 0.5045), so the last column says "no"; XGBoost − Persistence (0.5062) is just above it. The two gains are almost the same: this yes/no difference has no practical meaning.
- **On MAE, the three trained models cannot be separated** (Transformer − XGBoost +0.003, p = 1.000).

# 10. Ablation analysis
Each variant reuses the settings of the full model of the same fold. The table gives the change of RMSE (µg/m³); positive means that the removed element was useful. Figure 7 adds the uncertainty.

| variant | ElasticNet, temporal | XGBoost, temporal | Transformer, temporal | ElasticNet, spatial | XGBoost, spatial | Transformer, spatial |
|---|---|---|---|---|---|---|
| remove pm25 history | +1.63 | +1.74 | +1.88 | +1.44 | +2.17 | +1.40 |
| remove lags rolling | +0.24 | +0.05 | +0.03 | +0.15 | +0.44 | +0.04 |
| remove calendar | -0.00 | -0.08 | -0.00 | +0.00 | +0.07 | +0.02 |
| remove meteo | +0.00 | +0.02 | -0.03 | +0.01 | +0.02 | +0.01 |
| remove AOD | -0.00 | -0.00 | +0.00 | +0.00 | -0.06 | -0.02 |
| remove NO2 CO O3 | +0.01 | -0.01 | -0.04 | +0.02 | -0.04 | -0.01 |
| without missing indicator | +0.01 | +0.00 | -0.05 | – | – | – |
| log1p target | explodes (fold 3) | +0.13 | +0.05 | – | – | – |


![Figure 7. Change of RMSE with 95% bootstrap intervals](../../figures/23_ablation.png)

- **PM2.5 history is the only essential input** (+1.88 for the Transformer). This variant represents a place without a sensor: there, the model is much weaker.
- Using only the value of today (*remove lags rolling*) costs the Transformer just +0.03. The 13 earlier days add little.
- Removing any one of these groups changes the Transformer by less than 0.1 in both schemes: calendar, meteo, AOD, NO2 CO O3.
- A log target does not help. For ElasticNet it is dangerous: after an extreme input, the exponential turns a large linear prediction into an absurd value.
- KNN imputation was not tested, because the gases are weakly related and usually missing together.

# 11. Error analysis
Figure 8 shows the errors by prediction, season and pollution level.

![Figure 8. Errors on the final test](../../figures/25_error_analysis.png)

- **All models smooth the peaks.** Above 50 µg/m³ the Transformer predicts 32 µg/m³ too low on average, persistence 19. Below 10 µg/m³ it predicts 2.5 too high.
- Winter is the hardest season (Transformer RMSE 6.19, summer 4.23).
- Stations that are absent from the development data are harder (6.25 against 4.92), but this is also true for persistence (6.86 against 5.58).

Figure 9 shows where the errors are large.

![Figure 9. Transformer RMSE by station on the final test](../../figures/26_station_errors.png)

Six largest errors of the Transformer:

| station | target date | PM2.5 today | observed tomorrow | Transformer |
|---|---|---|---|---|
| Vila-seca | 2025-01-15 | 8 | 168 | 12 |
| Gibraltar | 2026-03-10 | 47 | 115 | 33 |
| CAMPANILLAS CIFA | 2025-08-26 | 21 | 71 | 18 |
| SAN BASILIO | 2025-12-24 | 7 | 61 | 10 |
| CAMPANILLAS CIFA | 2025-11-12 | 11 | 62 | 12 |
| Gibraltar | 2026-04-08 | 1 | 55 | 6 |


Most are sudden rises that nothing in the input announced. Some may be sensor errors: we could not check them.

Figure 10 shows real forecasts. At ALUMBRES, both models follow the general level but smooth the variations. At Vila-seca, the value of 168 µg/m³ on 15 January 2025 is missed by both (Transformer 12, ElasticNet 8).

![Figure 10. Observed PM2.5 and next-day forecasts, from the saved predictions of the final test (Transformer: mean of 3 seeds). Top: ALUMBRES, a typical case, because its Transformer RMSE (4.84) is the closest to the median of the 75 stations with at least 30 test days. Bottom: Vila-seca, chosen on purpose as a difficult case, because it has the largest error of the test. Each panel shows the first 90 days of the station in the test period. Lines are cut on days without a test sample. The vertical scales differ](../../figures/30_forecast_examples.png)

# 12. Explainability
## Global importance
Permutation importance: all values of one variable are shuffled between samples, and we measure how much the RMSE of the validation fold increases (5 repeats). For the Transformer the whole 14-day series is shuffled. Mean of the 5 temporal folds:

| variable | ElasticNet | XGBoost | Transformer |
|---|---|---|---|
| PM2.5 history | +3.315 | +2.852 | +3.081 |
| wind u | +0.018 | +0.011 | +0.053 |
| temperature | +0.001 | +0.017 | +0.020 |
| O3 | +0.005 | +0.005 | +0.028 |
| CO | +0.001 | -0.003 | +0.027 |
| calendar | -0.001 | +0.005 | +0.019 |
| wind v | +0.009 | +0.003 | +0.011 |
| missing indicators | +0.003 | +0.000 | +0.020 |
| pressure | +0.001 | +0.007 | +0.008 |
| NO2 | +0.014 | -0.001 | -0.005 |
| AOD | +0.001 | -0.004 | +0.003 |


![Figure 11. Permutation importance](../../figures/24_importance.png)

- PM2.5 history dominates in the three models (Figure 11). Next come for ElasticNet: wind u, NO2, wind v; for XGBoost: temperature, wind u, pressure; for Transformer: wind u, O3, CO, with very small values.
- An importance near zero, or negative, means that shuffling the variable does not hurt. This agrees with the ablation.

## Stability of the ranking
| axis | model(s) | compared | Spearman ρ | Jaccard top 3 | Jaccard top 5 | both thresholds met |
|---|---|---|---|---|---|---|
| across folds | XGBoost | temporal folds | 0.37 | 0.41 | 0.52 | no |
| across folds | XGBoost | spatial folds | 0.59 | 0.68 | 0.53 | no |
| across folds | XGBoost | standard folds | 0.67 | 1.00 | 0.60 | no |
| across folds | Transformer | temporal folds | 0.44 | 0.41 | 0.51 | no |
| across folds | Transformer | spatial folds | 0.74 | 0.49 | 0.68 | no |
| across folds | Transformer | standard folds | 0.64 | 0.80 | 0.56 | no |
| across folds | ElasticNet | temporal folds | 0.53 | 0.53 | 0.48 | no |
| across folds | ElasticNet | spatial folds | 0.84 | 0.80 | 0.77 | yes |
| across folds | ElasticNet | standard folds | 0.81 | 0.60 | 0.55 | no |
| across schemes | XGBoost | temporal against spatial | 0.51 | 0.50 | 0.43 | no |
| across schemes | XGBoost | temporal against standard | 0.44 | 0.50 | 0.43 | no |
| across schemes | XGBoost | spatial against standard | 0.61 | 1.00 | 0.67 | no |
| across schemes | Transformer | temporal against spatial | 0.56 | 0.20 | 0.43 | no |
| across schemes | Transformer | temporal against standard | 0.65 | 1.00 | 0.43 | no |
| across schemes | Transformer | spatial against standard | 0.85 | 0.20 | 1.00 | yes |
| across schemes | ElasticNet | temporal against spatial | 0.94 | 1.00 | 1.00 | yes |
| across schemes | ElasticNet | temporal against standard | 0.95 | 1.00 | 1.00 | yes |
| across schemes | ElasticNet | spatial against standard | 0.97 | 1.00 | 1.00 | yes |
| across models | XGBoost / Transformer | temporal folds | 0.61 | 0.50 | 0.67 | no |
| across models | XGBoost / Transformer | spatial folds | 0.40 | 0.50 | 0.43 | no |
| across models | XGBoost / ElasticNet | temporal folds | 0.35 | 0.50 | 0.43 | no |
| across models | XGBoost / ElasticNet | spatial folds | -0.03 | 0.20 | 0.25 | no |
| across models | Transformer / ElasticNet | temporal folds | 0.27 | 0.50 | 0.43 | no |
| across models | Transformer / ElasticNet | spatial folds | 0.40 | 0.20 | 0.43 | no |


Thresholds: ρ above 0.8 and Jaccard top 5 above 0.60. Both are met in 5 of 24 comparisons. PM2.5 history is first in all 45 fitted models. The order of the other variables is mostly not stable (except for ElasticNet between validation schemes), because their importances are close to zero and change with the period. With only 11 variables, two random top-5 lists already overlap (Jaccard about 0.3).

## SHAP values (optional part)
Exact Shapley values of the same 11 variables, for 200 random days of each temporal fold (Figure 6, right panel). A removed variable is set to its training average (for the Transformer, the calendar and the missingness indicators are not scaled, so they are set to 0).

- PM2.5 history is first in 15 of 15 fitted models. It carries 76% for ElasticNet, 87% for XGBoost, 53% for Transformer of the total absolute effect.
- The rank correlation with permutation importance is 0.92 (ElasticNet), 0.75 (XGBoost), 0.70 (Transformer). The two methods answer different questions: SHAP measures how much a variable moves the prediction, permutation measures how much it improves it.

## Local cases
Five days of temporal fold 5, chosen from the observed values only. The effect of a variable is the prediction minus the prediction with this variable removed, with the same rule as for SHAP.

| day (fold 5) | observed | today | ElasticNet | XGBoost | Transformer |
|---|---|---|---|---|---|
| low | 2 | 1 | 2 | 3 | 2 |
| medium | 8 | 12 | 12 | 12 | 11 |
| high | 22 | 19 | 20 | 17 | 21 |
| extreme | 61 | 17 | 12 | 14 | 13 |
| largest change | 485 | 20 | 15 | 16 | 16 |


![Figure 12. Effect of each variable on five predictions](../../figures/27_local_cases.png)

In Figure 12, the prediction follows the PM2.5 of recent days and is pulled towards the average. These effects describe the models, not the physical causes of pollution.

# 13. Discussion
- **RQ1:** yes against persistence on RMSE. On the final test, the Transformer also has a lower RMSE than ElasticNet, but this difference is not significant after Holm correction (p = 0.066 and 0.090). The difference with XGBoost is significant on this test period, but without practical importance. On MAE, the three trained models cannot be separated.
- **RQ2:** for one day ahead, the first place of the Transformer on RMSE holds in time, at new stations and in the final test. It does not hold at 3 and 7 days. Errors vary much more between periods and stations than between models.
- **RQ3:** the main finding (past PM2.5) is stable. The ranking of the secondary variables is not and should not be interpreted.
- **RQ4:** see the table and Figure 13. The Transformer costs much more to tune and train (its final search took about 156 times longer than that of ElasticNet), and its test RMSE is not significantly different from that of ElasticNet (5.235 against 5.374). Our results do not justify this extra cost.

| model | trials | final search (min) | one fit (s) | prediction (ms per 1,000) | size (MB) | complexity |
|---|---|---|---|---|---|---|
| ElasticNet | 25 | 0.4 | 0.2 | 0.29 | 0.001 | 30 weights |
| XGBoost | 15 | 4.2 | 5.6 | 4.27 | 0.244 | 200 trees |
| Transformer | 15 | 68.8 | 27.6 | 54.50 | 0.049 | 12,161 weights |


![Figure 13. Time of the final search on our CPU (log scale) and RMSE on the final test. Persistence has no training, so it is a horizontal line. The vertical axis does not start at zero](../../figures/31_cost_benefit.png)

These results are consistent with Zeng et al. [4], although they studied long-term forecasting and our main horizon is one day: when the signal is short and simple, a linear model is hard to beat.

# 14. Limitations
- **Data:** many days without satellite data; possible clear-sky bias; unknown origin of some predictors; likely sensor errors; stations concentrated in some areas; neighbouring stations share the same pixels.
- **Operation:** satellite and reanalysis data arrive with a delay, so a real system could not always use the values of day t. The ablation suggests that this would cost little.
- **Design:** only 5 folds and few extreme days. The 3 and 7 day forecasts reuse the one-day settings and have no final test.
- **Computation:** 15 trials instead of 50, on a CPU. A larger search might change small differences.
- **Transparency:** the exploratory analysis described the test period, and an abandoned early attempt computed the errors of two simple rules on it. These facts were not used to choose any setting. The statistical tests and explanations were computed after the final test and changed no setting.

# 15. Conclusion
A small Transformer forecasts next-day PM2.5 with an RMSE of 5.24 µg/m³ on unseen months, 11% better than persistence. It has the lowest RMSE of the four models, but the gain over simpler models is small, not significant against ElasticNet, and it disappears at 3 and 7 days.

**Recommendation for a data-sparse region:** install or keep PM2.5 sensors first, because the past PM2.5 of the station carries almost all the useful information. Then use **ElasticNet**: it needs seconds to train, is easy to explain, and its test RMSE is not significantly different from that of the Transformer. Its inputs can probably be reduced to the PM2.5 history, because removing each other group changes almost nothing; we did not test a model with the history alone. With very short records, XGBoost is also a good choice (best with 10% of the training dates). The Transformer may become interesting when many stations and a GPU are available; we did not test this. None of these models should be used alone to warn about pollution peaks.

# References
- [1] Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762.
- [2] Zhou, H. et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. AAAI 35(12), 11106-11115. doi:10.1609/aaai.v35i12.17325.
- [3] Liang, Y. et al. (2023). AirFormer: Predicting Nationwide Air Quality in China with Transformers. AAAI 37(12). doi:10.1609/aaai.v37i12.26676.
- [4] Zeng, A., Chen, M., Zhang, L., Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? AAAI 37(9), 11121-11128. doi:10.1609/aaai.v37i9.26317.
- [5] Chen, T., Guestrin, C. (2016). XGBoost. KDD, 785-794. doi:10.1145/2939672.2939785.
- [6] Zou, H., Hastie, T. (2005). Regularization and Variable Selection via the Elastic Net. JRSS B 67(2), 301-320. doi:10.1111/j.1467-9868.2005.00503.x.
- [7] Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40(8), 913-929. doi:10.1111/ecog.02881.
- [8] Akiba, T. et al. (2019). Optuna. KDD, 2623-2631. doi:10.1145/3292500.3330701.
- [9] Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4), 679-688. doi:10.1016/j.ijforecast.2006.03.001.
- [10] Diebold, F. X., Mariano, R. S. (1995). Comparing Predictive Accuracy. Journal of Business & Economic Statistics 13(3), 253-263. doi:10.1080/07350015.1995.10524599.

# Appendix
Selected settings for the final test: ElasticNet: alpha = 0.01, l1_ratio = 0.9; XGBoost: n_estimators = 200, learning_rate = 0.01, max_depth = 3, subsample = 0.7; Transformer: d_model = 32, num_heads = 4, num_layers = 1, dropout = 0.0, learning_rate = 0.001.

Settings by fold: `hyperparameters.csv`. Library versions: `experiments.csv` and `requirements.txt`. Details by milestone: `Report_Milestone_1_G19.pdf` (data), `Report_Milestone_2_G19.pdf` (models) and `Report_Milestone_3_G19.pdf` (statistics and explainability). Decisions log: `docs/PRESENTATION.md`. All files are in `results/BXX-YY/`.