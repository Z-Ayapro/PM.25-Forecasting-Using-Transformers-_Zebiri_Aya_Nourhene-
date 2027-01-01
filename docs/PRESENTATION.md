# Presentation of our decisions
Numbers behind these decisions are in `results/BXX-YY/auxiliary/` and `reports/sections/`.

| # | Issue | Choice | Reason |
|---|---|---|---|
| 1 | Old code | New project from scratch; Milestone 1 used only for regression checks | Milestone 1 used same-day predictors (nowcasting) |
| 2 | Binome ID unknown | Placeholder `BXX-YY` | must not be guessed |
| 3 | Models | Transformer, persistence, ElasticNet, XGBoost only | groups use different cleaned data, so their scores cannot be compared with ours |
| 4 | Station identity | One coordinate pair (5 decimals) = one station | several names have more than one coordinate pair |
| 5 | Station exclusion | No satellite point within 0.25 degrees, or fewer than 30 valid days | protocol; too few days |
| 6 | PM2.5 cleaning | Remove only values <= 0 or >= 500 | other extremes are not proven errors |
| 7 | Missing indicators | One for the satellite row, one for NO2 and CO, one for O3 | NO2 and CO are missing on the same days, O3 starts later |
| 8 | ACF | Computed on calendar lags | the Milestone 1 value came from an estimator shrunk by gaps |
| 9 | Gibraltar | Kept; the test is reported with and without it | no documented error; exclusion after seeing it would favour our score |
| 10 | `acf_lag24` | 24-day lag | daily data |
| 11 | Dataset (all PM2.5 days, or only days with satellite data) | **Option B: all valid PM2.5 days**, predictors missing on days without a satellite row | keeps the pollution episodes and longer histories |
| 12 | Spatial folds | `GroupKFold(5)` on sites (stations less than 1 km apart stay together) instead of single stations | co-located or renamed devices in train and validation would leak; stations are still never shared |
| 13 | Target date 2024-12-12 | Used in no fold and no training | 1-day gap before the test period |
| 14 | Absent PM2.5 days inside a window | Masked for the Transformer; for tabular models NaN, then training median plus a flag | the target is never imputed; only a missing history feature is filled |
| 15 | Channel absent or constant in training (gases in temporal fold 1) | Kept neutral in validation | the model never learned its meaning |
| 16 | `knn_imputer` ablation | Skipped | gases are weakly related, are missing together, and have no value at all in fold 1 training, so there are no useful neighbours |
| 17 | Fold files | Positions pointing to one list of sample_id, station and date | same information, much smaller files |
| 18 | Inner temporal validation | Last dates that hold 15 % of the samples (not 15 % of the dates) | 15 % of the dates leaves only 254 samples in fold 1; decided before any training |
| 19 | `remove_lags_rolling` / `remove_pm25_history` | First: only day t is used, PM2.5 of day t included. Second: no PM2.5 input at all (station without a sensor) | makes the two variants different |
| 20 | Training budget | `reduced`: 15 trials per search for the Transformer and XGBoost, full grid for ElasticNet. Fixed on 2026-12-24 before any cross-validation result | measured speed on this CPU gives roughly 6-7 h for `reduced` and more than 20 h for `full` |
| 21 | Batches | Batch of 256, computed in two halves whose gradients are added | same gradient, about 5 times faster for large models when 5 processes run together |
| 22 | Window length | 7, 14 or 30 days compared once with one fixed configuration on the inner validation sets of the 5 temporal folds | limit: the inner set of a late fold overlaps the outer validation of an earlier fold, so this single choice is not perfectly nested |
| 23 | Seeds | ElasticNet and persistence run once (deterministic); XGBoost and the Transformer use seeds 42, 43, 44 | repetitions would be identical |
| 24 | Preliminary run of 2026-12-24 | Separate run on the temporal, spatial and random folds: 5 trials, at most 15 epochs, 14-day window. The full `reduced` run follows and replaces it with unchanged folds, samples, metrics and seeds | the full run needs a night |
| 25 | Outlier treatment check | Fixed, untuned ElasticNet and XGBoost; same valid held-out samples | isolates the effect of the treatment |
| 26 | Input window | 14 days (inner RMSE 5.314; 7 days 5.325; 30 days 5.336) | lowest inner error; the differences are negligible |
| 27 | Order of work | The single final test runs right after the final search, before importance and CV tests | milestone 2 is needed first; settings are frozen and committed before the test, and later analyses change no setting |
| 28 | Final test | Run once on 2026-12-25 with commit acc9253; lock file written | settings frozen and committed first |
| 29 | Tests on the test period | Daily mean losses, HAC lag 7, blocks of 7 days, 10,000 permutations, Holm over 6 pairs; false alarm rate checked on simulated noise (5 to 6 %) | station-days are not independent |
| 30 | CSV vocabulary | Diebold-Mariano rows use comparison_type `bootstrap_diff` and test_used `diebold_mariano`; variants `remove_pm25_history` and `without_missing_indicator`; persistence search_strategy `none` | no matching value in the specification |
| 31 | Importance | 5 repeats, seed 42 model; gases are absent from training in temporal fold 1, so their importance there is 0 | same method for the three models |
| 32 | log1p with ElasticNet | Kept in ablation.csv although fold 3 explodes | an honest negative result |
| 33 | Optional horizons 3 and 7 | Official temporal validation blocks; training targets stop h days before; settings of the one-day model of the same fold; test period not used | no time for a new search; the test may be used once only |
| 34 | Optional SHAP | Exact Shapley values of the 11 base variables, 200 days per temporal fold, absent variable = training average (0 for the unscaled calendar and indicators of the Transformer); checked against the shap library | same method for the three models |

## Disclosure: contact with the test period before the final test
- Before this version of the project, persistence and 7-day-mean RMSE were computed on 2025 and 2026 data in an abandoned attempt.
- That attempt also scored untuned models on one 2024 development fold. No trained model was scored on the test period before the single final test.
- The EDA describes distributions, drift and unusual stations over the whole record, test period included. Correlations, autocorrelations and lead-lag use development dates only.
- No modelling choice was based on these test-period facts.

## Not verified
- Dataset licence (the dataset page could not be read automatically).
- Origin of AOD, gas and weather columns.
- Saharan dust origin of the March 2022 episodes.
