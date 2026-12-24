# Decisions log
Numbers behind these decisions are in `results/BXX-YY/auxiliary/` and `reports/sections/`.

| # | Issue | Choice | Reason |
|---|---|---|---|
| 1 | Old code | New project from scratch; Milestone 1 used only for regression checks | Milestone 1 used same-day predictors (nowcasting) |
| 2 | Binome ID unknown | Placeholder `BXX-YY` | must not be guessed |
| 3 | Models | Transformer, persistence, ElasticNet, XGBoost only | groups use different cleaned data, so their scores cannot be compared with ours |
| 4 | Station identity | One coordinate pair (5 decimals) = one station | several names have more than one coordinate pair |
| 5 | Station exclusion | No satellite point within 0.25 degrees, or fewer than 30 valid days | protocol; too few days |
| 6 | PM2.5 cleaning | Remove only values <= 0 or >= 500 | other extremes are not proven errors |
| 7 | Missing indicators | One for NO2 and CO, one for O3 | the three are not identical |
| 8 | ACF | Computed on calendar lags | the Milestone 1 value came from an estimator shrunk by gaps |
| 9 | Gibraltar | Kept; the test will be reported with and without it | no documented error; exclusion after seeing it would favour our score |
| 10 | `acf_lag24` | 24-day lag | daily data |
| 11 | Dataset (all PM2.5 days, or only days with satellite data) | **PENDING** | changes the scientific conclusions |

## Disclosure: contact with the test period before phase 7
- Before this version of the project, persistence and 7-day-mean RMSE were computed on 2025 and 2026 data in an abandoned attempt.
- That attempt also scored untuned models on one 2024 development fold. No trained model was ever scored on the test period.
- The EDA describes distributions, drift and unusual stations over the whole record, test period included. Correlations, autocorrelations and lead-lag use development dates only.
- No modelling choice may be based on these test-period facts.

## Not verified
- Dataset licence (the dataset page could not be read automatically).
- Origin of AOD, gas and weather columns.
- Saharan dust origin of the March 2022 episodes.
