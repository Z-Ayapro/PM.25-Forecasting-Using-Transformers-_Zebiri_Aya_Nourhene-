# Step 4. Temporal and spatial consistency

## Methods
Distributions by station, month and year; autocorrelation on true calendar lags; Ljung–Box, ADF and KPSS per station; change points (PELT); lead–lag Spearman correlations. Correlations, autocorrelations and lead–lag use dates before 2024-12-13 only. The distributions and the tests per station (Ljung–Box, ADF, KPSS, drift, change points) describe the whole record. ADF and KPSS use the longest segment of each station, where holes of at most 3 days are interpolated for the test only.

## Results
| Quantity | Value |
|---|---|
| PM2.5 median / mean / skewness | 7.94 / 9.52 / 14.8 |
| Mean ACF at lag 1 / 2 / 7 / 14 days | 0.59 / 0.36 / 0.18 / 0.13 |
| PACF at lag 1 / 2 / 3 / 7 | 0.59 / 0.03 / 0.09 / 0.03 |
| Stations with Ljung–Box p < 0.05 | 99% |
| Stations with ADF p < 0.05 (no unit root) | 92% |
| Stations with KPSS p < 0.05 (not stationary) | 31% |
| Stations with a drift test p < 0.05 | 65% |
| Change points per station (mean) | 4.6 |
| Spearman with PM2.5 of the next day: NO2 / O3 / wind speed / AOD | 0.22 / -0.16 / -0.09 / 0.08 |
| Gibraltar | 64 days, median 44.0, 2026-02-10 to 2026-04-16 |
| Stations whose data exist only in the test period | 22 (4,454 station-days) |
| Days > 25 µg/m³, January–April 2026 | 6.96% (5.63% without Gibraltar); highest in the same months of 2021–2025: 4.32% |
| Same value repeated for 5 days or more | 31 runs, longest 13 days |

Figure 1 shows the changes by season and year, Figure 2 the memory of PM2.5, Figure 3 the link between each predictor and PM2.5 at different delays, Figure 4 the correlations between variables, and Figure 5 the differences between stations.

![Figure 1. Seasonality and drift of PM2.5](../../figures/06_seasonality_drift.png)

![Figure 2. Autocorrelation (ACF) and partial autocorrelation (PACF) of PM2.5](../../figures/07_acf_pacf.png)

![Figure 3. Lead-lag correlations with PM2.5](../../figures/08_lead_lag.png)

![Figure 4. Correlations between variables](../../figures/05_correlations.png)

![Figure 5. PM2.5 distribution by station](../../figures/11_station_distributions.png)

## Interpretation
- Yesterday's value carries most of the memory: the PACF is close to zero after lag 1. Persistence will be a serious baseline, and a long window may bring little.
- The other predictors are only weakly linked to the PM2.5 of the next day. NO2 is the strongest. This limits what any model can gain over persistence.
- Predictors are not redundant (largest Pearson |r| = 0.32, largest VIF = 1.32).
- The network changes over time, and the test period contains new stations and more high days than earlier years. Future scores can therefore be worse than cross-validation scores.
- Gibraltar is far above all other stations. We do not know if this is real pollution or a calibration problem, and it exists only in the test period.

## Decisions
| Decision | Reason |
|---|---|
| Keep Gibraltar and report the test with and without it | atypical, but no documented error; excluding it after seeing its level would favour our score |
| Start from a 14-day window, compare 7 and 30 on inner validation only | short memory in the PACF, weak but persistent ACF |
| Keep repeated values | they may come from rounding; no documented error |
| Features to build: lags, 3- and 7-day statistics, cyclic day of year | ACF, seasonality |
