# Step 3. Outliers

## Methods
IQR, |z| > 3, Isolation Forest and LOF (the last two flag a fixed 2%). The four methods are applied to the station-days with a satellite row; Isolation Forest and LOF use PM2.5 together with AOD and weather. Every PM2.5 value above 100 µg/m³ was compared with other sites within 50 km on the same day. Likely episode: neighbour median at least 25 µg/m³. Likely error: neighbour median below 25, or the same extreme value recorded twice at one station. Undetermined: no neighbour.

## Results
| method | n | pct | median_pm25 | jaccard_IQR | jaccard_z | jaccard_IF | jaccard_LOF |
|---|---|---|---|---|---|---|---|
| IQR | 1913 | 4.08 | 27.875 | 1 | 0.17 | 0.122 | 0.087 |
| z | 326 | 0.695 | 46 | 0.17 | 1 | 0.175 | 0.088 |
| IF | 938 | 2 | 12.755 | 0.122 | 0.175 | 1 | 0.213 |
| LOF | 938 | 2 | 12.941 | 0.087 | 0.088 | 0.213 | 1 |

Extreme values above 100 µg/m³: 54, of which 45 likely errors, 5 likely episodes and 4 undetermined.

| date | sensor_name | pm25 | previous_day | next_day | n_neighbours | neighbour_median | classification |
|---|---|---|---|---|---|---|---|
| 2024-09-04 | CENCA1 | 485 | 20 |  | 2 | 10 | likely error |
| 2021-11-22 | LOS BARRIOS | 483.9 |  | 299.6 | 10 | 8 | likely error |
| 2021-11-02 | HOSTELERÍA | 445.1 |  | 13.4 | 10 | 5.6 | likely error |
| 2021-09-06 | MADREVIEJA | 405 |  | 247.5 | 10 | 11 | likely error |
| 2022-01-19 | LOS BARRIOS | 399.4 | 147.9 | 9 | 12 | 12 | likely error |
| 2022-01-07 | HOSTELERÍA | 373 |  | 20.1 | 12 | 9.9 | likely error |
| 2022-02-14 | GUADARRANQUE | 338.8 | 124.3 | 13.2 | 12 | 8.3 | likely error |
| 2021-11-07 | CAMPAMENTO | 315 | 2.6 | 208.2 | 8 | 6.1 | likely error |

Likely episodes:

| date | sensor_name | pm25 | n_neighbours | neighbour_median |
|---|---|---|---|---|
| 2022-03-15 | PALACIO CONGRESOS | 147.7 | 1 | 129.1 |
| 2022-03-25 | PALACIO CONGRESOS | 143.9 | 1 | 98.3 |
| 2022-03-15 | GRANADA - NORTE | 129.1 | 1 | 147.7 |
| 2022-03-24 | PALACIO CONGRESOS | 114 | 1 | 91 |
| 2022-03-16 | GRANADA - NORTE | 109.6 | 1 | 91.2 |

Figure 1 shows the distribution and the extreme values of the variables.

![Figure 1. Histograms and boxplots of the variables](../../figures/02_histograms_boxplots.png)

## Interpretation
- The four methods agree poorly (low Jaccard values), so none of them can be used as an automatic deletion rule.
- The likely episodes are two events in Granada in March 2022, consistent with Saharan dust (hypothesis; not checked against an external source).
- Most other extremes are isolated in space and return to normal quickly. They look like instrument errors, but a very local source cannot be excluded.

## Decisions
| Decision | Reason |
|---|---|
| Remove only PM2.5 ≤ 0 or ≥ 500 | impossible values or error codes |
| Keep and flag all other extremes | not proven errors; list in `auxiliary/extremes.csv` |
| Report RMSE by pollution level | a few extreme days dominate RMSE |

## Effect of the treatment on the scores
Two models with fixed settings were trained with and without the rule 0 < PM2.5 < 500, then scored on the same valid held-out samples (mean of the 5 temporal folds):

| model | treatment | rmse | mae | r2 |
|---|---|---|---|---|
| elasticnet_pm25 | with treatment | 6.79 | 3.17 | 0.39 |
| elasticnet_pm25 | without treatment | 7.61 | 4.32 | 0.2 |
| xgb_pm25 | with treatment | 7.13 | 3.35 | 0.31 |
| xgb_pm25 | without treatment | 13.4 | 3.91 | -3.39 |

RMSE is lower with the treatment in 8 of 10 model-fold pairs. Without it, error codes such as -999 enter the PM2.5 history and the training target. The rule is therefore kept.
