# Step 9. Model training and optimisation (preliminary)

## Methods
Four models on exactly the same samples: persistence (PM2.5 of tomorrow = today), ElasticNet, XGBoost and our **Transformer** (small encoder, 14-day window, absent days masked, calendar of the target day added before the output). Validation is nested: hyperparameters and the number of epochs are chosen on an inner validation set inside each training fold, then the model is refitted and the outer fold is scored once.

**These results are preliminary.** The search is short: 5 trials for XGBoost and the Transformer and at most 15 epochs, instead of the planned 15 trials and 60 epochs. The Transformer and XGBoost are averaged over 3 seeds. The full run is planned next and will replace these numbers.

## Results
| RMSE | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean |
|---|---|---|---|---|---|---|
| Persistence | 4.87 | 6.31 | 14.95 | 4.84 | 7.79 | 7.75 |
| ElasticNet | 4.66 | 5.96 | 12.15 | 4.44 | 6.86 | 6.82 |
| XGBoost | 5.56 | 6.00 | 11.55 | 4.70 | 6.96 | 6.95 |
| Transformer | 4.63 | 6.12 | 11.38 | 4.54 | 6.74 | 6.68 |

All temporal runs are complete.

Mean over the folds available for all models (folds 1, 2, 3, 4, 5):

| mean of common folds | rmse | mae | r2 | mase | smape | mape |
|---|---|---|---|---|---|---|
| Persistence | 7.749 | 3.241 | 0.214 | 1 | 36.042 | 50.378 |
| ElasticNet | 6.816 | 3.241 | 0.385 | 1.004 | 40.323 | 104.086 |
| XGBoost | 6.953 | 3.294 | 0.35 | 1.025 | 39.844 | 99.582 |
| Transformer | 6.683 | 3.204 | 0.402 | 0.997 | 40.659 | 85.126 |

| RMSE, mean ± std of 5 folds | temporal | spatial | random (diagnostic) |
|---|---|---|---|
| Persistence | 7.75 ± 4.20 | 8.26 ± 2.83 | 8.57 ± 1.22 |
| ElasticNet | 6.82 ± 3.14 | 7.09 ± 1.95 | 7.26 ± 0.70 |
| XGBoost | 6.95 ± 2.70 | 6.83 ± 1.95 | 7.01 ± 0.60 |
| Transformer | 6.68 ± 2.79 | NOT RUN | NOT RUN |

![Preliminary results: RMSE by fold, and RMSE by pollution level on the common folds](../figures/20_preliminary_results.png)

## Interpretation
- Lowest mean RMSE on the common folds: **Transformer** (6.68 µg/m³).
- The Transformer is 13.8 % better than persistence in RMSE. It also has a lower RMSE than ElasticNet and XGBoost in this preliminary run. No statistical test has been run, so small differences prove nothing.
- **On MAE, the gain is almost zero:** 3.20 for the Transformer and 3.24 for persistence (MASE 1.00, where 1 means equal to persistence). The models mainly avoid very large errors; on ordinary days they are not clearly better than repeating the value of today.
- Days above 50 µg/m³ are badly predicted by every model (RMSE 104 to 115). These few days, partly likely sensor errors, dominate RMSE, above all in fold 3.
- MAPE is very high for all models because many PM2.5 values are close to zero. It should not be used to rank them.
- Fold 3 (March 2021 to June 2022) is much harder for all models, because it contains 37 of the 54 values above 100 µg/m³ (step 3).

## Decisions
| Decision | Reason |
|---|---|
| Keep the same folds, samples and metrics in the full run | the ranking must not be influenced by these first results |
| Report RMSE by pollution level | the average hides the errors on polluted days |

# Step 10. Final evaluation

**NOT RUN.** The test period (target dates from 2024-12-13) can be used only once, after all model settings are frozen. Using it now with a short search would waste it.

Transparency: the exploratory analysis describes the test period (levels, new stations), and an abandoned early attempt computed the errors of two simple rules on it (persistence and a 7-day mean). No trained model has been scored on it.

# Remaining work
- Full cross-validation, including the Transformer on spatial and random folds.
- Robustness, training size and ablation.
- Statistical tests and explainability.
- Final test, once.
