# Step 9. Model training and optimisation

## Methods
Four models on exactly the same samples: persistence (PM2.5 of tomorrow = today), ElasticNet, XGBoost and our **Transformer** (small encoder, absent days masked, calendar of the target day added before the output). Validation is nested: hyperparameters and the number of epochs are chosen on an inner validation set inside each training fold, then the model is refitted and the outer fold is scored once.

Search budget: 25 grid points for ElasticNet, 15 trials for XGBoost and for the Transformer, and at most 60 epochs with early stopping. The planned 50 trials were reduced to 15 because we only have a CPU. XGBoost and the Transformer are averaged over 3 seeds (42, 43, 44).

The input window was compared once, with a fixed Transformer, on inner validation data only. Mean inner RMSE: 7 days 5.325, 14 days 5.314, 30 days 5.336. The three are almost equal; we keep 14 days.

## Results
| RMSE | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean |
|---|---|---|---|---|---|---|
| Persistence | 4.87 | 6.31 | 14.95 | 4.84 | 7.79 | 7.75 |
| ElasticNet | 4.66 | 5.96 | 12.15 | 4.44 | 6.86 | 6.82 |
| XGBoost | 5.16 | 6.00 | 11.60 | 4.41 | 6.81 | 6.80 |
| Transformer | 4.73 | 6.12 | 11.38 | 4.54 | 6.73 | 6.70 |


| mean of 5 temporal folds | rmse | mae | r2 | mase | smape | mape |
|---|---|---|---|---|---|---|
| Persistence | 7.749 | 3.241 | 0.214 | 1 | 36.042 | 50.378 |
| ElasticNet | 6.816 | 3.241 | 0.385 | 1.004 | 40.323 | 104.086 |
| XGBoost | 6.796 | 3.23 | 0.384 | 1.003 | 40.058 | 102.739 |
| Transformer | 6.703 | 3.214 | 0.398 | 1 | 40.795 | 87.22 |


| RMSE, mean ± std of 5 folds | temporal | spatial | random (diagnostic) |
|---|---|---|---|
| Persistence | 7.75 ± 4.20 | 8.26 ± 2.83 | 8.57 ± 1.22 |
| ElasticNet | 6.82 ± 3.14 | 7.09 ± 1.95 | 7.26 ± 0.70 |
| XGBoost | 6.80 ± 2.83 | 7.02 ± 1.91 | 6.97 ± 0.70 |
| Transformer | 6.70 ± 2.77 | 6.92 ± 1.77 | 7.05 ± 0.57 |


![RMSE by temporal fold, and RMSE by pollution level](../figures/20_cv_results.png)

Cost of the search and training on our CPU (5 jobs in parallel; time when the PC was asleep may be included in the search time):

| model | trials per fold | search per fold (min) | one fit (s) |
|---|---|---|---|
| ElasticNet | 25 | 0.0 | 0.1 |
| XGBoost | 15 | 2.6 | 2.8 |
| Transformer | 15 | 46.2 | 190.5 |


## Interpretation
- **Temporal validation:** lowest mean RMSE for **Transformer** (6.70 µg/m³). Transformer 6.70, XGBoost 6.80, persistence 7.75. The Transformer is 13.5 % better than persistence.
- **The three trained models are very close.** The best model by fold is: ElasticNet in folds 1, 2; XGBoost in fold 4; Transformer in folds 3, 5. Without fold 3, the mean RMSE is 5.53 for the Transformer, 5.48 for ElasticNet and 5.59 for XGBoost. No statistical test has been run yet, so we do not claim that one is superior.
- **MAE hardly improves on persistence in time:** 3.21 against 3.24 (MASE 1.00, where 1 means equal to persistence).
- **New stations (spatial folds):** lowest RMSE for Transformer (6.92). Transformer 6.92, XGBoost 7.02, ElasticNet 7.09, persistence 8.26. The new station still gives its own past PM2.5, so this measures transfer to a new *instrumented* station.
- Random folds are a diagnostic only, because neighbouring days and stations are in both training and validation. RMSE(random) minus RMSE(temporal): Persistence +0.82, ElasticNet +0.45, XGBoost +0.17, Transformer +0.34. The folds contain different days, so this difference mixes leakage and difficulty.
- Days above 50 µg/m³ are badly predicted by every model (RMSE 104 to 117). These few days, partly likely sensor errors, dominate RMSE.
- MAPE is very high for all models because many PM2.5 values are close to zero. It should not be used to rank them.
- Fold 3 (March 2021 to June 2022) is much harder for all models, because it contains 37 of the 54 values above 100 µg/m³ (step 3).

## Decisions
| Decision | Reason |
|---|---|
| Same folds, samples, metrics and seeds for every model | a fair comparison |
| Report RMSE by pollution level | the average hides the errors on polluted days |

# Step 10. Final evaluation

**NOT RUN.** The test period (target dates from 2024-12-13) is used only once, after all model settings are frozen.

Transparency: the exploratory analysis describes the test period (levels, new stations), and an abandoned early attempt computed the errors of two simple rules on it (persistence and a 7-day mean). These facts were not used to choose any model setting.

# Next: milestone 3
- Robustness, training size and ablation.
- Statistical tests.
- Explainability and error analysis.
