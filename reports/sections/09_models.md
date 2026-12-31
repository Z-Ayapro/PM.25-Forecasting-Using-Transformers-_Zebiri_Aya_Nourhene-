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


Figure 1 shows the RMSE of each fold and the RMSE by pollution level.

![Figure 1. Temporal validation: RMSE by fold (left) and by observed PM2.5 level, folds pooled (right)](../../figures/20_cv_results.png)

Cost of the search and training on our CPU (5 jobs in parallel; time when the PC was asleep may be included in the search time):

| model | trials per fold | search per fold (min) | one fit (s) |
|---|---|---|---|
| ElasticNet | 25 | 0.0 | 0.1 |
| XGBoost | 15 | 2.6 | 2.8 |
| Transformer | 15 | 46.2 | 190.5 |


## Interpretation
- **Temporal validation:** lowest mean RMSE for **Transformer** (6.70 µg/m³). Transformer 6.70, XGBoost 6.80, persistence 7.75. The Transformer is 13.5% better than persistence.
- **The three trained models are very close.** The best model by fold is: ElasticNet in folds 1, 2; XGBoost in fold 4; Transformer in folds 3, 5. Without fold 3, the mean RMSE is 5.53 for the Transformer, 5.48 for ElasticNet and 5.59 for XGBoost. No statistical test has been run yet, so we do not claim that one is superior.
- **MAE hardly improves on persistence in time:** 3.21 against 3.24 (MASE 1.00, where 1 means equal to persistence).
- **New stations (spatial folds):** lowest RMSE for Transformer (6.92). Transformer 6.92, XGBoost 7.02, ElasticNet 7.09, persistence 8.26. The new station still gives its own past PM2.5, so this measures transfer to a new *instrumented* station.
- Random folds are a diagnostic only, because neighbouring days and stations are in both training and validation. RMSE(random) minus RMSE(temporal): Persistence +0.82, ElasticNet +0.45, XGBoost +0.17, Transformer +0.34. The folds contain different days, so this difference mixes leakage and difficulty.
- Days above 50 µg/m³ are badly predicted by every model (RMSE 104 to 117). These few days, partly likely sensor errors, dominate RMSE.
- **The panel by level describes the temporal validation, not the final test.** Between 25 and 50 µg/m³ the order is different: here the Transformer has the lowest RMSE and persistence the highest (13.9 against 16.4), while on the final test persistence has the lowest (12.6 against 13.1).
- MAPE is very high for all models because many PM2.5 values are close to zero. It should not be used to rank them.
- Fold 3 (March 2021 to June 2022) is much harder for all models, because it contains 37 of the 54 values above 100 µg/m³ (step 3).

## Decisions
| Decision | Reason |
|---|---|
| Same folds, samples, metrics and seeds for every model | a fair comparison |
| Report RMSE by pollution level | the average hides the errors on polluted days |

# Step 10. Final evaluation

## Methods
One last search on the whole development set (inner temporal split) gave one configuration per model. These settings were frozen and committed. Each model was then trained on all development data and scored **once** on the test period, on 2026-12-25. A lock file refuses a second run.

- ElasticNet: alpha = 0.01, l1_ratio = 0.9
- XGBoost: n_estimators = 200, learning_rate = 0.01, max_depth = 3, subsample = 0.7
- Transformer: d_model = 32, num_heads = 4, num_layers = 1, dropout = 0.0, learning_rate = 0.001, 3 epochs

## Results
| test, mean over seeds | rmse | mae | r2 | mase | smape | mape |
|---|---|---|---|---|---|---|
| Persistence | 5.878 | 3.626 | 0.374 | 1 | 38.696 | 57.837 |
| ElasticNet | 5.374 | 3.518 | 0.476 | 0.97 | 37.523 | 73.917 |
| XGBoost | 5.372 | 3.499 | 0.477 | 0.965 | 37.367 | 73.783 |
| Transformer | 5.235 | 3.502 | 0.503 | 0.966 | 37.483 | 73.92 |


| RMSE | Persistence | ElasticNet | XGBoost | Transformer | samples |
|---|---|---|---|---|---|
| whole test | 5.88 | 5.37 | 5.37 | 5.24 | 20,456 |
| year 2025 | 5.56 | 4.98 | 4.91 | 4.86 | 15,511 |
| without Gibraltar | 5.77 | 5.29 | 5.21 | 5.12 | 20,394 |


| RMSE by observed PM2.5 | Persistence | ElasticNet | XGBoost | Transformer |
|---|---|---|---|---|
| below 10 | 4.50 | 3.68 | 3.66 | 4.00 |
| 10 to 25 | 6.10 | 4.74 | 4.52 | 4.43 |
| 25 to 50 | 12.59 | 14.89 | 14.91 | 13.11 |
| above 50 | 32.57 | 38.15 | 41.70 | 38.42 |


Figure 2 shows how the error changes from month to month.

![Figure 2. Final test: RMSE of the four models for each month](../../figures/21_final_test_by_month.png)

## Interpretation
- **Final test (once, 20,456 samples from 2024-12-13):** RMSE Transformer 5.24, XGBoost 5.37, ElasticNet 5.37, Persistence 5.88. The best model is **Transformer**; the Transformer is number 1 of 4 and 10.9% better than persistence. MAE: Transformer 3.50, persistence 3.63.
- **Polluted days are the weak point.** Lowest RMSE by observed level: below 10: XGBoost; 10 to 25: Transformer; 25 to 50: Persistence; above 50: Persistence. For the Transformer, the RMSE is 38.4 above 50 µg/m³, against 32.6 for persistence. The models should not be used alone to warn about pollution peaks.
- The RMSE changes with the seed by a standard deviation of 0.030 for the Transformer and 0.002 for XGBoost.
- The test period includes stations that do not exist in the development data, such as Gibraltar, where values are unusual. This is why the results are also given without it.
- These differences have not been tested statistically yet (milestone 3).

Transparency: the exploratory analysis describes the test period (levels, new stations), and an abandoned early attempt computed the errors of two simple rules on it (persistence and a 7-day mean). These facts were not used to choose any model setting.

# Next: milestone 3
- Robustness, training size and ablation.
- Statistical tests.
- Explainability and error analysis.
