# Defence notes (for me)
Simple English. Every number comes from the files in `results/BXX-YY/`.

## The project in five sentences
1. At the end of day t, I predict the mean PM2.5 of day t+1 at the same station.
2. I compare a small Transformer with persistence (tomorrow = today), ElasticNet and XGBoost, on exactly the same samples.
3. On the final test, the RMSE is 5.24 for the Transformer, 5.37 for XGBoost, 5.37 for ElasticNet and 5.88 for persistence.
4. The gain over persistence is significant; the gain over the simple models is too small to matter in practice.
5. Past PM2.5 carries almost all the information, and all models miss the pollution peaks.

## What each module does
| Module | Role | Why this choice |
|---|---|---|
| `src/data_loader.py`, `src/audit.py` | read the source files, remove invalid rows, list every removal | the supplied merged file silently loses days without satellite data |
| `src/features.py` | builds samples (station, t, t+1), 14-day windows, tabular features | one function for all models, so the samples are identical |
| `src/preprocessing.py` | training median, scaling | fitted on training data only |
| `src/splits.py` | temporal, spatial and random folds; inner split | splits on dates or sites, never on rows |
| `src/models/transformer.py` | the network and its training loop | small, because the signal is short and simple |
| `src/train.py`, `src/runner.py` | nested search, refit with 3 seeds, scoring; parallel jobs that can restart | the outer fold is never used to choose something |
| `src/phase5.py` | final search, sensitivity, training size, ablation | uses development data only |
| `src/final_test.py` | freezes the settings, runs the test once, writes the lock | a second run is refused |
| `src/explain.py` | permutation importance and local cases | the same method for the three models |
| `src/horizon.py`, `src/shap_values.py` | optional: 3 and 7 days ahead; exact SHAP values | reuse the same folds and settings |
| `src/stats.py` | Wilcoxon, Holm, Diebold-Mariano, block permutation, stability | required tests plus tests that suit daily data |
| `src/errors.py` | errors by season, level, station; figures | shows what the average hides |
| `src/validate_outputs.py` | checks the nine CSV files | columns, vocabulary, five folds, averages |

## How to read the main figures
- **20, RMSE by fold:** lower is better. Fold 3 is high for all models because it contains most extreme values. In the right panel the scale is logarithmic.
- **21, test by month:** the three trained lines are almost together. Winter months are harder.
- **22, training size:** the lines are nearly flat, so more history helps little. The right panel has a very narrow scale: all points are between 8.59 and 8.64.
- **23, ablation:** right of the zero line = removing this group hurts. Only PM2.5 history is far to the right.
- **24, importance:** the left panel (PM2.5) and the right panel (other variables) have different scales.
- **25, errors:** the third panel shows the bias. Negative = the model predicts too low.
- **26, station map:** darker = larger error, bigger circle = more days.
- **27, local cases:** how far the prediction moves because of each variable, compared with its training average.
- **28, horizon and SHAP:** left and centre, the error grows with the number of days ahead. Right, the scale is logarithmic: PM2.5 is much larger than it looks.

## 25 likely questions
1. **Why a Transformer?** It is the method given to our group. It suits sequences with missing days, because a mask can hide them.
2. **Is it the best model?** It has the lowest RMSE in temporal validation, spatial validation and on the test. The gain over ElasticNet and XGBoost is about 0.14 µg/m³. On MAE it is not better than XGBoost.
3. **Is the difference significant?** Against persistence, yes. Against XGBoost, yes on RMSE. Against ElasticNet, not after Holm correction (p = 0.066 and 0.090). None of the two gains over the simple models reaches our practical threshold (0.50 µg/m³).
4. **Why is no Wilcoxon result significant?** With 5 folds the smallest possible two-sided p-value is 0.0625. The test cannot give less than 0.05.
5. **What is Holm correction?** When we make 6 comparisons, one can look good by chance. Holm makes the p-values stricter.
6. **What is the Diebold-Mariano test?** It compares the daily errors of two models and takes into account that neighbouring days are similar.
7. **Why not use the 20,456 test samples as independent?** Stations on the same day share the same weather. I average by day first.
8. **What is persistence?** Tomorrow = today. It is strong because PM2.5 changes slowly (autocorrelation 0.59 at one day).
9. **What is data leakage?** Using information that would not be known at prediction time. I test it: if I change all data after day t, the features do not change.
10. **What did your first version do wrong?** It used the predictors of the same day as the target. That is estimating today, not forecasting tomorrow. I rebuilt it.
11. **Why split by date and not randomly?** Neighbouring days are similar. A random split puts them on both sides. I keep the random split only as a diagnostic.
12. **Was the random split optimistic?** Not against the temporal folds: its RMSE was even higher. The folds contain different days, so this does not prove that random splitting is safe.
13. **What does nested validation mean?** The settings are chosen inside the training fold. The outer fold only gives the score.
14. **Why 15 trials and not 50?** I only had a CPU. The number was fixed before seeing the results, and it is the same for XGBoost and the Transformer.
15. **Why a 14-day window?** It had the lowest inner error (5.314, against 5.325 for 7 days and 5.336 for 30). The differences are tiny.
16. **How do you handle missing PM2.5?** I never fill it. The day is masked in the Transformer; the tabular models get the training median and a flag.
17. **Why keep days without satellite data?** They are 39 % of the data, and the pollution episodes above 100 µg/m³ are among them.
18. **Why keep extreme values that look like errors?** I cannot prove that they are errors. I report the RMSE by pollution level so that everybody can see their effect.
19. **Which variable matters most?** The past PM2.5. Without it, the RMSE of the Transformer rises by 1.88 µg/m³. Without gases, weather, AOD or calendar it changes by less than 0.1.
20. **So satellite data are useless?** For this task, with this data and one day ahead, they add almost nothing when a sensor exists. This does not mean that they are useless without sensors or for longer horizons.
21. **Why not show attention weights?** They show where the model looks, not what causes the result. Permutation importance is the same method for all models.
22. **Why does the model miss peaks?** Peaks are rare, and squared error pushes the prediction towards the average. Many peaks have no sign the day before.
23. **Can it be used for alerts?** Not alone. Above 25 µg/m³, persistence has a lower RMSE.
24. **What would you recommend?** Sensors first, then ElasticNet: almost the same error, trained in seconds. I did not test a model with the PM2.5 history alone; I only removed the other groups one at a time. The Transformer is interesting when there are more stations and a GPU.
25. **What would you do next?** A loss that gives more weight to polluted days, weather *forecasts* for t+1 as input, and a new search for the 3 and 7 day horizons.

## Optional parts: 4 more questions
26. **What happens 3 and 7 days ahead?** The error grows: the Transformer goes from 6.70 to 7.93 and 8.52 (RMSE, temporal folds). XGBoost is first at 3 days (7.89) and ElasticNet at 7 days (8.35). These differences are not significant.
27. **Why is there no final test for these horizons?** The test period had already been used once. I used temporal cross-validation only.
28. **What is SHAP?** It divides a prediction between the variables, as if they were players sharing a gain. I computed all 2,048 combinations of the 11 variables, so the values are exact. A removed variable is replaced by its training average (by 0 for the calendar and the missingness indicators of the Transformer, which are not scaled).
29. **Does SHAP agree with permutation importance?** On the main point, yes: past PM2.5 is first in all 15 models. For the Transformer it carries 53 % of the total effect, so the other variables move its prediction, but permutation and ablation show that they hardly improve it.

## Weak points: say them before the jury does
- Without fold 3, ElasticNet has a slightly lower temporal RMSE (5.48 against 5.53).
- In temporal validation, no model improves the MAE of persistence.
- At 3 and 7 days, the Transformer is not the best model. Its settings were not tuned again for these horizons.
- Only 5 folds and few extreme days.
- The exploratory analysis described the test period, and an abandoned early attempt computed the errors of two simple rules on it. I did not use this to choose a setting, and it is written in the report.
- The origin of some predictors and the dataset licence are not verified.
- With a log target, ElasticNet gives absurd values in one fold. I reported it and did not hide it.
- The final test was run before the importance analysis and the statistical tests, but none of them changed a setting.
