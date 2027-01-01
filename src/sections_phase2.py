"""Writes reports/sections/05-08 (instructor steps 5-8) from saved result files."""
import pandas as pd
from src import config as C
from src.sections_phase1 import read, table


def main():
    p, E, T, K, R, H, I = (read(f + ".csv") for f in ("partitions", "sample_exclusions", "fold_table", "gas_correlation_by_fold", "feature_evidence", "spatial_shared_points", "inner_split_options")); y = E.groupby("year")[["valid_days", "excluded_no_next_day"]].sum().reset_index(); r = R.set_index("feature")["mean"]; f1 = T[(T.scheme == "temporal") & (T.fold == 1)].iloc[0]
    S = {}
    S["05_preparation"] = f"""# Step 5. Data preparation

## Methods
Target: PM2.5 on day t+1. One sample is (station, day t, day t+1). It is eligible if PM2.5 is valid on both days. All models use exactly the same samples.

## Results
{table(p)}
Days excluded because the next day has no valid PM2.5: {E.excluded_no_next_day.sum():,} of {E.valid_days.sum():,}.

{table(y)}
## Interpretation
The rule removes few days. By station and year: `auxiliary/sample_exclusions.csv`.

## Decisions
| Decision | Reason |
|---|---|
| Use all valid PM2.5 days, also without satellite data | keeps pollution episodes and longer histories |
| Predictors: PM2.5 history, AOD, gases, weather, missingness indicators, calendar | available at the end of day t |
| Station, site, coordinates and sample identifiers are metadata only | needed for splitting and tracing, not for predicting |
"""
    c = ["fold", "n_train", "n_validation", "train_to", "validation_from", "validation_to", "stations_validation", "stations_validation_unseen", "median_train", "median_validation"]
    S["06_splits"] = f"""# Step 6. Splits

## Methods
Test: target dates from {C.TEST_START}. Temporal (primary): `TimeSeriesSplit(5, gap=1)` on unique dates. Spatial: `GroupKFold(5)` on sites, so close devices stay together. Random 5-fold (seed 42): diagnostic only.

## Results
Temporal:

{table(T[T.scheme == 'temporal'][c])}
Spatial:

{table(T[T.scheme == 'spatial'][['fold', 'n_train', 'n_validation', 'stations_train', 'stations_validation', 'median_train', 'median_validation']].merge(H[['fold', 'sharing_satellite_point_with_training']]))}
Inner validation inside each temporal training fold (used for tuning and early stopping):

{table(I)}
## Interpretation
- {'Every temporal fold passes' if T[T.scheme == 'temporal'].size_rule_ok.all() else 'Some temporal folds FAIL'} the size rule (1,000 training and 500 validation samples).
- Temporal validation also contains stations never seen in training, because the network grew. It measures both effects together.
- In spatial validation, an unseen station still uses its own past PM2.5. This measures transfer to a new *instrumented* station. Some validation stations share a satellite point with training stations.
- Fold 1 is the weakest: {f1.n_train:,} training samples and no gas data at all in training.

## Decisions
| Decision | Reason |
|---|---|
| Group by site, not by single station | stricter against leakage |
| Leave out target date 2024-12-12 | gap before the test period |
"""
    S["07_imputation"] = f"""# Step 7. Imputation and transformations

## Methods
Median imputation and standardisation are fitted on the training samples of each fold, then applied unchanged. In the Transformer, days without a PM2.5 record are masked. In tabular models, a missing history value gets the training median and a flag. A channel absent or constant in training stays neutral.

## Results
Spearman correlations of the gases in each temporal training fold (empty = no gas data):

{table(K)}
## Interpretation
The gases are only weakly related to each other and are usually missing together. KNN imputation would have no useful information.

## Decisions
| Decision | Reason |
|---|---|
| Training median + indicators | simple, and no future information |
| `knn_imputer` ablation skipped | see interpretation |
"""
    S["08_features"] = f"""# Step 8. Feature engineering

## Methods
All features come from the 14 days ending on day t. Absent days are never bridged. The table gives the Spearman correlation with next-day PM2.5 in each temporal training fold. It is descriptive: no feature was selected with it.

## Results
{table(R)}
## Interpretation
- PM2.5 today is the strongest feature ({r['pm25__lag0']:.2f}), then the 3-day and 7-day means ({r['pm25__mean3']:.2f} and {r['pm25__mean7']:.2f}).
- Among the other predictors, NO2 ({r['NO2__lag0']:.2f}) and pressure ({r['pressure_mb__lag0']:.2f}) are the most stable. AOD is close to zero ({r['AOD__lag0']:.2f}) and changes sign between folds.

## Decisions
| Feature | Reason |
|---|---|
| PM2.5 lags 0-6, change from yesterday | autocorrelation |
| Mean, standard deviation and maximum over 3, 7 and 14 days; number of measured days | recent level, variability, and how reliable they are |
| Other predictors: today, yesterday, 7-day mean | the 7-day mean is missing much less often than the value of today |
| Sine and cosine of the day of year | known in advance; seasonality |

The usefulness of each group is measured by the ablation study (milestone 3, `ablation.csv`).
"""
    (C.ROOT / "reports/sections").mkdir(parents=True, exist_ok=True)
    for k, v in S.items(): (C.ROOT / f"reports/sections/{k}.md").write_text(v, encoding="utf-8")
    print("sections ok")
