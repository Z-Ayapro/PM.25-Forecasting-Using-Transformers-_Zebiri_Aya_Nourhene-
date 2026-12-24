# Step 6. Splits

## Methods
Test: target dates from 2024-12-13. Temporal (primary): `TimeSeriesSplit(5, gap=1)` on unique dates. Spatial: `GroupKFold(5)` on sites, so close devices stay together. Random 5-fold (seed 42): diagnostic only.

## Results
Temporal:

| fold | n_train | n_validation | train_to | validation_from | validation_to | stations_validation | stations_validation_unseen | median_train | median_validation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3406 | 3499 | 2018-08-06 | 2018-08-08 | 2019-11-11 | 18 | 1 | 8.24 | 7.79 |
| 2 | 6897 | 6053 | 2019-11-08 | 2019-11-12 | 2021-03-07 | 24 | 6 | 8 | 5.68 |
| 3 | 12945 | 9029 | 2021-03-06 | 2021-03-08 | 2022-06-15 | 40 | 20 | 6.95 | 7.75 |
| 4 | 21982 | 10693 | 2022-06-14 | 2022-06-16 | 2023-10-25 | 49 | 13 | 7.24 | 8.38 |
| 5 | 32648 | 17719 | 2023-10-24 | 2023-10-26 | 2024-12-11 | 67 | 28 | 7.7 | 8.06 |

Spatial:

| fold | n_train | n_validation | stations_train | stations_validation | median_train | median_validation | sharing_satellite_point_with_training |
|---|---|---|---|---|---|---|---|
| 1 | 40347 | 10056 | 70 | 16 | 7.57 | 9 | 1 |
| 2 | 40354 | 10049 | 61 | 25 | 7.42 | 9.52 | 1 |
| 3 | 40292 | 10111 | 70 | 16 | 8.14 | 6.71 | 2 |
| 4 | 40308 | 10095 | 73 | 13 | 8.05 | 6.82 | 4 |
| 5 | 40311 | 10092 | 70 | 16 | 7.99 | 7.36 | 2 |

Inner validation inside each temporal training fold (used for tuning and early stopping):

| fold | inner_validation_15pct_of_dates | inner_validation_15pct_of_samples | starts |
|---|---|---|---|
| 1 | 254 | 513 | 2018-03-12 |
| 2 | 949 | 1038 | 2019-06-17 |
| 3 | 2866 | 1955 | 2020-10-15 |
| 4 | 6285 | 3320 | 2022-01-21 |
| 5 | 9060 | 4905 | 2023-05-23 |

## Interpretation
- Every temporal fold passes the size rule (1,000 training and 500 validation samples).
- Temporal validation also contains stations never seen in training, because the network grew. It measures both effects together.
- In spatial validation, an unseen station still uses its own past PM2.5. This measures transfer to a new *instrumented* station. Some validation stations share a satellite point with training stations.
- Fold 1 is the weakest: 3,406 training samples and no gas data at all in training.

## Decisions
| Decision | Reason |
|---|---|
| Group by site, not by single station | stricter against leakage |
| Leave out target date 2024-12-12 | gap before the test period |
