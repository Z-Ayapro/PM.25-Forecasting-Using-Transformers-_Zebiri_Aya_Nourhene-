# Step 7. Imputation and transformations

## Methods
Median imputation and standardisation are fitted on the training samples of each fold, then applied unchanged. In the Transformer, days without a PM2.5 record are masked. In tabular models, a missing history value gets the training median and a flag. A channel absent or constant in training stays neutral.

## Results
Spearman correlations of the gases in each temporal training fold (empty = no gas data):

| pair | fold1 | fold2 | fold3 | fold4 | fold5 | range |
|---|---|---|---|---|---|---|
| NO2~CO |  | 0.206 | 0.178 | 0.129 | 0.142 | 0.077 |
| NO2~O3 |  | -0.032 | 0.005 | -0.04 | 0.02 | 0.06 |
| CO~O3 |  | 0.343 | 0.336 | 0.324 | 0.368 | 0.044 |
| NO2~temperature_celsius |  | -0.012 | -0.106 | -0.071 | -0.019 | 0.094 |
| NO2~season_cos |  | -0.018 | 0.048 | 0.025 | -0.04 | 0.088 |
| CO~temperature_celsius |  | -0.503 | -0.556 | -0.347 | -0.354 | 0.208 |
| CO~season_cos |  | 0.372 | 0.402 | 0.184 | 0.194 | 0.218 |
| O3~temperature_celsius |  | -0.228 | -0.232 | -0.312 | -0.314 | 0.085 |
| O3~season_cos |  | -0.069 | -0.068 | 0.003 | -0.045 | 0.072 |

## Interpretation
The gases are only weakly related to each other and are usually missing together. KNN imputation would have no useful information.

## Decisions
| Decision | Reason |
|---|---|
| Training median + indicators | simple, and no future information |
| `knn_imputer` ablation skipped | see interpretation |
