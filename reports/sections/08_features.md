# Step 8. Feature engineering

## Methods
All features come from the 14 days ending on day t. Absent days are never bridged. The table gives the Spearman correlation with next-day PM2.5 in each temporal training fold. It is descriptive: no feature was selected with it.

## Results
| feature | pct_absent | fold1 | fold2 | fold3 | fold4 | fold5 | mean | same_sign_in_all_folds |
|---|---|---|---|---|---|---|---|---|
| pm25__lag0 | 0 | 0.736 | 0.773 | 0.802 | 0.787 | 0.78 | 0.776 | True |
| pm25__lag1 | 8.682 | 0.551 | 0.62 | 0.659 | 0.648 | 0.647 | 0.625 | True |
| pm25__lag2 | 10.097 | 0.459 | 0.542 | 0.593 | 0.574 | 0.578 | 0.549 | True |
| pm25__lag3 | 10.581 | 0.421 | 0.501 | 0.559 | 0.539 | 0.547 | 0.513 | True |
| pm25__lag4 | 11.704 | 0.377 | 0.454 | 0.524 | 0.513 | 0.522 | 0.478 | True |
| pm25__lag5 | 12.587 | 0.368 | 0.428 | 0.505 | 0.499 | 0.503 | 0.461 | True |
| pm25__lag6 | 12.245 | 0.34 | 0.397 | 0.481 | 0.475 | 0.479 | 0.435 | True |
| pm25__diff1 | 8.682 | 0.251 | 0.229 | 0.239 | 0.224 | 0.207 | 0.23 | True |
| pm25__mean3 | 0 | 0.666 | 0.721 | 0.746 | 0.73 | 0.728 | 0.718 | True |
| pm25__std3 | 3.694 | 0.292 | 0.355 | 0.443 | 0.402 | 0.359 | 0.37 | True |
| pm25__max3 | 0 | 0.63 | 0.683 | 0.713 | 0.692 | 0.687 | 0.681 | True |
| pm25__mean7 | 0 | 0.612 | 0.67 | 0.703 | 0.686 | 0.686 | 0.671 | True |
| pm25__std7 | 0.97 | 0.338 | 0.414 | 0.484 | 0.436 | 0.384 | 0.411 | True |
| pm25__max7 | 0 | 0.558 | 0.61 | 0.644 | 0.619 | 0.61 | 0.608 | True |
| pm25__mean14 | 0 | 0.552 | 0.607 | 0.665 | 0.651 | 0.65 | 0.625 | True |
| pm25__std14 | 0.573 | 0.374 | 0.427 | 0.499 | 0.448 | 0.394 | 0.428 | True |
| pm25__max14 | 0 | 0.5 | 0.541 | 0.599 | 0.568 | 0.553 | 0.552 | True |
| pm25__ndays7 | 0 | -0.046 | 0.05 | 0.031 | 0.031 | 0.045 | 0.022 | False |
| AOD__lag0 | 39.381 | 0.007 | -0.021 | 0.046 | 0.058 | 0.081 | 0.034 | False |
| AOD__lag1 | 44.763 | -0.083 | -0.075 | -0.006 | 0.006 | 0.03 | -0.026 | False |
| AOD__mean7 | 9.236 | -0.092 | -0.077 | -0.01 | 0.007 | 0.028 | -0.029 | False |
| NO2__lag0 | 43.359 |  | 0.321 | 0.33 | 0.262 | 0.25 | 0.291 | True |
| NO2__lag1 | 48.112 |  | 0.264 | 0.26 | 0.201 | 0.199 | 0.231 | True |
| NO2__mean7 | 14.789 |  | 0.274 | 0.246 | 0.185 | 0.196 | 0.225 | True |
| CO__lag0 | 43.359 |  | 0.163 | 0.099 | 0.048 | 0.002 | 0.078 | True |
| CO__lag1 | 48.112 |  | 0.136 | 0.089 | 0.038 | -0.007 | 0.064 | False |
| CO__mean7 | 14.789 |  | 0.12 | 0.112 | 0.028 | -0.005 | 0.064 | False |
| O3__lag0 | 43.438 |  | -0.094 | -0.055 | -0.049 | -0.096 | -0.073 | True |
| O3__lag1 | 48.144 |  | -0.059 | -0.004 | -0.007 | -0.066 | -0.034 | True |
| O3__mean7 | 14.922 |  | -0.054 | 0.027 | 0.009 | -0.043 | -0.015 | False |
| temperature_celsius__lag0 | 39.381 | -0.202 | -0.204 | -0.179 | -0.138 | -0.018 | -0.148 | True |
| temperature_celsius__lag1 | 44.763 | -0.213 | -0.204 | -0.159 | -0.136 | -0.015 | -0.145 | True |
| temperature_celsius__mean7 | 9.236 | -0.164 | -0.176 | -0.16 | -0.113 | -0.009 | -0.124 | True |
| pressure_mb__lag0 | 39.381 | 0.19 | 0.237 | 0.188 | 0.171 | 0.154 | 0.188 | True |
| pressure_mb__lag1 | 44.763 | 0.169 | 0.234 | 0.174 | 0.167 | 0.152 | 0.179 | True |
| pressure_mb__mean7 | 9.236 | 0.131 | 0.2 | 0.156 | 0.144 | 0.136 | 0.153 | True |
| wind_u__lag0 | 39.381 | 0.044 | 0.024 | -0.072 | -0.113 | -0.111 | -0.045 | False |
| wind_u__lag1 | 44.763 | 0.117 | 0.07 | -0.04 | -0.081 | -0.094 | -0.006 | False |
| wind_u__mean7 | 9.236 | 0.104 | 0.091 | -0.02 | -0.064 | -0.077 | 0.007 | False |
| wind_v__lag0 | 39.381 | -0.13 | -0.123 | -0.068 | 0.006 | 0.062 | -0.051 | False |
| wind_v__lag1 | 44.763 | -0.185 | -0.176 | -0.112 | -0.055 | 0.009 | -0.104 | False |
| wind_v__mean7 | 9.236 | -0.235 | -0.25 | -0.183 | -0.076 | 0.002 | -0.148 | False |
| satellite_missing__lag0 | 0 | 0.007 | -0.019 | -0.04 | -0.053 | -0.034 | -0.028 | False |
| NO2_CO_missing__lag0 | 0 |  | 0.011 | 0.031 | -0.02 | -0.021 | 0 | False |
| O3_missing__lag0 | 0 |  | 0.009 | 0.032 | -0.02 | -0.021 | -0 | False |
| calendar__sin | 0 | -0.048 | -0.001 | 0.101 | 0.067 | 0.024 | 0.029 | False |
| calendar__cos | 0 | 0.099 | 0.125 | 0.056 | 0.089 | 0.027 | 0.079 | True |

## Interpretation
- PM2.5 today is the strongest feature (0.78), then the 3-day and 7-day means (0.72 and 0.67).
- Among the other predictors, NO2 (0.29) and pressure (0.19) are the most stable. AOD is close to zero (0.03) and changes sign between folds.

## Decisions
| Feature | Reason |
|---|---|
| PM2.5 lags 0-6, change from yesterday | autocorrelation |
| Mean, standard deviation and maximum over 3, 7 and 14 days; number of measured days | recent level, variability, and how reliable they are |
| Other predictors: today, yesterday, 7-day mean | the 7-day mean is missing much less often than the value of today |
| Sine and cosine of the day of year | known in advance; seasonality |

The usefulness of each group is measured by the ablation study (milestone 3, `ablation.csv`).
