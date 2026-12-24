# Step 5. Data preparation

## Methods
Target: PM2.5 on day t+1. One sample is (station, day t, day t+1). It is eligible if PM2.5 is valid on both days. All models use exactly the same samples.

## Results
| partition | samples | first_target | last_target | stations | pct_with_satellite |
|---|---|---|---|---|---|
| development | 50403 | 2016-11-22 | 2024-12-11 | 86 | 60.6 |
| gap | 51 | 2024-12-12 | 2024-12-12 | 51 | 47.1 |
| test | 20456 | 2024-12-13 | 2026-04-16 | 79 | 60.6 |

Days excluded because the next day has no valid PM2.5: 6,332 of 77,242.

| year | valid_days | excluded_no_next_day |
|---|---|---|
| 2016 | 304 | 43 |
| 2017 | 2761 | 360 |
| 2018 | 1600 | 295 |
| 2019 | 4218 | 615 |
| 2020 | 4943 | 472 |
| 2021 | 7361 | 1396 |
| 2022 | 8875 | 1593 |
| 2023 | 10180 | 448 |
| 2024 | 16919 | 524 |
| 2025 | 15946 | 436 |
| 2026 | 4135 | 150 |

## Interpretation
The rule removes few days. By station and year: `auxiliary/sample_exclusions.csv`.

## Decisions
| Decision | Reason |
|---|---|
| Use all valid PM2.5 days, also without satellite data | keeps pollution episodes and longer histories |
| Predictors: PM2.5 history, AOD, gases, weather, missingness indicators, calendar | available at the end of day t |
| Station, site, coordinates and sample identifiers are metadata only | needed for splitting and tracing, not for predicting |
