# Step 2. Missing values

## Methods
Counts by variable, station and month. PM2.5 is never imputed. A missing satellite row (all predictors absent) is separated from a missing gas value inside an existing row.

## Results
| variable | n_total | n_missing | pct_missing |
|---|---|---|---|
| pm25 | 77242 | 0 | 0 |
| AOD | 77242 | 30351 | 39.3 |
| NO2 | 77242 | 32758 | 42.4 |
| CO | 77242 | 32758 | 42.4 |
| O3 | 77242 | 32799 | 42.5 |
| temperature_celsius | 77242 | 30351 | 39.3 |
| pressure_mb | 77242 | 30351 | 39.3 |
| wind_u | 77242 | 30351 | 39.3 |
| wind_v | 77242 | 30351 | 39.3 |

| PM2.5 level (µg/m³) | station-days | with satellite row (%) |
|---|---|---|
| <10 | 48702 | 61.6 |
| 10-25 | 26066 | 59.4 |
| 25-50 | 2260 | 57.3 |
| >50 | 214 | 57.9 |

Share of station-days without a satellite row, by station: median 38%, from 19% to 70%. Missing days between the first and last PM2.5 record of a station: 18% on average.

Figure 1 shows when each variable is missing, and Figure 2 shows on which days each station measured PM2.5.

![Figure 1. Missing values by period](../../figures/03_missingness.png)

![Figure 2. PM2.5 coverage by station](../../figures/04_station_coverage.png)

## Interpretation
- When a satellite row exists, AOD and weather are always present. Gases are missing only at the beginning of the record (before 2018-09-16 for NO2 and CO, 2018-11-11 for O3), so this is structural, not random.
- Satellite coverage falls only slightly on polluted days. But for the 5 likely-episode station-days above 100 µg/m³, 5 have no satellite row. Working only on days with satellite data would hide these events from the model.

## Decisions
| Variable | Decision | Reason |
|---|---|---|
| PM2.5 | keep valid days, never impute | instructor's rule |
| NO2, CO, O3 | median of the training fold + indicators | structural missingness; no forward-fill |
| Indicators | one for NO2 and CO, a second one for O3 | the first two are identical, O3 starts later |
| AOD and weather | median of the training fold + satellite-row indicator | days without satellite data are kept, so pollution episodes are not lost |
