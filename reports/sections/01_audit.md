# Step 1. Checking and understanding the data

## Methods
We work from the two source files (`pm25.csv`, `gee_features_daily.csv`) and check that joining them gives the supplied `combined_gee_pm25.csv`. A station is one coordinate pair, because names are not unique. Each station is matched to its nearest satellite point, at most 0.25° away.

## Results
After cleaning: **77,242 station-days, 108 stations, 85 sites** (devices less than 1 km apart form one site), from 2016-11-21 to 2026-04-16. Latitude 36.14 to 43.53, longitude -5.66 to 9.14: all in the western Mediterranean region.

| step | rows removed | rows left |
|---|---|---|
| raw rows | 0 | 88041 |
| exact duplicates | 0 | 88041 |
| duplicate station and date | 563 | 87478 |
| missing PM2.5 | 0 | 87478 |
| PM2.5 <= 0 | 2093 | 85385 |
| PM2.5 >= 500 | 19 | 85366 |
| station excluded: no satellite point within 0.25 deg | 8061 | 77305 |
| station excluded: fewer than 30 valid days | 63 | 77242 |

| variable | family | type | unit | min | median | mean | max | skewness |
|---|---|---|---|---|---|---|---|---|
| pm25 | Target | numeric | µg/m³ | 0.00666667 | 7.94118 | 9.5212 | 484.981 | 14.7843 |
| AOD | AOD | numeric | dimensionless | 0 | 0.1275 | 0.14768 | 5.475 | 7.27208 |
| NO2 | NO2 | numeric | mol/m² | 2.2684e-05 | 8.71669e-05 | 9.24262e-05 | 0.00048314 | 2.0847 |
| CO | CO | numeric | mol/m² | 0.0130575 | 0.0315356 | 0.0317238 | 0.0976131 | 1.46013 |
| O3 | O3 | numeric | mol/m² | 0.103899 | 0.140975 | 0.14416 | 0.229322 | 1.16462 |
| temperature_celsius | Meteorological | numeric | °C | -1.27905 | 18.3159 | 18.1501 | 34.8658 | -0.103124 |
| pressure_mb | Meteorological | numeric | hPa | 930.317 | 997.471 | 994.109 | 1033.66 | -1.09425 |
| wind_u | Meteorological | numeric | m/s | -11.0987 | 0.246419 | 0.395686 | 9.66165 | -0.173154 |
| wind_v | Meteorological | numeric | m/s | -10.86 | 0.0263964 | -0.234451 | 8.48638 | -1.35222 |

Provenance:

| check | result | status |
|---|---|---|
| merged file = inner join of pm25.csv and gee_features_daily.csv on date + exact coordinates | 41718 joined rows vs 41718 | proven |
| satellite file: rows with missing AOD | 0 | proven |
| satellite file: calendar days without any row | 1031 of 3424 | proven |
| satellite rows present, share of 100 points x days (%) | 48.0 | proven |
| rows without AOD were dropped upstream (explains ~50 % coverage) | consistent with the three lines above | hypothesis |
| first date with NO2 / CO / O3 | 2018-09-16 / 2018-09-16 / 2018-11-11 | proven; compatible with Sentinel-5P (launched October 2017) |
| gas values missing after first O3 date | 0 | proven; zero cloud gaps suggests gap filling or dropped rows (hypothesis) |
| rows where NO2/CO indicators differ from O3 | 0 / 311 | proven |
| station-days sharing all four weather values with another station (%) | 51.4 | proven |
| satellite points with distinct weather series | 47 | proven |
| station names used by several coordinates | Barcelona (3), LA ALJORRA (2), MOLINA DE SEGURA (2), MOMPEAN (2), SAN BASILIO (2), Viladecavalls (2) | proven |
| negative PM2.5 values other than -999 | 569, minimum -956.8 | daily means that include hourly -999 codes (hypothesis) |

Regression checks against Milestone 1 (merged file, Milestone 1 rules):

| check | recomputed | milestone1 |
|---|---|---|
| raw rows / columns / names | 41718 / 15 / 94 | 41718 / 15 / 94 |
| exact / station+date duplicates | 0 / 2 | 0 / 2 |
| PM2.5 <= 0 / >= 500 | 727 / 8 | 727 / 8 |
| clean rows / stations | 40981 / 91 | 40981 / 91 |
| missing NO2 / CO / O3 (%) | 5.8 / 5.8 / 5.9 | 5.9 / 5.9 / 5.9 |
| rows exactly 1 day apart (%) | 67 | 67 |
| mean coverage (%) | 49 | 50 |
| median / mean / max | 7.8 / 9.5 / 485 | 7.9 / 9.5 / 485 |
| skewness | 17.8 | 17.8 |
| mean lag-1 ACF, Milestone 1 formula (statsmodels conservative, shrunk by gaps) | 0.38 | 0.38 |
| mean lag-1 ACF, row lag | 0.48 | - |
| mean lag-1 ACF, calendar lag | 0.60 | - |

![Station map](../figures/10_station_map.png)

## Interpretation
- The merged file is an exact inner join. It keeps only days with a satellite row, so it silently removes many valid PM2.5 days.
- The satellite file never contains a missing AOD, but many days have no row at all. The most likely explanation is that cloudy days were dropped before we received the data. This is a hypothesis.
- Gas values start after the Sentinel-5P launch, so their dates are plausible. The exact product and processing are unknown.
- Many stations share the same weather pixel, so they are not independent in spatial validation.
- All Milestone 1 counts are reproduced (the remaining differences are at most 1 in the last digit, probably rounding). The lag-1 autocorrelation of 0.38 came from an estimator that is pulled towards zero when days are missing. On true calendar lags it is much higher (table above).
- Milestone 1 used predictors of the same day as the target. That is nowcasting, so it was not reused.

## Decisions
| Decision | Reason |
|---|---|
| Station = coordinates, name = label only | several names have more than one coordinate pair |
| Drop stations with no satellite point within 0.25° | protocol §5.3.4 |
| Drop stations with fewer than 30 valid days | too few days to describe a station |
| No input is derived from the target of day t+1 | checked by the leakage tests of phase 2 (NOT RUN yet) |

Per-station dates, intervals and coverage: `Exploratory_temporal.csv` and `auxiliary/stations.csv`. The licence must be read on the dataset page: NOT VERIFIED.
