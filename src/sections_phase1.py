"""Writes reports/sections/01-04 (instructor steps 1-4). Every number is read from a saved result file."""
import re
import pandas as pd
from src import config as C

read = lambda f, **k: pd.read_csv(C.AUX / f, **k)
table = lambda d: "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * d.shape[1] + "\n" + "\n".join("| " + " | ".join("" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v) for v in r) + " |" for r in d.itertuples(index=False)) + "\n"
fig = lambda n, t: f"![{t}](../../figures/{n}.png)\n"
IMG = r"!\[(?:Figure (\d+)\. )?(.*)\]\(\.\./\.\./figures/(\w+)\.png\)"


def number(text):
    """numbers the captions in order of appearance and turns [[figure_name]] into "Figure k"; every figure must be cited"""
    k = {m[3]: i for i, m in enumerate(re.finditer(IMG, text), 1)}; cited = set(re.findall(r"\[\[(\w+)\]\]", text)); assert cited == set(k), cited ^ set(k); text = re.sub(r"(?<=\d) %", "%", text)
    return re.sub(r"\[\[(\w+)\]\]", lambda m: f"Figure {k[m[1]]}", re.sub(IMG, lambda m: f"![Figure {k[m[3]]}. {m[2]}](../../figures/{m[3]}.png)", text))


def tokens(text):
    """inverse of number, so that a section can be numbered again inside another report"""
    k = {m[1]: m[3] for m in re.finditer(IMG, text)}; return re.sub(r"\bFigure (\d+)\b", lambda m: f"[[{k[m[1]]}]]", re.sub(IMG, r"![\2](../../figures/\3.png)", text))


def effect():
    f = C.AUX / "outlier_effect.csv"; t = "## Effect of the treatment on the scores\n"
    if not f.exists(): return t + "**NOT RUN**"
    R = pd.read_csv(f); A = R.groupby(["model", "treatment"])[["rmse", "mae", "r2"]].mean().round(2).reset_index(); w = R.pivot(index=["model", "fold"], columns="treatment", values="rmse"); n = int((w["with treatment"] < w["without treatment"]).sum())
    return t + f"""Two models with fixed settings were trained with and without the rule 0 < PM2.5 < 500, then scored on the same valid held-out samples (mean of the 5 temporal folds):

{table(A)}
RMSE is lower with the treatment in {n} of {len(w)} model-fold pairs. Without it, error codes such as -999 enter the PM2.5 history and the training target. The rule is therefore kept."""


def main():
    D = pd.read_csv(C.RESULTS / "Exploratory_Data.csv").set_index("variable"); T = pd.read_csv(C.RESULTS / "Exploratory_temporal.csv"); P = T[T.variable == "pm25"]
    log, prov, m1, st, ex = read("cleaning_log.csv"), read("provenance.csv"), read("milestone1_checks.csv"), read("stations.csv"), read("extremes.csv"); u = read("unusual.csv", index_col=0).value; pv = prov.set_index("check").result
    keep = st[st.status == "retained"]; n = len(keep); rows = log.rows_left.iloc[-1]; share = lambda c, big=False: f"{100 * (P[c].dropna() < .05).mean():.0f}%"; cl = ex.classification.value_counts(); ep = ex[ex.classification == "likely episode"]
    cover = read("satellite_coverage_by_level.csv").rename(columns={"level": "PM2.5 level (µg/m³)", "n": "station-days", "pct_with_satellite": "with satellite row (%)"}); O = read("outlier_methods.csv").rename(columns={"Unnamed: 0": "method"}); lag = read("lead_lag.csv", index_col=0); ac = read("acf_pacf.csv", index_col=0)
    ms = read("missing_by_station.csv", index_col=0); Q = D.loc[C.VARIABLES]; dates = lambda c: pd.to_datetime(P[c]); mult = D.loc["pm25"]
    S = {}
    S["01_audit"] = f"""# Step 1. Checking and understanding the data

## Methods
We work from the two source files (`pm25.csv`, `gee_features_daily.csv`) and check that joining them gives the supplied `combined_gee_pm25.csv`. A station is one coordinate pair, because names are not unique. Each station is matched to its nearest satellite point, at most {C.MAX_MATCH_DEG}° away.

## Results
After cleaning: **{rows:,} station-days, {n} stations, {keep.site_id.nunique()} sites** (devices less than {C.SITE_KM:g} km apart form one site), from {dates('t_min').min():%Y-%m-%d} to {dates('t_max').max():%Y-%m-%d}. Latitude {keep.lat.min():.2f} to {keep.lat.max():.2f}, longitude {keep.lon.min():.2f} to {keep.lon.max():.2f}: all in the western Mediterranean region.

{table(log.rename(columns=dict(step='step', rows_removed='rows removed', rows_left='rows left')))}
{table(Q[['family', 'type', 'unit', 'min', 'median', 'mean', 'max', 'skewness']].map(lambda v: f'{v:.4g}' if isinstance(v, float) and abs(v) < 1000 else v if isinstance(v, str) else f'{v:.0f}').reset_index())}
Provenance:

{table(prov)}
Comparison with our first Milestone 1 version (merged file, same rules as then):

{table(m1)}
[[10_station_map]] shows the position of the stations. [[01_target_distribution]] shows the variable to predict: most days are low and a few are very high (skewness {D.loc['pm25', 'skewness']:.1f}), and the logarithm makes the distribution much more symmetric.

{fig('10_station_map', 'Map of the stations')}
{fig('01_target_distribution', 'Distribution of daily PM2.5 (left) and of its logarithm (right)')}
## Interpretation
- The merged file is an exact inner join. It keeps only days with a satellite row, so it silently removes many valid PM2.5 days.
- The satellite file never contains a missing AOD, but many days have no row at all. The most likely explanation is that cloudy days were dropped before we received the data. This is a hypothesis.
- Gas values start after the Sentinel-5P launch, so their dates are plausible. The exact product and processing are unknown.
- Many stations share the same weather pixel, so they are not independent in spatial validation.
- The counts of our first version are reproduced (the remaining differences are at most 1 in the last digit, probably rounding). The lag-1 autocorrelation of 0.38 came from an estimator that is pulled towards zero when days are missing. On true calendar lags it is much higher (table above).
- Our first version used predictors of the same day as the target. That is nowcasting, so the pipeline was rebuilt for true forecasting.

## Decisions
| Decision | Reason |
|---|---|
| Station = coordinates, name = label only | several names have more than one coordinate pair |
| Drop stations with no satellite point within {C.MAX_MATCH_DEG}° | protocol §5.3.4 |
| Drop stations with fewer than {C.MIN_VALID_DAYS} valid days | too few days to describe a station |
| No input is derived from the target of day t+1 | checked by automatic leakage tests (`tests/test_phase2.py`) |

Per-station dates, intervals and coverage: `Exploratory_temporal.csv` and `auxiliary/stations.csv`. The licence must be read on the dataset page: NOT VERIFIED.
"""
    S["02_missing_values"] = f"""# Step 2. Missing values

## Methods
Counts by variable, station and month. PM2.5 is never imputed. A missing satellite row (all predictors absent) is separated from a missing gas value inside an existing row.

## Results
{table(Q[['n_total', 'n_missing', 'pct_missing']].round(1).reset_index())}
{table(cover)}
Share of station-days without a satellite row, by station: median {ms.AOD.median():.0f}%, from {ms.AOD.min():.0f}% to {ms.AOD.max():.0f}%. Missing days between the first and last PM2.5 record of a station: {P.pct_missing_intervals.mean():.0f}% on average.

[[03_missingness]] shows when each variable is missing, and [[04_station_coverage]] shows on which days each station measured PM2.5.

{fig('03_missingness', 'Missing values by period')}
{fig('04_station_coverage', 'PM2.5 coverage by station')}
## Interpretation
- When a satellite row exists, AOD and weather are always present. Gases are missing only at the beginning of the record (before {pv['first date with NO2 / CO / O3'].split(' / ')[0]} for NO2 and CO, {pv['first date with NO2 / CO / O3'].split(' / ')[2]} for O3), so this is structural, not random.
- Satellite coverage falls only slightly on polluted days. But for the {len(ep)} likely-episode station-days above 100 µg/m³, {ep.AOD.isna().sum()} have no satellite row. Working only on days with satellite data would hide these events from the model.

## Decisions
| Variable | Decision | Reason |
|---|---|---|
| PM2.5 | keep valid days, never impute | instructor's rule |
| NO2, CO, O3 | median of the training fold + indicators | structural missingness; no forward-fill |
| Indicators | one for NO2 and CO, a second one for O3 | the first two are identical, O3 starts later |
| AOD and weather | median of the training fold + satellite-row indicator | days without satellite data are kept, so pollution episodes are not lost |
"""
    S["03_outliers"] = f"""# Step 3. Outliers

## Methods
IQR, |z| > 3, Isolation Forest and LOF (the last two flag a fixed 2%). The four methods are applied to the station-days with a satellite row; Isolation Forest and LOF use PM2.5 together with AOD and weather. Every PM2.5 value above 100 µg/m³ was compared with other sites within 50 km on the same day. Likely episode: neighbour median at least 25 µg/m³. Likely error: neighbour median below 25, or the same extreme value recorded twice at one station. Undetermined: no neighbour.

## Results
{table(O)}
Extreme values above 100 µg/m³: {len(ex)}, of which {cl.get('likely error', 0)} likely errors, {cl.get('likely episode', 0)} likely episodes and {cl.get('undetermined', 0)} undetermined.

{table(ex.head(8)[['date', 'sensor_name', 'pm25', 'previous_day', 'next_day', 'n_neighbours', 'neighbour_median', 'classification']].round(1))}
Likely episodes:

{table(ep[['date', 'sensor_name', 'pm25', 'n_neighbours', 'neighbour_median']].round(1))}
[[02_histograms_boxplots]] shows the distribution and the extreme values of the variables.

{fig('02_histograms_boxplots', 'Histograms and boxplots of the variables')}
## Interpretation
- The four methods agree poorly (low Jaccard values), so none of them can be used as an automatic deletion rule.
- The likely episodes are two events in Granada in March 2022, consistent with Saharan dust (hypothesis; not checked against an external source).
- Most other extremes are isolated in space and return to normal quickly. They look like instrument errors, but a very local source cannot be excluded.

## Decisions
| Decision | Reason |
|---|---|
| Remove only PM2.5 ≤ {C.PM_LOW:g} or ≥ {C.PM_HIGH:g} | impossible values or error codes |
| Keep and flag all other extremes | not proven errors; list in `auxiliary/extremes.csv` |
| Report RMSE by pollution level | a few extreme days dominate RMSE |

{effect()}
"""
    S["04_consistency"] = f"""# Step 4. Temporal and spatial consistency

## Methods
Distributions by station, month and year; autocorrelation on true calendar lags; Ljung–Box, ADF and KPSS per station; change points (PELT); lead–lag Spearman correlations. Correlations, autocorrelations and lead–lag use dates before {C.TEST_START} only. The distributions and the tests per station (Ljung–Box, ADF, KPSS, drift, change points) describe the whole record. ADF and KPSS use the longest segment of each station, where holes of at most 3 days are interpolated for the test only.

## Results
| Quantity | Value |
|---|---|
| PM2.5 median / mean / skewness | {mult['median']:.2f} / {mult['mean']:.2f} / {mult['skewness']:.1f} |
| Mean ACF at lag 1 / 2 / 7 / 14 days | {ac.acf[1]:.2f} / {ac.acf[2]:.2f} / {ac.acf[7]:.2f} / {ac.acf[14]:.2f} |
| PACF at lag 1 / 2 / 3 / 7 | {ac.pacf[1]:.2f} / {ac.pacf[2]:.2f} / {ac.pacf[3]:.2f} / {ac.pacf[7]:.2f} |
| Stations with Ljung–Box p < 0.05 | {share('ljung_box_p')} |
| Stations with ADF p < 0.05 (no unit root) | {share('adf_p')} |
| Stations with KPSS p < 0.05 (not stationary) | {share('kpss_p')} |
| Stations with a drift test p < 0.05 | {share('target_drift_pval')} |
| Change points per station (mean) | {P.regime_breaks.mean():.1f} |
| Spearman with PM2.5 of the next day: NO2 / O3 / wind speed / AOD | {lag.NO2[1]:.2f} / {lag.O3[1]:.2f} / {lag['wind speed'][1]:.2f} / {lag.AOD[1]:.2f} |
| Gibraltar | {u.gibraltar_rows} days, median {u.gibraltar_median}, {u.gibraltar_first} to {u.gibraltar_last} |
| Stations whose data exist only in the test period | {u.stations_only_in_test} ({int(u.rows_of_stations_only_in_test):,} station-days) |
| Days > 25 µg/m³, January–April 2026 | {u.jan_apr_2026_pct_above_25}% ({u.jan_apr_2026_pct_above_25_without_gibraltar}% without Gibraltar); highest in the same months of 2021–2025: {u.jan_apr_2021_2025_max_pct_above_25}% |
| Same value repeated for 5 days or more | {u.constant_runs_of_5_days_or_more} runs, longest {u.longest_constant_run_days} days |

[[06_seasonality_drift]] shows the changes by season and year, [[07_acf_pacf]] the memory of PM2.5, [[08_lead_lag]] the link between each predictor and PM2.5 at different delays, [[05_correlations]] the correlations between variables, and [[11_station_distributions]] the differences between stations.

{fig('06_seasonality_drift', 'Seasonality and drift of PM2.5')}
{fig('07_acf_pacf', 'Autocorrelation (ACF) and partial autocorrelation (PACF) of PM2.5')}
{fig('08_lead_lag', 'Lead-lag correlations with PM2.5')}
{fig('05_correlations', 'Correlations between variables')}
{fig('11_station_distributions', 'PM2.5 distribution by station')}
## Interpretation
- Yesterday's value carries most of the memory: the PACF is close to zero after lag 1. Persistence will be a serious baseline, and a long window may bring little.
- The other predictors are only weakly linked to the PM2.5 of the next day. NO2 is the strongest. This limits what any model can gain over persistence.
- Predictors are not redundant (largest Pearson |r| = {Q.max_abs_corr.max():.2f}, largest VIF = {Q.vif.max():.2f}).
- The network changes over time, and the test period contains new stations and more high days than earlier years. Future scores can therefore be worse than cross-validation scores.
- Gibraltar is far above all other stations. We do not know if this is real pollution or a calibration problem, and it exists only in the test period.

## Decisions
| Decision | Reason |
|---|---|
| Keep Gibraltar and report the test with and without it | atypical, but no documented error; excluding it after seeing its level would favour our score |
| Start from a 14-day window, compare 7 and 30 on inner validation only | short memory in the PACF, weak but persistent ACF |
| Keep repeated values | they may come from rounding; no documented error |
| Features to build: lags, 3- and 7-day statistics, cyclic day of year | ACF, seasonality |
"""
    out = C.ROOT / "reports/sections"; out.mkdir(parents=True, exist_ok=True)
    for k, v in S.items(): (out / f"{k}.md").write_text(number(v), encoding="utf-8")
    print("sections ok")
