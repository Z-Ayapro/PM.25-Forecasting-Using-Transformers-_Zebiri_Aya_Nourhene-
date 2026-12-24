"""Phase 1 audit (instructor steps 1-3): provenance checks, regression checks against Milestone 1, extreme values."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf as sm_acf
from src import config as C
from src.data_loader import calendar, distance_km


def milestone1_checks(m):
    """recomputes the Milestone 1 numbers on the merged file with the Milestone 1 rules (name = station)"""
    k = ["date", "sensor_name"]; gas = m[C.GASES].isna().mean() * 100; d = m.drop_duplicates(k); bad = (int((d.pm25 <= 0).sum()), int((d.pm25 >= 500).sum())); d = d[(d.pm25 > 0) & (d.pm25 < 500)].sort_values(["sensor_name", "date"])
    g = d.groupby("sensor_name").date; gap = g.diff().dt.days; cov = g.agg(lambda v: len(v) / ((v.max() - v.min()).days + 1)); row, cal, old = [], [], []
    for _, q in d.groupby("sensor_name"):
        if len(q) >= 365: row.append(q.pm25.autocorr(1)); z = q.set_index("date").pm25.asfreq("D"); cal.append(z.corr(z.shift(1))); old.append(sm_acf(z, nlags=1, missing="conservative")[1])
    R = [("raw rows / columns / names", f"{len(m)} / {m.shape[1]} / {m.sensor_name.nunique()}", "41718 / 15 / 94"), ("exact / station+date duplicates", f"{m.duplicated().sum()} / {m.duplicated(k).sum()}", "0 / 2"),
         ("PM2.5 <= 0 / >= 500", f"{bad[0]} / {bad[1]}", "727 / 8"), ("clean rows / stations", f"{len(d)} / {d.sensor_name.nunique()}", "40981 / 91"), ("missing NO2 / CO / O3 (%)", " / ".join(f"{v:.1f}" for v in gas), "5.9 / 5.9 / 5.9"),
         ("rows exactly 1 day apart (%)", f"{100 * (gap == 1).sum() / gap.notna().sum():.0f}", "67"), ("mean coverage (%)", f"{100 * cov.mean():.0f}", "50"), ("median / mean / max", f"{d.pm25.median():.1f} / {d.pm25.mean():.1f} / {d.pm25.max():.0f}", "7.9 / 9.5 / 485"),
         ("skewness", f"{d.pm25.skew():.1f}", "17.8"), ("mean lag-1 ACF, Milestone 1 formula (statsmodels conservative, shrunk by gaps)", f"{np.mean(old):.2f}", "0.38"), ("mean lag-1 ACF, row lag", f"{np.mean(row):.2f}", "-"), ("mean lag-1 ACF, calendar lag", f"{np.mean(cal):.2f}", "-")]
    return pd.DataFrame(R, columns=["check", "recomputed", "milestone1"])


def provenance(pm, sat, merged, x, st):
    k = ["date", "latitude", "longitude"]; inner = pm.merge(sat, on=k); days = pd.date_range(pm.date.min(), sat.date.max()); sd = pd.DatetimeIndex(sat.date.unique())
    gas = sat.groupby(sat.date.dt.year)[C.GASES].apply(lambda q: 100 * q.notna().mean()).round(1); w = x[x.has_satellite_row]
    multi = st.groupby("sensor_name").station_id.nunique(); neg = pm.pm25[(pm.pm25 < 0) & (pm.pm25 != -999)]
    F = [("merged file = inner join of pm25.csv and gee_features_daily.csv on date + exact coordinates", f"{len(inner)} joined rows vs {len(merged)}", "proven" if len(inner) == len(merged) else "refuted"),
         ("satellite file: rows with missing AOD", int(sat.AOD.isna().sum()), "proven"), ("satellite file: calendar days without any row", f"{len(days) - days.isin(sd).sum()} of {len(days)}", "proven"),
         ("satellite rows present, share of 100 points x days (%)", round(100 * len(sat) / (sat.point_id.nunique() * len(days)), 1), "proven"),
         ("rows without AOD were dropped upstream (explains ~50 % coverage)", "consistent with the three lines above", "hypothesis"),
         ("first date with NO2 / CO / O3", " / ".join(str(sat.date[sat[g].notna()].min().date()) for g in C.GASES), "proven; compatible with Sentinel-5P (launched October 2017)"),
         ("gas values missing after first O3 date", int(sat[sat.date > sat.date[sat.O3.notna()].min()][C.GASES].isna().sum().sum()), "proven; zero cloud gaps suggests gap filling or dropped rows (hypothesis)"),
         ("rows where NO2/CO indicators differ from O3", f"{int((sat.NO2.isna() != sat.CO.isna()).sum())} / {int((sat.NO2.isna() != sat.O3.isna()).sum())}", "proven"),
         ("station-days sharing all four weather values with another station (%)", round(100 * w.duplicated(["date"] + C.WEATHER, keep=False).mean(), 1), "proven"),
         ("satellite points with distinct weather series", int(sat.drop_duplicates("point_id").shape[0] - _twins(sat)), "proven"),
         ("station names used by several coordinates", ", ".join(f"{a} ({b})" for a, b in multi[multi > 1].items()), "proven"),
         ("negative PM2.5 values other than -999", f"{len(neg)}, minimum {neg.min():.1f}", "daily means that include hourly -999 codes (hypothesis)")]
    return pd.DataFrame(F, columns=["check", "result", "status"]).assign(result=lambda d: d.result.astype(str)), gas


def _twins(sat):
    p = sat.pivot(index="date", columns="point_id", values="temperature_celsius"); seen = []
    n = 0
    for c in p:
        if any(np.nanmax(np.abs(p[c] - p[s])) < 1e-9 for s in seen): n += 1
        else: seen.append(c)
    return n


def classify_extremes(x, st, threshold=100.0):
    """Every PM2.5 > threshold with its context. Neighbours: other sites within 50 km on the same day.
    likely error: the same extreme value occurs twice at the station, or neighbour median < 25 (a very local event cannot be ruled out);
    likely episode: neighbour median >= 25; undetermined: no neighbour measured."""
    big = x[x.pm25 > threshold]; twice = big[big.assign(v=big.pm25.round(2)).duplicated(["station_id", "v"], keep=False)].index; P = calendar(x, "pm25"); pos = st.set_index("station_id").loc[P.columns]; R = []
    for r in big.itertuples():
        d = distance_km(pos.lat[r.station_id], pos.lon[r.station_id], pos.lat, pos.lon); q = P.loc[r.date][(d < 50) & (pos.site_id != r.site_id).values].dropna()
        day = lambda k: P[r.station_id].get(r.date + pd.Timedelta(days=k), np.nan)
        R.append(dict(date=r.date.date(), station_id=r.station_id, sensor_name=r.sensor_name, pm25=r.pm25, previous_day=day(-1), next_day=day(1), n_neighbours=len(q), neighbour_median=q.median(), AOD=r.AOD, value_repeated=r.Index in twice,
                      classification="likely error" if r.Index in twice else "undetermined" if q.empty else "likely episode" if q.median() >= 25 else "likely error"))
    return pd.DataFrame(R).sort_values("pm25", ascending=False)


def unusual(x):
    """facts about atypical stations and periods; the test period is only described, no model is involved"""
    g = x[x.sensor_name == "Gibraltar"]; f = x.groupby("station_id").date.min(); late = f[f >= C.TEST_START].index; hi = lambda q: round(100 * (q.pm25 > 25).mean(), 2); w = x[x.date.dt.month <= 4]
    r = x.sort_values(["station_id", "date"]); same = (r.pm25 == r.groupby("station_id").pm25.shift()) & (r.date.diff().dt.days == 1); runs = r.groupby(["station_id", (~same).cumsum()]).size()
    F = {"gibraltar_rows": len(g), "gibraltar_median": round(g.pm25.median(), 1), "gibraltar_first": g.date.min().date(), "gibraltar_last": g.date.max().date(), "stations_only_in_test": len(late), "rows_of_stations_only_in_test": int(x.station_id.isin(late).sum()),
         "jan_apr_2026_pct_above_25": hi(w[w.date.dt.year == 2026]), "jan_apr_2026_pct_above_25_without_gibraltar": hi(w[(w.date.dt.year == 2026) & (w.sensor_name != "Gibraltar")]), "jan_apr_2021_2025_max_pct_above_25": max(hi(w[w.date.dt.year == y]) for y in range(2021, 2026)),
         "constant_runs_of_5_days_or_more": int((runs >= 5).sum()), "longest_constant_run_days": int(runs.max())}
    return pd.DataFrame(F.items(), columns=["fact", "value"])
