"""Exploratory_Data.csv and Exploratory_temporal.csv (columns and order of All_files_CSV.pdf).
Distributions describe all clean data; associations and ACF use development dates only (before TEST_START)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from src import config as C
from src.data_loader import calendar
from src.diagnostics import acf, ljung_box, pacf, pelt_breaks, unit_root

COLS_DATA = ("model_id model_group variable family type unit n_total n_missing pct_missing n_unique n_duplicates_key min q1 median q3 max mean std skewness kurtosis iqr n_out_iqr pct_out_iqr n_out_z pct_out_z n_out_if pct_out_if "
             "n_out_lof pct_out_lof n_sentinel_low n_sentinel_high n_removed_total max_abs_corr corr_partner vif modalities target_assoc target_pval acf_lag1 acf_lag24 pacf_lag1 n_lags_recommended adf_p is_leakage_suspect notes").split()
COLS_TEMP = ("model_id model_group variable node_id n_records t_min t_max sampling_interval_median_sec sampling_interval_std_sec pct_missing_intervals acf_lag1 acf_lag7 acf_lag24 pacf_lag1 ljung_box_p adf_p kpss_p trend_slope_per_day trend_pval "
             "diurnal_amplitude seasonal_amplitude target_drift_stat target_drift_pval n_days_above_25 n_days_above_50 pct_days_above_25 pct_days_above_50 regime_breaks cv_strategy_recommended gap_between_train_test_sec n_cycles_observed "
             "no2_pct_missing_by_month co_pct_missing_by_month o3_pct_missing_by_month notes").split()
HEAD = {"model_id": C.MODEL_ID, "model_group": C.MODEL_GROUP}


def outlier_flags(x):
    """boolean columns IQR / z / IF / LOF for PM2.5 with its context (IF and LOF are multivariate, complete rows only)"""
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import RobustScaler
    d = x[x.has_satellite_row]; y = d.pm25; q1, q3 = y.quantile([.25, .75]); Z = RobustScaler().fit_transform(d[["pm25", "AOD"] + C.WEATHER])
    return pd.DataFrame({"IQR": (y > q3 + 1.5 * (q3 - q1)) | (y < q1 - 1.5 * (q3 - q1)), "z": (y - y.mean()).abs() > 3 * y.std(),
                         "IF": IsolationForest(n_estimators=200, contamination=.02, random_state=C.SEED).fit_predict(Z) == -1, "LOF": LocalOutlierFactor(n_neighbors=35, contamination=.02).fit_predict(Z) == -1}, index=d.index), y


def data_table(x, st, log):
    from sklearn.ensemble import IsolationForest
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.neighbors import LocalOutlierFactor
    rng = np.random.default_rng(C.SEED); dev = x[x.date < C.TEST_START]; cc = dev[C.VARIABLES].corr().abs(); Z = dev[C.PREDICTORS].dropna(); vif = dict(zip(C.PREDICTORS, np.diag(np.linalg.inv(np.corrcoef(Z.values.T)))))
    L = log.set_index("step").rows_removed; dup = int(L["duplicate station and date"]); rows = []
    for v in C.VARIABLES:
        s = x[v].dropna(); q1, md, q3 = s.quantile([.25, .5, .75]); i = q3 - q1; sd = s.std(); a = s.values[:, None]; k = a[rng.choice(len(a), 10000, replace=False)]
        n1, n2 = int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum()), int(((s - s.mean()).abs() > 3 * sd).sum()); n3 = int((IsolationForest(contamination=.02, max_samples=2048, random_state=C.SEED).fit_predict(a) == -1).sum())
        p4 = 100 * float((LocalOutlierFactor(n_neighbors=50).fit_predict(k + rng.normal(0, sd * 1e-6, k.shape)) == -1).mean()); A = calendar(dev, v).values.T; A = A[(~np.isnan(A)).sum(1) >= 365]
        r = np.nanmean([[acf(b, l) for l in range(1, 25)] for b in A], 0); pc = pacf(r); small = np.where(np.abs(pc) < 1.96 / np.sqrt(np.median((~np.isnan(A)).sum(1))))[0]; c = cc[v].drop(v)
        d = {**HEAD, "variable": v, "family": "Target" if v == "pm25" else v if v in ["AOD"] + C.GASES else "Meteorological", "type": "numeric", "unit": C.UNITS[v], "n_total": len(x), "n_missing": int(x[v].isna().sum()), "pct_missing": 100 * x[v].isna().mean(),
             "n_unique": s.nunique(), "n_duplicates_key": dup, "min": s.min(), "q1": q1, "median": md, "q3": q3, "max": s.max(), "mean": s.mean(), "std": sd, "skewness": s.skew(), "kurtosis": s.kurt(), "iqr": i, "n_out_iqr": n1, "pct_out_iqr": 100 * n1 / len(s),
             "n_out_z": n2, "pct_out_z": 100 * n2 / len(s), "n_out_if": n3, "pct_out_if": 100 * n3 / len(s), "n_out_lof": round(p4 * len(s) / 100), "pct_out_lof": p4, "max_abs_corr": c.max(), "corr_partner": c.idxmax(), "vif": vif.get(v), "acf_lag1": r[0], "acf_lag24": r[23], "pacf_lag1": pc[0],
             "n_lags_recommended": int(small[0]) if len(small) else 24, "adf_p": unit_root(np.nanmean(calendar(dev, v).values, 1))[0], "is_leakage_suspect": False}
        if v == "pm25":
            d.update(n_sentinel_low=int(L["PM2.5 <= 0"]), n_sentinel_high=int(L["PM2.5 >= 500"]), n_removed_total=int(L.sum())); nt = "TARGET; day t+1 value is never an input; n_removed_total includes duplicates and excluded stations; IF contamination fixed at 2 %"
        else:
            j = dev[[v, "pm25"]].dropna(); sp = stats.spearmanr(j[v], j.pm25); m = j.sample(5000, random_state=C.SEED)
            d.update(target_assoc=f"pearson_r={j.corr().iloc[0, 1]:.3f}; spearman={sp[0]:.3f}; mi={mutual_info_regression(m[[v]], m.pm25, random_state=C.SEED)[0]:.3f}", target_pval=sp[1])
            nt = "association with same-day PM2.5 (descriptive only); missing when the station-day has no satellite row" + ("; and before the first Sentinel-5P date" if v in C.GASES else "")
        rows.append({**d, "notes": nt + "; correlation, ACF and VIF on development dates; acf_lag24 = 24 days; LOF rate estimated on 10,000 values"})
    for v, f, ty in (("date", "Calendar", "datetime"), ("station_id", "ID", "id"), ("site_id", "Spatial", "categorical"), ("sensor_name", "ID", "categorical"), ("point_id", "ID", "id"), ("lat", "Spatial", "numeric"), ("lon", "Spatial", "numeric")):
        s = x[v]; d = {**HEAD, "variable": v, "family": f, "type": ty, "unit": "degrees" if v in ("lat", "lon") else "dimensionless", "n_total": len(x), "n_missing": int(s.isna().sum()), "pct_missing": 0.0, "n_unique": s.nunique(), "n_duplicates_key": dup, "is_leakage_suspect": False, "notes": "metadata for splitting and traceability, never a predictor"}
        if ty == "categorical": d["modalities"] = s.nunique()
        if ty == "numeric": q = s.describe(); d.update(min=q["min"], q1=q["25%"], median=q["50%"], q3=q["75%"], max=q["max"], mean=q["mean"], std=q["std"])
        rows.append(d)
    T = pd.DataFrame(rows).reindex(columns=COLS_DATA)
    for c in T: T[c] = T[c].astype("Int64") if c.startswith("n_") or c == "modalities" else T[c]
    return T


def temporal_table(x):
    rows = []; days = pd.date_range(x.date.min(), x.date.max())
    for v in C.VARIABLES:
        P = calendar(x, v)
        for sid in P:
            a = P[sid].values; ok = np.where(~np.isnan(a))[0]; n = len(ok)
            if n < 20: continue
            dt = np.diff(ok) * 86400.0; seg = a[ok[0]:ok[-1] + 1]; r = [acf(seg, k) for k in range(1, 25)] if len(seg) > 30 else [np.nan] * 24; ad, kp = unit_root(a); lr = stats.linregress(ok, a[ok]); k = int(.7 * n); ks = stats.ks_2samp(a[ok[:k]], a[ok[k:]])
            s = P[sid].dropna(); mm = s.groupby(s.index.month).mean(); d = {**HEAD, "variable": v, "node_id": sid, "n_records": n, "t_min": days[ok[0]].date(), "t_max": days[ok[-1]].date(), "sampling_interval_median_sec": np.median(dt), "sampling_interval_std_sec": dt.std(),
                "pct_missing_intervals": 100 * (1 - n / len(seg)), "acf_lag1": r[0], "acf_lag7": r[6], "acf_lag24": r[23], "pacf_lag1": r[0], "ljung_box_p": ljung_box(r, n), "adf_p": ad, "kpss_p": kp, "trend_slope_per_day": lr.slope, "trend_pval": lr.pvalue,
                "seasonal_amplitude": mm.max() - mm.min() if len(mm) >= 10 else np.nan, "target_drift_stat": ks[0], "target_drift_pval": ks[1], "regime_breaks": pelt_breaks(s.resample("7D").mean().dropna().values), "cv_strategy_recommended": "spatio_temporal" if n >= 365 else "spatial",
                "gap_between_train_test_sec": 86400.0, "n_cycles_observed": int(len(seg) // 365.25)}
            nt = "daily data: diurnal_amplitude not applicable; acf_lag24 = 24 days; drift = KS of first 70 % vs last 30 % of records"
            if v == "pm25":
                d.update(n_days_above_25=int((s > 25).sum()), n_days_above_50=int((s > 50).sum()), pct_days_above_25=100 * (s > 25).mean(), pct_days_above_50=100 * (s > 50).mean()); q = x[x.station_id == sid]; mo = q.date.dt.strftime("%Y-%m")
                for g in C.GASES: d[f"{g.lower()}_pct_missing_by_month"] = json.dumps((100.0 * q[g].isna()).groupby(mo).mean().round(1).to_dict())
                if n < 90: nt += "; short record, interpret with caution"
            rows.append({**d, "notes": nt})
    T = pd.DataFrame(rows).reindex(columns=COLS_TEMP)
    for c in ("n_days_above_25", "n_days_above_50"): T[c] = T[c].astype("Int64")
    return T
