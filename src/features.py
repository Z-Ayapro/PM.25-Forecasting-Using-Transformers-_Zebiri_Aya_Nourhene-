"""Samples and features. One sample = (station, origin day t, target day t+1). Features only read days t-L+1 .. t."""
import numpy as np
import pandas as pd
from src import config as C

INDICATORS = ["satellite_missing", "NO2_CO_missing", "O3_missing"]
CHANNELS = C.VARIABLES + INDICATORS + ["doy_sin", "doy_cos"]
DAY = pd.Timedelta(days=1)


def build_samples(x):
    """eligible = valid PM2.5 on t and t+1; does not depend on the window length. Returns (samples, exclusions by station and year)"""
    a = x[["station_id", "site_id", "date", "pm25", "has_satellite_row"]].rename(columns={"date": "origin_date", "pm25": "pm25_origin"}); a["target_date"] = a.origin_date + DAY
    a = a.merge(x[["station_id", "date", "pm25"]].rename(columns={"date": "target_date", "pm25": "y"}), on=["station_id", "target_date"], how="left"); ok = a.y.notna()
    E = a.assign(year=a.origin_date.dt.year, excluded=~ok).groupby(["station_id", "year"]).excluded.agg(valid_days="size", excluded_no_next_day="sum").reset_index()
    s = a[ok].sort_values(["target_date", "station_id"]).reset_index(drop=True); t0 = pd.Timestamp(C.TEST_START)
    s.insert(0, "sample_id", s.station_id + "_" + s.origin_date.dt.strftime("%Y%m%d")); s["partition"] = np.select([s.target_date >= t0, s.target_date == t0 - DAY], ["test", "gap"], "development")
    return s, E


def day_of_year(dates):
    a = 2 * np.pi * pd.DatetimeIndex(dates).dayofyear.values / 365.25; return np.stack([np.sin(a), np.cos(a)], -1).astype("float32")


def windows(x, s, L):
    """(X [n, L, channels] with NaN where a predictor is absent, mask [n, L] True = no PM2.5 record that day). Last position = day t."""
    days = pd.date_range(x.date.min() - (L - 1) * DAY, x.date.max()); st = pd.Index(sorted(x.station_id.unique()))
    V = np.full((len(days), len(st), len(C.VARIABLES)), np.nan, "float32"); V[days.get_indexer(x.date), st.get_indexer(x.station_id)] = x[C.VARIABLES].values
    i = days.get_indexer(s.origin_date)[:, None] + np.arange(1 - L, 1); W = V[i, st.get_indexer(s.station_id)[:, None]]; mask = np.isnan(W[..., 0])
    miss = lambda v: (np.isnan(W[..., C.VARIABLES.index(v)]) & ~mask).astype("float32")
    X = np.concatenate([W, np.stack([miss("AOD"), miss("NO2"), miss("O3")], -1), day_of_year(days)[i]], -1); X[mask] = 0
    return X, mask


def tabular(X, mask, s):
    """same window as the Transformer (at least 7 days). Names are variable__statistic. An absent day gives NaN; nothing is carried over it."""
    W = np.where(mask[..., None], np.nan, X); pm = W[..., 0]; F = {f"pm25__lag{k}": pm[:, -1 - k] for k in range(7)}; F["pm25__diff1"] = pm[:, -1] - pm[:, -2]
    for w in (3, 7, X.shape[1]):
        q = pd.DataFrame(pm[:, -w:]); F[f"pm25__mean{w}"] = q.mean(axis=1).values; F[f"pm25__std{w}"] = q.std(axis=1).values; F[f"pm25__max{w}"] = q.max(axis=1).values
    F["pm25__ndays7"] = (~mask[:, -7:]).sum(1)
    for j, v in enumerate(C.PREDICTORS, 1): F[f"{v}__lag0"] = W[:, -1, j]; F[f"{v}__lag1"] = W[:, -2, j]; F[f"{v}__mean7"] = pd.DataFrame(W[:, -7:, j]).mean(axis=1).values
    for j, v in enumerate(INDICATORS, len(C.VARIABLES)): F[f"{v}__lag0"] = W[:, -1, j]
    F["calendar__sin"], F["calendar__cos"] = day_of_year(s.target_date).T
    return pd.DataFrame({k: np.asarray(v, "float32") for k, v in F.items()}, index=s.sample_id)
