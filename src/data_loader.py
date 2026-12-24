"""Load the source files, identify stations by coordinates, match satellite points, clean the target."""
import numpy as np
import pandas as pd
from src import config as C


def distance_km(lat1, lon1, lat2, lon2):
    a, b, c, d = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


def load_sources():
    pm = pd.read_csv(C.RAW / "pm25.csv", parse_dates=["date"])
    sat = pd.read_csv(C.RAW / "gee_features_daily.csv", parse_dates=["date"]).rename(columns={"lat": "latitude", "lon": "longitude", "id": "point_id"})
    merged = pd.read_csv(C.RAW / "combined_gee_pm25.csv", parse_dates=["date"])
    for d in (pm, merged): d["sensor_name"] = d.sensor_name.str.strip()
    return pm, sat, merged


def station_table(pm, sat):
    """One station = one coordinate pair (5 decimals, about 1 m). Names are not unique, so they are only labels."""
    s = pm.assign(lat=pm.latitude.round(5), lon=pm.longitude.round(5)).groupby(["lat", "lon"], as_index=False).agg(
        sensor_name=("sensor_name", "first"), n_raw=("pm25", "size"), first_date=("date", "min"), last_date=("date", "max"))
    s.insert(0, "station_id", [f"ST_{i:03d}" for i in range(len(s))])
    p = sat.drop_duplicates("point_id")
    d = np.hypot(s.lat.values[:, None] - p.latitude.values, s.lon.values[:, None] - p.longitude.values)
    s["point_id"], s["match_deg"] = p.point_id.values[d.argmin(1)], d.min(1)
    near = distance_km(s.lat.values[:, None], s.lon.values[:, None], s.lat.values, s.lon.values) < C.SITE_KM
    site = np.arange(len(s))
    for i, j in zip(*np.where(near)): site[site == site[j]] = site[i]
    s["site_id"] = [f"SITE_{k:03d}" for k in pd.factorize(site)[0]]
    return s


def clean(pm, sat):
    """Returns (daily rows, stations with a status, ordered log of removals). Nothing is imputed."""
    st = station_table(pm, sat); log = [("raw rows", 0, len(pm))]
    x = pm.assign(lat=pm.latitude.round(5), lon=pm.longitude.round(5)).merge(st[["lat", "lon", "station_id", "site_id", "point_id"]], on=["lat", "lon"])

    def drop(mask, why):
        nonlocal x
        x = x[~mask]; log.append((why, int(mask.sum()), len(x)))
    drop(x.duplicated(), "exact duplicates")
    drop(x.duplicated(["date", "station_id"]), "duplicate station and date")
    drop(x.pm25.isna(), "missing PM2.5")
    drop(x.pm25 <= C.PM_LOW, "PM2.5 <= 0")
    drop(x.pm25 >= C.PM_HIGH, "PM2.5 >= 500")
    st["n_valid"] = st.station_id.map(x.station_id.value_counts()).fillna(0).astype(int)
    st["status"] = np.select([st.n_valid == 0, st.match_deg > C.MAX_MATCH_DEG, st.n_valid < C.MIN_VALID_DAYS],
                             ["no valid PM2.5", "no satellite point within 0.25 deg", "fewer than 30 valid days"], "retained")
    status = x.station_id.map(st.set_index("station_id").status)
    for r in ("no satellite point within 0.25 deg", "fewer than 30 valid days"): drop(status.reindex(x.index) == r, "station excluded: " + r)
    x = x.drop(columns=["latitude", "longitude"]).merge(sat[["date", "point_id"] + C.PREDICTORS], on=["date", "point_id"], how="left")
    x["has_satellite_row"] = x.AOD.notna()
    return x.sort_values(["station_id", "date"]).reset_index(drop=True), st, pd.DataFrame(log, columns=["step", "rows_removed", "rows_left"])


def calendar(x, col):
    """[day x station] table on the full daily calendar: absent days are NaN, never filled."""
    return x.pivot(index="date", columns="station_id", values=col).reindex(pd.date_range(x.date.min(), x.date.max()))
