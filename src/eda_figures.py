"""EDA figures. Associations, lead-lag and ACF use development dates only."""
import numpy as np
import pandas as pd
from scipy import stats
from src import config as C
from src.data_loader import calendar
from src.diagnostics import acf, pacf
from src.plot_style import *

SHORT = dict(pm25="PM2.5", temperature_celsius="temperature", pressure_mb="pressure")
name = lambda v: SHORT.get(v, v)


def distributions(x):
    y = x.pm25; f, ax = plt.subplots(1, 2, figsize=(9, 2.9)); ax[0].hist(y.clip(upper=80), 80, color=BLUE); ax[0].set(title=f"PM2.5 clipped at 80 (skewness {y.skew():.1f}, max {y.max():.0f})", xlabel="µg/m³", ylabel="station-days")
    for t in (25, 50): ax[0].axvline(t, color=RED, lw=1); ax[0].text(t + 1, ax[0].get_ylim()[1] * .85, f"> {t}: {100 * (y > t).mean():.2f} %", fontsize=8)
    ax[1].hist(np.log1p(y), 80, color=BLUE); ax[1].set(title=f"log1p(PM2.5) (skewness {np.log1p(y).skew():.2f})", xlabel="log1p(µg/m³)"); save(f, "01_target_distribution")
    f, ax = plt.subplots(2, 9, figsize=(16, 4), gridspec_kw={"height_ratios": [3, 1]})
    for i, v in enumerate(C.VARIABLES):
        s = x[v].dropna(); s = s.clip(upper=s.quantile(.999)); ax[0, i].hist(s, 50, color=BLUE); ax[0, i].set_title(f"{name(v)} ({C.UNITS[v]})", fontsize=8); ax[1, i].boxplot(s, orientation="horizontal", widths=.6, flierprops=dict(ms=2, mec=BLUE), medianprops=dict(color=ORANGE))
        for a in ax[:, i]: a.set_yticks([]); a.locator_params(axis="x", nbins=3)
    save(f, "02_histograms_boxplots")


def missingness(x):
    q = x[x.has_satellite_row]; g = q.groupby(q.date.dt.to_period("Q"))[C.GASES].agg(lambda s: 100 * s.isna().mean()); f, ax = plt.subplots(1, 2, figsize=(10, 2.9)); t = g.index.to_timestamp()
    ax[0].plot(t, g.NO2, color=BLUE, lw=2, label="NO2 and CO (identical)"); ax[0].plot(t, g.O3, color=ORANGE, lw=2, label="O3"); ax[0].legend(); ax[0].set(title="Gas values missing when a satellite row exists", ylabel="%")
    n = x.groupby(x.date.dt.year).has_satellite_row.agg(["size", "sum"]); ax[1].bar(n.index - .2, n["size"], .38, color=BLUE, label="valid PM2.5 days"); ax[1].bar(n.index + .2, n["sum"], .38, color=ORANGE, label="with a satellite row"); ax[1].legend(); ax[1].set(title="Station-days per year", xticks=n.index); save(f, "03_missingness")
    P = calendar(x, "pm25").notna().resample("MS").mean().T * 100; P = P.iloc[np.argsort((P > 0).values.argmax(1), kind="stable")]; f, ax = plt.subplots(figsize=(9, 4.6)); im = ax.imshow(P, aspect="auto", cmap=SEQ, extent=[P.columns[0].year + .87, P.columns[-1].year + .33, len(P), 0], interpolation="nearest"); ax.grid(False)
    ax.set(title="PM2.5 coverage by station and month", ylabel="station (by first record)"); f.colorbar(im, label="% of days"); save(f, "04_station_coverage")


def relations(d):
    f, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    for a, m in zip(ax, ("pearson", "spearman")):
        R = d[C.VARIABLES].corr(m).values; im = a.imshow(R, cmap=DIV, vmin=-1, vmax=1); a.grid(False); a.set_title(m.capitalize()); a.set_xticks(range(9), map(name, C.VARIABLES), rotation=45, ha="right"); a.set_yticks(range(9), map(name, C.VARIABLES) if m == "pearson" else [""] * 9)
        for i in range(9):
            for j in range(9): a.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(R[i, j]) > .6 else INK)
    f.colorbar(im, ax=ax, shrink=.8); save(f, "05_correlations", tight=False)
    P = calendar(d, "pm25").values; W = {v: calendar(d, v).values for v in ("AOD", "NO2", "CO", "O3", "temperature_celsius", "wind_u", "wind_v")}; W = {**{k: W[k] for k in list(W)[:5]}, "wind speed": np.hypot(W["wind_u"], W["wind_v"])}; T = {}; f, ax = plt.subplots(figsize=(8, 3.3))
    for (v, z), c in zip(W.items(), (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN)):
        r = []
        for k in range(-3, 8):
            a, b = (z[:len(z) - k], P[k:]) if k >= 0 else (z[-k:], P[:k]); m = ~np.isnan(a) & ~np.isnan(b); r.append(stats.spearmanr(a[m], b[m])[0])
        T[v] = r; ax.plot(range(-3, 8), r, color=c, lw=2, label=name(v))
    ax.axvline(1, color=MUTED, ls=":", lw=1); ax.legend(loc="center left", bbox_to_anchor=(1, .5)); ax.set(title="Spearman correlation of X(t) with PM2.5(t+k)", xlabel="k (days); k = 1 is our task"); save(f, "08_lead_lag"); pd.DataFrame(T, index=pd.RangeIndex(-3, 8, name="k")).round(3).to_csv(C.AUX / "lead_lag.csv")
    q = d[d.has_satellite_row].copy(); q["season"] = q.date.dt.month.map(lambda m: ("DJF", "MAM", "JJA", "SON")[m % 12 // 3]); q["wind"] = pd.qcut(np.hypot(q.wind_u, q.wind_v), 3, labels=["low", "medium", "high"]); f, ax = plt.subplots(1, 2, figsize=(9, 2.7)); R = []
    for a, c, o in ((ax[0], "season", ["DJF", "MAM", "JJA", "SON"]), (ax[1], "wind", ["low", "medium", "high"])):
        r = [q[q[c] == k][["pm25", "AOD"]].corr("spearman").iloc[0, 1] for k in o]; a.bar_label(a.bar(o, r, color=BLUE, width=.55), fmt="%.2f", fontsize=8); a.set_title(f"Spearman(PM2.5, AOD) by {c}"); R += [(c, k, v) for k, v in zip(o, r)]
    save(f, "09_aod_context"); pd.DataFrame(R, columns=["by", "group", "spearman"]).round(3).to_csv(C.AUX / "aod_context.csv", index=False)


def time(x, d):
    f, ax = plt.subplots(1, 3, figsize=(12, 2.9))
    for a, k, t in ((ax[0], x.date.dt.month, "PM2.5 by month (median, IQR)"), (ax[1], x.date.dt.year, "PM2.5 by year (median, IQR)")): q = x.groupby(k).pm25.quantile([.25, .5, .75]).unstack(); a.fill_between(q.index, q[.25], q[.75], color=BLUE, alpha=.2, lw=0); a.plot(q.index, q[.5], color=BLUE, lw=2); a.set(title=t, ylim=0)
    g = x.groupby(x.date.dt.year).pm25; h = g.agg(n="size", median="median", iqr=lambda s: s.quantile(.75) - s.quantile(.25), pct_above_25=lambda s: 100 * (s > 25).mean(), pct_above_50=lambda s: 100 * (s > 50).mean()); h.round(2).to_csv(C.AUX / "drift_by_year.csv"); ax[2].bar(h.index, h.pct_above_25, color=BLUE, width=.7); ax[2].set(title="Days > 25 µg/m³ (%), 2026: Jan–Apr"); save(f, "06_seasonality_drift")
    A = calendar(d, "pm25").values.T; A = A[(~np.isnan(A)).sum(1) >= 365]; r = np.nanmean([[acf(s, k) for k in range(1, 31)] for s in A], 0); p = pacf(r); pd.DataFrame({"lag": range(1, 31), "acf": r, "pacf": p}).round(4).to_csv(C.AUX / "acf_pacf.csv", index=False); f, ax = plt.subplots(1, 2, figsize=(9, 2.6))
    for a, v, t in ((ax[0], r, f"ACF of PM2.5 (mean of {len(A)} stations)"), (ax[1], p, "PACF of PM2.5")): a.bar(range(1, 31), v, color=BLUE, width=.6); a.set(title=t, xlabel="lag (calendar days)")
    save(f, "07_acf_pacf")


def space(x, st):
    m = x.groupby("station_id").pm25.agg(["median", "size"]); s = st.set_index("station_id").join(m); k = s[s.status == "retained"]; e = s[s.status != "retained"]; f, ax = plt.subplots(figsize=(9, 4.6)); z = ax.scatter(k.lon, k.lat, c=k["median"].clip(upper=15), s=15 + k["size"] / 12, cmap=SEQ, edgecolor="white", lw=.8); ax.scatter(e.lon, e.lat, marker="x", color=MUTED, s=22, label="excluded"); ax.legend(loc="upper left"); ax.set_aspect(1.28)
    ax.set(title="Stations: median PM2.5 (colour, capped at 15) and valid days (size)", xlabel="longitude", ylabel="latitude"); f.colorbar(z, shrink=.8, label="µg/m³"); save(f, "10_station_map"); k[["sensor_name", "median", "size"]].sort_values("median").round(2).to_csv(C.AUX / "station_medians.csv")
    o = k["median"].sort_values().index; f, ax = plt.subplots(figsize=(13, 3)); ax.boxplot([x.pm25[x.station_id == i].clip(upper=60) for i in o], showfliers=False, medianprops=dict(color=ORANGE), boxprops=dict(color=BLUE), whiskerprops=dict(color="#aaaaaa"), capprops=dict(color="#aaaaaa")); ax.set_xticks([]); ax.set(title="PM2.5 distribution of the 108 stations, ordered by median", xlabel="station", ylabel="µg/m³"); save(f, "11_station_distributions")


def main():
    x = pd.read_parquet(C.PROC / "clean.parquet"); d = x[x.date < C.TEST_START]; distributions(x); missingness(x); relations(d); time(x, d); space(x, pd.read_csv(C.AUX / "stations.csv")); print("figures ok")
