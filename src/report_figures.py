"""Three figures of the reports, drawn from saved files only: architecture, forecasts on the final test, cost against error. No model is run."""
import json
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from src import config as C
from src.plot_style import *

T_, E_, P_ = "transformer_pm25", "elasticnet_pm25", "persistence_pm25"; DAYS, MIN_DAYS, HARD = 90, 30, "Vila-seca"


def stations():
    """typical station: Transformer test RMSE closest to the median of the stations with at least MIN_DAYS test days; difficult station: HARD"""
    e = pd.read_csv(C.AUX / "errors_by_station_id.csv"); e = e[(e.model == T_) & (e.n >= MIN_DAYS)]; med = e.rmse.median(); a = e.loc[(e.rmse - med).abs().idxmin()]; b = e[e.sensor_name == HARD]; assert len(b) == 1
    return a, b.iloc[0], med, len(e)


def forecast():
    a, b, med, n = stations(); P = pd.read_parquet(C.AUX / "test/predictions.parquet"); f, ax = plt.subplots(2, 1, figsize=(11, 5.2)); top = None
    for x, s, t in zip(ax, (a, b), ("typical station", "difficult station")):
        q = P[P.station_id == s.station_id]; d0 = q.target_date.min(); q = q[q.target_date < d0 + pd.Timedelta(days=DAYS)]; days = pd.date_range(d0, periods=DAYS)
        y = q.groupby("target_date").y.first().reindex(days); z = {m: q[q.model_id == m].groupby("target_date").y_pred.mean().reindex(days) for m in (T_, E_)}      # absent days stay NaN: the line is cut
        x.plot(days, y, color=INK, lw=1.3, marker="o", ms=2.5, label="Observed"); x.plot(days, z[E_], color=AQUA, lw=1.6, marker="o", ms=2, label="ElasticNet"); x.plot(days, z[T_], color=BLUE, lw=1.6, marker="o", ms=2, label="Transformer")
        x.set(title=f"{s.sensor_name}, {t} (Transformer RMSE on its whole test period: {s.rmse:.2f} µg/m³)", ylabel="PM2.5 (µg/m³)", ylim=(0, None)); x.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b %Y")); x.margins(x=.01)
        if s is b: top = dict(date=y.idxmax(), y=y.max(), pred=z[T_][y.idxmax()], pred_e=z[E_][y.idxmax()])
    ax[0].legend(ncol=3, loc="upper right"); ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.15); save(f, "30_forecast_examples"); return dict(typical=a, hard=b, median=med, n=n, top=top)


def architecture():
    z = json.loads((C.ROOT / "configs/frozen.json").read_text()); h = z["models"][T_]["hyperparameters"]; w, d, k, l = z["window"], h["d_model"], h["num_heads"], h["num_layers"]; ch = 14
    f, ax = plt.subplots(figsize=(11, 3.3)); ax.set(xlim=(0, 110), ylim=(0, 33)); ax.axis("off")
    B = [("Input window", f"{w} days ×\n{ch} channels", f"{w} × {ch}"), ("Projection", "linear layer\n+ learned position", f"{w} × {d}"), ("Encoder", f"{l} layer{'s' if l > 1 else ''}, {k} heads\nfeed-forward {2 * d}", f"{w} × {d}"), ("Day t only", "last position,\nnormalised", f"{d}"), ("Add calendar", "sine and cosine\nof day t+1", f"{d} + 2 = {d + 2}"), ("Small network", f"{d + 2} → {d} → 1\n(GELU)", "1"), ("Forecast", "PM2.5 of\nday t+1", "")]; W, G = 12.6, 3.3
    for i, (t, s, o) in enumerate(B):
        x = .4 + i * (W + G); hot = i == 2; ax.add_patch(FancyBboxPatch((x, 13), W, 12, boxstyle="round,pad=0,rounding_size=1", fc=BLUE if hot else "#eaf3fd", ec=BLUE, lw=1)); c = "white" if hot else INK
        ax.text(x + W / 2, 22, t, ha="center", va="center", weight="bold", fontsize=9, color=c); ax.text(x + W / 2, 17, s, ha="center", va="center", fontsize=7.8, color=c)
        if o: ax.annotate("", (x + W + G - .2, 19), (x + W + .2, 19), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2)); ax.text(x + W + G / 2, 27, o, ha="center", va="bottom", fontsize=8.5, weight="bold", color=BLUE)
    ax.text(.4, 31.6, "Size of the data after each step:", fontsize=8, color=MUTED, va="center")
    x = .4 + 2 * (W + G) + W / 2; ax.annotate("", (x, 12.8), (x, 8), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4)); ax.text(x, 4.6, "Mask: days without a PM2.5 record are hidden\nfrom the attention, not filled", ha="center", va="center", fontsize=8.2, color=INK, bbox=dict(boxstyle="round,pad=.45", fc="white", ec=ORANGE)); save(f, "29_architecture")


def cost_facts():
    r = pd.read_csv(C.AUX / "test/scores.csv").query("part == 'all'").groupby("model").rmse.mean(); m = [k for k in r.index if k != P_]
    return r, {k: json.loads((C.AUX / f"phase5/final/{k}.json").read_text())["search_time_sec"] / 60 for k in m}


def cost(names, colours):
    r, t = cost_facts(); f, ax = plt.subplots(figsize=(8, 3.3)); ax.axhline(r[P_], color=colours[P_], lw=1.6, ls="--"); ax.text(.21, r[P_] - .02, f"{names[P_]}: {r[P_]:.2f} (no training)", va="top", fontsize=8.5, color=MUTED)
    for m, v in t.items(): ax.scatter(v, r[m], s=80, color=colours[m], zorder=3); ax.annotate(f"{names[m]}\n{v:.1f} min, RMSE {r[m]:.2f}", (v, r[m]), (0, 10), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    ax.set(xscale="log", xlim=(.2, 200), ylim=(5.1, 6), xlabel="time of the final search (minutes, log scale)", ylabel="RMSE on the final test (µg/m³)", title="Cost and error of the four models"); ax.set_xticks([1, 10, 100], ["1", "10", "100"]); save(f, "31_cost_benefit")
