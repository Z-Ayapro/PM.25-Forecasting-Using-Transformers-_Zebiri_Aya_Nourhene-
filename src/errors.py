"""Error analysis on the saved test predictions, and the figures of milestone 3."""
import numpy as np
import pandas as pd
from src import config as C, metrics as M
from src.plot_style import *

NAMES = dict(persistence_pm25="Persistence", elasticnet_pm25="ElasticNet", xgb_pm25="XGBoost", transformer_pm25="Transformer"); COL = dict(zip(NAMES, ("#777777", AQUA, ORANGE, BLUE))); T_ = "transformer_pm25"
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def table(P, by):
    """RMSE, MAE and bias by group and model; seeds are averaged at the end"""
    R = [dict(group=g, model=m, seed=s, n=len(q), rmse=M.rmse(q.y, q.y_pred), mae=M.mae(q.y, q.y_pred), bias=(q.y_pred - q.y).mean()) for (g, m, s), q in P.groupby([by, "model_id", "seed"], sort=False)]
    return pd.DataFrame(R).groupby(["group", "model"])[["n", "rmse", "mae", "bias"]].mean().reset_index().rename(columns={"group": by})


def analysis():
    P = pd.read_parquet(C.AUX / "test/predictions.parquet"); P["season"] = P.target_date.dt.month.map(SEASON); P["level"] = pd.cut(P.y, [0, 10, 25, 50, np.inf], right=False, labels=["<10", "10-25", "25-50", ">50"]).astype(str); P["month"] = P.target_date.dt.strftime("%Y-%m"); st = pd.read_csv(C.AUX / "stations.csv")[["station_id", "sensor_name", "lat", "lon"]]; R = {}
    for b in ("season", "level", "month", "station_id"): R[b] = table(P, b); (R[b].merge(st, on="station_id") if b == "station_id" else R[b]).round(4).to_csv(C.AUX / f"errors_by_{b}.csv", index=False)
    dev = set(pd.read_parquet(C.PROC / "samples.parquet").query("partition == 'development'").station_id); P["station"] = np.where(P.station_id.isin(dev), "known station", "new station"); R["station"] = table(P, "station"); R["station"].round(4).to_csv(C.AUX / "errors_known_new_station.csv", index=False)
    Q = P.groupby(["model_id", "sample_id", "station_id", "target_date", "y", "pm25_origin"]).y_pred.mean().reset_index(); q = Q[Q.model_id == T_].assign(error=lambda d: d.y_pred - d.y); w = q.reindex(q.error.abs().sort_values(ascending=False).index).head(15).merge(st, on="station_id"); w.assign(target_date=w.target_date.dt.date).round(2).to_csv(C.AUX / "worst_test_errors.csv", index=False)
    f, ax = plt.subplots(1, 3, figsize=(13, 3.6)); h = ax[0].hexbin(q.y_pred, q.error, gridsize=45, bins="log", cmap=SEQ, mincnt=1, extent=(0, 50, -60, 40)); ax[0].axhline(0, color=INK, lw=.8); ax[0].set(title="Transformer: error against prediction", xlabel="predicted PM2.5 (µg/m³)", ylabel="predicted − observed", ylim=(-60, 40)); f.colorbar(h, ax=ax[0], label="days (log)")
    for a, b, o, t in ((ax[1], "season", ["winter", "spring", "summer", "autumn"], "RMSE by season (µg/m³)"), (ax[2], "level", ["<10", "10-25", "25-50", ">50"], "Mean error by observed level (µg/m³)")):
        V = R[b].pivot(index=b, columns="model", values="rmse" if b == "season" else "bias").loc[o]
        for i, m in enumerate(NAMES): a.bar(np.arange(4) + (i - 1.5) * .2, V[m], .18, color=COL[m], label=NAMES[m])
        a.set(title=t, xticks=range(4), xticklabels=o)
    ax[2].axhline(0, color=INK, lw=.8); ax[1].legend(fontsize=7, ncol=2); ax[1].set_ylim(0, R["season"].rmse.max() * 1.3); save(f, "25_error_analysis")
    s = R["station_id"].merge(st, on="station_id"); s = s[(s.model == T_) & (s.n >= 30)]; f, ax = plt.subplots(figsize=(10, 3.9)); k = ax.scatter(s.lon, s.lat, c=s.rmse, s=30 + s.n / 5, cmap=SEQ, edgecolor="white", lw=.8, vmax=s.rmse.quantile(.95)); f.colorbar(k, ax=ax, label="RMSE (µg/m³)", extend="max"); ax.set(title="Transformer: test RMSE by station (size = number of days, at least 30)", xlabel="longitude", ylabel="latitude"); save(f, "26_station_errors")
    return R, w


def robustness():
    import json
    from src import stats as S
    Z = S.sizes(); f, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for m, q in Z.groupby("model"): ax[0].plot(100 * q.share, q.rmse, marker="o", lw=2, ms=5, color=COL[m], label=NAMES[m])
    ax[0].set(title="RMSE by training size, temporal fold 5 (µg/m³)", xlabel="% of the training dates, most recent first", xticks=[10, 25, 50, 75, 100]); ax[0].legend(fontsize=8)
    A = pd.DataFrame([json.loads(p.read_text()) for p in (C.AUX / "phase5/sensitivity").glob("*.json")]); A["label"] = A.variant.str.replace("_", " ") + A.parameter.map(lambda v: f" ({v})" if isinstance(v, str) else ""); L = ["seed 0", "seed 1", "seed 2", "hp up (d_model)", "hp down (learning_rate)"]; L += [v for v in A.label.unique() if v not in L]
    for r, c, d in ((1, BLUE, -.18), (2, ORANGE, 0), (3, AQUA, .18)): q = A[A["rank"] == r].set_index("label").reindex(L); ax[1].scatter(q.rmse, np.arange(len(L)) + d, color=c, s=36, label=f"configuration {r}")
    ax[1].set(title="Final search: inner RMSE of the top 3 (µg/m³)", yticks=range(len(L)), yticklabels=L); ax[1].invert_yaxis(); ax[1].legend(fontsize=7); save(f, "22_robustness"); A[["rank", "variant", "parameter", "seed", "rmse", "epoch"]].sort_values(["rank", "variant"]).to_csv(C.AUX / "sensitivity.csv", index=False); return Z, A


def ablation():
    A = pd.read_csv(C.RESULTS / "ablation.csv"); A = A[A.cv_fold == -1]; O = ["remove_pm25_history", "remove_lags_rolling", "remove_calendar", "remove_meteo", "remove_AOD", "remove_NO2_CO_O3", "without_missing_indicator", "log1p_target"]; f, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for a, s in zip(ax, ("temporal", "spatial")):
        for i, m in enumerate(list(NAMES)[1:]):
            q = A[(A.model_id == m) & (A.cv_scheme == s) & (A.ablation_axis != "validation_scheme")].set_index("variant").reindex(O); y = np.arange(len(O)) + (i - 1) * .25; g = q.delta_vs_full.abs() < 100
            a.errorbar(q.delta_vs_full[g], y[g], xerr=[(q.delta_vs_full - q.delta_ci_lower)[g], (q.delta_ci_upper - q.delta_vs_full)[g]], fmt="o", ms=5, lw=1.5, color=COL[m], label=NAMES[m])
            for j in np.where((q.delta_vs_full >= 100).values)[0]: a.text(.45, y[j], "ElasticNet: error explodes (fold 3)", va="center", fontsize=7, color=INK)
        a.axvline(0, color=INK, lw=.8); a.set(title=f"Change of RMSE, {s} folds (µg/m³)", yticks=range(len(O)), yticklabels=[o.replace("_", " ") for o in O])
    ax[0].invert_yaxis(); ax[0].legend(fontsize=8, loc="center right"); save(f, "23_ablation"); return A


def explain():
    from src.explain import BASE
    I = pd.read_csv(C.AUX / "feature_importance_by_scheme.csv"); V = I[I.scheme == "temporal"].groupby(["feature", "model_id"]).importance.agg(["mean", "std"]).unstack(); o = V["mean"].mean(axis=1).sort_values(ascending=False).index; rest = [b for b in o if b != "pm25"]; f, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 2.4]})
    for i, m in enumerate(list(NAMES)[1:]):
        ax[0].bar(i, V["mean"][m]["pm25"], .6, color=COL[m], yerr=V["std"][m]["pm25"], ecolor=MUTED); ax[1].barh(np.arange(len(rest)) + (i - 1) * .27, V["mean"][m][rest], .25, color=COL[m], label=NAMES[m], xerr=V["std"][m][rest], error_kw=dict(ecolor=MUTED, lw=.8))
    ax[0].set(title="PM2.5 history", xticks=range(3), xticklabels=list(NAMES.values())[1:], ylabel="increase of RMSE (µg/m³)"); ax[1].set(title="All other variables (different scale)", yticks=range(len(rest)), yticklabels=[b.replace("_", " ") for b in rest], xlabel="increase of RMSE when shuffled (µg/m³); bars: std of 5 folds"); ax[1].invert_yaxis(); ax[1].legend(fontsize=8, loc="lower right"); save(f, "24_importance")
    L = pd.concat([pd.read_csv(C.AUX / f"explain/local_{m}.csv") for m in list(NAMES)[1:]]); K = [k for k in L.case.unique() if not k.startswith("largest error")]; f, ax = plt.subplots(1, len(K), figsize=(14, 3.6), sharey=True)
    for a, k in zip(ax, K):
        for i, m in enumerate(list(NAMES)[1:]): q = L[(L.case == k) & (L.model == m)].iloc[0]; a.barh(np.arange(len(BASE)) + (i - 1) * .27, [q[f"effect_{b}"] for b in BASE], .25, color=COL[m], label=NAMES[m])
        a.axvline(0, color=INK, lw=.8); a.set(title=f"{k}: {q.observed:.0f} (today {q.today:.0f})", yticks=range(len(BASE)), yticklabels=[b.replace("_", " ") for b in BASE])
    ax[0].invert_yaxis(); ax[0].legend(fontsize=7); ax[len(K) // 2].set_xlabel("effect on the prediction (µg/m³)"); save(f, "27_local_cases"); L.round(3).to_csv(C.AUX / "local_cases.csv", index=False); return V, L



def extras():
    """error by horizon, and mean absolute Shapley value"""
    R = pd.read_csv(C.RESULTS / "results.csv"); g = R[(R.dataset_split == "validation") & (R.niveau == "global") & (R.cv_scheme == "temporal")]; I = pd.read_csv(C.RESULTS / "feature_importance.csv").query("method == 'shap'"); f, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for a, k in zip(ax, ("rmse", "mae")):
        for m in NAMES: q = g[(g.model_id == m) & (g.metric == k)].sort_values("horizon_step"); a.plot(q.horizon_step, q.value, marker="o", lw=2, ms=5, color=COL[m], label=NAMES[m])
        a.set(title=f"{k.upper()} by horizon, temporal folds (µg/m³)", xticks=[1, 3, 7], xlabel="days ahead")
    ax[0].legend(fontsize=8); V = I.groupby(["feature", "model_id"]).importance.mean().unstack(); o = V.mean(axis=1).sort_values(ascending=False).index
    for i, m in enumerate(list(NAMES)[1:]): ax[2].barh(np.arange(len(o)) + (i - 1) * .27, V.loc[o, m], .25, color=COL[m], label=NAMES[m])
    ax[2].set(title="Mean absolute SHAP value (µg/m³, log scale)", xscale="log", xlim=(1e-3, None), yticks=range(len(o)), yticklabels=[b.replace("_", " ") for b in o]); ax[2].invert_yaxis(); ax[2].legend(fontsize=7, loc="lower right"); save(f, "28_horizon_shap"); return g, V


if __name__ == "__main__": extras(); analysis(); robustness(); ablation(); explain(); print("figures ok")
