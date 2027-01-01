"""Final technical report (PDF), following the 15 sections of the protocol. All numbers are read from the result files."""
import json
import numpy as np
import pandas as pd
from src import config as C, consolidate as K, errors as E, report_figures as RF, stats as S
from src.models.transformer import MAX_LEN
from src.report_milestone import *
from src.sections_phase1 import table
from src.splits import inner_split

OUT = C.ROOT / "reports/generated/Final_Report_G19.pdf"; OUT.parent.mkdir(parents=True, exist_ok=True); N = NAMES; T_ = "transformer_pm25"; TR = ["elasticnet_pm25", "xgb_pm25", T_]
gain = lambda x, y: 100 * (y - x) / y
nice = lambda b: {"pm25": "PM2.5 history", "temperature_celsius": "temperature", "pressure_mb": "pressure", "wind_u": "wind u", "wind_v": "wind v", "missing_indicators": "missing indicators"}.get(b, b)
pv = lambda p: "< 0.001" if p < .001 else f"{p:.3f}"
yes = lambda v: "yes" if v else "no"


def numbers():
    R = pd.read_csv(C.RESULTS / "results.csv"); c = pd.read_csv(C.RESULTS / "comparisons.csv").set_index("comparison_id"); A = pd.read_csv(C.RESULTS / "ablation.csv"); I = pd.read_csv(C.RESULTS / "feature_importance.csv").query("method == 'permutation'"); B = pd.read_csv(C.RESULTS / "ranking_stability.csv"); return R, c, A, I, B


def cv_table(R):
    g = R[(R.dataset_split == "validation") & (R.niveau == "global") & (R.horizon_step == 1)].set_index(["cv_scheme", "model_id", "metric"]).sort_index(); O = []
    for s, t in (("temporal", "temporal (main)"), ("spatial", "spatial"), ("random_diagnostic", "random (diagnostic)")):
        for m in N: q = g.loc[(s, m)]; r = q.loc["rmse"]; O.append([t, N[m], f"{r.value:.2f} ± {r['std']:.2f}", f"{r.ci_lower:.2f} to {r.ci_upper:.2f}", f"{100 * r['std'] / r.value:.0f}", f"{q.loc['mae'].value:.2f} ± {q.loc['mae']['std']:.2f}", f"{q.loc['r2'].value:.2f}", f"{q.loc['mase'].value:.3f}", f"{q.loc['smape'].value:.1f}"])
    return pd.DataFrame(O, columns=["validation", "model", "RMSE", "95% CI", "CV %", "MAE", "R²", "relative MAE", "sMAPE"]), g


def inner_validation():
    """the inner validation set of the final search (also used for the sensitivity runs), and the weight of its largest value in the squared error of persistence"""
    d = pd.read_parquet(C.ROOT / "data/processed/samples.parquet"); d = d[d.partition == "development"].reset_index(drop=True); v = d.iloc[inner_split(d, np.arange(len(d)), "temporal")[1]]; e = (v.y - v.pm25_origin) ** 2; day = lambda x: f"{x.day} {x:%B %Y}"
    return dict(n=len(v), first=day(v.target_date.min()), last=day(v.target_date.max()), top=v.y.max(), share=100 * e[v.y.idxmax()] / e.sum())


def comp_table(c, prefix, tests):
    O = []
    for i, (a, b) in enumerate(S.PAIRS, 1):
        r = c.loc[f"{prefix}.{tests[0]}{i}"]; q = [f"{N[a]} − {N[b]}", f"{r.delta:+.3f}", f"{r.delta_ci_lower:+.2f} to {r.delta_ci_upper:+.2f}"] + ([f"{r.effect_size:.2f}"] if len(tests) == 1 else [])
        for t in tests: z = c.loc[f"{prefix}.{t}{i}"]; q += [pv(z.p_value_corrected)]
        O.append(q + [yes(all(c.loc[f"{prefix}.{t}{i}"].significant for t in tests)), yes(r.practically_relevant)])
    return pd.DataFrame(O, columns=["pair", "Δ RMSE", "95% CI"] + (["r"] if len(tests) == 1 else []) + (["p (Holm)"] if len(tests) == 1 else ["p DM (Holm)", "p permutation (Holm)"]) + ["significant", "≥ 5% of mean PM2.5"])


def build():
    R, c, A, I, B = numbers(); cv, g = cv_table(R); rm = lambda s, m, k="rmse": g.loc[(s, m, k)].value; Q = pd.read_csv(C.AUX / "test/scores.csv"); t = Q.groupby(["part", "model"]).mean(numeric_only=True); a = t.loc["all"]; F = pd.read_csv(C.AUX / "cv_temporal_rmse.csv").set_index("model"); no3 = F[["1", "2", "4", "5"]].mean(axis=1); wins = (F[[str(k) for k in range(1, 6)]].idxmin() == T_).sum()
    fz = json.loads((C.ROOT / "configs/frozen.json").read_text())["models"]; st = pd.read_csv(C.AUX / "stations.csv"); log = pd.read_csv(C.AUX / "cleaning_log.csv"); Z = S.sizes().pivot(index="model", columns="share", values="rmse")
    G = A[A.cv_fold == -1].set_index(["model_id", "cv_scheme", "variant"]); ab = pd.DataFrame([[v.replace("_", " ")] + [("explodes (fold 3)" if abs(x := G.loc[(m, s, v)].delta_vs_full) > 100 else f"{x:+.2f}") if (m, s, v) in G.index else "–" for s in ("temporal", "spatial") for m in TR] for v in ["remove_pm25_history", "remove_lags_rolling", "remove_calendar", "remove_meteo", "remove_AOD", "remove_NO2_CO_O3", "without_missing_indicator", "log1p_target"]], columns=["variant"] + [f"{N[m]}, {s}" for s in ("temporal", "spatial") for m in TR]); d = lambda v, s="temporal", m=T_: G.loc[(m, s, v)].delta_vs_full
    M = I.groupby(["model_id", "feature"]).importance.mean().unstack(0); im = pd.DataFrame([[nice(b)] + [f"{M.loc[b, m]:+.3f}" for m in TR] for b in M.mean(axis=1).sort_values(ascending=False).index], columns=["variable"] + [N[m] for m in TR]); second = {m: M[m].drop("pm25").nlargest(3) for m in TR}
    sb = B.assign(what=[f"{N[x]}" if x == y else f"{N[x]} / {N[y]}" for x, y in zip(B.model_a, B.model_b)]); j3 = pd.read_csv(C.AUX / "ranking_stability_top3.csv"); sb["j3"] = j3.jaccard_top3.values; sbt = pd.DataFrame([[r.comparison_axis.replace("_", " "), r.what, r.notes.replace("mean importance, ", "").replace(": mean of the 10 pairs of folds", ""), f"{r.spearman_rho:.2f}", f"{r.j3:.2f}", f"{r.jaccard_top5:.2f}", yes(r.rho_threshold_met and r.jaccard_threshold_met)] for r in sb.itertuples()], columns=["axis", "model(s)", "compared", "Spearman ρ", "Jaccard top 3", "Jaccard top 5", "both thresholds met"]); ok = int((B.rho_threshold_met & B.jaccard_threshold_met).sum())
    se = pd.read_csv(C.AUX / "errors_by_season.csv").pivot(index="season", columns="model", values="rmse").loc[["winter", "spring", "summer", "autumn"], list(N)]; lv = pd.read_csv(C.AUX / "errors_by_level.csv").set_index(["level", "model"]); ns = pd.read_csv(C.AUX / "errors_known_new_station.csv").set_index(["station", "model"]); W = pd.read_csv(C.AUX / "worst_test_errors.csv").head(6); L = pd.read_csv(C.AUX / "local_cases.csv"); sm = pd.read_csv(C.AUX / "sensitivity.csv")
    runs = [json.loads(p.read_text()) for p in (C.AUX / "cv/runs").glob("*__temporal__*__full.json")]; cost = []; ti = pd.read_csv(C.AUX / "test/runs.csv").groupby("model").mean(numeric_only=True); fs = {m: json.loads((C.AUX / f"phase5/final/{m}.json").read_text()) for m in TR}
    for m in TR: cost.append([N[m], fs[m]["n_trials"], f"{fs[m]['search_time_sec'] / 60:.1f}", f"{ti.fit_time_sec[m]:.1f}", f"{1e3 * ti.inference_time_sec[m] / a.n[m] * 1000:.2f}", f"{ti.model_size_mb[m]:.3f}", f"{int(ti.n_trees[m])} trees" if m == "xgb_pm25" else f"{int(ti.n_parameters[m]):,} weights"])
    cost = pd.DataFrame(cost, columns=["model", "trials", "final search (min)", "one fit (s)", "prediction (ms per 1,000)", "size (MB)", "complexity"]); dm = lambda i, k="rmse": c.loc[f"F.{k}.dm.{i}"]; pm = lambda i, k="rmse": c.loc[f"F.{k}.perm.{i}"]
    ts = pd.DataFrame([[N[m], f"{a.rmse[m]:.2f}", f"{a.mae[m]:.2f}", f"{a.r2[m]:.2f}", f"{a.mase[m]:.3f}", f"{t.loc[('year_2025', m)].rmse:.2f}", f"{t.loc[('without_gibraltar', m)].rmse:.2f}", *[f"{a[f'rmse_{k}'][m]:.1f}" for k in M_LEVELS]] for m in N], columns=["model", "RMSE", "MAE", "R²", "relative MAE", "RMSE 2025", "RMSE without Gibraltar", "RMSE <10", "10-25", "25-50", ">50"])
    lc = pd.DataFrame([[k, f"{q.observed.iloc[0]:.0f}", f"{q.today.iloc[0]:.0f}"] + [f"{q[q.model == m].predicted.iloc[0]:.0f}" for m in TR] for k, q in L[~L.case.str.startswith("largest error")].groupby("case", sort=False)], columns=["day (fold 5)", "observed", "today", *[N[m] for m in TR]])
    wt = pd.DataFrame([[r.sensor_name, r.target_date, f"{r.pm25_origin:.0f}", f"{r.y:.0f}", f"{r.y_pred:.0f}"] for r in W.itertuples()], columns=["station", "target date", "PM2.5 today", "observed tomorrow", "Transformer"])
    best_ab = [v.replace("_", " ") for v in ("remove_calendar", "remove_meteo", "remove_AOD", "remove_NO2_CO_O3") if abs(d(v)) < .1 and abs(d(v, "spatial")) < .1]
    X = R[(R.dataset_split == "validation") & (R.niveau == "global") & (R.cv_scheme == "temporal")].set_index(["horizon_step", "model_id", "metric"]).sort_index(); hz = pd.DataFrame([[f"{h} day{'s' if h > 1 else ''}"] + [f"{X.loc[(h, m, 'rmse')].value:.2f} / {X.loc[(h, m, 'mae')].value:.2f}" for m in N] + [f"{X.loc[(h, T_, 'r2')].value:.2f}"] for h in (1, 3, 7)], columns=["horizon", *[f"{N[m]}, RMSE / MAE" for m in N], "R² Transformer"]); xr = lambda h, m, k="rmse": X.loc[(h, m, k)].value; first = {h: min(N, key=lambda m: xr(h, m)) for h in (1, 3, 7)}
    U = pd.read_csv(C.RESULTS / "feature_importance.csv").query("method == 'shap'"); sv = U.groupby(["model_id", "feature"]).importance.mean().unstack(0); share = {m: 100 * sv.loc["pm25", m] / sv[m].sum() for m in TR}; rho = {m: sv[m].corr(M[m], method="spearman") for m in TR}; sf = int((U[U.feature == "pm25"]["rank"] == 1).sum())
    tr_ = pd.concat([pd.read_csv(p) for p in sorted((C.AUX / "cv/trials").glob("transformer_pm25__temporal__*__full.csv"))]).state
    iv = inner_validation(); fz_window = json.loads((C.ROOT / "configs/frozen.json").read_text())["window"]; unused = (MAX_LEN - fz_window) * fz[T_]["hyperparameters"]["d_model"]
    fc = RF.forecast(); RF.architecture(); RF.cost(N, COL); cr, ct = RF.cost_facts(); hi, ho, pk = fc["typical"], fc["hard"], fc["top"]; lc_ = pd.read_csv(C.AUX / "cv_rmse_by_level.csv", index_col=0).loc["25_50"]; lt = a.rmse_25_50; P_ = "persistence_pm25"; E_ = "elasticnet_pm25"; th, thv = dm(5).practically_relevant_threshold, c.loc["T.rmse.5"].practically_relevant_threshold
    assert lc_.idxmin() == T_ and lc_.idxmax() == lt.idxmin() == a.rmse_gt50.idxmin() == P_ and abs(dm(5).delta) < th < abs(dm(4).delta) and not dm(5).practically_relevant and dm(4).practically_relevant and pk["y"] == W.y.max()
    summary = f"""## Abstract
We predict the PM2.5 of tomorrow at western Mediterranean stations from data available at the end of today. A small Transformer is compared with persistence, ElasticNet and XGBoost on identical samples, with nested temporal and spatial validation and one final test.

- **The Transformer has the lowest RMSE** on temporal folds ({rm('temporal', T_):.2f} µg/m³), on new stations ({rm('spatial', T_):.2f}) and on the final test ({a.rmse[T_]:.2f}, {gain(a.rmse[T_], a.rmse['persistence_pm25']):.0f}% below persistence).
- **Its advantage over simple models is small:** on the test, {gain(a.rmse[T_], a.rmse['xgb_pm25']):.1f}% below XGBoost and {gain(a.rmse[T_], a.rmse['elasticnet_pm25']):.1f}% below ElasticNet. Against XGBoost the difference is statistically significant on RMSE; against ElasticNet it is not. Neither difference is large enough to matter in practice by our 5% rule.
- **Almost all the information comes from past PM2.5.** Removing satellite, gas or weather variables hardly changes the error.
- **All trained models underestimate polluted days.** On the final test, persistence has a lower RMSE above 25 µg/m³.
- **The advantage of the Transformer does not extend to longer horizons:** in temporal validation, {N[first[3]]} has the lowest RMSE at 3 days and {N[first[7]]} at 7 days.
- **Recommendation:** for a region with few data, keep PM2.5 sensors and start with ElasticNet: almost the same quality at a much lower cost."""
    text = f"""# 1. Introduction
Fine particles (PM2.5) are harmful to health, and a forecast for the next day helps to warn people and to plan measures. The objective is to build and honestly evaluate a Transformer that forecasts PM2.5 one day ahead at ground stations, using station history and satellite and weather data.

# 2. Problem statement
At the end of day t, predict the daily mean PM2.5 of day t+1 at the same station, using only data dated up to t. Only the calendar of t+1 is known in advance.

- **RQ1 Performance:** does the Transformer predict better than persistence and simpler models?
- **RQ2 Robustness:** do the results hold in later periods and at new stations?
- **RQ3 Explanations:** which variables matter, and is this ranking stable?
- **RQ4 Cost and benefit:** is the extra cost justified?

# 3. Related work
The Transformer [1] replaces recurrence by attention between all positions of a sequence. Informer [2] adapts it to long time series, and AirFormer [3] applies it to air quality in China with a very large station network. Zeng et al. [4] show that simple linear models can equal or beat Transformers in long-term time-series forecasting. This is why we include a linear model, and not only persistence. XGBoost [5] and ElasticNet [6] are strong and cheap references for tabular data. Roberts et al. [7] show that random cross-validation is too optimistic when data are dependent in time or space, so our main validation is by time and by station.

# 4. Assigned technique: the Transformer
Each day of the window becomes a vector. Self-attention lets each day weigh all other days, then a small network transforms the result.

- **Assumptions:** the useful information is inside the window, and enough examples exist to learn the attention weights.
- **Strengths:** handles missing days with a mask, learns interactions, processes the window in parallel.
- **Limitations:** needs much data, has many settings, costs more, and attention weights are not an explanation of importance.

# 5. Architecture and pipeline
Raw files → audit and cleaning → samples (station, t, t+1) → folds by date and by site → preparation fitted on training data only → inner search → refit → one score per outer fold.

Our Transformer is encoder-only: linear projection, positional encoding, pre-norm layers (GELU, feed-forward of 2 × d_model), the representation of day t, then the calendar of the target day and a small network that returns one value. Absent days are masked. It is trained with AdamW, squared error, batches of 256, gradient clipping at 1 and early stopping (patience 8). Final configuration: {', '.join(f'{k} = {v}' for k, v in fz[T_]['hyperparameters'].items())}, {fz[T_]['epoch']} epochs, {int(ti.n_parameters[T_]):,} weights, of which {int(ti.n_parameters[T_]) - unused:,} are used with a {fz_window}-day window: the table of learned positions allows up to {MAX_LEN} days, so {MAX_LEN - fz_window} positions are never used.

[[29_architecture]] follows one sample through the model.

![Architecture of the final Transformer. The numbers above the arrows are the sizes of the data](../../figures/29_architecture.png)

ElasticNet and XGBoost receive tabular features from the same 14 days: PM2.5 lags, means, standard deviations and maxima, and recent values of the other variables.

# 6. Dataset and features
{log.rows_left.iloc[0]:,} raw station-days become **{log.rows_left.iloc[-1]:,} valid ones at {(st.status == 'retained').sum()} stations** (November 2016 to April 2026). We removed duplicates, PM2.5 ≤ 0 or ≥ 500 µg/m³, stations without a satellite point within 0.25°, and stations with fewer than 30 days. PM2.5 is never imputed.

- Median PM2.5 is 7.9 µg/m³ and the distribution is very skewed. The level changes with the season and the year ([[06_seasonality_drift]]). The mean autocorrelation at one day is 0.59 and drops quickly, so persistence is a serious baseline.
- 39% of station-days have no satellite row, and gases start only in 2018. These days are kept, with training medians and missingness indicators, because removing them would hide pollution episodes.
- Of 54 values above 100 µg/m³, 45 look like sensor errors. They are kept and flagged, because this cannot be proven.
- 22 stations exist only in the test period. The origin of some predictors and the dataset licence could not be verified.

![PM2.5 seasonality and drift](../../figures/06_seasonality_drift.png)

# 7. Experimental protocol
| Element | Choice |
|---|---|
| Samples | 50,403 development, 20,456 test (target dates from {C.TEST_START}), 1-day gap |
| Temporal validation (main) | 5 expanding folds on dates, 1-day gap |
| Spatial validation | 5 folds on sites (devices less than 1 km apart stay together) |
| Random validation | 5 folds, diagnostic only |
| Search | inside each training fold: 25 grid points (ElasticNet), 15 trials (XGBoost random search, Transformer Optuna [8]) |
| Seeds | 42, 43, 44 for XGBoost and the Transformer |
| Metrics | RMSE (primary), MAE, R², relative MAE, sMAPE; MAPE is misleading here because many values are near zero |
| Final test | settings frozen and committed, then scored once |

**Relative MAE** is the MAE of the model divided by the MAE of persistence on the same evaluated samples; below 1 is better than persistence. It differs from the classical MASE [9], which divides by the error of the naive forecast on the training data. In our CSV files, this metric keeps the name `mase` required by the file specification (`metric` column of `results.csv`).

The planned 50 trials were reduced to 15 because only a CPU was available. Optuna also stopped weak Transformer trials early (median pruning): {(tr_ == 'COMPLETE').sum()} of the {len(tr_)} trials of the temporal folds ran to the end. The 14-day window was chosen on inner validation; 7 and 30 days gave almost the same error. Spatial folds measure transfer to a new *instrumented* station, because the station still provides its own past PM2.5.

# 8. Quantitative results
## Cross-validation
{table(cv)}

CI: bootstrap over the 5 folds. CV %: standard deviation divided by the mean.

![Temporal validation: RMSE by fold (left) and by observed PM2.5 level, folds pooled (right)](../../figures/20_cv_results.png)

- The three trained models are very close ([[20_cv_results]], left). The Transformer is best in {wins} of the 5 temporal folds. Without fold 3, which contains most extreme values, ElasticNet is slightly better ({no3['elasticnet_pm25']:.2f} against {no3[T_]:.2f}).
- The panel by pollution level ([[20_cv_results]], right) describes the **temporal validation, not the final test**. Between 25 and 50 µg/m³ the order is different: here the Transformer has the lowest RMSE and persistence the highest ({lc_[T_]:.1f} against {lc_[P_]:.1f}), while on the final test persistence has the lowest ({lt[P_]:.1f} against {lt[T_]:.1f}).
- On MAE, no model really improves on persistence in the temporal folds (relative MAE about 1).
- On new stations, all trained models clearly improve on persistence. XGBoost has the lowest MAE there.
- The random split does not look optimistic for RMSE against the temporal folds: the differences are positive ({', '.join(f"{N[m]} {rm('random_diagnostic', m) - rm('temporal', m):+.2f}" for m in N)}). The folds contain different days, so this does not prove that random validation is safe.

## Final test
{table(ts)}

![Final test: RMSE of the four models for each month](../../figures/21_final_test_by_month.png)

For the mean RMSE, the order on the test confirms the cross-validation. The error changes much more between months than between models ([[21_final_test_by_month]]). The mean R² of {a.r2[T_]:.2f} means that about half of the day-to-day variation remains unexplained.

## Training size and sensitivity
[[22_robustness]] shows two checks: less training data, and small changes of the final settings.

![Training size (left) and sensitivity of the three best configurations (right)](../../figures/22_robustness.png)

- [[22_robustness]] (left): with only 10% of the training dates, the Transformer is the worst trained model ({Z.loc[T_, .1]:.2f}), while XGBoost already reaches {Z.loc['xgb_pm25', .1]:.2f}. From 25% on, the Transformer is the best. By the 5% rule, all models are already on their plateau at 10%.
- [[22_robustness]] (right): changing the seed, d_model or the learning rate moves the inner RMSE by at most {sm.rmse.max() - sm.rmse.min():.2f} µg/m³. The result does not depend on a lucky setting.
- These inner scores ({sm.rmse.min():.2f} to {sm.rmse.max():.2f}) come from the inner validation set of the final search ({iv['n']:,} samples, {iv['first']} to {iv['last']}). It contains several extreme values, so they are only comparable with each other, not with the cross-validation mean ({rm('temporal', T_):.2f}). One value ({iv['top']:.0f} µg/m³, a likely sensor error) accounts for about {iv['share']:.0f}% of persistence's squared error on this set. Since this set was used to select the final settings, this is a limitation.

## Longer horizons (optional part)
Mean of the 5 temporal folds. The settings are those selected for one day ahead, without a new search, and the final test period was not used.

{table(hz)}

![Error by horizon (left, centre) and mean absolute SHAP values (right)](../../figures/28_horizon_shap.png)

- The error grows with the horizon ([[28_horizon_shap]], left and centre). For the Transformer, the RMSE goes from {xr(1, T_):.2f} (1 day) to {xr(3, T_):.2f} (3 days) and {xr(7, T_):.2f} (7 days).
- Lowest mean RMSE: {', '.join(f"{N[first[h]]} at {h} day{'s' if h > 1 else ''}" for h in (1, 3, 7))}. As for one day, 5 folds are too few to prove a difference (`comparisons.csv`).
- Against persistence, the RMSE of the Transformer is {gain(xr(1, T_), xr(1, 'persistence_pm25')):.0f}%, {gain(xr(3, T_), xr(3, 'persistence_pm25')):.0f}% and {gain(xr(7, T_), xr(7, 'persistence_pm25')):.0f}% lower at 1, 3 and 7 days. All trained models gain more over persistence when the horizon grows.
- On MAE the Transformer is behind both simple models at 3 and 7 days ({xr(7, T_, 'mae'):.2f} at 7 days, against {xr(7, 'elasticnet_pm25', 'mae'):.2f} for ElasticNet). Settings chosen for one day may be less suitable here: we did not check this.

# 9. Statistical analysis
## Cross-validation: paired Wilcoxon test on 5 folds
{table(comp_table(c, 'T.rmse', ['']))}

**Limit of this test:** with 5 pairs, the smallest possible two-sided p-value is 0.0625. No result can be significant at 5%, whatever the models. "Not significant" does not mean "equivalent". The spatial folds lead to the same conclusion (`comparisons.csv`).

## Final test: daily loss differences
Diebold-Mariano test [10] with a variance robust to autocorrelation, and a permutation test by blocks of 7 days (10,000 draws). The unit is the day, because stations on the same day are not independent.

{table(comp_table(c, 'F.rmse', ['dm.', 'perm.']))}

- All three trained models have a significantly lower RMSE than persistence.
- Transformer against XGBoost: significant after correction (p = {pv(dm(3).p_value_corrected)} and {pv(pm(3).p_value_corrected)}). Transformer against ElasticNet: not significant after correction (p = {pv(dm(2).p_value_corrected)} and {pv(pm(2).p_value_corrected)}).
- The test RMSE is {a.rmse[T_]:.3f} for the Transformer, {a.rmse['xgb_pm25']:.3f} for XGBoost and {a.rmse['elasticnet_pm25']:.3f} for ElasticNet. Both gains are about {abs(dm(2).delta):.2f} µg/m³, which is below our practical threshold of {th:.3f} µg/m³ (5% of the mean PM2.5 of the test; for the folds above, the threshold is {thv:.3f}).
- ElasticNet − Persistence is just below this threshold ({abs(dm(5).delta):.4f} against {th:.4f}), so the last column says "no"; XGBoost − Persistence ({abs(dm(4).delta):.4f}) is just above it. The two gains are almost the same: this yes/no difference has no practical meaning.
- **On MAE, the three trained models cannot be separated** (Transformer − XGBoost {dm(3, 'mae').delta:+.3f}, p = {pv(dm(3, 'mae').p_value_corrected)}).

# 10. Ablation analysis
Each variant reuses the settings of the full model of the same fold. The table gives the change of RMSE (µg/m³); positive means that the removed element was useful. [[23_ablation]] adds the uncertainty.

{table(ab)}

![Change of RMSE with 95% bootstrap intervals](../../figures/23_ablation.png)

- **PM2.5 history is the only essential input** ({d('remove_pm25_history'):+.2f} for the Transformer). This variant represents a place without a sensor: there, the model is much weaker.
- Using only the value of today (*remove lags rolling*) costs the Transformer just {d('remove_lags_rolling'):+.2f}. The 13 earlier days add little.
- Removing any one of these groups changes the Transformer by less than 0.1 in both schemes: {', '.join(b.replace('remove ', '') for b in best_ab)}.
- A log target does not help. For ElasticNet it is dangerous: after an extreme input, the exponential turns a large linear prediction into an absurd value.
- KNN imputation was not tested, because the gases are weakly related and usually missing together.

# 11. Error analysis
[[25_error_analysis]] shows the errors by prediction, season and pollution level.

![Errors on the final test](../../figures/25_error_analysis.png)

- **All models smooth the peaks.** Above 50 µg/m³ the Transformer predicts {abs(lv.loc[('>50', T_)].bias):.0f} µg/m³ too low on average, persistence {abs(lv.loc[('>50', 'persistence_pm25')].bias):.0f}. Below 10 µg/m³ it predicts {lv.loc[('<10', T_)].bias:.1f} too high.
- Winter is the hardest season (Transformer RMSE {se.loc['winter', T_]:.2f}, summer {se.loc['summer', T_]:.2f}).
- Stations that are absent from the development data are harder ({ns.loc[('new station', T_)].rmse:.2f} against {ns.loc[('known station', T_)].rmse:.2f}), but this is also true for persistence ({ns.loc[('new station', 'persistence_pm25')].rmse:.2f} against {ns.loc[('known station', 'persistence_pm25')].rmse:.2f}).

[[26_station_errors]] shows where the errors are large.

![Transformer RMSE by station on the final test](../../figures/26_station_errors.png)

Six largest errors of the Transformer:

{table(wt)}

Most are sudden rises that nothing in the input announced. Some may be sensor errors: we could not check them.

[[30_forecast_examples]] shows real forecasts. At {hi.sensor_name}, both models follow the general level but smooth the variations. At {ho.sensor_name}, the value of {pk['y']:.0f} µg/m³ on {pk['date'].day} {pk['date']:%B %Y} is missed by both (Transformer {pk['pred']:.0f}, ElasticNet {pk['pred_e']:.0f}).

![Observed PM2.5 and next-day forecasts, from the saved predictions of the final test (Transformer: mean of 3 seeds). Top: {hi.sensor_name}, a typical case, because its Transformer RMSE ({hi.rmse:.2f}) is the closest to the median of the {fc['n']} stations with at least {RF.MIN_DAYS} test days. Bottom: {ho.sensor_name}, chosen on purpose as a difficult case, because it has the largest error of the test. Each panel shows the first {RF.DAYS} days of the station in the test period. Lines are cut on days without a test sample. The vertical scales differ](../../figures/30_forecast_examples.png)

# 12. Explainability
## Global importance
Permutation importance: all values of one variable are shuffled between samples, and we measure how much the RMSE of the validation fold increases (5 repeats). For the Transformer the whole 14-day series is shuffled. Mean of the 5 temporal folds:

{table(im)}

![Permutation importance](../../figures/24_importance.png)

- PM2.5 history dominates in the three models ([[24_importance]]). Next come {'; '.join(f"for {N[m]}: {', '.join(nice(b) for b in second[m].index)}" for m in TR)}, with very small values.
- An importance near zero, or negative, means that shuffling the variable does not hurt. This agrees with the ablation.

## Stability of the ranking
{table(sbt)}

Thresholds: ρ above 0.8 and Jaccard top 5 above 0.60. Both are met in {ok} of {len(B)} comparisons. PM2.5 history is first in all 45 fitted models. The order of the other variables is mostly not stable (except for ElasticNet between validation schemes), because their importances are close to zero and change with the period. With only 11 variables, two random top-5 lists already overlap (Jaccard about 0.3).

## SHAP values (optional part)
Exact Shapley values of the same 11 variables, for 200 random days of each temporal fold ([[28_horizon_shap]], right panel). A removed variable is set to its training average (for the Transformer, the calendar and the missingness indicators are not scaled, so they are set to 0).

- PM2.5 history is first in {sf} of {len(U[U.feature == "pm25"])} fitted models. It carries {', '.join(f"{share[m]:.0f}% for {N[m]}" for m in TR)} of the total absolute effect.
- The rank correlation with permutation importance is {', '.join(f"{rho[m]:.2f} ({N[m]})" for m in TR)}. The two methods answer different questions: SHAP measures how much a variable moves the prediction, permutation measures how much it improves it.

## Local cases
Five days of temporal fold 5, chosen from the observed values only. The effect of a variable is the prediction minus the prediction with this variable removed, with the same rule as for SHAP.

{table(lc)}

![Effect of each variable on five predictions](../../figures/27_local_cases.png)

In [[27_local_cases]], the prediction follows the PM2.5 of recent days and is pulled towards the average. These effects describe the models, not the physical causes of pollution.

# 13. Discussion
- **RQ1:** yes against persistence on RMSE. On the final test, the Transformer also has a lower RMSE than ElasticNet, but this difference is not significant after Holm correction (p = {pv(dm(2).p_value_corrected)} and {pv(pm(2).p_value_corrected)}). The difference with XGBoost is significant on this test period, but without practical importance. On MAE, the three trained models cannot be separated.
- **RQ2:** for one day ahead, the first place of the Transformer on RMSE holds in time, at new stations and in the final test. It does not hold at 3 and 7 days. Errors vary much more between periods and stations than between models.
- **RQ3:** the main finding (past PM2.5) is stable. The ranking of the secondary variables is not and should not be interpreted.
- **RQ4:** see the table and [[31_cost_benefit]]. The Transformer costs much more to tune and train (its final search took about {ct[T_] / ct[E_]:.0f} times longer than that of ElasticNet), and its test RMSE is not significantly different from that of ElasticNet ({a.rmse[T_]:.3f} against {a.rmse['elasticnet_pm25']:.3f}). Our results do not justify this extra cost.

{table(cost)}

![Time of the final search on our CPU (log scale) and RMSE on the final test. Persistence has no training, so it is a horizontal line. The vertical axis does not start at zero](../../figures/31_cost_benefit.png)

These results are consistent with Zeng et al. [4], although they studied long-term forecasting and our main horizon is one day: when the signal is short and simple, a linear model is hard to beat.

# 14. Limitations
- **Data:** many days without satellite data; possible clear-sky bias; unknown origin of some predictors; likely sensor errors; stations concentrated in some areas; neighbouring stations share the same pixels.
- **Operation:** satellite and reanalysis data arrive with a delay, so a real system could not always use the values of day t. The ablation suggests that this would cost little.
- **Design:** only 5 folds and few extreme days. The 3 and 7 day forecasts reuse the one-day settings and have no final test.
- **Computation:** 15 trials instead of 50, on a CPU. A larger search might change small differences.
- **Transparency:** the exploratory analysis described the test period, and an abandoned early attempt computed the errors of two simple rules on it. These facts were not used to choose any setting. The statistical tests and explanations were computed after the final test and changed no setting.

# 15. Conclusion
A small Transformer forecasts next-day PM2.5 with an RMSE of {a.rmse[T_]:.2f} µg/m³ on unseen months, {gain(a.rmse[T_], a.rmse['persistence_pm25']):.0f}% better than persistence. It has the lowest RMSE of the four models, but the gain over simpler models is small, not significant against ElasticNet, and it disappears at 3 and 7 days.

**Recommendation for a data-sparse region:** install or keep PM2.5 sensors first, because the past PM2.5 of the station carries almost all the useful information. Then use **ElasticNet**: it needs seconds to train, is easy to explain, and its test RMSE is not significantly different from that of the Transformer. Its inputs can probably be reduced to the PM2.5 history, because removing each other group changes almost nothing; we did not test a model with the history alone. With very short records, XGBoost is also a good choice (best with 10% of the training dates). The Transformer may become interesting when many stations and a GPU are available; we did not test this. None of these models should be used alone to warn about pollution peaks.

# References
- [1] Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762.
- [2] Zhou, H. et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. AAAI 35(12), 11106-11115. doi:10.1609/aaai.v35i12.17325.
- [3] Liang, Y. et al. (2023). AirFormer: Predicting Nationwide Air Quality in China with Transformers. AAAI 37(12). doi:10.1609/aaai.v37i12.26676.
- [4] Zeng, A., Chen, M., Zhang, L., Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? AAAI 37(9), 11121-11128. doi:10.1609/aaai.v37i9.26317.
- [5] Chen, T., Guestrin, C. (2016). XGBoost. KDD, 785-794. doi:10.1145/2939672.2939785.
- [6] Zou, H., Hastie, T. (2005). Regularization and Variable Selection via the Elastic Net. JRSS B 67(2), 301-320. doi:10.1111/j.1467-9868.2005.00503.x.
- [7] Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40(8), 913-929. doi:10.1111/ecog.02881.
- [8] Akiba, T. et al. (2019). Optuna. KDD, 2623-2631. doi:10.1145/3292500.3330701.
- [9] Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4), 679-688. doi:10.1016/j.ijforecast.2006.03.001.
- [10] Diebold, F. X., Mariano, R. S. (1995). Comparing Predictive Accuracy. Journal of Business & Economic Statistics 13(3), 253-263. doi:10.1080/07350015.1995.10524599.

# Appendix
Selected settings for the final test: {'; '.join(f"{N[m]}: " + ', '.join(f'{k} = {v}' for k, v in fz[m]['hyperparameters'].items()) for m in TR)}.

Settings by fold: `hyperparameters.csv`. Library versions: `experiments.csv` and `requirements.txt`. Details by milestone: `Report_Milestone_1_G19.pdf` (data), `Report_Milestone_2_G19.pdf` (models) and `Report_Milestone_3_G19.pdf` (statistics and explainability). All files are in `results/{C.BINOME_ID}/`."""
    return summary, text


M_LEVELS = list(M.LEVELS)


def main():
    (C.ROOT / "reports/sections").mkdir(parents=True, exist_ok=True); summary, text = build(); summary, text = number(summary + "\n\n@@\n\n" + text).split("\n\n@@\n\n"); (C.ROOT / "reports/sections/10_final_report.md").write_text(summary + "\n\n" + text, encoding="utf-8")
    B = [Paragraph("Next-day PM2.5 forecasting at Mediterranean stations with a Transformer", ParagraphStyle("t", fontName="DB", fontSize=17, leading=23, textColor=NAVY, spaceAfter=6)), Paragraph("Final technical report. Group G19", ParagraphStyle("s", parent=P0, fontSize=11, leading=15)), Paragraph("Zebiri Aya Nourhene. Supervisor: Ms. Bellatar. Master 1 Data Science, 2026-2027", P0), Spacer(1, 8)] + md(summary) + md(text)
    def deco(c, d): c.setFont("D", 7); c.setFillColor(colors.HexColor("#777777")); c.drawString(1.8 * cm, 1 * cm, "G19, Transformer. Final technical report"); c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, str(d.page))
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm, title="Next-day PM2.5 forecasting, final report, G19", author="Zebiri Aya Nourhene").build(B, onFirstPage=deco, onLaterPages=deco); print("final report ok")


if __name__ == "__main__": main()
