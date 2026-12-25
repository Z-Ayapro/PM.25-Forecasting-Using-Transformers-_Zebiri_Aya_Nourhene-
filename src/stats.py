"""Statistical comparisons, ablation table and ranking stability. Everything is computed from saved predictions and saved importance files."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from src import config as C, consolidate as K

PAIRS = [("transformer_pm25", "persistence_pm25"), ("transformer_pm25", "elasticnet_pm25"), ("transformer_pm25", "xgb_pm25"), ("xgb_pm25", "persistence_pm25"), ("elasticnet_pm25", "persistence_pm25"), ("xgb_pm25", "elasticnet_pm25")]
N_BOOT, N_PERM, BLOCK = 2000, 10000, 7
COMP = "model_id, model_group, comparison_id, binome_id, model_a, model_b, metric, is_primary_metric, comparison_type, horizon_step, train_size, mean_a, mean_b, delta, delta_ci_lower, delta_ci_upper, effect_size_type, effect_size, p_value, p_value_corrected, correction_method, test_used, n_permutations, bootstrap_n, significant, practically_relevant, practically_relevant_threshold, is_baseline_comparison, plateau_reached, notes".split(", ")
ABL = "model_id, model_group, ablation_axis, variant, cv_scheme, cv_fold, metric, value, delta_vs_full, delta_ci_lower, delta_ci_upper, random_state, notes".split(", ")
IMP = "model_id, model_group, cv_repetition, cv_fold, method, is_mandatory, feature, importance, rank".split(", ")
STAB = "model_group, model_a, model_b, comparison_axis, spearman_rho, jaccard_top5, rho_threshold_met, jaccard_threshold_met, notes".split(", ")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1); return a


def wilcoxon(d):
    """exact two-sided p-value and r = Z / sqrt(n)"""
    d = np.asarray(d, float); n = len(d); r = stats.rankdata(np.abs(d)); w = r[d > 0].sum(); z = (w - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24); return float(stats.wilcoxon(d, method="exact").pvalue), float(z / np.sqrt(n))


def diebold_mariano(d, lag=BLOCK):
    """d = daily mean loss difference; Newey-West variance"""
    d = np.asarray(d, float); n = len(d); e = d - d.mean(); v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1)); s = d.mean() / np.sqrt(v / n); return float(s), float(2 * stats.t.sf(abs(s), n - 1))


def block_permutation(d, block=BLOCK, n=N_PERM):
    """the sign of the daily difference is flipped by blocks of consecutive days"""
    d = np.asarray(d, float); b = np.arange(len(d)) // block; s = np.bincount(b, d); r = np.random.default_rng(C.SEED); t = np.abs((r.choice([-1, 1], (n, len(s))) * s).sum(1)); return float((1 + (t >= abs(s.sum()) - 1e-12).sum()) / (n + 1))


def daily(P, metric):
    """loss averaged over the seeds, then summed by day: columns = models"""
    e = (P.y_pred - P.y); L = P.assign(loss=e ** 2 if metric == "rmse" else e.abs()).groupby(["model_id", "sample_id", "target_date"]).loss.mean().reset_index(); g = L.groupby(["target_date", "model_id"]).loss; return g.sum().unstack(), g.size().unstack().iloc[:, 0]


def score(S, n, metric): v = S.sum() / n.sum(); return np.sqrt(v) if metric == "rmse" else v


def boot_days(S, n, a, b, metric, block=BLOCK):
    """moving-block bootstrap of days: 95 % interval of score(a) - score(b)"""
    A, B, N = S[a].values, S[b].values, n.values; T = len(N); r = np.random.default_rng(C.SEED); i = (r.integers(0, T - block + 1, (N_BOOT, int(np.ceil(T / block))))[..., None] + np.arange(block)).reshape(N_BOOT, -1)[:, :T]; f = np.sqrt if metric == "rmse" else (lambda v: v); return np.percentile(f(A[i].sum(1) / N[i].sum(1)) - f(B[i].sum(1) / N[i].sum(1)), [2.5, 97.5])


def comparisons():
    _, R = K.load(C.AUX / "cv"); F, _ = K.summary(R); O = []; d = pd.read_parquet(C.PROC / "samples.parquet"); mean = d.groupby("partition").y.mean()
    def row(m, a, b, k, i, **q): return dict(dict(model_id=m, model_group=K.GROUP[m][0], comparison_id=i, binome_id=C.BINOME_ID, model_a=a, model_b=b, metric=k, is_primary_metric=k == "rmse", horizon_step=1, train_size=1.0, is_baseline_comparison="persistence_pm25" in (a, b) and a != b), **q)
    for s in ("temporal", "spatial"):
        for k in ("rmse", "mae"):
            V = F[F.scheme == s].pivot(index="fold", columns="model", values=k); Q = []
            for i, (a, b) in enumerate(PAIRS, 1):
                x = (V[a] - V[b]).values; p, r = wilcoxon(x); lo, hi = K.boot(x, N_BOOT); w = int((x < 0).sum()); th = .05 * mean["development"]
                Q.append(row(a, a, b, k, f"{s[0].upper()}.{k}.{i}", comparison_type="paired_wilcoxon", mean_a=V[a].mean(), mean_b=V[b].mean(), delta=x.mean(), delta_ci_lower=lo, delta_ci_upper=hi, effect_size_type="wilcoxon_r", effect_size=r, p_value=p, correction_method="holm", test_used="wilcoxon", bootstrap_n=N_BOOT, practically_relevant=abs(x.mean()) >= th, practically_relevant_threshold=th, notes=f"{s} folds; model_a better in {w} of 5; smallest possible p with 5 pairs is 0.0625"))
            for q, p in zip(Q, holm([q["p_value"] for q in Q])): q["p_value_corrected"] = p; q["significant"] = p < .05
            O += Q
    if (C.AUX / "test/predictions.parquet").exists():
        P = pd.read_parquet(C.AUX / "test/predictions.parquet"); th = .05 * mean["test"]
        for k in ("rmse", "mae"):
            S, n = daily(P, k); D = {}
            for test in ("diebold_mariano", "permutation"):
                Q = []
                for i, (a, b) in enumerate(PAIRS, 1):
                    x = (S[a] / n - S[b] / n).values; lo, hi = boot_days(S, n, a, b, k); A, B = score(S[a], n, k), score(S[b], n, k); st, p = diebold_mariano(x) if test == "diebold_mariano" else (np.nan, block_permutation(x))
                    Q.append(row(a, a, b, k, f"F.{k}.{'dm' if test[0] == 'd' else 'perm'}.{i}", comparison_type="bootstrap_diff" if test[0] == "d" else "permutation", mean_a=A, mean_b=B, delta=A - B, delta_ci_lower=lo, delta_ci_upper=hi, p_value=p, correction_method="holm", test_used=test, n_permutations=N_PERM if test[0] == "p" else np.nan, bootstrap_n=N_BOOT, practically_relevant=abs(A - B) >= th, practically_relevant_threshold=th, notes=f"final test, {len(x)} days; daily mean loss differences; " + (f"HAC lag {BLOCK}; DM statistic {st:.2f}" if test[0] == "d" else f"signs flipped by blocks of {BLOCK} days") + f"; interval from a {BLOCK}-day block bootstrap"))
                for q, p in zip(Q, holm([q["p_value"] for q in Q])): q["p_value_corrected"] = p; q["significant"] = p < .05
                O += Q
    H = K.horizon_table()
    if len(H):
        for h, z in H.groupby("horizon"):
            V = z.groupby(["fold", "model"]).rmse.mean().unstack(); Q = []; th = .05 * mean["development"]
            for i, (a, b) in enumerate(PAIRS, 1): x = (V[a] - V[b]).values; p, r = wilcoxon(x); lo, hi = K.boot(x, N_BOOT); Q.append(row(a, a, b, "rmse", f"H{h}.rmse.{i}", comparison_type="horizon_wise", mean_a=V[a].mean(), mean_b=V[b].mean(), delta=x.mean(), delta_ci_lower=lo, delta_ci_upper=hi, effect_size_type="wilcoxon_r", effect_size=r, p_value=p, correction_method="holm", test_used="wilcoxon", bootstrap_n=N_BOOT, practically_relevant=abs(x.mean()) >= th, practically_relevant_threshold=th, notes=f"temporal folds, {h} days ahead; model_a better in {int((x < 0).sum())} of 5; smallest possible p with 5 pairs is 0.0625") | dict(horizon_step=h))
            for q, p in zip(Q, holm([q["p_value"] for q in Q])): q["p_value_corrected"] = p; q["significant"] = p < .05
            O += Q
    M = F.groupby(["model", "scheme"]).rmse.mean().unstack()
    for i, m in enumerate(M.index, 1):
        for s in ("temporal", "spatial"): O.append(row(m, m, m, "rmse", f"G.{s}.{i}", comparison_type=f"optimism_gap_{s}", mean_a=M.loc[m, "standard"], mean_b=M.loc[m, s], delta=M.loc[m, "standard"] - M.loc[m, s], notes=f"RMSE(random) minus RMSE({s}); negative means that the random split looks optimistic; no test, because the folds hold different samples"))
    Z = sizes()
    for m, q in Z[Z.model != "persistence_pm25"].groupby("model"):
        for (s0, r0), (s1, r1) in zip(q[["share", "rmse"]].values[:-1], q[["share", "rmse"]].values[1:]): O.append(row(m, m, m, "rmse", f"S.{m.split('_')[0]}.{int(100 * s0)}", comparison_type="bootstrap_diff", mean_a=r0, mean_b=r1, delta=r0 - r1, notes=f"training size: {int(100 * s0)} % (model_a) against {int(100 * s1)} % (model_b), temporal fold 5; plateau = less than 5 % improvement; no test", plateau_reached=bool((r0 - r1) / r0 < .05)) | dict(train_size=s0))
    O = pd.DataFrame(O).reindex(columns=COMP)
    for c in ("n_permutations", "bootstrap_n"): O[c] = O[c].astype("Int64")
    O.to_csv(C.RESULTS / "comparisons.csv", index=False, float_format="%.6g"); return O


def sizes():
    R = [json.loads(f.read_text()) for f in (C.AUX / "phase5/size").glob("*.json")]; return pd.DataFrame([dict(model=r["model"], share=r["share"], n_train=r["n_train"], rmse=np.mean([v["rmse"] for v in r["seeds"].values()])) for r in R]).sort_values(["model", "share"])


def ablation():
    from src.metrics import rmse
    R = []
    for f in sorted((C.AUX / "cv/predictions").glob("*.parquet")):
        m, s, k, v = f.stem.split("__", 3)
        if m != "persistence_pm25" and s != "standard": R += [dict(model=m, scheme=s, fold=int(k), variant=v, seed=sd, value=rmse(q.y, q.y_pred)) for sd, q in pd.read_parquet(f).groupby("seed")]
    R = pd.DataFrame(R); full = R[R.variant == "full"].set_index(["model", "scheme", "fold", "seed"]).value; R["delta"] = R.value - R.set_index(["model", "scheme", "fold", "seed"]).index.map(full); O = []; axis = lambda v: "preprocessing" if v in ("log1p_target", "without_missing_indicator") else "feature_group"
    for (m, s, v), q in R[R.variant != "full"].groupby(["model", "scheme", "variant"]):
        b = dict(model_id=m, model_group=K.GROUP[m][0], ablation_axis=axis(v), variant=v, cv_scheme=s, metric="rmse"); O += [dict(b, cv_fold=r.fold - 1, value=r.value, delta_vs_full=r.delta, random_state=r.seed, notes="hyperparameters of the full model of the same fold") for r in q.itertuples()]
        g = q.groupby("fold")[["value", "delta"]].mean(); lo, hi = K.boot(g.delta, N_BOOT); O.append(dict(b, cv_fold=-1, value=g.value.mean(), delta_vs_full=g.delta.mean(), delta_ci_lower=lo, delta_ci_upper=hi, notes=f"mean over folds (seeds averaged first), median delta {g.delta.median():.3f}" + ("; dominated by one fold where the back-transformed prediction explodes" if g.delta.max() > 100 else "")))
    _, Q = K.load(C.AUX / "cv"); M = K.summary(Q)[0].groupby(["model", "scheme"]).rmse.mean().unstack()
    for m in M.index:
        if m != "persistence_pm25": O.append(dict(model_id=m, model_group=K.GROUP[m][0], ablation_axis="validation_scheme", variant="random_diagnostic", cv_scheme="temporal", cv_fold=-1, metric="rmse", value=M.loc[m, "standard"], delta_vs_full=M.loc[m, "standard"] - M.loc[m, "temporal"], notes="random folds against temporal folds; different samples, so no interval"))
    O = pd.DataFrame(O).reindex(columns=ABL); O["random_state"] = O.random_state.astype("Int64"); O.to_csv(C.RESULTS / "ablation.csv", index=False, float_format="%.6g"); return O


def shap_rows():
    """mean absolute Shapley value by model and temporal fold"""
    from src.explain import BASE
    O = []
    for f in sorted((C.AUX / "shap").glob("*__*.csv")): q = pd.read_csv(f); v = q[BASE].abs().mean(); r = v.rank(ascending=False, method="first").astype(int); m = q.model[0]; O += [dict(model_id=m, model_group=K.GROUP[m][0], cv_repetition=0, cv_fold=q.fold[0] - 1, method="shap", is_mandatory=False, feature=b, importance=v[b], rank=r[b]) for b in BASE]
    return pd.DataFrame(O, columns=IMP)


def importance():
    I = pd.concat([pd.read_csv(f) for f in sorted((C.AUX / "explain").glob("*__*.csv"))]); O = I.assign(model_id=I.model, model_group=I.model.map(lambda m: K.GROUP[m][0]), cv_repetition=0, cv_fold=I.fold - 1, method="permutation", is_mandatory=True); O.assign(scheme=O.scheme)[IMP + ["scheme", "std"]].to_csv(C.AUX / "feature_importance_by_scheme.csv", index=False, float_format="%.6g"); pd.concat([O[O.scheme == "temporal"][IMP], shap_rows()]).to_csv(C.RESULTS / "feature_importance.csv", index=False, float_format="%.6g"); return I


def stability(I):
    V = I.pivot_table(index="feature", columns=["model", "scheme", "fold"], values="importance"); A = V.T.groupby(level=["model", "scheme"]).mean().T; O, X = [], []
    def compare(a, b): t = [[set(v.nlargest(k).index) for v in (a, b)] for k in (3, 5)]; return float(stats.spearmanr(a, b)[0]), *[len(p & q) / len(p | q) for p, q in t]
    def add(ma, mb, axis, note, V): r, j3, j5 = np.mean(V, 0); X.append(dict(model_a=ma, model_b=mb, axis=axis, notes=note, rho=r, jaccard_top3=j3, jaccard_top5=j5)); O.append(dict(model_group=K.GROUP[ma][0], model_a=ma, model_b=mb, comparison_axis=axis, spearman_rho=r, jaccard_top5=j5, rho_threshold_met=r > .8, jaccard_threshold_met=j5 > .6, notes=note))
    M = sorted(I.model.unique(), reverse=True); S = ("temporal", "spatial", "standard")
    for m in M:
        for s in S: add(m, m, "across_folds", f"{s} folds: mean of the 10 pairs of folds", [compare(V[m, s, a], V[m, s, b]) for a, b in combinations(range(1, 6), 2)])
    for m in M:
        for a, b in combinations(S, 2): add(m, m, "across_schemes", f"mean importance, {a} against {b}", [compare(A[m, a], A[m, b])])
    for a, b in combinations(M, 2):
        for s in ("temporal", "spatial"): add(a, b, "across_models", f"mean importance, {s} folds", [compare(A[a, s], A[b, s])])
    pd.DataFrame(X).to_csv(C.AUX / "ranking_stability_top3.csv", index=False, float_format="%.4g"); O = pd.DataFrame(O)[STAB]; O.to_csv(C.RESULTS / "ranking_stability.csv", index=False, float_format="%.4g"); return O


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); c = comparisons(); print(c[["comparison_id", "model_a", "model_b", "mean_a", "mean_b", "delta", "delta_ci_lower", "delta_ci_upper", "p_value", "p_value_corrected", "significant", "practically_relevant", "plateau_reached"]].round(4).to_string()); a = ablation(); print(len(a), "ablation rows")
    I = importance(); print(I.groupby(["model", "scheme"]).fold.nunique()); print(stability(I).to_string())
