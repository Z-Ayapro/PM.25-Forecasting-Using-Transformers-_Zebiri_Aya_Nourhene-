"""Builds results.csv, hyperparameters.csv and experiments.csv from saved runs and predictions. Folds are numbered 0-4 in the official files."""
import json, platform, shutil, subprocess, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
from src import config as C, metrics as M

GROUP = dict(persistence_pm25=("BASE", "baseline"), elasticnet_pm25=("G2", "linear"), xgb_pm25=("G8", "boosting"), transformer_pm25=("G19", "neural")); CV = dict(temporal="temporal", spatial="spatial", standard="random_diagnostic"); HARDWARE = "CPU AMD Ryzen 5 7535U; 15 GB RAM; no GPU"
COLS = "model_id, model_group, model_family, dataset_split, cv_scheme, cv_purpose, cv_repetition, cv_fold, niveau, metric, is_primary, value, std, ci_lower, ci_upper, n_samples, train_size, horizon_step, forecast_origin, baseline_metric_value, config_rank, robustness_variant, delta_vs_reference, random_state, seed_group, fit_time_sec, search_time_sec, inference_time_sec, model_size_mb, n_parameters, n_trees, hardware, n_features, fold_file, notes".split(", ")
MAIN = ["rmse", "mae", "r2", "mase", "smape", "mape"]


def load(src):
    """(runs, one row of metrics per model, scheme, fold and seed) for the full models found in src"""
    runs, R = [], []
    for f in sorted((src / "runs").glob("*__full.json")):
        J = json.loads(f.read_text()); runs.append(J); P = pd.read_parquet(src / "predictions" / f"{f.stem}.parquet")
        for s, q in P.groupby("seed"): R.append(dict(model=J["model"], scheme=J["scheme"], fold=J["fold"], seed=s, n=len(q), persistence_mae=M.mae(q.y, q.pm25_origin), **M.scores(q.y, q.y_pred, q.pm25_origin)))
    return runs, pd.DataFrame(R)


def boot(v, n=2000):
    v = np.asarray(v, float); r = np.random.default_rng(C.SEED); return np.percentile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5]) if len(v) > 1 else (np.nan, np.nan)


def summary(R, metrics=MAIN):
    """seeds are averaged first; mean, std, bootstrap interval and coefficient of variation over folds"""
    F = R.groupby(["model", "scheme", "fold"])[metrics].mean().reset_index(); A = []
    for (m, s), q in F.groupby(["model", "scheme"]):
        for k in metrics: v = q[k].values; lo, hi = boot(v); A.append(dict(model=m, scheme=s, metric=k, folds=len(v), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else np.nan, ci_lower=lo, ci_upper=hi, cv_percent=100 * v.std(ddof=1) / abs(v.mean()) if len(v) > 1 else np.nan))
    return F, pd.DataFrame(A)


def test_rows(row):
    """rows of the single final test (dataset_split future_test); empty until the test has been run"""
    f = C.AUX / "test/scores.csv"; O = []
    if not f.exists(): return O
    Q = pd.read_csv(f).query("part == 'all'"); I = pd.read_csv(C.AUX / "test/runs.csv").set_index(["model", "seed"])
    for r in Q.itertuples():
        i = I.loc[(r.model, r.seed)]
        for k in MAIN: O.append(dict(row(r.model, "temporal", cv_repetition=r.seed - 42, cv_fold=-1, niveau="repetition", metric=k, is_primary=k == "rmse", value=getattr(r, k), n_samples=r.n, baseline_metric_value=Q[Q.model == "persistence_pm25"].mae.iloc[0] if k == "mase" else np.nan, random_state=r.seed, **{c: i.get(c) for c in ("fit_time_sec", "inference_time_sec", "model_size_mb", "n_parameters", "n_trees", "n_features")}), dataset_split="future_test", fold_file=None, notes="single final test, trained on all development data"))
    for m, q in Q.groupby("model"):
        for k in MAIN: O.append(dict(row(m, "temporal", cv_repetition=-1, cv_fold=-1, niveau="global", metric=k, is_primary=k == "rmse", value=q[k].mean(), std=q[k].std(ddof=1) if len(q) > 1 else np.nan, n_samples=int(q.n.iloc[0])), dataset_split="future_test", fold_file=None, notes="single final test; mean and std over seeds"))
    return O


def robustness_rows(row):
    """sensitivity of the top 3 configurations (inner validation of the final search) and training size (temporal fold 5)"""
    O = []; A = [json.loads(f.read_text()) for f in sorted((C.AUX / "phase5/sensitivity").glob("*.json"))]; ref = {q["rank"]: q["rmse"] for q in A if q["variant"] == "seed_0"}
    for q in A: O.append(dict(row("transformer_pm25", "temporal", cv_repetition=q["seed"] - 42, cv_fold=-1, niveau="repetition", metric="rmse", is_primary=True, value=q["rmse"], n_samples=q["n_validation"], config_rank=q["rank"], delta_vs_reference=q["rmse"] - ref[q["rank"]], random_state=q["seed"], fit_time_sec=q["fit_time_sec"]), cv_purpose="selection", robustness_variant=q["variant"], fold_file=None, notes="sensitivity on the inner validation set of the final search, not a generalisation estimate; reference = seed_0" + (f"; {q['parameter']} one step" if q["parameter"] else "")))
    for f in sorted((C.AUX / "phase5/size").glob("*.json")):
        q = json.loads(f.read_text())
        if q["share"] < 1: O += [dict(row(q["model"], "temporal", cv_repetition=int(s) - 42, cv_fold=4, niveau="fold", metric="rmse", is_primary=True, value=i["rmse"], n_samples=q["n_validation"], random_state=int(s), fit_time_sec=i.get("fit_time_sec")), train_size=q["share"], cv_purpose="diagnostic", notes=f"training size: most recent {int(100 * q['share'])} % of the training dates of temporal fold 5 ({q['n_train']} samples)") for s, i in q["seeds"].items()]
    return O


def horizon_table():
    """one row of metrics per model, horizon (3, 7), fold and seed"""
    R = []
    for f in sorted((C.AUX / "horizon").glob("*.json")):
        J = json.loads(f.read_text()); P = pd.read_parquet(f.with_suffix(".parquet"))
        for s, q in P.groupby("seed"): R.append(dict(model=J["model"], horizon=J["horizon"], fold=J["fold"], seed=s, n=len(q), persistence_mae=M.mae(q.y, q.pm25_origin), fit_time_sec=J["seeds"][str(s)].get("fit_time_sec"), **M.scores(q.y, q.y_pred, q.pm25_origin)))
    return pd.DataFrame(R)


def horizon_rows(row):
    Q = horizon_table(); O = []; note = "optional horizon; settings selected for one day ahead, no new search"
    if not len(Q): return O
    for r in Q.itertuples():
        for k in MAIN: O.append(dict(row(r.model, "temporal", cv_repetition=r.seed - 42, cv_fold=r.fold - 1, niveau="fold", metric=k, is_primary=k == "rmse", value=getattr(r, k), n_samples=r.n, baseline_metric_value=r.persistence_mae if k == "mase" else np.nan, random_state=r.seed, fit_time_sec=r.fit_time_sec), horizon_step=r.horizon, notes=note))
    for h, q in Q.groupby("horizon"):
        for r in summary(q.assign(scheme="temporal"))[1].itertuples(): O.append(dict(row(r.model, "temporal", cv_repetition=-1, cv_fold=-1, niveau="global", metric=r.metric, is_primary=r.metric == "rmse", value=r.mean, std=r.std, ci_lower=r.ci_lower, ci_upper=r.ci_upper, n_samples=int(q[q.model == r.model].drop_duplicates("fold").n.sum())), horizon_step=h, notes=note))
    return O


def official(src, note):
    runs, R = load(src); F, S = summary(R); J = {(r["model"], r["scheme"], r["fold"]): r for r in runs}; O = []
    def row(m, s, **k): return dict(model_id=m, model_group=GROUP[m][0], model_family=GROUP[m][1], dataset_split="validation", cv_scheme=CV[s], cv_purpose="diagnostic" if s == "standard" else "generalization", train_size=1.0, horizon_step=1, robustness_variant="reference", seed_group="seed_set_A", hardware=HARDWARE, fold_file=f"folds_{s}.json", notes=note, **k)
    for r in R.itertuples():
        j = J[r.model, r.scheme, r.fold]; i = j["seeds"][str(r.seed)]
        for k in MAIN: O.append(row(r.model, r.scheme, cv_repetition=r.seed - 42, cv_fold=r.fold - 1, niveau="fold", metric=k, is_primary=k == "rmse", value=getattr(r, k), n_samples=r.n, baseline_metric_value=r.persistence_mae if k == "mase" else np.nan, random_state=r.seed, search_time_sec=j["search_time_sec"], **{c: i.get(c) for c in ("fit_time_sec", "inference_time_sec", "model_size_mb", "n_parameters", "n_trees", "n_features")}))
    for r in S.itertuples(): O.append(row(r.model, r.scheme, cv_repetition=-1, cv_fold=-1, niveau="global", metric=r.metric, is_primary=r.metric == "rmse", value=r.mean, std=r.std, ci_lower=r.ci_lower, ci_upper=r.ci_upper, n_samples=int(R[(R.model == r.model) & (R.scheme == r.scheme)].drop_duplicates("fold").n.sum())))
    O = pd.DataFrame(O + robustness_rows(row) + horizon_rows(row) + test_rows(row)).reindex(columns=COLS)
    for c in ("n_parameters", "n_trees", "n_features", "random_state", "config_rank"): O[c] = O[c].astype("Int64")
    O.to_csv(C.RESULTS / "results.csv", index=False, float_format="%.6g")
    H = [dict(model_id=r["model"], model_group=GROUP[r["model"]][0], cv_repetition=0, cv_fold=r["fold"] - 1, config_rank=1, is_selected=True, hyperparameter=k, value=v, scheme=r["scheme"]) for r in runs for k, v in list(r["hyperparameters"].items()) + ([("epochs", r["epoch"]), ("window_size", r["window"])] if r["model"] == "transformer_pm25" else [])]
    H = pd.DataFrame(H); H[H.scheme == "temporal"].drop(columns="scheme").to_csv(C.RESULTS / "hyperparameters.csv", index=False); H.to_csv(C.AUX / "hyperparameters_by_scheme.csv", index=False)
    git = (subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip() if shutil.which("git") else "") or "unknown"; V = json.dumps({p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "optuna")}); import hashlib
    h = hashlib.sha256(b"".join((C.ROOT / f).read_bytes() for f in ("src/features.py", "src/preprocessing.py", "src/splits.py", "src/train.py", "src/models/transformer.py", "configs/search.json"))).hexdigest()[:12]; st = dict(persistence_pm25="none", elasticnet_pm25="grid", xgb_pm25="random", transformer_pm25="optuna_tpe"); E = []
    for (m, s), q in pd.DataFrame(runs).groupby(["model", "scheme"]): E.append(dict(model_id=m, model_group=GROUP[m][0], description=f"{m}, horizon 1 day, {len(q)} outer folds", pipeline_hash=h, library_versions=V, python_version=platform.python_version(), hardware=HARDWARE, search_strategy=st[m], n_trials=int(q.n_trials.max()) if "n_trials" in q and q.n_trials.notna().any() else 0, search_space_id=f"{GROUP[m][0]}_v1", fold_file=f"folds_{s}.json", start_time=q.started.min(), end_time=q.finished.max(), git_commit=git, notes=note))
    pd.DataFrame(E).to_csv(C.RESULTS / "experiments.csv", index=False); return R, F, S
