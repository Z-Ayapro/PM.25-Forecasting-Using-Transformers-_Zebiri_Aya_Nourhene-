"""make validate: checks the nine official CSV files (columns, vocabulary, missing values, duplicates, five folds, recomputed averages)."""
import sys
import numpy as np
import pandas as pd
from src import config as C

COLUMNS = {"Exploratory_Data": "model_id, model_group, variable, family, type, unit, n_total, n_missing, pct_missing, n_unique, n_duplicates_key, min, q1, median, q3, max, mean, std, skewness, kurtosis, iqr, n_out_iqr, pct_out_iqr, n_out_z, pct_out_z, n_out_if, pct_out_if, n_out_lof, pct_out_lof, n_sentinel_low, n_sentinel_high, n_removed_total, max_abs_corr, corr_partner, vif, modalities, target_assoc, target_pval, acf_lag1, acf_lag24, pacf_lag1, n_lags_recommended, adf_p, is_leakage_suspect, notes",
           "Exploratory_temporal": "model_id, model_group, variable, node_id, n_records, t_min, t_max, sampling_interval_median_sec, sampling_interval_std_sec, pct_missing_intervals, acf_lag1, acf_lag7, acf_lag24, pacf_lag1, ljung_box_p, adf_p, kpss_p, trend_slope_per_day, trend_pval, diurnal_amplitude, seasonal_amplitude, target_drift_stat, target_drift_pval, n_days_above_25, n_days_above_50, pct_days_above_25, pct_days_above_50, regime_breaks, cv_strategy_recommended, gap_between_train_test_sec, n_cycles_observed, no2_pct_missing_by_month, co_pct_missing_by_month, o3_pct_missing_by_month, notes",
           "results": "model_id, model_group, model_family, dataset_split, cv_scheme, cv_purpose, cv_repetition, cv_fold, niveau, metric, is_primary, value, std, ci_lower, ci_upper, n_samples, train_size, horizon_step, forecast_origin, baseline_metric_value, config_rank, robustness_variant, delta_vs_reference, random_state, seed_group, fit_time_sec, search_time_sec, inference_time_sec, model_size_mb, n_parameters, n_trees, hardware, n_features, fold_file, notes",
           "hyperparameters": "model_id, model_group, cv_repetition, cv_fold, config_rank, is_selected, hyperparameter, value",
           "feature_importance": "model_id, model_group, cv_repetition, cv_fold, method, is_mandatory, feature, importance, rank",
           "comparisons": "model_id, model_group, comparison_id, binome_id, model_a, model_b, metric, is_primary_metric, comparison_type, horizon_step, train_size, mean_a, mean_b, delta, delta_ci_lower, delta_ci_upper, effect_size_type, effect_size, p_value, p_value_corrected, correction_method, test_used, n_permutations, bootstrap_n, significant, practically_relevant, practically_relevant_threshold, is_baseline_comparison, plateau_reached, notes",
           "experiments": "model_id, model_group, description, pipeline_hash, library_versions, python_version, hardware, search_strategy, n_trials, search_space_id, fold_file, start_time, end_time, git_commit, notes",
           "ablation": "model_id, model_group, ablation_axis, variant, cv_scheme, cv_fold, metric, value, delta_vs_full, delta_ci_lower, delta_ci_upper, random_state, notes",
           "ranking_stability": "model_group, model_a, model_b, comparison_axis, spearman_rho, jaccard_top5, rho_threshold_met, jaccard_threshold_met, notes"}
FILES = ["Exploratory_Data", "Exploratory_temporal", "results", "hyperparameters", "feature_importance", "comparisons", "experiments", "ablation", "ranking_stability"]
VOCAB = {("results", "dataset_split"): {"train", "validation", "test", "future_test"}, ("results", "cv_scheme"): {"temporal", "spatial", "random_diagnostic", "spatio_temporal_blocked"}, ("results", "cv_purpose"): {"selection", "diagnostic", "generalization"}, ("results", "niveau"): {"fold", "repetition", "global"}, ("results", "metric"): {"rmse", "mae", "r2", "mape", "smape", "nrmse", "mase"},
         ("results", "robustness_variant"): {"reference", "hp_up", "hp_down", "seed_0", "seed_1", "seed_2"}, ("feature_importance", "method"): {"permutation", "shap"}, ("comparisons", "comparison_type"): {"paired_wilcoxon", "bootstrap_diff", "permutation", "optimism_gap_temporal", "optimism_gap_spatial", "horizon_wise"}, ("comparisons", "test_used"): {"wilcoxon", "permutation", "friedman", "diebold_mariano"},
         ("comparisons", "effect_size_type"): {"wilcoxon_r", "cohens_d"}, ("comparisons", "correction_method"): {"holm"}, ("experiments", "search_strategy"): {"grid", "random", "optuna_tpe", "hyperband", "none"}, ("ablation", "ablation_axis"): {"feature_group", "preprocessing", "validation_scheme"}, ("ablation", "cv_scheme"): {"temporal", "spatial"},
         ("ablation", "variant"): {"remove_AOD", "remove_NO2_CO_O3", "remove_meteo", "remove_calendar", "remove_lags_rolling", "remove_pm25_history", "log1p_target", "without_missing_indicator", "random_diagnostic"}, ("ranking_stability", "comparison_axis"): {"across_folds", "across_schemes", "across_models"}}
GROUPS = {"G2", "G8", "G19", "BASE"}
KEYS = dict(Exploratory_Data=["variable"], Exploratory_temporal=["variable", "node_id"], hyperparameters=["model_id", "cv_repetition", "cv_fold", "config_rank", "hyperparameter"], feature_importance=["model_id", "cv_fold", "feature", "method"], comparisons=["comparison_id"], experiments=["model_id", "fold_file"], ablation=["model_id", "variant", "cv_scheme", "cv_fold", "random_state"], ranking_stability=["model_a", "model_b", "comparison_axis", "notes"],
            results=["model_id", "dataset_split", "cv_scheme", "cv_purpose", "cv_repetition", "cv_fold", "niveau", "metric", "train_size", "config_rank", "robustness_variant", "horizon_step", "notes"])
FULL = dict(results=["model_id", "model_group", "dataset_split", "metric", "value", "n_samples"], hyperparameters=["value"], feature_importance=["importance", "rank"], comparisons=["mean_a", "mean_b", "delta"], ablation=["value", "delta_vs_full"], ranking_stability=["spearman_rho", "jaccard_top5"], experiments=["git_commit", "pipeline_hash", "start_time"], Exploratory_Data=["n_total"], Exploratory_temporal=["n_records"])


def columns(n): return [c.strip() for c in COLUMNS[n].split(",")]


def check():
    bad = []; D = {}
    for n in FILES:
        f = C.RESULTS / f"{n}.csv"
        if not f.exists(): bad.append(f"{n}: file missing"); continue
        raw = f.read_bytes(); raw.decode("utf-8"); d = D[n] = pd.read_csv(f)
        if list(d.columns) != columns(n): bad.append(f"{n}: columns or order differ")
        if not len(d): bad.append(f"{n}: empty")
        if (k := d.duplicated(KEYS[n]).sum()): bad.append(f"{n}: {k} duplicated keys")
        for c in FULL[n]:
            if d[c].isna().any(): bad.append(f"{n}.{c}: {d[c].isna().sum()} missing values")
        if "model_group" in d and not set(d.model_group.dropna()) <= GROUPS: bad.append(f"{n}: unknown model_group {set(d.model_group) - GROUPS}")
        if np.isinf(d.select_dtypes("number")).any().any(): bad.append(f"{n}: infinite values")
    for (n, c), v in VOCAB.items():
        if n in D and not set(D[n][c].dropna()) <= v: bad.append(f"{n}.{c}: values outside the vocabulary: {set(D[n][c].dropna()) - v}")
    if "results" in D:
        r = D["results"]; v = r[(r.dataset_split == "validation") & (r.train_size == 1) & (r.robustness_variant == "reference") & r.config_rank.isna() & (r.horizon_step == 1)]; a = v[v.niveau == "fold"]; g = v[v.niveau == "global"]
        n = a.groupby(["model_id", "cv_scheme"]).cv_fold.nunique()
        if len(n) != 12 or (n != 5).any(): bad.append("results: not 5 folds for every model and scheme")
        m = a.groupby(["model_id", "cv_scheme", "metric", "cv_fold"]).value.mean().groupby(level=[0, 1, 2]).agg(["mean", "std"]); q = g.set_index(["model_id", "cv_scheme", "metric"])
        if len(q) != len(m) or not np.allclose(q["value"], m["mean"].reindex(q.index), rtol=1e-4) or not np.allclose(q["std"], m["std"].reindex(q.index), rtol=1e-3): bad.append("results: averages cannot be recomputed from the folds")
        s = a[a.cv_scheme != "x"].groupby(["cv_scheme", "cv_fold"]).n_samples.nunique()
        if (s != 1).any(): bad.append("results: models scored on different numbers of samples")
        z = r[r.horizon_step > 1]
        for h, q in z.groupby("horizon_step"):
            a = q[q.niveau == "fold"].groupby(["model_id", "metric", "cv_fold"]).value.mean().groupby(level=[0, 1]).agg(["mean", "size"]); b = q[q.niveau == "global"].set_index(["model_id", "metric"]).value
            if (a["size"] != 5).any() or len(a) != 24 or not np.allclose(b, a["mean"].reindex(b.index), rtol=1e-4): bad.append(f"results: horizon {h} incomplete or averages wrong")
    if "feature_importance" in D and (D["feature_importance"].groupby("model_id").cv_fold.nunique() != 5).any(): bad.append("feature_importance: not 5 folds")
    if "ablation" in D:
        b = D["ablation"].query("ablation_axis != 'validation_scheme'"); x = b[b.cv_fold >= 0].groupby(["model_id", "variant", "cv_scheme", "cv_fold"]).delta_vs_full.mean().groupby(level=[0, 1, 2]).mean(); y = b[b.cv_fold == -1].set_index(["model_id", "variant", "cv_scheme"]).delta_vs_full
        if not np.allclose(y, x.reindex(y.index), rtol=1e-3, atol=1e-4): bad.append("ablation: averages cannot be recomputed")
    return bad, D


if __name__ == "__main__":
    import shutil
    bad, D = check()
    if not bad: (C.ROOT / "results/consolidated").mkdir(exist_ok=True); [shutil.copy(C.RESULTS / f"{n}.csv", C.ROOT / f"results/consolidated/{C.BINOME_ID}_{n}.csv") for n in FILES]
    [print(f"{n}.csv: {d.shape[0]} rows, {d.shape[1]} columns") for n, d in D.items()]; print("\n".join(["PROBLEM  " + b for b in bad]) if bad else "ALL CHECKS PASSED"); sys.exit(bool(bad))
