"""Phase 1: audit, cleaning, EDA. Usage: python scripts/phase1.py [clean|data|temporal|figures|sections|all]"""
import os, sys, pathlib
os.environ.setdefault("OMP_NUM_THREADS", "2"); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src import audit, config as C, data_loader as L


def clean():
    pm, sat, merged = L.load_sources(); x, st, log = L.clean(pm, sat); C.AUX.mkdir(parents=True, exist_ok=True)
    x.to_parquet(C.PROC / "clean.parquet"); st.to_csv(C.AUX / "stations.csv", index=False); log.to_csv(C.AUX / "cleaning_log.csv", index=False)
    audit.milestone1_checks(merged).to_csv(C.AUX / "milestone1_checks.csv", index=False); p, g = audit.provenance(pm, sat, merged, x, st); p.to_csv(C.AUX / "provenance.csv", index=False); g.to_csv(C.AUX / "gas_availability_by_year.csv")
    audit.classify_extremes(x, st).to_csv(C.AUX / "extremes.csv", index=False); audit.unusual(x).to_csv(C.AUX / "unusual.csv", index=False); print(log.to_string())
    b = x.assign(level=pd.cut(x.pm25, [0, 10, 25, 50, 500], right=False, labels=["<10", "10-25", "25-50", ">50"])).groupby("level", observed=True).has_satellite_row.agg(n="size", pct_with_satellite=lambda s: 100 * s.mean()).round(1); b.to_csv(C.AUX / "satellite_coverage_by_level.csv"); print(b)
    m = 100 * x.groupby(x.date.dt.strftime("%Y-%m"))[C.PREDICTORS].agg(lambda s: s.isna().mean()); m.round(1).to_csv(C.AUX / "missing_by_month.csv"); (100 * x.groupby("station_id")[C.PREDICTORS].agg(lambda s: s.isna().mean())).round(1).to_csv(C.AUX / "missing_by_station.csv")


def tables(which):
    from src import eda_tables as E
    x = pd.read_parquet(C.PROC / "clean.parquet")
    if which == "data":
        T = E.data_table(x, None, pd.read_csv(C.AUX / "cleaning_log.csv")); T.to_csv(C.RESULTS / "Exploratory_Data.csv", index=False, float_format="%.6g"); f, y = E.outlier_flags(x)
        O = pd.DataFrame({"n": f.sum(), "pct": 100 * f.mean(), "median_pm25": [y[f[c]].median() for c in f]}).join(pd.DataFrame({f"jaccard_{a}": [(f[a] & f[b]).sum() / (f[a] | f[b]).sum() for b in f] for a in f}, index=f.columns)); O.round(3).to_csv(C.AUX / "outlier_methods.csv"); print(O.round(2).to_string())
        print(T[["variable", "pct_missing", "median", "mean", "skewness", "max_abs_corr", "corr_partner", "vif", "target_assoc", "acf_lag1", "n_lags_recommended", "adf_p"]].to_string())
    else:
        T = E.temporal_table(x); T.to_csv(C.RESULTS / "Exploratory_temporal.csv", index=False, float_format="%.6g"); p = T[T.variable == "pm25"]; print(T.shape, p[["acf_lag1", "acf_lag7", "pct_missing_intervals", "regime_breaks"]].describe().round(2).to_string(), "\nADF<.05", (p.adf_p.dropna() < .05).mean(), "KPSS<.05", (p.kpss_p.dropna() < .05).mean(), "LB<.05", (p.ljung_box_p.dropna() < .05).mean(), "drift<.05", (p.target_drift_pval < .05).mean())


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("clean", "all"): clean()
    for t in ("data", "temporal"):
        if w in (t, "all"): tables(t)
    if w in ("figures", "all"):
        from src import eda_figures; eda_figures.main()
    if w in ("sections", "all"):
        from src import sections_phase1; sections_phase1.main()
