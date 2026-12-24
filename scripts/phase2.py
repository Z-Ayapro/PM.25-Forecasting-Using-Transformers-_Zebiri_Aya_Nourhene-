"""Phase 2: samples, folds, feature evidence. Nothing is trained and no test-period score is computed."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src import config as C, features as F, splits as S


def main():
    x = pd.read_parquet(C.PROC / "clean.parquet"); s, E = F.build_samples(x); s.to_parquet(C.PROC / "samples.parquet"); E.to_csv(C.AUX / "sample_exclusions.csv", index=False)
    g = s.groupby("partition").agg(samples=("y", "size"), first_target=("target_date", "min"), last_target=("target_date", "max"), stations=("station_id", "nunique"), pct_with_satellite=("has_satellite_row", lambda v: round(100 * v.mean(), 1))).reset_index(); g.to_csv(C.AUX / "partitions.csv", index=False); print(g.to_string(), "\nexcluded", E.excluded_no_next_day.sum(), "of", E.valid_days.sum())
    d = s[s.partition == "development"].reset_index(drop=True); folds = S.outer_folds(d); S.save(d, folds); T = S.fold_table(d, folds); T.to_csv(C.AUX / "fold_table.csv", index=False); print(T.T.to_string())
    m = x.merge(d[["station_id", "origin_date", "sample_id"]], left_on=["station_id", "date"], right_on=["station_id", "origin_date"]).set_index("sample_id").loc[d.sample_id]
    m["season_cos"] = F.day_of_year(m.date)[:, 1]; pairs = [("NO2", "CO"), ("NO2", "O3"), ("CO", "O3")] + [(a, b) for a in C.GASES for b in ("temperature_celsius", "season_cos")]
    K = pd.DataFrame([dict(pair=f"{a}~{b}", **{f"fold{i}": m.iloc[t][[a, b]].corr("spearman").iloc[0, 1] for i, (t, _) in enumerate(folds["temporal"], 1)}) for a, b in pairs]); v = K.filter(like="fold"); K["range"] = v.max(axis=1) - v.min(axis=1); K.round(3).to_csv(C.AUX / "gas_correlation_by_fold.csv", index=False); print(K.round(2).to_string())
    q15 = []
    for i, (t, _) in enumerate(folds["temporal"], 1):
        n = d.iloc[t].groupby("target_date").size(); c = n.cumsum(); v = c[c > .85 * len(t)].index; q15.append(dict(fold=i, inner_validation_15pct_of_dates=int(n.iloc[int(round(len(n) * .85)):].sum()), inner_validation_15pct_of_samples=int(n[v].sum()), starts=v[0].date()))
    q15 = pd.DataFrame(q15); q15.to_csv(C.AUX / "inner_split_options.csv", index=False); print(q15)
    pix = x.drop_duplicates("station_id").set_index("station_id").point_id; n = [len(pd.unique(d.station_id[b])) for _, b in folds["spatial"]]; h = pd.DataFrame(dict(fold=range(1, 6), validation_stations=n, sharing_satellite_point_with_training=[int(pix[pd.unique(d.station_id[b])].isin(pix[pd.unique(d.station_id[a])]).sum()) for a, b in folds["spatial"]])); h.to_csv(C.AUX / "spatial_shared_points.csv", index=False)
    X, mask = F.windows(x, d, 14); Q = F.tabular(X, mask, d); R = pd.DataFrame({f"fold{i}": Q.iloc[t].corrwith(pd.Series(d.y.values[t], index=Q.index[t]), method="spearman") for i, (t, _) in enumerate(folds["temporal"], 1)})
    R.insert(0, "pct_absent", 100 * Q.isna().mean()); R["mean"] = R.filter(like="fold").mean(axis=1); R["same_sign_in_all_folds"] = (np.sign(R.filter(like="fold")).nunique(axis=1) == 1); R.round(3).to_csv(C.AUX / "feature_evidence.csv", index_label="feature"); print(R.round(2).to_string()); print("window days absent %", 100 * mask.mean())


if __name__ == "__main__":
    main(); from src import sections_phase2; sections_phase2.main()
