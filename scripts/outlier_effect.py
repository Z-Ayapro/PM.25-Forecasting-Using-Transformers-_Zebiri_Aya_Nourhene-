"""Scores with and without the PM2.5 validity rule (0 < PM2.5 < 500), on the same held-out samples of the 5 temporal folds. Fixed, untuned hyperparameters."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.runner import quiet; quiet()
import numpy as np, pandas as pd
from src import config as C, data_loader as L, features as F, metrics as M, splits as S, train as T


def main():
    D = T.Data(14); x = pd.read_parquet(C.PROC / "clean.parquet"); C.PM_LOW, C.PM_HIGH = -np.inf, np.inf; pm, sat, _ = L.load_sources(); u, _, _ = L.clean(pm, sat); u = u[u.station_id.isin(x.station_id.unique())].reset_index(drop=True)
    s, _ = F.build_samples(u); s = s[s.partition == "development"].reset_index(drop=True); U = T.Data.__new__(T.Data); U.L, U.d, U.keep = 14, s, np.arange(len(s)); U.X, U.mask = F.windows(u, s, 14); U.y = s.y.values.astype("float64"); U.cal = F.day_of_year(s.target_date); pos = pd.Series(range(len(s)), index=s.sample_id); R = []
    for k, (a, b) in enumerate(S.load("temporal")[1], 1):
        end = D.d.target_date.iloc[a].max(); ua = np.where(s.target_date <= end)[0]; ub = pos.loc[D.d.sample_id.iloc[b]].values; assert np.array_equal(U.y[ub], D.y[b])
        for m, hp in (("elasticnet_pm25", dict(alpha=.01, l1_ratio=.5)), ("xgb_pm25", dict(n_estimators=200, learning_rate=.05, max_depth=6, subsample=.8))):
            for name, Q, tr, te in (("with treatment", D, a, b), ("without treatment", U, ua, ub)): p, _ = T.fit_predict(Q, tr, te, m, hp, 0, 42); R.append(dict(model=m, treatment=name, fold=k, n_train=len(tr), n_validation=len(te), **{c: v for c, v in M.scores(D.y[b], p, D.d.pm25_origin.values[b]).items() if c in ("rmse", "mae", "r2")}))
    R = pd.DataFrame(R); R.to_csv(C.AUX / "outlier_effect.csv", index=False); print(R.groupby(["model", "treatment"])[["n_train", "rmse", "mae", "r2"]].mean().round(3)); print(R.pivot(index=["model", "treatment"], columns="fold", values="rmse").round(2))


if __name__ == "__main__": main()
