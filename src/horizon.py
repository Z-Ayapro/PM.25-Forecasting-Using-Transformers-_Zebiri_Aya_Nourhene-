"""Optional: forecasts 3 and 7 days ahead. Temporal folds on development data only; the settings of each fold are those selected for one day ahead (no new search).
Validation blocks are the official ones. Training targets stop h days before the block, so every validation origin is later than every training target."""
import json
import numpy as np
import pandas as pd
from src import config as C, features as F, phase5 as P5, splits as S, train as T
from src.metrics import rmse

OUT, CV, HORIZONS = C.AUX / "horizon", C.AUX / "cv", (3, 7)


class Data(T.Data):
    def __init__(self, h, L=None):
        self.h, self.L = h, L or T.CFG["training"]["window"]; x = pd.read_parquet(C.PROC / "clean.parquet"); a = x[["station_id", "site_id", "date", "pm25"]].rename(columns={"date": "origin_date", "pm25": "pm25_origin"}); a["target_date"] = a.origin_date + h * F.DAY
        a = a.merge(x[["station_id", "date", "pm25"]].rename(columns={"date": "target_date", "pm25": "y"}), on=["station_id", "target_date"]); a = a[a.target_date < pd.Timestamp(C.TEST_START) - F.DAY].sort_values(["target_date", "station_id"]).reset_index(drop=True); a.insert(0, "sample_id", a.station_id + "_" + a.origin_date.dt.strftime("%Y%m%d")); self.d = a
        self.X, self.mask = F.windows(x, a, self.L); self.y = a.y.values.astype("float64"); self.cal = F.day_of_year(a.target_date)

    def fold(self, scheme, k):
        assert scheme == "temporal"; d, folds = S.load(scheme); v = d.target_date.iloc[folds[k - 1][1]]; a, b = v.min(), v.max(); t = self.d.target_date; return np.where(t < a - self.h * F.DAY)[0], np.where((t >= a) & (t <= b))[0]


def job(D, model, k):
    n = f"{model}__h{D.h}__{k}"; f = OUT / f"{n}.json"
    if f.exists(): return n + " skipped"
    tr, te = D.fold("temporal", k); hp, ep = {}, 0; A, I = [], {}
    if model != "persistence_pm25": q = json.loads((CV / "runs" / f"{model}__temporal__{k}__full.json").read_text()); hp, ep = q["hyperparameters"], q["epoch"]
    for s in (T.SEEDS if model in ("xgb_pm25", "transformer_pm25") else [C.SEED]):
        p, i = (D.d.pm25_origin.values[te].astype("float64"), {}) if model == "persistence_pm25" else T.fit_predict(D, tr, te, model, hp, ep, s); I[str(s)] = dict(i, rmse=rmse(D.y[te], p)); A.append(D.d.iloc[te][["sample_id", "station_id", "origin_date", "target_date", "y", "pm25_origin"]].assign(y_pred=p, seed=s))
    OUT.mkdir(parents=True, exist_ok=True); pd.concat(A).to_parquet(f.with_suffix(".parquet"), index=False); P5.write(f, dict(model=model, horizon=D.h, fold=k, n_train=len(tr), n_validation=len(te), hyperparameters=hp, epoch=ep, seeds=I)); return f"{n} rmse {np.mean([v['rmse'] for v in I.values()]):.3f}"
