"""Permutation importance on the outer validation folds and local occlusion cases. Development data only.
One base variable = every value derived from it: the whole window of the Transformer, or all its features for the tabular models. The same permutation of samples is used for all models."""
import json, os
import numpy as np
import pandas as pd
from src import config as C, features as F, train as T
from src.metrics import rmse

OUT, CV = C.AUX / "explain", C.AUX / "cv"; MODELS = ["elasticnet_pm25", "xgb_pm25", "transformer_pm25"]; REPEATS = 5
BASE = C.VARIABLES + ["calendar", "missing_indicators"]


def base_of(name):
    n = name.split("__")[0]; return "calendar" if n.startswith(("doy", "calendar")) else "missing_indicators" if n in F.INDICATORS else n


class Fitted:
    """a fitted model with a common way to replace one base variable by the values of other samples (or by the training average)"""
    def __init__(self, D, tr, te, model, hp, epoch, seed=C.SEED):
        self.pred, _, self.P, self.m = T.fit_predict(D, tr, te, model, hp, epoch, seed, keep=True); self.neural = self.P.neural
        if self.neural: self.X = self.P.tensors(te); self.col = {b: [i for i, n in enumerate(F.CHANNELS) if base_of(n) == b] for b in BASE}
        else: self.X = self.P.Z[te]; self.col = {b: [i for i, n in enumerate(self.P.names) if base_of(n) == b] for b in BASE}

    def predict(self, base, order=None):
        """order = positions of the donor samples; None = occlusion (0 is the training average of scaled values)"""
        c = self.col[base]
        if self.neural:
            from src.models.transformer import predict
            X, m, cal = self.X; X = X.clone(); X[..., c] = 0 if order is None else self.X[0][order][..., c]; X[m] = 0
            if base == "calendar": cal = cal * 0 if order is None else cal[order]
            return self.P.back(predict(self.m, X, m, cal))
        Z = self.X.copy(); Z[:, c] = 0 if order is None else self.X[order][:, c]; return self.P.back(self.m.predict(Z))


def selected(model, scheme, k): q = json.loads((CV / "runs" / f"{model}__{scheme}__{k}__full.json").read_text()); return q["hyperparameters"], q["epoch"]


def importance(D, model, scheme, k):
    f = OUT / f"{model}__{scheme}__{k}.csv"
    if f.exists(): return f"{f.stem} skipped"
    f.parent.mkdir(parents=True, exist_ok=True); tr, te = D.fold(scheme, k); M = Fitted(D, tr, te, model, *selected(model, scheme, k)); y = D.y[te]; r0 = rmse(y, M.pred); r = np.random.default_rng(C.SEED); O = [r.permutation(len(te)) for _ in range(REPEATS)]; R = []
    for b in BASE: v = [rmse(y, M.predict(b, o)) - r0 for o in O] if M.col[b] else [0.0] * REPEATS; R.append(dict(model=model, scheme=scheme, fold=k, feature=b, importance=np.mean(v), std=np.std(v, ddof=1), rmse_full=r0))
    R = pd.DataFrame(R); R["rank"] = R.importance.rank(ascending=False, method="first").astype(int)
    if scheme == "temporal" and k == 5: local(D, te, M, model)
    t = f.with_suffix(".tmp"); R.to_csv(t, index=False); os.replace(t, f); return f"{f.stem} rmse {r0:.3f} top {R.sort_values('rank').feature.head(3).tolist()}"


def cases(D, te):
    """chosen from the observed values and persistence only, so that all models explain the same days"""
    d = D.d.iloc[te].reset_index(drop=True); y = d.y; near = lambda v: int((y - v).abs().idxmin())
    return {"low": near(y.quantile(.05)), "medium": near(y.median()), "high": near(y.quantile(.95)), "extreme": near(y.quantile(.999)), "largest change": int((d.y - d.pm25_origin).abs().idxmax())}


def local(D, te, M, model):
    d = D.d.iloc[te].reset_index(drop=True); K = cases(D, te); E = {b: M.predict(b) for b in BASE}; big = int(np.abs(M.pred - d.y.values).argmax()); K["largest error of this model"] = big
    pd.DataFrame([dict(model=model, case=n, station_id=d.station_id[i], target_date=d.target_date[i].date(), observed=d.y[i], today=d.pm25_origin[i], predicted=M.pred[i], **{f"effect_{b}": M.pred[i] - E[b][i] for b in BASE}) for n, i in K.items()]).to_csv(OUT / f"local_{model}.csv", index=False)


_D = {}


def one(m, s, k):
    if "d" not in _D: _D["d"] = T.Data()
    return importance(_D["d"], m, s, k)


def jobs(): return [(m, s, k) for m in reversed(MODELS) for s in ("temporal", "spatial", "standard") for k in (5, 4, 3, 2, 1)]
