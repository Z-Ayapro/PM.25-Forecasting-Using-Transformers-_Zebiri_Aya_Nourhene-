"""Outer folds (saved once, reused everywhere) and inner validation splits. Splitting is done on dates or sites, never on rows."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from src import config as C

SCHEMES = ("temporal", "spatial", "standard")
MIN_TRAIN, MIN_VAL = 1000, 500


def outer_folds(d):
    """d = development samples. Returns {scheme: [(train positions, validation positions)]}"""
    u = np.sort(d.target_date.unique()); day = np.searchsorted(u, d.target_date.values)
    return dict(temporal=[(np.where(np.isin(day, a))[0], np.where(np.isin(day, b))[0]) for a, b in TimeSeriesSplit(5, gap=1).split(u)],
                spatial=list(GroupKFold(5).split(d, groups=d.site_id)), standard=list(KFold(5, shuffle=True, random_state=C.SEED).split(d)))


def inner_split(d, tr, scheme, share=.15):
    """(inner-train, inner-validation) positions inside the training fold tr, mirroring the outer scheme; temporal: the last dates that hold 15 % of the samples, after a 1-day gap"""
    q = d.iloc[tr]; r = np.random.default_rng(C.SEED)
    if scheme == "temporal":
        n = q.groupby("target_date").size(); u = n.index.values; k = int(np.argmax(n.cumsum().values > (1 - share) * len(q))); return tr[(q.target_date < u[k - 1]).values], tr[(q.target_date >= u[k]).values]
    if scheme == "spatial":
        n = q.site_id.value_counts(); val, total = set(), 0
        for g in r.permutation(np.sort(n.index)):
            if total >= share * len(q): break
            val.add(g); total += n[g]
        v = q.site_id.isin(val).values; return tr[~v], tr[v]
    p = r.permutation(len(tr)); k = int(share * len(tr)); return np.sort(tr[p[k:]]), np.sort(tr[p[:k]])


def save(d, folds):
    for scheme, F in folds.items():
        J = dict(scheme=scheme, seed=C.SEED, description="train and validation are positions in the three lists under samples", samples=dict(sample_id=d.sample_id.tolist(), station_id=d.station_id.tolist(), target_date=d.target_date.dt.strftime("%Y-%m-%d").tolist()),
                 folds=[dict(fold=i, train=a.tolist(), validation=b.tolist()) for i, (a, b) in enumerate(F, 1)])
        (C.RESULTS / f"folds_{scheme}.json").write_text(json.dumps(J, separators=(",", ":")), encoding="utf-8")


def load(scheme):
    J = json.loads((C.RESULTS / f"folds_{scheme}.json").read_text(encoding="utf-8")); d = pd.DataFrame(J["samples"]); d["target_date"] = pd.to_datetime(d.target_date)
    return d, [(np.array(f["train"]), np.array(f["validation"])) for f in J["folds"]]


def fold_table(d, folds):
    R = []
    for scheme, F in folds.items():
        for i, (a, b) in enumerate(F, 1):
            A, B = d.iloc[a], d.iloc[b]; I, V = inner_split(d, a, scheme)
            R.append(dict(scheme=scheme, fold=i, n_train=len(a), n_validation=len(b), n_inner_train=len(I), n_inner_validation=len(V), train_from=A.target_date.min().date(), train_to=A.target_date.max().date(), validation_from=B.target_date.min().date(), validation_to=B.target_date.max().date(),
                          stations_train=A.station_id.nunique(), stations_validation=B.station_id.nunique(), stations_validation_unseen=len(set(B.station_id) - set(A.station_id)), median_train=A.y.median(), median_validation=B.y.median(), pct_validation_above_25=100 * (B.y > 25).mean(),
                          pct_train_with_satellite=100 * A.has_satellite_row.mean(), pct_validation_with_satellite=100 * B.has_satellite_row.mean(), size_rule_ok=len(a) >= MIN_TRAIN and len(b) >= MIN_VAL))
    return pd.DataFrame(R).round(2)
