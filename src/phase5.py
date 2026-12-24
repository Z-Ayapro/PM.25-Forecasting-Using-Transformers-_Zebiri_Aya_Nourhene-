"""Phase 5 jobs: final search, sensitivity of the top 3 configurations, training size, ablation. Development data only.
The final search sees all development data, so its scores are sensitivity results, not generalisation estimates."""
import json, os, time
import numpy as np
import pandas as pd
from src import config as C, splits as S, train as T
from src.metrics import rmse

CV, OUT = C.AUX / "cv", C.AUX / "phase5"; SIZES = [.1, .25, .5, .75, 1.0]; ABLATED = ["elasticnet_pm25", "xgb_pm25", "transformer_pm25"]
FEATURE_GROUPS = ["remove_AOD", "remove_NO2_CO_O3", "remove_meteo", "remove_calendar", "remove_lags_rolling", "remove_pm25_history"]; PREPROCESSING = ["log1p_target", "without_missing_indicator"]


def write(f, J): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(J, indent=1)); os.replace(t, f)


def final_split(D): return S.inner_split(D.d, np.arange(len(D.d)), "temporal")


def final_search(D, model, budget):
    """top 3 different configurations on the inner temporal split of the whole development set"""
    f = OUT / "final" / f"{model}.json"
    if f.exists(): return f"{f.stem} skipped"
    _, _, R = T.search(D, np.arange(len(D.d)), model, "temporal", budget, OUT, f"final__{model}"); k = list(T.CFG[model]); R.to_csv(f.with_suffix(".csv"), index=False) if f.parent.mkdir(parents=True, exist_ok=True) is None else 0
    b = R[R.state == "COMPLETE"].sort_values("rmse", kind="stable").drop_duplicates(k).head(3); write(f, dict(model=model, budget=budget, search_time_sec=float(R.seconds.sum()), n_trials=len(R), top=[dict(rank=i, hyperparameters=json.loads(r[k].to_json()), epoch=int(r.epoch), inner_rmse=float(r.rmse)) for i, (_, r) in enumerate(b.iterrows(), 1)])); return f"final search {model} {b.rmse.iloc[0]:.3f}"


def clean_hp(model, hp): return {k: next(v for v in T.CFG[model][k] if v == hp[k]) for k in T.CFG[model]}


def neighbours(hp):
    """one step up and down for d_model and learning_rate, one at a time; steps outside the space are skipped"""
    for p in ("d_model", "learning_rate"):
        g = T.CFG["transformer_pm25"][p]; i = g.index(hp[p])
        for v, j in (("hp_up", i + 1), ("hp_down", i - 1)):
            if 0 <= j < len(g): yield v, p, dict(hp, **{p: g[j]})


def sensitivity(D, rank, variant, p, hp, seed):
    """trained like a search trial: inner-train, early stopping and score on the inner validation set"""
    from src.models.transformer import train
    f = OUT / "sensitivity" / f"{rank}__{variant}__{p or 'none'}__{seed}.json"
    if f.exists(): return f"{f.stem} skipped"
    a, b = final_split(D); P = T.Problem(D, a, "transformer_pm25"); t = time.time(); _, ep, r = train(hp, P.tensors(a) + (P.ty[a],), T.CFG["budgets"]["reduced"]["epochs"], seed, T.CFG["training"], val=(*P.tensors(b), lambda z: rmse(D.y[b], P.back(z))))
    write(f, dict(rank=rank, variant=variant, parameter=p, hyperparameters=hp, seed=seed, rmse=r, epoch=ep, n_validation=len(b), fit_time_sec=time.time() - t)); return f"{f.stem} {r:.3f}"


def training_size(D, model, share):
    """temporal fold 5: fixed validation block, training on the most recent share of its training dates; hyperparameters of the fold, epochs chosen again on an inner split"""
    f = OUT / "size" / f"{model}__{int(100 * share)}.json"
    if f.exists(): return f"{f.stem} skipped"
    tr, te = D.fold("temporal", 5); u = np.sort(D.d.target_date.values[tr]); u = np.unique(u); tr = tr[D.d.target_date.values[tr] >= u[int(round(len(u) * (1 - share)))]] if share < 1 else tr; hp, ep = {}, 0
    if model != "persistence_pm25":
        q = json.loads((CV / "runs" / f"{model}__temporal__5__full.json").read_text()); hp, ep = q["hyperparameters"], q["epoch"]
        if model == "transformer_pm25" and share < 1:
            from src.models.transformer import train
            a, b = S.inner_split(D.d, tr, "temporal"); P = T.Problem(D, a, model); ep = train(hp, P.tensors(a) + (P.ty[a],), 60, C.SEED, T.CFG["training"], val=(*P.tensors(b), lambda z: rmse(D.y[b], P.back(z))))[1]
    A, I = [], {}
    for s in (T.SEEDS if model in ("xgb_pm25", "transformer_pm25") else [C.SEED]):
        p, i = (D.d.pm25_origin.values[te].astype("float64"), {}) if model == "persistence_pm25" else T.fit_predict(D, tr, te, model, hp, ep, s); I[str(s)] = dict(i, rmse=rmse(D.y[te], p)); A.append(D.d.iloc[te][["sample_id", "y", "pm25_origin"]].assign(y_pred=p, seed=s))
    f.parent.mkdir(parents=True, exist_ok=True); pd.concat(A).to_parquet(f.with_suffix(".parquet"), index=False); write(f, dict(model=model, share=share, n_train=len(tr), n_validation=len(te), train_from=str(D.d.target_date.iloc[tr].min().date()), epoch=ep, hyperparameters=hp, seeds=I)); return f"size {f.stem} {np.mean([v['rmse'] for v in I.values()]):.3f}"


_D = {}


def one(kind, *a):
    if "d" not in _D: _D["d"] = T.Data()
    D = _D["d"]
    if kind == "final": return final_search(D, *a)
    if kind == "sensitivity": return sensitivity(D, *a)
    if kind == "size": return training_size(D, *a)
    if kind == "ablation": m, s, k, v, seeds = a; return T.job(D, m, s, k, "reduced", CV, v, seeds)


def sensitivity_jobs():
    J = []
    for c in json.loads((OUT / "final/transformer_pm25.json").read_text())["top"]:
        hp = clean_hp("transformer_pm25", c["hyperparameters"]); J += [("sensitivity", c["rank"], f"seed_{i}", None, hp, s) for i, s in enumerate(T.SEEDS)] + [("sensitivity", c["rank"], v, p, h, C.SEED) for v, p, h in neighbours(hp)]
    return J


def other_jobs(seeds=T.SEEDS):
    J = [("size", m, s) for m in ["persistence_pm25"] + ABLATED for s in SIZES]
    for m in reversed(ABLATED): J += [("ablation", m, s, k, v, seeds) for s, V in (("temporal", FEATURE_GROUPS + PREPROCESSING), ("spatial", FEATURE_GROUPS)) for v in V for k in range(1, 6)]
    return J
