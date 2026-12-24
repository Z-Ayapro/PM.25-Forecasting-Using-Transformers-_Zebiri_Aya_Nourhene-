"""Nested training. One job = (model, scheme, fold, variant): search on the inner validation set, refit on the whole training fold with 3 seeds, score the outer fold once.
Each job saves its files at the end and is skipped if they exist; Transformer trials are also saved one by one."""
import json, os, pickle, time
import numpy as np
import pandas as pd
from src import config as C, features as F, splits as S
from src.metrics import rmse
from src.preprocessing import TabularPrep, WindowPrep

CFG = json.loads((C.ROOT / "configs/search.json").read_text()); MODELS = ["persistence_pm25", "elasticnet_pm25", "xgb_pm25", "transformer_pm25"]; SEEDS = [42, 43, 44]
GAS_FLAGS = ["NO2_CO_missing", "O3_missing"]
DROP = dict(remove_AOD=["AOD"], remove_NO2_CO_O3=C.GASES + GAS_FLAGS, remove_meteo=C.WEATHER, remove_calendar=["doy_sin", "doy_cos", "calendar"], remove_pm25_history=["pm25"], without_missing_indicator=F.INDICATORS)
VARIANTS = ["full"] + list(DROP) + ["remove_lags_rolling", "log1p_target"]


class Data:
    """development samples and their windows; `smoke` keeps a few stations"""
    def __init__(self, L=None, smoke=False, partition="development"):
        self.L = L or CFG["training"]["window"]; x = pd.read_parquet(C.PROC / "clean.parquet"); s = pd.read_parquet(C.PROC / "samples.parquet")
        self.d = (s[s.partition == partition] if isinstance(partition, str) else s[s.partition.isin(partition)]).reset_index(drop=True)
        self.keep = np.arange(len(self.d))
        if smoke: self.keep = np.where(self.d.station_id.isin(self.d.station_id.value_counts().index[:12]))[0]
        self.X, self.mask = F.windows(x, self.d, self.L); self.y = self.d.y.values.astype("float64"); self.cal = F.day_of_year(self.d.target_date)

    def fold(self, scheme, k):
        a, b = S.load(scheme)[1][k - 1]; return np.intersect1d(a, self.keep), np.intersect1d(b, self.keep)


class Problem:
    """data prepared for one training set; every statistic is fitted on `tr` only"""
    def __init__(self, D, tr, model, variant="full"):
        self.D, self.tr, self.variant = D, tr, variant; self.f, self.inv = (np.log1p, np.expm1) if variant == "log1p_target" else (lambda v: v, lambda v: v); self.y = self.f(D.y); self.drop = DROP.get(variant, [])
        L = 1 if variant == "remove_lags_rolling" else D.L; self.neural = model == "transformer_pm25"; X, m = D.X[:, -L:], D.mask[:, -L:]; self.w = WindowPrep().fit(X[tr], m[tr], self.y[tr])
        if self.neural:
            import torch
            c = [i for i, n in enumerate(F.CHANNELS) if n not in self.drop]; self.T = (torch.from_numpy(self.w.transform(X, m)[..., c].astype("float32")), torch.from_numpy(m), torch.from_numpy(D.cal[:, :0] if "calendar" in self.drop else D.cal)); self.ty = torch.from_numpy(self.w.scale_y(self.y).astype("float32"))
        else:
            Q = F.tabular(D.X, D.mask, D.d); q = [n for n in Q if n.split("__")[0] not in self.drop and (L > 1 or n.endswith("lag0") or n.startswith("calendar"))]; p = TabularPrep().fit(Q[q].iloc[tr]); 
            if variant == "without_missing_indicator": p.flags = []; p.fit_scaler(Q[q].iloc[tr])
            self.Z = p.transform(Q[q]).values.astype("float32"); self.names = list(p.mean.index)

    def back(self, z): return np.maximum(self.inv(z * self.w.y_std + self.w.y_mean), 0).astype("float64")
    def tensors(self, i): return tuple(t[i] for t in self.T)

    def tabular_model(self, model, hp, seed):
        if model == "elasticnet_pm25":
            from sklearn.linear_model import ElasticNet
            m = ElasticNet(max_iter=5000, tol=1e-3, **hp)
        else:
            import xgboost as xgb
            m = xgb.XGBRegressor(tree_method="hist", n_jobs=1, random_state=seed, **hp)
        return m.fit(self.Z[self.tr], self.w.scale_y(self.y[self.tr]))


def candidates(model, n, seed=C.SEED):
    """the full grid for ElasticNet, n different random configurations for XGBoost"""
    from sklearn.model_selection import ParameterGrid
    G = list(ParameterGrid(CFG[model])); return G if model == "elasticnet_pm25" else [G[i] for i in np.random.default_rng(seed).permutation(len(G))[:n]]


def search(D, tr, model, scheme, budget, out, name, inner=None):
    """returns (best configuration, best epoch, table of trials)"""
    B = CFG["budgets"][budget]; it, iv = inner or S.inner_split(D.d, tr, scheme); P = Problem(D, it, model); R = []; score = lambda z: rmse(D.y[iv], P.back(z))
    if model != "transformer_pm25":
        for hp in candidates(model, B["trials"]): t = time.time(); m = P.tabular_model(model, hp, C.SEED); R.append(dict(hp, rmse=score(m.predict(P.Z[iv])), epoch=0, state="COMPLETE", seconds=time.time() - t))
    else:
        import optuna
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
        from src.models.transformer import train
        optuna.logging.set_verbosity(optuna.logging.ERROR); (out / "optuna").mkdir(parents=True, exist_ok=True); f = str(out / "optuna" / f"{name}.log"); tt = P.tensors(it) + (P.ty[it],); tv = P.tensors(iv)
        store = JournalStorage(JournalFileBackend(f, lock_obj=JournalFileOpenLock(f))); done = 0
        try: done = len([t for t in optuna.load_study(study_name=name, storage=store).trials if t.state.is_finished()])
        except KeyError: pass
        st = optuna.create_study(study_name=name, storage=store, load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=C.SEED + done), pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=4))

        def objective(t):
            hp = {k: t.suggest_categorical(k, v) for k, v in CFG[model].items()}

            def report(v, ep):
                t.report(v, ep)
                if t.should_prune(): raise optuna.TrialPruned()
            _, ep, r = train(hp, tt, B["epochs"], C.SEED, CFG["training"], val=(*tv, score), report=report); t.set_user_attr("epoch", ep); return r
        st.optimize(objective, n_trials=max(B["trials"] - done, 0))
        for t in st.trials:
            if t.state.is_finished(): R.append(dict(t.params, rmse=t.value, epoch=t.user_attrs.get("epoch", 0), state=t.state.name, seconds=t.duration.total_seconds()))
    R = pd.DataFrame(R); ok = R[R.state == "COMPLETE"].sort_values("rmse", kind="stable"); b = ok.iloc[0]; keys = list(CFG[model]); return {k: b[k].item() if hasattr(b[k], "item") else b[k] for k in keys}, int(b.epoch), R


def fit_predict(D, tr, te, model, hp, epoch, seed, variant="full", keep=False):
    """returns (prediction for te in µg/m³, information)"""
    P = Problem(D, tr, model, variant); t = time.time(); I = {}
    if model == "transformer_pm25":
        from src.models.transformer import predict, train
        net, _, _ = train(hp, P.tensors(tr) + (P.ty[tr],), epoch, seed, CFG["training"]); I["fit_time_sec"] = time.time() - t; t = time.time(); z = predict(net, *P.tensors(te)); I["inference_time_sec"] = time.time() - t; I["n_parameters"] = sum(p.numel() for p in net.parameters()); I["model_size_mb"] = 4 * I["n_parameters"] / 1e6; I["n_features"] = P.T[0].shape[-1]; m = net
    else:
        m = P.tabular_model(model, hp, seed); I["fit_time_sec"] = time.time() - t; t = time.time(); z = m.predict(P.Z[te]); I["inference_time_sec"] = time.time() - t; I["model_size_mb"] = len(pickle.dumps(m)) / 1e6; I["n_features"] = P.Z.shape[1]
        if model == "xgb_pm25": I["n_trees"] = hp["n_estimators"]
        else: I["n_parameters"] = int((m.coef_ != 0).sum()) + 1
    return (P.back(z), I, P, m) if keep else (P.back(z), I)


def job(D, model, scheme, k, budget, out, variant="full", seeds=SEEDS):
    """runs one job; for an ablation variant the hyperparameters of the full model of the same fold are reused"""
    name = f"{model}__{scheme}__{k}__{variant}"; fj, fp = out / "runs" / f"{name}.json", out / "predictions" / f"{name}.parquet"
    if fj.exists() and fp.exists(): return name + " skipped"
    for f in (fj, fp): f.parent.mkdir(parents=True, exist_ok=True)
    tr, te = D.fold(scheme, k); J = dict(model=model, scheme=scheme, fold=k, variant=variant, budget=budget, n_train=len(tr), n_validation=len(te), window=D.L, started=time.strftime("%Y-%m-%dT%H:%M:%S"), hyperparameters={}, epoch=0, search_time_sec=0.0, seeds={}); hp, ep = {}, 0
    if model != "persistence_pm25":
        if variant == "full":
            t = time.time(); hp, ep, R = search(D, tr, model, scheme, budget, out, name); J["search_time_sec"] = float(R.seconds.sum()); J["search_wall_sec"] = time.time() - t; J["n_trials"] = len(R); (out / "trials").mkdir(exist_ok=True); R.to_csv(out / "trials" / f"{name}.csv", index=False)
        else: q = json.loads((out / "runs" / f"{model}__{scheme}__{k}__full.json").read_text()); hp, ep = q["hyperparameters"], q["epoch"]
        J["hyperparameters"], J["epoch"] = hp, ep
    A = []
    for s in ([C.SEED] if model in ("persistence_pm25", "elasticnet_pm25") else seeds):
        if model == "persistence_pm25": p, I = D.d.pm25_origin.values[te].astype("float64"), dict(fit_time_sec=0.0, inference_time_sec=0.0, model_size_mb=0.0, n_parameters=0, n_features=1)
        else: p, I = fit_predict(D, tr, te, model, hp, ep, s, variant)
        J["seeds"][str(s)] = dict(I, rmse=rmse(D.y[te], p)); A.append(D.d.iloc[te][["sample_id", "station_id", "origin_date", "target_date", "y", "pm25_origin"]].assign(y_pred=p, seed=s))
    pd.concat(A).assign(model_id=model, scheme=scheme, fold=k, variant=variant).to_parquet(fp, index=False); J["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); tmp = fj.with_suffix(".tmp"); tmp.write_text(json.dumps(J, indent=1)); os.replace(tmp, fj); return f"{name} rmse {np.mean([v['rmse'] for v in J['seeds'].values()]):.3f}"
