"""Phase 7: the single final test. Settings must be frozen first; a lock file refuses a second run."""
import hashlib, json, subprocess, time
import numpy as np
import pandas as pd
from src import config as C, metrics as M, phase5 as F, train as T

FROZEN, LOCK, PRED = C.ROOT / "configs/frozen.json", C.RESULTS / "test_lock.json", C.AUX / "test"


def freeze():
    """copies the best configuration of the final search (development data only) into configs/frozen.json"""
    if FROZEN.exists(): raise SystemExit("already frozen")
    J = {m: (lambda c: dict(hyperparameters=F.clean_hp(m, c["hyperparameters"]), epoch=c["epoch"]))(json.loads((F.OUT / "final" / f"{m}.json").read_text())["top"][0]) for m in F.ABLATED}; J["persistence_pm25"] = dict(hyperparameters={}, epoch=0); FROZEN.write_text(json.dumps(dict(window=T.CFG["training"]["window"], seeds=T.SEEDS, models=J), indent=1)); return J


def predict_all(D, tr, te, frozen):
    """every model is fitted on tr and predicts te; returns long table and run information"""
    A, I = [], []
    for m, c in frozen["models"].items():
        for s in (frozen["seeds"] if m in ("xgb_pm25", "transformer_pm25") else [C.SEED]):
            if m == "persistence_pm25": p, i = D.d.pm25_origin.values[te].astype("float64"), dict(fit_time_sec=0.0, inference_time_sec=0.0, model_size_mb=0.0, n_parameters=0, n_features=1)
            else: p, i = T.fit_predict(D, tr, te, m, c["hyperparameters"], c["epoch"], s)
            A.append(D.d.iloc[te][["sample_id", "station_id", "origin_date", "target_date", "y", "pm25_origin"]].assign(y_pred=p, seed=s, model_id=m)); I.append(dict(i, model=m, seed=s))
    return pd.concat(A), pd.DataFrame(I)


def run(approved_second_run=False):
    if not FROZEN.exists(): raise SystemExit("freeze the settings first")
    if LOCK.exists() and not approved_second_run: raise SystemExit("REFUSED: the test has already been run (test_lock.json)")
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    if git("status", "--porcelain", "src", "configs", "scripts"): raise SystemExit("commit the code and the frozen settings first")
    frozen = json.loads(FROZEN.read_text()); D = T.Data(frozen["window"], partition=["development", "test"]); tr, te = (np.where(D.d.partition == k)[0] for k in ("development", "test")); assert D.d.target_date.iloc[tr].max() < D.d.target_date.iloc[te].min() - pd.Timedelta(days=1)
    LOCK.write_text(json.dumps(dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit=git("rev-parse", "HEAD"), config_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(), n_train=len(tr), n_test=len(te)), indent=1))      # written before any score exists
    P, I = predict_all(D, tr, te, frozen); PRED.mkdir(parents=True, exist_ok=True); P.to_parquet(PRED / "predictions.parquet", index=False); I.to_csv(PRED / "runs.csv", index=False); summarise(P).to_csv(PRED / "scores.csv", index=False)


def summarise(P):
    """scores by model and seed: whole test, calendar year 2025, without Gibraltar, by month"""
    g = pd.read_csv(C.AUX / "stations.csv").query("sensor_name == 'Gibraltar'").station_id; R = []
    parts = {"all": lambda q: q, "year_2025": lambda q: q[q.target_date.dt.year == 2025], "without_gibraltar": lambda q: q[~q.station_id.isin(g)], **{f"month_{k}": (lambda q, k=k: q[q.target_date.dt.strftime("%Y-%m") == k]) for k in sorted(P.target_date.dt.strftime("%Y-%m").unique())}}
    for (m, s), q in P.groupby(["model_id", "seed"]):
        for k, f in parts.items():
            v = f(q)
            if len(v): R.append(dict(model=m, seed=s, part=k, n=len(v), **M.scores(v.y, v.y_pred, v.pm25_origin)))
    return pd.DataFrame(R)
