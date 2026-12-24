"""Phase 3: python scripts/phase3.py smoke | time"""
import os, pathlib, shutil, sys, time
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from src import config as C, train as T
torch.set_num_threads(1); OUT = C.ROOT / "results/smoke"

if sys.argv[1] == "smoke":
    shutil.rmtree(OUT, ignore_errors=True); D = T.Data(smoke=True); t = time.time()
    for m in T.MODELS:
        for s in T.S.SCHEMES: print(T.job(D, m, s, 5, "smoke", OUT))
    for m in T.MODELS[1:]:
        for v in T.VARIANTS[1:]: print(T.job(D, m, "temporal", 5, "smoke", OUT, v, seeds=[42]))
    print(T.job(D, "xgb_pm25", "temporal", 5, "smoke", OUT)); print("smoke seconds", round(time.time() - t))
else:
    from src.models.transformer import train
    D = T.Data(); tr, _ = D.fold("temporal", 5); P = T.Problem(D, tr[:6400], "transformer_pm25"); i = tr[:6400]; R = []
    for d, n in ((32, 1), (32, 3), (64, 2), (128, 1), (128, 3)): t = time.time(); train(dict(d_model=d, num_heads=4, num_layers=n, dropout=.1, learning_rate=5e-4), P.tensors(i) + (P.ty[i],), 1, 42, T.CFG["training"]); R.append(dict(d_model=d, num_layers=n, us_per_sample_epoch=1e6 * (time.time() - t) / len(i)))
    for m, hp in (("xgb_pm25", dict(n_estimators=500, learning_rate=.05, max_depth=9, subsample=.8)), ("elasticnet_pm25", dict(alpha=.001, l1_ratio=.1))): Q = T.Problem(D, tr, m); t = time.time(); Q.tabular_model(m, hp, 42); print(m, "largest fit seconds", round(time.time() - t, 1), "features", Q.Z.shape)
    R = pd.DataFrame(R).round(0); print(R)
    if len(sys.argv) > 2: R.to_csv(C.AUX / "timing.csv", index=False)
