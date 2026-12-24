"""Chooses the window length once (7, 14 or 30 days) with one fixed configuration, on the inner validation sets of the temporal folds only."""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config as C, runner

HP = dict(d_model=64, num_heads=4, num_layers=2, dropout=.1, learning_rate=5e-4)


def one(L, k):
    from src import splits as S, train as T
    from src.models.transformer import train
    f = C.AUX / f"window_{L}_{k}.tmp"
    if f.exists(): return f"L={L} fold={k} skipped"
    t = time.time(); D = T.Data(L); tr, _ = D.fold("temporal", k); a, b = S.inner_split(D.d, tr, "temporal"); P = T.Problem(D, a, "transformer_pm25")
    _, ep, r = train(HP, P.tensors(a) + (P.ty[a],), 60, C.SEED, T.CFG["training"], val=(*P.tensors(b), lambda z: T.rmse(D.y[b], P.back(z))))
    pd.DataFrame([dict(window=L, fold=k, inner_rmse=r, best_epoch=ep, seconds=time.time() - t)]).to_csv(f, index=False); return f"L={L} fold={k} {r:.3f} epoch {ep} {time.time() - t:.0f}s"


if __name__ == "__main__":
    if (C.AUX / "window_choice.csv").exists(): sys.exit(0)
    if runner.run(one, [(L, k) for k in (5, 4, 3, 2, 1) for L in (30, 14, 7)]): sys.exit(1)
    f = sorted(C.AUX.glob("window_*.tmp")); R = pd.concat(map(pd.read_csv, f)); [q.unlink() for q in f]; R.to_csv(C.AUX / "window_choice.csv", index=False); W = R.pivot(index="fold", columns="window", values="inner_rmse"); print(W.round(3), "\n", W.mean().round(3))
    p = C.ROOT / "configs/search.json"; s = p.read_text(); p.write_text(s.replace('"window": 14', f'"window": {W.mean().idxmin()}')); print("window fixed:", W.mean().idxmin(), flush=True)      # rule: lowest mean inner RMSE
