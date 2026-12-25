"""Optional: exact Shapley values of the 11 base variables, for the three trained models, on the temporal validation folds.
One player = one base variable (its whole window, or all its features). An absent player is set to its training average, as in the local cases. All 2^11 coalitions are computed, so there is no sampling error."""
from math import factorial
import numpy as np
import pandas as pd
from src import config as C
from src.explain import BASE, Fitted, selected

OUT, N_SAMPLES, K = C.AUX / "shap", 200, len(BASE)


def coalition(M, i, on):
    """predictions of samples i when only the variables with on[j] = True keep their values"""
    c = [q for j, b in enumerate(BASE) if not on[j] for q in M.col[b]]
    if M.neural:
        from src.models.transformer import predict
        X, m, cal = (t[i] for t in M.X); X = X.clone(); X[..., c] = 0; return M.P.back(predict(M.m, X, m, cal if on[BASE.index("calendar")] else cal * 0))
    Z = M.X[i].copy(); Z[:, c] = 0; return M.P.back(M.m.predict(Z))


def shapley(M, i):
    """(values [samples, variables], prediction with nothing, prediction with everything)"""
    B = ((np.arange(2 ** K)[:, None] >> np.arange(K)) & 1).astype(bool); V = np.stack([coalition(M, i, b) for b in B]); n = B.sum(1); R = np.zeros((len(i), K))
    for j in range(K): s = np.where(~B[:, j])[0]; w = np.array([factorial(q) * factorial(K - q - 1) / factorial(K) for q in n[s]]); R[:, j] = w @ (V[s + 2 ** j] - V[s])
    return R, V[0], V[-1]


def job(D, model, k):
    f = OUT / f"{model}__{k}.csv"
    if f.exists(): return f"shap {f.stem} skipped"
    tr, te = D.fold("temporal", k); M = Fitted(D, tr, te, model, *selected(model, "temporal", k)); i = np.sort(np.random.default_rng(C.SEED).choice(len(te), N_SAMPLES, replace=False)); R, v0, v1 = shapley(M, i)
    assert np.allclose(R.sum(1), v1 - v0, atol=1e-3) and np.allclose(v1, M.pred[i], atol=1e-3); OUT.mkdir(parents=True, exist_ok=True)
    O = pd.DataFrame(R, columns=BASE); O.insert(0, "base_value", v0); O.insert(0, "prediction", v1); O.insert(0, "pm25_today", D.d.pm25_origin.values[te][i]); O.insert(0, "sample_id", D.d.sample_id.values[te][i]); O.insert(0, "fold", k); O.insert(0, "model", model); O.to_csv(f, index=False, float_format="%.5g"); return f"shap {f.stem} top {np.abs(R).mean(0).argsort()[::-1][:3].tolist()}"
