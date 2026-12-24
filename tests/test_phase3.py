"""Model tests."""
import numpy as np, pandas as pd, pytest, torch
from src import metrics as M, train as T
from src.models.transformer import PM25Transformer, predict, train

torch.set_num_threads(1)
@pytest.fixture(scope="module")
def D(): return T.Data(smoke=True)


def test_masked_days_have_no_influence(D):
    i = D.keep[np.where(D.mask[D.keep].any(1))[0][:200]]; torch.manual_seed(0); net = PM25Transformer(D.X.shape[-1], 32, 4, 2).eval(); X = torch.nan_to_num(torch.from_numpy(D.X[i])); m = torch.from_numpy(D.mask[i]); k = torch.from_numpy(D.cal[i]); Z = X.clone(); Z[m] = 1e3; assert m.any()
    np.testing.assert_allclose(predict(net, X, m, k), predict(net, Z, m, k), rtol=1e-5); Z = X.clone(); Z[:, -1] += 1; assert not np.allclose(predict(net, X, m, k), predict(net, Z, m, k))


def test_can_overfit_one_batch(D):
    tr, _ = D.fold("temporal", 5); i = tr[-64:]; P = T.Problem(D, i, "transformer_pm25"); cfg = dict(T.CFG["training"]); net, _, _ = train(dict(d_model=64, num_heads=4, num_layers=2, dropout=0.0, learning_rate=1e-3), P.tensors(i) + (P.ty[i],), 400, 0, cfg)
    assert np.mean((predict(net, *P.tensors(i)) - P.ty[i].numpy()) ** 2) < .02


@pytest.mark.parametrize("model,hp", [("transformer_pm25", dict(d_model=32, num_heads=2, num_layers=1, dropout=.1, learning_rate=1e-3)), ("xgb_pm25", dict(n_estimators=100, learning_rate=.1, max_depth=3, subsample=.7)), ("elasticnet_pm25", dict(alpha=.01, l1_ratio=.5))])
def test_same_seed_same_result(D, model, hp):
    tr, te = D.fold("temporal", 2); a, b = (T.fit_predict(D, tr, te, model, hp, 2, 42)[0] for _ in range(2)); np.testing.assert_allclose(a, b, rtol=1e-6); assert (a >= 0).all() and T.rmse(D.y[te], a) < 1.5 * T.rmse(D.y[te], D.d.pm25_origin.values[te])


def test_metrics_by_hand():
    r = M.scores([10, 20, 30], [12, 18, 33], [11, 21, 31]); assert r["rmse"] == pytest.approx((17 / 3) ** .5) and r["mae"] == pytest.approx(7 / 3) and r["mase"] == pytest.approx(7 / 3) and r["r2"] == pytest.approx(1 - 17 / 200) and r["mape"] == pytest.approx(100 * (.2 + .1 + .1) / 3)


def test_all_models_scored_on_the_same_samples(D, tmp_path):
    for m in T.MODELS: T.job(D, m, "spatial", 1, "smoke", tmp_path, seeds=[42])
    Q = [pd.read_parquet(f)[["sample_id", "y"]] for f in sorted((tmp_path / "predictions").glob("*.parquet"))]; assert len(Q) == 4 and all(q.equals(Q[0]) for q in Q) and "skipped" in T.job(D, "xgb_pm25", "spatial", 1, "smoke", tmp_path)


def test_ablation_views(D):
    tr = D.fold("temporal", 5)[0]; full = T.Problem(D, tr, "transformer_pm25").T; h = T.Problem(D, tr, "transformer_pm25", "remove_pm25_history").T; g = T.Problem(D, tr, "transformer_pm25", "remove_lags_rolling").T; c = T.Problem(D, tr, "transformer_pm25", "remove_calendar").T
    assert h[0].shape[-1] == full[0].shape[-1] - 1 and g[0].shape[1] == 1 and c[2].shape[1] == 0 and not [n for n in T.Problem(D, tr, "xgb_pm25", "remove_pm25_history").names if n.startswith("pm25")] and not [n for n in T.Problem(D, tr, "xgb_pm25", "without_missing_indicator").names if "missing" in n or "absent" in n]
