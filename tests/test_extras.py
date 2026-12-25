"""Longer horizons and Shapley values."""
import numpy as np
import pandas as pd
import pytest
from src import config as C, horizon as H, shap_values as V, train as T
from src.explain import BASE, Fitted


@pytest.mark.parametrize("h", H.HORIZONS)
def test_horizon_samples_and_folds(h):
    D = H.Data(h); d = D.d; assert ((d.target_date - d.origin_date).dt.days == h).all() and d.sample_id.is_unique and d.target_date.max() < pd.Timestamp(C.TEST_START)
    x = pd.read_parquet(C.PROC / "clean.parquet").set_index(["station_id", "date"]).pm25; q = d.sample(300, random_state=0); assert np.allclose(x.loc[list(zip(q.station_id, q.target_date))], q.y) and np.allclose(x.loc[list(zip(q.station_id, q.origin_date))], q.pm25_origin)
    assert np.allclose(D.X[:, -1, 0], d.pm25_origin)
    for k in range(1, 6): a, b = D.fold("temporal", k); assert d.target_date.iloc[a].max() < d.origin_date.iloc[b].min() and len(a) > 1000 and len(b) > 500


def test_exact_shapley_equals_the_shap_library():
    import shap
    D = T.Data(); tr, te = D.fold("temporal", 1); M = Fitted(D, tr, te, "xgb_pm25", dict(n_estimators=30, learning_rate=.1, max_depth=3, subsample=1.0), 0); i = np.arange(3); R, v0, v1 = V.shapley(M, i); assert np.allclose(R.sum(1), v1 - v0, atol=1e-4)
    for j in i: f = lambda z: np.array([V.coalition(M, np.array([j]), q > .5)[0] for q in z]); e = shap.explainers.ExactExplainer(f, np.zeros((1, len(BASE)))); assert np.allclose(e(np.ones((1, len(BASE)))).values[0], R[j], atol=1e-3)
