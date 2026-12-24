"""Leakage tests on real development data."""
import numpy as np, pandas as pd, pytest
from src import config as C, features as F, preprocessing as Pr, splits as S

DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def x(): return pd.read_parquet(C.PROC / "clean.parquet")


@pytest.fixture(scope="module")
def s(): return pd.read_parquet(C.PROC / "samples.parquet")


def test_samples_are_true_next_days(x, s):
    v = x.set_index(["station_id", "date"]).pm25; assert s.sample_id.is_unique
    np.testing.assert_array_equal(v.loc[list(zip(s.station_id, s.origin_date + DAY))].values, s.y.values); np.testing.assert_array_equal(v.loc[list(zip(s.station_id, s.origin_date))].values, s.pm25_origin.values)


def test_temporal_folds_dates_and_gap():
    d, folds = S.load("temporal"); assert len(folds) == 5
    for a, b in folds:
        A, B = d.target_date[a], d.target_date[b]; assert not set(A) & set(B) and B.min() - A.max() >= 2 * DAY
        i, v = S.inner_split(d.assign(site_id=""), a, "temporal"); assert d.target_date[v].min() - d.target_date[i].max() >= 2 * DAY and set(i) | set(v) <= set(a)


def test_spatial_folds_share_no_station_or_site(s):
    d, folds = S.load("spatial"); d["site_id"] = s.set_index("sample_id").site_id.loc[d.sample_id].values
    for a, b in folds + [S.inner_split(d, a, "spatial") for a, _ in folds]:
        assert not set(d.station_id[a]) & set(d.station_id[b]) and not set(d.site_id[a]) & set(d.site_id[b])
    assert sorted(np.concatenate([b for _, b in folds])) == list(range(len(d)))


def test_no_test_date_in_any_fold_and_same_samples():
    D = [S.load(k)[0] for k in S.SCHEMES]
    for k, d in zip(S.SCHEMES, D): assert d.target_date.max() < pd.Timestamp(C.TEST_START) - DAY and d.equals(D[0])
    for k in S.SCHEMES:
        for a, b in S.load(k)[1]: assert not set(a) & set(b)


@pytest.mark.parametrize("t", ["2019-06-15", "2022-03-14", "2024-05-01"])
def test_future_perturbation(x, s, t):
    t = pd.Timestamp(t); q = s[(s.origin_date <= t) & (s.origin_date > t - 40 * DAY)]; z = x.copy(); f = z.date > t; z.loc[f, C.VARIABLES] = np.random.default_rng(0).normal(1e3, 1e3, (f.sum(), len(C.VARIABLES))); z = z[~(f & (z.pm25 > 1500))]
    X, m = F.windows(x, q, 30); X2, m2 = F.windows(z, q, 30); assert len(q) > 50; np.testing.assert_array_equal(X, X2); np.testing.assert_array_equal(m, m2); pd.testing.assert_frame_equal(F.tabular(X, m, q), F.tabular(X2, m2, q))
    z = x.copy(); z.loc[z.date == t, "pm25"] += 1; assert not np.array_equal(X, F.windows(z, q, 30)[0])      # the test can detect a change


def test_features_brute_force_and_no_bridge(x, s):
    q = s.sample(300, random_state=0); X, m = F.windows(x, q, 14); T = F.tabular(X, m, q); v = x.set_index(["station_id", "date"]).pm25; hit = 0
    for i, r in enumerate(q.itertuples()):
        w = [v.get((r.station_id, r.origin_date - k * DAY), np.nan) for k in range(14)]
        for k in range(7): np.testing.assert_allclose(T.iloc[i][f"pm25__lag{k}"], w[k], rtol=1e-5)
        np.testing.assert_allclose(T.iloc[i]["pm25__mean3"], np.nanmean(w[:3]), rtol=1e-4); np.testing.assert_allclose(T.iloc[i]["pm25__max7"], np.nanmax(w[:7]), rtol=1e-5); np.testing.assert_allclose(T.iloc[i]["pm25__diff1"], w[0] - w[1], rtol=1e-3, atol=1e-3); hit += np.isnan(w).any()
    assert hit > 20


def test_preprocessing_uses_training_data_only(x, s):
    d, folds = S.load("temporal"); a, b = folds[0]; q = s.set_index("sample_id", drop=False).loc[d.sample_id]; A, B = q.iloc[a], q.iloc[b[:500]]; z = x.copy(); f = z.date > A.target_date.max(); z.loc[f, C.VARIABLES] *= 50; out = []
    for data in (x, z):
        Xa, ma = F.windows(data, A, 14); Xb, mb = F.windows(data, B, 14); w = Pr.WindowPrep().fit(Xa, ma, A.y); t = Pr.TabularPrep().fit(F.tabular(Xa, ma, A)); before = w.mean.copy(); Zb = w.transform(Xb, mb); Tb = t.transform(F.tabular(Xb, mb, B)); assert np.array_equal(before, w.mean) and np.isfinite(Zb).all() and np.isfinite(Tb.values).all(); out.append((w, t))
    (w, t), (w2, t2) = out
    for k in ("median", "mean", "std"): np.testing.assert_array_equal(getattr(w, k), getattr(w2, k)); pd.testing.assert_series_equal(getattr(t, k), getattr(t2, k))


def test_identifiers_are_not_predictors(x, s):
    q = s.head(50); X, m = F.windows(x, q, 14); names = {c.split("__")[0] for c in F.tabular(X, m, q)} | set(F.CHANNELS); assert not names & {"station_id", "site_id", "point_id", "lat", "lon", "sample_id"} and X.shape[-1] == len(F.CHANNELS)


def test_gases_unseen_in_training_stay_neutral(s, x):
    """fold 1 has no gas value in training but its validation block has some"""
    d, folds = S.load("temporal"); a, b = folds[0]; q = s.set_index("sample_id", drop=False).loc[d.sample_id]; Xa, ma = F.windows(x, q.iloc[a], 14); Xb, mb = F.windows(x, q.iloc[b], 14); j = [F.CHANNELS.index(g) for g in C.GASES]; k = [F.CHANNELS.index(g) for g in ("NO2_CO_missing", "O3_missing")]
    assert np.isnan(Xa[:, -1][:, j]).all() and not np.isnan(Xb[:, -1][:, j]).all(); w = Pr.WindowPrep().fit(Xa, ma, q.y.iloc[a]); Z = w.transform(Xb, mb); assert (Z[..., j] == 0).all() and (Z[~mb][:, k] == 1).all()
    t = Pr.TabularPrep().fit(F.tabular(Xa, ma, q.iloc[a])); assert not [c for c in t.columns if c.split("__")[0] in C.GASES + ["NO2_CO_missing", "O3_missing"]]
