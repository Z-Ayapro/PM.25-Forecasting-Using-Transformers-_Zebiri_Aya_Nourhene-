import numpy as np, pandas as pd, pytest
from src import config as C, data_loader as L, diagnostics as D, eda_tables as E


@pytest.fixture(scope="module")
def data(): pm, sat, m = L.load_sources(); return (pm, sat, m) + L.clean(pm, sat)


def test_target_valid_and_never_imputed(data):
    pm, _, _, x, st, log = data
    assert x.pm25.between(0, 500, inclusive="neither").all() and not x.duplicated(["station_id", "date"]).any()
    k = pm.assign(lat=pm.latitude.round(5), lon=pm.longitude.round(5))[["date", "lat", "lon", "pm25"]]; j = x.merge(k, on=["date", "lat", "lon"], suffixes=("", "_raw"))
    assert set(x.pm25.round(9)) <= set(k.pm25.round(9)) and len(j) >= len(x) and log.rows_removed.sum() + len(x) == len(pm)


def test_station_matching(data):
    _, _, _, x, st, _ = data
    assert st.station_id.is_unique and (st[st.status == "retained"].match_deg <= .25).all() and st.lat.between(30, 46).all() and st.lon.between(-6, 37).all()


def test_merged_file_is_reproduced(data):
    pm, sat, m, *_ = data; j = pm.merge(sat, on=["date", "latitude", "longitude"]).sort_values(["date", "latitude", "longitude"]); m = m.sort_values(["date", "latitude", "longitude"])
    assert len(j) == len(m); np.testing.assert_allclose(j.pm25, m.pm25); np.testing.assert_allclose(j.AOD, m.AOD)


def test_acf_uses_calendar_lags():
    r = np.random.default_rng(0); z = np.zeros(20000)
    for i in range(1, len(z)): z[i] = .7 * z[i - 1] + r.normal()
    z[r.random(len(z)) < .5] = np.nan; assert abs(D.acf(z, 1) - .7) < .03 and abs(D.pacf([.7, .49, .343])[1]) < 1e-9


def test_csv_schema():
    a, b = pd.read_csv(C.RESULTS / "Exploratory_Data.csv"), pd.read_csv(C.RESULTS / "Exploratory_temporal.csv")
    assert list(a) == E.COLS_DATA and list(b) == E.COLS_TEMP and len(E.COLS_DATA) == 45 and len(E.COLS_TEMP) == 35 and a.variable.is_unique and not b.duplicated(["variable", "node_id"]).any()
    assert set(a.family) <= {"Target", "AOD", "NO2", "CO", "O3", "Meteorological", "Calendar", "Lag", "Rolling", "Spatial", "ID"} and set(a.type) <= {"numeric", "categorical", "datetime", "id"}
