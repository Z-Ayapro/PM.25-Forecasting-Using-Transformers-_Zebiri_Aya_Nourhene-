"""Time-series diagnostics on calendar-aligned daily series (absent days = NaN)."""
import warnings
import numpy as np
from scipy import stats


def acf(x, k):
    """Pearson correlation of days exactly k calendar days apart, both observed."""
    a, b = x[:-k], x[k:]; m = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 20 and a[m].std() > 0 and b[m].std() > 0 else np.nan


def pacf(r):
    """partial autocorrelations from autocorrelations r (lags 1..K), Durbin-Levinson"""
    prev, out = [], []
    for k in range(1, len(r) + 1):
        a = (r[k - 1] - sum(p * r[k - 2 - j] for j, p in enumerate(prev))) / (1 - sum(p * r[j] for j, p in enumerate(prev)))
        prev = [p - a * q for p, q in zip(prev, prev[::-1])] + [a]; out.append(a)
    return np.array(out)


def longest_segment(x, max_gap=3, min_len=60):
    """Longest stretch whose holes are <= max_gap days, holes interpolated. FOR TESTS ONLY, never for modelling."""
    ok = np.where(~np.isnan(x))[0]
    if len(ok) < min_len: return None
    s = max(np.split(ok, np.where(np.diff(ok) > max_gap)[0] + 1), key=len)
    return np.interp(np.arange(s[0], s[-1] + 1), s, x[s]) if len(s) >= min_len else None


def unit_root(x):
    """(ADF p, KPSS p) on the longest segment"""
    from statsmodels.tsa.stattools import adfuller, kpss
    s = longest_segment(x)
    if s is None or s.std() == 0: return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(adfuller(s, maxlag=14, autolag="AIC")[1]), float(kpss(s, nlags="auto")[1])


def ljung_box(r, n, lags=14):
    q = n * (n + 2) * np.nansum(np.asarray(r[:lags]) ** 2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(q, lags)) if np.isfinite(r[0]) else np.nan


def pelt_breaks(x, min_seg=4):
    """number of mean shifts (PELT, L2 cost, penalty 3 log(n) sigma^2 with a robust sigma)"""
    n = len(x)
    if n < 3 * min_seg: return 0
    a, b = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(np.square(x))]; pen = 3 * np.log(n) * (np.median(np.abs(np.diff(x))) / 0.954) ** 2 + 1e-9
    cost = lambda i, j: b[j] - b[i] - (a[j] - a[i]) ** 2 / (j - i)
    F, last, R = np.full(n + 1, np.inf), np.zeros(n + 1, int), [0]; F[0] = -pen
    for t in range(min_seg, n + 1):
        v = {s: F[s] + cost(s, t) + pen for s in R if t - s >= min_seg}
        last[t] = min(v, key=v.get); F[t] = v[last[t]]
        R = [s for s in R if s not in v or v[s] - pen <= F[t]] + ([t - min_seg + 1] if t - min_seg + 1 >= min_seg else [])
    k, t = 0, n
    while last[t] > 0: k += 1; t = last[t]
    return k
