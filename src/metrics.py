"""Metrics on the original scale (µg/m³). MASE is scaled by the persistence MAE of the same samples."""
import numpy as np

LEVELS = {"lt10": (0, 10), "10_25": (10, 25), "25_50": (25, 50), "gt50": (50, np.inf)}
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
mae = lambda y, p: float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def scores(y, p, persistence):
    y, p, b = (np.asarray(v, "float64") for v in (y, p, persistence)); e = p - y
    R = dict(rmse=rmse(y, p), mae=mae(y, p), r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), mase=mae(y, p) / mae(y, b), smape=float(100 * np.mean(2 * np.abs(e) / np.maximum(np.abs(y) + np.abs(p), 1e-9))), mape=float(100 * np.mean(np.abs(e) / y)))
    for k, (lo, hi) in LEVELS.items():
        m = (y > lo if lo == 0 else y >= lo) & (y < hi); R[f"rmse_{k}"] = rmse(y[m], p[m]) if m.any() else np.nan; R[f"bias_{k}"] = float(e[m].mean()) if m.any() else np.nan
    return R
