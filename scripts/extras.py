"""Optional parts: exact Shapley values, and forecasts 3 and 7 days ahead. python scripts/extras.py"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import runner

_D = {}


def one(kind, h, m, k):
    from src import horizon as H, shap_values as V, train as T
    if h not in _D: _D.clear(); _D[h] = T.Data() if h == 1 else H.Data(h)
    return V.job(_D[h], m, k) if kind == "shap" else H.job(_D[h], m, k)


if __name__ == "__main__":
    M = ["transformer_pm25", "xgb_pm25", "elasticnet_pm25"]; J = [("horizon", h, M[0], k) for k in (5, 4) for h in (3, 7)] + [("shap", 1, m, k) for m in M for k in (5, 4, 3, 2, 1)] + [("horizon", h, M[0], k) for h in (3, 7) for k in (3, 2, 1)] + [("horizon", h, m, k) for h in (3, 7) for m in M[1:] + ["persistence_pm25"] for k in range(1, 6)]
    sys.exit(runner.run(one, J))
