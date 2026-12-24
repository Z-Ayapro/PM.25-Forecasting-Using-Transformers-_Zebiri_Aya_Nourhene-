"""Phase 4: nested cross-validation. python scripts/run_cv.py [budget] ; finished jobs are skipped, so it can be restarted at any time."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import config as C, runner

_D = {}


def one(model, scheme, k, budget):
    from src import train as T
    D = _D.setdefault("d", None) or _D.update(d=T.Data()) or _D["d"]; return T.job(D, model, scheme, k, budget, C.RESULTS / "auxiliary/cv")


if __name__ == "__main__":
    b = sys.argv[1] if len(sys.argv) > 1 else "reduced"; F = [("temporal", k) for k in (5, 4, 3, 2, 1)] + [(s, k) for s in ("spatial", "standard") for k in range(1, 6)]
    J = [(m, s, k, b) for m in ("persistence_pm25", "elasticnet_pm25", "xgb_pm25") for s, k in F] + [("transformer_pm25", s, k, b) for s, k in F]; sys.exit(runner.run(one, J))
