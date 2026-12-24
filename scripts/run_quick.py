"""PRELIMINARY nested cross-validation (5 trials per search, at most 15 epochs) for the Milestone 2 hand-in. Kept apart from the main run."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import config as C, runner

_D = {}


def one(m, s, k):
    from src import train as T
    if "d" not in _D: _D["d"] = T.Data(14)
    return T.job(_D["d"], m, s, k, "quick", C.AUX / "preliminary")


if __name__ == "__main__":
    base = ["persistence_pm25", "elasticnet_pm25", "xgb_pm25"]; J = [("transformer_pm25", "temporal", k) for k in (5, 4)] + [(m, "temporal", k) for m in base for k in range(1, 6)] + [("transformer_pm25", "temporal", k) for k in (3, 2, 1)] + [(m, s, k) for s in ("spatial", "standard") for m in base for k in range(1, 6)]
    sys.exit(runner.run(one, J))
