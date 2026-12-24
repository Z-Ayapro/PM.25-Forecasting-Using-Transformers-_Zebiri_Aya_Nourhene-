"""Phase 5 code on a few stations with a tiny budget (results go to a temporary folder)."""
import json
import numpy as np, pandas as pd, pytest, torch
from src import phase5 as F, splits as S, train as T

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def D():
    d = T.Data(smoke=True); k = d.keep; d.d = d.d.iloc[k].reset_index(drop=True); d.X, d.mask, d.y, d.cal = d.X[k], d.mask[k], d.y[k], d.cal[k]; return d


def test_final_search_sensitivity_and_size(D, tmp_path, monkeypatch):
    monkeypatch.setattr(F, "OUT", tmp_path); monkeypatch.setattr(F, "CV", tmp_path / "cv"); monkeypatch.setitem(T.CFG["budgets"], "reduced", {"trials": 2, "epochs": 1}); u = np.sort(D.d.target_date.unique()); c = u[-200]; fold = (np.where(D.d.target_date < c)[0], np.where(D.d.target_date > c)[0]); monkeypatch.setattr(D, "fold", lambda s, k: fold, raising=False)
    for m in F.ABLATED: F.final_search(D, m, "reduced")
    J = json.loads((tmp_path / "final/xgb_pm25.json").read_text()); assert len(J["top"]) == 2 and J["top"][0]["inner_rmse"] <= J["top"][1]["inner_rmse"]
    jobs = F.sensitivity_jobs(); assert {j[2] for j in jobs} >= {"seed_0", "seed_1", "seed_2"}; hp = dict(d_model=32, num_heads=2, num_layers=1, dropout=0.0, learning_rate=1e-3); F.sensitivity(D, 1, "seed_0", None, hp, 42); assert (tmp_path / "sensitivity/1__seed_0__none__42.json").exists()
    monkeypatch.setattr(T, "SEEDS", [42])
    (tmp_path / "cv/runs").mkdir(parents=True)
    for m, h in (("xgb_pm25", dict(n_estimators=100, learning_rate=.1, max_depth=3, subsample=.7)), ("elasticnet_pm25", dict(alpha=.01, l1_ratio=.5))): (tmp_path / f"cv/runs/{m}__temporal__5__full.json").write_text(json.dumps(dict(hyperparameters=h, epoch=0))); [F.training_size(D, m, s) for s in (.1, 1.0)]
    a, b = (json.loads((tmp_path / f"size/xgb_pm25__{k}.json").read_text()) for k in (10, 100)); assert a["n_train"] < b["n_train"] and a["n_validation"] == b["n_validation"] and a["train_from"] > b["train_from"]
