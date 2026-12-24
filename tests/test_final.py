"""The final test code is checked on development folds only; the test period is never read here."""
import json
import pytest, torch
from src import config as C, final_test as X, train as T

torch.set_num_threads(1)
FAKE = dict(window=14, seeds=[42], models=dict(persistence_pm25=dict(hyperparameters={}, epoch=0), elasticnet_pm25=dict(hyperparameters=dict(alpha=.01, l1_ratio=.5), epoch=0), xgb_pm25=dict(hyperparameters=dict(n_estimators=100, learning_rate=.1, max_depth=3, subsample=.7), epoch=0), transformer_pm25=dict(hyperparameters=dict(d_model=32, num_heads=2, num_layers=1, dropout=0.0, learning_rate=1e-3), epoch=1)))


def test_same_samples_for_all_models():
    D = T.Data(smoke=True); tr, te = D.fold("temporal", 1); P, I = X.predict_all(D, tr, te, FAKE); R = X.summarise(P); assert len(I) == 4 and (P.groupby("model_id").sample_id.apply(list).apply(tuple).nunique() == 1) and set(R[R.part == "all"].n) == {len(te)} and P.target_date.max().strftime("%Y-%m-%d") < C.TEST_START


def test_lock_refuses_second_run(tmp_path, monkeypatch):
    f = tmp_path / "frozen.json"; monkeypatch.setattr(X, "FROZEN", f); monkeypatch.setattr(X, "LOCK", tmp_path / "lock.json")
    with pytest.raises(SystemExit, match="freeze"): X.run()
    f.write_text(json.dumps(FAKE)); (tmp_path / "lock.json").write_text("{}")
    with pytest.raises(SystemExit, match="REFUSED"): X.run()
