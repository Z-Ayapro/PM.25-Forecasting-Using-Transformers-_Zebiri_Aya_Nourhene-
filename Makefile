PY ?= .venv/Scripts/python.exe

.PHONY: setup eda folds test train robustness test-final report smoke ablation explain stats validate extras all
setup:
	uv venv --python 3.14 .venv
	uv pip install --python .venv -r requirements.txt
eda:
	$(PY) scripts/phase1.py all
folds:
	$(PY) scripts/phase2.py
test:
	$(PY) -m pytest -q tests
train:
	$(PY) scripts/window.py
	$(PY) scripts/run_cv.py reduced
robustness:
	$(PY) scripts/run_phase5.py final
	$(PY) scripts/run_phase5.py sensitivity
test-final:
	$(PY) scripts/final_test.py run
smoke:
	$(PY) scripts/phase3.py smoke
ablation: robustness
explain:
	$(PY) scripts/explain.py
extras:
	$(PY) scripts/extras.py
stats:
	$(PY) -m src.stats
	$(PY) -m src.errors
report:
	$(PY) -m src.report_milestone
	$(PY) -m src.report_final
	$(PY) -m src.report_by_milestone
	$(PY) -m src.slides
validate:
	$(PY) -m src.validate_outputs
all: eda folds train robustness explain extras stats report validate
