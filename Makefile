PY ?= .venv/Scripts/python.exe

.PHONY: setup eda folds test train robustness test-final report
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
report:
	$(PY) -m src.report_milestone
