PY ?= .venv/Scripts/python.exe

.PHONY: setup eda folds test
setup:
	uv venv --python 3.14 .venv
	uv pip install --python .venv -r requirements.txt
eda:
	$(PY) scripts/phase1.py all
folds:
	$(PY) scripts/phase2.py
test:
	$(PY) -m pytest -q tests
