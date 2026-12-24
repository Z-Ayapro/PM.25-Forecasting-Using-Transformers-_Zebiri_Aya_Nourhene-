PY ?= .venv/Scripts/python.exe

.PHONY: setup eda test
setup:
	uv venv --python 3.14 .venv
	uv pip install --python .venv -r requirements.txt
eda:
	$(PY) scripts/phase1.py all
test:
	$(PY) -m pytest -q tests
