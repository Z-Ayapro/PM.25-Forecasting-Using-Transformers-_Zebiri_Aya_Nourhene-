"""Permutation importance and local cases: python scripts/explain.py"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import explain as X, runner

if __name__ == "__main__": sys.exit(runner.run(X.one, X.jobs()))
