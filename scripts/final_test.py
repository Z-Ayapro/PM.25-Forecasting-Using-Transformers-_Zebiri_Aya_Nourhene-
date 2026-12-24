"""python scripts/final_test.py freeze | run"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.runner import quiet; quiet()
from src import final_test as X

print(X.freeze() if sys.argv[1] == "freeze" else X.run())
