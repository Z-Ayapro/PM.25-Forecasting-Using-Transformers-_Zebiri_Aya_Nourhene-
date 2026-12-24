"""Phase 5: python scripts/run_phase5.py final | sensitivity | rest"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import phase5 as F, runner

if __name__ == "__main__":
    w = sys.argv[1]; J = [("final", m, "reduced") for m in reversed(F.ABLATED)] + F.other_jobs() if w == "final" else F.sensitivity_jobs() if w == "sensitivity" else F.other_jobs(); print(w, len(J), "jobs", flush=True); sys.exit(runner.run(F.one, J))
