"""Runs independent jobs on several single-thread processes. The PC is kept awake only while the program runs (Windows)."""
import os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool


def quiet():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)      # below normal: the PC stays usable
    import warnings; warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(1)


def run(function, jobs, workers=5):
    if sys.platform == "win32":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)      # system and screen: on battery Windows sleeps when the screen goes off
    t = time.time(); bad = 0
    with ProcessPoolExecutor(workers, initializer=quiet) as pool:
        F = {pool.submit(function, *j): j for j in jobs}
        for i, f in enumerate(as_completed(F), 1):
            try: r = f.result()
            except BrokenProcessPool: print("A WORKER WAS KILLED: run the same command again, finished jobs are kept", flush=True); return 1
            except Exception: r = f"FAILED {F[f]}\n{traceback.format_exc()}"; bad += 1
            print(f"[{i}/{len(jobs)} {(time.time() - t) / 60:.0f} min] {r}", flush=True)
    print("DONE, failed:", bad, flush=True); return bad
