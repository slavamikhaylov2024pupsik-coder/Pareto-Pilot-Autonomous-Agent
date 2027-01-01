import os, subprocess, torch
print("=== BRAIN BOOT SNAPSHOT ===")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "| CUDA:", torch.cuda.is_available())
solvers=[f for f in ("v7_tabular.py","v3_cv.py","v2_rag.py","auto_solve.py","snap.py") if os.path.exists(f)]
print("SOLVERS_READY:", ", ".join(solvers))
if os.path.exists("BENCH_RESULTS.txt"): print(open("BENCH_RESULTS.txt",encoding="utf-8").read().strip())
