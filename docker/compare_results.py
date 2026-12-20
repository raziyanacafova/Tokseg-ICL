"""Compare freshly recomputed result tables with the published ones in results/.

Usage: python docker/compare_results.py <recomputed_dir> <published_dir>
Exits with an error if any numeric value differs by more than the tolerance.
"""
import os
import sys

import numpy as np
import pandas as pd

RTOL, ATOL = 1e-3, 1e-6  # allows only floating-point noise between library versions
FILES = ["main/behavioral_summary.csv", "main/h1_dose_response.csv", "main/h2_c1_vs_cl.csv",
         "main/tv_injection_at_best_layer.csv", "main/h3_cosine_tests.csv", "main/tv_cosine_by_layer.csv",
         "ablation_nospace/behavioral_summary.csv"]

new_dir, ref_dir = sys.argv[1], sys.argv[2]
bad = 0
for f in FILES:
    a, b = os.path.join(new_dir, f), os.path.join(ref_dir, f)
    if not os.path.exists(b):
        print(f"  skip  {f} (not in published results)")
        continue
    x, y = pd.read_csv(a), pd.read_csv(b)
    if x.shape != y.shape:
        print(f"  FAIL  {f}: shape {x.shape} vs {y.shape}")
        bad += 1
        continue
    num = [c for c in y.columns if pd.api.types.is_numeric_dtype(y[c])]
    xa, ya = x[num].to_numpy(float), y[num].to_numpy(float)
    close = np.isclose(xa, ya, rtol=RTOL, atol=ATOL, equal_nan=True).all() if num else True
    diff = float(np.nanmax(np.abs(xa - ya))) if num and np.isfinite(xa - ya).any() else 0.0
    other = [c for c in y.columns if c not in num]
    same_text = x[other].astype(str).equals(y[other].astype(str))
    ok = bool(close) and same_text
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {f}: {len(y)} rows, max numeric difference {diff:.2e}")
if bad:
    sys.exit(f"{bad} file(s) differ from the published results")
print("All recomputed numbers match the published results.")
