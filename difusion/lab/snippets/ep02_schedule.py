import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig
from _ruido import betas_lineales

# >>>
T = 1000
beta = betas_lineales(T, b1=1e-4, bT=0.02)   # largo T + 1
print("largo:", len(beta), "· beta[0] =", float(beta[0]))
for t in (1, 2, 500, 1000):
    print(f"β_{t} = {beta[t]:.6f}")
print(f"paso entre β: {beta[2] - beta[1]:.2e}")
print(f"Σ β = {beta.sum():.2f}")
# <<<
guardar_fig("ep02_schedule.json", {"beta": [[t, round(1000 * float(beta[t]), 3)] for t in range(0, 1001, 20)]})
