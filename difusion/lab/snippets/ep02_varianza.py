import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig
from _ruido import betas_lineales

# >>>
beta = betas_lineales(1000).float()          # β_1 … β_1000
X, _ = digitos()
x0 = X.flatten(1)[:500]                      # 500 dígitos de 64
torch.manual_seed(0)
con, sin = x0.clone(), x0.clone()
for t in range(1, 1001):
    con = (1 - beta[t]).sqrt() * con + beta[t].sqrt() * torch.randn_like(con)
    sin = sin + beta[t].sqrt() * torch.randn_like(sin)
corr = lambda a: torch.corrcoef(torch.stack([a.flatten(), x0.flatten()]))[0, 1]
print(f"desvío al principio: {x0.std():.2f}")
print(f"con √(1−β): desvío {con.std():.2f} · corr {corr(con):.2f}")
print(f"sin achicar: desvío {sin.std():.2f} · corr {corr(sin):.2f}")
print(f"√(Var(x0) + Σβ) = {(x0.var() + beta.sum()).sqrt():.2f}")
# <<<
torch.manual_seed(0)
con, sin = x0.clone(), x0.clone()
sc, ss = [[0, round(float(x0.std()), 3)]], [[0, round(float(x0.std()), 3)]]
for t in range(1, 1001):
    con = (1 - beta[t]).sqrt() * con + beta[t].sqrt() * torch.randn_like(con)
    sin = sin + beta[t].sqrt() * torch.randn_like(sin)
    if t % 25 == 0:
        sc.append([t, round(float(con.std()), 3)])
        ss.append([t, round(float(sin.std()), 3)])
guardar_fig("ep02_varianza.json", {"con": sc, "sin": ss})
