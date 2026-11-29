"""ep06 — curvas para las figuras: reconstrucción HiPPO-LegS (N = 8 y 32) y kernels de S4D. Segundos.
Guarda lab/datos/ep06_curvas.json. Uso: .venv/bin/python -I preparar_ep06.py"""
import json
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
import torch  # noqa: E402
from numpy.polynomial import legendre  # noqa: E402

from _ssm import a_s4d, hippo_legs, zoh  # noqa: E402

torch.set_default_dtype(torch.float64)
T = 1000
s = torch.arange(T) / T
f = torch.sin(2 * math.pi * 3 * s) + 0.5 * torch.sin(2 * math.pi * 7 * s + 1)   # la misma señal que ep06_hippo


def legs(N):
    A, B = hippo_legs(N)
    I, c = torch.eye(N), torch.zeros(N)
    for k in range(1, T + 1):
        c = torch.linalg.solve(I - A / (2 * k), (I + A / (2 * k)) @ c + B * f[k - 1] / k)
    x = (torch.arange(T) + 0.5) / T * 2 - 1
    return c, torch.tensor(legendre.legval(x.numpy(), (c * torch.sqrt(2 * torch.arange(N) + 1.0)).numpy()))


idx = list(range(0, T, 20)) + [T - 1]
out = dict(senal=[[i / T, round(f[i].item(), 4)] for i in idx])
for N in (6, 8, 32):
    c, g = legs(N)
    out[f"rec{N}"] = [[i / T, round(g[i].item(), 4)] for i in idx]
    out[f"c{N}"] = [round(v, 4) for v in c.tolist()]
A8, _ = hippo_legs(6)
out["hippo6"] = A8.tolist()
# kernels de un canal S4D-Lin (8 modos, C = 1) con dos Δ, y de un estado real con a = −1
m, L = 8, 200
for dt in (0.01, 0.05):
    A = a_s4d(m, "lin").to(torch.cdouble)
    Ab, Bb = zoh(A, dt, 1.0)
    K = 2 * (Bb[:, None] * Ab[:, None] ** torch.arange(L)).sum(0).real
    out[f"kernel_dt{dt}"] = [[l, round(K[l].item(), 5)] for l in range(L)]
json.dump(out, open(os.path.join(AQUI, "datos", "ep06_curvas.json"), "w"))
print("ok", {k: len(v) for k, v in out.items()})
