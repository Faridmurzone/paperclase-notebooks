"""Entrena (una vez) los modelos de flow matching 2D de ep10 y los guarda en datos/ep10_flujo2d.pt.
Misma red que el DDPM 2D (_unet.MLP2D) y mismo swiss roll; solo cambia la pérdida.
    v1: 1-rectified flow, pares independientes (ruido, dato)
    v2: 2-rectified flow (reflow), pares (z, resultado de integrar v1 desde z)
Convención de flow matching: t = 0 es ruido, t = 1 es dato. El tiempo entra a la red como t·1000.
Uso: cd lab && .venv/bin/python -I preparar_ep10.py   (CPU, unos minutos)"""
import os
import sys
import time

import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "snippets"))
from _modelos_b import DATOS, euler  # noqa: E402
from _datos import rollo2d  # noqa: E402
from _unet import MLP2D  # noqa: E402

torch.manual_seed(0)
DATOS_2D = rollo2d(20000, semilla=0)          # el mismo conjunto que usó el DDPM 2D


def entrenar(par, iters=20000, lote=512):
    v = MLP2D()
    opt = torch.optim.Adam(v.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for it in range(iters):
        x0, x1 = par(lote)
        t = torch.rand(lote)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        loss = ((v(xt, t * 1000) - (x1 - x0)) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 4000 == 0 or it == iters - 1:
            print(f"  it {it:5d} loss {loss.item():.3f}", flush=True)
    return v.eval()


t0 = time.time()
print("1-rectified flow")
v1 = entrenar(lambda n: (torch.randn(n, 2), DATOS_2D[torch.randint(0, len(DATOS_2D), (n,))]))
print("pares para reflow")
z = torch.randn(20000, 2)
x1 = euler(v1, z, 200)[-1].clone()
print("2-rectified flow")


def par2(n):
    i = torch.randint(0, z.shape[0], (n,))
    return z[i], x1[i]


v2 = entrenar(par2)
torch.save({"v1": v1.state_dict(), "v2": v2.state_dict(), "z": z, "x1": x1}, os.path.join(DATOS, "ep10_flujo2d.pt"))
print(f"listo en {time.time() - t0:.0f}s")
