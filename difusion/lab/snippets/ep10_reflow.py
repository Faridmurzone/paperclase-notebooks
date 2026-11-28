import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig, rollo2d
from _modelos_b import elegir_caminos, espiral, euler
from _unet import MLP2D

d = torch.load(os.path.join(AQUI, "..", "datos", "ep10_flujo2d.pt"))
v1, v2 = MLP2D(), MLP2D()
v1.load_state_dict(d["v1"]); v2.load_state_dict(d["v2"])
v1.eval(); v2.eval()
real = rollo2d(20000, semilla=1)


def cerca(x):
    return (torch.cdist(x, real).min(1).values < 0.1).float().mean().item()


def cubre(x):
    return (torch.cdist(real[:1000], x).min(1).values < 0.1).float().mean().item()


def rectitud(camino):                 # S = promedio de ‖(x_1 − x_0) − v‖², 0 = recta
    vel = (camino[1:] - camino[:-1]) * (len(camino) - 1)
    return ((camino[-1] - camino[0]) - vel).pow(2).sum(-1).mean().item()


# >>>
# reflow: pares (z, lo que v1 hace con z), ya no al azar
z, x1 = d["z"], d["x1"]                  # 20.000 pares, integrados con v1
print(f"pares: {len(z)} (z, x1) en vez de (ruido, dato) al azar")
t = torch.rand(4096, 1, generator=torch.Generator().manual_seed(0))
xt = (1 - t) * z[:4096] + t * x1[:4096]
with torch.no_grad():
    perd = ((v2(xt, t[:, 0] * 1000) - (x1[:4096] - z[:4096])) ** 2).sum(1).mean()
print(f"pérdida de v2 sobre sus pares: {perd:.4f}")
zp = torch.randn(1000, 2, generator=torch.Generator().manual_seed(3))
for nombre, v in (("v1", v1), ("v2", v2)):
    print(f"{nombre}: rectitud {rectitud(euler(v, zp, 100)):.3f}")
    for pasos in (1, 2):
        x = euler(v, zp, pasos)[-1]
        print(f"   {pasos} paso(s): cerca {cerca(x):4.0%} · cubre {cubre(x):4.0%}")
# <<<
caminos = {"espiral": espiral()}
idx = elegir_caminos(zp, k=8)
for nombre, v in (("v1", v1), ("v2", v2)):
    cam = euler(v, zp[idx], 100)[::5]
    caminos[nombre] = [[[round(float(a), 3), round(float(b), 3)] for a, b in cam[:, i]] for i in range(8)]
    caminos[nombre + "_fin"] = [[round(float(a), 2), round(float(b), 2)] for a, b in euler(v, zp[:150], 1)[-1]]
guardar_fig("ep10_reflow.json", caminos)
