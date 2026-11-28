import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import torch
from _datos import rollo2d
from _unet import MLP2D

d = torch.load(os.path.join(AQUI, "..", "datos", "ep10_flujo2d.pt"))
v = MLP2D()
v.load_state_dict(d["v1"])
v.eval()
real = rollo2d(20000, semilla=1)


def cerca(x):
    return (torch.cdist(x, real).min(1).values < 0.1).float().mean().item()


def cubre(x):
    return (torch.cdist(real[:1000], x).min(1).values < 0.1).float().mean().item()


# >>>
@torch.no_grad()
def euler(v, x, pasos):                  # de t = 0 (ruido) a t = 1 (dato)
    dt = 1.0 / pasos
    for i in range(pasos):
        t = torch.full((len(x),), i * dt)
        x = x + dt * v(x, t * 1000)      # x ← x + Δt · v(x, t)
    return x

z = torch.randn(1000, 2, generator=torch.Generator().manual_seed(3))
for S in (1, 2, 5, 10, 20, 50):
    x = euler(v, z, S)
    print(f"{S:2d} pasos: cerca {cerca(x):4.0%} · cubre {cubre(x):4.0%}")
# <<<
