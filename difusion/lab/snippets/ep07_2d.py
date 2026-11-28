import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig, rollo2d
from _modelos_b import elegir_caminos, espiral
from _muestreo_b import ddim
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_2d.pt"))
R = Ruido(1000, "lineal")
real = rollo2d(20000, semilla=1)


def cerca(x):                      # fracción de puntos a menos de 0,1 de la espiral
    return (torch.cdist(x, real).min(1).values < 0.1).float().mean().item()


def cubre(x):                      # fracción de la espiral con un punto generado a < 0,1
    return (torch.cdist(real[:1000], x).min(1).values < 0.1).float().mean().item()


# >>>
z = torch.randn(1000, 2, generator=torch.Generator().manual_seed(3))
for S in (1, 2, 5, 10, 20, 50):
    x, camino = ddim(red, R, z, pasos=S, devolver_camino=True)
    largo = (camino[1:] - camino[:-1]).norm(dim=2).sum(0)
    recta = (camino[-1] - camino[0]).norm(dim=1)
    print(f"{S:2d} pasos: cerca {cerca(x):4.0%} · cubre {cubre(x):4.0%}"
          f" · largo/recta {(largo / recta).median():.2f}")
# <<<
_, cam = ddim(red, R, z, pasos=50, devolver_camino=True)
idx = elegir_caminos(z)
guardar_fig("ep07_2d.json", {"caminos": [[[round(float(a), 3), round(float(b), 3)] for a, b in cam[:, i]] for i in idx], "espiral": espiral(),
                             "final": [[round(float(a), 2), round(float(b), 2)] for a, b in cam[-1, :120]]})
