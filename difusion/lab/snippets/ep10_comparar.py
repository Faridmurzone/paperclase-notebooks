import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig, rollo2d
from _modelos_b import euler
from _muestreo_b import ddim
from _ruido import Ruido
from _unet import cargar_modelo, MLP2D

red_ddpm, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_2d.pt"))
d = torch.load(os.path.join(AQUI, "..", "datos", "ep10_flujo2d.pt"))
v1 = MLP2D()
v1.load_state_dict(d["v1"])
v1.eval()
R = Ruido(1000, "lineal")
real = rollo2d(20000, semilla=1)


def cubre(x):
    return (torch.cdist(real[:1000], x).min(1).values < 0.1).float().mean().item()


res = {}
# >>>
z = torch.randn(1000, 2, generator=torch.Generator().manual_seed(3))
print("pasos   DDIM (red de ε)   flow matching (red de v)")
for S in (2, 5, 10, 20):
    a = cubre(ddim(red_ddpm, R, z, pasos=S))    # misma MLP2D, otra pérdida
    b = cubre(euler(v1, z, S)[-1])
    res[S] = (a, b)
    print(f"{S:5d}   cubre {a:4.0%}        cubre {b:4.0%}")
# <<<
guardar_fig("ep10_comparar.json", {str(k): v for k, v in res.items()})
