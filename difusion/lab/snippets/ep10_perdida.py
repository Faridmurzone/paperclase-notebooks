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
datos = rollo2d(20000, semilla=0)
g = torch.Generator().manual_seed(0)

# >>>
def perdida_fm(v, x1):                         # x1: un batch de datos
    x0 = torch.randn(x1.shape, generator=g)    # x0: ruido, t = 0
    t = torch.rand(len(x1), generator=g)       # t ~ U(0, 1)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1   # punto de la recta
    objetivo = x1 - x0                         # velocidad de la recta
    pred = v(xt, t * 1000)                     # la red, como en DDPM
    return ((pred - objetivo) ** 2).sum(1).mean()

x1 = datos[torch.randint(0, len(datos), (4096,), generator=g)]
with torch.no_grad():
    print(f"pérdida con la red entrenada: {perdida_fm(v, x1):.3f}")
    print(f"pérdida si la red dijera 0:   "
          f"{perdida_fm(lambda x, t: torch.zeros_like(x), x1):.3f}")
# <<<
