import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from _modelos_b import elegir_caminos, espiral
from _datos import guardar_fig, rollo2d
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_2d.pt"))
R = Ruido(1000, "lineal")
g = torch.Generator().manual_seed(3)
real = rollo2d(20000, semilla=1)

# >>>
x = torch.randn(500, 2, generator=g)                 # 500 puntos de ruido
camino = [x]
with torch.no_grad():
    for t in range(1000, 0, -1):
        eps = red(x, torch.full((500,), t))
        ab, b = R.alfa_barra[t], R.beta[t]
        x = (x - b / (1 - ab).sqrt() * eps) / R.alfa[t].sqrt()
        if t > 1:
            x = x + b.sqrt() * torch.randn(x.shape, generator=g)
        camino.append(x)
camino = torch.stack(camino)                          # (1001, 500, 2)
largo = (camino[1:] - camino[:-1]).norm(dim=2).sum(0)
recta = (camino[-1] - camino[0]).norm(dim=1)
dist = torch.cdist(camino[-1], real).min(1).values
print(f"distancia media a la espiral: {dist.mean():.3f}")
print(f"largo del camino / línea recta: {(largo / recta).median():.1f}")
# <<<
sub = camino[::25]
idx = elegir_caminos(camino[0])
guardar_fig("ep06_2d.json", {"caminos": [[[round(float(a), 3), round(float(b), 3)] for a, b in sub[:, i]] for i in idx], "espiral": espiral(),
                             "inicio": [[round(float(a), 2), round(float(b), 2)] for a, b in camino[0, :120]],
                             "final": [[round(float(a), 2), round(float(b), 2)] for a, b in camino[-1, :120]]})
