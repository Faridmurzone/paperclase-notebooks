import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig, mosaico
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos.pt"))
R = Ruido(1000, "lineal")
g = torch.Generator().manual_seed(1)
FOTOS = (900, 700, 500, 300, 100, 0)


def corr(a, b):
    a, b = a.flatten(1), b.flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).mean().item()


# >>>
x = torch.randn(4, 1, 8, 8, generator=g)            # x_1000
fotos, x0_hat = {}, {}
with torch.no_grad():
    for t in range(1000, 0, -1):
        eps = red(x, torch.full((4,), t))
        ab = R.alfa_barra[t]
        if t in FOTOS:                                # foto de x_t y de lo
            fotos[t] = x                              # que la red «ve» en x_0
            x0_hat[t] = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        media = (x - R.beta[t] / (1 - ab).sqrt() * eps) / R.alfa[t].sqrt()
        z = torch.randn(x.shape, generator=g) if t > 1 else 0
        x = media + R.beta[t].sqrt() * z
fotos[0] = x0_hat[0] = x
for t in FOTOS:
    print(f"t={t:4d}  corr(x_t, final) {corr(fotos[t], x):5.2f}"
          f"  corr(x̂0, final) {corr(x0_hat[t], x):5.2f}")
# <<<
orden = [fotos[t][i, 0].clamp(-1, 1) for i in range(4) for t in FOTOS]
orden_hat = [x0_hat[t][i, 0].clamp(-1, 1) for i in range(4) for t in FOTOS]
guardar_fig("ep06_bucle.json", {"xt": mosaico(orden, por_fila=6, fondo=-1.6), "x0": mosaico(orden_hat, por_fila=6, fondo=-1.6)})
