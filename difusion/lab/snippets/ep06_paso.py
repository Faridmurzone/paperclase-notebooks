import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos.pt"))
R = Ruido(1000, "lineal")
g = torch.Generator().manual_seed(0)

# >>>
@torch.no_grad()
def paso_atras(x, t):
    eps = red(x, torch.full((len(x),), t))          # ε̂: la red adivina
    a, ab, b = R.alfa[t], R.alfa_barra[t], R.beta[t]
    media = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
    if t == 1:
        return media                                  # último paso: sin ruido
    z = torch.randn(x.shape, generator=g)
    return media + b.sqrt() * z                       # σ_t = √β_t

x = torch.randn(4, 1, 8, 8, generator=g)             # x_T: ruido puro
y = paso_atras(x, 1000)
print("forma", tuple(y.shape))
print(f"desvío de x_1000 {x.std():.3f} → x_999 {y.std():.3f}")
print(f"cuánto se movió cada píxel: {(y - x).abs().mean():.3f}")
# <<<
