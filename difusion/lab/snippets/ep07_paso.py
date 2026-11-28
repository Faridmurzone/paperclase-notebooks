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
def salto_ddim(x, t, s):                  # de x_t a x_s, con s < t
    ab, ab_s = R.alfa_barra[t], R.alfa_barra[s]
    eps = red(x, torch.full((len(x),), t))                 # ε̂
    x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()          # x̂_0
    return ab_s.sqrt() * x0 + (1 - ab_s).sqrt() * eps      # sin azar

x = torch.randn(4, 1, 8, 8, generator=g)
y = salto_ddim(x, 1000, 900)              # un salto de cien pasos
print(f"√ᾱ_900 = {R.alfa_barra[900].sqrt():.4f}  √(1−ᾱ_900) = "
      f"{(1 - R.alfa_barra[900]).sqrt():.4f}")
print(f"desvío x_1000 {x.std():.3f} → x_900 {y.std():.3f}")
print("¿determinista?", torch.equal(y, salto_ddim(x, 1000, 900)))
# <<<
