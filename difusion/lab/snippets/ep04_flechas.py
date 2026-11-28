import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig, rollo2d, ruta_lab
from _ruido import Ruido
from _unet import cargar_modelo

# >>>
red, _ = cargar_modelo(ruta_lab("datos", "ddpm_2d.pt"))
R = Ruido(1000)
torch.manual_seed(0)
x0 = rollo2d(2000, semilla=3)
t = torch.full((2000,), 60)
xt, eps = R.q_sample(x0, t)
with torch.no_grad():
    eps_hat = red(xt, t)
ab = R.alfa_barra[60]
x0_hat = (xt - (1 - ab).sqrt() * eps_hat) / ab.sqrt()
cos = torch.nn.functional.cosine_similarity(eps_hat, eps).mean()
print(f"√(1−ᾱ_60) = {(1 - ab).sqrt():.3f}")
print(f"coseno medio entre ε̂ y ε: {cos:.2f}")
print(f"dist. de x_t al rollo:  {torch.cdist(xt, x0).min(1).values.mean():.3f}")
print(f"dist. de x̂0 al rollo: {torch.cdist(x0_hat, x0).min(1).values.mean():.3f}")
# <<<
idx = torch.randperm(2000)[:28]
guardar_fig("ep04_flechas.json", {
    "fondo": [[round(2 * a, 2), round(2 * b - 0.3, 2)] for a, b in x0[torch.randperm(2000)[:120]].tolist()],
    "flechas": [[round(2 * float(xt[i, 0]), 2), round(2 * float(xt[i, 1]) - 0.3, 2),
                 round(2 * float(x0_hat[i, 0] - xt[i, 0]), 2), round(2 * float(x0_hat[i, 1] - xt[i, 1]), 2)] for i in idx]})
