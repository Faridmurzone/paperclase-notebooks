import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico, rollo2d, ruta_lab
from _ruido import Ruido
from _unet import cargar_modelo

# >>>
red, meta = cargar_modelo(ruta_lab("datos", "ddpm_2d.pt"))
R = Ruido(1000)
torch.manual_seed(0)
x = torch.randn(2000, 2)                # ruido puro: N(0, I)
with torch.no_grad():
    for t in range(1000, 0, -1):        # mil pasitos de denoising
        tt = torch.full((2000,), t)
        eps = red(x, tt)                # la red adivina el ruido
        x = (x - R.beta[t] / (1 - R.alfa_barra[t]).sqrt() * eps) / R.alfa[t].sqrt()
        if t > 1:
            x = x + R.beta[t].sqrt() * torch.randn_like(x)
real = rollo2d(2000, semilla=5)
d = lambda A, B: torch.cdist(A, B).min(1).values.mean()
print(f"media generada: {x.mean(0).numpy().round(2)}")
print(f"media real:     {real.mean(0).numpy().round(2)}")
print(f"dist. al rollo, generados: {d(x, real):.3f}")
print(f"dist. al rollo, ruido:     {d(torch.randn(2000, 2), real):.3f}")
# <<<
g = torch.Generator().manual_seed(1)
idx = torch.randperm(2000, generator=g)[:90]
X, _ = digitos()
torch.manual_seed(3)
x0 = X[3:4]
pan = [x0[0, 0]] + [R.q_sample(x0, torch.tensor([t]))[0][0, 0].clamp(-1, 1) for t in (50, 150, 300, 600, 1000)]
guardar_fig("ep01_vistazo.json", {"puntos": [[round(2 * a, 2), round(2 * b - 0.3, 2)] for a, b in x[idx].tolist()],
                                  "forward": mosaico(pan, por_fila=3, fondo=-1.5)})
