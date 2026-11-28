import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico, ruta_lab
from _ruido import Ruido
from _unet import cargar_modelo

# >>>
red, meta = cargar_modelo(ruta_lab("datos", "ddpm_digitos.pt"))
R = Ruido(1000)
X, _ = digitos()
torch.manual_seed(0)
x0 = X[3:4].repeat(3, 1, 1, 1)              # el mismo «3», tres veces
t = torch.tensor([100, 300, 600])
eps = torch.randn_like(x0)
xt, _ = R.q_sample(x0, t, eps)
with torch.no_grad():
    eps_hat = red(xt, t)                    # ε̂ = ε_θ(x_t, t)
ab = R.alfa_barra[t].view(-1, 1, 1, 1)
x0_hat = (xt - (1 - ab).sqrt() * eps_hat) / ab.sqrt()
for i in range(3):
    e = ((eps_hat[i] - eps[i]) ** 2).mean()
    d = ((x0_hat[i] - x0[i]) ** 2).mean()
    print(f"t = {t[i]}: error en ε {e:.3f} · en x0 {d:.3f}")
# <<<
pan = []
for i in range(3):
    pan += [x0[i, 0], xt[i, 0].clamp(-1, 1), eps[i, 0].clamp(-2, 2) / 2, eps_hat[i, 0].clamp(-2, 2) / 2, x0_hat[i, 0].clamp(-1, 1)]
guardar_fig("ep04_predecir.json", {"m": mosaico(pan, por_fila=5, fondo=-1.5), "historia": meta["historia"], "pasos": meta["pasos"], "segundos": meta["segundos"]})
