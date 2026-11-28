import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, ruta_lab
from _ruido import Ruido
from _unet import cargar_modelo

# >>>
red, _ = cargar_modelo(ruta_lab("datos", "ddpm_digitos.pt"))
R = Ruido(1000)
X, _ = digitos()
torch.manual_seed(0)
x0 = X[torch.randint(0, len(X), (256,))]
res = {}
for t in (10, 50, 100, 300, 600, 900):
    tt = torch.full((256,), t)
    xt, eps = R.q_sample(x0, tt)
    with torch.no_grad():
        e = ((red(xt, tt) - eps) ** 2).mean()
    res[t] = e
    snr = R.alfa_barra[t] / (1 - R.alfa_barra[t])
    print(f"t = {t:3d}: error en ε {e:.3f} · en x0 {e / snr:.3f}")
# <<<
torch.manual_seed(1)
ce, cx = [], []
for t in list(range(5, 100, 10)) + list(range(100, 1001, 50)):
    tt = torch.full((256,), t)
    xt, eps = R.q_sample(x0, tt)
    with torch.no_grad():
        e = float(((red(xt, tt) - eps) ** 2).mean())
    snr = float(R.alfa_barra[t] / (1 - R.alfa_barra[t]))
    ce.append([t, round(e, 4)])
    if t <= 900:                          # después, SNR ≈ 0 y el cociente se dispara
        cx.append([t, round(e / snr, 4)])
guardar_fig("ep04_por_t.json", {"eps": ce, "x0": cx})
