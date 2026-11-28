import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, ruta_lab
from _ruido import Ruido
from _unet import cargar_modelo

# >>>
R = Ruido(1000)
X, _ = digitos()
prueba = X[1500:]                          # 297 dígitos que no vio
tramos = {"1–100": (1, 100), "101–400": (101, 400), "401–1000": (401, 1000)}
torch.manual_seed(0)
fijo = {}                                  # mismos t y ε para las tres redes
for k, (a, b) in tramos.items():
    t = torch.randint(a, b + 1, (len(prueba) * 8,))
    x0 = prueba.repeat(8, 1, 1, 1)
    fijo[k] = (*R.q_sample(x0, t), t)
print("t en:     ", "  ".join(tramos))
res = {}
for nombre in ("base", "sinskip", "sint"):
    red, meta = cargar_modelo(ruta_lab("datos", f"abl_{nombre}.pt"))
    with torch.no_grad():
        err = [((red(xt, t) - e) ** 2).mean().item() for xt, e, t in fijo.values()]
    res[nombre] = err
    print(f"{nombre:9s}", "    ".join(f"{v:.3f}" for v in err))
# <<<
guardar_fig("ep05_ablacion.json", {"res": res, "tramos": list(tramos)})
