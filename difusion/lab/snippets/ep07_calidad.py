import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig
from _modelos_b import clasificador_digitos
from _muestreo_b import DEV, ddim
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_digitos.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()
res = {}

# >>>
xT = torch.randn(300, 1, 8, 8, generator=torch.Generator().manual_seed(9))
for eta in (0.0, 1.0):                       # η = 0: DDIM · η = 1: como DDPM
    fila = []
    for S in (2, 5, 10, 20, 50, 100):
        g = torch.Generator().manual_seed(1)
        x = ddim(red, R, xT.to(DEV), pasos=S, eta=eta, g=g)
        p = juez.predict_proba(x.flatten(1).numpy())
        fila.append((p.max(1) > 0.9).mean())   # % que el juez reconoce
        res[(eta, S)] = fila[-1]
    print(f"η={eta:.0f}: " + " ".join(f"{v:.2f}" for v in fila))
print("pasos: 2, 5, 10, 20, 50, 100 (llamadas a la red)")
# <<<
guardar_fig("ep07_calidad.json", {str(k): float(v) for k, v in res.items()})
