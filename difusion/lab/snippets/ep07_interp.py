import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig, mosaico
from _modelos_b import clasificador_digitos
from _muestreo_b import DEV, ddim
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_digitos.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()

# >>>
g = torch.Generator().manual_seed(11)
a, b = torch.randn(2, 1, 8, 8, generator=g)          # dos x_T distintos
ang = torch.arccos((a * b).sum() / (a.norm() * b.norm()))
def slerp(u):                                        # recorre el arco a → b
    return (torch.sin((1 - u) * ang) * a + torch.sin(u * ang) * b) / torch.sin(ang)
us = torch.linspace(0, 1, 8)
xT = torch.stack([slerp(u) for u in us])
x = ddim(red, R, xT.to(DEV), pasos=50)               # determinista
print("u     :", " ".join(f"{u:.2f}" for u in us))
print("dígito:", "    ".join(str(c) for c in juez.predict(x.flatten(1).numpy())))
# <<<
guardar_fig("ep07_interp.json", {"m": mosaico([i[0].clamp(-1, 1) for i in x], por_fila=8, fondo=-1.6)})
