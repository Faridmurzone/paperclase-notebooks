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

red, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_digitos_clase.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()

# >>>
y = torch.arange(10).repeat_interleave(4).to(DEV)   # 0,0,0,0,1,1,1,1,…
w = 2.0
def eps(x, t):
    return (1 + w) * red(x, t, y) - w * red(x, t)
xT = torch.randn(40, 1, 8, 8, generator=torch.Generator().manual_seed(2))
x = ddim(eps, R, xT.to(DEV), pasos=50)
pedido = y.cpu().numpy()
sale = juez.predict(x.clamp(-1, 1).flatten(1).numpy())
print("pedido:", "".join(map(str, pedido)))
print("sale  :", "".join(map(str, sale)))
print(f"aciertos: {(sale == pedido).sum()} de 40")
# <<<
guardar_fig("ep08_diez.json", {"m": mosaico([x[c * 4 + k, 0].clamp(-1, 1) for k in range(2) for c in range(10)], por_fila=10, fondo=-1.6)})
