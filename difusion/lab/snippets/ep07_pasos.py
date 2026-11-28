import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import torch
from _datos import guardar_fig, mosaico
from _modelos_b import clasificador_digitos
from _muestreo_b import DEV, ddim, ddpm
from _ruido import Ruido
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(AQUI, "..", "datos", "ddpm_digitos.pt"), DEV)
R = Ruido(1000, "lineal")
juez = clasificador_digitos()

# >>>
g = torch.Generator().manual_seed(5)
xT = torch.randn(16, 1, 8, 8, generator=g).to(DEV)      # el MISMO ruido
fin = {S: ddim(red, R, xT, pasos=S) for S in (10, 50, 1000)}
fin["DDPM"] = ddpm(red, R, xT, g)                        # mismo x_T, con azar
ref = fin[1000]
clase_ref = juez.predict(ref.flatten(1).numpy())
for k, x in fin.items():
    dif = (x - ref).flatten(1).norm(dim=1).mean()
    igual = (juez.predict(x.flatten(1).numpy()) == clase_ref).mean()
    print(f"{str(k):>5}: distancia a DDIM-1000 {dif:4.2f}"
          f" · mismo dígito {igual:.0%}")
# <<<
filas = [fin[k][:8, 0].clamp(-1, 1) for k in (10, 50, 1000, "DDPM")]
guardar_fig("ep07_pasos.json", {"m": mosaico([i for f in filas for i in f], por_fila=8, fondo=-1.6)})
