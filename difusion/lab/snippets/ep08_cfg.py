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
xT = torch.randn(64, 1, 8, 8, generator=torch.Generator().manual_seed(4)).to(DEV)
grilla = {}

# >>>
def con_guidance(w, clase):
    def eps(x, t):
        y = torch.full((len(x),), clase, device=x.device)
        e_c, e_u = red(x, t, y), red(x, t)       # dos pasadas por la red
        return (1 + w) * e_c - w * e_u          # CFG
    return eps

for w in (0, 1, 3, 7):
    x = ddim(con_guidance(w, clase=3), R, xT, pasos=50)
    p = juez.predict_proba(x.clamp(-1, 1).flatten(1).numpy())
    xc = x.clamp(-1, 1).flatten(1)
    div = torch.cdist(xc, xc).sum() / (64 * 63)
    fuera = (x.abs() > 1.05).float().mean()
    print(f"w={w}: treses {(p.argmax(1) == 3).mean():4.0%} · conf. "
          f"{p[:, 3].mean():.2f} · variedad {div:.2f} · fuera {fuera:.0%}")
    grilla[w] = x
# <<<
guardar_fig("ep08_cfg.json", {"m": mosaico([grilla[w][i, 0].clamp(-1, 1) for w in (0, 1, 3, 7) for i in range(8)], por_fila=8, fondo=-1.6)})
