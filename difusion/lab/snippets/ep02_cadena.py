import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico, rollo2d
from _ruido import Ruido

# >>>
R = Ruido(1000, "lineal")            # β, α = 1 − β, ya calculados
X, _ = digitos()
torch.manual_seed(0)
x = X[3:4]                           # (1, 1, 8, 8)
fotos = {0: x}
for t in range(1, 1001):             # mil pasos, uno atrás del otro
    x = R.paso(x, torch.tensor([t]))
    fotos[t] = x
for t in (10, 100, 300, 600, 1000):
    c = torch.corrcoef(torch.stack([fotos[t].flatten(), fotos[0].flatten()]))[0, 1]
    print(f"t = {t:4d}: corr. con x0 {c:5.2f} · desvío {fotos[t].std():.2f}")
# <<<
pan = [fotos[t][0, 0].clamp(-1, 1) for t in (0, 10, 50, 100, 200, 300, 600, 1000)]
P = rollo2d(20000, semilla=0)
k, lo, hi = 24, -3.0, 3.0


def densidad(q):
    c = ((q - lo) / (hi - lo) * k).long()
    ok = ((c >= 0) & (c < k)).all(1)
    c = c[ok]
    h = torch.bincount(c[:, 0] * k + c[:, 1], minlength=k * k).float().reshape(k, k).T.flip(0)
    return (h / h.max()) ** 0.5            # raíz: para que se vean las zonas poco densas


torch.manual_seed(1)
mapas = [densidad(P)]
p = P.clone()
for t in range(1, 1001):
    p = R.paso(p, torch.full((len(p),), t))
    if t in (100, 300, 1000):
        mapas.append(densidad(p))
guardar_fig("ep02_cadena.json", {"m": mosaico(pan, por_fila=4, fondo=-1.5), "nubes": mosaico(mapas, por_fila=4, fondo=0.4)})
