import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import a_lista, guardar_fig, rollo2d

# >>>
X = rollo2d(2000, semilla=0)
k = 20                                   # 20 × 20 celdas
lo, hi = -1.3, 1.6
celda = ((X - lo) / (hi - lo) * k).long().clamp(0, k - 1)
id_ = celda[:, 0] * k + celda[:, 1]      # (fila, col) → un entero
p = torch.bincount(id_, minlength=k * k).float() / len(X)
print("celdas:", k * k, "· con puntos:", int((p > 0).sum()))
print(f"p de la celda más llena: {p.max():.3f} · suma: {p.sum():.0f}")
# muestrear: elegir celda según p, y un punto al azar adentro
torch.manual_seed(0)
c = torch.multinomial(p, 5, replacement=True)
nuevo = lo + (torch.stack([c // k, c % k], 1) + torch.rand(5, 2)) * (hi - lo) / k
print("nuevos:", [[round(v, 2) for v in q] for q in nuevo[:3].tolist()])
# <<<
guardar_fig("ep01_histograma.json", {"p": a_lista(p.reshape(k, k).T.flip(0) * 100, 2)})
