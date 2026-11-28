import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico
from _ruido import Ruido

# >>>
R = Ruido(1000)
X, _ = digitos()
x0 = X[3:4].repeat(5000, 1, 1, 1)        # el mismo «3», 5000 copias
torch.manual_seed(0)
x = x0
for t in range(1, 301):                  # 300 pasos, uno por uno
    x = R.paso(x, torch.full((5000,), t))
y, _ = R.q_sample(x0, torch.full((5000,), 300))   # un salto
print(f"diferencia de medias, máx.: {(x.mean(0) - y.mean(0)).abs().max():.3f}")
print(f"diferencia de desvíos, máx.: {(x.std(0) - y.std(0)).abs().max():.3f}")
print(f"desvío por píxel: {x.std(0).mean():.3f} vs {y.std(0).mean():.3f}")
print("llamadas a randn: 300 vs 1")
# <<<
torch.manual_seed(2)
xs, ys = [], []
xi = X[3:4]
for t in range(1, 601):
    xi = R.paso(xi, torch.tensor([t]))
    if t in (50, 150, 300, 600):
        xs.append(xi[0, 0].clamp(-1, 1))
        ys.append(R.q_sample(X[3:4], torch.tensor([t]))[0][0, 0].clamp(-1, 1))
guardar_fig("ep03_comparar.json", {"m": mosaico(xs + ys, por_fila=4, fondo=-1.5)})
