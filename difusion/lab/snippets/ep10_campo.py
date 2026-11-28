import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import torch
from _datos import guardar_fig, rollo2d
from _unet import MLP2D

d = torch.load(os.path.join(AQUI, "..", "datos", "ep10_flujo2d.pt"))
v = MLP2D()
v.load_state_dict(d["v1"])
v.eval()

# >>>
media = rollo2d(20000, semilla=0).mean(0)       # E[x1]: el promedio de los datos
x = torch.tensor([[0.0, 0.0], [2.0, 1.0], [-1.5, -2.0]])
with torch.no_grad():
    v0 = v(x, torch.zeros(3))                   # t = 0: x_t es puro ruido
print("media de los datos:", [round(c, 2) for c in media.tolist()])
for p, q in zip(x, v0):
    print(f"x={p.tolist()}  v(x,0)={[round(c, 2) for c in q.tolist()]}"
          f"  E[x1]−x={[round(c, 2) for c in (media - p).tolist()]}")
# <<<
g = torch.linspace(-2.2, 2.2, 7)
P = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
with torch.no_grad():
    V = {k: v(P, torch.full((len(P),), k * 1000.0)) for k in (0.0, 0.8)}
guardar_fig("ep10_campo.json", {str(k): [[round(float(a), 2), round(float(b), 2), round(float(c), 2), round(float(e), 2)] for (a, b), (c, e) in zip(P, V[k])] for k in V})
