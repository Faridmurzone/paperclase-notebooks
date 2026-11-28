import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig

# >>>
def emb_tiempo(t, dim=32):
    k = dim // 2
    w = torch.exp(-math.log(10000) * torch.arange(k) / (k - 1))
    a = t.float()[:, None] * w[None, :]         # (B, k): t · w_i
    return torch.cat([a.sin(), a.cos()], dim=1)  # (B, 2k)

t = torch.tensor([100, 101, 500])
e = emb_tiempo(t)
print("forma:", tuple(e.shape), "· norma:", round(float(e[0].norm()), 2))
print("w_0, w_1, w_15:", [round(float(v), 4) for v in
      torch.exp(-math.log(10000) * torch.tensor([0., 1, 15]) / 15)])
cs = torch.nn.functional.cosine_similarity
print(f"coseno t=100 vs 101: {cs(e[0], e[1], dim=0):.2f}")
print(f"coseno t=100 vs 500: {cs(e[0], e[2], dim=0):.2f}")
# <<<
ts = torch.tensor([1, 50, 100, 200, 400, 600, 800, 1000])
E = emb_tiempo(ts)
guardar_fig("ep05_tiempo.json", {"filas": [f"t={int(v)}" for v in ts], "m": [[round(float(x), 2) for x in fila] for fila in E]})
