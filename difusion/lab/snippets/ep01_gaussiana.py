import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico

# >>>
X, _ = digitos()
V = X.flatten(1)[:1500]                 # 1500 vectores de 64
mu = V.mean(0)                          # (64,)
S = torch.cov(V.T) + 1e-3 * torch.eye(64)   # (64, 64)
L = torch.linalg.cholesky(S)            # L @ L.T = S
torch.manual_seed(0)
eps = torch.randn(297, 64)              # ruido N(0, I)
G = mu + eps @ L.T                      # muestras gaussianas
real = X.flatten(1)[1500:]              # 297 dígitos que no usamos
d = lambda A: torch.cdist(A, V).min(1).values.mean()
print(f"dist. al más cercano, reales:    {d(real):.1f}")
print(f"dist. al más cercano, gaussiana: {d(G):.1f}")
print(f"fuera de [-1, 1]: {(G.abs() > 1).float().mean():.0%}")
# <<<
guardar_fig("ep01_gaussiana.json", {
    "m": mosaico([g.reshape(8, 8).clamp(-1, 1) for g in G[:5]] + [r.reshape(8, 8) for r in real[:5]], por_fila=5),
    "media": [[round(v, 2) for v in f] for f in mu.reshape(8, 8).tolist()]})
