import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import guardar_fig, rollo2d

# >>>
X = rollo2d(2000, semilla=0)        # 2000 puntos del «swiss roll»
print("forma:", tuple(X.shape))
print("primeros:", [[round(v, 2) for v in p] for p in X[:2].tolist()])
print(f"media: {X.mean(0).numpy().round(2)}")
print(f"mín: {X.min(0).values.numpy().round(2)}")
print(f"máx: {X.max(0).values.numpy().round(2)}")
# no hay fórmula de p(x): solo tenemos los puntos
# <<<
g = torch.Generator().manual_seed(1)
idx = torch.randperm(2000, generator=g)[:90]
guardar_fig("ep01_rollo.json", {"puntos": [[round(2 * a, 2), round(2 * b - 0.3, 2)] for a, b in X[idx].tolist()]})
