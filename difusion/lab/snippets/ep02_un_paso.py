import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos, guardar_fig, mosaico

# >>>
def paso(x_prev, beta):
    eps = torch.randn_like(x_prev)              # ruido nuevo, N(0, I)
    return (1 - beta) ** 0.5 * x_prev + beta ** 0.5 * eps, eps

X, _ = digitos()
torch.manual_seed(0)
x0 = X[3, 0]                                    # un «3», 8 × 8
x1, eps = paso(x0, beta=0.02)
print(f"factor de x: {(1 - 0.02) ** 0.5:.3f} · de ε: {0.02 ** 0.5:.3f}")
print(f"cambio medio por píxel: {(x1 - x0).abs().mean():.3f}")
print(f"desvío de x0: {x0.std():.3f} · de x1: {x1.std():.3f}")
# <<<
x5, e5 = paso(x0, beta=0.5)
guardar_fig("ep02_un_paso.json", {"m": mosaico([x0, eps.clamp(-2, 2) / 2, x1.clamp(-1, 1), e5.clamp(-2, 2) / 2, x5.clamp(-1, 1)], por_fila=5, fondo=-1.5)})
