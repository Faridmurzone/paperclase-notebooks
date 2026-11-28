import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

# >>>
b1, b2 = 0.1, 0.2                        # dos pasos grandes, para ver
a1, a2 = 1 - b1, 1 - b2
torch.manual_seed(0)
x0 = torch.ones(200_000)                 # el mismo píxel, 200.000 veces
x1 = a1 ** 0.5 * x0 + b1 ** 0.5 * torch.randn_like(x0)
x2 = a2 ** 0.5 * x1 + b2 ** 0.5 * torch.randn_like(x0)
print(f"dos pasos:  media {x2.mean():.3f} · desvío {x2.std():.3f}")
ab = a1 * a2                             # ᾱ_2 = α_1 · α_2
salto = ab ** 0.5 * x0 + (1 - ab) ** 0.5 * torch.randn_like(x0)
print(f"un salto:   media {salto.mean():.3f} · desvío {salto.std():.3f}")
print(f"fórmula:    √ᾱ = {ab ** 0.5:.3f} · √(1−ᾱ) = {(1 - ab) ** 0.5:.3f}")
# <<<
