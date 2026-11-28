import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos
from _ruido import betas_lineales

# >>>
beta = betas_lineales(1000).float()
alfa = 1 - beta
alfa_barra = torch.cumprod(alfa, 0)        # ᾱ_t = α_1 · … · α_t

def q_sample(x0, t, eps):
    ab = alfa_barra[t].view(-1, 1, 1, 1)   # un ᾱ por imagen
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

X, _ = digitos()
torch.manual_seed(0)
t = torch.tensor([1, 300, 1000])           # tres imágenes, tres t
xt = q_sample(X[:3], t, torch.randn(3, 1, 8, 8))
print("x_t:", tuple(xt.shape))
print("√ᾱ_t:", [round(v, 3) for v in alfa_barra[t].sqrt().tolist()])
print("√(1−ᾱ_t):", [round(v, 3) for v in (1 - alfa_barra[t]).sqrt().tolist()])
# <<<
