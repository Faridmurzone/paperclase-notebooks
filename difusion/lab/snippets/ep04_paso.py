import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos
from _ruido import Ruido
from _unet import UNetChica

# >>>
torch.manual_seed(0)
R = Ruido(1000)
red = UNetChica()                           # recién creada, sin entrenar
X, _ = digitos()
x0 = X[torch.randint(0, len(X), (128,))]    # batch de 128 dígitos
t = torch.randint(1, 1001, (128,))          # un paso al azar por imagen
eps = torch.randn_like(x0)                  # el ruido que vamos a esconder
xt, _ = R.q_sample(x0, t, eps)              # salto directo al paso t
pred = red(xt, t)                           # la red adivina ε
loss = ((pred - eps) ** 2).mean()           # MSE, promedio de 128·64
print("x_t:", tuple(xt.shape), "· pred:", tuple(pred.shape))
print(f"pérdida sin entrenar: {loss:.3f}")
print(f"si predice siempre 0: {(eps ** 2).mean():.3f}")
# <<<
