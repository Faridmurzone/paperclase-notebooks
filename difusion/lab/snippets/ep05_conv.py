import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from _datos import digitos, guardar_fig, mosaico

# >>>
X, _ = digitos()
x = X[3:4]                                    # (1, 1, 8, 8)
W = torch.tensor([[-1., 0., 1.],
                  [-2., 0., 2.],
                  [-1., 0., 1.]]).view(1, 1, 3, 3)   # bordes verticales
y = F.conv2d(x, W, padding=1)                 # misma forma: 8 × 8
z = F.conv2d(x, W, padding=1, stride=2)       # de a dos: 4 × 4
print("x:", tuple(x.shape), "→ y:", tuple(y.shape), "→ z:", tuple(z.shape))
v = x[0, 0, 2:5, 3:6]                         # el vecindario 3 × 3 de (3, 4)
print("a mano:", round(float((v * W[0, 0]).sum()), 3),
      "· conv2d:", round(float(y[0, 0, 3, 4]), 3))
print("pesos de la capa 3×3, 32→32:", 32 * 32 * 9 + 32)
# <<<
guardar_fig("ep05_conv.json", {"m": mosaico([x[0, 0], (y[0, 0] / y.abs().max()).clamp(-1, 1)], por_fila=2, fondo=-1.5),
                               "vec": [round(float(a), 3) for a in (v * W[0, 0]).flatten()]})
