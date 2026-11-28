import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _datos import digitos
from _ruido import Ruido
from _unet import cargar_modelo

red, meta = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos_clase.pt"))
R = Ruido(1000, "lineal")
X, Y = digitos()
g = torch.Generator().manual_seed(0)

# >>>
idx = torch.randint(0, len(X), (512,), generator=g)
x0, y = X[idx], Y[idx].clone()               # imágenes y su clase
vacia = torch.rand(512, generator=g) < 0.1   # 10 %: «sin clase»
y[vacia] = red.n_clases                      # índice 10 = ∅
t = torch.randint(1, 1001, (512,), generator=g)
xt, eps = R.q_sample(x0, t, torch.randn(x0.shape, generator=g))
with torch.no_grad():
    loss = ((red(xt, t, y) - eps) ** 2).mean()   # la misma pérdida
print(f"batch de 512: {int(vacia.sum())} sin clase, {int((~vacia).sum())} con clase")
print(f"pérdida de la red ya entrenada: {loss:.4f}")
print("una red, dos tareas: ε_θ(x_t, t, y) y ε_θ(x_t, t, ∅)")
# <<<
