import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _unet import UNetChica, contar

# >>>
red = UNetChica(canales=1, base=32)
formas = []
for nombre in ["entrada", "baja1", "baja2", "medio", "sube2", "sube1", "salida"]:
    getattr(red, nombre).register_forward_hook(
        lambda m, i, o, n=nombre: formas.append((n, tuple(o.shape))))
x = torch.randn(16, 1, 8, 8)                  # 16 imágenes sucias
t = torch.randint(1, 1001, (16,))
y = red(x, t)
for n, f in formas:
    print(f"{n:8s} {f}")
print(f"parámetros: {contar(red):,}".replace(",", "."))
# <<<
