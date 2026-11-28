import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _unet import cargar_modelo

red, _ = cargar_modelo(os.path.join(os.path.dirname(__file__), "..", "datos", "ddpm_digitos_clase.pt"))
g = torch.Generator().manual_seed(0)

# >>>
x = torch.randn(16, 1, 8, 8, generator=g)          # 16 imágenes en el paso t
t = torch.full((16,), 500)
y = torch.full((16,), 3)
vacia = torch.full((16,), red.n_clases)            # la clase ∅
with torch.no_grad():
    e_c, e_u = red(x, t, y), red(x, t, vacia)      # dos pasadas
    juntas = red(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, vacia]))
    c2, u2 = juntas.chunk(2)                       # una pasada de 32
print("batch único:", tuple(juntas.shape))
print("¿iguales?", torch.allclose(c2, e_c, atol=1e-5), torch.allclose(u2, e_u, atol=1e-5))
print(f"diferencia máxima: {(c2 - e_c).abs().max():.1e}")
# <<<
