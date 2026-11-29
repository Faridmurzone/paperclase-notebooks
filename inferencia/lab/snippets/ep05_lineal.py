import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from _modelo import cargar
from _cuant import LinealCuant
model, _ = cargar("0.5B", torch.float16, "mps")
torch.manual_seed(0)
# >>>
# LinealCuant (lab/snippets/_cuant.py) guarda enteros + escalas
# y en cada forward hace esto:
#     W = (q - z) * s            → float16
#     return F.linear(x, W, bias)
lineal = model.model.layers[0].mlp.up_proj          # 896 → 4864
x = torch.randn(4, 896, dtype=torch.float16, device="mps")

for bits, grupo in ((8, None), (4, None), (4, 32)):
    c = LinealCuant(lineal, bits, grupo)
    y, y_c = lineal(x), c(x)
    err = ((y - y_c).norm() / y.norm()).item()
    nombre = f"int{bits} " + (f"g{grupo}" if grupo else "por fila")
    print(f"{nombre:13s} q: {str(c.q.dtype):11s} {tuple(c.q.shape)}"
          f"  error = {err:.3f}")
# <<<
