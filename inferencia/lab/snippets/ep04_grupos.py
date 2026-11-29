import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _modelo import cargar
from _cuant import cuantizar, decuantizar
model, _ = cargar("0.5B", torch.float32, "cpu")
# >>>
W = model.model.layers[0].mlp.down_proj.weight.data    # [896, 4864]
print("W", tuple(W.shape), " max|w|", round(W.abs().max().item(), 3))
print("|w| típico (mediana):", round(W.abs().median().item(), 4))

def error_rel(W_hat):
    return ((W - W_hat).norm() / W.norm()).item()

todo = W.reshape(1, -1)                                 # una sola escala
q, s, z = cuantizar(todo, 4)
print(f"tensor  : {error_rel(decuantizar(q, s, z, W.shape)):.3f}")
for grupo, nombre in ((None, "por fila"), (128, "g128"), (32, "g32")):
    q, s, z = cuantizar(W, 4, grupo)
    bits = 4 + 16 / (grupo or W.shape[1])               # + una escala fp16
    print(f"{nombre:8s}: {error_rel(decuantizar(q, s, z, W.shape)):.3f}"
          f"  {bits:.2f} bits/peso")
# <<<
