import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from _ssm import zoh
# >>>
a = torch.tensor(-1.0)                 # A de un solo número
h_antes, x = 5.0, 2.0                  # lo guardado y el token nuevo
for dt in [0.001, 1.0, 10.0]:
    A_barra, B_barra = zoh(a, torch.tensor(dt))
    h = A_barra * h_antes + B_barra * x    # un paso de la recurrencia
    print(f"Δ = {dt:6.3f}:  Ā = {A_barra:.3f}  B̄ = {B_barra:.3f}"
          f"  →  h = {h:.3f}")
# <<<
