"""ep04: la linear attention del módulo compartido, en modo paralelo y en modo recurrente."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tareas import LinearAttention

torch.manual_seed(0)
# >>>
capa = LinearAttention(d=16)
x = torch.randn(1, 50, 16)                   # 50 tokens de 16 números
y_par = capa(x, modo="paralelo")             # matriz n × n triangular
y_rec = capa(x, modo="recurrente")           # loop con un estado S
print("salidas:", tuple(y_par.shape), tuple(y_rec.shape))
print("diferencia máxima:", f"{(y_par - y_rec).abs().max().item():.1e}")
print("estado S:", capa.dk, "×", capa.dk, "=", capa.dk ** 2, "números, fijo")
# <<<
