import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

torch.manual_seed(0)
# >>>
modelo = E.GPT(n_layer=4, d_model=128, n_head=4)
x = torch.randint(0, 256, (8, 128))            # 8 secuencias × 128 = 1024 tokens
with FlopCounterMode(display=False) as fwd:
    modelo(x)
with FlopCounterMode(display=False) as todo:
    modelo(x).logsumexp(-1).mean().backward()  # forward + backward
nombres = {"addmm": "lineales (x·W)", "mm": "unembedding",
           "_scaled_dot_product_flash_attention_for_cpu": "attention (QKᵀ, A·V)"}
for op, n in fwd.get_flop_counts()["Global"].items():
    print(f"forward {nombres[str(op).split('.')[1]]:<22} {n / 1024:>10,.0f} por token")
N = E.contar_N(modelo)
print(f"forward total: {fwd.get_total_flops() / 1024:>12,.0f}   2N = {2 * N:,}")
print(f"fwd + bwd:     {todo.get_total_flops() / 1024:>12,.0f}   6N = {6 * N:,}")
print(f"backward / forward = {todo.get_total_flops() / fwd.get_total_flops() - 1:.2f}")
# <<<
