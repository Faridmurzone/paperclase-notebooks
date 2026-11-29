import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

torch.manual_seed(0)
# >>>
print("capas  d        N   FLOPs/token   medido/6N")
for L, d, h in E.FORMAS_BARRIDO:                 # los 7 tamaños de la serie
    modelo = E.GPT(n_layer=L, d_model=d, n_head=h)
    x = torch.randint(0, 256, (1, 128))
    with FlopCounterMode(display=False) as fc:
        modelo(x).logsumexp(-1).mean().backward()
    por_token = fc.get_total_flops() / 128
    N = E.contar_N(modelo)
    print(f"{L:>4} {d:>4} {N:>9,} {por_token:>12,.0f}   {por_token / (6 * N):>6.2f}")
# <<<
