import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

tr, va = E.cargar_splits()
torch.manual_seed(0)
torch.set_num_threads(4)
lote = lambda ini: torch.from_numpy(np.stack([tr[i:i + 129] for i in ini]).astype(np.int64))
# >>>
modelo = E.GPT(n_layer=2, d_model=32, n_head=2)
opt = torch.optim.AdamW(modelo.parameters(), lr=1e-2)
g = np.random.default_rng(0)
for paso in range(1, 401):
    xb = lote(g.integers(0, len(tr) - 129, 32))   # 32 ventanas de 129 bytes
    logits = modelo(xb[:, :-1])                   # predecir con 128 bytes...
    loss = F.cross_entropy(logits.reshape(-1, 256),
                           xb[:, 1:].reshape(-1))  # ...cada byte siguiente
    opt.zero_grad()
    loss.backward()                                # gradientes
    opt.step()                                     # mover los pesos
    if paso in (1, 50, 100, 200, 400):
        val = E.evaluar(modelo, va, n_secs=64, dev="cpu")
        print(f"paso {paso:>3}: train {loss.item():.3f}  val {val:.3f} nats "
              f"= {val / math.log(2):.2f} bits/byte")
# <<<
