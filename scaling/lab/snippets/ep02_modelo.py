import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

tr, va = E.cargar_splits()
ini = np.random.default_rng(1234).integers(0, len(va) - 129, 64)
x = torch.from_numpy(np.stack([va[i:i + 129] for i in ini]).astype(np.int64))
# >>>
torch.manual_seed(0)
modelo = E.GPT(n_layer=4, d_model=128, n_head=4)     # recién inicializado
print(f"N sin embeddings: {E.contar_N(modelo):,}  total: {E.contar_total(modelo):,}")

logits = modelo(x[:, :-1])                  # x: 64 ventanas de 129 bytes de val
print("logits:", tuple(logits.shape))
ce = F.cross_entropy(logits.reshape(-1, 256), x[:, 1:].reshape(-1),
                     reduction="none")      # una loss por byte
print(f"loss inicial: {ce.mean():.3f} nats   ln(256) = {math.log(256):.3f}")

repite = (x[:, 1:] == x[:, :-1]).reshape(-1)    # el byte repite al anterior
print(f"bytes que repiten ({repite.float().mean():.0%}): {ce[repite].mean():.3f} nats")
print(f"el resto: {ce[~repite].mean():.3f} nats")
# <<<
