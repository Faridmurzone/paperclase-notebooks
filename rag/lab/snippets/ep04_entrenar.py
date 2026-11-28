"""ep04 — entrenar el encoder mínimo desde cero con InfoNCE (mismo código y semilla que lab/preparar_ep04.py)."""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.dirname(AQUI))            # lab/, para preparar_ep04

import random

import torch
import torch.nn.functional as F
from _encoder import cargar
from preparar_ep04 import (BATCH, LR, SEMILLA, Bolsa, construir_pares, embeber_con, medir,
                           tokenizar)

tok, _ = cargar()
torch.manual_seed(SEMILLA)
rng = random.Random(SEMILLA)
# >>>
modelo = Bolsa()                       # tabla 250002 × 64, al azar
opt = torch.optim.AdamW(modelo.parameters(), lr=LR)
for epoch in range(1, 61):
    pares = construir_pares(rng)
    rng.shuffle(pares)
    for i in range(0, len(pares), BATCH):
        a, b = zip(*pares[i:i + BATCH])           # 64 consultas, 64 docs
        ea = modelo(*tokenizar(tok, list(a)))     # (64, 64)
        eb = modelo(*tokenizar(tok, list(b)))
        S = ea @ eb.T / 0.05                      # in-batch negatives
        loss = F.cross_entropy(S, torch.arange(len(a)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch in (1, 20, 60):
        r = medir(lambda t: embeber_con(modelo, tok, t))
        print(f"epoch {epoch:>2}  loss {loss.item():.2f}  recall@1 {r['r1']:.2f}")
# <<<
