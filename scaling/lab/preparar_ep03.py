"""ep03: tiempo por paso de entrenamiento en la GPU de la Mac (MPS) para los 7 tamaños del barrido, y FLOPs/s logrados.
Depende de esta Mac y de lo que esté corriendo al mismo tiempo: por eso se mide una vez y se guarda en
lab/datos/ep03_tiempos.json (el snippet solo lo lee). Uso: cd lab && .venv/bin/python -I preparar_ep03.py"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "snippets"))
import _escala as E

tr, _ = E.cargar_splits()
g = np.random.default_rng(0)
sal = []
for L, d, h in E.FORMAS_BARRIDO:
    torch.manual_seed(0)
    m = E.GPT(L, d, h)
    with FlopCounterMode(display=False) as fc:
        m(torch.randint(0, 256, (1, 128))).logsumexp(-1).mean().backward()
    flops_tok = fc.get_total_flops() / 128
    m = m.to("mps")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    def paso():
        xb = torch.from_numpy(np.stack([tr[i:i + 129] for i in g.integers(0, len(tr) - 129, 64)]).astype(np.int64)).to("mps")
        loss = torch.nn.functional.cross_entropy(m(xb[:, :-1]).reshape(-1, 256), xb[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(20):
        paso()
    torch.mps.synchronize()
    t0, n = time.time(), 100
    for _ in range(n):
        paso()
    torch.mps.synchronize()
    ms = (time.time() - t0) / n * 1000
    tok_s = 64 * 128 / (ms / 1000)
    r = dict(n_layer=L, d_model=d, N=E.contar_N(m), ms_paso=round(ms, 2), tokens_s=round(tok_s),
             flops_token=flops_tok, flops_s=flops_tok * tok_s)
    print(r, flush=True)
    sal.append(r)
json.dump(sal, open(os.path.join(E.DATOS, "ep03_tiempos.json"), "w"), indent=1)
