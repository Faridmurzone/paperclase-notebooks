"""ep02: la misma RNN de Elman (d = 64) entrenada para copiar secuencias de distinto largo.
Mismo presupuesto para todos: 1500 pasos, batch 64, lr 3e-3. Guarda datos/ep02_largos.json.
Uso: cd lab && .venv/bin/python -I preparar_ep02.py > datos/preparar_ep02.log 2>&1 &"""
import functools
import json
import os
import sys
import time

import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
torch.set_num_threads(4)
from _tareas import CeldaRNN, ModeloRecurrente, tarea_copiar, entrenar  # noqa: E402

res = {}
for largo in [4, 5, 6, 7, 8, 10, 15, 20]:
    t0 = time.time()
    torch.manual_seed(0)
    modelo = ModeloRecurrente(10, 64, CeldaRNN(64, 64))
    h = entrenar(modelo, functools.partial(tarea_copiar, largo=largo), pasos=1500, batch=64, lr=3e-3, cada=250)
    res[str(largo)] = h
    print(f"largo {largo:3d}  acc token {h[-1]['acc_token']:.3f}  acc secuencia {h[-1]['acc_secuencia']:.3f}  "
          f"{time.time() - t0:.0f}s", flush=True)
json.dump(res, open(os.path.join(AQUI, "datos", "ep02_largos.json"), "w"), indent=1)
