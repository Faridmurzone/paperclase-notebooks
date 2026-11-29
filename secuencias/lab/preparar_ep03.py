"""ep03: RNN, LSTM (sesgo del forget gate 0 y 2) y GRU, escritas a mano en _tareas.py, entrenadas para copiar
2 símbolos después de una espera de E tokens vacíos. Mismo presupuesto: d = 32, 1000 pasos, batch 64, lr 3e-3.
Guarda datos/ep03_espera.json. Uso: cd lab && .venv/bin/python -I preparar_ep03.py > datos/preparar_ep03.log 2>&1 &"""
import functools
import json
import os
import sys
import time

import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "snippets"))
torch.set_num_threads(4)
from _tareas import CeldaGRU, CeldaLSTM, CeldaRNN, ModeloRecurrente, tarea_copiar, entrenar  # noqa: E402

D = 32
MODELOS = {
    "RNN": lambda: CeldaRNN(D, D),
    "LSTM (f₀ = 0)": lambda: CeldaLSTM(D, D),
    "LSTM (f₀ = 2)": lambda: CeldaLSTM(D, D, sesgo_forget=2.0),
    "GRU": lambda: CeldaGRU(D, D),
}
ESPERAS = [0, 10, 20, 30]
res = {}
for nombre, celda in MODELOS.items():
    res[nombre] = {}
    for espera in ESPERAS:
        t0 = time.time()
        torch.manual_seed(0)
        modelo = ModeloRecurrente(10, D, celda())
        h = entrenar(modelo, functools.partial(tarea_copiar, largo=2, espera=espera), pasos=1000, batch=64,
                     lr=3e-3, cada=250)
        res[nombre][str(espera)] = h
        print(f"{nombre:14s} espera {espera:3d}  acc token {h[-1]['acc_token']:.3f}  "
              f"acc secuencia {h[-1]['acc_secuencia']:.3f}  {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(os.path.join(AQUI, "datos", "ep03_espera.json"), "w"), indent=1, ensure_ascii=False)
