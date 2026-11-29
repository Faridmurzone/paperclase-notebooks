"""ep02: entrenar una RNN de Elman (escrita a mano en _tareas.py) para copiar 5 símbolos."""
import functools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(4)
from _tareas import CeldaRNN, ModeloRecurrente, tarea_copiar, entrenar
# >>>
torch.manual_seed(0)
modelo = ModeloRecurrente(vocab=10, d=64, celda=CeldaRNN(64, 64))
generar = functools.partial(tarea_copiar, largo=5)   # un batch nuevo por paso
historia = entrenar(modelo, generar, pasos=600, batch=64,
                    lr=3e-3, cada=100)
for r in historia:
    print(f"paso {r['paso']:3d}  pérdida {r['perdida']:.3f}  "
          f"token {r['acc_token']:.2f}  "
          f"secuencia {r['acc_secuencia']:.2f}")
# <<<
