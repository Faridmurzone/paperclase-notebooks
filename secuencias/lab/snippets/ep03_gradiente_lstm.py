"""ep03: cuánto gradiente llega 40 pasos atrás: por el estado de una RNN, y por la celda c de una LSTM."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tareas import CeldaLSTM, CeldaRNN

d, T = 32, 60
torch.manual_seed(0)
xs = torch.randn(T, d)
u = torch.randn(d) / d ** 0.5
# >>>
def gradientes(celda, es_lstm):
    estado = celda.estado_inicial(1)
    guardados = []
    for x in xs:
        estado = celda(x[None], estado)
        mem = estado[1] if es_lstm else estado   # c en la LSTM, h en la RNN
        mem.retain_grad(); guardados.append(mem)
    h = estado[0] if es_lstm else estado
    (u * h).sum().backward()                     # pérdida en el último paso
    return [guardados[-1 - k].grad.norm().item() for k in [1, 10, 20, 40]]

print("pasos hacia atrás:       1        10       20       40")
for nombre, celda, lstm in [
        ("RNN          ", CeldaRNN(d, d), False),
        ("LSTM, f₀ = 0 ", CeldaLSTM(d, d), True),
        ("LSTM, f₀ = 2 ", CeldaLSTM(d, d, sesgo_forget=2.0), True)]:
    print(nombre, "  ".join(f"{g:7.1e}" for g in gradientes(celda, lstm)))
# <<<
