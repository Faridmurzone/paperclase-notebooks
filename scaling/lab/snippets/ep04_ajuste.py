import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

datos = json.load(open(f"{E.DATOS}/ep04_val_completo.json"))   # lab/preparar_ep04.py
N = np.array([d["N"] for d in datos], float)
L = np.array([d["loss_val_completo"] for d in datos])           # nats, todo val.bin
# >>>
def ajustar(x, y):                       # L = c + a·x^(−alfa), como en el episodio uno
    def error(c):
        p = np.polyfit(np.log10(x), np.log10(y - c), 1)
        return np.sum((np.log10(y - c) - np.polyval(p, np.log10(x))) ** 2), p
    c = min(np.arange(0, y.min(), 0.001), key=lambda c: error(c)[0])
    p = error(c)[1]
    return c, -p[0], 10 ** p[1]

print("L (nats, todo val):", " ".join(f"{l:.3f}" for l in L))
todos = np.polyfit(np.log10(N), np.log10(L), 1)
seis = np.polyfit(np.log10(N[:6]), np.log10(L[:6]), 1)   # sin el más grande
print(f"recta con los 7:         alfa = {-todos[0]:.3f}")
print(f"recta sin el más grande: alfa = {-seis[0]:.3f}   (Kaplan: 0,076)")
pred = 10 ** np.polyval(seis, np.log10(N[6]))
print(f"esa recta predice para N = {N[6]:,.0f}: {pred:.3f}; medido {L[6]:.3f}")
c, alfa, a = ajustar(N[:6], L[:6])
print(f"con piso (6 puntos): c = {c:.3f}, alfa = {alfa:.3f}, a = {a:.1f}")
# <<<
