import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

z = np.load(os.path.join(B.DATOS, "ep09_ventanas.npz"))   # preparar_ep09.py
CHICOS = [6592, 25472, 84912, 311520, 793344]
GRANDES = [2244352, 4739072]

N = np.array(CHICOS, float)
L = np.array([z[f"N{n}_s0"].mean() for n in CHICOS])
# >>>
mejor = None
for E in np.linspace(0, L.min() * 0.999, 400):   # pisos candidatos
    # con E fijo, L − E = A·N^(−α) es una recta en log-log
    pend, orden = np.polyfit(np.log(N), np.log(L - E), 1)
    pred = E + np.exp(orden) * N ** pend
    err = np.sum((np.log(pred) - np.log(L)) ** 2)
    if mejor is None or err < mejor[0]:
        mejor = (err, E, np.exp(orden), -pend)
_, E, A, alfa = mejor
print(f"L(N) = {E:.3f} + {A:.2f} · N^(−{alfa:.3f})")
for n in GRANDES:
    print(f"predicción N={n:>9,}: {E + A * n ** -alfa:.3f}")
# <<<
