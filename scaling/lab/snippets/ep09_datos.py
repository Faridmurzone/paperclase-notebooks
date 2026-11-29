import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

z = np.load(os.path.join(B.DATOS, "ep09_ventanas.npz"))   # preparar_ep09.py
CHICOS = [6592, 25472, 84912, 311520, 793344]
GRANDES = [2244352, 4739072]

# >>>
# loss de cada modelo en 1024 ventanas fijas de validación
for N in CHICOS:
    semillas = [z[f"N{N}_s{s}"].mean() for s in range(3) if f"N{N}_s{s}" in z]
    print(f"N={N:>7,}: loss {semillas[0]:.4f}   "
          f"semillas {' '.join(f'{l:.3f}' for l in semillas)}")
print(f"ventanas por modelo: {len(z['N6592_s0'])}")
# <<<
