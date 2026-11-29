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
a, alfa = B.ajustar_potencia(N, L)            # sin piso: L = a·N^(−α)
E, A, alfa_E = B.ajustar_potencia_E(N, L)     # con piso: L = E + A·N^(−α)
for n in GRANDES + [47_000_000]:
    real = f"{z[f'N{n}_s0'].mean():.3f}" if f"N{n}_s0" in z else "  ?"
    print(f"N={n:>10,}: sin piso {a * n ** -alfa:.3f}  "
          f"con piso {E + A * n ** -alfa_E:.3f}  real {real}")
# <<<
