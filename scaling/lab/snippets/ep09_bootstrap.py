import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

z = np.load(os.path.join(B.DATOS, "ep09_ventanas.npz"))   # preparar_ep09.py
CHICOS = [6592, 25472, 84912, 311520, 793344]
GRANDES = [2244352, 4739072]

# >>>
g = np.random.default_rng(0)
preds = []
for _ in range(1000):
    idx = g.integers(0, 1024, 1024)     # ventanas, con reposición
    L_b = []
    for N in CHICOS:                    # una semilla al azar por tamaño
        s = g.choice([s for s in range(3) if f"N{N}_s{s}" in z])
        L_b.append(z[f"N{N}_s{s}"][idx].mean())
    E, A, alfa = B.ajustar_potencia_E(CHICOS, L_b)
    preds.append([E + A * n ** -alfa for n in GRANDES] + [alfa])
p5, p95 = np.percentile(preds, [5, 95], axis=0)
for k, n in enumerate(GRANDES):
    print(f"N={n:>9,}: 90 % entre {p5[k]:.3f} y {p95[k]:.3f}")
print(f"α: 90 % entre {p5[-1]:.3f} y {p95[-1]:.3f}")
# <<<
