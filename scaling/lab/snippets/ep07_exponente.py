import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep07_isoflop.json")   # corridas de lab/preparar_ep07.py

def optimo(C):
    return B.optimo_isoflop(filas, C)


presupuestos = sorted({f["C"] for f in filas})
# >>>
N_opt = np.array([optimo(C) for C in presupuestos])
D_opt = np.array(presupuestos) / (6 * N_opt)          # D = C / 6N
a = np.polyfit(np.log(presupuestos), np.log(N_opt), 1)[0]
b = np.polyfit(np.log(presupuestos), np.log(D_opt), 1)[0]
for C, n, d in zip(presupuestos, N_opt, D_opt):
    print(f"C={C:.0e}: N={n:>7,.0f}  D={d / 1e6:5.1f} M  D/N={d / n:5.0f}")
print(f"N óptimo ∝ C^{a:.2f}    D óptimo ∝ C^{b:.2f}")
vecinos = np.diff(np.log(N_opt)) / np.diff(np.log(presupuestos))
print(f"pendiente entre vecinos: {' '.join(f'{v:.2f}' for v in vecinos)}")
# <<<
