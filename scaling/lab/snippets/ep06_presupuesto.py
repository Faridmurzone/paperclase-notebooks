import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E

corridas = E.barrido()
C = np.geomspace(3e10, 1.2e15, 600)
mejor, quien = np.full(len(C), np.inf), np.full(len(C), -1)
for i, r in enumerate(corridas):
    f = np.log([p["flops"] for p in r["curva"][1:]])
    l = np.array([p["loss_val"] for p in r["curva"][1:]])
    L_i = np.interp(np.log(C), f, l, left=np.inf)
    gana = L_i < mejor
    mejor[gana], quien[gana] = L_i[gana], i

# >>>
for presupuesto in [1e12, 1e13, 1e14]:
    k = np.searchsorted(C, presupuesto)     # el nivel de la grilla
    r = corridas[quien[k]]                  # quién gana ahí
    N = r["N"]                              # (si ya terminó, sobra compute)
    D = min(presupuesto, r["flops"]) / (6 * N)   # bytes que vio
    print(f"C={presupuesto:.0e}: N={N:>7,}  D={D / 1e6:5.1f} M"
          f"  D/N={D / N:4.0f}  loss={mejor[k]:.3f}")
# <<<
