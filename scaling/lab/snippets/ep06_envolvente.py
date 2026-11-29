import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E

# >>>
corridas = E.barrido()
C = np.geomspace(3e10, 1.2e15, 600)       # niveles de compute
mejor = np.full(len(C), np.inf)           # la mejor loss con ≤ C FLOPs
quien = np.full(len(C), -1)
for i, r in enumerate(corridas):
    f = np.log([p["flops"] for p in r["curva"][1:]])
    l = np.array([p["loss_val"] for p in r["curva"][1:]])
    # antes de su primer checkpoint no existe; después del final,
    # interp repite la loss final: podés quedarte con ese modelo
    L_i = np.interp(np.log(C), f, l, left=np.inf)
    gana = L_i < mejor
    mejor[gana], quien[gana] = L_i[gana], i
for i in np.unique(quien):
    tramo = C[quien == i]
    print(f"N={corridas[i]['N']:>9,} gana de {tramo[0]:.1e} a {tramo[-1]:.1e}")
# <<<
