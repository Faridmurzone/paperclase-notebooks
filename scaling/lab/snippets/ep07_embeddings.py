import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E
import _escala_b as B

filas = B.leer("ep07_isoflop.json")   # corridas de lab/preparar_ep07.py

def optimo(C, con_embeddings):
    return B.optimo_isoflop(filas, C, con_embeddings)


presupuestos = sorted({f["C"] for f in filas})
# >>>
# mismo experimento, contando también la tabla de embeddings:
# 256 filas de token + 128 de posición, cada una de d números
for con in [False, True]:
    N_opt = [optimo(C, con) for C in presupuestos]
    a = np.polyfit(np.log(presupuestos), np.log(N_opt), 1)[0]
    nombre = "N total     " if con else "N sin embed."
    print(f"{nombre}: óptimos {[f'{n / 1e3:.0f} mil' for n in N_opt]}")
    vec = np.diff(np.log(N_opt)) / np.diff(np.log(presupuestos))
    print(f"              a = {a:.2f}  (vecinos {vec.min():.2f} a {vec.max():.2f})")
print(f"2 capas, d=32: tabla {384 * 32:,} vs N {E.n_exacto(2, 32):,}")
# <<<
