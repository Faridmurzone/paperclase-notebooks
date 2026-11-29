import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

datos = json.load(open(f"{E.DATOS}/ep04_val_completo.json"))
# >>>
corridas = {r["N"]: r for r in E.barrido()}
N = np.array([d["N"] for d in datos], float)
total = np.array([corridas[d["N"]]["N_total"] for d in datos], float)  # con embeddings
L = np.array([d["loss_val_completo"] for d in datos])
print("peso de los embeddings:", " ".join(f"{(t - n) / t:.0%}" for n, t in zip(N, total)))
for nombre, x in [("N sin embeddings", N), ("N total", total)]:
    p = np.polyfit(np.log10(x[:6]), np.log10(L[:6]), 1)     # recta, 6 puntos
    res = np.log10(L[:6]) - np.polyval(p, np.log10(x[:6]))
    print(f"{nombre:<17} alfa = {-p[0]:.3f}  error de la recta = {np.sqrt(np.mean(res**2)) * 1000:.1f}")
# <<<
