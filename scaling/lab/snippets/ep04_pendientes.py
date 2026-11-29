import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E

datos = json.load(open(f"{E.DATOS}/ep04_val_completo.json"))
N = np.array([d["N"] for d in datos], float)
L = np.array([d["loss_val_completo"] for d in datos])
# >>>
# pendiente local entre cada par de tamaños vecinos, en papel log-log
for i in range(len(N) - 1):
    m = np.log(L[i + 1] / L[i]) / np.log(N[i + 1] / N[i])
    print(f"{N[i]:>9,.0f} -> {N[i + 1]:>9,.0f}  (x{N[i + 1] / N[i]:.1f})  "
          f"pendiente {m:+.3f}")
# <<<
