import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep08_batch.json")   # lab/preparar_ep08.py batch

Bs = np.array([f["batch"] for f in filas], float)
usar = Bs <= 128
# >>>
for objetivo in [2.0, 1.8, 1.62]:       # cada vez más exigente
    S = np.array([B.pasos_hasta(f["curva"], objetivo) for f in filas])
    pend, S_min = np.polyfit(1 / Bs[usar], S[usar], 1)
    print(f"loss {objetivo}: B_crit = {pend / S_min:4.0f} secuencias"
          f" = {pend / S_min * 128 / 1e3:4.1f} mil bytes")
# <<<
