import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep08_batch.json")   # lab/preparar_ep08.py batch

objetivo = 1.8
Bs = np.array([f["batch"] for f in filas], float)
S = np.array([B.pasos_hasta(f["curva"], objetivo) for f in filas])
# >>>
usar = Bs <= 128                         # 256 se sale de la curva (ver abajo)
pend, S_min = np.polyfit(1 / Bs[usar], S[usar], 1)   # S = S_min + pend/B
B_crit = pend / S_min                    # S = S_min·(1 + B_crit/B)
E_min = S_min * B_crit                   # secuencias: E_min = B_crit·S_min
print(f"S_min = {S_min:.0f} pasos   E_min = {E_min * 128 / 1e6:.2f} M bytes")
print(f"B_crit = {B_crit:.0f} secuencias = {B_crit * 128:,.0f} bytes")
for b, s in zip(Bs, S):
    print(f"batch {b:>3.0f}: medido {s:5.0f}  ley {S_min * (1 + B_crit / b):5.0f}")
# <<<
