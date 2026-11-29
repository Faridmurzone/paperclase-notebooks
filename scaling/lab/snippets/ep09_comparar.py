import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

z = np.load(os.path.join(B.DATOS, "ep09_ventanas.npz"))   # preparar_ep09.py
CHICOS = [6592, 25472, 84912, 311520, 793344]
GRANDES = [2244352, 4739072]

# >>>
prev = B.leer("ep09_prediccion_previa.json")    # guardada antes
print(f"predicción guardada: {prev['fecha']}")
print(f"¿grandes ya evaluados? {prev['objetivos_ya_evaluados_al_predecir']}")
for k, n in enumerate(GRANDES):
    real = z[f"N{n}_s0"].mean()
    lo, hi = prev["p5"][k], prev["p95"][k]
    print(f"N={n:>9,}: predicha {prev['prediccion'][k]:.3f} "
          f"[{lo:.3f}, {hi:.3f}]  real {real:.3f} "
          f"{'adentro' if lo <= real <= hi else 'AFUERA'}")
# <<<
