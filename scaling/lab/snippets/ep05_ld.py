import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _escala as E
import _cfg_ep04_05 as K

# >>>
# L(D) como en Kaplan: con D bytes únicos, la mejor loss de validación
# (early stopping: el mejor checkpoint), con el mismo compute para todos
D = np.array([c["unicos"] for c in K.REPETIDOS], float)
L = np.array([min(p["loss_val"] for p in E.corrida_mezclada(c)["curva"])
              for c in K.REPETIDOS])
recta = np.polyfit(np.log10(D), np.log10(L), 1)
print("D (miles):", " ".join(f"{d / 1e3:.0f}" for d in D))
print("L (nats): ", " ".join(f"{l:.3f}" for l in L))
print(f"alfa_D = {-recta[0]:.3f}     (Kaplan: 0,095)")
print(f"duplicar D: L x {2 ** recta[0]:.3f}")
# <<<
