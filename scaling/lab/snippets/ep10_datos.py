import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala as E
import _escala_b as B

filas = B.leer("ep07_isoflop.json")
presupuestos = sorted({f["C"] for f in filas})
N_opt = [B.optimo_isoflop(filas, C) for C in presupuestos]
train, _ = E.cargar_splits()

# >>>
# la ley de los óptimos: log N_opt = a·log C + k
a, k = np.polyfit(np.log(presupuestos), np.log(N_opt), 1)
print(f"corpus de entrenamiento: {len(train) / 1e6:.1f} M de bytes")
for C in [1e13, 3e13, 1e14, 1e15, 1e16]:
    N = np.exp(k) * C ** a              # modelo óptimo para ese C
    D = C / (6 * N)                     # los bytes que querría ver
    print(f"C={C:.0e}: N={N / 1e3:6.0f} mil  D={D / 1e6:5.0f} M"
          f" = {D / len(train):4.1f} pasadas por el corpus")
# <<<
