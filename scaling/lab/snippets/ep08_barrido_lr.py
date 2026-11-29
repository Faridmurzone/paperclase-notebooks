import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep08_lr.json")      # lab/preparar_ep08.py lr

# >>>
# 4 anchos × 6 learning rates; 4 capas, 5 M de bytes, coseno
for d in [32, 64, 128, 256]:
    fila = [f for f in filas if f["d_model"] == d]
    lr = np.array([f["lr"] for f in fila])
    L = np.array([f["loss_val"] for f in fila])
    k = L.argmin()
    print(f"d={d:>3}: mejor lr={lr[k]:.4f}  loss={L[k]:.3f}  "
          f"(con lr=0,004: {L[lr == 0.004][0]:.3f})")
# <<<
