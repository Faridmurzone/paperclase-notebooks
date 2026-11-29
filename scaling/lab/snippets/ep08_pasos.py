import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import _escala_b as B

filas = B.leer("ep08_batch.json")   # lab/preparar_ep08.py batch

# >>>
objetivo = 1.8                          # loss a alcanzar (nats/byte)
for f in filas:                         # batch de 8 a 256 secuencias
    S = B.pasos_hasta(f["curva"], objetivo)   # pasos hasta llegar
    E = S * f["batch"] * 128                  # bytes procesados
    print(f"batch {f['batch']:>3}: {S:6.0f} pasos  {E / 1e6:5.2f} M bytes")
# <<<
